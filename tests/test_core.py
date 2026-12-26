"""Fast tests: no model downloads, no network."""
from __future__ import annotations

import json
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from citeguard.api import main
from citeguard.api.generate import ExtractiveGenerator, spans
from citeguard.api.service import CiteGuard
from citeguard.config import SETTINGS
from citeguard.ingest.chunk import chunk_document, chunk_markdown
from citeguard.ingest.index import connect, load_folder, write_sqlite
from citeguard.ingest.pdf import PdfError, read_pdf
from citeguard.retrieve.pipeline import Hit, Retrieval, cap_context, fts_query, rrf, search_document
from citeguard.verify.citations import quote_ok, verify
from evals.run_eval import Row, citation_accuracy, recall_at_5, refusal_accuracy, section

ROOT = Path(__file__).resolve().parents[1]
CTX = {"d::retry::0": "[Retry]\nBackoff is exponential with a base of 200 ms and is capped at 30 seconds."}


# --- chunking -----------------------------------------------------------------
def test_chunker_keeps_code_fence_and_table_atomic():
    md = "# A\n## B\ntext\n\n```toml\n# not a heading\nx = 1\n\ny = 2\n```\n\n| k | v |\n|---|---|\n| a | 1 |\n"
    chunks = chunk_markdown("doc", md, max_tokens=10)  # tiny budget forces splitting
    joined = [c.text for c in chunks]
    assert any("# not a heading\nx = 1\n\ny = 2" in t for t in joined)  # fence intact, '#' not treated as heading
    assert any("k: a; v: 1." in t for t in joined)  # table kept whole, linearized row-wise
    assert all(c.section == "A > B" for c in chunks)


def test_golden_relevant_sections_exist_in_corpus():
    keys = {section(c.chunk_id) for p in (ROOT / "data/corpus").glob("*.md")
            for c in chunk_markdown(p.stem, p.read_text(encoding="utf-8"))}
    golden = [json.loads(l) for l in (ROOT / "evals/golden.jsonl").read_text().splitlines() if l.strip()]
    assert len(golden) == 25
    for g in golden:
        assert set(g["relevant"]) <= keys, g["id"]
        assert g["answerable"] == bool(g["relevant"])


# --- retrieval primitives -----------------------------------------------------
def test_rrf_rewards_agreement():
    assert rrf(["a", "b", "c"], ["b", "a", "d"])[:2] in (["a", "b"], ["b", "a"])
    assert rrf(["x", "b"], ["y", "b"])[0] == "b"


def test_fts_query_escapes_syntax():
    assert fts_query('tls.verify OR "x" NEAR(') == '"tls" OR "verify" OR "or" OR "x" OR "near"'
    assert fts_query("???") == ""


def test_cap_context_budget_and_floor():
    hits = [Hit(str(i), "w" * 400, 0.9) for i in range(5)]  # ~100 tokens each
    assert len(cap_context(hits, 250)) == 2
    assert len(cap_context(hits, 10)) == 1  # never empty


# --- verifier -----------------------------------------------------------------
def _raw(quote: str, cid: str = "d::retry::0", refused: bool = False) -> str:
    return json.dumps({"answer": "a", "citations": [{"chunk_id": cid, "quote": quote}], "refused": refused})


def test_verbatim_quote_passes_and_whitespace_case_tolerated():
    assert not verify(_raw("capped at 30 seconds"), CTX).refused
    assert not verify(_raw("CAPPED  at\n30 seconds"), CTX).refused


def test_fabricated_quote_refused():
    v = verify(_raw("capped at 60 seconds with no jitter"), CTX)
    assert v.refused and v.reason == "no_verified_citation" and len(v.dropped) == 1


def test_unknown_chunk_and_short_quote_refused():
    assert verify(_raw("capped at 30 seconds", cid="other::0"), CTX).refused
    assert verify(_raw("30 seconds"), CTX).refused  # < min_quote_chars


def test_schema_violation_refused():
    assert verify('{"answer": "x", "extra": 1}', CTX).reason == "schema_invalid"
    assert verify("not json", CTX).reason == "schema_invalid"


def test_partial_drop_keeps_good_citation():
    raw = json.dumps({"answer": "a", "citations": [
        {"chunk_id": "d::retry::0", "quote": "exponential with a base of 200 ms"},
        {"chunk_id": "d::retry::0", "quote": "retries forever until success"}]})
    v = verify(raw, CTX)
    assert not v.refused and len(v.citations) == 1 and len(v.dropped) == 1


def test_verifier_is_deterministic():
    assert verify(_raw("capped at 30 seconds"), CTX) == verify(_raw("capped at 30 seconds"), CTX)


# --- service: refusal gate skips LLM, cache skips everything -----------------
class FakeRetriever:
    def __init__(self, r: Retrieval) -> None:
        self.r, self.calls = r, 0

    def search(self, q: str) -> Retrieval:
        self.calls += 1
        return self.r


class CountingGen(ExtractiveGenerator):
    calls = 0

    def generate(self, q, hits):
        CountingGen.calls += 1
        return super().generate(q, hits)


def test_low_score_refuses_without_llm_call(tmp_path):
    CountingGen.calls = 0
    cg = CiteGuard(connect(str(tmp_path / "t.db")), FakeRetriever(Retrieval([], True, 0.1)), CountingGen())
    a = cg.ask("anything")
    assert a.refused and a.reason == "below_threshold" and a.tokens == 0 and CountingGen.calls == 0


def test_cache_hit_skips_retrieval_and_llm(tmp_path):
    CountingGen.calls = 0
    hit = Hit("d::retry::0", CTX["d::retry::0"], 0.9)
    fr = FakeRetriever(Retrieval([hit], False, 0.9))
    cg = CiteGuard(connect(str(tmp_path / "t.db")), fr, CountingGen())
    first, second = cg.ask("What is the backoff cap?"), cg.ask("what is the  backoff cap?")
    assert not first.refused and first.tokens > 0
    assert second.cached and second.tokens == 0 and fr.calls == 1 and CountingGen.calls == 1


# --- eval metrics ---------------------------------------------------------------
def test_metrics():
    rows = [
        Row("1", True, ["d::a"], ["d::a::0"], False, [("d::a::0", True)], 100),
        Row("2", True, ["d::b"], ["d::x::0"], False, [("d::x::0", False)], 100),
        Row("3", False, [], ["d::x::0"], True, [], 0),
    ]
    assert recall_at_5(rows) == 0.5
    assert citation_accuracy(rows) == 0.5
    assert refusal_accuracy(rows) == 1.0


# --- strict citations -----------------------------------------------------------
DLQ = {"c": "[DLQ]\nDead-lettered messages are retained for 14 days. The limit is 10,000 messages and 2.5 seconds each."}


def _check(answer: str, quote: str):
    return verify(json.dumps({"answer": answer, "citations": [{"chunk_id": "c", "quote": quote}], "refused": False}), DLQ)


@pytest.mark.parametrize("quote", [
    "Dead-lettered messages are retained for 90 days.",
    "Dead-lettered messages are not retained for 14 days.",
    "5 seconds each. The limit",
    "4 days. The limit is 10,000",       # starts inside "14"
    "5 seconds each." + " " * 10,        # too short once normalized
    "The limit is 10,000 messages and 2",  # ends inside "2.5"
])
def test_altered_or_cut_quote_refused(quote):
    assert _check("ok", quote).reason == "no_verified_citation"


def test_number_in_answer_must_be_in_a_quote():
    q = "Dead-lettered messages are retained for 14 days."
    assert _check("Kept for 90 days.", q).reason == "unsupported_number"
    assert not _check("Kept for 14 days.", q).refused
    assert not _check("Up to 10000 messages.", "The limit is 10,000 messages").refused
    assert _check("It takes 5 seconds.", "The limit is 10,000 messages and 2.5 seconds each").refused


def test_extractive_answer_from_long_sentence_verifies():
    hit = Hit("c", "[S]\n" + "alphabet " * 80 + "ends in 7 days.", 0.9)
    raw, _ = ExtractiveGenerator().generate("alphabet", [hit])
    assert not verify(raw, {"c": hit.text}).refused


# --- own documents and trace ------------------------------------------------------
def _overlap(q: str, docs: list[str]) -> list[float]:
    terms = set(q.lower().split())
    return [0.9 if terms & set(d.lower().split()) else 0.1 for d in docs]


def test_document_chunks_are_unique_bounded_and_verbatim():
    text = "# Same\none\n\n# Same\ntwo\n\n" + "word number 7 sits here. " * 300 + "\n\n" + "x" * 5000
    chunks = chunk_document("doc", text, max_tokens=100)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert max(len(c.text) for c in chunks) <= 500
    body = "".join(c.text.split("]\n", 1)[1] for c in chunks)
    assert body.count("word number 7 sits here.") == 300 and body.count("x") == 5000


def test_search_document_without_shared_words_still_reranks():
    r = search_document("zzz", chunk_document("d", "# A\nhello world"), _overlap)
    assert r.refused and r.top_score == 0.1 and len(r.hits) == 1
    assert search_document("hello", [], _overlap).refused


def _doc_service(tmp_path):
    fr = FakeRetriever(Retrieval([Hit("d::retry::0", CTX["d::retry::0"], 0.9)], False, 0.9))
    fr.rerank = _overlap
    return CiteGuard(connect(str(tmp_path / "t.db")), fr, ExtractiveGenerator())


def test_ask_document_answers_and_stores_nothing(tmp_path):
    cg = _doc_service(tmp_path)
    a = cg.ask_document("What is the refund window?", "# Refunds\nThe refund window is 45 days from delivery.", "policy.md")
    assert not a.refused and "45 days" in a.answer
    assert a.sources[0].section == "Refunds" and a.sources[0].chunk_id == a.citations[0].chunk_id
    assert cg.db.execute("SELECT (SELECT count(*) FROM query_cache) + (SELECT count(*) FROM query_log)").fetchone()[0] == 0


def test_answer_carries_trace_even_when_cached(tmp_path):
    cg = _doc_service(tmp_path)
    for a in (cg.ask("backoff base"), cg.ask("backoff base")):
        assert a.threshold == cg.s.refuse_below and a.sources[0].section == "Retry" and a.sources[0].score == 0.9


def test_http_api(tmp_path):
    main.STATE["cg"] = _doc_service(tmp_path)
    client = TestClient(main.app)  # no lifespan: no model loading
    ok = client.post("/ask-document", json={"question": "refund window", "document": "The refund window is 45 days."})
    assert ok.status_code == 200 and not ok.json()["refused"]
    for bad in ("", "   \n ", "x" * (main.MAX_DOCUMENT_CHARS + 1)):
        assert client.post("/ask-document", json={"question": "refund window", "document": bad}).status_code == 422
    assert client.get("/healthz").json()["max_document_chars"] == main.MAX_DOCUMENT_CHARS
    assert "CiteGuard" in client.get("/").text


def test_long_document_reranks_only_the_best_matches():
    seen = []
    chunks = chunk_document("d", "\n\n".join(f"# Part {i}\nfiller text" for i in range(50)) + "\n\n# Last\nthe refund window is 45 days")
    r = search_document("refund window", chunks, lambda q, docs: seen.extend(docs) or _overlap(q, docs))
    assert len(seen) == SETTINGS.document_candidates and "45 days" in r.hits[0].text


# --- load and hostile input -------------------------------------------------------
def test_models_run_one_at_a_time_and_a_full_queue_is_rejected(tmp_path):
    cg = _doc_service(tmp_path)
    release, running, peak = threading.Event(), [], []

    def slow(q, docs):
        running.append(1); peak.append(len(running))
        release.wait(10); running.pop()
        return _overlap(q, docs)

    cg.retriever.rerank = slow
    size = SETTINGS.max_queue
    with ThreadPoolExecutor(size) as pool:
        jobs = [pool.submit(cg.ask_document, "refund window", "The refund window is 45 days.") for _ in range(size)]
        while cg._slots.acquire(blocking=False):  # wait until every job holds a slot
            cg._slots.release(); time.sleep(0.01)
        main.STATE["cg"] = cg
        r = TestClient(main.app).post("/ask-document", json={"question": "refund window", "document": "text"})
        assert r.status_code == 503 and r.headers["retry-after"]
        release.set()
        assert all(not j.result().refused for j in jobs)
    assert max(peak) == 1
    assert not cg.ask_document("refund window", "The refund window is 45 days.").refused  # slots were returned


def test_invalid_input_is_rejected_without_echoing_it(tmp_path):
    main.STATE["cg"] = _doc_service(tmp_path)
    client = TestClient(main.app)
    r = client.post("/ask", content=b'{"question":"ab\\ud800cd"}', headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    r = client.post("/ask-document", json={"question": "x", "document": "private text"})
    assert r.status_code == 422 and "private text" not in r.text and r.json()["detail"][0]["loc"] == ["body", "question"]


def test_cache_survives_many_threads(tmp_path):
    cg = _doc_service(tmp_path)
    cg.ask("backoff base")
    with ThreadPoolExecutor(16) as pool:
        answers = list(pool.map(lambda _: cg.ask("backoff base"), range(300)))
    assert all(a.cached and not a.refused for a in answers)
    assert cg.db.execute("SELECT count(*) FROM query_log").fetchone()[0] == 301


# --- PDFs and folders -------------------------------------------------------------
def make_pdf(pages: list[list[str]], compress: bool = False) -> bytes:
    """A minimal text PDF, one string per printed line."""
    objs = [b"<</Type/Catalog/Pages 2 0 R>>", b"", b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    kids = []
    for lines in pages:
        body = ("BT /F1 12 Tf 14 TL 50 750 Td " + " ".join(f"({l}) Tj T*" for l in lines) + " ET").encode()
        body, how = (zlib.compress(body, 9), b"/Filter/FlateDecode") if compress else (body, b"")
        objs.append(b"<</Length %d%s>>stream\n" % (len(body), how) + body + b"\nendstream")
        objs.append(b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Resources<</Font<</F1 3 0 R>>>>/Contents %d 0 R>>" % len(objs))
        kids.append(b"%d 0 R" % len(objs))
    objs[1] = b"<</Type/Pages/Kids[" + b" ".join(kids) + b"]/Count %d>>" % len(kids)
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj" % i + o + b"endobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return out + b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, xref)


POLICY = make_pdf([["Travel policy", "# not a heading"],
                   ["Employees may book business class when the flight is longer than", "nine hours, and the trip was app-",
                    "roved by a manager at least 14 days in advance."]])


def test_pdf_pages_become_sections_and_wrapped_lines_join():
    p = read_pdf(POLICY)
    assert (p.pages_read, p.pages_total) == (2, 2)
    chunks = chunk_document("policy.pdf", p.text)
    assert [c.section for c in chunks] == ["Page 1", "Page 2"]
    assert "longer than nine hours, and the trip was approved by a manager at least 14 days" in chunks[1].text


def test_pdf_limits_and_unreadable_files():
    many = make_pdf([["Some text on this page."]] * 5)
    assert read_pdf(many, max_chars=90).pages_read == 2
    for data, message in ((b"not a pdf", "couldn't be read"), (POLICY[:200], "couldn't be read"), (make_pdf([[]]), "No text found")):
        with pytest.raises(PdfError, match=message):
            read_pdf(data)


def test_http_pdf_round_trip(tmp_path):
    main.STATE["cg"] = _doc_service(tmp_path)
    client = TestClient(main.app)
    r = client.post("/read-pdf", content=POLICY)
    assert r.status_code == 200 and r.json()["pages_total"] == 2
    a = client.post("/ask-document", json={"question": "manager business class", "document": r.json()["text"], "name": "policy.pdf"}).json()
    assert a["citations"][0]["chunk_id"].startswith("policy.pdf::page-2") and a["sources"][0]["section"] == "Page 2"
    assert client.post("/read-pdf", content=b"nope").status_code == 422
    assert client.post("/read-pdf", content=b"x" * (main.MAX_PDF_BYTES + 1)).status_code == 413


def test_folder_loading_handles_subfolders_types_and_bad_files(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "x.md").write_text("# T { #anchor }\none", encoding="utf-8")
    (tmp_path / "a" / "x.md").write_text("# T\ntwo", encoding="utf-8")
    (tmp_path / "x.txt").write_text("three", encoding="utf-8")
    (tmp_path / "p.pdf").write_bytes(POLICY)
    (tmp_path / "bad.pdf").write_bytes(b"nope")
    chunks = load_folder(str(tmp_path))
    assert {c.doc_id for c in chunks} == {"x", "a/x", "x.txt", "p.pdf"}
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert next(c for c in chunks if c.doc_id == "x").section == "T"


def test_reindexing_clears_cached_answers(tmp_path):
    cg = _doc_service(tmp_path)
    cg.ask("backoff base")
    write_sqlite(cg.db, chunk_markdown("d", "# New\ntext"))
    assert not cg.ask("backoff base").cached


def test_pdf_page_that_unpacks_to_something_huge_is_skipped_and_reported():
    huge = ["hello world"] * 100_000  # 1.8 MB from a few KB
    with pytest.raises(PdfError, match="too complex"):
        read_pdf(make_pdf([huge], compress=True))
    p = read_pdf(make_pdf([huge, ["A normal page."]], compress=True))
    assert (p.pages_read, p.pages_failed) == (2, 1) and "A normal page." in p.text


# --- offline answerer with a reranker ----------------------------------------------
def test_offline_answer_picks_the_best_scoring_span_and_can_refuse():
    hits = [Hit("a", "[A]\nCookies and cookies and wildcard cookies. Something else entirely here.", 0.9),
            Hit("b", "[B]\nA wildcard is allowed. But it excludes credentials such as cookies.", 0.8)]
    prefer = lambda q, docs: [0.9 if d.startswith("A wildcard is allowed. But it excludes") else 0.05 for d in docs]
    out = json.loads(ExtractiveGenerator(prefer).generate("wildcard cookies", hits)[0])
    assert out["citations"] == [{"chunk_id": "b", "quote": "A wildcard is allowed. But it excludes credentials such as cookies."}]
    assert json.loads(ExtractiveGenerator(lambda q, d: [0.01] * len(d)).generate("wildcard", hits)[0])["refused"]


def test_spans_are_verbatim_and_bounded():
    text = "[S]\nFirst sentence is here. " + "long words " * 80 + "end.\n\n| not | a table |\nLast line of the text."
    got = spans(text)
    assert got and all(len(s) <= 400 and quote_ok(s, text) for s in got)
