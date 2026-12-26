"""CiteGuard on real documentation: 100 questions about the FastAPI tutorial and deployment docs.

  python -m evals.real_docs                      # fetch, index, evaluate (several minutes on a laptop)
  GROQ_API_KEY=... python -m evals.real_docs --generator groq

Each answerable question has an `expect` pattern: the fact a correct answer must quote. That is stricter than
"cites the right section". The docs are fetched at a fixed commit, not stored in this repo.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.getenv("CG_REAL_DIR", ROOT / "data" / "external"))
REPO, COMMIT = "https://github.com/fastapi/fastapi", "a2041abbd9a840b67d3e0567852ac548303bbdde"  # 0.168.5, MIT
GOLDEN = Path(__file__).with_name("fastapi_golden.jsonl")
OUT = Path(__file__).with_name("real_docs_results.md")
FOLDERS = ("tutorial", "deployment")


def fetch() -> Path:
    src = WORK / "fastapi"
    docs = src / "docs" / "en" / "docs"
    if not docs.exists():
        src.mkdir(parents=True, exist_ok=True)
        git = lambda *a: subprocess.run(["git", "-C", str(src), "-c", "core.longpaths=true", *a], check=True)
        git("init", "-q")
        git("sparse-checkout", "set", *[f"docs/en/docs/{f}" for f in FOLDERS])
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", REPO, COMMIT)
        git("checkout", "-q", "FETCH_HEAD")
    return docs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", choices=["extractive", "groq"], default="extractive")
    generator = ap.parse_args().generator

    docs = fetch()
    os.environ["CG_DB"], os.environ["CG_QDRANT"] = str(WORK / "fastapi.sqlite"), str(WORK / "qdrant")  # before importing Settings
    from citeguard.api.generate import ExtractiveGenerator, GroqGenerator
    from citeguard.api.service import CiteGuard
    from citeguard.config import SETTINGS
    from citeguard.ingest.index import connect, load_folder, write_qdrant, write_sqlite
    from citeguard.retrieve.pipeline import Hit, Retrieval, Retriever
    from citeguard.verify.citations import LLMAnswer, normalize, quote_ok

    chunks = [c for c in load_folder(str(docs)) if c.doc_id.split("/")[0] in FOLDERS]
    golden = [json.loads(l) for l in GOLDEN.read_text(encoding="utf-8").splitlines() if l.strip()]
    text = {c.chunk_id: normalize(c.text) for c in chunks}
    for g in golden:  # a label nothing can satisfy would silently count against every system
        if g["answerable"]:
            assert any(cid.startswith(g["doc"] + "::") and re.search(g["expect"], t) for cid, t in text.items()), g["id"]

    db = connect()
    have = {r[0]: r[1] for r in db.execute("SELECT chunk_id, text FROM chunks")}
    if have != {c.chunk_id: c.text for c in chunks} or not Path(SETTINGS.qdrant_path).exists():
        t0 = time.time()
        write_sqlite(db, chunks)
        write_qdrant(chunks)
        print(f"indexed {len(chunks)} chunks in {time.time() - t0:.0f} s", flush=True)

    # Retrieval is the slow part, so it is saved per question; delete the file to run it again.
    s = SETTINGS
    saved = WORK / f"retrieval-{s.embed_model}-{s.rerank_model}-{s.candidates}-{s.chunk_max_tokens}.json".replace("/", "_")
    cache = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else {}
    retriever = Retriever(db)
    for i, g in enumerate(golden):
        if g["question"] in cache:
            continue
        t0 = time.time()
        r = retriever.search(g["question"])
        ms = (time.time() - t0) * 1e3
        b = retriever.search_dense_baseline(g["question"])
        cache[g["question"]] = {"ms": ms, "top": r.top_score, "hits": [[h.chunk_id, h.score] for h in r.hits],
                                "base": [h.chunk_id for h in b.hits]}
        saved.write_text(json.dumps(cache), encoding="utf-8")
        if i % 10 == 0:
            print(f"{i + 1}/{len(golden)}", flush=True)

    gen = GroqGenerator() if generator == "groq" else ExtractiveGenerator()
    cg = CiteGuard(db, retriever, gen)
    raw_text = {c.chunk_id: c.text for c in chunks}
    rows = []
    for g in golden:
        c, q = cache[g["question"]], g["question"]
        fact = lambda quotes: any(re.search(g["expect"], normalize(x)) for x in quotes) if g["answerable"] else False
        found = lambda ids: g["answerable"] and any(re.search(g["expect"], text[i]) for i in ids)
        hits = [Hit(i, raw_text[i], p) for i, p in c["hits"]]
        a = cg.answer_from(q, Retrieval(hits, c["top"] < s.refuse_below, c["top"]))
        base_hits = [Hit(i, raw_text[i], 0.0) for i in c["base"]]
        raw, _ = gen.generate(q, base_hits)
        try:
            b = LLMAnswer.model_validate_json(raw)
            good = [x.quote for x in b.citations if x.chunk_id in raw_text and quote_ok(x.quote, raw_text[x.chunk_id])]
            base = (b.refused, fact(good))
        except ValueError:
            base = (False, False)
        rows.append({"g": g, "top": c["top"], "ms": c["ms"], "cg": (a.refused, fact([x.quote for x in a.citations])),
                     "base": base, "found_cg": found([h.chunk_id for h in hits]), "found_base": found(c["base"]),
                     "answer": a.answer, "reason": a.reason})

    yes, no = [r for r in rows if r["g"]["answerable"]], [r for r in rows if not r["g"]["answerable"]]
    pct = lambda xs: f"{mean(xs):.0%}"
    table = [
        ("Passage with the fact is in the top 5", pct(r["found_base"] for r in yes), pct(r["found_cg"] for r in yes)),
        ("Answer quotes the expected fact", pct(r["base"][1] for r in yes), pct(r["cg"][1] for r in yes)),
        ("Answerable questions refused", pct(r["base"][0] for r in yes), pct(r["cg"][0] for r in yes)),
        ("Out-of-scope questions refused", pct(r["base"][0] for r in no), pct(r["cg"][0] for r in no)),
    ]
    md = ["# FastAPI docs evaluation\n",
          f"{len(yes)} answerable and {len(no)} out-of-scope questions over {len(chunks)} chunks from the FastAPI 0.168.5 "
          f"tutorial and deployment docs. Generator: {generator}. Models: `{s.embed_model}`, `{s.rerank_model}`, cutoff {s.refuse_below}.\n",
          "| Metric | Baseline | CiteGuard |", "|---|---|---|", *[f"| {a} | {b} | {c} |" for a, b, c in table], "",
          f"Median search time: {median(r['ms'] for r in rows):.0f} ms on a laptop.\n",
          "| ID | Question | Top score | Result |", "|---|---|---|---|"]
    for r in rows:
        refused, ok = r["cg"]
        result = ("✅ refused" if refused else "❌ answered") if not r["g"]["answerable"] else \
            "✅ correct fact" if ok else "❌ refused" if refused else \
            "❌ wrong quote, right passage found" if r["found_cg"] else "❌ passage not found"
        md.append(f"| {r['g']['id']} | {r['g']['question']} | {r['top']:.3f} | {result} |")
    OUT.write_text("\n".join(md) + "\n", encoding="utf-8")
    (WORK / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    print("\n".join(" | ".join(t) for t in table))


if __name__ == "__main__":
    main()
