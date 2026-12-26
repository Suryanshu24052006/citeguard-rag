"""Baseline vs CiteGuard on the golden set. Stage-separated metrics (retrieval / grounding / decision / cost).

  python -m evals.run_eval                      # offline, deterministic ExtractiveGenerator
  GROQ_API_KEY=... python -m evals.run_eval --generator groq

Baseline  = dense top-5, no BM25, no rerank, no refusal gate, no verification, no token cap.
CiteGuard = full pipeline (cache disabled so every query pays its true cost).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean

from pydantic import ValidationError

from citeguard.verify.citations import LLMAnswer, quote_ok

GOLDEN = Path(__file__).with_name("golden.jsonl")


@dataclass(slots=True)
class Row:
    qid: str
    answerable: bool
    relevant: list[str]
    retrieved: list[str]
    refused: bool
    citations: list[tuple[str, bool]] = field(default_factory=list)  # (chunk_id, verified)
    tokens: int = 0
    top_score: float = 0.0


def threshold_sweep(rows: list[Row], grid: tuple[float, ...] = (0.05, 0.1, 0.2, 0.35, 0.5, 0.7)) -> dict[str, float]:
    """Refusal accuracy of the gate alone at each cutoff: pick the threshold from data, not vibes."""
    return {f"{t:.2f}": round(mean((r.top_score < t) == (not r.answerable) for r in rows), 3) for t in grid}


def section(chunk_id: str) -> str:
    return chunk_id.rsplit("::", 1)[0]


def recall_at_5(rows: list[Row]) -> float:
    ans = [r for r in rows if r.answerable]
    return mean(any(section(c) in r.relevant for c in r.retrieved[:5]) for r in ans) if ans else 0.0


def citation_accuracy(rows: list[Row]) -> float:
    """Answerable question counts as correct iff answered, every shown citation is verbatim-verified,
    and at least one verified citation lands in a gold-relevant section."""
    def ok(r: Row) -> bool:
        return (not r.refused and bool(r.citations) and all(v for _, v in r.citations)
                and any(v and section(c) in r.relevant for c, v in r.citations))
    ans = [r for r in rows if r.answerable]
    return mean(ok(r) for r in ans) if ans else 0.0


def refusal_accuracy(rows: list[Row]) -> float:
    return mean(r.refused == (not r.answerable) for r in rows) if rows else 0.0


def tokens_per_query(rows: list[Row]) -> float:
    return mean(r.tokens for r in rows) if rows else 0.0


METRICS = {"Recall@5": recall_at_5, "Citation Acc": citation_accuracy,
           "Refusal Acc": refusal_accuracy, "Tokens/Query": tokens_per_query}


def score(rows: list[Row]) -> dict[str, float]:
    return {name: round(fn(rows), 3) for name, fn in METRICS.items()}


def run(generator: str) -> dict[str, dict[str, float]]:
    from citeguard.api.generate import ExtractiveGenerator, GroqGenerator
    from citeguard.api.service import CiteGuard
    from citeguard.ingest.index import connect
    from citeguard.retrieve.pipeline import Retriever

    db = connect()
    retriever = Retriever(db)
    gen = GroqGenerator() if generator == "groq" else ExtractiveGenerator()
    cg = CiteGuard(db, retriever, gen if generator == "groq" else ExtractiveGenerator(retriever.rerank))
    golden = [json.loads(l) for l in GOLDEN.read_text(encoding="utf-8").splitlines() if l.strip()]

    base_rows, cg_rows = [], []
    for g in golden:
        q, meta = g["question"], (g["id"], g["answerable"], g["relevant"])

        b = retriever.search_dense_baseline(q)
        raw, tok = gen.generate(q, b.hits)
        ctx = {h.chunk_id: h.text for h in b.hits}
        try:
            out = LLMAnswer.model_validate_json(raw)
            cites = [(c.chunk_id, c.chunk_id in ctx and quote_ok(c.quote, ctx[c.chunk_id])) for c in out.citations]
            base_rows.append(Row(*meta, [h.chunk_id for h in b.hits], out.refused, cites, tok))
        except ValidationError:
            base_rows.append(Row(*meta, [h.chunk_id for h in b.hits], False, [], tok))  # malformed = unsupported answer

        r = retriever.search(q)
        a = cg.answer_from(q, r)
        cg_rows.append(Row(*meta, [h.chunk_id for h in r.hits], a.refused, [(c.chunk_id, True) for c in a.citations], a.tokens, r.top_score))

    results = {"baseline": score(base_rows), "citeguard": score(cg_rows)}
    print("gate-only refusal acc by threshold:", threshold_sweep(cg_rows))
    print("top scores:", {r.qid: round(r.top_score, 3) for r in cg_rows})
    out_dir = Path(__file__).parent
    (out_dir / "results.json").write_text(json.dumps(
        {"generator": generator, **results,
         "rows": {"baseline": [asdict(x) for x in base_rows], "citeguard": [asdict(x) for x in cg_rows]}}, indent=2))
    return results


def print_table(res: dict[str, dict[str, float]]) -> None:
    print(f"{'metric':<14}{'baseline':>10}{'citeguard':>11}")
    for m in METRICS:
        print(f"{m:<14}{res['baseline'][m]:>10}{res['citeguard'][m]:>11}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", choices=["extractive", "groq"], default="extractive")
    print_table(run(ap.parse_args().generator))
