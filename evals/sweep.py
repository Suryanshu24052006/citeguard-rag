"""Model sweep: every embedder x reranker (x Groq LLM when GROQ_API_KEY is set) on the golden set.

  python -m evals.sweep                     # retrieval + offline extractive generation
  GROQ_API_KEY=... python -m evals.sweep    # also sweeps LLMs

Writes evals/sweep.json. Each embedder gets its own Qdrant dir so indexes never collide.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from itertools import product
from pathlib import Path

from citeguard.config import SETTINGS

EMBEDDERS = ["BAAI/bge-small-en-v1.5", "BAAI/bge-large-en-v1.5", "BAAI/bge-m3"]
RERANKERS = ["BAAI/bge-reranker-base", "BAAI/bge-reranker-large", "BAAI/bge-reranker-v2-m3"]
LLMS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]


def main() -> None:
    from citeguard.api.generate import ExtractiveGenerator, GroqGenerator
    from citeguard.api.service import CiteGuard
    from citeguard.ingest.chunk import chunk_markdown
    from citeguard.ingest.index import connect, write_qdrant, write_sqlite
    from citeguard.retrieve.pipeline import Retriever
    from evals.run_eval import GOLDEN, Row, score, threshold_sweep

    chunks = [c for p in sorted(Path("data/corpus").glob("*.md"))
              for c in chunk_markdown(p.stem, p.read_text(encoding="utf-8"))]
    db = connect()
    write_sqlite(db, chunks)
    golden = [json.loads(l) for l in GOLDEN.read_text(encoding="utf-8").splitlines() if l.strip()]
    llms = LLMS if os.getenv("GROQ_API_KEY") else ["extractive"]

    results = []
    for emb in EMBEDDERS:
        s_emb = replace(SETTINGS, embed_model=emb, qdrant_path=f"{SETTINGS.qdrant_path}-{emb.split('/')[-1]}")
        write_qdrant(chunks, s_emb)
        retr = None
        for rr in RERANKERS:
            s = replace(s_emb, rerank_model=rr)
            if retr is None:
                retr = Retriever(db, s)
            else:  # reuse embedder + Qdrant handle, swap only the cross-encoder
                from sentence_transformers import CrossEncoder
                retr.s, retr.rerank = s, CrossEncoder(rr, max_length=512)
            retrievals = {g["id"]: retr.search(g["question"]) for g in golden}  # retrieval is LLM-independent
            for llm in llms:
                s_llm = replace(s, llm_model=llm if llm != "extractive" else s.llm_model)
                gen = ExtractiveGenerator() if llm == "extractive" else GroqGenerator(s_llm)
                cg = CiteGuard(db, retr, gen, s_llm)
                rows = []
                for g in golden:
                    r = retrievals[g["id"]]
                    a = cg.answer_from(g["question"], r)
                    rows.append(Row(g["id"], g["answerable"], g["relevant"], [h.chunk_id for h in r.hits],
                                    a.refused, [(c.chunk_id, True) for c in a.citations], a.tokens, r.top_score))
                res = {"embedder": emb, "reranker": rr, "llm": llm, **score(rows), "gate_sweep": threshold_sweep(rows)}
                results.append(res)
                print(json.dumps({k: v for k, v in res.items() if k != "gate_sweep"}), "| gate:", res["gate_sweep"], flush=True)
        retr.qd.close()

    Path("evals/sweep.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
