# CiteGuard RAG

Question answering over technical documentation that **either answers with verbatim-verified citations or refuses**. No answer reaches the user unless every citation it shows is copied word for word from a retrieved source chunk.

- **Hybrid retrieval:** SQLite FTS5 (BM25) + Qdrant dense search (BGE), fused with Reciprocal Rank Fusion
- **Cross-encoder reranking** with `bge-reranker-v2-m3`
- **Deterministic refusal:** off-topic questions are rejected *before* the LLM runs (0 tokens spent)
- **Citation verification** with Pydantic v2 + rapidfuzz: no LLM-as-judge
- **Stage-separated evals:** retrieval, grounding, refusal and cost measured independently against a baseline

## Architecture

```
question ─► SQLite cache hit? ──────────────────────────────────────────────► cached answer
               │ miss
               ├─► FTS5 BM25 (top 20) ──┐
               └─► Qdrant BGE (top 20) ─┴─► RRF (k=60) ─► bge-reranker-v2-m3
                                                              │
                                   best score < 0.35 ? ───────┴──► REFUSE (no LLM call)
                                                              │ no
                                      top 5 chunks, ≤ 1,500 context tokens
                                                              │
                                Groq gpt-oss-120b, strict JSON schema output
                                                              │
                     Pydantic parse ─► every quote must fuzzy-match its cited chunk (≥ 90)
                                                              │
                                   0 verified citations ? ──► REFUSE
                                                              │
                                               answer + verified citations
```

## Quickstart

```bash
git clone <this-repo> && cd citeguard-rag
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                                    # add your GROQ_API_KEY

pytest                                                  # 14 fast tests, no downloads
python -m citeguard.ingest.index data/corpus            # build BM25 + vector indexes
uvicorn citeguard.api.main:app --reload                 # http://127.0.0.1:8000/docs
```

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "How long are dead-lettered messages kept?"}'
```

Without `GROQ_API_KEY` the service falls back to a deterministic extractive generator, so it runs fully offline.

### Docker

```bash
docker build -t citeguard .
docker run -p 7860:7860 -e GROQ_API_KEY=... citeguard
```

Models and indexes are baked into the image at build time, so cold starts download nothing. The same image runs on Hugging Face Spaces, Render or Fly.io.

## Evaluation

```bash
python -m evals.run_eval                     # baseline vs CiteGuard (offline generator)
python -m evals.run_eval --generator groq    # with the real LLM
python -m evals.sweep                        # every embedder x reranker (x LLM) combination
```

The golden set (`evals/golden.jsonl`) has 25 questions: 20 answerable, each labelled with its gold doc section, and 5 out of scope.

| Stage | Metric | Definition |
|---|---|---|
| Retrieval | Recall@5 | Answerable questions with ≥ 1 gold section among the chunks sent to the LLM |
| Grounding | Citation Accuracy | Answerable questions answered with every shown citation verified **and** ≥ 1 in a gold section |
| Decision | Refusal Accuracy | All questions where `refused == not answerable` |
| Cost | Tokens/Query | Mean LLM tokens (0 for gated refusals and cache hits) |

**Baseline** = dense top-5 only: no BM25, no reranker, no refusal gate, no verification, no token cap.

The sweep compares `bge-small-en-v1.5` / `bge-large-en-v1.5` / `bge-m3` embedders against `bge-reranker-base` / `-large` / `-v2-m3` rerankers, plus `gpt-oss-120b` / `gpt-oss-20b` / `qwen3.8-27b` when a Groq key is set. It also reports refusal accuracy at each candidate threshold, so the cutoff is picked from data.

## Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| BM25 + dense, fused with RRF | BM25 nails exact tokens (`E_LEASE_EXPIRED`, `tls.verify`); dense handles paraphrase. RRF needs no score calibration. | Two indexes to keep in sync |
| Rerank 20 fused candidates | Sharper top-5 and a usable relevance score for the refusal gate | ~20 cross-encoder passes per query |
| Refuse when `sigmoid(top logit) < 0.35` | Decided before generation: off-topic queries cost nothing and cannot be hallucinated | Threshold is corpus-specific; tune with the sweep |
| Verbatim quote check (`partial_ratio ≥ 90`, ≥ 20 chars, chunk must be in context) | Deterministic, auditable, free | Rejects correct but paraphrased citations |
| Drop unverified citations; none left → refuse | Users never see an unsupported citation | Some correct answers become refusals |
| Strict JSON-schema decoding + Pydantic re-validation | Output is always parseable; length limits still enforced | Ties generation to models that support strict mode |
| 1,500-token context cap | Bounded cost and latency | Long multi-section answers may lose context |
| SQLite cache keyed on normalized question + settings fingerprint | Repeat queries skip retrieval and the LLM; any config change invalidates entries | No near-duplicate (semantic) cache hits |
| Layout-aware chunking | Code fences and tables are never split; each chunk carries its heading path | Very large sections produce uneven chunk sizes |

## Project layout

```
citeguard/
  config.py              # all tunables; reads .env
  ingest/chunk.py        # layout-aware Markdown chunker
  ingest/index.py        # SQLite FTS5 + Qdrant indexes, cache and log tables
  retrieve/pipeline.py   # BM25 + dense + RRF + rerank + refusal + token cap
  verify/citations.py    # Pydantic contract + deterministic citation verifier
  api/generate.py        # Groq generator | offline extractive generator
  api/service.py         # cache → retrieve → gate → generate → verify → log
  api/main.py            # FastAPI: POST /ask, GET /healthz
evals/
  golden.jsonl           # 25-question golden set
  run_eval.py            # baseline vs CiteGuard
  sweep.py               # model sweep
data/corpus/             # sample docs for a fictional message broker ("Ferrule")
tests/test_core.py
Dockerfile
```

## Research & references

| Source | Idea | Where it shows up |
|---|---|---|
| **mmRAG**: Xu et al., arXiv:2505.11180 (2025) | Evaluate routing, retrieval and generation separately rather than end-to-end only; pair BM25 with dense BGE embeddings | `evals/run_eval.py` reports Recall@5, Citation Accuracy and Refusal Accuracy as independent metrics; `retrieve/pipeline.py` fuses FTS5 BM25 with BGE dense search |
| **Multimodal-RAG-Survey**: github.com/llm-lab-org/Multimodal-RAG-Survey | Layout-aware chunking for complex technical documents | `ingest/chunk.py` splits on heading hierarchy, keeps code fences and tables atomic, and prefixes chunks with their section path |

Cross-source conflict resolution, also covered by the survey, is not yet implemented.
