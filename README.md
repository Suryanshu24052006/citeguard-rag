<p align="center"><img src="docs/banner.png" alt="CiteGuard: answers with an exact quote, or no answer" width="100%"></p>

<p align="center">
  <a href="https://citeguard-rag-xjrp.onrender.com"><b>Try the live demo</b></a> ·
  <a href="#use-it-on-your-docs">Use it on your docs</a> ·
  <a href="https://citeguard-rag-xjrp.onrender.com/docs">API docs</a> ·
  <a href="evals/live_results.md">Live test report</a>
</p>

[![CI](https://github.com/Suryanshu24052006/citeguard-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Suryanshu24052006/citeguard-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11+-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow)](LICENSE)

# CiteGuard RAG

Most RAG demos will answer anything, with citations that may not say what the answer claims. CiteGuard makes two guarantees, both enforced in code rather than in a prompt:

1. **Every quote shown is exact.** It must match the passage it cites, ignoring only spacing, capitals and quote style. Any number in the answer must also appear in a quote. If no quote survives, the answer is withheld.
2. **Unsupported questions are refused early.** If no passage scores above a relevance cutoff, no language model is called.

![An answer with its quote highlighted in the source passage](docs/demo-answer.png)

| Ask about your own document | See why a question was refused |
|---|---|
| ![Asking about a pasted returns policy, in dark mode](docs/demo-own-document.png) | ![A refusal with passage scores below the cutoff](docs/demo-refusal.png) |

<sub>The demo runs on Render's free tier: the first request after 15 idle minutes takes about a minute while it wakes up.</sub>

## Use it on your docs

**One document, no setup.** Open the [demo](https://citeguard-rag-xjrp.onrender.com), choose **Your document**, and paste text or open a PDF, `.md` or `.txt` file (up to 200,000 characters, or a 5 MB PDF). Citations from a PDF name the page. Or call the API:

```bash
curl https://citeguard-rag-xjrp.onrender.com/ask-document \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the refund window?", "document": "# Refunds\nThe refund window is 45 days from delivery."}'
```

For a PDF, send the file to `/read-pdf` first and pass on the `text` it returns:

```bash
curl https://citeguard-rag-xjrp.onrender.com/read-pdf --data-binary @handbook.pdf
```

CiteGuard doesn't store or log the document or the question. If the server has a Groq key, the most relevant passages are sent to Groq to write the answer.

**A folder of docs.** Follow the [quickstart](#quickstart) and point the indexer at a folder of Markdown, text and PDF files (subfolders included):

```bash
python -m citeguard.ingest.index path/to/your/docs
```

The refusal cutoff was tuned on the sample docs. For your own, write a few questions in `evals/golden.jsonl` and run `python -m evals.run_eval` to choose one. Scanned PDFs need text recognition (OCR) first.

## Results

### On real documentation

165 questions about the [FastAPI docs](https://fastapi.tiangolo.com) (60 pages, 680 chunks). An answer counts only if its quote contains the expected fact. These are the 115 questions that were **not** used to tune anything:

| Metric | Plain RAG (dense top 5) | CiteGuard |
|---|---|---|
| Passage with the fact is in the top 5 | 89% | **96%** |
| Answer quotes the expected fact | 42% | **67%** |
| Out-of-scope questions refused | 0% | **88%** |
| Answerable questions wrongly refused | 0% | 7% |

Search is strong; choosing the right sentence is the weak spot. These answers come from the offline answerer, which can only copy one or two sentences. It has not been measured with the Groq model yet: `GROQ_API_KEY=... python -m evals.real_docs --generator groq`. All questions and misses: [evals/real_docs_results.md](evals/real_docs_results.md).

### On the sample docs

Measured on a 25-question golden set (20 answerable, each labelled with its gold doc section, plus 5 out of scope), comparing against a naive RAG baseline (dense top-5 only: no BM25, reranker, gate or verification).

| Metric | Baseline | CiteGuard | Deployed v1.0.0 (live, over HTTP) |
|---|---|---|---|
| Refusal accuracy | 80% | **96%** | **96%** |
| Citation accuracy | 95% | **100%** | **100%** |
| Prompt tokens / query | 576 | **515 (−11%)** | 477 |
| Latency p50 | – | 0.4 s (laptop) | 4.0 s (free 0.1-CPU tier) |

Also measured with the offline answerer. Numbers are for the free-tier lite models (`bge-small-en-v1.5` + `ms-marco-MiniLM-L-6-v2`). With the full models (`bge-large-en-v1.5` + `bge-reranker-v2-m3`) the refusal gate separates **all 25** questions. Full per-question results: [evals/live_results.md](evals/live_results.md).

*Honest caveats:* the sample corpus is small (16 chunks), so Recall@5 is saturated at 100% for both systems. The one live miss is "Does Ferrule support message priorities?", which the small reranker scores as relevant (0.93). The checks catch altered quotes and unsupported digits, not every wrong claim: a number written as a word, or a true quote that is misread, can still get through.

## How it works

[![Animated 3D diagram of how CiteGuard works](docs/how-it-works-3d.webp)](https://suryanshu24052006.github.io/Suryanshu24052006/#citeguard)

<sub>Click the diagram to rotate it in 3D.</sub>

```mermaid
flowchart TD
    Q[Question] --> C{Cached?}
    C -- yes --> A
    C -- no --> K[Keyword search<br/>SQLite FTS5 BM25]
    C -- no --> D[Meaning search<br/>Qdrant + BGE]
    K --> F[Rank fusion]
    D --> F
    F --> R[Cross-encoder scores each passage]
    R --> G{Best score above cutoff?}
    G -- no --> X[Refuse, 0 tokens]
    G -- yes --> L[LLM drafts answer and quotes as strict JSON]
    L --> V{Quotes exact and<br/>numbers supported?}
    V -- no --> X2[Refuse]
    V -- yes --> A[Answer with citations]
```

For a document you supply, keyword search picks up to 8 passages in memory and the rest of the path is the same, without the cache.

**Stack:** Python 3.11 · FastAPI · Pydantic v2 · SQLite FTS5 · Qdrant (local) · pypdf · BGE embeddings · cross-encoder rerankers (sentence-transformers or ONNX via fastembed) · Groq (`gpt-oss-120b`) · pytest · Docker · GitHub Actions · Render

## Engineering highlights

- **Hybrid retrieval.** BM25 catches exact tokens such as `E_LEASE_EXPIRED` or `tls.verify`; dense search catches paraphrases. RRF fuses the two rankings without score calibration.
- **Layout-aware chunking.** Chunks follow the heading hierarchy, code fences are never split, and Markdown tables are rewritten row by row as `Column: value` text. That last change raised the reranker score of a table-only answer from 0.001 to 0.80.
- **Data-driven refusal threshold.** The eval reports refusal accuracy at each candidate cutoff, so the threshold is chosen from the measured score gap between answerable and out-of-scope questions, per reranker.
- **Found and fixed a silent scoring bug.** The cross-encoder library already applied a sigmoid; applying a second one squashed every score into 0.50–0.73 and quietly disabled the refusal gate. It surfaced because the per-question scores clustered at exactly sigmoid(0) and sigmoid(1).
- **Found and fixed a citation loophole.** Fuzzy matching at 90% accepted "retained for 90 days" as a quote of "retained for 14 days". Quotes must now match exactly, and tests cover changed numbers, added words and quotes cut inside a number.
- **Offline answers chosen by the reranker.** Without an LLM key, the cross-encoder scores every one- or two-sentence span of the best passages. Compared with picking the sentence that shares the most words, correct answers rose from 40% to 60% on 50 questions written after the design was fixed, and stayed at 75% on the 40 held-out ones.
- **Hostile PDFs are contained.** A 60 KB file that unpacks to 20 MB used 301 MB of memory; each stream is now capped at 1 MB, and pages that could not be read are reported.
- **Stress tested, then fixed.** With 20 simultaneous users, memory reached 842 MB, over the free tier's 512 MB, and a shared SQLite connection could fail under load. Models now run one question at a time behind a short queue, and database access is guarded. The same test, now with PDFs, handled 6,839 requests with no failures at a 420 MB peak on a laptop; 70% of them got a quick "busy, try again" (HTTP 503) by design.
- **Two deployment profiles.** `torch` runs the full models (~4 GB RAM). `onnx` swaps PyTorch for ONNX Runtime and runs in a measured **411 MB peak**, which fits a free 512 MB instance.
- **Deterministic and testable.** The verifier, gate and cache are pure logic covered by 39 unit tests that run in seconds, with no model downloads.
- **Cost controls.** 1,500-token context cap, pre-LLM refusal, and a SQLite cache keyed on the normalized question plus a fingerprint of all settings, so any config change invalidates stale answers.

## Testing

Four layers, each runnable on its own:

| Layer | What it checks | How |
|---|---|---|
| **Unit tests** (39, run in CI) | Chunker keeps code and tables whole · golden labels match the corpus · RRF, FTS5 query escaping and token cap · verifier accepts verbatim quotes and rejects altered, too-short, wrong-chunk and schema-invalid ones · low-score questions refuse with **zero** LLM calls · cache hits skip retrieval and the LLM · supplied documents are never stored · HTTP limits · one model run at a time, 503 when the queue is full · PDF pages, limits and damaged files · metric definitions | `pytest` |
| **Offline eval** | Baseline vs CiteGuard on the 25-question golden set; refusal accuracy at each candidate threshold | `python -m evals.run_eval` |
| **Real-docs eval** | 165 questions over the FastAPI docs, split into tuning, held-out and fresh sets | `python -m evals.real_docs` → [report](evals/real_docs_results.md) |
| **Live black-box test** | The deployed service over HTTP: accuracy, latency p50/p95, tokens | `python -m evals.live_test <url>` → [report](evals/live_results.md) |

## Quickstart

```bash
git clone https://github.com/Suryanshu24052006/citeguard-rag && cd citeguard-rag
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[onnx,dev]"                           # or ".[torch,dev]" for the full models
cp .env.example .env                                   # optional: add GROQ_API_KEY

pytest                                                 # 39 unit tests
python -m citeguard.ingest.index data/corpus           # build BM25 + vector indexes
uvicorn citeguard.api.main:app --reload                # demo at http://127.0.0.1:8000
```

Without `GROQ_API_KEY`, answers come from a deterministic extractive generator, so everything runs offline.

```bash
python -m evals.run_eval                               # baseline vs CiteGuard
python -m evals.live_test https://<your-deployment>    # black-box test over HTTP
python -m evals.sweep                                  # every embedder x reranker (x LLM) combination
docker build -t citeguard . && docker run -p 7860:7860 citeguard
```

## Project layout

```
citeguard/
  config.py              # every tunable in one place; reads .env
  ingest/chunk.py        # layout-aware Markdown chunker
  ingest/pdf.py          # PDF text with page numbers, size and memory limits
  ingest/index.py        # SQLite FTS5 + Qdrant indexes, cache and log tables
  retrieve/pipeline.py   # BM25 + dense + RRF + rerank + refusal gate + token cap
  verify/citations.py    # Pydantic contract + deterministic citation verifier
  api/generate.py        # Groq generator | offline extractive generator
  api/service.py         # cache → retrieve → gate → generate → verify → log
  api/main.py            # FastAPI: POST /ask, POST /ask-document, POST /read-pdf, GET /healthz
  api/static/index.html  # demo page
evals/                   # golden set, offline eval, model sweep, live HTTP test
data/corpus/             # sample docs for a fictional message broker ("Ferrule")
tests/                   # unit tests (run in CI)
Dockerfile · render.yaml # free-tier deployment
```

## Research & references

| Source | Idea | Where it shows up |
|---|---|---|
| **mmRAG**: Xu et al., arXiv:2505.11180 (2025) | Evaluate routing, retrieval and generation separately rather than end-to-end only; pair BM25 with dense BGE embeddings | Separate Recall@5, citation-accuracy and refusal-accuracy metrics in `evals/`; FTS5 BM25 fused with BGE dense search |
| **Multimodal-RAG-Survey**: github.com/llm-lab-org/Multimodal-RAG-Survey | Layout-aware chunking for complex technical documents | Heading-aware chunks, atomic code fences, row-wise table linearization in `ingest/chunk.py` |

Not yet implemented: cross-source conflict resolution, and OCR for scanned PDFs.

## License

[MIT](LICENSE) © 2026 Suryanshu Gautam Chandel
