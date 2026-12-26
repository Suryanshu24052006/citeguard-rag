"""Single source of tunables. Every number here is a measurable trade-off; change it, re-run evals."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(path: str = ".env") -> None:
    """Minimal .env reader; real environment variables always win."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


@dataclass(frozen=True, slots=True)
class Settings:
    db_path: str = os.getenv("CG_DB", "data/citeguard.sqlite")
    qdrant_path: str = os.getenv("CG_QDRANT", "data/qdrant")
    collection: str = "chunks"
    backend: str = os.getenv("CG_BACKEND", "torch")  # "torch" (sentence-transformers) | "onnx" (fastembed, low RAM)
    embed_model: str = os.getenv("CG_EMBED", "BAAI/bge-large-en-v1.5")      # 335M, 1024-d
    rerank_model: str = os.getenv("CG_RERANK", "BAAI/bge-reranker-v2-m3")   # 568M cross-encoder
    llm_model: str = os.getenv("CG_LLM", "openai/gpt-oss-120b")             # strict JSON-schema decoding on Groq
    reasoning_effort: str = os.getenv("CG_REASONING", "low")
    candidates: int = 20          # per-retriever depth before RRF
    rrf_k: int = 60               # standard RRF constant (Cormack et al., 2009)
    top_k: int = 5                # chunks sent to the LLM
    refuse_below: float = float(os.getenv("CG_REFUSE", "0.47"))  # best chunk prob; tune per reranker with evals
    max_context_tokens: int = 1500
    max_output_tokens: int = 1024  # gpt-oss reasoning tokens count against this budget
    chunk_max_tokens: int = 350
    # Supplied documents are chunked and reranked on every question, so both limits bound latency on a small CPU.
    document_chunk_tokens: int = 120
    document_candidates: int = 8
    max_queue: int = 8            # uncached questions running or waiting; beyond this /ask returns 503
    min_quote_chars: int = 20


SETTINGS = Settings()


def approx_tokens(text: str) -> int:
    """~4 chars/token for English technical text; avoids a tokenizer dependency on the hot path."""
    return max(1, len(text) // 4)
