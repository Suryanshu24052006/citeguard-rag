"""Core loop: FTS5 BM25 + dense BGE -> RRF -> cross-encoder rerank -> deterministic refusal -> token-capped context."""
from __future__ import annotations

import math
import os
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass

from citeguard.config import SETTINGS, Settings, approx_tokens
from citeguard.ingest.chunk import Chunk


BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # BGE v1.5 asymmetric retrieval


@dataclass(frozen=True, slots=True)
class Hit:
    chunk_id: str
    text: str
    score: float  # sigmoid(reranker logit) in [0, 1]; RRF score for the dense-only baseline


@dataclass(frozen=True, slots=True)
class Retrieval:
    hits: list[Hit]
    refused: bool
    top_score: float


def fts_query(q: str) -> str:
    return " OR ".join(f'"{t}"' for t in re.findall(r"\w+", q.lower()))  # quoted terms: no FTS syntax injection


def rrf(*rankings: list[str], k: int = SETTINGS.rrf_k) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.__getitem__, reverse=True)


def cap_context(hits: list[Hit], budget: int) -> list[Hit]:
    out, used = [], 0
    for h in hits:
        if used + (t := approx_tokens(h.text)) > budget:
            break
        out.append(h); used += t
    return out or hits[:1]  # always keep the best chunk


EmbedFn = Callable[[list[str]], list[list[float]]]
RerankFn = Callable[[str, list[str]], list[float]]  # -> relevance probabilities in [0, 1]


def _ort_threads() -> int | None:
    """CG_ORT_THREADS caps ONNX Runtime threads: fewer threads, smaller per-thread arenas, less RAM."""
    return int(v) if (v := os.getenv("CG_ORT_THREADS")) else None


def load_embedder(name: str, backend: str = SETTINGS.backend) -> EmbedFn:
    if backend == "onnx":  # fastembed + onnxruntime: no torch, fits a 512 MB instance
        from fastembed import TextEmbedding
        m = TextEmbedding(name, cache_dir=os.getenv("FASTEMBED_CACHE_PATH"), threads=_ort_threads())
        return lambda texts: [v.tolist() for v in m.embed(texts)]
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(name)
    return lambda texts: st.encode(texts, normalize_embeddings=True, batch_size=32).tolist()


def load_reranker(name: str, backend: str = SETTINGS.backend) -> RerankFn:
    if backend == "onnx":  # fastembed returns raw logits
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        m = TextCrossEncoder(name, cache_dir=os.getenv("FASTEMBED_CACHE_PATH"), threads=_ort_threads())
        return lambda q, docs: [1 / (1 + math.exp(-float(z))) for z in m.rerank(q, docs, batch_size=8)]  # small batches keep peak memory down
    # sentence-transformers already defaults to a sigmoid for 1-label models; pin it explicitly so it is
    # applied exactly once (applying a second one squashes every score into [0.5, 0.73]).
    import torch
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder(name, max_length=512, activation_fn=torch.nn.Sigmoid())
    return lambda q, docs: [float(p) for p in ce.predict([(q, d) for d in docs])]


def rank(q: str, ids: list[str], text: dict[str, str], rerank: RerankFn, s: Settings) -> Retrieval:
    """Shared last stage: cross-encoder scores, refusal gate, token cap."""
    probs = rerank(q, [text[c] for c in ids])
    hits = sorted((Hit(c, text[c], float(p)) for c, p in zip(ids, probs)), key=lambda h: h.score, reverse=True)
    top = hits[0].score
    return Retrieval(cap_context(hits[: s.top_k], s.max_context_tokens), top < s.refuse_below, top)


def search_document(q: str, chunks: list[Chunk], rerank: RerankFn, s: Settings = SETTINGS) -> Retrieval:
    """Search one supplied document in memory. BM25 matches go first; leftover candidate slots are filled in
    document order, so a short document is always reranked in full even if it shares no words with the question."""
    if not chunks:
        return Retrieval([], True, 0.0)
    ids: list[str] = []
    if m := fts_query(q):
        db = sqlite3.connect(":memory:")
        db.execute("CREATE VIRTUAL TABLE t USING fts5(id UNINDEXED, text, tokenize='porter')")
        db.executemany("INSERT INTO t VALUES (?,?)", [(c.chunk_id, c.text) for c in chunks])
        ids = [r[0] for r in db.execute("SELECT id FROM t WHERE t MATCH ? ORDER BY bm25(t) LIMIT ?", (m, s.document_candidates))]
        db.close()
    ids = list(dict.fromkeys(ids + [c.chunk_id for c in chunks]))[: s.document_candidates]
    return rank(q, ids, {c.chunk_id: c.text for c in chunks}, rerank, s)


class Retriever:
    def __init__(self, db: sqlite3.Connection, s: Settings = SETTINGS) -> None:
        from qdrant_client import QdrantClient

        self.db, self.s = db, s
        self.qd = QdrantClient(path=s.qdrant_path)
        self.embed = load_embedder(s.embed_model, s.backend)
        self.rerank = load_reranker(s.rerank_model, s.backend)

    def bm25(self, q: str, k: int) -> list[str]:
        if not (m := fts_query(q)):
            return []
        sql = "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?"
        return [r[0] for r in self.db.execute(sql, (m, k))]

    def dense(self, q: str, k: int) -> list[str]:
        prefix = BGE_QUERY_PREFIX if "v1.5" in self.s.embed_model else ""  # bge-m3 takes no instruction
        vec = self.embed([prefix + q])[0]
        return [p.payload["chunk_id"] for p in self.qd.query_points(self.s.collection, query=vec, limit=k).points]

    def texts(self, ids: list[str]) -> dict[str, str]:
        marks = ",".join("?" * len(ids))
        return dict(self.db.execute(f"SELECT chunk_id, text FROM chunks WHERE chunk_id IN ({marks})", ids))

    def search(self, q: str) -> Retrieval:
        fused = rrf(self.bm25(q, self.s.candidates), self.dense(q, self.s.candidates))[: self.s.candidates]
        if not fused:
            return Retrieval([], True, 0.0)
        return rank(q, fused, self.texts(fused), self.rerank, self.s)

    def search_dense_baseline(self, q: str) -> Retrieval:
        """Naive RAG for evals: dense top-k, no BM25, no rerank, no refusal gate, no token cap."""
        ids = self.dense(q, self.s.top_k)
        text = self.texts(ids)
        return Retrieval([Hit(c, text[c], 0.0) for c in ids], False, 0.0)
