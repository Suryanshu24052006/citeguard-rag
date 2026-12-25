"""Core loop: FTS5 BM25 + dense BGE -> RRF -> cross-encoder rerank -> deterministic refusal -> token-capped context."""
from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import dataclass

from citeguard.config import SETTINGS, Settings, approx_tokens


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


class Retriever:
    def __init__(self, db: sqlite3.Connection, s: Settings = SETTINGS) -> None:
        from qdrant_client import QdrantClient
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.db, self.s = db, s
        self.qd = QdrantClient(path=s.qdrant_path)
        self.emb = SentenceTransformer(s.embed_model)
        self.rerank = CrossEncoder(s.rerank_model, max_length=512)

    def bm25(self, q: str, k: int) -> list[str]:
        if not (m := fts_query(q)):
            return []
        sql = "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?"
        return [r[0] for r in self.db.execute(sql, (m, k))]

    def dense(self, q: str, k: int) -> list[str]:
        prefix = BGE_QUERY_PREFIX if "v1.5" in self.s.embed_model else ""  # bge-m3 takes no instruction
        vec = self.emb.encode(prefix + q, normalize_embeddings=True).tolist()
        return [p.payload["chunk_id"] for p in self.qd.query_points(self.s.collection, query=vec, limit=k).points]

    def texts(self, ids: list[str]) -> dict[str, str]:
        marks = ",".join("?" * len(ids))
        return dict(self.db.execute(f"SELECT chunk_id, text FROM chunks WHERE chunk_id IN ({marks})", ids))

    def search(self, q: str) -> Retrieval:
        fused = rrf(self.bm25(q, self.s.candidates), self.dense(q, self.s.candidates))[: self.s.candidates]
        if not fused:
            return Retrieval([], True, 0.0)
        text = self.texts(fused)
        logits = self.rerank.predict([(q, text[c]) for c in fused])
        hits = sorted((Hit(c, text[c], 1 / (1 + math.exp(-float(z)))) for c, z in zip(fused, logits)),
                      key=lambda h: h.score, reverse=True)
        top = hits[0].score
        return Retrieval(cap_context(hits[: self.s.top_k], self.s.max_context_tokens), top < self.s.refuse_below, top)

    def search_dense_baseline(self, q: str) -> Retrieval:
        """Naive RAG for evals: dense top-k, no BM25, no rerank, no refusal gate, no token cap."""
        ids = self.dense(q, self.s.top_k)
        text = self.texts(ids)
        return Retrieval([Hit(c, text[c], 0.0) for c in ids], False, 0.0)
