"""Build both indexes from a folder of Markdown: SQLite FTS5 (BM25) + Qdrant local (dense BGE).

Usage: python -m citeguard.ingest.index data/corpus
"""
from __future__ import annotations

import sqlite3
import sys
import uuid
from pathlib import Path

from citeguard.config import SETTINGS, Settings
from citeguard.ingest.chunk import Chunk, chunk_markdown

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks(chunk_id TEXT PRIMARY KEY, doc_id TEXT, section TEXT, text TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(chunk_id UNINDEXED, section, text, tokenize='porter');
CREATE TABLE IF NOT EXISTS query_cache(qhash TEXT PRIMARY KEY, response TEXT, created REAL DEFAULT (unixepoch()));
CREATE TABLE IF NOT EXISTS query_log(
  ts REAL DEFAULT (unixepoch()), query TEXT, refused INTEGER, top_score REAL,
  n_citations INTEGER, n_dropped INTEGER, tokens INTEGER, cached INTEGER, latency_ms REAL);
"""


def connect(path: str = SETTINGS.db_path) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, check_same_thread=False)
    db.executescript(SCHEMA)
    return db


def write_sqlite(db: sqlite3.Connection, chunks: list[Chunk]) -> None:
    db.execute("DELETE FROM chunks"); db.execute("DELETE FROM chunks_fts")
    rows = [(c.chunk_id, c.doc_id, c.section, c.text) for c in chunks]
    db.executemany("INSERT INTO chunks VALUES (?,?,?,?)", rows)
    db.executemany("INSERT INTO chunks_fts VALUES (?,?,?)", [(r[0], r[2], r[3]) for r in rows])
    db.commit()


def write_qdrant(chunks: list[Chunk], s: Settings = SETTINGS) -> None:
    from qdrant_client import QdrantClient, models
    from sentence_transformers import SentenceTransformer

    emb = SentenceTransformer(s.embed_model)
    vecs = emb.encode([c.text for c in chunks], normalize_embeddings=True, batch_size=32)
    qd = QdrantClient(path=s.qdrant_path)
    if qd.collection_exists(s.collection):
        qd.delete_collection(s.collection)
    qd.create_collection(s.collection, vectors_config=models.VectorParams(size=vecs.shape[1], distance=models.Distance.COSINE))
    qd.upsert(s.collection, points=[
        models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.chunk_id)), vector=v.tolist(), payload={"chunk_id": c.chunk_id})
        for c, v in zip(chunks, vecs)
    ])
    qd.close()


def ingest(corpus_dir: str) -> list[Chunk]:
    chunks = [c for p in sorted(Path(corpus_dir).glob("*.md")) for c in chunk_markdown(p.stem, p.read_text(encoding="utf-8"))]
    write_sqlite(connect(), chunks)
    write_qdrant(chunks)
    return chunks


if __name__ == "__main__":
    out = ingest(sys.argv[1] if len(sys.argv) > 1 else "data/corpus")
    print(f"indexed {len(out)} chunks")
