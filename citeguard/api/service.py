"""Orchestration: cache -> retrieve -> refusal gate -> generate -> verify -> log -> cache."""
from __future__ import annotations

import hashlib
import sqlite3
import time
from dataclasses import asdict

from citeguard.api.generate import Generator
from citeguard.config import SETTINGS, Settings
from citeguard.retrieve.pipeline import Retrieval, Retriever
from citeguard.verify.citations import VerifiedAnswer, normalize, refusal, verify


class CiteGuard:
    def __init__(self, db: sqlite3.Connection, retriever: Retriever, generator: Generator, s: Settings = SETTINGS) -> None:
        self.db, self.retriever, self.gen, self.s = db, retriever, generator, s
        # Cache key covers every setting that can change the answer, so tuning invalidates stale entries.
        self._fp = hashlib.sha256(repr(sorted(asdict(s).items())).encode()).hexdigest()[:12]

    def _key(self, q: str) -> str:
        return hashlib.sha256(f"{self._fp}|{type(self.gen).__name__}|{normalize(q)}".encode()).hexdigest()

    def ask(self, q: str, use_cache: bool = True) -> VerifiedAnswer:
        t0, key = time.perf_counter(), self._key(q)
        if use_cache and (row := self.db.execute("SELECT response FROM query_cache WHERE qhash=?", (key,)).fetchone()):
            ans = VerifiedAnswer.model_validate_json(row[0]).model_copy(update={"cached": True, "tokens": 0})
            return self._log(q, ans, t0)

        ans = self.answer_from(q, self.retriever.search(q))
        if use_cache:
            self.db.execute("INSERT OR REPLACE INTO query_cache(qhash, response) VALUES (?,?)", (key, ans.model_dump_json()))
        return self._log(q, ans, t0)

    def answer_from(self, q: str, r: Retrieval) -> VerifiedAnswer:
        if r.refused:
            return refusal("below_threshold", r.top_score)  # no LLM call: zero tokens
        raw, tokens = self.gen.generate(q, r.hits)
        return verify(raw, {h.chunk_id: h.text for h in r.hits}, r.top_score, tokens)

    def _log(self, q: str, a: VerifiedAnswer, t0: float) -> VerifiedAnswer:
        self.db.execute(
            "INSERT INTO query_log(query, refused, top_score, n_citations, n_dropped, tokens, cached, latency_ms) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (q, a.refused, a.top_score, len(a.citations), len(a.dropped), a.tokens, a.cached, (time.perf_counter() - t0) * 1e3),
        )
        self.db.commit()
        return a
