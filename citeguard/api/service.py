"""Orchestration: cache -> retrieve -> refusal gate -> generate -> verify -> log -> cache."""
from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict

from citeguard.api.generate import Generator
from citeguard.config import SETTINGS, Settings
from citeguard.ingest.chunk import chunk_document
from citeguard.ingest.pdf import PdfText, read_pdf
from citeguard.retrieve.pipeline import Hit, Retrieval, Retriever, search_document
from citeguard.verify.citations import Source, VerifiedAnswer, normalize, refusal, verify


def _source(h: Hit) -> Source:
    section, _, body = h.text.partition("]\n")  # chunks start with "[heading path]\n"
    return Source(chunk_id=h.chunk_id, section=section.removeprefix("["), text=body, score=h.score)


class Busy(Exception):
    """Too many questions are already waiting."""


class CiteGuard:
    def __init__(self, db: sqlite3.Connection, retriever: Retriever, generator: Generator, s: Settings = SETTINGS) -> None:
        self.db, self.retriever, self.gen, self.s = db, retriever, generator, s
        # Cache key covers every setting that can change the answer, so tuning invalidates stale entries.
        self._fp = hashlib.sha256(repr(sorted(asdict(s).items())).encode()).hexdigest()[:12]
        # Each parallel inference needs its own memory, and a few at once exceed a 512 MB instance.
        self._model = threading.Lock()
        self._db_lock = threading.Lock()  # one connection, many request threads
        self._slots = threading.BoundedSemaphore(s.max_queue)

    @contextmanager
    def _model_turn(self):
        if not self._slots.acquire(blocking=False):
            raise Busy
        try:
            with self._model:
                yield
        finally:
            self._slots.release()

    def _key(self, q: str) -> str:
        return hashlib.sha256(f"{self._fp}|{type(self.gen).__name__}|{normalize(q)}".encode()).hexdigest()

    def ask(self, q: str, use_cache: bool = True) -> VerifiedAnswer:
        t0, key = time.perf_counter(), self._key(q)
        row = None
        if use_cache:
            with self._db_lock:
                row = self.db.execute("SELECT response FROM query_cache WHERE qhash=?", (key,)).fetchone()
        if row:
            ans = VerifiedAnswer.model_validate_json(row[0]).model_copy(update={"cached": True, "tokens": 0})
            return self._log(q, ans, t0)

        ans = self._answer(q, lambda: self.retriever.search(q))
        if use_cache:
            with self._db_lock, self.db:
                self.db.execute("INSERT OR REPLACE INTO query_cache(qhash, response) VALUES (?,?)", (key, ans.model_dump_json()))
        return self._log(q, ans, t0)

    def answer_from(self, q: str, r: Retrieval) -> VerifiedAnswer:
        if r.refused:
            a = refusal("below_threshold", r.top_score)  # no LLM call: zero tokens
        else:
            raw, tokens = self.gen.generate(q, r.hits)
            a = verify(raw, {h.chunk_id: h.text for h in r.hits}, r.top_score, tokens)
        return a.model_copy(update={"threshold": self.s.refuse_below, "sources": [_source(h) for h in r.hits]})

    def ask_document(self, q: str, text: str, name: str = "document") -> VerifiedAnswer:
        """Answer from a supplied document. Nothing is cached or logged: the text belongs to the caller."""
        return self._answer(q, lambda: search_document(q, chunk_document(name, text), self.retriever.rerank, self.s))

    def _answer(self, q: str, search: Callable[[], Retrieval]) -> VerifiedAnswer:
        with self._model_turn():
            found = search()
            if self.gen.uses_model:
                return self.answer_from(q, found)
        return self.answer_from(q, found)  # a remote LLM call must not hold up other questions

    def read_pdf(self, data: bytes, max_chars: int) -> PdfText:
        """Takes a model turn because parsing a PDF also needs memory and CPU. Nothing is stored."""
        with self._model_turn():
            return read_pdf(data, max_chars, max_seconds=30)

    def _log(self, q: str, a: VerifiedAnswer, t0: float) -> VerifiedAnswer:
        with self._db_lock, self.db:  # commits on success
            self.db.execute(
                "INSERT INTO query_log(query, refused, top_score, n_citations, n_dropped, tokens, cached, latency_ms) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (q, a.refused, a.top_score, len(a.citations), len(a.dropped), a.tokens, a.cached, (time.perf_counter() - t0) * 1e3),
            )
        return a
