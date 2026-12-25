"""Deterministic citation verifier. No LLM judge: Pydantic parses the shape, rapidfuzz checks the quote is verbatim."""
from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from rapidfuzz import fuzz

from citeguard.config import SETTINGS

REFUSAL = "I can't answer that from the indexed documentation."


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    chunk_id: str = Field(min_length=1)
    quote: str = Field(min_length=1, max_length=400)


class LLMAnswer(BaseModel):
    """Exact JSON contract the LLM must emit."""
    model_config = ConfigDict(extra="forbid")
    answer: str = Field(max_length=1200)
    citations: list[Citation] = Field(default_factory=list, max_length=5)
    refused: bool = False


class VerifiedAnswer(BaseModel):
    answer: str
    citations: list[Citation]
    refused: bool
    dropped: list[Citation] = Field(default_factory=list)
    reason: str = "ok"
    top_score: float = 0.0
    tokens: int = 0
    cached: bool = False


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def quote_ok(quote: str, source: str, threshold: float = SETTINGS.fuzz_threshold,
             min_chars: int = SETTINGS.min_quote_chars) -> bool:
    q, src = normalize(quote), normalize(source)
    if len(q) < min_chars:
        return False
    return q in src or fuzz.partial_ratio(q, src) >= threshold


def refusal(reason: str, top_score: float = 0.0, tokens: int = 0) -> VerifiedAnswer:
    return VerifiedAnswer(answer=REFUSAL, citations=[], refused=True, reason=reason, top_score=top_score, tokens=tokens)


def verify(raw: str, context: dict[str, str], top_score: float = 0.0, tokens: int = 0) -> VerifiedAnswer:
    """Parse raw LLM JSON, keep only citations that (a) name a chunk in context and (b) quote it verbatim.
    Zero surviving citations => refusal. Same input always yields the same output."""
    try:
        ans = LLMAnswer.model_validate_json(raw)
    except ValidationError:
        return refusal("schema_invalid", top_score, tokens)
    if ans.refused:
        return refusal("llm_refused", top_score, tokens)
    kept, dropped = [], []
    for c in dict.fromkeys(ans.citations):  # dedupe, keep order
        (kept if c.chunk_id in context and quote_ok(c.quote, context[c.chunk_id]) else dropped).append(c)
    if not kept:
        return VerifiedAnswer(answer=REFUSAL, citations=[], refused=True, dropped=dropped,
                              reason="no_verified_citation", top_score=top_score, tokens=tokens)
    return VerifiedAnswer(answer=ans.answer, citations=kept, refused=False, dropped=dropped,
                          top_score=top_score, tokens=tokens)
