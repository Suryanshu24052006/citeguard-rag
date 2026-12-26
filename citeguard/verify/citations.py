"""Deterministic citation verifier. No LLM judge: Pydantic parses the shape, exact matching checks the quote."""
from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, ValidationError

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


class Source(BaseModel):
    """A passage that was retrieved for the question, with its relevance score."""
    chunk_id: str
    section: str
    text: str
    score: float


class VerifiedAnswer(BaseModel):
    answer: str
    citations: list[Citation]
    refused: bool
    dropped: list[Citation] = Field(default_factory=list)
    reason: str = "ok"
    top_score: float = 0.0
    tokens: int = 0
    cached: bool = False
    threshold: float = 0.0
    sources: list[Source] = Field(default_factory=list)


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def quote_ok(quote: str, source: str, min_chars: int = SETTINGS.min_quote_chars) -> bool:
    """True if the quote appears exactly in the source, ignoring only whitespace, case and quote style.
    It may not be cut inside a word or number: "4 days" is not a quote of "14 days"."""
    q, src = normalize(quote), normalize(source)
    if len(q) < min_chars:
        return False
    before = r"(?<!\w)" if q[0].isalnum() else ""
    before += r"(?<!\d[.,])" if q[0].isdigit() else ""
    after = r"(?!\w)" if q[-1].isalnum() else ""
    after += r"(?![.,]\d)" if q[-1].isdigit() else ""
    return re.search(before + re.escape(q) + after, src) is not None


def numbers(s: str) -> set[str]:
    """Numbers as written, with thousands separators removed: "10,000" -> "10000", "2.5" stays whole."""
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", normalize(s))
    return set(re.findall(r"\d+(?:[.,:]\d+)*", s))


def refusal(reason: str, top_score: float = 0.0, tokens: int = 0) -> VerifiedAnswer:
    return VerifiedAnswer(answer=REFUSAL, citations=[], refused=True, reason=reason, top_score=top_score, tokens=tokens)


def verify(raw: str, context: dict[str, str], top_score: float = 0.0, tokens: int = 0) -> VerifiedAnswer:
    """Parse raw LLM JSON, keep only citations that (a) name a chunk in context and (b) quote it verbatim.
    Zero surviving citations, or a number in the answer that no kept quote contains => refusal. Same input always yields the same output."""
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
        return refusal("no_verified_citation", top_score, tokens).model_copy(update={"dropped": dropped})
    if not numbers(ans.answer) <= set().union(*(numbers(c.quote) for c in kept)):
        return refusal("unsupported_number", top_score, tokens).model_copy(update={"dropped": dropped})
    return VerifiedAnswer(answer=ans.answer, citations=kept, refused=False, dropped=dropped,
                          top_score=top_score, tokens=tokens)
