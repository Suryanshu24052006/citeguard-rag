"""Generators return (raw_json, total_tokens). Groq for real runs; Extractive for offline/CI evals."""
from __future__ import annotations

import json
import os
import re
from typing import Protocol

from citeguard.config import SETTINGS, Settings, approx_tokens
from citeguard.retrieve.pipeline import Hit, RerankFn

SYSTEM = """You answer questions about technical documentation using ONLY the chunks provided.
Return JSON exactly: {"answer": str, "citations": [{"chunk_id": str, "quote": str}], "refused": bool}
Rules:
- Every claim needs a citation. "quote" MUST be copied character-for-character from that chunk (20-300 chars).
- Every number in the answer must also appear in one of the quotes.
- Use only chunk_ids that appear below. At most 3 citations.
- If the chunks do not contain the answer, return {"answer": "", "citations": [], "refused": true}.
- Answer in at most 3 sentences."""


# Strict-mode schema (constrained decoding): every property required, no extra keys.
# Length limits stay in Pydantic (LLMAnswer), which re-validates the output anyway.
ANSWER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["answer", "citations", "refused"],
    "properties": {
        "answer": {"type": "string"},
        "refused": {"type": "boolean"},
        "citations": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["chunk_id", "quote"],
            "properties": {"chunk_id": {"type": "string"}, "quote": {"type": "string"}}}},
    },
}


def render_context(hits: list[Hit]) -> str:
    return "\n\n".join(f'<chunk id="{h.chunk_id}">\n{h.text}\n</chunk>' for h in hits)


class Generator(Protocol):
    uses_model: bool  # runs a local model, so it must take a turn on it

    def generate(self, question: str, hits: list[Hit]) -> tuple[str, int]: ...


class GroqGenerator:
    uses_model = False

    def __init__(self, s: Settings = SETTINGS) -> None:
        from groq import Groq
        self.client, self.s = Groq(api_key=os.environ["GROQ_API_KEY"]), s

    def generate(self, question: str, hits: list[Hit]) -> tuple[str, int]:
        r = self.client.chat.completions.create(
            model=self.s.llm_model,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": f"{render_context(hits)}\n\nQuestion: {question}"}],
            response_format={"type": "json_schema",
                             "json_schema": {"name": "answer", "strict": True, "schema": ANSWER_SCHEMA}},
            reasoning_effort=self.s.reasoning_effort,
            include_reasoning=False,
            temperature=0,
            max_completion_tokens=self.s.max_output_tokens,
        )
        return r.choices[0].message.content or "", r.usage.total_tokens if r.usage else 0


def spans(chunk_text: str, limit: int = 400) -> list[str]:
    """Quotable pieces of a chunk: each sentence or line together with the next one, exactly as written."""
    body = chunk_text.split("]\n", 1)[-1]  # drop the "[section]" prefix
    marks, pos = [], 0
    for part in re.split(r"(?<=[.!?:])\s+(?=[A-Z`*\"'(])|\n+", body):
        if part.strip():
            start = body.index(part.strip(), pos)
            pos = start + len(part.strip())
            marks.append((start, pos))
    out = []
    for n, (start, end) in enumerate(marks):
        both = body[start : marks[min(n + 1, len(marks) - 1)][1]]
        s = both if len(both) <= limit else body[start:end]
        if len(s) > limit:
            s = s[:limit].rsplit(None, 1)[0]  # cut between words so the quote still verifies
        if len(s) >= 20:
            out.append(s)
    return out


class ExtractiveGenerator:
    """Deterministic, zero-API answerer that quotes the documents verbatim. With a reranker it scores every
    span of the best chunks and refuses if none fits; without one it falls back to word overlap.
    Tokens are estimated as if the same prompt went to an LLM, so Tokens/Query stays comparable."""

    CHUNKS, MIN_SCORE = 2, 0.1  # chosen on the even-numbered half of evals/fastapi_golden.jsonl

    def __init__(self, rerank: RerankFn | None = None) -> None:
        self.rerank = rerank
        self.uses_model = rerank is not None

    def generate(self, question: str, hits: list[Hit]) -> tuple[str, int]:
        cid, best = self._best(question, hits)
        if not best:
            return json.dumps({"answer": "", "citations": [], "refused": True}), 0
        out = json.dumps({"answer": best, "citations": [{"chunk_id": cid, "quote": best}], "refused": False})
        return out, approx_tokens(SYSTEM + render_context(hits) + question) + approx_tokens(out)

    def _best(self, question: str, hits: list[Hit]) -> tuple[str, str]:
        if self.rerank:
            found = [(h.chunk_id, s) for h in hits[: self.CHUNKS] for s in spans(h.text)]
            if not found:
                return "", ""
            scores = self.rerank(question, [s for _, s in found])
            top = max(range(len(found)), key=scores.__getitem__)
            return found[top] if scores[top] >= self.MIN_SCORE else ("", "")
        if not hits:
            return "", ""
        terms = set(re.findall(r"\w+", question.lower()))
        body = hits[0].text.split("]\n", 1)[-1]
        sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", body) if len(x.strip()) >= 20]
        best = max(sents or [body.strip()], key=lambda x: len(terms & set(re.findall(r"\w+", x.lower()))))
        return hits[0].chunk_id, best if len(best) <= 400 else best[:400].rsplit(None, 1)[0]
