"""Generators return (raw_json, total_tokens). Groq for real runs; Extractive for offline/CI evals."""
from __future__ import annotations

import json
import os
import re
from typing import Protocol

from citeguard.config import SETTINGS, Settings, approx_tokens
from citeguard.retrieve.pipeline import Hit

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
    def generate(self, question: str, hits: list[Hit]) -> tuple[str, int]: ...


class GroqGenerator:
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


class ExtractiveGenerator:
    """Deterministic, zero-API stand-in: best-overlap sentence from the top chunk, quoted verbatim.
    Tokens are estimated as if the same prompt went to an LLM, so Tokens/Query stays comparable."""

    def generate(self, question: str, hits: list[Hit]) -> tuple[str, int]:
        if not hits:
            return json.dumps({"answer": "", "citations": [], "refused": True}), 0
        terms = set(re.findall(r"\w+", question.lower()))
        h = hits[0]
        body = h.text.split("]\n", 1)[-1]  # drop the "[section]" prefix
        sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", body) if len(x.strip()) >= 20]
        best = max(sents or [body.strip()], key=lambda x: len(terms & set(re.findall(r"\w+", x.lower()))))
        if len(best) > 400:
            best = best[:400].rsplit(None, 1)[0]  # cut between words so the quote still verifies
        out = json.dumps({"answer": best, "citations": [{"chunk_id": h.chunk_id, "quote": best}], "refused": False})
        prompt = SYSTEM + render_context(hits) + question
        return out, approx_tokens(prompt) + approx_tokens(out)
