"""Layout-aware Markdown chunking: split on headings, never inside code fences or tables."""
from __future__ import annotations

import re
from dataclasses import dataclass

from citeguard.config import SETTINGS, approx_tokens

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str   # "<doc_id>::<section_slug>::<n>" -> section key = rsplit("::", 1)[0]
    doc_id: str
    section: str    # heading path, e.g. "Ferrule Configuration > Retry policy"
    text: str


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def _blocks(lines: list[str]) -> list[str]:
    """Group lines into atomic blocks: fenced code, tables, paragraphs."""
    blocks, buf, in_fence = [], [], False
    for line in lines:
        if line.lstrip().startswith("```"):
            buf.append(line)
            if in_fence:
                blocks.append("\n".join(buf)); buf = []
            in_fence = not in_fence
            continue
        if in_fence:
            buf.append(line); continue
        is_table = line.lstrip().startswith("|")
        if not line.strip() or (buf and is_table != buf[-1].lstrip().startswith("|")):
            if buf:
                blocks.append("\n".join(buf)); buf = []
            if not line.strip():
                continue
        buf.append(line)
    if buf:
        blocks.append("\n".join(buf))
    return blocks


def chunk_markdown(doc_id: str, text: str, max_tokens: int = SETTINGS.chunk_max_tokens) -> list[Chunk]:
    sections: list[tuple[list[str], list[str]]] = []  # (heading path, body lines)
    path: list[str] = []
    body: list[str] = []
    for line in text.splitlines():
        m = HEADING.match(line)
        if m and not (body and sum(l.lstrip().startswith("```") for l in body) % 2):
            sections.append((path.copy(), body)); body = []
            level = len(m.group(1))
            path = path[: level - 1] + [m.group(2).strip()]
        else:
            body.append(line)
    sections.append((path, body))

    chunks: list[Chunk] = []
    for heads, lines in sections:
        blocks = _blocks(lines)
        if not blocks:
            continue
        section = " > ".join(heads) or doc_id
        key = f"{doc_id}::{slugify(heads[-1] if heads else doc_id)}"
        prefix = f"[{section}]\n"
        n, cur = 0, []
        for b in blocks:  # greedy pack; an oversized atomic block stays whole
            if cur and approx_tokens(prefix + "\n\n".join(cur + [b])) > max_tokens:
                chunks.append(Chunk(f"{key}::{n}", doc_id, section, prefix + "\n\n".join(cur)))
                n, cur = n + 1, []
            cur.append(b)
        chunks.append(Chunk(f"{key}::{n}", doc_id, section, prefix + "\n\n".join(cur)))
    return chunks
