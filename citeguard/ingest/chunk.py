"""Layout-aware Markdown chunking: split on headings, never inside code fences or tables."""
from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, replace

from citeguard.config import SETTINGS, approx_tokens

HEADING = re.compile(r"^(#{1,6})\s+(.*?)(?:\s*\{\s*#[^}]*\})?\s*$")  # drops a trailing "{ #anchor }"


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
    return [linearize_table(b) if b.lstrip().startswith("|") else b for b in blocks]


def linearize_table(block: str) -> str:
    """Rewrite a Markdown table as one 'Header: value; ...' sentence per row. Cross-encoders and BM25
    read pipe-grid syntax poorly; the row form keeps header-value pairing and is still quotable."""
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in block.splitlines()]
    rows = [r for r in rows if not all(re.fullmatch(r":?-+:?", c) for c in r if c)]  # drop |---| rule
    if len(rows) < 2:
        return block
    head, body = rows[0], rows[1:]
    return "\n".join("; ".join(f"{h}: {v}" for h, v in zip(head, r)) + "." for r in body)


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
    used: dict[str, int] = {}  # next index per section key, so a repeated heading never reuses an id
    for heads, lines in sections:
        blocks = _blocks(lines)
        if not blocks:
            continue
        section = " > ".join(heads) or doc_id
        key = f"{doc_id}::{slugify(heads[-1] if heads else doc_id) or 'section'}"
        prefix = f"[{section}]\n"
        n, cur = used.get(key, 0), []
        for b in blocks:  # greedy pack; an oversized atomic block stays whole
            if cur and approx_tokens(prefix + "\n\n".join(cur + [b])) > max_tokens:
                chunks.append(Chunk(f"{key}::{n}", doc_id, section, prefix + "\n\n".join(cur)))
                n, cur = n + 1, []
            cur.append(b)
        chunks.append(Chunk(f"{key}::{n}", doc_id, section, prefix + "\n\n".join(cur)))
        used[key] = n + 1
    return chunks


def _split_long(text: str, width: int) -> list[str]:
    """Split at line and sentence ends, then between words, into pieces of at most `width` characters."""
    sep = "\n" if "\n" in text else " "
    parts = [w for p in re.split(r"\n|(?<=[.!?])\s+", text) if p.strip()
             for w in ([p] if len(p) <= width else textwrap.wrap(p, width, break_on_hyphens=False))]
    out: list[str] = []
    for p in parts:
        if out and len(out[-1]) + len(sep) + len(p) <= width:
            out[-1] += sep + p
        else:
            out.append(p)
    return out


def chunk_document(doc_id: str, text: str, max_tokens: int = SETTINGS.document_chunk_tokens) -> list[Chunk]:
    """Chunk text we don't control: like chunk_markdown, but oversized blocks are split so no chunk
    outgrows the reranker's window."""
    out: list[Chunk] = []
    used: dict[str, int] = {}
    for c in chunk_markdown(doc_id, text, max_tokens):
        section = textwrap.shorten(c.section, 200)
        body = c.text[len(f"[{c.section}]\n"):]
        key = c.chunk_id.rsplit("::", 1)[0]
        for piece in ([body] if len(c.text) <= max_tokens * 4 else _split_long(body, max_tokens * 4)):
            n = used.get(key, 0)
            used[key] = n + 1
            out.append(replace(c, chunk_id=f"{key}::{n}", section=section, text=f"[{section}]\n{piece}"))
    return out
