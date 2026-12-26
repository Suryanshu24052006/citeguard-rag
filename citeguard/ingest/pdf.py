"""PDF to text. Each page becomes a "# Page N" section, so citations point at a page."""
from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass

MAX_PDF_PAGES = 200
MAX_UNPACKED = 1_000_000  # bytes per compressed stream; real pages are far smaller, "zip bomb" pages are not


class PdfError(ValueError):
    """The PDF can't be used; the message is safe to show to the person who supplied it."""


@dataclass(frozen=True, slots=True)
class PdfText:
    text: str
    pages_read: int
    pages_total: int
    pages_failed: int = 0  # among pages_read: damaged, or too large once unpacked


def join_lines(raw: str) -> str:
    """Undo line wrapping: PDFs store one string per printed line. Two lines join when the first runs close to
    the page's full width without ending a sentence, or the second starts in lower case."""
    lines = [re.sub(r"\s+", " ", l).strip() for l in raw.splitlines()]
    full = max(map(len, lines), default=0) * 0.6
    out, prev = "", ""
    for line in lines:
        if not line:
            out += "\n\n" if prev else ""
        elif not prev:
            out += line
        elif line[0].islower() and prev[-1] == "-" and prev[-2:-1].isalpha():
            out = out[:-1] + line  # a word hyphenated across lines
        elif line[0].islower() or (len(prev) >= full and prev[-1] not in ".!?:;"):
            out += " " + line
        else:
            out += "\n" + line
        prev = line
    return out.strip()


def read_pdf(data: bytes, max_chars: int | None = None, max_seconds: float | None = None) -> PdfText:
    """Read pages until the document, a page cap, `max_chars` or `max_seconds` runs out."""
    from pypdf import apply_configuration

    kinds = ("zlib", "lzw", "run_length", "ascii85", "brotli", "array_based_stream")
    # pypdf allows 75 MB per stream, too much for a 512 MB server.
    with apply_configuration(**{f"{k}_maximum_output_length": MAX_UNPACKED for k in kinds}):
        return _read(data, max_chars, max_seconds)


def _read(data: bytes, max_chars: int | None, max_seconds: float | None) -> PdfText:
    from pypdf import PdfReader

    t0 = time.monotonic()
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise PdfError("This PDF is password-protected.")
        total = len(reader.pages)
    except PdfError:
        raise
    except Exception as e:  # pypdf raises many types on malformed input
        raise PdfError("This file couldn't be read as a PDF.") from e

    parts: list[str] = []
    size = read = failed = 0
    for n in range(min(total, MAX_PDF_PAGES)):
        if max_seconds is not None and time.monotonic() - t0 > max_seconds:
            break
        try:
            body = join_lines(reader.pages[n].extract_text() or "")
        except Exception:
            body = ""  # one broken page shouldn't lose the rest
            failed += 1
        # A leading space stops a printed "# comment" from being parsed as a Markdown heading.
        part = f"# Page {n + 1}\n\n" + re.sub(r"(?m)^#", " #", body) if body else ""
        if max_chars is not None and size + len(part) + 2 > max_chars:
            break
        read = n + 1
        if part:
            parts.append(part)
            size += len(part) + 2
    if not parts:
        if read < min(total, MAX_PDF_PAGES):
            raise PdfError("This PDF is too large to read here.")
        if failed:
            raise PdfError("The pages of this PDF are damaged or too complex to read here.")
        raise PdfError("No text found. If this PDF is a scan, run text recognition (OCR) on it first.")
    return PdfText("\n\n".join(parts), read, total, failed)
