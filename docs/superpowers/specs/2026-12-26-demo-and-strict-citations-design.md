# Strict citations, own-document questions and a new demo page

**Why:** the repo should impress and be useful to people who open it. Today the demo is a bare form, it only
answers about sample docs, and the "verbatim" check accepts a quote with a changed number or an added "not".

## Approaches
1. README and images only: quick, the tool stays the same.
2. **Upgrade the current FastAPI app (chosen):** one small app, still inside the 512 MB free tier.
3. Separate React site: flexible, but a second thing to host.

## Goals and tasks
Each behaviour gets its failing test first.

1. **Strict check** (`verify/citations.py`): a quote must be a substring of its chunk after normalizing only
   whitespace, case and quote style, and may not start or end inside a word or number. Every number in the
   answer must appear in a kept quote, otherwise refuse with `unsupported_number`. Drops rapidfuzz.
2. **Own document** (`POST /ask-document`): up to 20,000 characters, BM25 picks 8 passages to rerank in memory (more took over 5 s per question), same gate and
   verifier. Never cached or logged. Long blocks are split; repeated headings get unique chunk ids.
3. **Trace:** answers carry `threshold` and `sources` (chunk id, section, text, score) for the page to show.
4. **Page** (`api/static/index.html`): light/dark, phone layout, badge, highlighted source, score view,
   copy and Markdown download. No external assets. States when passages go to Groq.
5. **README:** banner, new screenshots, diagram, "use it on your docs", re-measured numbers.

## Non-goals
Accounts, stored uploads, PDF parsing, rate limiting. Number words ("three") and changed meaning without a
changed number are not detected; the README says so.

## Edge cases to test
Quote cut inside a number; number with thousands separator; document with no headings, one huge paragraph,
or repeated headings; question sharing no words with the document; empty or oversized document.
