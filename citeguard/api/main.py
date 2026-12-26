"""FastAPI surface. Run: uvicorn citeguard.api.main:app"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from citeguard.api.generate import ExtractiveGenerator, GroqGenerator
from citeguard.api.service import Busy, CiteGuard
from citeguard.ingest.index import connect
from citeguard.retrieve.pipeline import Retriever
from citeguard.verify.citations import VerifiedAnswer

STATE: dict[str, CiteGuard] = {}
PAGE = Path(__file__).with_name("static") / "index.html"
MAX_DOCUMENT_CHARS = 20_000  # keeps reranking quick on a small CPU


@asynccontextmanager
async def lifespan(_: FastAPI):
    db, search_db = connect(), connect()  # search reads run in parallel with cache writes
    gen = GroqGenerator() if os.getenv("GROQ_API_KEY") else ExtractiveGenerator()
    STATE["cg"] = CiteGuard(db, Retriever(search_db), gen)  # models load once, not per request
    yield
    db.close()
    search_db.close()


app = FastAPI(title="CiteGuard RAG", lifespan=lifespan)


@app.exception_handler(Busy)
async def busy(_: Request, __: Busy) -> JSONResponse:
    return JSONResponse({"detail": "Too many questions are waiting. Try again shortly."}, 503, {"Retry-After": "10"})


@app.exception_handler(RequestValidationError)
async def invalid(_: Request, e: RequestValidationError) -> JSONResponse:
    """FastAPI's default, minus the echoed input: it repeats private text and fails on lone surrogates."""
    return JSONResponse({"detail": [{k: err[k] for k in ("type", "loc", "msg")} for err in e.errors()]}, 422)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class AskDocumentRequest(AskRequest):
    document: str = Field(max_length=MAX_DOCUMENT_CHARS, pattern=r"\S")  # at least one visible character
    name: str = Field(default="document", min_length=1, max_length=100)


@app.post("/ask", response_model=VerifiedAnswer)
def ask(req: AskRequest) -> VerifiedAnswer:
    return STATE["cg"].ask(req.question)


@app.post("/ask-document", response_model=VerifiedAnswer)
def ask_document(req: AskDocumentRequest) -> VerifiedAnswer:
    """Ask about text you supply. It is processed in memory and never stored by this service."""
    return STATE["cg"].ask_document(req.question, req.document, req.name)


@app.get("/healthz")
async def healthz() -> dict[str, str | int]:
    return {"status": "ok", "generator": type(STATE["cg"].gen).__name__ if "cg" in STATE else "loading",
            "max_document_chars": MAX_DOCUMENT_CHARS}


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return PAGE.read_text(encoding="utf-8")
