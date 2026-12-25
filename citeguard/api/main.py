"""FastAPI surface. Run: uvicorn citeguard.api.main:app"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from citeguard.api.generate import ExtractiveGenerator, GroqGenerator
from citeguard.api.service import CiteGuard
from citeguard.ingest.index import connect
from citeguard.retrieve.pipeline import Retriever
from citeguard.verify.citations import VerifiedAnswer

STATE: dict[str, CiteGuard] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    db = connect()
    gen = GroqGenerator() if os.getenv("GROQ_API_KEY") else ExtractiveGenerator()
    STATE["cg"] = CiteGuard(db, Retriever(db), gen)  # models load once, not per request
    yield
    db.close()


app = FastAPI(title="CiteGuard RAG", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.post("/ask", response_model=VerifiedAnswer)
def ask(req: AskRequest) -> VerifiedAnswer:
    return STATE["cg"].ask(req.question)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}
