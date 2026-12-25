"""FastAPI surface. Run: uvicorn citeguard.api.main:app"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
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
    return {"status": "ok", "generator": type(STATE["cg"].gen).__name__ if "cg" in STATE else "loading"}


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return DEMO_HTML


DEMO_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>CiteGuard RAG</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;max-width:760px;margin:40px auto;padding:0 16px;color:#1a1a1a}
input{width:100%;padding:10px;font-size:16px;box-sizing:border-box}button{margin-top:8px;padding:8px 16px;font-size:15px}
.card{border:1px solid #ddd;border-radius:8px;padding:16px;margin-top:16px}.refused{border-color:#d33;background:#fff6f6}
blockquote{margin:8px 0;padding:6px 12px;border-left:3px solid #2a7;background:#f4fbf7;font-size:14px}
code{font-size:13px;color:#555}.ex{color:#06c;cursor:pointer;text-decoration:underline}small{color:#666}
</style></head><body>
<h1>CiteGuard RAG</h1>
<p>Ask about the sample docs for <b>Ferrule</b>, a fictional message broker. Every answer carries quotes checked
word-for-word against the source; anything it can't support is refused.
<a href="/docs">API docs</a> · <a href="https://github.com/Suryanshu24052006/citeguard-rag">GitHub</a></p>
<p><small>Try: <span class="ex">How long are dead-lettered messages kept?</span> ·
<span class="ex">What does exit code 4 mean?</span> · <span class="ex">Is there a Helm chart for Kubernetes?</span></small></p>
<form id="f"><input id="q" placeholder="Ask a question" maxlength="500" required><button>Ask</button></form>
<div id="out"></div>
<script>
const out=document.getElementById('out'),q=document.getElementById('q');
const esc=s=>s.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
async function ask(){out.innerHTML='<div class="card">Thinking...</div>';const t=performance.now();
 const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q.value})});
 if(!r.ok){out.innerHTML='<div class="card refused">Error '+r.status+'</div>';return}
 const a=await r.json(),ms=Math.round(performance.now()-t);
 out.innerHTML='<div class="card'+(a.refused?' refused':'')+'"><p>'+esc(a.answer)+'</p>'+
  a.citations.map(c=>'<blockquote>'+esc(c.quote)+'<br><code>'+esc(c.chunk_id)+'</code></blockquote>').join('')+
  '<small>'+(a.refused?'refused: '+a.reason+' · ':'')+'top score '+a.top_score.toFixed(3)+' · '+a.tokens+' tokens · '+ms+' ms'+(a.cached?' · cached':'')+'</small></div>'}
document.getElementById('f').onsubmit=e=>{e.preventDefault();ask()};
document.querySelectorAll('.ex').forEach(e=>e.onclick=()=>{q.value=e.textContent;ask()});
</script></body></html>"""
