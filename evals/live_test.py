"""Black-box test of a running deployment over HTTP: golden set -> /ask.

  python -m evals.live_test https://citeguard-rag.onrender.com

Writes evals/live_results.md (committed, linked from the README).
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

from evals.run_eval import GOLDEN, Row, citation_accuracy, refusal_accuracy

OUT = Path(__file__).with_name("live_results.md")


def post(url: str, question: str, timeout: float = 120) -> tuple[dict, float]:
    req = urllib.request.Request(f"{url}/ask", data=json.dumps({"question": question}).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r), (time.perf_counter() - t0) * 1e3


def main(url: str) -> None:
    url = url.rstrip("/")
    with urllib.request.urlopen(f"{url}/healthz", timeout=300) as r:  # also wakes a sleeping instance
        health = json.load(r)
    golden = [json.loads(l) for l in GOLDEN.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows, lat, lines = [], [], []
    for g in golden:
        a, ms = post(url, g["question"])
        lat.append(ms)
        rows.append(Row(g["id"], g["answerable"], g["relevant"], [], a["refused"],
                        [(c["chunk_id"], True) for c in a["citations"]], a["tokens"], a["top_score"]))
        ok = a["refused"] == (not g["answerable"])
        lines.append(f"| {g['id']} | {g['question']} | {'answer' if g['answerable'] else 'refuse'} | "
                     f"{'refused' if a['refused'] else 'answered'} | {'✅' if ok else '❌'} | {a['top_score']:.3f} | {ms:.0f} |")

    lat_sorted = sorted(lat)
    p95 = lat_sorted[max(0, round(0.95 * len(lat_sorted)) - 1)]
    summary = {
        "Refusal accuracy": f"{refusal_accuracy(rows):.0%}",
        "Citation accuracy": f"{citation_accuracy(rows):.0%}",
        "Latency p50 / p95": f"{median(lat):.0f} ms / {p95:.0f} ms",
        "Mean tokens/query": f"{mean(r.tokens for r in rows):.0f}",
        "Generator": health.get("generator", "?"),
    }
    md = [f"# Live deployment test\n",
          f"Target: {url}  ",
          f"Run: {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC} · {len(golden)} golden questions over HTTP\n",
          "| Metric | Value |", "|---|---|", *[f"| {k} | {v} |" for k, v in summary.items()], "",
          "| ID | Question | Expected | Got | OK | Top score | Latency (ms) |", "|---|---|---|---|---|---|---|", *lines]
    OUT.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(f"{k}: {v}" for k, v in summary.items()))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000")
