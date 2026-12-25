# Runs on HF Spaces (Docker SDK), Render, Fly.io or locally. Set GROQ_API_KEY as a platform secret;
# without it /ask falls back to the deterministic extractive generator.
FROM python:3.11-slim

ARG CG_EMBED=BAAI/bge-large-en-v1.5
ARG CG_RERANK=BAAI/bge-reranker-v2-m3
ENV CG_EMBED=${CG_EMBED} CG_RERANK=${CG_RERANK} \
    HF_HOME=/app/.hf PYTHONUNBUFFERED=1 PORT=7860

WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY citeguard citeguard
RUN pip install --no-cache-dir .
COPY data/corpus data/corpus

# Bake models + both indexes into the image: no downloads at cold start.
RUN python -m citeguard.ingest.index data/corpus \
 && python -c "import os; from sentence_transformers import CrossEncoder; CrossEncoder(os.environ['CG_RERANK'])" \
 && useradd -u 1000 app && chown -R app /app
USER app

EXPOSE 7860
CMD ["sh", "-c", "uvicorn citeguard.api.main:app --host 0.0.0.0 --port ${PORT}"]
