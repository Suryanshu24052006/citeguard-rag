# Default build = "lite": ONNX models via fastembed, peaks ~410 MB RAM, fits Render's free 512 MB tier.
# Full models:  docker build --build-arg CG_BACKEND=torch --build-arg CG_EMBED=BAAI/bge-large-en-v1.5 \
#                 --build-arg CG_RERANK=BAAI/bge-reranker-v2-m3 --build-arg CG_REFUSE=0.47 -t citeguard .
# Set GROQ_API_KEY at runtime; without it /ask uses the deterministic extractive generator.
FROM python:3.11-slim

ARG CG_BACKEND=onnx
ARG CG_EMBED=BAAI/bge-small-en-v1.5
ARG CG_RERANK=Xenova/ms-marco-MiniLM-L-6-v2
ARG CG_REFUSE=0.5
ENV CG_BACKEND=${CG_BACKEND} CG_EMBED=${CG_EMBED} CG_RERANK=${CG_RERANK} CG_REFUSE=${CG_REFUSE} \
    HF_HOME=/app/.cache/hf FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    PYTHONUNBUFFERED=1 PORT=7860

WORKDIR /app
COPY pyproject.toml README.md ./
COPY citeguard citeguard
RUN if [ "$CG_BACKEND" = "torch" ]; then \
      pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir ".[torch]"; \
    else pip install --no-cache-dir ".[onnx]"; fi
COPY data/corpus data/corpus

# Bake models + both indexes into the image: no downloads at cold start.
RUN python -m citeguard.ingest.index data/corpus \
 && python -c "from citeguard.config import SETTINGS as s; from citeguard.retrieve.pipeline import load_reranker; load_reranker(s.rerank_model, s.backend)" \
 && useradd -u 1000 app && chown -R app /app
USER app

EXPOSE 7860
CMD ["sh", "-c", "uvicorn citeguard.api.main:app --host 0.0.0.0 --port ${PORT}"]
