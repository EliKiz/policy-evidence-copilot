FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/rag/models \
    HF_HUB_DISABLE_TELEMETRY=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 rag \
    && install -d -o rag -g rag /home/rag/models /app/.rag-cache

COPY requirements-embeddings.txt requirements-api.txt requirements-pdf.txt ./
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 \
    && python -m pip install --no-cache-dir -r requirements-embeddings.txt -r requirements-api.txt -r requirements-pdf.txt \
    && python -m pip check

COPY vector_store.py benchmark_vectors.py benchmark_retrieval.py retrieval_metrics.py ./
COPY data/retrieval_v1/queries.json data/retrieval_v1/held_out.json ./data/retrieval_v1/
COPY api.py copilot.py dense_retrieval.py ingest.py model_answers.py reranking.py web_library.py indexing.py ./
COPY web/index.html web/app.css web/app.js ./web/
COPY data/retrieval_v1/corpus.json ./data/retrieval_v1/corpus.json

USER rag
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=10m --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
