# Serving image: the API and the trained weights, nothing for training.
# Build:  docker build -t ai-lab .
# Run:    docker run -p 8000:8000 -e API_KEY=$API_KEY ai-lab          (WORKERS defaults to 4)
FROM python:3.13-slim

WORKDIR /app
# server needs only these; sklearn and matplotlib are for training and tests
RUN pip install --no-cache-dir numpy fastapi "uvicorn[standard]"
# /search: CPU-only torch (the default wheel pulls ~2 GB of CUDA), then sentence-transformers
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir sentence-transformers
# bake the embedding model into the image: workers start without network, and the app user can't write a cache
ENV HF_HOME=/app/.hf
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
COPY theories/glossary.md theories/glossary.md
COPY utils utils
COPY apps apps
COPY api api

RUN useradd --system app
USER app

ENV WORKERS=4
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

# --limit-concurrency: past 200 open connections per worker, answer 503 at once instead of queueing
# --limit-max-requests: restart each worker after ~100k requests (jitter so they don't all restart together)
# --timeout-graceful-shutdown: on stop, finish in-flight requests for up to 20 s
# exec: uvicorn gets SIGTERM directly, so docker stop shuts down gracefully
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers $WORKERS \
  --limit-concurrency 200 --limit-max-requests 100000 --limit-max-requests-jitter 10000 \
  --timeout-keep-alive 5 --timeout-graceful-shutdown 20"]
