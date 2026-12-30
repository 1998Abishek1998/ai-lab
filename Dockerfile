# Serving image: the API and the trained weights, nothing for training.
# Build:  docker build -t ai-lab .
#         (add --build-arg GIT_SHA=$(git rev-parse HEAD) so GET /version names the commit)
# Run:    docker run -p 8000:8000 -e API_KEY=$API_KEY ai-lab          (WORKERS defaults to 4)
# Prod:   docker compose up   (nginx in front: TLS, rate limits, body cap; see docker-compose.yml)
FROM python:3.13-slim

WORKDIR /app
# /search: CPU-only torch first (the default wheel pulls ~2 GB of CUDA), same version as requirements.txt
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
# server deps only, pinned (scikit-learn included: /delivery/v2 runs on it); matplotlib is for training plots
COPY requirements-server.txt .
RUN pip install --no-cache-dir -r requirements-server.txt
# bake the embedding model into the image: workers start without network, and the app user can't write a cache
ENV HF_HOME=/app/.hf
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
COPY theories/glossary.md theories/glossary.md
COPY utils utils
COPY apps apps
COPY api api
COPY ui ui

RUN useradd --system app
USER app

ARG GIT_SHA=unknown
ENV GIT_SHA=$GIT_SHA
ENV WORKERS=4
# which endpoints this container serves (see api/main.py); compose runs /search separately
ENV ROUTES=all
# trust X-Forwarded-For only from this address; compose sets it to the nginx network
ENV FORWARDED_ALLOW_IPS=127.0.0.1
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

# --limit-concurrency: past 200 open connections per worker, answer 503 at once instead of queueing
# --limit-max-requests: restart each worker after ~100k requests (jitter so they don't all restart together)
# --timeout-graceful-shutdown: on stop, finish in-flight requests for up to 20 s
# --no-access-log: api/core/access_log.py writes one JSON line per request instead
# --proxy-headers: behind nginx, the logged ip is the caller's, not nginx's
# exec: uvicorn gets SIGTERM directly, so docker stop shuts down gracefully
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers $WORKERS \
  --limit-concurrency 200 --limit-max-requests 100000 --limit-max-requests-jitter 10000 \
  --timeout-keep-alive 5 --timeout-graceful-shutdown 20 --no-access-log --proxy-headers"]
