"""One JSON line per request on stdout: who, what, status, how long. Never the body or the key.

Metrics come from these lines: the log platform (Loki, CloudWatch, Datadog...) counts
requests, error rates and latency percentiles across every worker and container.
"""
import json
import logging
import re
import sys
import time
import uuid

from fastapi import Request

log = logging.getLogger("api.access")
log.setLevel(logging.INFO)
log.addHandler(logging.StreamHandler(sys.stdout))
log.propagate = False

# a caller's id is kept only if it's short and plain: anything else could forge log lines
SAFE_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


async def access_log(request: Request, call_next):
    rid = request.headers.get("x-request-id", "")
    if not SAFE_ID.fullmatch(rid):
        rid = uuid.uuid4().hex
    start = time.perf_counter()
    status = 500  # stays 500 if the handler raises
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = rid  # the caller quotes it in a bug report, we grep for it
        return response
    finally:
        log.info(json.dumps({
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "id": rid,
            "client": getattr(request.state, "client", None),  # set by guard; None = no or wrong key
            "ip": request.client.host if request.client else None,
            "method": request.method,
            "path": request.url.path,  # no query string: it could carry data
            "status": status,
            "ms": round((time.perf_counter() - start) * 1000, 1),
        }))
