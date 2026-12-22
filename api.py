"""HTTP API over the apps in apps/. One endpoint per app, one server.

Setup: python3 -m apps.classify                           (train, saves apps/classify_weights.npz)
       export API_KEY=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
Run:   uvicorn api:app --reload                           (dev, http)
       uvicorn api:app --workers 4 --host 0.0.0.0 \\
         --ssl-keyfile key.pem --ssl-certfile cert.pem    (prod, https, one process per CPU core)
Docs:  http://127.0.0.1:8000/docs   ("Authorize" button takes the key)

Every endpoint except /health needs header  X-API-Key: <API_KEY>.
"""
import os
import secrets
from typing import Annotated

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, model_validator

from apps import anomaly, classify

# ============================================================
# Security
# ============================================================

# fail closed: no key, or a guessable one, means the server doesn't start
API_KEY = os.environ.get("API_KEY", "")
if len(API_KEY) < 32:
    raise RuntimeError(
        "set API_KEY to at least 32 characters: "
        "export API_KEY=$(python3 -c \"import secrets; print(secrets.token_urlsafe(32))\")"
    )

key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_key(key: str | None = Security(key_header)):
    # compare_digest takes the same time whether the first or last character
    # differs, so response timing doesn't leak the key one character at a time
    if key is None or not secrets.compare_digest(key.encode(), API_KEY.encode()):
        raise HTTPException(401, "missing or wrong X-API-Key", headers={"WWW-Authenticate": "APIKey"})


app = FastAPI(title="ai-lab")
secured = [Depends(require_key)]

# 1,000,000 numbers as JSON is about 20 MB; refuse anything bigger before parsing it
MAX_BODY = 32 * 1024 * 1024


@app.middleware("http")
async def limit_body(request: Request, call_next):
    # ponytail: trusts Content-Length; a chunked body without one gets through.
    # In prod the reverse proxy (nginx client_max_body_size) is the hard cap.
    size = request.headers.get("content-length", "0")
    if not size.isdigit() or int(size) > MAX_BODY:
        return JSONResponse({"detail": "body too large"}, status_code=413)
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # FastAPI's default 422 echoes the bad input back. A raw NaN in it can't be
    # written as JSON (500 instead of 422), and echoing 1M values is wasteful.
    # Say where and why, not what was sent.
    errors = [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()[:10]]
    return JSONResponse({"detail": errors}, status_code=422)


@app.get("/health")
def health():
    return {"status": "ok"}


# strict: "3" and true are not numbers. allow_inf_nan: NaN and Infinity are rejected.
STRICT = {"strict": True, "allow_inf_nan": False}


# ============================================================
# /anomaly
# ============================================================

class AnomalyIn(BaseModel):
    # cap bounds the work: zscores is O(n), 1e6 values take about 0.1s
    values: list[float] = Field(min_length=2, max_length=1_000_000, description="numbers in time order")
    window: int = Field(50, ge=2)
    k: float = Field(3, gt=0)

    model_config = STRICT

    @model_validator(mode="after")
    def window_fits(self):
        if self.window >= len(self.values):
            raise ValueError("window must be smaller than the number of values")
        return self


class Anomaly(BaseModel):
    index: int
    value: float


class AnomalyOut(BaseModel):
    count: int
    anomalies: list[Anomaly]


# plain `def`, not `async def`: the maths is CPU work, so FastAPI runs it in a
# thread pool and the event loop stays free for other requests
@app.post("/anomaly", dependencies=secured)
def detect_anomalies(body: AnomalyIn) -> AnomalyOut:
    idx = anomaly.flag(body.values, body.window, body.k)
    return AnomalyOut(
        count=len(idx),
        anomalies=[Anomaly(index=i, value=body.values[i]) for i in idx],
    )


# ============================================================
# /classify
# ============================================================

weights = classify.load()  # once at startup; the server never trains
UNSURE_BELOW = 0.9         # top probability under this: send to a person, don't trust it


class ClassifyIn(BaseModel):
    # training images: 8x8, row by row, 0 = blank .. 16 = full ink
    pixels: list[Annotated[float, Field(ge=0, le=16)]] = Field(
        min_length=64, max_length=64, description="8x8 image, row by row, each 0..16")

    model_config = STRICT


class ClassifyOut(BaseModel):
    digit: int
    probability: float
    unsure: bool
    probabilities: list[float]


@app.post("/classify", dependencies=secured)
def classify_digit(body: ClassifyIn) -> ClassifyOut:
    x = np.array(body.pixels)[None, :] / 16  # same scaling as training
    probs = classify.predict_proba(weights, x)[0]
    digit = int(probs.argmax())
    return ClassifyOut(
        digit=digit,
        probability=round(float(probs[digit]), 4),
        unsure=bool(probs[digit] < UNSURE_BELOW),
        probabilities=[round(float(p), 4) for p in probs],
    )
