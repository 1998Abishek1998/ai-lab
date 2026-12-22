"""API key check (before the body is read), body size cap, and a 422 handler that never echoes input."""
import secrets

from fastapi import Depends, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

from api.core.config import API_KEY, MAX_BODY

key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


UNAUTHORISED = {"detail": "missing or wrong X-API-Key"}
CHALLENGE = {"WWW-Authenticate": "APIKey"}


def key_ok(key: str | None) -> bool:
    # compare_digest takes the same time whether the first or last character
    # differs, so response timing doesn't leak the key one character at a time
    return key is not None and secrets.compare_digest(key.encode(), API_KEY.encode())


def require_key(key: str | None = Security(key_header)):
    if not key_ok(key):
        raise HTTPException(401, UNAUTHORISED["detail"], headers=CHALLENGE)


# pass to a router: shows the lock and "Authorize" in /docs, and checks the key
# again in case a route is ever reached without guard
secured = [Depends(require_key)]


# no key needed: health checks and the docs pages (they hold no data)
OPEN_PATHS = {"/health", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}


async def guard(request: Request, call_next):
    """Runs before FastAPI reads the body. Without it, FastAPI parses the JSON
    first and only then runs require_key, so anyone without a key could make
    the server parse 32 MB."""
    if request.url.path not in OPEN_PATHS:
        if not key_ok(request.headers.get("x-api-key")):
            return JSONResponse(UNAUTHORISED, status_code=401, headers=CHALLENGE)
    # ponytail: trusts Content-Length; a chunked body without one gets through.
    # In prod the reverse proxy (nginx client_max_body_size) is the hard cap.
    size = request.headers.get("content-length", "0")
    if not size.isdecimal() or int(size) > MAX_BODY:  # isdecimal: "²" is a digit but int() rejects it
        return JSONResponse({"detail": "body too large"}, status_code=413)
    return await call_next(request)


async def validation_error(_: Request, exc: RequestValidationError):
    # FastAPI's default 422 echoes the bad input back. A raw NaN in it can't be
    # written as JSON (500 instead of 422), and echoing 1M values is wasteful.
    # Say where and why, not what was sent.
    errors = [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()[:10]]
    return JSONResponse({"detail": errors}, status_code=422)
