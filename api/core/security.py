"""API key check, body size cap, and a 422 handler that never echoes input."""
import secrets

from fastapi import Depends, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

from api.core.config import API_KEY, MAX_BODY

key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_key(key: str | None = Security(key_header)):
    # compare_digest takes the same time whether the first or last character
    # differs, so response timing doesn't leak the key one character at a time
    if key is None or not secrets.compare_digest(key.encode(), API_KEY.encode()):
        raise HTTPException(401, "missing or wrong X-API-Key", headers={"WWW-Authenticate": "APIKey"})


secured = [Depends(require_key)]  # pass to a router: every route on it needs the key


async def limit_body(request: Request, call_next):
    # ponytail: trusts Content-Length; a chunked body without one gets through.
    # In prod the reverse proxy (nginx client_max_body_size) is the hard cap.
    size = request.headers.get("content-length", "0")
    if not size.isdigit() or int(size) > MAX_BODY:
        return JSONResponse({"detail": "body too large"}, status_code=413)
    return await call_next(request)


async def validation_error(_: Request, exc: RequestValidationError):
    # FastAPI's default 422 echoes the bad input back. A raw NaN in it can't be
    # written as JSON (500 instead of 422), and echoing 1M values is wasteful.
    # Say where and why, not what was sent.
    errors = [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()[:10]]
    return JSONResponse({"detail": errors}, status_code=422)
