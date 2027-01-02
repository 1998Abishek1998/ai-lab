"""API key or UI session check (before the body is read), body size cap, and a 422 handler that never echoes input."""
import secrets

from fastapi import Depends, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader, HTTPBearer

from api.core.config import API_KEYS, MAX_BODY, UI_PASSWORD_HASH
from api.core.password import token_ok

key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
bearer = HTTPBearer(auto_error=False, description="Session token from POST /login")


UNAUTHORISED = {"detail": "missing or wrong X-API-Key or session"}
CHALLENGE = {"WWW-Authenticate": "APIKey"}


def client_for(key: str | None) -> str | None:
    """Client name for this key, or None. Never compare keys with ==."""
    if key is None:
        return None
    found = None
    for name, real in API_KEYS.items():
        # compare_digest takes the same time whether the first or last character
        # differs, so response timing doesn't leak a key one character at a time.
        # No early exit: every key is compared, so timing doesn't say which one matched
        if secrets.compare_digest(key.encode(), real.encode()):
            found = name
    return found


def caller(key: str | None, authorization: str | None) -> str | None:
    """Client name for an API key, "ui" for a valid session token from /login, else None."""
    if (name := client_for(key)) is not None:
        return name
    scheme, _, token = (authorization or "").partition(" ")
    if UI_PASSWORD_HASH and scheme.lower() == "bearer" and token_ok(token.strip(), UI_PASSWORD_HASH):
        return "ui"
    return None


def require_key(request: Request, key: str | None = Security(key_header), _=Security(bearer)):
    if caller(key, request.headers.get("authorization")) is None:
        raise HTTPException(401, UNAUTHORISED["detail"], headers=CHALLENGE)


# pass to a router: shows the lock and "Authorize" in /docs, and checks the key
# again in case a route is ever reached without guard
secured = [Depends(require_key)]


# no key needed: health checks and the docs pages (they hold no data)
# /login too: with UI_PASSWORD_HASH unset the route isn't there, so the answer is 404 ("no password login"),
# not a 401 the UI would read as a wrong password
OPEN_PATHS = {"/health", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json", "/login"}

# the browser UI (ui/): static files only, no data. Its API calls still send the key
UI_CSP = "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"


def is_ui(path: str) -> bool:
    return path == "/ui" or path.startswith("/ui/")


async def guard(request: Request, call_next):
    """Runs before FastAPI reads the body. Without it, FastAPI parses the JSON
    first and only then runs require_key, so anyone without a key could make
    the server parse 32 MB."""
    if is_ui(request.url.path):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = UI_CSP
        return response
    if request.url.path not in OPEN_PATHS:
        request.state.client = caller(request.headers.get("x-api-key"), request.headers.get("authorization"))
        if request.state.client is None:
            return JSONResponse(UNAUTHORISED, status_code=401, headers=CHALLENGE)
    # a chunked body has no Content-Length to check, so it's refused: JSON clients always send one,
    # and nginx (client_max_body_size) buffers bodies and passes a Content-Length on
    if "transfer-encoding" in request.headers:
        return JSONResponse({"detail": "send a Content-Length, chunked bodies are refused"}, status_code=411)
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
