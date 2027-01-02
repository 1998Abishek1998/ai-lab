"""Settings, read once at startup. Everything tunable lives here."""
import os
import re

from api.core.password import check

# API keys, one per client, so one client can be cut off without touching the others.
#   API_KEYS="shop=<key>,mobile=<key>"   name=key pairs; the name shows up in the access log
#   API_KEY="<key>"                      single key, logged as client "default"
# Both can be set. Rotate: add the new key, deploy, move the client over, remove the old one, deploy.
# Fail closed: no key, or a guessable one, means the server doesn't start.
_GENERATE = "python3 -c \"import secrets; print(secrets.token_urlsafe(32))\""


def _parse_keys(api_keys, api_key):
    pairs = [p.partition("=") for p in api_keys.split(",") if p.strip()]
    keys = {name.strip(): key.strip() for name, _, key in pairs}
    if len(keys) != len(pairs):
        raise RuntimeError("API_KEYS: a client name is used twice")
    if api_key:
        keys.setdefault("default", api_key)
    if not keys:
        raise RuntimeError(f"set API_KEY or API_KEYS. Make a key with: {_GENERATE}")
    for name, key in keys.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", name):
            raise RuntimeError(f"API_KEYS: client name {name!r} must be 1-32 of A-Z a-z 0-9 _ -")
        if len(key) < 32:
            raise RuntimeError(f"key for client {name!r} is under 32 characters. Make one with: {_GENERATE}")
    if len(set(keys.values())) != len(keys):
        raise RuntimeError("API_KEYS: two clients share a key, so the log couldn't tell them apart")
    return keys


API_KEYS = _parse_keys(os.environ.get("API_KEYS", ""), os.environ.get("API_KEY", ""))

# UI login: one password, its scrypt hash here (make one with: python3 -m api.core.password).
# Unset: no /login, the UI uses an API key. Set but malformed: the server doesn't start.
UI_PASSWORD_HASH = os.environ.get("UI_PASSWORD_HASH", "").strip() or None
if UI_PASSWORD_HASH:
    try:
        check("", UI_PASSWORD_HASH)  # one scrypt run: also catches n, r, p that scrypt refuses (~50 ms, once)
    except ValueError as e:
        raise RuntimeError(str(e)) from None

# which route files this process serves: "all", or a comma list like "search".
# Lets /search (torch, ~1 GB per worker) run as its own service, so the light
# endpoints don't each carry a copy of the embedding model. See docker-compose.yml.
ROUTES = os.environ.get("ROUTES", "all")

# set at image build (docker build --build-arg GIT_SHA=$(git rev-parse HEAD)); "dev" when run from a checkout
GIT_SHA = os.environ.get("GIT_SHA", "dev")

# 1,000,000 numbers as JSON is about 20 MB; refuse anything bigger before parsing it
MAX_BODY = 32 * 1024 * 1024

# /anomaly: zscores is O(n), 1e6 values take about 0.1s
MAX_VALUES = 1_000_000

# /classify: top probability under this means "send to a person, don't trust it"
UNSURE_BELOW = 0.9

# /delivery/batch, /classify/batch: rows per request. 1,000 images is 64,000 numbers, about 300 KB
MAX_BATCH = 1_000

# lru_cache size for single predictions, per worker process (not shared: a network cache
# like Redis costs ~100x more per lookup than the 5-10 us forward pass it would save)
CACHE_SIZE = 10_000

# /search: longest question in characters, and most results per request
MAX_QUESTION = 500
MAX_K = 20

# /recommend, /recommend/similar: most items per request
MAX_ITEMS = 50

# /generate: longest prompt (characters) and most new bytes per request.
# One forward pass per new byte (~0.1 ms each), so 1,000 is about 0.1 s
MAX_PROMPT = 500
MAX_GENERATE = 1_000
