"""Settings, read once at startup. Everything tunable lives here."""
import os

# fail closed: no key, or a guessable one, means the server doesn't start
API_KEY = os.environ.get("API_KEY", "")
if len(API_KEY) < 32:
    raise RuntimeError(
        "set API_KEY to at least 32 characters: "
        "export API_KEY=$(python3 -c \"import secrets; print(secrets.token_urlsafe(32))\")"
    )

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
