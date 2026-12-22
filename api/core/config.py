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
