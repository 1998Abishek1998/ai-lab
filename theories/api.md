# API endpoints

HTTP API over the apps in `apps/`, defined in `api.py`. One endpoint per app.

```
pip install -r requirements.txt
uvicorn api:app --reload                     # dev, http://127.0.0.1:8000
uvicorn api:app --workers 4 --host 0.0.0.0   # prod, one process per CPU core
```

Interactive docs (try every endpoint in the browser): http://127.0.0.1:8000/docs

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Liveness check |
| POST | `/anomaly` | Flag values that jump away from their recent history |

## GET /health

Returns `{"status": "ok"}` when the server is up.

```
curl http://127.0.0.1:8000/health
```

## POST /anomaly

Flags point `i` when its z-score against the `window` values before it is larger than `k`:

```
z_i = (x_i - mean(window before i)) / std(window before i)
flag i  if  |z_i| > k
```

- `x_i` is left out of its own window, so a spike can't widen its own std.
- The first `window` points have no history and are never flagged.
- Flat history (std ≈ 0): any change at all is flagged.

### Request body

| Field | Type | Default | Rule |
|---|---|---|---|
| `values` | list of numbers | required | In time order. 2 to 1,000,000 values, no `NaN` or `Infinity` |
| `window` | int | `50` | At least 2, and smaller than the number of values |
| `k` | float | `3` | Greater than 0. Lower flags more, higher flags less |

### Response

| Field | Type | Meaning |
|---|---|---|
| `count` | int | Number of flagged points |
| `anomalies` | list of `{index, value}` | Position (from 0) and value of each flagged point |

### Example

```
curl -X POST http://127.0.0.1:8000/anomaly \
  -H "Content-Type: application/json" \
  -d '{"values": [100, 101, 99, 100, 102, 98, 100, 101, 99, 100, 180], "window": 10}'
```

```json
{"count": 1, "anomalies": [{"index": 10, "value": 180.0}]}
```

### Errors

Bad input returns `422` with a message saying which field failed, never a crash:

| Request | Why it fails |
|---|---|
| `{"values": [1, 2, 3], "window": 5}` | window must be smaller than the number of values |
| `{"values": ["a", "b"]}` | values must be numbers |
| `{"values": [1, 2, 3], "window": 2, "k": 0}` | k must be greater than 0 |
| 1,000,001 values | over the cap |

### Performance

1,000,000 values take about 0.1s of maths: the z-scores use rolling sums, so cost grows with `n`, not `n × window`. The endpoint is a plain `def`, so FastAPI runs it in a thread pool and other requests are not blocked.

## Testing

```
python3 test_api.py                                  # in-process, no server needed
API_URL=http://127.0.0.1:8000 python3 test_api.py    # against a running server
```

Prints `ok` when every check passes.
