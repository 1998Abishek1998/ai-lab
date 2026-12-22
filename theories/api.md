# API endpoints (FastAPI)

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

# Flask API: digit classifier

Separate app in `flask_api.py`, serving the trained net from `apps/classify.py`.
It loads `apps/classify_weights.npz` once at startup; the server never trains.

```
python3 -m apps.classify                    # train, check, save weights (once, and after any retrain)
flask --app flask_api run --port 5000       # dev, http://127.0.0.1:5000
gunicorn -w 4 -b 0.0.0.0:5000 flask_api:app # prod (pip install gunicorn)
```

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Liveness check |
| POST | `/classify` | Which digit an 8×8 image shows |

## POST /classify

### Request body

| Field | Type | Rule |
|---|---|---|
| `pixels` | list of numbers | Exactly 64: an 8×8 image, row by row. Each 0 (blank) to 16 (full ink), finite |

The input must look like the training images: one digit, roughly centred, ink is the high value. A photo has to be converted first (grayscale, invert so ink is high, crop, shrink to 8×8, scale to 0..16). The server divides by 16 itself, same as training.

### Response

| Field | Type | Meaning |
|---|---|---|
| `digit` | int | Most likely digit, 0 to 9 |
| `probability` | float | Softmax probability of that digit |
| `unsure` | bool | `true` when `probability` is below 0.9: send to a person, don't trust it |
| `probabilities` | list of 10 floats | Probability of each digit 0..9, sums to 1 |

The net always picks a digit, even for a blank image or a letter. `unsure` is the guard: a blank image comes back as digit 4 with probability 0.24, `unsure: true`.

### Example

```
curl -X POST http://127.0.0.1:5000/classify \
  -H "Content-Type: application/json" \
  -d '{"pixels": [0,0,7,15,13,1,0,0, 0,8,13,6,15,4,0,0, 0,2,1,13,13,0,0,0, 0,0,2,15,11,1,0,0, 0,0,0,1,12,12,1,0, 0,0,0,0,1,10,8,0, 0,0,8,4,5,14,9,0, 0,0,7,13,13,9,0,0]}'
```

```json
{"digit": 3, "probability": 0.9996, "unsure": false,
 "probabilities": [0.0, 0.0, 0.0001, 0.9996, 0.0, 0.0001, 0.0, 0.0, 0.0001, 0.0002]}
```

### Errors

Bad input returns `400` with `{"error": "<message>"}`, never a crash:

| Request | Why it fails |
|---|---|
| not JSON, or not an object | body must be a JSON object |
| `{"pixels": [1, 2]}` | must be exactly 64 values |
| `{"pixels": ["a", ...]}`, `true`, `NaN` | must be finite numbers |
| a value below 0 or above 16 | out of range |

### Testing

```
python3 test_flask_api.py   # in-process, no server needed
```

Sends all 360 held-out test digits through the endpoint (accuracy 0.983, same as training), checks the blank image is `unsure`, and checks every bad input gets a 400. Prints `ok`.
