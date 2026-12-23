# API endpoints

One FastAPI server, the `api/` folder, with one endpoint per app in `apps/`.

| Method | Path | Key needed | What it does |
|---|---|---|---|
| GET | `/health` | no | Liveness check, for load balancers |
| POST | `/anomaly` | yes | Flag values that jump away from their recent history |
| POST | `/classify` | yes | Which digit an 8×8 image shows |
| POST | `/delivery` | yes | How many minutes a delivery will take |

## Structure

```
api/
  main.py               builds the app: middleware, error handler, routers
  core/
    config.py           settings from env: API_KEY, body cap, limits, unsure threshold
    security.py         API key check, body size cap, 422 handler that never echoes input
  routes/               URL path, HTTP method, auth. Nothing else
    health.py  anomaly.py  classify.py  delivery.py
  controllers/          request schema in -> call service -> response schema out
    anomaly.py  classify.py  delivery.py
  services/             the models as the server uses them (weights loaded once)
    anomaly.py  classifier.py  delivery.py
  schemas/              request and response models: every validation rule lives here
    common.py  anomaly.py  classify.py  delivery.py
apps/                   the maths and training, runnable on their own (python3 -m apps.classify)
tests/test_api.py       calls every endpoint, in-process or against a live server
```

A request goes `routes -> controllers -> services -> apps/`. Each layer only calls the one below it.

To add an endpoint, e.g. `/search`:
1. `apps/search.py`: the algorithm.
2. `api/schemas/search.py`: input and output models.
3. `api/services/search.py`: load anything heavy once, expose one function.
4. `api/controllers/search.py`: schema in, service call, schema out.
5. `api/routes/search.py`: an `APIRouter` with `dependencies=secured`.
6. `api/main.py`: add `search` to the router list.
7. `tests/test_api.py`: good, bad and no-key calls.

## Run

```
pip install -r requirements.txt
python3 -m apps.classify    # train once: saves apps/classify_weights.npz, which the server loads
python3 -m apps.train       # train once: saves apps/delivery_weights.npz, which the server loads
export API_KEY=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")

uvicorn api.main:app --reload                                    # dev, http://127.0.0.1:8000
uvicorn api.main:app --workers 4 --host 0.0.0.0 \
  --ssl-keyfile key.pem --ssl-certfile cert.pem             # prod, https, one process per CPU core
```

Interactive docs: http://127.0.0.1:8000/docs. Click "Authorize" and paste the key.

For a local HTTPS test, a self-signed certificate:

```
openssl req -x509 -newkey rsa:2048 -nodes -days 30 -subj "/CN=127.0.0.1" \
  -addext "subjectAltName=IP:127.0.0.1" -keyout key.pem -out cert.pem
```

`*.pem` is in `.gitignore`. Never commit the key file or `API_KEY`.

## Security

| Protection | How | Response |
|---|---|---|
| API key | Header `X-API-Key` on every path except `/health` and the docs pages. Checked in middleware before the body is read, so callers without a key can't make the server parse anything. Compared with `secrets.compare_digest`, so response timing doesn't leak it | `401` |
| Fail closed | `API_KEY` missing or under 32 characters: the server refuses to start | crash at startup |
| HTTPS | uvicorn `--ssl-keyfile/--ssl-certfile`, or TLS at a reverse proxy in front | plain HTTP to the HTTPS port fails |
| Body size cap | Over 32 MB (by `Content-Length`) is refused before parsing | `413` |
| Strict input | `"3"` and `true` are not numbers. `NaN` and `Infinity` are rejected. Unknown fields (a typo like `windw`) are errors. Lengths and ranges checked | `422` |
| No echo | Error messages say which field and why, never repeat the input back | `422` |
| Bounded work | At most 1,000,000 values for `/anomaly`, exactly 64 for `/classify`, one delivery for `/delivery` | `422` |

Not covered by the app, do at the proxy (nginx, a cloud load balancer) in prod:
- Rate limiting per client.
- A hard body cap for chunked uploads with no `Content-Length` (nginx `client_max_body_size`).
- Rotating keys, or one key per client.

## GET /health

```
curl https://127.0.0.1:8443/health
```

```json
{"status": "ok"}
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
| `values` | list of numbers | required | In time order. 2 to 1,000,000 values |
| `window` | int | `50` | At least 2, and smaller than the number of values |
| `k` | float | `3` | Greater than 0. Lower flags more, higher flags less |

### Response

| Field | Type | Meaning |
|---|---|---|
| `count` | int | Number of flagged points |
| `anomalies` | list of `{index, value}` | Position (from 0) and value of each flagged point |

### Examples

```
curl -X POST https://127.0.0.1:8443/anomaly \
  -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"values": [100, 101, 99, 100, 102, 98, 100, 101, 99, 100, 180], "window": 10}'
```

| Input | Result |
|---|---|
| steady around 100, then `180` | `{"count": 1, "anomalies": [{"index": 10, "value": 180.0}]}` |
| steady around 100, then `101` | `{"count": 0, "anomalies": []}` |
| steady around 50, then a drop to `10` | `{"count": 1, "anomalies": [{"index": 15, "value": 10.0}]}` |

Drops are flagged as well as spikes: the rule uses `|z|`.

### Performance

1,000,000 values take about 0.1s of maths (about 1s end to end, mostly JSON). The z-scores use rolling sums, so cost grows with `n`, not `n × window`. The endpoint is a plain `def`, so the maths runs in a thread pool. Parsing the 20 MB JSON body still happens on the event loop: on a single process, `/health` waited up to 450 ms during one such request. Run with `--workers` so other processes keep answering.

## POST /classify

### Request body

| Field | Type | Rule |
|---|---|---|
| `pixels` | list of numbers | Exactly 64: an 8×8 image, row by row. Each 0 (blank) to 16 (full ink) |

The input must look like the training images: one digit, roughly centred, ink is the high value. A photo has to be converted first (grayscale, invert so ink is high, crop, shrink to 8×8, scale to 0..16). The server divides by 16 itself, same as training.

### Response

| Field | Type | Meaning |
|---|---|---|
| `digit` | int | Most likely digit, 0 to 9 |
| `probability` | float | Softmax probability of that digit |
| `unsure` | bool | `true` when `probability` is below 0.9: send to a person, don't trust it |
| `probabilities` | list of 10 floats | Probability of each digit 0..9, sums to 1 |

### Examples

```
curl -X POST https://127.0.0.1:8443/classify \
  -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"pixels": [0,0,7,15,13,1,0,0, 0,8,13,6,15,4,0,0, 0,2,1,13,13,0,0,0, 0,0,2,15,11,1,0,0, 0,0,0,1,12,12,1,0, 0,0,0,0,1,10,8,0, 0,0,8,4,5,14,9,0, 0,0,7,13,13,9,0,0]}'
```

| Input | Result |
|---|---|
| a handwritten 3 (above) | digit 3, probability 0.9996, `unsure: false` |
| a 0 the model never saw | digit 0, probability 0.9984, `unsure: false` |
| a blank image (64 zeros) | digit 4, probability 0.2448, `unsure: true` |
| all 360 unseen test digits | 98.3% correct |

The net always picks a digit, even for a blank image or a letter. `unsure` is the guard.

## POST /delivery

Predicts minutes with the `3 → 16 → 1` net from `apps/train.py`. The server standardises the inputs with the training mean and std, and turns the output back into minutes, both stored in `apps/delivery_weights.npz`.

### Request body

| Field | Type | Rule |
|---|---|---|
| `distance_km` | number | 0.5 to 15 |
| `traffic` | number | 0 (empty roads) to 1 (jammed) |
| `hour` | number | 0 up to, not including, 24. `17.5` is 5:30pm |

The ranges are the training data's. Outside them the net would be guessing, so the request is refused with `422`.

### Response

| Field | Type | Meaning |
|---|---|---|
| `minutes` | float | Predicted delivery time, 1 decimal |

### Examples

```
curl -X POST https://127.0.0.1:8443/delivery \
  -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"distance_km": 5, "traffic": 0, "hour": 3}'
```

| Input | Result | Truth (no noise) |
|---|---|---|
| 5 km, empty roads, 3am | `{"minutes": 25.3}` | 25 |
| 10 km, jammed, 3am | `{"minutes": 69.2}` | 70 |
| all 400 unseen test trips | RMSE 3.05 min | noise alone is 2 min |

Known gap: rush hour. The training data adds up to 8 min around 8:30 and 17:30. The 16-unit net learns one smooth hump peaking around 13:30 instead, so it is up to 8 min low at both rush peaks and a little high at midday. Distance and traffic are learned well. Fixes to try: more hidden units with longer training (64 units start to find both peaks), or feed the hour as `sin`/`cos` of the time of day.

## Errors

| Status | When | Body |
|---|---|---|
| `401` | `X-API-Key` missing or wrong | `{"detail": "missing or wrong X-API-Key"}` |
| `413` | body over 32 MB | `{"detail": "body too large"}` |
| `422` | input fails validation | `{"detail": [{"loc": [...], "msg": "..."}]}`, at most 10 errors |

`422` examples:

| Request | Why it fails |
|---|---|
| `/anomaly {"values": [1, 2, 3], "window": 5}` | window must be smaller than the number of values |
| `/anomaly {"values": ["1", "2", "3"]}` | strings are not numbers |
| `/anomaly {"values": [1, 2, 3], "window": 2, "k": 0}` | k must be greater than 0 |
| `/anomaly {"values": [1, 2, 3], "windw": 2}` | unknown field: a typo, not silently the default window |
| `/classify {"pixels": [1, 2]}` | must be exactly 64 values |
| `/classify` with `true`, `NaN` or a value outside 0..16 | not a finite number in range |
| `/delivery {"distance_km": 100, "traffic": 0, "hour": 3}` | outside the training range 0.5..15 km |

## Testing

```
python3 -m tests.test_api                                       # in-process, no server needed
API_URL=https://127.0.0.1:8443 API_KEY=$API_KEY API_CA=cert.pem python3 -m tests.test_api # live server
```

`API_CA` is only for a self-signed certificate. The test calls every endpoint with good inputs, bad inputs, no key and a wrong key, an oversized body, and a 1,000,000-value request. Prints `ok`.
