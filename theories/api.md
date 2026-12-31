# API endpoints

One FastAPI server, the `api/` folder, with one endpoint per app in `apps/`.

| Method | Path | Key needed | What it does |
|---|---|---|---|
| GET | `/health` | no | Liveness check, for load balancers |
| POST | `/anomaly` | yes | Flag values that jump away from their recent history |
| POST | `/classify` | yes | Which digit an 8×8 image shows |
| POST | `/classify/batch` | yes | Up to 1,000 images in one call |
| POST | `/delivery` | yes | How many minutes a delivery will take |
| POST | `/delivery/batch` | yes | Up to 1,000 deliveries in one call |
| POST | `/delivery/v2` | yes | Delivery minutes from 6 features: distance, zone, hour, weekday, weight, payment |
| POST | `/delivery/v2/batch` | yes | Up to 1,000 of those in one call |
| POST | `/search` | yes | Closest glossary entries to a question (`k` up to 20) |
| POST | `/recommend` | yes | Top items a user hasn't rated yet, or the best items overall for a new user |
| POST | `/recommend/similar` | yes | Items most like a given item |

## Structure

```
api/
  main.py               builds the app: middleware, error handler, routers
  core/
    config.py           settings from env: API keys per client, ROUTES, GIT_SHA, body cap, limits, batch cap, cache size
    security.py         API key check, body size cap, 422 handler that never echoes input
    access_log.py       one JSON line per request: id, client, path, status, ms
  routes/               URL path, HTTP method, auth. Nothing else
    health.py  version.py  anomaly.py  classify.py  delivery.py  delivery_v2.py  generate.py  recommend.py  search.py
  controllers/          request schema in -> call service -> response schema out
    anomaly.py  classify.py  delivery.py  delivery_v2.py  generate.py  recommend.py  search.py
  services/             the models as the server uses them (weights loaded once)
    anomaly.py  classifier.py  delivery.py  delivery_v2.py  generate.py  recommend.py  search.py
  schemas/              request and response models: every validation rule lives here
    common.py  anomaly.py  classify.py  delivery.py  delivery_v2.py  generate.py  recommend.py  search.py
apps/                   the maths and training, runnable on their own (python3 -m apps.classify)
tests/test_api.py       calls every endpoint, in-process or against a live server
deploy/nginx.conf       reverse proxy: TLS, rate limit per client, hard body cap, /search to its own service
docker-compose.yml      nginx + api + search, only nginx reachable from outside
.github/workflows/ci.yml  every push: maths checks, API tests, docker build and health check
requirements-server.txt   pinned server deps (the Dockerfile installs these); requirements.txt adds training and tests
```

A request goes `routes -> controllers -> services -> apps/`. Each layer only calls the one below it.

To add an endpoint, e.g. `/search`:
1. `apps/search.py`: the algorithm.
2. `api/schemas/search.py`: input and output models.
3. `api/services/search.py`: load anything heavy once, expose one function.
4. `api/controllers/search.py`: schema in, service call, schema out.
5. `api/routes/search.py`: an `APIRouter` with `dependencies=secured`.
6. `api/main.py`: add `"search"` to `ALL`.
7. `tests/test_api.py`: good, bad and no-key calls.

## Run

```
pip install -r requirements.txt
python3 -m apps.classify    # train once: saves apps/classify_weights.npz, which the server loads
python3 -m apps.train       # train once: saves apps/delivery_weights.npz, which the server loads
python3 -m apps.delivery_v2 # train once: saves apps/delivery_v2_model.pkl, which the server loads
export API_KEY=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")

uvicorn api.main:app --reload --reload-include '*.npz'           # dev, http://127.0.0.1:8000; also restarts after a retrain
uvicorn api.main:app --workers 4 --host 0.0.0.0 \
  --ssl-keyfile key.pem --ssl-certfile cert.pem             # prod, https, one process per CPU core
```

Interactive docs: http://127.0.0.1:8000/docs. Click "Authorize" and paste the key.

In a container (weights are copied in, so train first):

```
docker build --build-arg GIT_SHA=$(git rev-parse HEAD) -t ai-lab .
docker run -p 8000:8000 -e API_KEY=$API_KEY -e WORKERS=8 ai-lab
```

Production, on one machine: nginx in front, `/search` in its own container (`docker-compose.yml`):

```
mkdir certs   # cert.pem + key.pem: a real certificate, or the self-signed one below
export API_KEYS="shop=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))'),mobile=..."
GIT_SHA=$(git rev-parse HEAD) docker compose up --build -d
```

| Container | Serves | Why separate |
|---|---|---|
| `nginx` | ports 80 (redirect) and 443 | TLS, 20 requests/s per key (burst 40, then `429`), 32 MB cap on every body, chunked or not |
| `api` | every endpoint except `/search`, 4 workers | numpy models, a few MB each |
| `search` | `/search`, 2 workers | each worker holds torch and the embedding model; the light endpoints don't carry it |

`ROUTES` picks the endpoints a process serves (`all`, or e.g. `anomaly,delivery`); only their models load. `/docs` on each container lists only its own endpoints.

### Settings

| Env | Default | Meaning |
|---|---|---|
| `API_KEYS` | none | `name=key,name=key`, one key per client, each 32+ characters. The name is logged, the key never is |
| `API_KEY` | none | one key, logged as client `default`. Either this or `API_KEYS` (or both) must be set |
| `ROUTES` | `all` | which endpoints this process serves |
| `WORKERS` | `4` | uvicorn processes in the container |
| `GIT_SHA` | `dev` | set at build; returned by `/version` |
| `FORWARDED_ALLOW_IPS` | `127.0.0.1` | proxies trusted for `X-Forwarded-For`; compose sets `*`, only nginx can reach the app |

Rotate a key without downtime: add the new key to `API_KEYS`, deploy, move the client to it, remove the old one, deploy. Revoke a client: remove its pair, deploy.

For a local HTTPS test, a self-signed certificate:

```
openssl req -x509 -newkey rsa:2048 -nodes -days 30 -subj "/CN=127.0.0.1" \
  -addext "subjectAltName=IP:127.0.0.1" -keyout key.pem -out cert.pem
```

`*.pem` is in `.gitignore`. Never commit the key file or `API_KEY`.

## Browser UI

`ui/` is served at `/ui/` by the same process: open http://127.0.0.1:8000/ui/, paste the key on Connect. Plan and design: [contexts/ui_plan.md](../contexts/ui_plan.md).

- `/ui` and `/ui/...` need no key (static files, no data). Every API call the page makes still sends `X-API-Key`, so nothing else opens up.
- The key is kept in `sessionStorage`: gone when the tab closes, never in a URL.
- `/ui` responses carry `Content-Security-Policy: default-src 'self'`: no inline script, no CDN. Fonts are in `ui/fonts/`.
- Same origin as the API, so no CORS. Behind nginx it goes through `location /` like any other path.

## Security

| Protection | How | Response |
|---|---|---|
| API key | Header `X-API-Key` on every path except `/health` and the docs pages. One key per client (`API_KEYS`), so one can be revoked alone. Checked in middleware before the body is read, so callers without a key can't make the server parse anything. Compared with `secrets.compare_digest`, so response timing doesn't leak it | `401` |
| Fail closed | No key, a key under 32 characters, a name used twice or two clients sharing a key: the server refuses to start | crash at startup |
| Rate limit | nginx, 20 requests/s per key (per IP without one), burst 40 | `429` |
| HTTPS | nginx in `docker-compose.yml` (TLS 1.2+, HSTS, port 80 redirects), or uvicorn `--ssl-keyfile/--ssl-certfile` on its own | plain HTTP is redirected |
| Open UI files | `/ui` and `/ui/...` skip the key check, nothing else does: `/uix` and `/ui/../version` are still `401`. CSP `default-src 'self'` on them | none |
| Body size cap | Over 32 MB: the app checks `Content-Length` before parsing, nginx also caps chunked bodies | `413` |
| Strict input | `"3"` and `true` are not numbers. `NaN` and `Infinity` are rejected. Unknown fields (a typo like `windw`) are errors. Lengths and ranges checked | `422` |
| No echo | Error messages say which field and why, never repeat the input back | `422` |
| Bounded work | At most 1,000,000 values for `/anomaly`, exactly 64 for `/classify`, at most 1,000 rows for the `/batch` endpoints, at most 500 characters and 20 results for `/search`, at most 50 items for `/recommend` | `422` |

| Load shedding | uvicorn `--limit-concurrency 200` per worker (in the Dockerfile): past that, `503` at once instead of a growing queue | `503` |
| Worker recycling | `--limit-max-requests 100000` with jitter: each worker restarts after ~100k requests, one at a time, so a slow leak can't build up. 0 of 4,000 requests failed across 6 restarts | none |
| Graceful stop | `--timeout-graceful-shutdown 20`, and `exec` in the Dockerfile so `docker stop` reaches uvicorn | in-flight requests finish |

Rate limits, the chunked-body cap and TLS live in `deploy/nginx.conf`. Running the app without nginx in front means none of those three apply.

## Logs

One JSON line per request on stdout, from `api/core/access_log.py` (uvicorn's own access log is off):

```json
{"ts": "2026-12-25T22:20:37+0545", "id": "demo-1", "client": "shop", "ip": "127.0.0.1", "method": "GET", "path": "/version", "status": 200, "ms": 2.2}
```

- `id`: the caller's `X-Request-ID` if it is 1-64 of `A-Z a-z 0-9 . _ -`, otherwise a new one. Returned in the `X-Request-ID` response header: ask for it in bug reports.
- `client`: the name from `API_KEYS`, `null` for no or wrong key. Keys, bodies and query strings are never logged.
- `status` is `500` when the handler crashed.

Metrics come from these lines: point the log platform (Loki, CloudWatch, Datadog) at stdout and chart requests, error rate and latency per path and client. There's no `/metrics` endpoint, because each of the 4 workers would only report its own share.

## GET /version

Behind the key. Which commit and which model files this process serves: SHA-256 (first 12 hex) of each weights file and the glossary, taken at startup.

```json
{"git_sha": "3ed2c96...", "models": {"classify_weights.npz": "be7dd9a035e8", "glossary.md": "d05de4aaee34"}}
```

Two servers giving different answers: compare their `/version`.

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

The browser UI does this conversion ("Use a photo" on the Digits page, `photoToPixels()` in `ui/logic.js`), the way the training scans were made: a 32×32 black-and-white crop, then ink pixels per 4×4 block. On the 360 test digits turned into blurred, rotated photos it scores 97% (98.3% on the clean scans), printed font digits 85%. Drawing on the Digits page goes through the same preparation: a digit drawn small, off-centre or flat scores 97%, against 31% when the drawing was sent as drawn. The model is trained on varied copies of the digits prepared the same way, so round 0s and open 6s read right (see `theories/notes.md`).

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
| a handwritten 3 (above) | digit 3, probability 0.9999, `unsure: false` |
| a 0 the model never saw | digit 0, probability 0.9999, `unsure: false` |
| a blank image (64 zeros) | digit 4, probability 0.3518, `unsure: true` |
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

## POST /delivery/v2

Predicts minutes with the `HistGradientBoostingRegressor` from `apps/delivery_v2.py` (test MAE 4.15 min, vs 10.36 for the per-zone median). The served model is trained on all 12 months with `learning_rate=0.1`, and saved with its training statistics (fill values, means, stds, categories) in `apps/delivery_v2_model.pkl`. The server and the training asserts both call `delivery_v2.predict_minutes`, so serving can't encode differently from training.

`/delivery` (the 3-feature net) stays as it is.

### Request body

| Field | Type | Rule |
|---|---|---|
| `distance_km` | number | 0.5 to 15 |
| `zone` | string | `centre`, `old_town`, `harbour`, `university`, `suburbs`, `airport`, or `unknown` |
| `hour` | number | 0 up to, not including, 24. `17.5` is 5:30pm |
| `weekday` | int | 0 (Monday) to 6 (Sunday) |
| `weight_kg` | number or null | 0.1 to 30. Optional: leave it out or send `null` when not known, the same as a missing weight in training |
| `payment` | string | `card`, `cash` or `wallet` |

The ranges and lists are the training data's. Outside them the model would be guessing, so the request is refused with `422`. A misspelt zone is a `422` too, not a silent "unseen category".

### Response

| Field | Type | Meaning |
|---|---|---|
| `minutes` | float | Predicted delivery time, 1 decimal |

### Examples

```
curl -X POST https://127.0.0.1:8443/delivery/v2 \
  -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"distance_km": 5, "zone": "centre", "hour": 17.5, "weekday": 4, "weight_kg": 2, "payment": "cash"}'
```

All 5 km:

| Input | Result |
|---|---|
| centre, Friday 17:30, 2 kg, cash | `{"minutes": 51.8}` |
| suburbs, same | `{"minutes": 31.7}` |
| centre, Friday 3am, 2 kg, card | `{"minutes": 44.8}` |
| centre, Saturday 17:30, 2 kg, cash | `{"minutes": 49.1}` |
| centre, Friday 17:30, 20 kg, cash | `{"minutes": 56.9}` |
| centre, Friday 17:30, weight not known, cash | `{"minutes": 52.1}` |

Known gap: drift. The data gets ~1% slower each month and no feature tells the model the date, so it will under-predict more as time passes. Retrain monthly (`python3 -m apps.delivery_v2`, then restart). See [contexts/delivery_v2.md](../contexts/delivery_v2.md#time-split-vs-random-split).

The model file is a pickle: loading it runs code. The server only loads the one baked into the image by our own training, never one from a request or upload. It must be loaded by the scikit-learn version that wrote it, so it is pinned once, in `requirements-server.txt`, which `requirements.txt` includes.

## POST /search

Semantic search over `theories/glossary.md` with `apps/search.py`. Each glossary entry is embedded once at startup (sentence-transformers `all-MiniLM-L6-v2`, runs locally) and stored as a unit-length row of `M`. A question is embedded the same way, and `M @ q` gives one cosine per entry.

### Request body

| Field | Type | Default | Rule |
|---|---|---|---|
| `question` | string | required | 1 to 500 characters after trimming spaces. Only spaces counts as empty |
| `k` | int | `5` | 1 to 20: how many entries to return |

### Response

| Field | Type | Meaning |
|---|---|---|
| `results` | list of hits | Best first, `k` of them |
| `results[].term` | string | Glossary term, e.g. `"Chain rule"` |
| `results[].section` | string | Glossary heading it sits under |
| `results[].score` | float | Cosine, -1..1. Ranks entries for this question only, don't compare scores across questions |
| `results[].text` | string | The whole entry, markdown, with its example and formula lines |

### Examples

```
curl -X POST https://127.0.0.1:8443/search \
  -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"question": "how do I measure angle between vectors", "k": 3}'
```

| Question | Top 3 (score) |
|---|---|
| how do I measure angle between vectors | Angle 0.70, Euclidean distance 0.51, Cosine similarity 0.50 |
| why is my test score much worse than train | Overfitting 0.53, Data leakage 0.46, Learning rate 0.39 |
| `chain rule`, `k: 1` | Chain rule 0.52, section "Chain rule and backprop" |
| what is the weather in Paris | Noise floor 0.15, Sigmoid 0.14, Vanishing gradient 0.14 |

Search always returns `k` entries, even for an off-topic question. Low scores (below about 0.3) mean nothing in the glossary matches.

### Performance

Startup loads the model (~90 MB) and embeds every entry, a few seconds per worker. A request is one question embedding (milliseconds) plus one small matmul. Each worker keeps an `lru_cache` of the top 20 for 10,000 recent questions, so a repeat question with any `k` skips the model. The glossary is read at startup: restart the server after editing it.

## POST /generate

Continues a prompt with `apps/tiny_lm.py`, the byte-level model with one attention head. It writes one UTF-8 byte at a time: softmax over the 256 possible bytes, sample, feed it back in. It sees only the last 32 bytes. Trained by default on `theories/*.md`, so it writes markdown-looking text with half-formed words, not sentences. To serve a model of other text, run `python3 -m apps.tiny_lm your.txt` and restart the server.

### Request body

| Field | Type | Default | Rule |
|---|---|---|---|
| `prompt` | string | required | 1 to 500 characters, not trimmed. Any language or emoji: it is read as bytes |
| `length` | int | `200` | 1 to 1,000 new bytes. ASCII is one byte per character, other characters 2 to 4 |
| `temperature` | float | `0.8` | above 0, at most 2. Low = safer, repetitive. High = wilder, more typos |
| `seed` | int | none | 0 or more. Same seed and inputs, same text. Leave out for a new sample each call |

### Response

| Field | Type | Meaning |
|---|---|---|
| `prompt` | string | The prompt, as sent |
| `text` | string | Only the new bytes, decoded. A byte sequence that isn't valid UTF-8 shows as `�` |

### Examples

```
curl -X POST https://127.0.0.1:8443/generate \
  -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"prompt": "The ", "length": 60, "seed": 0}'
```

Returns `"pa  topress\n|\n| `ald aron | `ing the tred ples ratins fimme"`.

### Performance

One forward pass per new byte, about 0.12 s for 1,000. No cache: without a seed every call is a new sample.

## POST /recommend

Matrix factorisation from `apps/recommend.py`: every user and item has a learned vector (8 numbers) plus a bias, and a predicted rating is `mu + bu[user] + bi[item] + U[user] . V[item]`. Trained on fake ratings (2,000 users, 1,000 items, 6 hidden genres) with `python3 -m apps.recommend`, which saves `apps/recommend_weights.npz`. The server loads it once.

### Request body

| Field | Type | Default | Rule |
|---|---|---|---|
| `user` | int or null | `null` | `0` to `1999`. Leave it out (or `null`) for a new user with no ratings |
| `n` | int | `10` | 1 to 50: how many items to return |

### Response

| Field | Type | Meaning |
|---|---|---|
| `user` | int or null | As sent |
| `cold_start` | bool | `true` when no user was given: the items are the best overall (`mu + bi`), not personal |
| `items` | list | Best first. Never an item the user already rated |
| `items[].item` | int | Item id |
| `items[].score` | float | Predicted rating, about 1..5. Not clipped, so a strong match can go a little past 5 |

## POST /recommend/similar

Items whose vector points the same way as the given item's: cosine between rows of `V`. Items liked by the same people end up close together, without the model ever being told their genre.

| Field | Type | Default | Rule |
|---|---|---|---|
| `item` | int | required | `0` to `999` |
| `n` | int | `5` | 1 to 50 |

Response: `{"item": 0, "items": [{"item": 479, "score": 0.996}, ...]}`, best first, never the item itself. `score` is the cosine, -1..1.

### Examples

```
curl -X POST https://127.0.0.1:8443/recommend \
  -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"user": 0, "n": 5}'
curl -X POST https://127.0.0.1:8443/recommend/similar \
  -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"item": 0}'
```

An id past the last user or item is `404`, not a cold start: a mistyped id must not silently get someone else's answer.

### Performance

One `(items, 8) @ (8,)` matvec plus a partial sort, microseconds. No cache: a lookup would cost about as much as the answer. New ratings only show up after retraining and a restart.

## Batch endpoints

`POST /classify/batch`, `POST /delivery/batch` and `POST /delivery/v2/batch` run up to 1,000 rows in one model call. Same validation per row as the single endpoints, and one bad row fails the whole batch with `422`, so results always line up with the request. Results come back in request order.

| Endpoint | Request | Response |
|---|---|---|
| `/classify/batch` | `{"images": [[64 pixels], ...]}` | `{"results": [<same as /classify>, ...]}` |
| `/delivery/batch` | `{"deliveries": [{"distance_km": 5, "traffic": 0, "hour": 3}, ...]}` | `{"minutes": [25.3, ...]}` |
| `/delivery/v2/batch` | `{"deliveries": [{<same as /delivery/v2>}, ...]}` | `{"minutes": [51.8, ...]}` |

## Scaling

Measured on 8 cores, `ab -c 50`:

| Setup | Requests/s | Predictions/s |
|---|---|---|
| `/delivery`, 1 worker | 2,700 | 2,700 |
| `/delivery`, 4 workers | 5,500 | 5,500 |
| `/delivery/batch` of 1,000, 4 workers | 1,200 | 1,200,000 |

A request costs about 370 µs, almost all of it HTTP, JSON and validation. The model itself takes 5 µs (`/delivery`) to 9 µs (`/classify`). So:
- **Batch first.** Sending 1,000 rows per call is about 200× the throughput of 1,000 calls.
- **Then workers.** `--workers` (env `WORKERS` in Docker) about one per core. Every worker loads its own copy of the weights (a few KB), and nothing is shared, so more containers behind a load balancer scale the same way.
- **The cache is small.** `/delivery`, `/delivery/v2` and `/classify` keep an `lru_cache` of 10,000 recent inputs per worker. A repeat input skips the forward pass, which saves at most about 2%. A shared cache such as Redis would cost a network round trip (~100 µs+) to save 5–9 µs, so there isn't one. The batch endpoints skip the cache: one matmul is cheaper than 1,000 lookups.

## Errors

| Status | When | Body |
|---|---|---|
| `401` | `X-API-Key` missing or wrong | `{"detail": "missing or wrong X-API-Key"}` |
| `404` | `/recommend` user or `/recommend/similar` item id doesn't exist | `{"detail": "unknown user, ids are 0..1999"}` |
| `503` | the worker already has 200 open connections | `Service Unavailable`, retry with backoff |
| `413` | body over 32 MB | `{"detail": "body too large"}` |
| `429` | over 20 requests/s for this key, at nginx | nginx's page, retry with backoff |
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
| `/delivery/batch` with 1,001 rows, or an empty list | 1 to 1,000 rows |
| `/delivery/v2 {..., "zone": "moon"}` | not one of the zones |
| `/delivery/v2 {..., "payment": "crypto"}` | not card, cash or wallet |
| `/delivery/v2 {..., "weekday": 7}` or `"hour": 24` or `"weight_kg": 0` | outside the training range |
| `/search {"question": "   "}` | empty after trimming spaces |
| `/search {"question": "angle", "k": 21}` | k must be 1 to 20 |
| `/search {"question": 42}` | not a string |
| `/recommend {"user": -1}` or `{"user": "3"}` | must be an int, 0 or more |
| `/recommend {"n": 51}` | n must be 1 to 50 |
| `/generate {"prompt": "a", "length": 1001}` | length must be 1 to 1,000 |
| `/generate {"prompt": "a", "temperature": 0}` | temperature must be above 0 and at most 2 |

## Testing

Three ways, from least to most effort:

| How | Command | Good for |
|---|---|---|
| Automated test | `python3 -m tests.test_api` | Every endpoint, every rule, in one run. Run before every commit |
| Swagger page | open `/docs`, click "Authorize", paste the key, "Try it out" | Poking one endpoint by hand |
| curl | the examples under each endpoint above | Scripts, and checking a deployed server |

```
python3 -m tests.test_api                                       # in-process, no server needed
API_URL=https://127.0.0.1:8443 API_KEY=$API_KEY API_CA=cert.pem python3 -m tests.test_api # live server
```

`API_CA` is only for a self-signed certificate. Prints `ok` when every check passes. The in-process run also checks the caches, the access log, key parsing and `ROUTES`; against a live server those checks are skipped.

CI (`.github/workflows/ci.yml`) runs the maths checks and this test on every push, then builds the image and waits for `/health`. It never retrains: it tests the committed weights.

### What data to test with

Each endpoint is tested with data where the right answer is known in advance. Without a known answer a test only proves the server replied.

| Endpoint | Test data | Where it comes from | Why the answer is known |
|---|---|---|---|
| `/anomaly` | Steady values around 100 with one spike or drop injected | Written by hand in the test, plus 1,000,000 `random.gauss(100, 10)` values with one `+200` | The injected point is the only one that should be flagged |
| `/classify` | The 360 test images of sklearn's digits | `sklearn.datasets.load_digits`, split with `apps.classify.split`, so the model never saw them | Each image has its label |
| `/delivery` | Hand-picked trips at 3am | The data formula in `apps/train.py` without noise: `10 + 3 × km × (1 + traffic)` | 5 km empty roads is 25 min, 10 km jammed is 70 min |
| `/delivery/v2` | The same rows through `apps.delivery_v2.predict_minutes`, plus effects built into the simulation | `apps/delivery_v2.py` | API equals the model to 0.1 min; centre at 17:30 slower than suburbs, cash slower than card, 20 kg slower than 2 kg, weekend faster |
| `/search` | Questions worded differently from the entry they should find | Written by hand against `theories/glossary.md` | "angle between vectors" should find Cosine similarity, without sharing its words |
| `/recommend` | The saved model's own ratings and item genres | `apps/recommend_weights.npz` | Picks must never include an already-rated item; a new user gets the highest-bias items; the most similar item shares the genre |

### Kinds of test cases

For each endpoint, cover all five:

| Kind | What it checks | Example |
|---|---|---|
| Good input, known answer | The model is right | A spike at index 10 is flagged; a 5 km trip at 3am is ~25 min |
| Direction | The model behaves sensibly where exact answers are fuzzy | Longer trip means more minutes; more traffic means more minutes |
| Edge of the allowed range | Limits are where the docs say | `k: 1` and `k: 20` work; `distance_km: 0.5` and `15` work |
| Bad input | Validation refuses it with `422` | Wrong type, wrong length, out of range, `NaN`, unknown field, `k: 21` |
| Abuse | Security holds | No key or a wrong key gives `401`; a 33 MB body gives `413`; 1,000,000 values still answer in about 1s |

Batch endpoints get one more check: the batch answer must equal the single-endpoint answers, row by row.

### Testing with your own data

- **`/anomaly`**: any time series. Export a column (latency, sales per day, sensor readings) as a JSON list of numbers. Start with `window` about the length of one normal cycle (60 for per-minute data with hourly patterns), then lower `k` if real incidents are missed, raise it if normal noise is flagged.
- **`/classify`**: only 8×8 images, 0..16, ink high, digit centred. A photo or a 28×28 MNIST image has to be converted first, or the answers are meaningless. Check `unsure` on anything that isn't a clean digit.
- **`/delivery`**: only trips inside the training ranges (0.5 to 15 km, traffic 0 to 1). It's trained on synthetic data, so compare against the formula above, not against real deliveries.
- **`/delivery/v2`**: only rows inside the training ranges and lists. Trained on synthetic data with the same columns as a real export: to use real data, load the export into the same dict of columns in `apps/delivery_v2.py` and retrain.
- **`/search`**: questions in your own words. Add a new entry to `theories/glossary.md`, restart, and check that a question about it finds it in the top 3. If a question finds the wrong entry, add it to the `checks` in `apps/search.py` so it stays fixed.
