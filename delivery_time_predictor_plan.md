# Delivery time predictor v2: API + UI

Serve the six-feature model from [apps/delivery_v2.py](apps/delivery_v2.py) as `/delivery/v2`, and give it a page in the UI.
The results table in [contexts/delivery_v2.md](contexts/delivery_v2.md) says it's worth it: boosting MAE 4.15 min against 5.48 for linear and 10.36 for the per-zone baseline.
`/delivery` (the 3-feature net from `apps/train.py`) stays as it is, so nothing that uses it breaks.

Same rules as the rest of the repo: routes, then controllers, then services, then `apps/`. Every file keeps its asserts. No new dependency except moving scikit-learn into the server image (see Decisions).

## Done when

- [ ] `python3 -m apps.delivery_v2` also saves `apps/delivery_v2_model.pkl`, and the server loads it once at startup.
- [ ] `POST /delivery/v2` and `POST /delivery/v2/batch` answer, behind the API key, with 422 on bad input.
- [ ] The API gives the same minutes as `apps.delivery_v2` for the same rows (test asserts to 0.1 min).
- [ ] The UI page "Delivery time v2" works: live minutes, an hour curve, a CSV batch, a shareable link and recent runs.
- [ ] `python3 -m tests.test_api` and `node tests/test_ui.mjs` print ok. CI and the Docker image build pass.

---

## Backend

### 1. Train and save (`apps/delivery_v2.py`)

The study code stays. Add at the end:

- `fit_final(cols)`: `fit_stats` on **all** cleaned rows, then `HistGradientBoostingRegressor(learning_rate=0.1)` on `encode(cols, stats)`. Why all 12 months: the time split showed a 2.28 min under-prediction on the newest months (drift). Training on the newest data is the cheapest fix of the three listed. lr 0.1 is what validation chose on the time split.
- `save(model, stats, path=MODEL)` / `load(path=MODEL)` with `MODEL = Path(__file__).with_name("delivery_v2_model.pkl")`, using `pickle` (stdlib).
- `predict_minutes(bundle, cols)`: `encode(cols, stats)`, then `model.predict`. This is the one function both the API and the asserts call, so serving can't drift away from training.
- `__main__`: after the study, `save(*fit_final(cols))`, then an assert: load it again and get the same predictions on 100 rows.

### 2. Schema (`api/schemas/delivery_v2.py`)

```python
class DeliveryV2In(BaseModel):
    distance_km: float = Field(ge=0.5, le=15)
    zone: Literal["centre", "old_town", "harbour", "university", "suburbs", "airport", "unknown"]
    hour: float = Field(ge=0, lt=24)
    weekday: int = Field(ge=0, le=6)                 # 0 = Monday
    weight_kg: float | None = Field(None, ge=0.1, le=30)   # None = not known, same as a missing value in training
    payment: Literal["card", "cash", "wallet"]
    model_config = STRICT

class DeliveryV2Out(BaseModel):
    minutes: float

class DeliveryV2BatchIn(BaseModel):
    deliveries: list[DeliveryV2In] = Field(min_length=1, max_length=MAX_BATCH)
    model_config = STRICT

class DeliveryV2BatchOut(BaseModel):
    minutes: list[float]   # same order as the request
```

- Ranges come from the training data, the same as v1: outside them the model is guessing, so refuse.
- `Literal` builds the zone and payment lists in `/docs` and makes a typo a 422, not a silent all-zeros one-hot.
- Check `ZONES` / `PAYMENTS` in `apps/delivery_v2.py` against these lists with one assert in the test, so they can't drift apart.

### 3. Service (`api/services/delivery_v2.py`)

- Load once: `bundle = delivery_v2.load()`. A missing file gives `RuntimeError("... run python3 -m apps.delivery_v2 first")`, same as `services/delivery.py`.
- `predict_many(rows)`: turn the rows into the dict of columns `encode` expects (`weight_kg` None becomes NaN), then call `predict_minutes`. `created_at` and `minutes` aren't needed for encoding: check this, and pass dummies if `encode` reads them.
- `predict_one = lru_cache(maxsize=CACHE_SIZE)` over the six fields (all hashable).

### 4. Controller and route

- `api/controllers/delivery_v2.py`: the schema in, the service call, the schema out, rounded to 0.1. A copy of `controllers/delivery.py`.
- `api/routes/delivery_v2.py`: `POST /delivery/v2` and `POST /delivery/v2/batch`, `dependencies=secured`, `tags=["delivery"]`.
- `api/main.py`: add `"delivery_v2"` to `ALL`, and the train line to the docstring.

### 5. Serving image

- `requirements-server.txt`: add `scikit-learn==<the version in requirements.txt>`. The pickle has to be loaded with the same version that wrote it.
- `Dockerfile`: update the comment "sklearn ... are for training". `COPY apps apps` already brings the `.pkl`.
- `docker-compose.yml`: add `delivery_v2` to `ROUTES` for the main service.
- CI (`.github/workflows/ci.yml`) retrains nothing: "API tests (uses the committed weights)". So commit `apps/delivery_v2_model.pkl` next to the `.npz` files, and CI needs no new step. It already installs `requirements.txt`, which has scikit-learn.

### 6. Tests (`tests/test_api.py`)

- 401 without a key, for both paths.
- Good input: 200, and minutes inside a sane range (5..200).
- Same answer as `apps.delivery_v2.predict_minutes` for the same rows, to 0.1 min.
- Effects the model has to show (from the simulation): centre at 17:30 is slower than suburbs at 17:30; cash is slower than card; 20 kg is slower than 2 kg; a weekend is faster than a weekday.
- `weight_kg` left out or null: 200.
- 422 for: an unknown zone, `payment: "crypto"`, weekday 7, distance 99, hour 24, weight 0, an extra field (STRICT), a string where a number goes.
- Batch: same answers as one by one, in order; 422 for an empty list, 1,001 rows, or one bad row.
- Cache: a repeat call increases `predict_one.cache_info().hits` by 1.
- `ROUTES=delivery_v2` starts without torch.

### 7. Docs

- `theories/api.md`: endpoints, fields, examples, errors.
- `contexts/delivery_v2.md`: change the "Not in the API" decision to "Served as `/delivery/v2`", with the training choice (all months, lr 0.1).
- `README.md`: the train line and the table row.

---

## Frontend

A new page, not a toggle on the v1 page. The inputs are different (dropdowns, an optional weight), and v1's chart caption is about v1's mistake.

### 1. Page (`ui/index.html`, `<template id="page-delivery_v2">`)

Controls, in this order, all native elements:

| Field | Control | Default |
|---|---|---|
| Distance | `<input type="range">` 0.5..15, step 0.5 | 5 |
| Zone | `<select>` with the 6 zones + "Unknown" | centre |
| Time of day | range 0..23.75, step 0.25 | 17.5 |
| Day | `<select>` Mon..Sun (values 0..6) | today's weekday |
| Parcel weight | range 0.1..30, step 0.1, plus a "Weight not known" checkbox that disables the slider and sends `null` | 2 |
| Payment | 3 radio buttons: card / cash / wallet | card |

- Answer: big minutes, `aria-live="polite"`, the same markup as v1.
- Chart: minutes by hour for the current inputs (one `/delivery/v2/batch` call of 96 rows). Caption: "Rush hour hits the centre hardest: switch the zone to see the peaks move." Fixed y axis 0..120, as on v1.
- Optional second line on the chart: v1's prediction for the same distance at traffic 0.5, to show what the extra features buy. Leave it out at first; add it if the page feels empty.
- Batch section: CSV with header `distance_km,zone,hour,weekday,weight_kg,payment` (blank `weight_kg` is allowed and means not known), up to 1,000 rows. The download adds `minutes`.
- Nav link "Delivery time v2" under "Delivery time". `TITLES` in `ui/app.js`.

### 2. Page logic (`ui/pages.js`, `export function delivery_v2(root)`)

Copy the v1 `delivery()` function and change:

- `val()` reads selects, radios and the checkbox as well as ranges. The listener is `input` and `change` on any form control, not only `type === "range"`.
- The curve cache key is every field except hour.
- `share("delivery_v2", order, "5 km, centre, Fri 17:30, 2 kg, cash: 41.3 min")` for the link and recent runs.
- `fromLink` (`ui/app.js:335`) only looks for `input` and `textarea`, and only sets `.value`. That misses a `<select>`. With radios it sets the first radio's value instead of choosing one, and a checkbox needs `.checked`. Extend it there, once: add `select`, choose the radio whose value matches, and set `.checked` for checkboxes. The other pages keep working, since they only use ranges and text.
- `outputs()` (`ui/pages.js:10`) reads `Number(input.value)`. Give `<output>` tags only to the three sliders.
- Same debounce (150 ms), `AbortController` through `live()`, `showError` / `clearError` with field marks.

### 3. CSV parsing (`ui/logic.js`, `parseOrders(text)`)

Same shape as `parseTrips`: header in any order, extra columns ignored, at most `MAX_BATCH` rows. Per row: numbers must be finite; zone and payment must be in the lists; weekday must be a whole number 0..6; blank weight becomes `null`. The error names the line and the field: "Line 4: zone 'moon' isn't one of centre, old_town, ...". The server still checks everything again; this is only for quicker, clearer messages.

### 4. Tests (`tests/test_ui.mjs`)

- `parseOrders`: any column order, blank weight becomes null, an unknown zone or payment is refused, weekday 7 is refused, too many rows is refused.
- `parseHash("#/delivery_v2?...")` round trip through `hashFor`.
- The CSP rules still pass (no inline script or style added).

### 5. Docs

`contexts/ui_plan.md`: a row in the features table, a line in the build order, the page's link fields in the shareable links entry.

---

## Step by step: how to proceed

Work on a new branch. Do one step at a time, and don't start the next until the step's check passes. Commit after each step: a small commit is easy to review and easy to undo.

```
git checkout main && git pull
git checkout -b feat/delivery_v2
source .venv/bin/activate
```

Keep two terminals open from step 4 on: one runs the server, the other runs the checks.

### Phase A: the model (backend, no server)

**Step 1. Make the model saveable.** In `apps/delivery_v2.py`, add `MODEL`, `fit_final`, `save`, `load` and `predict_minutes` (Backend 1). Don't touch the study code.
- Check: `python3 -m apps.delivery_v2` still prints the same results table and `ok`, and `apps/delivery_v2_model.pkl` now exists.
- Check: `ls -lh apps/delivery_v2_model.pkl`. A few MB at most. If it's much bigger, lower `max_iter`.
- Commit: `feat: save delivery v2 model for serving` (include the `.pkl`).

**Step 2. Predict from plain rows.** In a Python shell, try what the server will send:
```python
from apps import delivery_v2 as d
import numpy as np
b = d.load()
cols = {"distance_km": np.array([5.0]), "zone": np.array(["centre"]), "hour": np.array([17.5]),
        "weekday": np.array([4]), "weight_kg": np.array([np.nan]), "payment": np.array(["cash"])}
d.predict_minutes(b, cols)
```
- If it raises a `KeyError` (for example `created_at`), `encode` reads a column it doesn't need. Make `encode` stop reading it, rather than passing dummy columns.
- Check: a number around 30–60 min comes out, and `weight_kg` NaN works.
- Commit only if `apps/delivery_v2.py` changed.

### Phase B: the endpoint (backend, server)

**Step 3. Schema, service, controller, route.** Create the four files (Backend 2–4) by copying the v1 files and changing them. Add `"delivery_v2"` to `ALL` in `api/main.py`.
- Check: `python3 -c "import api.main"` imports without errors.

**Step 4. Try it by hand.**
```
export API_KEY=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")   # the server refuses keys under 32 characters
uvicorn api.main:app --reload --reload-include '*.pkl'
```
Open http://127.0.0.1:8000/docs, click Authorize and paste the key (`echo $API_KEY`), then run `POST /delivery/v2`:
- A good body gets 200 and minutes.
- `"zone": "moon"` gets 422, naming the field.
- No `weight_kg` gets 200.
- The batch with 3 rows gives the same 3 answers as calling one by one.
- Commit: `feat: serve delivery v2 at /delivery/v2`.

**Step 5. Tests.** Add the `/delivery/v2` block to `tests/test_api.py` (Backend 6), after the `/delivery` block. Copy its style.
- Check: `python3 -m tests.test_api` prints `ok`.
- Break it on purpose once: change one zone in the schema's `Literal`. The ZONES assert must fail. Then change it back.
- Commit: `test: delivery v2 endpoints`.

**Step 6. Image and compose.** Add the scikit-learn pin to `requirements-server.txt` (same version as `requirements.txt`: 1.10.0). Update the Dockerfile comment. Add `delivery_v2` to `ROUTES` in `docker-compose.yml`.
- Check:
  ```
  docker build -t ai-lab .
  docker run --rm -p 8000:8000 -e API_KEY=$API_KEY ai-lab
  ```
  Then, in another terminal:
  ```
  curl -s -X POST localhost:8000/delivery/v2 -H "X-API-Key: $API_KEY" -H 'content-type: application/json' \
    -d '{"distance_km":5,"zone":"centre","hour":17.5,"weekday":4,"payment":"cash"}'
  ```
  It returns `{"minutes": ...}`. The image size stays about the same: scikit-learn was already in it.
- Commit: `build: scikit-learn in server image for delivery v2`.

**Step 7. Backend docs.** Update `theories/api.md`, `contexts/delivery_v2.md` (the "Not in the API" decision) and `README.md` (Backend 7).
- Commit: `docs: delivery v2 endpoint`.

Push the branch here: `git push -u origin feat/delivery_v2`. CI runs on the backend half by itself, so a failure points at the backend, not the UI.

### Phase C: the UI logic (frontend, no browser)

**Step 8. `parseOrders`.** Write it in `ui/logic.js` next to `parseTrips` (Frontend 3), with its checks in `tests/test_ui.mjs` (Frontend 4).
- Check: `node tests/test_ui.mjs` prints ok.
- Commit: `feat(ui): parse delivery v2 CSV`.

**Step 9. `fromLink` for every kind of control.** Extend `fromLink` in `ui/app.js` for select, radio and checkbox (Frontend 2).
- Check: open `#/delivery?distance_km=12&hour=8` and `#/search?question=cosine&k=5`. Both still fill and run, so the old pages are unaffected.
- Commit: `feat(ui): shareable links fill selects, radios, checkboxes`.

### Phase D: the page (frontend, browser)

**Step 10. Markup.** Add the `page-delivery_v2` template, the nav link and the `TITLES` entry (Frontend 1). No script yet: the page should show its controls and do nothing.
- Check: http://127.0.0.1:8000/ui/#/delivery_v2 shows every control, the Tab key reaches each one in order, and each control has a label.

**Step 11. Live prediction.** Add `delivery_v2(root)` to `ui/pages.js`. The name must match the hash: `route()` in `ui/app.js` calls `pages[name]`, so the hash `#/delivery_v2` needs the export `delivery_v2` (a hyphen can't be in a function name). Start with the single call and the big number only.
- Check: moving any control, the dropdowns and radios included, updates the minutes. Ticking "Weight not known" disables the slider and still gives an answer. DevTools → Network shows at most about 7 requests a second while dragging.

**Step 12. Chart.** Add the 96-row batch call and `plot()`.
- Check: centre at 8:00 and 17:30 shows clear peaks, and suburbs is much flatter. Dragging only the hour moves the marker without a new batch request (the cache key works).

**Step 13. Link, history, errors, batch file.** Add `share(...)` and `wireBatch(...)`.
- Check: copy the address, open it in a new tab, and the same inputs and answer come back. The run shows in "Recent runs". Stop the server and move a slider: the error panel shows and nothing breaks. Upload a 5-row CSV with one blank weight, and the download has a `minutes` column.
- Check the dark and light color modes both.
- Commit: `feat(ui): delivery v2 page`.

**Step 14. UI docs.** Update `contexts/ui_plan.md` (Frontend 5).
- Commit: `docs: delivery v2 page in ui plan`.

### Phase E: finish

**Step 15. Full run, as production.**
```
python3 -m apps.delivery_v2 && python3 -m tests.test_api && node tests/test_ui.mjs
docker compose up --build -d
```
Open the UI through nginx, go through steps 11–13 once more, then `docker compose down`.

**Step 16. Pull request.** `git push`, then open a PR to `main`. Tick the "Done when" list at the top of this file in the same PR. Wait for CI to pass before merging.

### If you get stuck

- Server says "no trained model": run `python3 -m apps.delivery_v2` (step 1).
- API minutes differ from the shell: the service built its columns differently from step 2. Print both dicts and compare dtypes. `weekday` as a float and as an int encode differently in `one_hot(..., range(7))`.
- `InconsistentVersionWarning` when loading the pickle: the sklearn that saved it isn't the sklearn that loads it. Use the same pin in both requirements files, then retrain.
- A page is blank after step 10: check the browser console for a CSP error. Inline `onclick` or `style=` attributes are blocked, and `test_ui.mjs` checks for them.

## Decisions

- **pickle, not skops or ONNX.** Stdlib, no new dependency. The risk: unpickling runs code, so only ever load the file our own training wrote, baked into the image. Never load one from a request or an upload. Move to skops if a model ever comes from somewhere else.
- **scikit-learn in the server image.** It's needed to run the model. It was already in the image, pulled in unpinned by `sentence-transformers`, so pinning it in `requirements-server.txt` adds no size. The pin matters because a pickle must be loaded by the scikit-learn version that saved it.


- **A separate `/delivery/v2`, not a replacement.** v1 clients and tests keep working. Remove v1 later, in its own change, if nothing calls it.
- **Train on all months for serving.** The study's splits were for choosing and measuring. Serving should see the newest data. The ceiling: drift keeps going, so retrain monthly. A schedule for that is not part of this plan.
- **No prediction interval, no "months since start" feature, no DB.** Add one only when someone asks for it.
