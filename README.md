# ai-lab

Practising the maths behind AI (linear algebra, gradients, the chain rule, statistics, softmax) in plain Python and numpy, then building small apps on it and serving them over an API.
Every file runs its own checks and prints `ok` when every assert passes.

## Setup

```
python3 -m venv .venv            # first time only
source .venv/bin/activate
pip install -r requirements.txt  # first time only; pinned. requirements-server.txt is the server's subset
```

## Files

| Path | What | Run |
|---|---|---|
| `utils/` | The maths: vectors, matrices, gradients, chain rule, distributions, delivery times, softmax | `python3 -m utils.vectors` (any file) |
| `apps/anomaly.py` | Rolling z-score anomaly detection | `python3 -m apps.anomaly` |
| `apps/train.py` | Delivery-time net, `3 → 16 → 1` regression from scratch, test RMSE 3.05 min, saves a loss plot | `python3 -m apps.train` (also saves the model) |
| `apps/search.py` | Semantic search over the glossary: local embeddings, normalise once, `M @ q`, top-k | `python3 -m apps.search "your question"` |
| `apps/recommend.py` | Recommender: matrix factorisation with biases, sparse gradients, Adam, early stopping, recall@10 1.7× a best-rated list | `python3 -m apps.recommend` (also saves the model) |
| `apps/delivery_v2.py` | Delivery time from 6 features (distance, zone, hour, weekday, weight, payment) on dirty synthetic data: cleaning, one-hot, baselines, GD vs LinearRegression, Ridge, HistGradientBoosting, random vs time split, break-it runs. Boosting MAE 4.2 min vs 10.4 per-zone baseline. Served as `/delivery/v2` | `python3 -m apps.delivery_v2` (saves `assests/delivery_v2.png` and the model) |
| `apps/classify.py` | Digit classifier, `64 → 64 → 10` net from scratch, trained on the digits plus 9 varied copies of each (stretched, slanted, thicker, thinner). 98.3% test accuracy, 96% on varied copies of unseen digits | `python3 -m apps.classify` (also saves the model) |
| `apps/tiny_lm.py` | Byte-level language model (any language), embeddings + one causal attention head, hand-written backprop. Test loss per byte 2.55 vs bigram 2.88 vs random 5.55, prints a sample | `python3 -m apps.tiny_lm [file ...]` (default: the notes; also saves the model) |
| `api/` | One FastAPI server for the apps, behind an API key. Batch endpoints, cache, load shedding | see below |
| `ui/` | Browser UI for every endpoint: draw a digit, drag delivery sliders, chart anomalies, search, recommend, generate. Plain HTML/CSS/JS, served by the API. Plan: [contexts/ui_plan.md](contexts/ui_plan.md) | start the API, open http://127.0.0.1:8000/ui/ |
| `Dockerfile` | Serving image: API plus trained weights, production uvicorn flags | `docker build -t ai-lab .` |
| `docker-compose.yml`, `deploy/nginx.conf` | Production layout: nginx (TLS, rate limits, body cap) in front of the API and a separate `/search` service | `docker compose up --build -d` |
| `.github/workflows/ci.yml` | Every push: maths checks, API tests, image build and health check | runs on GitHub |
| `tests/test_api.py` | Calls every endpoint with good, bad and unauthorised inputs | `python3 -m tests.test_api` |
| `tests/test_ui.mjs` | The UI's file parsing, chart ticks and CSP rules, no browser | `node tests/test_ui.mjs` |

## API

```
python3 -m apps.classify    # train once, saves apps/classify_weights.npz
python3 -m apps.recommend   # train once, saves apps/recommend_weights.npz
python3 -m apps.train       # train once, saves apps/delivery_weights.npz
python3 -m apps.delivery_v2 # train once, saves apps/delivery_v2_model.pkl
python3 -m apps.tiny_lm     # train once, saves apps/tiny_lm_weights.npz
export API_KEY=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
uvicorn api.main:app --reload --reload-include '*.npz' --reload-include '*.pkl'  # docs at http://127.0.0.1:8000/docs, UI at http://127.0.0.1:8000/ui/
# --reload-include: restart when a model is retrained too. Plain --reload only watches .py files,
# so a retrain keeps serving the old weights until the next restart
python3 -m tests.test_api      # prints ok
```

### Password login for the UI (optional)

Without it, the UI asks for an API key. With it, the UI asks for a password and the key moves under "Use an API key instead".

```
python3 -m api.core.password   # asks twice, prints scrypt:16384:8:1:<salt>:<hash>
```

Put the line in `.env` (git ignores it) as `UI_PASSWORD_HASH=scrypt:...` (or `export` it), then restart the server. A login lasts 12 hours, in that browser tab only. To change the password, make a new hash and replace the line: every open login ends. The hash can't be turned back into the password; at login the server hashes what was typed and compares. Scripts and `/docs` keep using the API key.

Scaling numbers and what to batch: [theories/api.md](theories/api.md#scaling).

## Docs

```
    uvicorn api.main:app --reload --reload-include '*.npz' --reload-include '*.pkl' --env-file .env
```

- [theories/glossary.md](theories/glossary.md): every term, with a small example you can check by hand.
- [theories/notes.md](theories/notes.md): what each file taught, results and gotchas.
- [theories/api.md](theories/api.md): API structure, security, endpoints, examples and errors.
- [contexts/anomaly.md](contexts/anomaly.md): anomaly detection notes.
- [contexts/ui_plan.md](contexts/ui_plan.md): the browser UI: features, architecture, design system.
- [contexts/delivery_v2.md](contexts/delivery_v2.md): delivery time v2 plan, results, and why the time split matters.
- [plan.md](plan.md): what to build next.
