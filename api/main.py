"""ai-lab API: one server, one route file per app in apps/.

Setup: python3 -m apps.classify                           (train, saves apps/classify_weights.npz)
       python3 -m apps.train                              (train, saves apps/delivery_weights.npz)
       python3 -m apps.delivery_v2                        (train, saves apps/delivery_v2_model.pkl)
       python3 -m apps.recommend                          (train, saves apps/recommend_weights.npz)
       python3 -m apps.tiny_lm                            (train, saves apps/tiny_lm_weights.npz)
       export API_KEY=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
       export API_KEYS="shop=<key>,mobile=<key>"           (or one key per client)
       export UI_PASSWORD_HASH=$(python3 -m api.core.password)   (optional: password login for the UI)
       export ROUTES=search                               (optional: serve only some endpoints, default all)
Run:   uvicorn api.main:app --reload --reload-include '*.npz'  (dev, http; restarts after a retrain too)
       uvicorn api.main:app --workers 4 --host 0.0.0.0 \\
         --ssl-keyfile key.pem --ssl-certfile cert.pem    (prod, https, one process per CPU core)
Docs:  http://127.0.0.1:8000/docs   ("Authorize" button takes the key)

Request flow:  routes (path, auth)  ->  controllers (schema in/out)  ->  services (model)  ->  apps/ (maths)
"""
from importlib import import_module
from pathlib import Path

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles

from api.core.access_log import access_log
from api.core.config import ROUTES, UI_PASSWORD_HASH
from api.core.security import guard, validation_error

ALL = ["anomaly", "classify", "delivery", "delivery_v2", "generate", "recommend", "search"]
chosen = ALL if ROUTES == "all" else [r.strip() for r in ROUTES.split(",")]
if unknown := set(chosen) - set(ALL):
    raise RuntimeError(f"ROUTES: unknown {sorted(unknown)}, choose from {ALL} or 'all'")

app = FastAPI(title="ai-lab")
app.middleware("http")(guard)
app.middleware("http")(access_log)  # added last = runs first, so 401s and 413s get logged too
app.add_exception_handler(RequestValidationError, validation_error)

# only the chosen route files are imported, so only their models load
for name in ["health", "version", *(["login"] if UI_PASSWORD_HASH else []), *chosen]:
    app.include_router(import_module(f"api.routes.{name}").router)

# browser UI at /ui (see contexts/ui_plan.md); guard lets it through without a key
app.mount("/ui", StaticFiles(directory=Path(__file__).parents[1] / "ui", html=True), name="ui")
