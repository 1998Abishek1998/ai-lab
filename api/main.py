"""ai-lab API: one server, one route file per app in apps/.

Setup: python3 -m apps.classify                           (train, saves apps/classify_weights.npz)
       python3 -m apps.train                              (train, saves apps/delivery_weights.npz)
       python3 -m apps.recommend                          (train, saves apps/recommend_weights.npz)
       python3 -m apps.tiny_lm                            (train, saves apps/tiny_lm_weights.npz)
       export API_KEY=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
Run:   uvicorn api.main:app --reload                      (dev, http)
       uvicorn api.main:app --workers 4 --host 0.0.0.0 \\
         --ssl-keyfile key.pem --ssl-certfile cert.pem    (prod, https, one process per CPU core)
Docs:  http://127.0.0.1:8000/docs   ("Authorize" button takes the key)

Request flow:  routes (path, auth)  ->  controllers (schema in/out)  ->  services (model)  ->  apps/ (maths)
"""
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError

from api.core.security import guard, validation_error
from api.routes import anomaly, classify, delivery, generate, health, recommend, search

app = FastAPI(title="ai-lab")
app.middleware("http")(guard)
app.add_exception_handler(RequestValidationError, validation_error)

for route in (health, anomaly, classify, delivery, generate, recommend, search):
    app.include_router(route.router)
