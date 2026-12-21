"""HTTP API over the apps in apps/. One endpoint per app.

Run:  uvicorn api:app --reload                  (dev)
      uvicorn api:app --workers 4 --host 0.0.0.0  (prod, one process per CPU core)
Docs: http://127.0.0.1:8000/docs
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator

from apps import anomaly

app = FastAPI(title="ai-lab")


@app.get("/health")
def health():
    return {"status": "ok"}


# ============================================================
# /anomaly
# ============================================================

class AnomalyIn(BaseModel):
    # caps bound the work: zscores is O(len(values) * window), so the worst case is 1e7 steps
    values: list[float] = Field(min_length=2, max_length=10_000, description="numbers in time order")
    window: int = Field(50, ge=2, le=1_000)
    k: float = Field(3, gt=0)

    model_config = {"allow_inf_nan": False}  # reject NaN and Infinity

    @model_validator(mode="after")
    def window_fits(self):
        if self.window >= len(self.values):
            raise ValueError("window must be smaller than the number of values")
        return self


class Anomaly(BaseModel):
    index: int
    value: float


class AnomalyOut(BaseModel):
    count: int
    anomalies: list[Anomaly]


# plain `def`, not `async def`: the maths is CPU work, so FastAPI runs it in a
# thread pool and the event loop stays free for other requests
@app.post("/anomaly")
def detect_anomalies(body: AnomalyIn) -> AnomalyOut:
    idx = anomaly.flag(body.values, body.window, body.k)
    return AnomalyOut(
        count=len(idx),
        anomalies=[Anomaly(index=i, value=body.values[i]) for i in idx],
    )
