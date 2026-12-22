from fastapi import APIRouter

from api.controllers import anomaly
from api.core.security import secured
from api.schemas.anomaly import AnomalyIn, AnomalyOut

router = APIRouter(tags=["anomaly"], dependencies=secured)


# plain `def`, not `async def`: the maths is CPU work, so FastAPI runs it in a
# thread pool, off the event loop. JSON parsing still happens on the loop, so
# a huge body pauses this process briefly: run several --workers in prod.
@router.post("/anomaly")
def detect_anomalies(body: AnomalyIn) -> AnomalyOut:
    return anomaly.detect_anomalies(body)
