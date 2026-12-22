from api.schemas.anomaly import Anomaly, AnomalyIn, AnomalyOut
from api.services import anomaly


def detect_anomalies(body: AnomalyIn) -> AnomalyOut:
    idx = anomaly.detect(body.values, body.window, body.k)
    return AnomalyOut(
        count=len(idx),
        anomalies=[Anomaly(index=i, value=body.values[i]) for i in idx],
    )
