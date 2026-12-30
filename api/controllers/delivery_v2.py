from api.schemas.delivery_v2 import DeliveryV2BatchIn, DeliveryV2BatchOut, DeliveryV2In, DeliveryV2Out
from api.services import delivery_v2
from api.services.delivery_v2 import FIELDS


def predict_delivery(body: DeliveryV2In) -> DeliveryV2Out:
    minutes = delivery_v2.predict_minutes(*(getattr(body, f) for f in FIELDS))
    return DeliveryV2Out(minutes=round(minutes, 1))


def predict_deliveries(body: DeliveryV2BatchIn) -> DeliveryV2BatchOut:
    rows = [tuple(getattr(d, f) for f in FIELDS) for d in body.deliveries]
    return DeliveryV2BatchOut(minutes=delivery_v2.predict_many(rows).round(1).tolist())
