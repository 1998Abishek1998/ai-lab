from api.schemas.delivery import DeliveryBatchIn, DeliveryBatchOut, DeliveryIn, DeliveryOut
from api.services import delivery


def predict_delivery(body: DeliveryIn) -> DeliveryOut:
    minutes = delivery.predict_minutes(body.distance_km, body.traffic, body.hour)
    return DeliveryOut(minutes=round(minutes, 1))


def predict_deliveries(body: DeliveryBatchIn) -> DeliveryBatchOut:
    rows = [(d.distance_km, d.traffic, d.hour) for d in body.deliveries]
    return DeliveryBatchOut(minutes=delivery.predict_many(rows).round(1).tolist())
