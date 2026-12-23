from api.schemas.delivery import DeliveryIn, DeliveryOut
from api.services import delivery


def predict_delivery(body: DeliveryIn) -> DeliveryOut:
    minutes = delivery.predict_minutes(body.distance_km, body.traffic, body.hour)
    return DeliveryOut(minutes=round(minutes, 1))
