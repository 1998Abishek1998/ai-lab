from fastapi import APIRouter

from api.controllers import delivery_v2
from api.core.security import secured
from api.schemas.delivery_v2 import DeliveryV2BatchIn, DeliveryV2BatchOut, DeliveryV2In, DeliveryV2Out

router = APIRouter(tags=["delivery"], dependencies=secured)


@router.post("/delivery/v2")
def predict_delivery(body: DeliveryV2In) -> DeliveryV2Out:
    return delivery_v2.predict_delivery(body)


@router.post("/delivery/v2/batch")
def predict_deliveries(body: DeliveryV2BatchIn) -> DeliveryV2BatchOut:
    return delivery_v2.predict_deliveries(body)
