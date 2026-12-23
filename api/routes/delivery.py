from fastapi import APIRouter

from api.controllers import delivery
from api.core.security import secured
from api.schemas.delivery import DeliveryBatchIn, DeliveryBatchOut, DeliveryIn, DeliveryOut

router = APIRouter(tags=["delivery"], dependencies=secured)


@router.post("/delivery")
def predict_delivery(body: DeliveryIn) -> DeliveryOut:
    return delivery.predict_delivery(body)


@router.post("/delivery/batch")
def predict_deliveries(body: DeliveryBatchIn) -> DeliveryBatchOut:
    return delivery.predict_deliveries(body)
