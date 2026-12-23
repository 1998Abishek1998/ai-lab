from pydantic import BaseModel, Field

from api.core.config import MAX_BATCH
from api.schemas.common import STRICT


class DeliveryIn(BaseModel):
    # ranges are the training data's: outside them the net is guessing, so refuse
    distance_km: float = Field(ge=0.5, le=15, description="trip length, 0.5..15 km")
    traffic: float = Field(ge=0, le=1, description="0 empty roads .. 1 jammed")
    hour: float = Field(ge=0, lt=24, description="hour of day, 0..24, e.g. 17.5 is 5:30pm")

    model_config = STRICT


class DeliveryOut(BaseModel):
    minutes: float


class DeliveryBatchIn(BaseModel):
    deliveries: list[DeliveryIn] = Field(min_length=1, max_length=MAX_BATCH)

    model_config = STRICT


class DeliveryBatchOut(BaseModel):
    minutes: list[float]  # same order as the request
