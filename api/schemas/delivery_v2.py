from typing import Literal

from pydantic import BaseModel, Field

from api.core.config import MAX_BATCH
from api.schemas.common import STRICT

# same names as apps/delivery_v2.ZONES / PAYMENTS (tests assert it); "unknown" is how training saw a missing zone
Zone = Literal["centre", "old_town", "harbour", "university", "suburbs", "airport", "unknown"]
Payment = Literal["card", "cash", "wallet"]


class DeliveryV2In(BaseModel):
    # ranges are the training data's: outside them the model is guessing, so refuse
    distance_km: float = Field(ge=0.5, le=15, description="trip length, 0.5..15 km")
    zone: Zone = Field(description='delivery zone, or "unknown"')
    hour: float = Field(ge=0, lt=24, description="hour of day, 0..24, e.g. 17.5 is 5:30pm")
    weekday: int = Field(ge=0, le=6, description="0 Monday .. 6 Sunday")
    weight_kg: float | None = Field(None, ge=0.1, le=30, description="parcel weight, 0.1..30 kg; leave out or null if not known")
    payment: Payment = Field(description="card, cash or wallet")

    model_config = STRICT


class DeliveryV2Out(BaseModel):
    minutes: float


class DeliveryV2BatchIn(BaseModel):
    deliveries: list[DeliveryV2In] = Field(min_length=1, max_length=MAX_BATCH)

    model_config = STRICT


class DeliveryV2BatchOut(BaseModel):
    minutes: list[float]  # same order as the request
