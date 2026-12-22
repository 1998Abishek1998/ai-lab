from typing import Annotated

from pydantic import BaseModel, Field

from api.schemas.common import STRICT


class ClassifyIn(BaseModel):
    # training images: 8x8, row by row, 0 = blank .. 16 = full ink
    pixels: list[Annotated[float, Field(ge=0, le=16)]] = Field(
        min_length=64, max_length=64, description="8x8 image, row by row, each 0..16")

    model_config = STRICT


class ClassifyOut(BaseModel):
    digit: int
    probability: float
    unsure: bool
    probabilities: list[float]
