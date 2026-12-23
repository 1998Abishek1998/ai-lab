from typing import Annotated

from pydantic import BaseModel, Field

from api.core.config import MAX_BATCH
from api.schemas.common import STRICT

# training images: 8x8, row by row, 0 = blank .. 16 = full ink
Pixels = Annotated[
    list[Annotated[float, Field(ge=0, le=16)]],
    Field(min_length=64, max_length=64, description="8x8 image, row by row, each 0..16"),
]


class ClassifyIn(BaseModel):
    pixels: Pixels

    model_config = STRICT


class ClassifyOut(BaseModel):
    digit: int
    probability: float
    unsure: bool
    probabilities: list[float]


class ClassifyBatchIn(BaseModel):
    images: list[Pixels] = Field(min_length=1, max_length=MAX_BATCH)

    model_config = STRICT


class ClassifyBatchOut(BaseModel):
    results: list[ClassifyOut]  # same order as the request
