from pydantic import BaseModel, Field, model_validator

from api.core.config import MAX_VALUES
from api.schemas.common import STRICT


class AnomalyIn(BaseModel):
    values: list[float] = Field(min_length=2, max_length=MAX_VALUES, description="numbers in time order")
    window: int = Field(50, ge=2)
    k: float = Field(3, gt=0)

    model_config = STRICT

    @model_validator(mode="after")
    def window_fits(self):
        if self.window >= len(self.values):
            raise ValueError("window must be smaller than the number of values")
        return self


class Anomaly(BaseModel):
    index: int
    value: float


class AnomalyOut(BaseModel):
    count: int
    anomalies: list[Anomaly]
