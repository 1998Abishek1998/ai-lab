from pydantic import BaseModel, Field

from api.core.config import MAX_GENERATE, MAX_PROMPT
from api.schemas.common import STRICT


class GenerateIn(BaseModel):
    # not stripped: spaces and newlines are characters the model predicts from
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT)
    length: int = Field(200, ge=1, le=MAX_GENERATE, description="how many new bytes (ASCII: one per character)")
    temperature: float = Field(0.8, gt=0, le=2, description="low = safer, high = wilder")
    seed: int | None = Field(None, ge=0, description="same seed, same text. Leave out for a new sample")

    model_config = STRICT


class GenerateOut(BaseModel):
    prompt: str
    text: str  # only the new bytes, decoded; a broken UTF-8 sequence shows as U+FFFD
