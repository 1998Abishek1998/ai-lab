from pydantic import BaseModel, Field

from api.core.config import MAX_ITEMS
from api.schemas.common import STRICT


class RecommendIn(BaseModel):
    user: int | None = Field(None, ge=0, description="user id; leave out for a new user with no ratings")
    n: int = Field(10, ge=1, le=MAX_ITEMS, description="how many items to return")

    model_config = STRICT


class SimilarIn(BaseModel):
    item: int = Field(ge=0, description="item id")
    n: int = Field(5, ge=1, le=MAX_ITEMS, description="how many items to return")

    model_config = STRICT


class Scored(BaseModel):
    item: int
    score: float


class RecommendOut(BaseModel):
    user: int | None
    cold_start: bool      # true: no ratings for this user, so these are the best items overall
    items: list[Scored]   # best first; score = predicted rating, about 1..5


class SimilarOut(BaseModel):
    item: int
    items: list[Scored]   # best first; score = cosine of item vectors, -1..1
