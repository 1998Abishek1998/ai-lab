from fastapi import APIRouter

from api.controllers import recommend
from api.core.security import secured
from api.schemas.recommend import RecommendIn, RecommendOut, SimilarIn, SimilarOut

router = APIRouter(tags=["recommend"], dependencies=secured)


@router.post("/recommend")
def recommend_items(body: RecommendIn) -> RecommendOut:
    return recommend.for_user(body)


@router.post("/recommend/similar")
def similar_items(body: SimilarIn) -> SimilarOut:
    return recommend.similar(body)
