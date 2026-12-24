from fastapi import HTTPException

from api.schemas.recommend import RecommendIn, RecommendOut, Scored, SimilarIn, SimilarOut
from api.services import recommend


def _scored(pairs):
    return [Scored(item=i, score=round(s, 4)) for i, s in pairs]


def for_user(body: RecommendIn) -> RecommendOut:
    if body.user is not None and body.user >= recommend.n_users:
        # 404, not cold start: a typo'd id must not silently get someone else's answer
        raise HTTPException(404, f"unknown user, ids are 0..{recommend.n_users - 1}")
    return RecommendOut(user=body.user, cold_start=recommend.is_cold(body.user),
                        items=_scored(recommend.for_user(body.user, body.n)))


def similar(body: SimilarIn) -> SimilarOut:
    if body.item >= recommend.n_items:
        raise HTTPException(404, f"unknown item, ids are 0..{recommend.n_items - 1}")
    return SimilarOut(item=body.item, items=_scored(recommend.similar(body.item, body.n)))
