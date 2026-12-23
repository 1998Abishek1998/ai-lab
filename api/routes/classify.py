from fastapi import APIRouter

from api.controllers import classify
from api.core.security import secured
from api.schemas.classify import ClassifyBatchIn, ClassifyBatchOut, ClassifyIn, ClassifyOut

router = APIRouter(tags=["classify"], dependencies=secured)


@router.post("/classify")
def classify_digit(body: ClassifyIn) -> ClassifyOut:
    return classify.classify_digit(body)


@router.post("/classify/batch")
def classify_digits(body: ClassifyBatchIn) -> ClassifyBatchOut:
    return classify.classify_digits(body)
