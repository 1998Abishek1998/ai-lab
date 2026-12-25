from fastapi import APIRouter

from api.controllers import generate
from api.core.security import secured
from api.schemas.generate import GenerateIn, GenerateOut

router = APIRouter(tags=["generate"], dependencies=secured)


@router.post("/generate")
def generate_text(body: GenerateIn) -> GenerateOut:
    return generate.generate_text(body)
