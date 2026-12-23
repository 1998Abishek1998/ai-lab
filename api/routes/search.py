from fastapi import APIRouter

from api.controllers import search
from api.core.security import secured
from api.schemas.search import SearchIn, SearchOut

router = APIRouter(tags=["search"], dependencies=secured)


@router.post("/search")
def search_glossary(body: SearchIn) -> SearchOut:
    return search.search_glossary(body)
