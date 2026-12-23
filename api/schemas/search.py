from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

from api.core.config import MAX_K, MAX_QUESTION
from api.schemas.common import STRICT


class SearchIn(BaseModel):
    # stripped first, so "   " is empty and refused
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION)]
    k: int = Field(5, ge=1, le=MAX_K, description="how many entries to return")

    model_config = STRICT


class Hit(BaseModel):
    term: str
    section: str
    score: float  # cosine, -1..1: ranks entries for this question, not comparable across questions
    text: str     # the whole glossary entry, markdown


class SearchOut(BaseModel):
    results: list[Hit]  # best first
