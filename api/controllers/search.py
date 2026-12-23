from api.schemas.search import Hit, SearchIn, SearchOut
from api.services import search


def search_glossary(body: SearchIn) -> SearchOut:
    hits = search.search_glossary(body.question, body.k)
    return SearchOut(results=[
        Hit(term=term, section=section, score=round(score, 4), text=text)
        for score, section, term, text in hits
    ])
