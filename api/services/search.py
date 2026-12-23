"""Serving side of apps/search.py: the glossary index, built once at startup."""
from functools import lru_cache

from api.core.config import CACHE_SIZE, MAX_K
from apps import search

# once per worker: loads the model (~90 MB) and embeds every glossary entry, a few seconds
index = search.Index()


@lru_cache(maxsize=CACHE_SIZE)
def _top(question):
    # always compute MAX_K, so k=3 and k=5 for the same question share one cache entry
    return tuple(index.search(question, MAX_K))


def search_glossary(question, k):
    """Top-k [(score, section, term, entry)]. Embedding the question is the slow part (ms, not us),
    so repeat questions are answered from the cache."""
    return _top(question)[:k]
