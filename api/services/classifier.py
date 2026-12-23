"""Serving side of apps/classify.py: the trained model, loaded once."""
from functools import lru_cache

import numpy as np

from api.core.config import CACHE_SIZE
from apps import classify

# once at startup; the server never trains
try:
    weights = classify.load()
except FileNotFoundError:
    raise RuntimeError(f"no trained model at {classify.WEIGHTS}: run python3 -m apps.classify first") from None


def predict_proba(pixels):
    """10 probabilities for one 8x8 image given as 64 raw 0..16 pixels."""
    return _cached_proba(tuple(pixels))


@lru_cache(maxsize=CACHE_SIZE)
def _cached_proba(pixels):
    probs = predict_proba_many([pixels])[0]
    probs.setflags(write=False)  # one array is shared by every caller with the same image
    return probs


def predict_proba_many(images):
    """(n, 10) probabilities for n images, one matmul."""
    x = np.asarray(images, dtype=float) / 16  # same scaling as training
    return classify.predict_proba(weights, x)
