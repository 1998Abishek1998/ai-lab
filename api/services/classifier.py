"""Serving side of apps/classify.py: the trained model, loaded once."""
import numpy as np

from apps import classify

# once at startup; the server never trains
try:
    weights = classify.load()
except FileNotFoundError:
    raise RuntimeError(f"no trained model at {classify.WEIGHTS}: run python3 -m apps.classify first") from None


def predict_proba(pixels):
    """10 probabilities for one 8x8 image given as 64 raw 0..16 pixels."""
    x = np.asarray(pixels, dtype=float)[None, :] / 16  # same scaling as training
    return classify.predict_proba(weights, x)[0]
