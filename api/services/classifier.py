"""Serving side of apps/classify.py: the trained model, loaded once."""
import numpy as np

from apps import classify

# once at startup; the server never trains. Train with: python3 -m apps.classify
weights = classify.load()


def predict_proba(pixels):
    """10 probabilities for one 8x8 image given as 64 raw 0..16 pixels."""
    x = np.asarray(pixels, dtype=float)[None, :] / 16  # same scaling as training
    return classify.predict_proba(weights, x)[0]
