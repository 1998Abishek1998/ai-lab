"""Serving side of apps/tiny_lm.py: the trained model, loaded once."""
import numpy as np

from apps import tiny_lm

# once at startup; the server never trains
try:
    weights = tiny_lm.load()
except FileNotFoundError:
    raise RuntimeError(f"no trained model at {tiny_lm.WEIGHTS}: run python3 -m apps.tiny_lm first") from None


def generate(prompt, length, temperature, seed):
    """`length` new bytes, decoded. Bytes, not characters: any prompt works, in any language."""
    # no cache: sampling is random, a repeat prompt should get a new answer
    start = tiny_lm.encode(prompt)
    ids = tiny_lm.generate(weights, start, length, np.random.default_rng(seed), temperature)
    return tiny_lm.decode(ids[len(start):])
