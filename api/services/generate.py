"""Serving side of apps/tiny_lm.py: the trained model, loaded once."""
import numpy as np

from apps import tiny_lm

# once at startup; the server never trains
try:
    weights, chars = tiny_lm.load()
except FileNotFoundError:
    raise RuntimeError(f"no trained model at {tiny_lm.WEIGHTS}: run python3 -m apps.tiny_lm first") from None
stoi = {c: i for i, c in enumerate(chars)}


def unknown(prompt):
    """Characters the model never saw in training, sorted. It has no embedding for them."""
    return sorted(set(prompt) - stoi.keys())


def generate(prompt, length, temperature, seed):
    # no cache: sampling is random, a repeat prompt should get a new answer
    ids = tiny_lm.generate(weights, [stoi[c] for c in prompt], length,
                           np.random.default_rng(seed), temperature)
    return "".join(chars[i] for i in ids[len(prompt):])
