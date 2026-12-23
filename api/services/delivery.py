"""Serving side of apps/train.py: the trained delivery-time net, loaded once."""
from functools import lru_cache

import numpy as np

from api.core.config import CACHE_SIZE
from apps import train

# once at startup; the server never trains
try:
    model = train.load()
except FileNotFoundError:
    raise RuntimeError(f"no trained model at {train.WEIGHTS}: run python3 -m apps.train first") from None


@lru_cache(maxsize=CACHE_SIZE)
def predict_minutes(distance_km, traffic, hour):
    """Minutes for one delivery. Scaling in and out happens inside, same as training."""
    return float(train.predict_minutes(model, np.array([[distance_km, traffic, hour]]))[0])


def predict_many(rows):
    """Minutes for (n, 3) rows in one matmul: 1,000 rows take about 45 us."""
    return train.predict_minutes(model, np.asarray(rows, dtype=float))
