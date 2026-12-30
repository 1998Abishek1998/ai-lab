"""Serving side of apps/delivery_v2.py: the six-feature boosting model, loaded once."""
from functools import lru_cache

import numpy as np

from api.core.config import CACHE_SIZE
from apps import delivery_v2

FIELDS = ["distance_km", "zone", "hour", "weekday", "weight_kg", "payment"]

# once at startup; the server never trains
try:
    bundle = delivery_v2.load()
except FileNotFoundError:
    raise RuntimeError(f"no trained model at {delivery_v2.MODEL}: run python3 -m apps.delivery_v2 first") from None


def predict_many(rows):
    """Minutes for rows of (distance_km, zone, hour, weekday, weight_kg, payment); weight None = not known."""
    distance, zone, hour, weekday, weight, payment = zip(*rows)
    cols = {"distance_km": np.array(distance, dtype=float), "zone": np.array(zone, dtype=object),
            "hour": np.array(hour, dtype=float), "weekday": np.array(weekday),
            "weight_kg": np.array(weight, dtype=float),   # None -> NaN, as training saw a missing weight
            "payment": np.array(payment, dtype=object)}
    return delivery_v2.predict_minutes(bundle, cols)


@lru_cache(maxsize=CACHE_SIZE)
def predict_minutes(distance_km, zone, hour, weekday, weight_kg, payment):
    """Minutes for one delivery."""
    return float(predict_many([(distance_km, zone, hour, weekday, weight_kg, payment)])[0])
