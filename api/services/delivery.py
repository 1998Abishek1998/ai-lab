"""Serving side of apps/train.py: the trained delivery-time net, loaded once."""
import numpy as np

from apps import train

# once at startup; the server never trains
try:
    model = train.load()
except FileNotFoundError:
    raise RuntimeError(f"no trained model at {train.WEIGHTS}: run python3 -m apps.train first") from None


def predict_minutes(distance_km, traffic, hour):
    """Minutes for one delivery. Scaling in and out happens inside, same as training."""
    return float(train.predict_minutes(model, np.array([[distance_km, traffic, hour]]))[0])
