"""Serving side of apps/anomaly.py."""
from apps import anomaly


def detect(values, window, k):
    """Indices whose z-score against the trailing window is beyond k."""
    return anomaly.flag(values, window, k)
