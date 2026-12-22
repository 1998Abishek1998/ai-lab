"""Flask API for the digit classifier in apps/classify.py.

Train first (saves apps/classify_weights.npz):  python3 -m apps.classify
Run:   flask --app flask_api run --port 5000                  (dev)
       gunicorn -w 4 -b 0.0.0.0:5000 flask_api:app            (prod, pip install gunicorn)
"""
import math

import numpy as np

from flask import Flask, jsonify, request

from apps import classify
from utils.softmax import softmax

app = Flask(__name__)
weights = classify.load()  # once at startup, not per request

N_PIXELS = 64        # 8x8 image, row by row
MAX_PIXEL = 16       # training images use 0 (blank) .. 16 (full ink)
UNSURE_BELOW = 0.9   # top probability under this: send to a person, don't trust it


@app.get("/health")
def health():
    return {"status": "ok"}


def bad(message):
    return jsonify(error=message), 400


@app.post("/classify")
def classify_digit():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return bad("body must be a JSON object")
    pixels = body.get("pixels")
    if not isinstance(pixels, list) or len(pixels) != N_PIXELS:
        return bad(f"pixels must be a list of {N_PIXELS} numbers (8x8 image, row by row)")
    # bool is a subclass of int in Python, so True would pass as 1 without this
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in pixels):
        return bad("pixels must be finite numbers")
    if not all(0 <= v <= MAX_PIXEL for v in pixels):
        return bad(f"pixels must be between 0 and {MAX_PIXEL}")

    x = np.array(pixels, dtype=float)[None, :] / MAX_PIXEL  # same scaling as training
    probs = softmax(classify.forward(weights, x)[0])[0]
    digit = int(probs.argmax())
    return {
        "digit": digit,
        "probability": round(float(probs[digit]), 4),
        "unsure": bool(probs[digit] < UNSURE_BELOW),
        "probabilities": [round(float(p), 4) for p in probs],
    }
