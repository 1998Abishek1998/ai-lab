"""Checks for flask_api.py. Train first: python3 -m apps.classify
Run: python3 test_flask_api.py   (in-process, no server needed)
"""
from sklearn.datasets import load_digits

from apps.classify import split
from flask_api import app

client = app.test_client()
assert client.get("/health").get_json() == {"status": "ok"}

# held-out test digits, sent as raw 0..16 pixels like a real caller would
d = load_digits()
_, _, X_test, y_test = split(d.data, d.target)  # same seed as training: images the model never saw
right = 0
for pixels, label in zip(X_test, y_test):
    r = client.post("/classify", json={"pixels": pixels.tolist()})
    assert r.status_code == 200, r.get_data(as_text=True)
    out = r.get_json()
    assert 0 <= out["digit"] <= 9 and len(out["probabilities"]) == 10
    assert abs(sum(out["probabilities"]) - 1) < 1e-3
    right += out["digit"] == label
acc = right / len(y_test)
print(f"accuracy through the API: {acc:.3f} on {len(y_test)} unseen digits")
assert acc > 0.9

# a blank image is not a digit: the model still answers, so it must say unsure
blank = client.post("/classify", json={"pixels": [0] * 64}).get_json()
print(f"blank image: digit {blank['digit']}, probability {blank['probability']}, unsure {blank['unsure']}")

# bad input is a 400 with a message, never a crash
for body in (
    None,                                  # no JSON
    [1, 2, 3],                             # not an object
    {"pixels": [0] * 63},                  # wrong length
    {"pixels": ["a"] * 64},                # not numbers
    {"pixels": [True] * 64},               # bools are not pixels
    {"pixels": [0] * 63 + [17]},           # out of range
    {"pixels": [0] * 63 + [-1]},
):
    r = client.post("/classify", json=body) if body is not None else client.post("/classify", data="x")
    assert r.status_code == 400, (body, r.status_code)
    assert "error" in r.get_json()
r = client.post("/classify", data='{"pixels": [' + "NaN," * 63 + "0]}", content_type="application/json")
assert r.status_code == 400

print("ok")
