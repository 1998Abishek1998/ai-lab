"""Calls every endpoint of the API (api/main.py) with good, bad and unauthorised inputs.

In-process, no server needed:   python3 -m tests.test_api
Against a running server:       API_URL=https://127.0.0.1:8443 API_KEY=... API_CA=cert.pem python3 -m tests.test_api
(API_CA: the server's certificate, for a self-signed one. Leave out for a real one.)
"""
import os
import random
import secrets
import time

import httpx
from fastapi.testclient import TestClient
from sklearn.datasets import load_digits

url = os.environ.get("API_URL")
if url:
    key = os.environ["API_KEY"]
    client = httpx.Client(base_url=url, timeout=30, verify=os.environ.get("API_CA", True))
else:
    key = os.environ.setdefault("API_KEY", secrets.token_urlsafe(32))  # before api reads it
    from api.main import app
    client = TestClient(app)

auth = {"X-API-Key": key}


def post(path, body, headers=auth):
    return client.post(path, json=body, headers=headers)


# ---------- health: open, for load balancers ----------
assert client.get("/health").json() == {"status": "ok"}

# ---------- auth: every other endpoint needs the key ----------
spike = {"values": [100, 101, 99, 100, 102, 98, 100, 101, 99, 100, 180], "window": 10}
assert post("/anomaly", spike, headers={}).status_code == 401
assert post("/anomaly", spike, headers={"X-API-Key": "wrong"}).status_code == 401
assert post("/classify", {"pixels": [0] * 64}, headers={}).status_code == 401
print("no key / wrong key: 401")

# ---------- /anomaly ----------
r = post("/anomaly", spike)
assert r.status_code == 200, r.text
assert r.json() == {"count": 1, "anomalies": [{"index": 10, "value": 180}]}
print("anomaly, spike after steady values:", r.json())

steady = post("/anomaly", {"values": [100, 101, 99, 100, 102, 98, 100, 101, 99, 100, 101], "window": 10})
assert steady.json()["count"] == 0
print("anomaly, no spike:", steady.json())

dip = post("/anomaly", {"values": [50] * 5 + [51, 49] * 5 + [10], "window": 10, "k": 3})
assert dip.json()["anomalies"] == [{"index": 15, "value": 10}]
print("anomaly, sudden drop:", dip.json())

for bad in (
    {"values": [1, 2, 3], "window": 5},      # window too big
    {"values": ["a", "b"]},                  # not numbers
    {"values": ["1", "2", "3"]},             # numbers as strings: strict, rejected
    {"values": [True, False, True]},         # bools are not numbers
    {"values": [1, 2, 3], "window": 2, "k": 0},
    {"values": [1] * 1_000_001},             # over the cap
):
    assert post("/anomaly", bad).status_code == 422, bad

# ---------- /classify ----------
d = load_digits()
from apps.classify import split
_, _, X_test, y_test = split(d.data, d.target)  # images the model never saw

for pixels, label in list(zip(X_test, y_test))[:3]:
    out = post("/classify", {"pixels": pixels.tolist()}).json()
    print(f"classify, a {label}: digit {out['digit']}, probability {out['probability']}, unsure {out['unsure']}")

right = sum(post("/classify", {"pixels": p.tolist()}).json()["digit"] == y for p, y in zip(X_test, y_test))
print(f"classify, all {len(y_test)} unseen digits: accuracy {right / len(y_test):.3f}")
assert right / len(y_test) > 0.9

blank = post("/classify", {"pixels": [0] * 64}).json()
print(f"classify, blank image: digit {blank['digit']}, probability {blank['probability']}, unsure {blank['unsure']}")
assert blank["unsure"]

for bad in (
    {"pixels": [0] * 63},                    # wrong length
    {"pixels": ["a"] * 64},                  # not numbers
    {"pixels": [True] * 64},                 # bools
    {"pixels": [0] * 63 + [17]},             # out of range
    {"pixels": [0] * 63 + [-1]},
    [0] * 64,                                # not an object
):
    assert post("/classify", bad).status_code == 422, bad
r = client.post("/classify", content='{"pixels": [' + "NaN," * 63 + "0]}",
                headers={**auth, "Content-Type": "application/json"})
assert r.status_code == 422
print("bad inputs: 422")

# ---------- size cap: refused before parsing ----------
r = client.post("/anomaly", content=b" " * (33 * 1024 * 1024), headers={**auth, "Content-Type": "application/json"})
assert r.status_code == 413
print("oversized body: 413")

# ---------- a big request stays fast ----------
big = [random.gauss(100, 10) for _ in range(1_000_000)]
big[500_000] += 200
t = time.perf_counter()
r = post("/anomaly", {"values": big, "window": 1000})
print(f"anomaly, 1,000,000 values: {time.perf_counter() - t:.2f}s")
assert {"index": 500_000, "value": big[500_000]} in r.json()["anomalies"]

print("ok")
