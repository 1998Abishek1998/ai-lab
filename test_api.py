import os

import httpx
from fastapi.testclient import TestClient

from api import app

# API_URL set: hit the running server over HTTP (shows in its log).
# Not set: call the app in-process, no server needed.
url = os.environ.get("API_URL")
client = httpx.Client(base_url=url, timeout=30) if url else TestClient(app)

assert client.get("/health").json() == {"status": "ok"}

# a spike after a steady stretch is flagged
values = [100, 101, 99, 100, 102, 98, 100, 101, 99, 100, 180]
r = client.post("/anomaly", json={"values": values, "window": 10})
assert r.status_code == 200, r.text
assert r.json() == {"count": 1, "anomalies": [{"index": 10, "value": 180}]}

# bad input is rejected with 422, not a crash
assert client.post("/anomaly", json={"values": [1, 2, 3], "window": 5}).status_code == 422
assert client.post("/anomaly", json={"values": ["a", "b"]}).status_code == 422
assert client.post("/anomaly", json={"values": [1] * 1_000_001}).status_code == 422

# a big request stays fast
import random, time
big = [random.gauss(100, 10) for _ in range(1_000_000)]
big[500_000] += 200
t = time.perf_counter()
r = client.post("/anomaly", json={"values": big, "window": 1000})
print(f"1,000,000 values through the API: {time.perf_counter() - t:.2f}s")
assert {"index": 500_000, "value": big[500_000]} in r.json()["anomalies"]

print("ok")
