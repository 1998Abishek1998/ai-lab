from fastapi.testclient import TestClient

from api import app

client = TestClient(app)

assert client.get("/health").json() == {"status": "ok"}

# a spike after a steady stretch is flagged
values = [100, 101, 99, 100, 102, 98, 100, 101, 99, 100, 180]
r = client.post("/anomaly", json={"values": values, "window": 10})
assert r.status_code == 200, r.text
assert r.json() == {"count": 1, "anomalies": [{"index": 10, "value": 180}]}

# bad input is rejected with 422, not a crash
assert client.post("/anomaly", json={"values": [1, 2, 3], "window": 5}).status_code == 422
assert client.post("/anomaly", json={"values": ["a", "b"]}).status_code == 422
assert client.post("/anomaly", json={"values": [1] * 10_001}).status_code == 422

print("ok")
