"""Calls every endpoint of the API (api/main.py) with good, bad and unauthorised inputs.

In-process, no server needed:   python3 -m tests.test_api
Against a running server:       API_URL=https://127.0.0.1:8443 API_KEY=... API_CA=cert.pem python3 -m tests.test_api
(behind nginx, keep the request rate under its limit or expect 429s)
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
    other_key = secrets.token_urlsafe(32)
    os.environ["API_KEYS"] = f"other={other_key}"                      # a second client
    from api.core.password import make_hash
    ui_password = "correct horse battery"
    os.environ["UI_PASSWORD_HASH"] = make_hash(ui_password)             # turns /login on
    from api.main import app
    import logging
    logging.getLogger("api.access").setLevel(logging.WARNING)  # one JSON line per request would bury the output
    client = TestClient(app)

auth = {"X-API-Key": key}


def post(path, body, headers=auth):
    return client.post(path, json=body, headers=headers)


# ---------- health: open, for load balancers ----------
assert client.get("/health").json() == {"status": "ok"}

# ---------- version: which commit and model files are live ----------
assert client.get("/version").status_code == 401
ver = client.get("/version", headers=auth).json()
assert set(ver) == {"git_sha", "models"} and all(len(h) == 12 for h in ver["models"].values())
assert "delivery_v2_model.pkl" in ver["models"], ver
print("version:", ver)

# ---------- request id: echoed back, made up when missing or unsafe ----------
r = client.get("/health", headers={"X-Request-ID": "abc-123"})
assert r.headers["X-Request-ID"] == "abc-123"
assert len(client.get("/health").headers["X-Request-ID"]) == 32
assert client.get("/health", headers={"X-Request-ID": 'x" injected'}).headers["X-Request-ID"] != 'x" injected'

# ---------- auth: every other endpoint needs the key ----------
spike = {"values": [100, 101, 99, 100, 102, 98, 100, 101, 99, 100, 180], "window": 10}
assert post("/anomaly", spike, headers={}).status_code == 401
assert post("/anomaly", spike, headers={"X-API-Key": "wrong"}).status_code == 401
assert post("/classify", {"pixels": [0] * 64}, headers={}).status_code == 401
assert post("/delivery", {"distance_km": 5, "traffic": 0, "hour": 3}, headers={}).status_code == 401
assert post("/delivery/batch", {"deliveries": []}, headers={}).status_code == 401
assert post("/classify/batch", {"images": []}, headers={}).status_code == 401
assert post("/search", {"question": "angle"}, headers={}).status_code == 401
assert post("/generate", {"prompt": "The "}, headers={}).status_code == 401
assert post("/recommend", {"user": 0}, headers={}).status_code == 401
assert post("/recommend/similar", {"item": 0}, headers={}).status_code == 401
# key is checked before the body is read: junk without a key is 401, not 422
assert client.post("/anomaly", content="{junk", headers={"Content-Type": "application/json"}).status_code == 401
print("no key / wrong key: 401")

# ---------- password login for the UI (in-process only: needs the hash this run made) ----------
if not url:
    from api.core.password import SESSION, check, make_token, parse, token_ok
    stored = os.environ["UI_PASSWORD_HASH"]
    assert check(ui_password, stored) and not check("correct horse batterY", stored)
    assert make_hash(ui_password) != stored                       # new salt each time
    for bad in ["", "scrypt$16384$8$1$aa$bb", "scrypt:16384:8:1:zz:00", "scrypt:16384:8:1:00:00"]:
        try:
            parse(bad)
            raise AssertionError(f"parsed {bad!r}")
        except ValueError:
            pass
    now = time.time()
    tok = make_token(stored, now)
    assert token_ok(tok, stored, now) and not token_ok(tok, stored, now + SESSION + 1)   # expires
    exp, _, sig = tok.partition(".")
    assert not token_ok(f"{int(exp) + 9999}.{sig}", stored, now)                       # expiry moved: signature fails
    assert not token_ok(tok, make_hash(ui_password), now)                              # new hash logs old sessions out
    assert not token_ok("", stored) and not token_ok("abc", stored) and not token_ok(".", stored)

    assert post("/login", {"password": "wrong"}, headers={}).status_code == 401
    assert post("/login", {"password": ""}, headers={}).status_code == 422
    assert post("/login", {"password": "x" * 201}, headers={}).status_code == 422
    r = post("/login", {"password": ui_password}, headers={})
    assert r.status_code == 200 and r.json()["expires_in"] == SESSION
    session = {"Authorization": f"Bearer {r.json()['token']}"}
    assert client.get("/version", headers=session).status_code == 200
    assert post("/delivery", {"distance_km": 5, "traffic": 0, "hour": 3}, headers=session).status_code == 200
    assert client.get("/version", headers={"Authorization": f"Bearer {exp}.{'0' * 64}"}).status_code == 401
    assert client.get("/version", headers={"Authorization": f"Basic {r.json()['token']}"}).status_code == 401
    assert client.get("/version", headers={"Authorization": f"Bearer {make_token(stored, now - SESSION - 1)}"}).status_code == 401
    print("login: wrong password 401, token opens routes, expired or altered token 401")

# ---------- /ui: the browser UI loads without a key, and opens nothing else ----------
r = client.get("/ui/")
assert r.status_code == 200 and "<title>ai-lab</title>" in r.text
assert "default-src 'self'" in r.headers["Content-Security-Policy"]
for f in ["app.js", "pages.js", "logic.js", "app.css", "fonts/instrument-sans.woff2"]:
    assert client.get(f"/ui/{f}").status_code == 200, f
assert client.get("/uix").status_code == 401           # only /ui and /ui/..., not every path starting "ui"
assert client.get("/ui/../version").status_code == 401  # no way round the key through the static mount
print("ui: loads without a key, CSP set, API still locked")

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

huge = post("/anomaly", {"values": [1e200] * 60 + [1.5e200], "window": 50})
assert huge.json()["anomalies"] == [{"index": 60, "value": 1.5e200}]  # squares past 1e308 must not hide it
print("anomaly, huge values:", huge.json())

for bad in (
    {"values": [1, 2, 3], "window": 5},      # window too big
    {"values": ["a", "b"]},                  # not numbers
    {"values": ["1", "2", "3"]},             # numbers as strings: strict, rejected
    {"values": [True, False, True]},         # bools are not numbers
    {"values": [1, 2, 3], "window": 2, "k": 0},
    {"values": [1] * 1_000_001},             # over the cap
    {"values": [1, 2, 3], "windw": 2},       # typo: an error, not silently window=50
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
    {"pixels": [0] * 64, "admin": True},     # unknown field
):
    assert post("/classify", bad).status_code == 422, bad
r = client.post("/classify", content='{"pixels": [' + "NaN," * 63 + "0]}",
                headers={**auth, "Content-Type": "application/json"})
assert r.status_code == 422
print("bad inputs: 422")

# /classify/batch: all unseen digits in one call, same answers as one by one
r = post("/classify/batch", {"images": X_test.tolist()})
assert r.status_code == 200, r.text
results = r.json()["results"]
assert len(results) == len(y_test)
assert sum(o["digit"] == y for o, y in zip(results, y_test)) == right
for pixels, o in list(zip(X_test, results))[:5]:
    assert post("/classify", {"pixels": pixels.tolist()}).json() == o
print(f"classify/batch, {len(results)} images in one call: same answers as one by one")
for bad in (
    {"images": []},                          # empty
    {"images": [[0] * 64] * 1001},           # over MAX_BATCH
    {"images": [[0] * 64, [0] * 63]},        # one bad image fails the whole batch
):
    assert post("/classify/batch", bad).status_code == 422

# ---------- /delivery ----------
def minutes(distance_km, traffic, hour):
    r = post("/delivery", {"distance_km": distance_km, "traffic": traffic, "hour": hour})
    assert r.status_code == 200, r.text
    return r.json()["minutes"]

# truth without noise: 10 + 3 * km * (1 + traffic) + 8 * rush-hour bump
quiet = minutes(5, 0, 3)              # 10 + 15 + 0 = 25
jammed = minutes(10, 1, 3)            # 10 + 60 + 0 = 70
print(f"delivery, 5 km empty roads at 3am: {quiet} min (truth 25)")
print(f"delivery, 10 km jammed at 3am: {jammed} min (truth 70)")
assert abs(quiet - 25) < 3 and abs(jammed - 70) < 3
assert minutes(12, 0.5, 3) > minutes(4, 0.5, 3)          # longer trip, more time
assert minutes(8, 1, 3) > minutes(8, 0, 3)               # more traffic, more time
# not checked: rush hour. The 16-unit net learns one smooth midday hump and misses
# both 8:30 and 17:30 peaks (up to 8 min low there). See theories/api.md.

for bad in (
    {"distance_km": 5, "traffic": 0},                      # missing field
    {"distance_km": 0, "traffic": 0, "hour": 3},           # below training range
    {"distance_km": 100, "traffic": 0, "hour": 3},         # above training range
    {"distance_km": 5, "traffic": 1.5, "hour": 3},
    {"distance_km": 5, "traffic": 0, "hour": 24},
    {"distance_km": "5", "traffic": 0, "hour": 3},         # string
    {"distance_km": 5, "traffic": True, "hour": 3},        # bool
    {"distance_km": 5, "traffic": 0, "hour": 3, "tip": 2}, # unknown field
):
    assert post("/delivery", bad).status_code == 422, bad
print("delivery bad inputs: 422")

# /delivery/batch: same answers as one by one, in request order
trips = [{"distance_km": float(km), "traffic": t, "hour": h} for km in (1, 5, 15) for t in (0, 1) for h in (3, 17.5)]
r = post("/delivery/batch", {"deliveries": trips})
assert r.status_code == 200, r.text
assert r.json()["minutes"] == [minutes(**t) for t in trips]
print(f"delivery/batch, {len(trips)} trips in one call: same answers as one by one")
for bad in (
    {"deliveries": []},
    {"deliveries": [trips[0]] * 1001},
    {"deliveries": [trips[0], {"distance_km": 99, "traffic": 0, "hour": 3}]},
    {"deliveries": trips[0]},                # an object, not a list
):
    assert post("/delivery/batch", bad).status_code == 422, bad

# cache: a repeat request is answered from the worker's lru_cache (in-process only)
if not url:
    from api.services import classifier, delivery
    hits = delivery.predict_minutes.cache_info().hits
    minutes(7, 0.2, 11), minutes(7, 0.2, 11)
    assert delivery.predict_minutes.cache_info().hits == hits + 1
    hits = classifier._cached_proba.cache_info().hits
    post("/classify", {"pixels": X_test[0].tolist()})
    assert classifier._cached_proba.cache_info().hits == hits + 1
    print("cache: repeat requests hit the lru_cache")

# ---------- /delivery/v2 ----------
from typing import get_args

from apps import delivery_v2 as v2_app
from api.schemas.delivery_v2 import Payment, Zone

# the schema's lists are the training's: a zone renamed on one side only would encode as all zeros
assert set(get_args(Zone)) == {*v2_app.ZONES, "unknown"}, get_args(Zone)
assert set(get_args(Payment)) == set(v2_app.PAYMENTS), get_args(Payment)

order = {"distance_km": 5, "zone": "centre", "hour": 17.5, "weekday": 4, "weight_kg": 2, "payment": "card"}
assert post("/delivery/v2", order, headers={}).status_code == 401
assert post("/delivery/v2/batch", {"deliveries": [order]}, headers={}).status_code == 401


def minutes_v2(**change):
    r = post("/delivery/v2", {**order, **change})
    assert r.status_code == 200, r.text
    return r.json()["minutes"]


base = minutes_v2()
print(f"delivery/v2, 5 km centre, Friday 17:30, 2 kg, card: {base} min")
assert 5 < base < 200
# effects built into the simulation (apps/delivery_v2.simulate); a model that lost one fails here
assert minutes_v2(zone="centre") > minutes_v2(zone="suburbs") + 5   # rush hour hits the centre hardest
assert minutes_v2(payment="cash") > minutes_v2(payment="card")      # change at the door
assert minutes_v2(weight_kg=20) > minutes_v2(weight_kg=2) + 3       # heavy parcels, past 10 kg
assert minutes_v2(weekday=6) < minutes_v2(weekday=2)                # weekends are faster
assert minutes_v2(distance_km=12) > minutes_v2(distance_km=2)
# weight not known: left out or null, same answer
no_weight = {k: v for k, v in order.items() if k != "weight_kg"}
r = post("/delivery/v2", no_weight)
assert r.status_code == 200 and r.json()["minutes"] == minutes_v2(weight_kg=None), r.text

for bad in (
    {**order, "zone": "moon"},             # not a zone
    {**order, "zone": "Centre"},           # names are exact
    {**order, "payment": "crypto"},
    {**order, "weekday": 7},
    {**order, "weekday": 4.0},             # strict: a whole number, not a float
    {**order, "distance_km": 99},          # above training range
    {**order, "hour": 24},
    {**order, "weight_kg": 0},             # below training range: null means not known
    {**order, "weight_kg": "2"},           # string
    {**order, "tip": 2},                   # unknown field
    no_weight | {"zone": None},            # missing zone is "unknown", not null
    {k: v for k, v in order.items() if k != "payment"},   # missing field
):
    assert post("/delivery/v2", bad).status_code == 422, bad
print("delivery/v2 bad inputs: 422")

# /delivery/v2/batch: same answers as one by one, in request order
orders = [{**order, "zone": z, "payment": p, "weight_kg": w}
          for z in ("centre", "airport", "unknown") for p in ("card", "cash") for w in (None, 25)]
r = post("/delivery/v2/batch", {"deliveries": orders})
assert r.status_code == 200, r.text
assert r.json()["minutes"] == [minutes_v2(**o) for o in orders]
print(f"delivery/v2/batch, {len(orders)} orders in one call: same answers as one by one")
for bad in (
    {"deliveries": []},
    {"deliveries": [order] * 1001},
    {"deliveries": [order, {**order, "zone": "moon"}]},   # one bad row fails the whole batch
    {"deliveries": order},                                # an object, not a list
):
    assert post("/delivery/v2/batch", bad).status_code == 422, bad

if not url:
    # the API answers what the training code answers: serving can't drift from apps/delivery_v2.encode
    import numpy as np
    cols = {k: np.array([o[k] for o in orders], dtype=object if k in ("zone", "payment") else float)
            for k in order}
    expected = v2_app.predict_minutes(v2_app.load(), cols).round(1)
    assert np.allclose(r.json()["minutes"], expected, atol=0.1), (r.json()["minutes"], expected)
    from api.services import delivery_v2 as v2_service
    hits = v2_service.predict_minutes.cache_info().hits
    minutes_v2(hour=11), minutes_v2(hour=11)
    assert v2_service.predict_minutes.cache_info().hits == hits + 1
    print("delivery/v2: same minutes as apps.delivery_v2, repeat requests hit the lru_cache")

# ---------- /search ----------
def terms(question, k=5):
    r = post("/search", {"question": question, "k": k})
    assert r.status_code == 200, r.text
    return [h["term"] for h in r.json()["results"]]

top = terms("how do I measure angle between vectors")
print("search, angle between vectors:", top)
assert "Cosine similarity" in top[:3]
assert terms("why is my test score much worse than train")[0] == "Overfitting"
assert len(terms("softmax", k=1)) == 1 and len(terms("softmax", k=20)) == 20
assert terms("softmax", k=3) == terms("softmax", k=20)[:3]    # one cached top-20, sliced
hit = post("/search", {"question": "  chain rule  ", "k": 1}).json()["results"][0]
assert hit["term"] == "Chain rule" and hit["section"] == "Chain rule and backprop" and hit["text"].startswith("**Chain rule**")

for bad in (
    {"question": ""},
    {"question": "   "},                     # only spaces
    {"question": "x" * 501},                 # over MAX_QUESTION
    {"question": "angle", "k": 0},
    {"question": "angle", "k": 21},          # over MAX_K
    {"question": 42},                        # not a string
    {"question": ["angle"]},
    {"question": "angle", "top": 3},         # unknown field
):
    assert post("/search", bad).status_code == 422, bad
print("search bad inputs: 422")

if not url:
    from api.services import search as search_service
    hits = search_service._top.cache_info().hits
    terms("what is a gradient"), terms("what is a gradient", k=2)
    assert search_service._top.cache_info().hits == hits + 1
    print("search cache: repeat question, any k, hits the lru_cache")

# ---------- /recommend ----------
# known answers from the saved model: what each user already rated, each item's genre
from apps.recommend import load as load_recommender
rec_params, _, rec_seen, rec_genre = load_recommender()
n_users, n_items = len(rec_params["U"]), len(rec_params["V"])

r = post("/recommend", {"user": 0})
assert r.status_code == 200, r.text
body = r.json()
items = [x["item"] for x in body["items"]]
scores = [x["score"] for x in body["items"]]
assert body["user"] == 0 and body["cold_start"] is False and len(items) == 10
assert not set(items) & rec_seen[0], "recommended something the user already rated"
assert scores == sorted(scores, reverse=True)
print("recommend, user 0:", items[:5], scores[:5])

new = post("/recommend", {"n": 3}).json()
assert new["cold_start"] is True and new["user"] is None and len(new["items"]) == 3
best = sorted(range(n_items), key=lambda i: -rec_params["bi"][i])[:3]
assert [x["item"] for x in new["items"]] == best, "new user must get the best items overall"
print("recommend, new user:", new["items"])

# every user: picks never repeat a rated item
for u in random.Random(0).sample(range(n_users), 50):
    picks = {x["item"] for x in post("/recommend", {"user": u, "n": 50}).json()["items"]}
    assert len(picks) == 50 and not picks & rec_seen[u]
print("recommend, 50 random users x 50 items: none already rated")

sim = post("/recommend/similar", {"item": 0}).json()
assert sim["item"] == 0 and len(sim["items"]) == 5 and 0 not in [x["item"] for x in sim["items"]]
assert rec_genre[sim["items"][0]["item"]] == rec_genre[0], "most similar item should share the genre"
assert all(-1 <= x["score"] <= 1 for x in sim["items"])
print("recommend, similar to item 0:", sim["items"][:3])

assert post("/recommend", {"user": n_users - 1, "n": 1}).status_code == 200
assert post("/recommend/similar", {"item": n_items - 1, "n": 50}).status_code == 200
assert post("/recommend", {"user": n_users}).status_code == 404
assert post("/recommend/similar", {"item": n_items}).status_code == 404
for path, bad in [("/recommend", {"user": -1}), ("/recommend", {"user": "3"}), ("/recommend", {"user": True}),
                  ("/recommend", {"user": 1.5}), ("/recommend", {"n": 0}), ("/recommend", {"n": 51}),
                  ("/recommend", {"usr": 3}), ("/recommend/similar", {}), ("/recommend/similar", {"item": -1})]:
    assert post(path, bad).status_code == 422, (path, bad)
print("recommend bad inputs: 422, unknown ids: 404")

# ---------- /generate ----------
r = post("/generate", {"prompt": "The ", "length": 100, "seed": 0})
assert r.status_code == 200, r.text
gen = r.json()
assert gen["prompt"] == "The " and 0 < len(gen["text"]) <= 100   # 100 bytes; a non-ASCII char is 2-4 of them
print("generate, 'The ':", repr(gen["text"][:60]))
assert post("/generate", {"prompt": "The ", "length": 100, "seed": 0}).json() == gen, "same seed, same text"
assert post("/generate", {"prompt": "The ", "length": 100, "seed": 1}).json() != gen

# more like the training text than random: mostly lowercase letters and spaces, as in the notes
common = sum(c.islower() or c == " " for c in post("/generate", {"prompt": "a", "length": 1000, "seed": 2}).json()["text"])
print(f"generate, 1,000 chars: {common / 10:.0f}% lowercase or space")
assert common > 600

# prompt longer than the model's 32-char context: still works, uses the last 32
assert post("/generate", {"prompt": "x" * 500, "length": 1}).status_code == 200
# bytes, not characters: any language or emoji works, even ones never in the training text
r = post("/generate", {"prompt": "naïve 日本 🙂", "length": 50, "seed": 0})
assert r.status_code == 200 and r.json()["prompt"] == "naïve 日本 🙂", r.text
print("generate, unicode prompt:", repr(r.json()["text"][:40]))
for bad in [{}, {"prompt": ""}, {"prompt": "a" * 501}, {"prompt": 42}, {"prompt": "a", "length": 0},
            {"prompt": "a", "length": 1001}, {"prompt": "a", "temperature": 0}, {"prompt": "a", "temperature": 1e-320}, {"prompt": "a", "temperature": 2.5},
            {"prompt": "a", "seed": -1}, {"prompt": "a", "lenght": 5}]:
    assert post("/generate", bad).status_code == 422, bad
print("generate bad inputs: 422")

# ---------- in-process only: settings and logs ----------
if not url:
    # second client from API_KEYS works, and is told apart in the log
    import io, json, logging
    from api.core.access_log import log
    buf = io.StringIO()
    log.handlers, saved = [handler := logging.StreamHandler(buf)], log.handlers
    log.setLevel(logging.INFO)
    assert post("/delivery", {"distance_km": 5, "traffic": 0, "hour": 3}, headers={"X-API-Key": other_key}).status_code == 200
    assert post("/delivery", {"distance_km": 5, "traffic": 0, "hour": 3}, headers={"X-API-Key": "nope"}).status_code == 401
    log.handlers = saved
    log.setLevel(logging.WARNING)
    lines = [json.loads(l) for l in buf.getvalue().splitlines()]
    assert [(l["client"], l["status"]) for l in lines] == [("other", 200), (None, 401)], lines
    assert other_key not in buf.getvalue() and "nope" not in buf.getvalue(), "keys must never be logged"
    print("access log:", lines[0])

    from api.core.config import _parse_keys
    good = "k" * 32
    assert _parse_keys(f"a={good},b={'j' * 32}", "") == {"a": good, "b": "j" * 32}
    assert _parse_keys("", good) == {"default": good}
    for keys, single in [("", ""), ("a=short", ""), (f"a={good},a={'j' * 32}", ""),
                         (f"a={good},b={good}", ""), (f"bad name={good}", ""), ("", "short")]:
        try:
            _parse_keys(keys, single)
        except RuntimeError:
            continue
        raise AssertionError(f"accepted bad keys: {keys!r} {single!r}")
    print("api keys: per client, bad config refused at startup")

    # ROUTES: a process serving only light endpoints never loads torch; a typo stops startup
    import subprocess, sys
    check = "import sys, api.main; assert 'sentence_transformers' not in sys.modules; print(sorted(api.main.app.openapi()['paths']))"
    env = {**os.environ, "ROUTES": "anomaly,delivery,delivery_v2"}
    out = subprocess.run([sys.executable, "-c", check], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and "/search" not in out.stdout and "/anomaly" in out.stdout, out.stderr
    assert "/delivery/v2" in out.stdout, out.stdout
    out = subprocess.run([sys.executable, "-c", "import api.main"], env={**env, "ROUTES": "serch"}, capture_output=True, text=True)
    assert out.returncode != 0 and "unknown ['serch']" in out.stderr
    print("routes: ROUTES=anomaly,delivery,delivery_v2 skips torch, a typo refuses to start")

    # UI_PASSWORD_HASH: unset means no /login (the key still works); malformed stops startup
    paths = "import api.main; print(sorted(api.main.app.openapi()['paths']))"
    no_login = ("from fastapi.testclient import TestClient; import api.main; c = TestClient(api.main.app); "
                "print(c.post('/login', json={'password': 'x'}).status_code, sorted(api.main.app.openapi()['paths']))")
    out = subprocess.run([sys.executable, "-c", no_login], env={**env, "UI_PASSWORD_HASH": ""}, capture_output=True, text=True)
    # 404, not 401: the UI tells "no password login here" apart from "wrong password"
    last = out.stdout.splitlines()[-1] if out.stdout else ""   # the access log prints its own line first
    assert out.returncode == 0 and last.startswith("404") and "/login" not in last and "/delivery" in last, out.stderr
    out = subprocess.run([sys.executable, "-c", paths], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and "/login" in out.stdout, out.stderr
    out = subprocess.run([sys.executable, "-c", "import api.main"], env={**env, "UI_PASSWORD_HASH": "scrypt$16384$8$1$aa$bb"}, capture_output=True, text=True)
    assert out.returncode != 0 and "UI_PASSWORD_HASH must look like" in out.stderr, out.stderr
    bad_n = f"scrypt:1000:8:1:{'00' * 16}:{'00' * 32}"   # well formed, but scrypt needs n a power of 2
    out = subprocess.run([sys.executable, "-c", "import api.main"], env={**env, "UI_PASSWORD_HASH": bad_n}, capture_output=True, text=True)
    assert out.returncode != 0 and "power of 2" in out.stderr, out.stderr
    print("login: off without a hash (404), a malformed hash refuses to start")

# ---------- size cap: refused before parsing ----------
r = client.post("/anomaly", content=b" " * (33 * 1024 * 1024), headers={**auth, "Content-Type": "application/json"})
assert r.status_code == 413
if not url:  # nginx buffers and sets Content-Length, so only the app itself sees this
    r = client.post("/anomaly", content=iter([b'{"values": [1, 2, 3]}']), headers={**auth, "Content-Type": "application/json"})
    assert r.status_code == 411, r.status_code
print("oversized body: 413, chunked body: 411")

# ---------- a big request stays fast ----------
big = [random.gauss(100, 10) for _ in range(1_000_000)]
big[500_000] += 200
t = time.perf_counter()
r = post("/anomaly", {"values": big, "window": 1000})
print(f"anomaly, 1,000,000 values: {time.perf_counter() - t:.2f}s")
assert {"index": 500_000, "value": big[500_000]} in r.json()["anomalies"]

print("ok")
