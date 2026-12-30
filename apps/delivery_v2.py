"""Delivery time v2: six features, dirty data, baselines, from-scratch vs library models.

Run:  python3 -m apps.delivery_v2   (prints the results table, saves assests/delivery_v2.png
                                     and apps/delivery_v2_model.pkl for the API, then ok)
Plan and results: contexts/delivery_v2.md. Separate from apps/train.py, which /delivery serves.
"""
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge

from apps.classify import split
from utils.gradients import train

ZONES = np.array(["centre", "old_town", "harbour", "university", "suburbs", "airport"])
ZONE_SHARE = [0.30, 0.15, 0.15, 0.15, 0.20, 0.05]
ZONE_BASE = np.array([18, 16, 12, 12, 8, 10])        # minutes before the first km
ZONE_RUSH = np.array([1.5, 1.2, 1.0, 0.6, 0.4, 0.8])  # rush hour hits the centre hardest
PAYMENTS = np.array(["card", "cash", "wallet"])
MAX_MINUTES = 6 * 60   # longer = order never closed, a data error, not a slow delivery


# ============================================================
# Part 1: data
# ============================================================

def simulate(n, rng):
    """n orders over 12 months as a dict of columns, plus how many bad rows were injected.
    Minutes creep up ~1% a month (more orders, same couriers): only a time split sees that."""
    day = rng.integers(0, 365, n)
    hour = rng.uniform(7, 23, n)
    created_at = day * 24 + hour                            # hours since 1 Jan, a Monday
    weekday = day % 7                                       # 0 Monday .. 6 Sunday
    zone = rng.choice(len(ZONES), n, p=ZONE_SHARE)
    distance = np.clip(rng.gamma(2, 2.5, n), 0.5, 15)       # right-skewed: most trips are short
    weight = np.clip(rng.lognormal(0.5, 1, n), 0.1, 30)
    payment = rng.choice(len(PAYMENTS), n, p=[0.6, 0.15, 0.25])

    rush = np.exp(-((hour - 8.5) / 1.5) ** 2) + np.exp(-((hour - 17.5) / 1.5) ** 2)
    minutes = (ZONE_BASE[zone] + 3 * distance
               + 10 * rush * ZONE_RUSH[zone]                # zone x rush: a line can't fit it
               - 3 * (weekday >= 5)
               + 0.8 * np.maximum(weight - 10, 0)           # heavy parcels only, past 10 kg
               + 2 * (payment == 1))                        # cash: change at the door
    minutes = minutes * (1 + 0.01 * day / 30.4)             # drift
    minutes += rng.normal(0, 3, n) + (rng.random(n) < 0.1) * rng.exponential(15, n)

    # dirty rows, as a real export would have them
    bad = rng.permutation(n)
    n_neg, n_long = int(n * 0.005), int(n * 0.002)
    minutes[bad[:n_neg]] *= -1                              # swapped timestamps
    minutes[bad[n_neg:n_neg + n_long]] = 3 * 24 * 60 + rng.uniform(0, 600, n_long)  # never closed
    weight[rng.random(n) < 0.02] = np.nan
    zone_name = ZONES[zone].astype(object)
    zone_name[rng.random(n) < 0.01] = None

    cols = {"created_at": created_at, "distance_km": distance, "zone": zone_name,
            "hour": hour, "weekday": weekday, "weight_kg": weight,
            "payment": PAYMENTS[payment].astype(object), "minutes": minutes}
    return cols, n_neg + n_long


def take(cols, idx):
    return {k: v[idx] for k, v in cols.items()}


# ============================================================
# Part 2: explore and clean
# ============================================================

def zone_of(cols, key="zone"):
    """Zone (or payment) names, with every way an export marks "missing" (None, NaN, "") as "unknown"."""
    return np.where(missing(cols[key]), "unknown", cols[key]).astype(object)


def weight_of(cols):
    """Weight as floats, NaN where missing, even when a CSV gives it as text with ""."""
    w = cols["weight_kg"]
    return np.where(missing(w), np.nan, w).astype(float)


# no fill value makes sense for these: a row missing one is dropped
REQUIRED = ["created_at", "distance_km", "hour", "weekday", "minutes"]


def missing(values):
    """True where a value is absent: NaN in number columns; None, NaN or "" in text columns."""
    values = np.asarray(values)
    if values.dtype.kind in "OUS":   # object, or plain str/bytes arrays (np.array(["a"]), genfromtxt)
        return np.array([v is None or v in ("", b"") or (isinstance(v, float) and np.isnan(v))
                         for v in values], dtype=bool)
    return np.isnan(values.astype(float))


def explore(cols):
    m = cols["minutes"]
    print(f"rows {len(m)}  negative {(m <= 0).sum()}  over 6 h {(m > MAX_MINUTES).sum()}")
    print("missing  " + "  ".join(f"{k} {missing(v).sum()}" for k, v in cols.items()))


def clean(cols):
    """Drop impossible labels and rows missing a required column.
    Missing weight is filled later with the training median; missing zone and payment become "unknown"."""
    m = cols["minutes"]
    keep = (m > 0) & (m <= MAX_MINUTES)          # NaN minutes fail both, so they go too
    for k in REQUIRED:
        keep &= ~missing(cols[k])
    if not keep.any():
        raise ValueError(f"no rows left after cleaning: all {len(m)} had bad minutes or missing {REQUIRED}")
    return take(cols, keep)


# ============================================================
# Part 3: features
# ============================================================

def fit_stats(cols):
    """Everything encode needs, from the TRAINING rows only, so nothing leaks from test."""
    zone = zone_of(cols)
    w_med = np.nanmedian(weight_of(cols))
    num = numeric(cols, w_med)
    return {"zones": sorted(set(zone)), "payments": sorted(set(zone_of(cols, "payment"))),
            "weight_median": w_med, "mean": num.mean(axis=0),
            "std": np.where(num.std(axis=0) == 0, 1, num.std(axis=0))}  # constant column: no NaN


def numeric(cols, weight_median):
    w = weight_of(cols)
    angle = 2 * np.pi * cols["hour"] / 24       # sin/cos: 23:00 and 01:00 end up close
    return np.column_stack([cols["distance_km"], np.where(np.isnan(w), weight_median, w),
                            np.isnan(w), np.sin(angle), np.cos(angle)]).astype(float)


def one_hot(values, categories):
    """(n, len(categories)); a category never seen in training is all zeros."""
    return (np.asarray(values)[:, None] == np.asarray(categories)[None, :]).astype(float)


def encode(cols, stats, scale=True):
    num = numeric(cols, stats["weight_median"])
    if scale:
        num = (num - stats["mean"]) / stats["std"]
    zone = zone_of(cols)
    return np.hstack([num, one_hot(zone, stats["zones"]),
                      one_hot(zone_of(cols, "payment"), stats["payments"]),
                      one_hot(cols["weekday"], range(7))])


def raw_features(cols, stats):
    """For HistGradientBoosting's own categorical handling: codes from the TRAINING categories
    (missing is "unknown", its own code); a category unseen in training -> NaN, and weight NaN
    stays in: boosting routes NaN down its own branch."""
    def codes(values, names):
        index = {n: i for i, n in enumerate(names)}
        return np.array([index.get(v, np.nan) for v in values], dtype=float)
    return np.column_stack([cols["distance_km"], weight_of(cols), cols["hour"], cols["weekday"],
                            codes(zone_of(cols), stats["zones"]),
                            codes(zone_of(cols, "payment"), stats["payments"])])


# ============================================================
# Part 4: splits
# ============================================================

def random_split(n, seed=0):
    """60 / 20 / 20 index arrays, via apps.classify.split twice."""
    idx = np.arange(n)
    tr, _, rest, _ = split(idx, idx, test=0.4, seed=seed)
    va, _, te, _ = split(rest, rest, test=0.5, seed=seed)
    return tr, va, te


def time_split(cols):
    """Months 1-8 train, 9-10 validation, 11-12 test: the model only ever sees the past."""
    month = cols["created_at"] // 24 // 30.42
    return np.flatnonzero(month < 8), np.flatnonzero((month >= 8) & (month < 10)), np.flatnonzero(month >= 10)


# ============================================================
# Part 5: models
# ============================================================

def mae(y, p):
    return float(np.abs(y - p).mean())


def per_zone_median(train_cols, cols):
    """Median minutes of each zone in training; an unseen zone falls back to the overall median."""
    y, z_tr = train_cols["minutes"], zone_of(train_cols)
    overall = np.median(y)
    meds = {z: np.median(y[z_tr == z]) for z in set(z_tr)}
    return np.array([meds.get(z, overall) for z in zone_of(cols)])


GD_LR, GD_STEPS = 0.1, 2000


def run_all(cols, tr, va, te):
    """{model name: test MAE}, plus the from-scratch loss curve. Stats and fits use tr only."""
    c_tr, c_va, c_te = take(cols, tr), take(cols, va), take(cols, te)
    stats = fit_stats(c_tr)
    X_tr, X_va, X_te = (encode(c, stats) for c in (c_tr, c_va, c_te))
    y_tr, y_va, y_te = c_tr["minutes"], c_va["minutes"], c_te["minutes"]

    out = {"mean baseline": mae(y_te, y_tr.mean()),
           "median baseline": mae(y_te, np.median(y_tr)),
           "median per zone": mae(y_te, per_zone_median(c_tr, c_te))}

    w, b, losses = train(X_tr, y_tr, lr=GD_LR, steps=GD_STEPS)
    assert np.all(np.diff(losses) <= 1e-9), "lr 0.1 on scaled features must only go downhill"
    out["GD from scratch"] = mae(y_te, X_te @ w + b)
    out["LinearRegression"] = mae(y_te, LinearRegression().fit(X_tr, y_tr).predict(X_te))

    alpha = min([0.1, 1, 10, 100], key=lambda a: mae(y_va, Ridge(alpha=a).fit(X_tr, y_tr).predict(X_va)))
    out["ridge_alpha"] = alpha
    out["Ridge"] = mae(y_te, Ridge(alpha=alpha).fit(X_tr, y_tr).predict(X_te))

    # boosting settings chosen on validation too (0.1 is sklearn's default); test stays untouched
    fits = {lr: HistGradientBoostingRegressor(learning_rate=lr, random_state=0).fit(X_tr, y_tr)
            for lr in [0.05, 0.1, 0.2]}
    out["hgb_lr"] = min(fits, key=lambda lr: mae(y_va, fits[lr].predict(X_va)))
    p_hgb = fits[out["hgb_lr"]].predict(X_te)
    out["HistGradientBoosting"] = mae(y_te, p_hgb)
    out["bias"] = float((y_te - p_hgb).mean())   # + = too fast a promise: actual minutes above predicted
    hgb_cat = HistGradientBoostingRegressor(categorical_features=[4, 5], random_state=0)
    hgb_cat.fit(raw_features(c_tr, stats), y_tr)
    out["HGB, native categories"] = mae(y_te, hgb_cat.predict(raw_features(c_te, stats)))
    return out, losses


# ============================================================
# Part 6: break it
# ============================================================

def break_it(cols, tr, te):
    c_tr, c_te = take(cols, tr), take(cols, te)
    stats = fit_stats(c_tr)
    X, y = encode(c_tr, stats), c_tr["minutes"]
    X_raw = encode(c_tr, stats, scale=False)
    # gradient descent is stable only for lr < 2 / (largest curvature of the loss). Raw kg and km
    # make that curvature ~25x bigger than standardised columns, so raw data needs a ~10x smaller lr,
    # and the flat directions (one-hots) then crawl
    with np.errstate(over="ignore", invalid="ignore"):          # these two overflow on purpose
        _, _, big_lr = train(X, y, lr=GD_LR * 10, steps=200)
        _, _, unscaled_same_lr = train(X_raw, y, lr=GD_LR, steps=200)
    _, _, scaled = train(X, y, lr=GD_LR, steps=200)
    _, _, unscaled = train(X_raw, y, lr=GD_LR / 10, steps=200)   # the largest lr raw data survives
    best = float(((LinearRegression().fit(X, y).predict(X) - y) ** 2).mean())  # lowest MSE possible

    def gap(rows):
        """Test MAE minus train MAE for boosting trained on `rows` training rows."""
        c = take(c_tr, np.arange(rows))
        s = fit_stats(c)
        m = HistGradientBoostingRegressor(random_state=0).fit(encode(c, s), c["minutes"])
        return (mae(c_te["minutes"], m.predict(encode(c_te, s)))
                - mae(c["minutes"], m.predict(encode(c, s))))

    return {"big_lr": big_lr, "unscaled_same_lr": unscaled_same_lr, "scaled": scaled,
            "unscaled": unscaled, "best": best, "gap_500": gap(500), "gap_full": gap(len(tr))}


# ============================================================
# Demo and checks
# ============================================================

# ============================================================
# Part 7: the model the API serves (/delivery/v2)
# ============================================================

MODEL = Path(__file__).with_name("delivery_v2_model.pkl")
SERVE_LR = 0.1   # what validation chose on the time split, the one that runs like production


def fit_final(cols):
    """Boosting on ALL cleaned rows, with stats from those rows. The splits above were for choosing
    and measuring; serving should see the newest months too (the time split's drift)."""
    stats = fit_stats(cols)
    model = HistGradientBoostingRegressor(learning_rate=SERVE_LR, random_state=0)
    return model.fit(encode(cols, stats), cols["minutes"]), stats


def save(model, stats, path=MODEL):
    # pickle runs code when loaded: only ever load the file this function wrote, never an upload
    with open(path, "wb") as f:
        pickle.dump({"model": model, "stats": stats}, f)


def load(path=MODEL):
    """{"model", "stats"}. Train once with `python3 -m apps.delivery_v2`, then serve from this file."""
    with open(path, "rb") as f:
        return pickle.load(f)


def predict_minutes(bundle, cols):
    """Dict of columns (distance_km, zone, hour, weekday, weight_kg, payment) -> (n,) minutes.
    The API and the asserts both go through here, so serving encodes exactly like training."""
    return bundle["model"].predict(encode(cols, bundle["stats"]))


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    raw, n_bad = simulate(30_000, rng)

    print("--- explore ---")
    explore(raw)
    cols = clean(raw)
    assert len(raw["minutes"]) - len(cols["minutes"]) == n_bad   # dropped exactly what was injected
    assert (cols["minutes"] > 0).all() and not any(missing(cols[k]).any() for k in REQUIRED)
    broken = take(raw, np.arange(4))
    broken["distance_km"] = np.array([np.nan, 3.0, 3.0, 3.0])
    broken["minutes"] = np.array([30.0, np.nan, 30.0, 30.0])
    assert len(clean(broken)["minutes"]) == 2                    # no distance, no label: both dropped
    assert list(missing(np.array(["centre", ""]))) == [False, True]  # plain str array, as a CSV gives
    try:
        clean(take(broken, [0, 1]))
        raise AssertionError("an empty result must fail loudly")
    except ValueError:
        pass

    # one-hot groups: each row sums to 1, an unseen category to 0
    assert np.array_equal(one_hot(["a", "b", "z"], ["a", "b"]).sum(axis=1), [1, 1, 0])
    # what a real export can send: missing zone as NaN or "", unseen categories, no missing weights
    odd = take(cols, np.arange(4))
    odd["zone"] = np.array([np.nan, "", "moon", "centre"], dtype=object)
    odd["payment"] = np.array(["card", "crypto", "cash", "wallet"], dtype=object)
    assert list(zone_of(odd)) == ["unknown", "unknown", "moon", "centre"]
    # missing payment and text-typed weight, as a CSV gives them, encode without crashing or NaN
    csv_like = take(cols, np.arange(200))
    csv_like["payment"] = csv_like["payment"].copy(); csv_like["payment"][0] = None
    csv_like["weight_kg"] = csv_like["weight_kg"].astype(object); csv_like["weight_kg"][1] = ""
    assert not np.isnan(encode(csv_like, fit_stats(csv_like))).any()
    raw_odd, odd_stats = raw_features(odd, fit_stats(cols)), fit_stats(cols)
    unknown = odd_stats["zones"].index("unknown")
    assert list(raw_odd[:2, 4]) == [unknown, unknown] and np.isnan(raw_odd[2, 4])   # "moon": unseen
    assert np.isnan(raw_odd[1, 5]) and not np.isnan(raw_odd[[0, 2, 3], 5]).any()      # "crypto": unseen
    full_weight = take(cols, np.flatnonzero(~np.isnan(cols["weight_kg"]))[:500])
    assert not np.isnan(encode(full_weight, fit_stats(full_weight))).any()

    stats = fit_stats(cols)
    X = encode(cols, stats)
    assert not np.isnan(X).any()
    # each one-hot group (zone, payment, weekday) sums to 1 per row; unseen categories to 0
    nz, n_pay = len(stats["zones"]), len(stats["payments"])
    groups = [slice(5, 5 + nz), slice(5 + nz, 5 + nz + n_pay), slice(5 + nz + n_pay, 5 + nz + n_pay + 7)]
    assert X.shape[1] == groups[-1].stop
    for g in groups:
        assert np.allclose(X[:, g].sum(axis=1), 1)
    X_odd = encode(odd, stats)   # zones: NaN, "", "moon", centre; payments: card, crypto, cash, wallet
    assert list(X_odd[:, groups[0]].sum(axis=1)) == [1, 1, 0, 1]   # NaN and "" are "unknown", a training category
    assert list(X_odd[:, groups[1]].sum(axis=1)) == [1, 0, 1, 1]
    # train-only stats: training columns standardise to mean 0, std 1 (weights filled with the median)
    assert np.allclose(X[:, :5].mean(axis=0), 0) and np.allclose(X[:, :5].std(axis=0), 1)
    # hour as sin/cos: 23:00 sits next to 01:00, not 22 hours away
    late, early, noon = (encode({**odd, "hour": np.full(4, h)}, stats)[0, 3:5] for h in (23, 1, 12))
    assert np.linalg.norm(late - early) < np.linalg.norm(late - noon) / 3

    # splits: disjoint, cover every row; random is 60/20/20, time keeps the future out of training
    n = len(cols["minutes"])
    splits = {"random": random_split(n), "time": time_split(cols)}
    for tr, va, te in splits.values():
        assert len(np.unique(np.concatenate([tr, va, te]))) == len(tr) + len(va) + len(te) == n
    assert np.allclose([len(i) / n for i in splits["random"]], [0.6, 0.2, 0.2], atol=1e-3)
    t_tr, t_va, t_te = (cols["created_at"][i] for i in splits["time"])
    assert t_tr.max() < t_va.min() and t_va.max() < t_te.min()

    results = {}
    for name, (tr, va, te) in splits.items():
        results[name], curve = run_all(cols, tr, va, te)
        if name == "random":
            gd_curve = curve

    # one table, same rows for both splits; settings chosen on validation shown as random / time
    SETTINGS = {"Ridge": "ridge_alpha", "HistGradientBoosting": "hgb_lr"}
    rows = [m for m in results["random"] if m not in ("bias", *SETTINGS.values())]
    assert rows == [m for m in results["time"] if m not in ("bias", *SETTINGS.values())]
    print("--- test MAE, minutes ---")
    print(f"{'model':<38} {'MAE random':>10} {'MAE time':>10}")
    for model in rows:
        label = model
        if model in SETTINGS:
            name = "alpha" if model == "Ridge" else "lr"
            r_set, t_set = (results[sp][SETTINGS[model]] for sp in ("random", "time"))
            label += f" ({name}={r_set}" + ("" if r_set == t_set else f" / {t_set}") + ")"
        print(f"{label:<38} {results['random'][model]:>10.2f} {results['time'][model]:>10.2f}")

    for split_name, res in results.items():
        hgb = res["HistGradientBoosting"]
        assert hgb < 0.7 * res["median per zone"], split_name          # clearly beats the baseline
        assert hgb < res["LinearRegression"], split_name              # zone x rush needs trees
        assert abs(res["GD from scratch"] / res["LinearRegression"] - 1) < 0.02, split_name
    # baselines: a zone missing from training falls back to the overall training median
    no_airport = take(cols, np.flatnonzero(zone_of(cols) != "airport"))
    probe = take(cols, [0])
    probe["zone"] = np.array(["airport"], dtype=object)
    assert per_zone_median(no_airport, probe)[0] == np.median(no_airport["minutes"])
    probe["zone"] = np.array(["centre"], dtype=object)
    assert per_zone_median(no_airport, probe)[0] == np.median(no_airport["minutes"][zone_of(no_airport) == "centre"])
    # MAE on training: the median is the best constant, the mean is not
    y_all = cols["minutes"]
    assert mae(y_all, np.median(y_all)) < mae(y_all, y_all.mean())
    for split_name, res in results.items():
        assert res["median per zone"] < res["median baseline"], split_name   # zone carries signal
    # MAE's best constant is the median, but only when test looks like train: drift breaks it
    assert results["random"]["median baseline"] < results["random"]["mean baseline"]
    # drift: newest months are slower than anything in training, so the time split under-predicts.
    # MAE barely moves (the skewed delays put the MSE fit above the median, the shift lands nearer it):
    # the bias is what shows it
    print(f"boosting bias (actual - predicted): random {results['random']['bias']:+.2f}, "
          f"time {results['time']['bias']:+.2f}")
    assert abs(results["random"]["bias"]) < 0.5 and results["time"]["bias"] > 1.5

    print("--- break it ---")
    b = break_it(cols, *random_split(len(cols["minutes"]))[::2])
    print(f"lr x10: loss {b['big_lr'][0]:.0f} -> {b['big_lr'][-1]:.3g}")
    print(f"no scaling, lr {GD_LR}: loss {b['unscaled_same_lr'][0]:.0f} -> {b['unscaled_same_lr'][-1]:.3g}")
    print(f"200 steps, MSE above the best possible {b['best']:.1f}: "
          f"scaled lr {GD_LR} {b['scaled'][-1] - b['best']:.2f}, "
          f"unscaled lr {GD_LR / 10} {b['unscaled'][-1] - b['best']:.2f}")
    print(f"boosting test - train MAE: 500 rows {b['gap_500']:.2f}, full {b['gap_full']:.2f}")
    assert not np.isfinite(b["big_lr"][-1]) or b["big_lr"][-1] > b["big_lr"][0]
    assert not np.isfinite(b["unscaled_same_lr"][-1])
    assert b["unscaled"][-1] - b["best"] > 10 * (b["scaled"][-1] - b["best"])
    assert b["gap_500"] > 3 * b["gap_full"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    ax1.hist(cols["minutes"], bins=80, color="lightgray")
    ax1.set(title="Minutes, cleaned", xlabel="minutes", ylabel="orders")
    for curve, label in [(gd_curve, f"lr {GD_LR}"), (b["unscaled"], f"lr {GD_LR / 10}, unscaled"),
                         (b["big_lr"], f"lr {GD_LR * 10} (diverges)")]:
        ax2.plot(curve, label=label)
    ax2.set(title="Gradient descent loss (train MSE)", xlabel="step", ylabel="MSE",
            yscale="log", ylim=(10, 1e5), xlim=(0, 300))
    ax2.legend()
    fig.tight_layout()
    out = Path(__file__).parents[1] / "assests" / "delivery_v2.png"
    fig.savefig(out, dpi=120)
    print(f"saved {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")

    # the served model: trained on every month, saved, and loads back to the same answers
    final, final_stats = fit_final(cols)
    save(final, final_stats)
    sample = take(cols, np.arange(100))
    assert np.array_equal(predict_minutes(load(), sample), final.predict(encode(sample, final_stats)))
    print(f"saved {MODEL.name}")
    print("ok")
