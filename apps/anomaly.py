import random
import time

import numpy as np

from utils.distributions import mean, std


# ============================================================
# Part 1: z-score against a trailing window
# ============================================================

def zscores(xs, window):
    """z_i = (x_i - mean) / std, where mean and std come from the `window`
    values before x_i. x_i is left out so a spike can't widen its own std.
    The first `window` points have no history, so their z is 0.

    O(n) with rolling sums: sum over x[i-w:i] = c[i] - c[i-w], where c is the
    cumulative sum. var = mean(x^2) - mean(x)^2."""
    x = np.asarray(xs, dtype=float)
    if not np.isfinite(x).all():
        # NaN makes every z NaN, and NaN > k is False: nothing flagged, silently
        raise ValueError("values must be finite numbers")
    z = np.zeros(len(x))
    if len(x):
        # scale into [-1, 1] by a power of 2 (exact, no rounding). Values past
        # ~1e154 overflow to inf when squared below, and a spike goes unseen.
        # z is the same at any scale.
        _, e = np.frexp(np.abs(x).max())
        x = np.ldexp(x, -e)
    spread = np.ptp(x) if len(x) else 0.0
    if len(x) <= window or spread == 0:
        return z

    # centre first: mean(x^2) - mean(x)^2 loses all precision when values are
    # big and close together (e.g. 1e9 +- 1). Centred, both terms stay small.
    x = x - x.mean()
    c1 = np.concatenate(([0.0], np.cumsum(x)))
    c2 = np.concatenate(([0.0], np.cumsum(x * x)))
    mu = (c1[window:-1] - c1[:-window - 1]) / window
    var = np.maximum((c2[window:-1] - c2[:-window - 1]) / window - mu * mu, 0)
    sigma = np.sqrt(var)
    cur = x[window:]

    # flat history: float rounding leaves sigma tiny, not exactly 0. "Flat"
    # means sigma is within the rounding error of the running sums at this
    # point: about eps * c2[i] per subtraction, growing like sqrt(i) over the
    # cumsum, x16 margin. Not a share of the global range: one huge glitch
    # would make every quiet window "flat" and hide real spikes everywhere.
    # ponytail: a huge value stays in c2 forever, so later windows can only
    # resolve stds above ~1e-7 x that value. Checked: correct up to a glitch
    # 1e6 x the noise, wrong past ~1e7. Restart the sums every `window`
    # points (and centre per block) if data has glitches that big.
    eps = np.finfo(float).eps
    var_tol = 16 * eps * np.sqrt(np.arange(window, len(x))) * c2[window:-1] / window
    tol = np.sqrt(var_tol)
    flat = sigma <= tol
    diff = cur - mu
    z[window:] = np.where(
        flat,
        np.where(np.abs(diff) <= tol, 0.0, np.copysign(np.inf, diff)),
        diff / np.where(flat, 1.0, sigma),
    )
    return z


def zscores_loop(xs, window):
    """Slow O(n * window) version, kept as the reference zscores is checked against."""
    zs = [0.0] * len(xs)
    for i in range(window, len(xs)):
        past = xs[i - window:i]
        mu, sigma = mean(past), std(past)
        if sigma == 0:
            zs[i] = 0.0 if xs[i] == mu else float("inf")
        else:
            zs[i] = (xs[i] - mu) / sigma
    return zs


def flag(xs, window=50, k=3):
    """Indices where |z| > k."""
    # ponytail: a flagged spike stays in later windows and widens their std,
    # so a second spike right after is harder to catch. Skip flagged points
    # from the window (or use median/MAD) if spikes come in bursts.
    return np.flatnonzero(np.abs(zscores(xs, window)) > k).tolist()


# ============================================================
# Part 2: fake latency data with spikes injected
# ============================================================

def simulate_latency(n, spikes, mu=100, sigma=10, jump=80):
    """Milliseconds per request: normal(mu, sigma) noise, plus `jump` ms
    added at each index in `spikes`."""
    xs = [random.gauss(mu, sigma) for _ in range(n)]
    for i in spikes:
        xs[i] += jump
    return xs


# ============================================================
# Demo and checks
# ============================================================

def raises(err, fn, *args):
    try:
        fn(*args)
    except err:
        return True
    return False


if __name__ == "__main__":
    random.seed(0)

    # flat history: no change is fine, any change is flagged
    assert zscores([5] * 5, window=3).tolist() == [0, 0, 0, 0, 0]
    assert flag([5, 5, 5, 6], window=3) == [3]

    n, window = 2000, 50
    spikes = list(range(100, n, 190))  # 10 spikes, each 8 sigma high
    xs = simulate_latency(n, spikes)
    flagged = flag(xs, window)

    caught = [i for i in flagged if i in spikes]
    false_alarms = [i for i in flagged if i not in spikes]
    false_rate = len(false_alarms) / (n - window - len(spikes))

    print(f"spikes injected: {len(spikes)}, caught: {len(caught)}")
    print(f"false alarms: {len(false_alarms)} ({false_rate:.2%}), "
          f"normal noise expects about 0.27% beyond 3 sigma")

    assert caught == spikes, "every spike must be flagged"
    assert false_rate < 0.01, "normal noise must rarely be flagged"

    # one giant glitch must not hide normal spikes elsewhere (it did when
    # "flat" was a share of the whole series' range)
    quiet = [20 + random.gauss(0, 0.01) for _ in range(1000)]
    quiet[300] += 0.5
    quiet[900] = 1e4
    assert 300 in flag(quiet) and 900 in flag(quiet)
    assert raises(ValueError, flag, [1, 2, float("nan"), 4], 2)

    # huge values: squares would overflow without scaling, the spike must still show
    assert flag([1e200] * 60 + [1.5e200], window=50) == [60]
    assert flag([1.7e308] * 10 + [-1.7e308], window=5) == [10]

    # fast version matches the loop, also with a big offset (precision trap)
    for offset in (0, 1e9):
        ys = [y + offset for y in xs[:500]]
        assert np.allclose(zscores(ys, window), zscores_loop(ys, window), rtol=1e-6, atol=1e-6)
        assert flag(ys, window) == [i for i, z in enumerate(zscores_loop(ys, window)) if abs(z) > 3]

    big = [random.gauss(100, 10) for _ in range(1_000_000)]
    t = time.perf_counter(); flag(big, 1000); fast = time.perf_counter() - t
    t = time.perf_counter(); zscores_loop(big[:20_000], 1000); slow = time.perf_counter() - t
    print(f"1,000,000 values, window 1000: {fast:.3f}s "
          f"(loop: {slow:.2f}s for only 20,000 values)")

    print("ok")
