import random

from utils.distributions import mean, std


# ============================================================
# Part 1: z-score against a trailing window
# ============================================================

def zscores(xs, window):
    """z_i = (x_i - mean) / std, where mean and std come from the `window`
    values before x_i. x_i is left out so a spike can't widen its own std.
    The first `window` points have no history, so their z is 0."""
    zs = [0.0] * len(xs)
    for i in range(window, len(xs)):
        past = xs[i - window:i]
        mu, sigma = mean(past), std(past)
        if sigma == 0:
            # flat history: any change at all is infinitely unusual
            zs[i] = 0.0 if xs[i] == mu else float("inf")
        else:
            zs[i] = (xs[i] - mu) / sigma
    return zs


def flag(xs, window=50, k=3):
    """Indices where |z| > k."""
    # ponytail: a flagged spike stays in later windows and widens their std,
    # so a second spike right after is harder to catch. Skip flagged points
    # from the window (or use median/MAD) if spikes come in bursts.
    return [i for i, z in enumerate(zscores(xs, window)) if abs(z) > k]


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

if __name__ == "__main__":
    random.seed(0)

    # flat history: no change is fine, any change is flagged
    assert zscores([5] * 5, window=3) == [0, 0, 0, 0, 0]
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

    print("ok")
