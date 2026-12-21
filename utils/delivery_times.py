import numpy as np

from utils.distributions import mean, variance
from utils.gradients import train


# ============================================================
# Part 1: skewed data, a typical trip plus occasional delays
# ============================================================

def simulate_delivery_times(n, rng):
    """Minutes per delivery: normal(30, 5), plus an exponential delay
    (20 min on average) on about 10% of trips.
    True mean = 30 + 0.1 * 20 = 32. Delays only add time, so the tail is on the right."""
    typical = rng.normal(30, 5, n)
    delayed = rng.random(n) < 0.1
    return typical + delayed * rng.exponential(20, n)


# ============================================================
# Part 2: averages settle down as n grows
# ============================================================

def running_mean(xs):
    """Element i is the mean of the first i + 1 values."""
    return np.cumsum(xs) / np.arange(1, len(xs) + 1)


# ============================================================
# Part 3: which constant guess has the lowest loss?
# ============================================================

def constant_guess_losses(xs, guesses):
    """(MSE, MAE) for every guess. errors[i, j] = xs[i] - guesses[j]."""
    errors = xs[:, None] - guesses          # (n, 1) - (g,) -> (n, g)
    return (errors ** 2).mean(axis=0), np.abs(errors).mean(axis=0)


# ============================================================
# Demo + checks
# ============================================================

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")                   # save to file, no window
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    times = simulate_delivery_times(10_000, rng)

    # --- summary: our own mean and variance, checked against numpy ---
    mu = mean(times.tolist())
    var = variance(times.tolist(), sample=True)   # s^2, divides by n - 1
    s = var ** 0.5
    median, p90 = np.median(times), np.percentile(times, 90)
    print("--- summary (minutes) ---")
    print(f"mean {mu:.2f}  median {median:.2f}  variance {var:.2f}  std {s:.2f}  p90 {p90:.2f}")
    assert np.isclose(mu, times.mean()) and np.isclose(var, times.var(ddof=1))
    assert median < mu < p90                # late trips pull the mean above the median

    # --- running mean: should approach the true mean, 32 ---
    running = running_mean(times)
    print("--- running mean (true mean 32) ---")
    for n in [10, 100, 1_000, 10_000]:
        print(f"n {n:>6}: {running[n - 1]:.2f}")
    assert np.isclose(running[-1], mu) and abs(running[-1] - 32) < 0.5

    # --- try every guess from 20 to 50 in steps of 0.05 ---
    guesses = np.arange(20, 50, 0.05)
    mse, mae = constant_guess_losses(times, guesses)
    best_mse, best_mae = guesses[mse.argmin()], guesses[mae.argmin()]
    print("--- best constant guess ---")
    print(f"MSE: {best_mse:.2f} (mean {mu:.2f})   MAE: {best_mae:.2f} (median {median:.2f})")
    assert abs(best_mse - mu) < 0.05 and abs(best_mae - median) < 0.05

    # --- training: time = w * distance + b, raw vs standardised distance ---
    dist = rng.uniform(1, 20, 200)
    y = 3 * dist + 10 + rng.normal(0, 2, 200)
    w_ls, b_ls = np.polyfit(dist, y, 1)     # exact least-squares answer

    def fit_raw(steps):
        w, b, _ = train(dist[:, None], y, lr=0.005, steps=steps)
        return w[0], b

    d_mu, d_sd = dist.mean(), dist.std()
    wz, bz, _ = train(((dist - d_mu) / d_sd)[:, None], y, lr=0.1, steps=100)
    scaled = wz[0] / d_sd, bz - wz[0] * d_mu / d_sd   # back to minutes per km
    raw_100, raw_5000 = fit_raw(100), fit_raw(5000)

    print("--- training ---")
    for name, (w, b) in {"least squares": (w_ls, b_ls), "raw, 5000 steps": raw_5000,
                         "raw, 100 steps": raw_100, "standardised, 100": scaled}.items():
        print(f"{name:<18} w {w:.4f}  b {b:.4f}")
    assert np.allclose(scaled, (w_ls, b_ls), atol=1e-3)
    assert np.allclose(raw_5000, (w_ls, b_ls), atol=1e-2)
    assert abs(raw_100[1] - b_ls) > 1       # raw b is still far off after 100 steps

    # --- plots ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 4.5))

    ax1.hist(times, bins=80, density=True, color="lightgray")
    grid = np.linspace(times.min(), times.max(), 400)
    ax1.plot(grid, np.exp(-((grid - mu) / s) ** 2 / 2) / (s * np.sqrt(2 * np.pi)),
             color="black", label="normal, same mean and std")
    for name, value, color in [("median", median, "tab:green"), ("mean", mu, "tab:blue"),
                               ("p90", p90, "tab:red")]:
        ax1.axvline(value, color=color, ls="--", label=f"{name} {value:.1f}")
    ax1.axvspan(mu - s, mu + s, color="tab:blue", alpha=0.1, label=f"mean ± std ({s:.1f})")
    ax1.set(title="Delivery times", xlabel="minutes", ylabel="density", xlim=(times.min(), 100))
    ax1.legend()

    ax2.plot(np.arange(1, len(times) + 1), running)
    ax2.axhline(32, color="gray", ls="--", label="true mean 32")
    ax2.set(title="Running mean", xlabel="n (log scale)", ylabel="minutes", xscale="log")
    ax2.legend()

    ax3.plot(guesses, mse, color="tab:blue", label=f"MSE, lowest at {best_mse:.1f}")
    ax3.axvline(best_mse, color="tab:blue", ls="--")
    ax3.set(title="Loss of a constant guess", xlabel="guess (minutes)", ylabel="MSE")
    right = ax3.twinx()                     # MAE is in minutes, MSE in minutes^2
    right.plot(guesses, mae, color="tab:green", label=f"MAE, lowest at {best_mae:.1f}")
    right.axvline(best_mae, color="tab:green", ls="--")
    right.set_ylabel("MAE")
    ax3.legend(handles=ax3.get_lines()[:1] + right.get_lines()[:1], loc="upper center")

    fig.tight_layout()
    fig.savefig("delivery_times.png", dpi=120)
    print("saved delivery_times.png")
    print("ok")
