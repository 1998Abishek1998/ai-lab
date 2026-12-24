# Anomaly detection

Step 3 of [plan.md](../plan.md). Code: [apps/anomaly.py](../apps/anomaly.py). Run from the repo root: `python3 -m apps.anomaly`, which prints `ok` when every assert passes.

## Goal

Flag values far from normal. Done when injected spikes get flagged and normal noise doesn't.

## How it works

| Function | What it does |
|---|---|
| `zscores(xs, window)` | `z_i = (x_i - mean) / std`, using the `window` values before `x_i`. O(n) with numpy rolling sums |
| `zscores_loop(xs, window)` | The original O(n·window) loop, kept as the reference `zscores` is checked against |
| `flag(xs, window=50, k=3)` | Indices where `\|z\| > k` |
| `simulate_latency(n, spikes)` | `normal(100, 10)` ms per request, plus 80 ms at each spike index |

Reuses `mean` and `std` from `utils/distributions.py`.

## Decisions

- **Trailing window that leaves out the current point.** If the spike were in its own window, it would widen the std and hide itself.
- **First `window` points get z = 0.** They have no history to compare against.
- **Flat history (std = 0):** the same value gives z = 0, and any change gives z = inf.
- **Latency data, not delivery times.** Delivery times have a real right tail (about 10% delayed trips), so z > 3 would flag genuine delays. Normal noise keeps the check clean.

## Results (seed 0, n = 2000, window = 50)

- 10/10 spikes caught (each about 8σ).
- 9 false alarms (0.46%), against the textbook 0.27% beyond 3σ.

## Speed

Rolling sums: the sum over `x[i-w:i]` is `c[i] - c[i-w]`, where `c = cumsum(x)`. Same for `x²`, then `var = mean(x²) - mean(x)²`. One pass, so the window size doesn't change the cost.

- 1,000,000 values, window 1000: **0.11s**. The loop took 2.4s for only 20,000 values, so about 1000× faster.
- Through the API: 1M values in about 1.1s. JSON parsing is now the bottleneck, not the maths.
- Two traps:
  - `mean(x²) - mean(x)²` loses precision when values are big and close together (`1e9 ± 1`). The fix is to subtract the overall mean first. The check covers this with a `1e9` offset.
  - Floats never give `std == 0` exactly, so "flat" means std within the rounding error of the running sums at that point. It used to be "below 0.01% of the data's range", but then one huge glitch (1e4 in a 20 ± 0.01 series) made every quiet window look flat, and a 50σ spike elsewhere went unflagged. Now correct up to a glitch 1,000,000× the noise; past ~1e7× the glitch's square swamps the running sums (fix: restart the sums in chunks).

## Learned

- **The false-alarm rate is above 0.27%** because the std comes from only 50 points, so it's noisy. A z-score built on an estimated std has heavier tails than a normal (that's the t-distribution). A bigger window gets closer to 0.27% but reacts more slowly.
- **A spike pollutes later windows.** For the next 50 points the std is wider, so a second spike close behind is harder to catch.

## Status

Done: the basic z-score detector passes its checks.

## Next (optional)

- Run it on `simulate_delivery_times` and see how many real delays get flagged. Skewed data breaks the 3σ assumption.
- Use a robust version, median and MAD, which a single spike can't pull.
- Leave flagged points out of the window, to catch burst spikes.
- If JSON gets too slow for huge inputs, accept a CSV or binary upload instead of a JSON list.
- Plot the series with flagged points marked, saved to `assests/`.
