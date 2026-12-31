# Delivery time v2: six features, baselines, library models

Built. Code: [apps/delivery_v2.py](../apps/delivery_v2.py). Run from the repo root: `python3 -m apps.delivery_v2`, which prints `ok` when every assert passes.
Served as `/delivery/v2` (see [theories/api.md](../theories/api.md#post-deliveryv2)). `/delivery` keeps serving the 3-feature net from `apps/train.py`, so its clients and tests don't change.

## Goal

Predict minutes from pickup to delivery from distance, zone, hour, weekday, parcel weight and payment type.

Done when:
- [x] The best model clearly beats the baseline MAE on the test set (assert: under 0.7× the per-zone median baseline).
- [x] The loss curve is plotted (`assests/delivery_v2.png`, next to the minutes histogram), with lr ×1, ×10 and unscaled on the same axes, and the effect of the learning rate explained below.
- [x] Everything re-run with a time-based split (train on older months, test on the newest), and the difference explained below.

## Reuse, don't rewrite

| Need | Already in | Note |
|---|---|---|
| Linear regression with gradient descent on MSE | `utils/gradients.train(X, y, lr, steps)` | Same as the task's `train_linear`: returns `w, b, losses` |
| Random split | `apps/classify.split(X, y, test, seed)` | Shuffles, then cuts |
| Mean vs median as the best constant guess | `utils/delivery_times.py` | Explains why the MAE baseline is the median |
| Raw vs standardised convergence | `utils/delivery_times.py` | Same lesson as the "skip scaling" break-it run, with 1 feature |
| HistGradientBoostingRegressor, Ridge, LinearRegression | scikit-learn, already in `requirements.txt` | No new dependency |

New code: data simulation, cleaning, one-hot encoding, baselines, the results table, the break-it runs, the time split.

## Steps

### 1. Data (`simulate(n, rng)`)

No Postgres or ClickHouse access yet, so 30,000 synthetic orders with realistic noise. Columns:

| Column | Values | Effect on minutes |
|---|---|---|
| `created_at` | random times over 12 months | none directly; used for the time split |
| `distance_km` | 0.5..15, right-skewed | 3 min per km |
| `zone` | 6 zones, uneven shares | own base time per zone (city centre slow, suburbs fast) |
| `hour` | from `created_at` | rush-hour bumps at 8:30 and 17:30 |
| `weekday` | from `created_at` | weekends a few minutes faster |
| `weight_kg` | 0.1..30, log-normal | heavy parcels add handling time, past 10 kg only |
| `payment` | card / cash / wallet | cash adds ~2 min at the door |
| `minutes` (label) | | sum of the above, times a zone × rush interaction, plus noise and ~10% exponential delays |

Built-in drift: minutes creep up ~1% per month (more orders, same couriers). A random split hides this and the time split shows it.

Dirty rows, so step 2 has something to find: ~0.5% negative durations (swapped timestamps), ~0.2% 3-day outliers (orders never closed), ~2% missing `weight_kg`, ~1% missing `zone`.

Not written to CSV: columns stay a dict of numpy arrays. A real export loads into the same dict (same column names) and everything after `simulate` runs unchanged.

### 2. Explore and clean (`clean(df)`)

- Print counts: rows, negatives, over 6 hours, missing per column. Histogram of cleaned minutes goes in the same PNG as the loss curves.
- Drop: minutes ≤ 0, minutes > 6 h (that's data errors, not slow deliveries).
- Drop: rows missing `created_at`, distance, hour, weekday or minutes. No fill value makes sense for these. The synthetic data has none; a real export might.
- "Missing" means NaN in number columns, and `None`, NaN or `""` in text columns (`missing()`), so a CSV export is read the same way.
- Missing weight: fill with the **training** median, and add a `weight_missing` 0/1 column.
- Missing zone: its own category, `"unknown"`.
- Asserts: no negatives or NaN left, and the dropped count matches the number injected.

### 3. Features (`encode(df, stats)`)

- One-hot for `zone`, `payment`, `weekday` (7 columns, since weekday isn't a quantity). Categories are fixed from the training set, and a category never seen in training encodes as all zeros.
- `hour`: as `sin`/`cos` of 2π·hour/24, so 23:00 and 01:00 end up close together.
- Standardise the numeric columns with the **training** mean and std (`stats`), and apply the same values to validation and test.
- Assert: each one-hot group sums to 1 per row (0 for unseen categories).

### 4. Splits

- Random: 60 / 20 / 20 train / validation / test, via `split` called twice.
- Time-based: sort by `created_at`. Months 1–8 train, 9–10 validation, 11–12 test.
- Validation picks Ridge `alpha` and the boosting settings. Test is touched once per model, at the end.

### 5. Baselines

- Always predict the training **mean**. Then the training **median** (lower MAE, as `utils/delivery_times.py` shows).
- Median **per zone** from training. A zone missing from training falls back to the overall median.

### 6. From scratch

- `utils/gradients.train` on the standardised one-hot features, lr 0.1, keep `losses`.
- Assert: test MAE within 2% of sklearn `LinearRegression` (same model, so it should land on the same answer).

### 7. With the library

`LinearRegression`, `Ridge` (alpha from `[0.1, 1, 10, 100]`, chosen on validation), and `HistGradientBoostingRegressor` (`learning_rate` from `[0.05, 0.1, 0.2]` chosen on validation: 0.05 random, 0.1 time; plus `categorical_features` on the raw columns as a second run).

### 8. Results table

One table printed, the same rows for both splits:

```
model                      MAE random   MAE time
mean baseline
median baseline
median per zone
GD from scratch
LinearRegression
Ridge (alpha=?)
HistGradientBoosting
```

Assert: boosting under 0.7× the per-zone baseline and below LinearRegression on both splits (zone × rush needs trees).

### 9. Break it

| Run | Expected | Assert |
|---|---|---|
| lr × 10 | loss climbs or oscillates, then NaN/inf | final loss > first loss, or not finite |
| No feature scaling | at lr 0.1 it diverges; at lr 0.01 (the most it survives) it crawls | same lr: not finite. 200 steps: gap to the best MSE > 10× the scaled run's |
| 500 training rows | train MAE ≪ test MAE for boosting (overfit) | gap at 500 rows > 3× gap at full size |

Plot: loss curves for lr ×1, ×10 and unscaled on one log-scale axis.

## Decisions

- **Synthetic first, same columns as a real export.** The pipeline shouldn't care where the CSV came from.
- **Every statistic comes from training only** (fill values, means, stds, categories, per-zone medians). Otherwise the test set leaks into the model.
- **MAE, not RMSE, as the headline.** It's in minutes and it's what a customer feels; the 10% long delays would dominate RMSE.
- **Served as `/delivery/v2`.** The results table says it's worth it (4.15 vs 10.36 min). For serving, `fit_final` trains boosting on **all 12 months** with `learning_rate=0.1`: the study's splits were for choosing and measuring, and serving should see the newest data, since the time split showed a 2.28 min under-prediction on the newest months. lr 0.1 is what validation chose on the time split. Saved with its training stats via `pickle` to `apps/delivery_v2_model.pkl`; API and asserts share `predict_minutes`. Drift keeps going, so retrain monthly.
- **pandas?** Not in `requirements.txt` (it may be on your machine anyway; nothing imports it). A dict of numpy columns plus boolean masks covers the cleaning and the per-zone grouping. Add pandas only if the cleaning step gets painful.

## Results (seed 0, 30,000 orders, 29,790 after cleaning)

Cleaning dropped exactly the 210 injected bad rows (150 negative, 60 over 6 h). 587 missing weights and 301 missing zones were filled, not dropped.

```
model                                  MAE random   MAE time
mean baseline                               11.38      11.77
median baseline                             11.28      11.90
median per zone                             10.36      10.99
GD from scratch                              5.48       5.51
LinearRegression                             5.48       5.51
Ridge (alpha=10 / 0.1)                       5.48       5.51
HistGradientBoosting (lr=0.05 / 0.1)         4.15       4.16
HGB, native categories                       4.15       4.16
```

- **Boosting is 0.40× the per-zone baseline.** Linear models stop at 5.5: they can't make rush hour hit the centre harder than the suburbs, or make weight matter only past 10 kg.
- **GD from scratch equals LinearRegression** to 2 decimals: same model, same minimum, reached by walking downhill instead of solving.
- Settings in brackets were chosen on validation, shown as random / time.
- **Ridge doesn't help here.** With 30,000 rows and ~20 columns there's nothing to overfit. It would matter at 500 rows or with hundreds of columns.

### What the learning rate does

Each step moves the weights `lr × gradient`. Too small and the loss falls slowly. Too big and the step overshoots the bottom of the valley, lands higher on the other side, and each overshoot is bigger than the last.
- lr 0.1: MSE at the minimum after ~50 steps.
- lr 1.0 (×10): loss 1,385 → 4e169 in 200 steps.
- The cut-off is `2 / largest curvature of the loss`. Unscaled kg and km make that curvature ~25× bigger (88.8 vs 3.6), so unscaled data diverges at lr 0.1 too. At lr 0.01 it survives, but after 200 steps it's still 9.4 MSE above the minimum, vs 0.11 for scaled. Scaling lets one lr suit every direction.

### Time split vs random split

The random split mixes all 12 months into train and test, so test looks just like train. The time split trains on months 1–8 and tests on 11–12, as it would run in production.
- **MAE barely changes (4.15 vs 4.16), and that hides the problem.** Boosting under-predicts the newest months by **2.28 min** on average (random split: 0.04). The newest months are slower than anything it trained on (the 1%/month drift), and no feature tells it the date.
- Why MAE doesn't show it: the long-delay tail puts the MSE fit above the median, so shifting reality upward lands nearer it. **Check the mean error, not just MAE.**
- The median baseline beats the mean on the random split but loses on the time split (11.90 vs 11.77), for the same reason.
- Fixes, not built: retrain monthly, add a "months since start" feature, or weight recent rows more.

### Break it

- 500 training rows: boosting's test − train MAE goes from 0.31 to 3.12. It memorises noise when there's little data.
