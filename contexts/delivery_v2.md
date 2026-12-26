# Delivery time v2: six features, baselines, library models

Plan, not built yet. Code will be: `apps/delivery_v2.py`. Run from the repo root: `python3 -m apps.delivery_v2`, which prints `ok` when every assert passes.
Separate from `apps/train.py`: the `/delivery` endpoint keeps serving the 3-feature net, so the API and its tests don't change.

## Goal

Predict minutes from pickup to delivery from distance, zone, hour, weekday, parcel weight and payment type.

Done when:
- [ ] The best model clearly beats the baseline MAE on the test set (assert: under 0.7× the per-zone median baseline).
- [ ] The loss curve is plotted (`assests/delivery_v2_loss.png`), with lr ×1 and ×10 on the same axes, and the effect of the learning rate explained below.
- [ ] Everything re-run with a time-based split (train on older months, test on the newest), and the difference explained below.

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

Write the CSV to `data/deliveries.csv` (gitignored) only when asked to, so a real export can drop into the same place with the same columns later.

### 2. Explore and clean (`clean(df)`)

- Print counts: rows, negatives, over 6 hours, missing per column. Save histograms of minutes, distance and weight to one PNG.
- Drop: minutes ≤ 0, minutes > 6 h (that's data errors, not slow deliveries).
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

`LinearRegression`, `Ridge` (alpha from `[0.1, 1, 10, 100]`, chosen on validation), and `HistGradientBoostingRegressor` (default settings, plus `categorical_features` on the raw columns as a second run).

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

Assert: boosting is best on both splits, and linear models lose to boosting because of the zone × rush interaction.

### 9. Break it

| Run | Expected | Assert |
|---|---|---|
| lr × 10 | loss climbs or oscillates, then NaN/inf | final loss > first loss, or not finite |
| No feature scaling | same steps, much higher loss (weight in kg and distance dwarf the one-hots) | loss after 500 steps > 2× the scaled run |
| 500 training rows | train MAE ≪ test MAE for boosting (overfit); linear barely moves | gap at 500 rows > gap at full size |

Plot: loss curves for lr ×1, ×10 and unscaled on one log-scale axis.

## Decisions

- **Synthetic first, same columns as a real export.** The pipeline shouldn't care where the CSV came from.
- **Every statistic comes from training only** (fill values, means, stds, categories, per-zone medians). Otherwise the test set leaks into the model.
- **MAE, not RMSE, as the headline.** It's in minutes and it's what a customer feels; the 10% long delays would dominate RMSE.
- **Not in the API.** Serving needs a new schema and tests. Add it as `/delivery/v2` only once the results table says it's worth it.
- **pandas?** Not installed. numpy structured arrays + `np.unique` cover the grouping. Add pandas only if the cleaning step gets painful.

## Results

_Fill in after the build: the table, the learning-rate explanation, and why the time split's MAE is higher (drift: the newest months are slower than anything in training)._
