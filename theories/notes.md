# Notes

What each file taught, with results and gotchas. Moved here from the README so the README stays a short index.
Run commands use modules now: `python3 -m utils.gradients`, not `python3 gradients.py`.

## vectors.py

| Function | Formula | Meaning |
|---|---|---|
| `dot(a, b)` | `sum(a_i * b_i)` | How much two vectors point the same way, scaled by size |
| `norm(a)` | `sqrt(a . a)` | Length of a vector |
| `cosine(a, b)` | `a . b / (‖a‖ ‖b‖)` | Direction only, range [-1, 1] |
| `angle(a, b)` | `acos(cosine)` | Angle between vectors |
| `distance(a, b)` | `‖a - b‖` | Euclidean distance, sees size too |

Learned:
- `a . b = ‖a‖ ‖b‖ cos θ`: the algebra and geometry forms agree.
- Cosine ignores size: `[1, 2, 3]` and `[10, 20, 30]` have cosine 1 but are far apart in distance.
- Cosine is undefined for a zero vector. Raise an error, don't return garbage.
- In numpy, `a * b` is element-wise and `a @ b` is the dot product.

## matrices.py

**Shape rule:** `(m×n) @ (n×p) = (m×p)`. The inner sizes must match and they vanish.
Each cell `C[i][j]` is one dot product: row `i` of A with column `j` of B.

Learned:
- **Order matters.** `(2×3) @ (3×2)` is 2×2, `(3×2) @ (2×3)` is 3×3. Even square matrices usually give `AB ≠ BA`.
- **A matrix is a function.** An `m×n` matrix maps n numbers to m numbers. `A @ B` chains them, right side first.
- **Bigger output isn't more information.** `(3×2) @ (2×3)` is 3×3 but has rank at most 2: it passed through a 2-number bottleneck.
- Identity does nothing: `A I = I A = A`. Transpose flips order: `(AB)ᵀ = BᵀAᵀ`.

### In neural networks

- **Dense layer:** `X (batch, in) @ W (in, out) + b (out,) -> (batch, out)`.
  - Each row of `X` is one example. Each column of `W` is one neuron's weights.
  - `Z[i, j]` is example `i` dotted with neuron `j`, plus `b[j]`. One matmul handles the whole batch, so there's no Python loop.
  - 32 deliveries × 3 features through a `3 → 16 → 1` network:
    ```
    X (32,3) @ W1 (3,16)  -> (32,16)   inner 3 matches and vanishes
             relu         -> (32,16)   shape unchanged
    H (32,16) @ W2 (16,1) -> (32,1)    one prediction per delivery
    ```
- **ReLU** is `max(0, z)` per element. Negatives become 0, positives pass through, and the shape never changes.
  - Why it matters: without it, two layers collapse into one. `(X @ W1) @ W2 = X @ (W1 @ W2)`, and `W1 @ W2` is just a `(3,1)` matrix. Stack as many layers as you like and it's still one linear map. ReLU bends it, so the network can learn curves.
- **Parameters** of a layer `in → out`: `in*out` weights (one per input-output pair, the cells of `W`) + `out` biases (one per neuron).
  - `128 → 64`: `128*64 + 64 = 8256`.
  - The `3 → 16 → 1` net: `(3*16 + 16) + (16*1 + 1) = 64 + 17 = 81`.
- **All cosine similarities at once:** `M (k, d) @ q (d,) -> (k,)`, then divide by the norms.
  - Each row of `M` is one document's embedding (`k` docs, `d` numbers each) and `q` is the query embedding.
  - `M @ q` gives all `k` dot products. `np.linalg.norm(M, axis=1)` gives one norm per row. Divide both by `‖q‖` and you have `k` cosines. `argmax` picks the best match.
  - This is how vector search scores every document in one multiply. If the rows are normalised to length 1 ahead of time, the division goes away and scoring is just `M @ q`.

### Reading a shape error

```
matmul: Input operand 1 has a mismatch in its core dimension 0 ... (size 3 is different from 4)
```

How to decode it:
- **operand 1** is the right side of `@` (numpy counts from 0, so operand 0 is the left), here `W1`.
- **core dimension 0** is its first axis, the rows.
- **size 3 vs 4:** `W1` has 3 rows, but the left side has 4 columns. Those are the inner sizes, and they must be equal.

So `X` is `(32, 4)` but `W1` is `(3, 16)`: 4 features in, layer expects 3. Print `.shape` of both sides, compare the inner numbers, then fix one side:
- the data is wrong (an ID column or label slipped in): drop the extra column, `X[:, :3]`
- the feature is real: give `W1` 4 rows, `(4, 16)`. The old trained weights no longer fit, so the layer has to be retrained.

The plain-Python `matmul` says the same thing more plainly: `cannot multiply 32x4 by 3x16: inner sizes differ`.

### Gotchas

- **Silent broadcasting:** `(32, 1) - (32,)` doesn't fail, it becomes `(32, 32)`.
  - `(32,)` is treated as `(1, 32)`, so every prediction gets subtracted from every target: 1024 differences instead of 32.
  - A loss like `mean((Y - target)**2)` still returns one sensible-looking number, so training runs and quietly learns the wrong thing.
  - Fix: `Y.ravel()` turns `(32, 1)` into `(32,)`. Also `assert Y.shape == target.shape` before computing a loss.
- **Broadcasting rule:** shapes line up from the right; each pair of sizes must be equal or 1 (a missing axis counts as 1).
  - `(32, 4) + (4,)` works: 4 = 4, so the bias row is added to every one of the 32 rows.
  - `(32, 4) + (32, 1)` works: one number per row, stretched across 4 columns.
  - `(32, 4) + (32,)` fails: from the right it compares 4 with 32.
- **PyTorch `nn.Linear(3, 16)`** stores `weight` as `(16, 3)`, i.e. `(out, in)`, one row per neuron, and computes `X @ W.T + b`. Same maths, transposed storage. Keep it in mind when loading weights from one library into another.
- **Wrong order:** `W @ X` instead of `X @ W`. With `W1 (3,16) @ X (32,3)` the inner sizes are 16 vs 32, so it fails, which is the lucky case. When the sizes happen to match (e.g. `out == batch`) it runs and returns a wrongly shaped result with no error. Check order first, then assert the output shape.

## gradients.py

**Training means moving weights downhill on the loss.** Loss is one number saying how wrong the model is. Gradient says which way is uphill. Step the other way: `w = w - lr * grad`.

| Idea | Formula | Meaning |
|---|---|---|
| Derivative | `(f(x+h) - f(x-h)) / 2h` | Slope at one point: change in f per tiny step in x |
| Partial derivative | nudge one input, hold rest | Slope along one weight |
| Gradient | `[∂f/∂w1, ∂f/∂w2, ...]` | All partials together. Points uphill, same shape as `w` |
| Gradient descent | `w -= lr * grad` | Step downhill, repeat |
| MSE grad | `dL/dw = 2/n Xᵀ(p - y)` | Chain rule: `dL/dp · dp/dw` |

### Numerical derivative by finite differences

No calculus: evaluate `f` at two nearby points, divide rise by run. The derivative definition with `h` kept small instead of taken to 0.

| Method | Formula | Error |
|---|---|---|
| Forward | `(f(x+h) - f(x)) / h` | `~h` |
| Backward | `(f(x) - f(x-h)) / h` | `~h` |
| Central | `(f(x+h) - f(x-h)) / 2h` | `~h²`, one-sided errors cancel |

`x³` at `x=1` (true slope 3):

```
      h  forward err  central err
  1e-01     3.10e-01     1.00e-02
  1e-03     3.00e-03     1.00e-06
  1e-05     3.00e-05     9.74e-11   <- sweet spot
  1e-12     2.67e-04     1.00e-04   <- rounding noise wins
```

- `h` 10× smaller: forward error 10× smaller, central 100× smaller.
- `h` too big: chord misses the curve. Too small: `f(x+h)` and `f(x)` share nearly every digit, subtraction leaves float noise. Use `~1e-5` with central.
- `numerical_derivative` matches exact `x²`, `x³`, `sin`, `eˣ`, `ln x` to within `1e-8`.
- `python3 gradients.py` saves `error_vs_h.png`, a log-log plot of error against `h`. It's a V shape:
  - right arm, slope 2: truncation error `~h²` (the chord misses the curve)
  - left arm, slope -1: rounding error `~ε/h` (`ε ≈ 1e-16`, float precision)
  - the bottom is where they cross, around `h ≈ ε^(1/3) ≈ 1e-5`
  - exception `x²`: central difference is exact for it (third derivative is 0), so there's no right arm and bigger `h` only helps
- Too slow for training (2 loss evaluations per weight). Used to check analytic gradients, not replace them.

Learned:
- **Sign of slope tells direction.** Positive: step left. Negative: step right. Zero: at the bottom.
- **Learning rate is step size.** On `(w-3)²`: `lr=0.1` lands at 3, `lr=0.001` crawls to 0.54 in 100 steps, `lr=1.1` overshoots further every step and blows up.
- **Gradient has the parameter's shape.** `w` is `(d,)`, so `dL/dw` is `(d,)`. One number per weight saying how to nudge it.
- **Check analytic gradients numerically.** Compute both, `allclose` them. Catches a wrong formula before it silently trains badly.
- **Chain rule is backprop.** Loss depends on prediction, prediction on weights: multiply the slopes. Deep nets just chain more layers.
- Linear regression from zero weights recovers `y = 2x0 - 3x1 + 0.5` exactly, loss falling every step.

### Optimisers

All three find `w = [2, -3], b = 0.5`. Only how `grad` is computed or scaled changes.

| Optimiser | Update | Difference from GD |
|---|---|---|
| GD | `w -= lr * grad` | grad from all examples |
| SGD | `w -= lr * grad` | grad from a random minibatch: noisy, cheap |
| Adam | `w -= lr * m / (sqrt(v) + eps)` | `m` = running mean of grad (momentum), `v` = running mean of grad² (per-weight step size) |

### Takeaways

- Every optimiser, including SGD and Adam, is a variation on `w = w - lr * grad`.
- Finite differences are how you test a gradient, whether you wrote it or a framework did.
- Learning-rate problems, such as a loss that blows up or barely moves, make sense once you picture training as walking downhill: too big a step overshoots the valley, too small never reaches it.

### Delivery time

`delivery time = w × distance + b`, learned from 200 noisy points (truth: 3 min/km + 10 min, noise σ = 2).

```
descent: w 3.0180 b 9.8667
lstsq:   w 3.0180 b 9.8667
```

- Gradient descent lands on the same answer as `np.linalg.lstsq`, which solves least squares in one shot. Descent is what you need when no closed form exists, like in a neural net.
- Neither recovers exactly `3` and `10`: with noise, the best fit to the data isn't the truth.
- Unscaled distance (up to 20 km) makes the loss bowl steep in `w` and flat in `b`. `lr` has to stay small (0.005) so `w` doesn't blow up, which makes `b` take 20000 steps. Scaling features fixes this.

Standardisation, `z = (distance - mean) / std`, fixes the slow `b`:

```
standardised, 200 steps: w 3.0180 b 9.8667   (lr 0.1, matches lstsq)
raw,          200 steps: w 3.4880 b 3.4262   (lr 0.005, b far off)
```

- Mean 0 and std 1 make the bowl round, so one `lr` suits every weight. 100× fewer steps.
- Raw distance with `lr=0.1` explodes within 50 steps.
- Convert back after training: `w = w_z / std`, `b = b_z - w_z * mean / std`.

### Watch out for

- If `h` is too large, the slope is wrong. If `h` is too small (below about `1e-8`), floating-point rounding swamps the answer.
- A learning rate that is too high makes the loss explode. One that is too low makes training crawl.
- Features on very different scales slow gradient descent down. Standardisation fixes this.

### Self-check

1. **Central difference, `h = 0.1`, `x²` at `x = 3`:** `(3.1² - 2.9²) / 0.2 = (9.61 - 8.41) / 0.2 = 6`. Exact apart from float rounding (`5e-15`). Central difference has no `h²` error for `x²` because its third derivative is 0, so even a big `h` works.
2. **Gradient `(−6, 4)`:** step against it. `w1` goes up (slope negative, downhill is to the right), `w2` goes down. `w1` moves 1.5× as far, since its slope is steeper.
3. **Loss grows every step:** lower the learning rate first, about 10× smaller. Rising loss means each step overshoots the valley. On `(w-3)²`, `lr=1.1` diverges and `lr=0.11` converges. If it still rises, check the gradient with finite differences (wrong sign?) and the feature scales.

## chain_rule.py

```
d/dx f(g(x)) = f'(g(x)) · g'(x)
```

Slope of outer (measured at `g(x)`, not at `x`) times slope of inner.

| Function | What it does |
|---|---|
| `chain_rule(df, g, dg, x)` | Slope of `f(g(x))`, two links |
| `chain(layers, x)` | Any number of links: forward pass, then backward pass |
| `neuron_grad(w, b, x, y)` | One tanh neuron, gradient by hand |
| `neuron_forward`, `neuron_backward` | One sigmoid neuron, split into the two passes |
| `relative_error(a, b)` | Gradient check score |
| `train_neuron(w, b, x, y)` | Gradient descent using `neuron_backward` |

Learned:
- **Nested functions multiply their slopes.** `(3x + 1)²` at `x = 1`: outer slope `2·4 = 8`, inner slope `3`, total `24`.
- **Two classic mistakes:** forgetting `g'(x)` (gives 8), and measuring the outer slope at `x` instead of `g(x)` (gives 6).
- **Longer chain, more factors:** one slope per function.
- **Backprop is this rule run from the loss backward.** Forward pass remembers each input, backward pass multiplies slopes and reuses the shared ones.

### Sigmoid neuron

`x → z = w·x + b → a = σ(z) → L = (a − y)²`

$$
\frac{\partial L}{\partial w} = \underbrace{2(a-y)}_{\partial L/\partial a} \cdot \underbrace{a(1-a)}_{\partial a/\partial z} \cdot \underbrace{x}_{\partial z/\partial w}
$$

For `b` the last factor is `1` instead of `x`. At `x=2, w=0.5, b=-1, y=1`: `-1 · 0.25 · 2 = -0.5`.

- `neuron_forward` computes the loss and stores `x, y, z, a`. `neuron_backward` turns those into `dL/dw, dL/db`.

### Two links, three links

| Function | Derivative |
|---|---|
| `sin(x²)` | `cos(x²) · 2x` |
| `exp(sin(x²))` | `exp(sin(x²)) · cos(x²) · 2x` |

One more link, one more factor. Both match the numerical derivative within `1e-6` at 13 points from -3 to 3.

### Gradient check

`relative error = |hand - numerical| / max(|hand|, |numerical|)`

- Relative, because an error of 0.001 is fine on a gradient of 1000 and terrible on one of 0.001.
- Below `1e-7`: excellent. Above `1e-4`: almost always a bug.
- The sigmoid neuron scores `~1e-11`. Forget the `x` factor and it jumps to `0.5`.

### Training on those gradients

200 steps, `lr = 0.5`, one example (`x = 2, y = 1`): loss `0.25 -> 0.0005`, prediction `0.5 -> 0.977`.

Progress slows near the end: both `2(a - y)` and `a(1 - a)` shrink as `a` approaches 1. Sigmoid never reaches exactly 1, so the loss never hits 0.

### Saturation

With `z = 10`, `a ≈ 0.99995`. If the target is `y = 0` the prediction is badly wrong, yet `a(1 - a) ≈ 0.000045`, so with `x = 2` the gradient `dL/dw` is only about `0.00018`. One near-zero factor kills the whole product: the neuron is wrong and barely learns.

### Takeaways

- **Evaluate the outer derivative at the inner value:** `cos(x²)`, not `cos(x)`. At `x = 2` the slope of `sin(x²)` is `cos(4) · 4 = -2.61`; using `cos(2) · 4` gives `-1.66`.
- **The backward pass needs values saved from the forward pass**, such as `a` and `x`. That is why frameworks keep a cache, and why training uses more memory than inference.
- **Relative error below `1e-7` is excellent.** Above `1e-4` almost always means a bug.

### Self-check

1. **Derivative of `(3x + 1)⁵`:** `5(3x + 1)⁴ · 3 = 15(3x + 1)⁴`. At `x = 1`: `15 · 256 = 3840`.
2. **Largest value of `a(1 - a)`:** `0.25`, at `a = 0.5` (`z = 0`). Each sigmoid layer multiplies the gradient by at most 0.25, so ten layers leave at most `0.25¹⁰ ≈ 1e-6` from those factors. Unless large weights make up for it, early layers barely learn: the **vanishing gradient** problem. ReLU helps because its slope is 1 for positive inputs.
3. **Why backward:** there is one loss and many weights. Starting at the loss, every weight's gradient comes out of one pass, because shared slopes are computed once and reused. Going from the weights forward would need a separate pass per weight.

### Exercises

Replace `None` in the file and run it. Each answer is checked numerically.

- [ ] `exercise_1`: `(5x - 2)³`
- [ ] `exercise_2`: `e^(x²)`
- [ ] `exercise_3`: `sin(x)²`

## distributions.py

Mean, variance and common distributions from scratch, using only the standard library.

| Function | Formula | Meaning |
|---|---|---|
| `mean(xs)` | `sum(x_i) / n` | Balance point of the data |
| `variance(xs)` | `sum((x_i - mean)²) / n` | Average squared distance from the mean |
| `variance(xs, sample=True)` | `sum((x_i - mean)²) / (n - 1)` | Estimate of the population's variance from a sample |
| `std(xs)` | `sqrt(variance)` | Spread, in the data's own units |
| `uniform_die(n)` | each face 1/6 | mean 3.5, variance 2.917 |
| `bernoulli(p, n)` | 1 with probability `p`, else 0 | mean `p`, variance `p(1 - p)` |
| `normal(mu, sigma, n)` | bell curve | centre `mu`, width `sigma` |
| `within(xs, mu, sigma, k)` | share with `\|x - mu\| <= k * sigma` | Checks the 68-95-99.7 rule |
| `histogram(xs, lo, hi)` | count per bin | Text chart of the shape |

Learned:
- **Mean alone hides spread.** `5, 5, 5` and `0, 5, 10` have the same mean.
- **Why square:** raw distances from the mean always add up to 0.
- **`n` or `n - 1`:** `2, 4, 4, 4, 5, 5, 7, 9` has variance 4 as a population and 4.57 as a sample.
- **Normal:** about 68% of values lie within 1σ, 95% within 2σ, 99.7% within 3σ.

## delivery_times.py

**Data is noisy, so a model predicts a typical value, and the loss decides which one.**

| Function | What it does |
|---|---|
| `simulate_delivery_times(n, rng)` | `normal(30, 5)` plus an exponential delay (average 20 min) on about 10% of trips. True mean 32 |
| `running_mean(xs)` | Mean of the first 1, 2, 3, ... values |
| `constant_guess_losses(xs, guesses)` | MSE and MAE for every constant guess |

It saves `delivery_times.png`: a histogram against a normal curve, the running mean, and the loss of each guess.

### Typical values

10,000 simulated trips, in minutes:

```
mean 31.90  median 30.58  std 9.67  p90 38.57
```

- **Right-skewed:** a few very late trips pull the mean above the median.
- A normal curve with the same mean and std fits badly: too wide in the middle, and it misses the long right tail.

### The loss picks the typical value

| Loss | Best constant guess | Found by search |
|---|---|---|
| MSE | mean | 31.90 |
| MAE | median | 30.60 |

Use MAE when rare huge delays should pull predictions around less.

### Averages settle down

`SE = s / sqrt(n)`: the standard error of the mean shrinks as `n` grows. Half the error needs 4 times the data.

### Standardised training

`time = w * distance + b` on 200 noisy points, using `train` from `gradients.py`:

```
least squares      w 3.0039  b 10.0518
raw, 5000 steps    w 3.0039  b 10.0517   (lr 0.005)
raw, 100 steps     w 3.5901  b 2.2323    (lr 0.005, b far off)
standardised, 100  w 3.0039  b 10.0518   (lr 0.1)
```

### Watch out for

- NumPy's `std()` and `var()` divide by `n`. Pass `ddof=1` for a sample estimate. pandas divides by `n - 1` by default.
- For skewed data, report the median and p90. The mean alone hides the slow tail.
- Compute the standardisation mean and std on training data only, then reuse them on validation and test data. This file has no test split yet.

### Self-check

1. **Mean 55, median 47:** skewed right. A few very late deliveries pull the mean up.
2. **Rare huge delays should matter less:** train with MAE. A 60-minute miss costs 144 times a 5-minute miss under MSE, but only 12 times under MAE.
3. **Standard error 2 with 400 samples, want 1:** 1600 samples, since error shrinks with `sqrt(n)`.

## softmax.py

**Softmax turns raw scores (logits) into probabilities. Logs keep the arithmetic from underflowing.**

| Function | Formula | Meaning |
|---|---|---|
| `sequence_log_prob(probs)` | `sum(log(p_i))` | Log-probability of a whole sequence, closer to 0 is more likely |
| `naive_softmax(z)` | `e^z_i / sum(e^z_j)` | Straight from the formula, breaks on large logits |
| `softmax(z, axis=-1, temperature=1.0)` | `e^(z_i - m) / sum(e^(z_j - m))`, `m = max(z)` | Stable version, also handles batches |
| `log_softmax(z, axis=-1)` | `(z_i - m) - log(sum(e^(z_j - m)))` | Log-probabilities without ever taking `log(0)` |
| `cross_entropy(logits, target)` | `-log_softmax(z)[y]` | Loss for one example, `y` is the index of the correct answer |
| `cross_entropy_grad(logits, target)` | `softmax(z) - onehot(y)` | Slope of the loss for each logit: predicted minus actual |

### Logs stop underflow

`log(a * b) = log(a) + log(b)`. For 1,000 probabilities of 0.01:

```
product  0.0         (true value 1e-2000, too small for a float)
log sum  -4605.17
```

### Naive or stable

| Logits | Naive | Stable | Why naive breaks |
|---|---|---|---|
| `[1000, 999, 998]` | all `nan` | `[0.665, 0.245, 0.090]` | Overflow, `inf / inf` |
| `[-1000, -1001, -1002]` | all `nan` | `[0.665, 0.245, 0.090]` | Underflow, `0 / 0` |
| `[1000, 0, -1000]` | `[nan, 0, 0]` | `[1, 0, 0]` | `inf / inf` for the first |

- **Only gaps between logits matter.** Subtracting `m` multiplies top and bottom by the same `e^(-m)`, so it cancels.
- **Why the max:** every exponent is then at most 0, so nothing overflows, and the largest term is exactly 1, so the total is never 0.

### Temperature

Divide the logits by `T` before softmax. Next word after "The cat sat on the ...":

| Word | Logit | T=0.3 | T=1.0 | T=3.0 |
|---|---|---|---|---|
| mat | 3.0 | 0.959 | 0.591 | 0.331 |
| sofa | 2.0 | 0.034 | 0.217 | 0.237 |
| floor | 1.5 | 0.006 | 0.132 | 0.201 |
| roof | 0.5 | 0.000 | 0.049 | 0.144 |
| moon | -1.0 | 0.000 | 0.011 | 0.087 |

Low `T` sharpens, high `T` flattens. The ranking never changes.

### Cross-entropy and its gradient

Logits `[2.0, 1.0, 0.1]` for cat, dog, car give probabilities `[0.659, 0.242, 0.099]`:

| Correct answer | Loss | Gradient |
|---|---|---|
| cat | 0.417 | `[-0.341, 0.242, 0.099]` |
| dog | 1.417 | `[0.659, -0.758, 0.099]` |
| car | 2.317 | `[0.659, 0.242, -0.901]` |

- The less probability the correct answer got, the larger the loss.
- The gradient always sums to 0 and shrinks as the prediction improves.
- It matches `numerical_gradient` from `gradients.py`. With car correct, one step at lr 0.5 cuts the loss from 2.317 to 1.696.

### Watch out for

- Don't compute `log(softmax(z))`. A tiny probability can round to 0, and `log(0)` is `-inf`. Use `log_softmax`.
- For a batch with one example per row, use `axis=-1` and `keepdims=True`, so each row uses its own max and sum.
- PyTorch's `cross_entropy` expects raw logits. Applying softmax first is a common bug.

## apps/anomaly.py

Rolling z-score anomaly detection. Full notes: [contexts/anomaly.md](../contexts/anomaly.md).

## apps/delivery_v2.py

Delivery time from 6 features on dirty synthetic data, from-scratch vs library models. Run `python3 -m apps.delivery_v2`. Full plan and results: [contexts/delivery_v2.md](../contexts/delivery_v2.md).

```
test MAE, minutes         random     time
median per zone            10.36    10.99
GD from scratch             5.48     5.51
HistGradientBoosting        4.15     4.16
```

- Clean first: 150 negative durations and 60 never-closed orders (3 days) dropped. Left in, one 3-day row misses by ~4,290 minutes, and squared it outweighs thousands of normal rows.
- Every fill value, mean, std, category list and per-zone median comes from the training rows only.
- Linear models stop at 5.5 min: one weight per feature can't make rush hour hit the centre harder than the suburbs. Trees can.
- The time split hides drift from MAE (4.15 vs 4.16) but the mean error shows it: +2.28 min on the newest months, +0.04 on a random split.

Watch out for:
- lr 1.0 diverges (loss 1,385 to 4e169). Unscaled kg and km diverge even at lr 0.1, because they make the loss ~25× steeper. Scale first.
- A real export marks "missing" as `None`, NaN or `""`, and text columns can be plain `str` arrays, not `object`. `missing()` handles all of them; `== None` doesn't.
- A training column with zero spread has std 0, and dividing by it fills the features with NaN. Use std 1 for it.

Serving it as `/delivery/v2` (API doc: [theories/api.md](api.md#post-deliveryv2)):
- `fit_final` retrains on all 12 months for serving (lr 0.1, chosen on the time split). The splits were for choosing and measuring; the server should see the newest data. Drift keeps going, so retrain monthly.
- `save` / `load` pickle the model together with its training stats (240 KB). One `predict_minutes(bundle, cols)` is called by both the API and the asserts, so serving can't encode differently from training.
- 5 km, Friday 17:30, 2 kg, cash: centre 51.8 min, suburbs 31.7. The same order on Saturday 49.1, at 20 kg 56.9, with the weight left out 52.1.
- The zone and payment lists live in three places: `apps/delivery_v2.py`, the schema's `Literal`, and `ui/logic.js` (`ZONES`, `PAYMENTS`). The API test and `tests/test_ui.mjs` each assert they match, so a renamed zone fails a test instead of silently encoding as all zeros.

Watch out for:
- A pickle runs code when loaded: only load the one your training wrote. Load it with the scikit-learn that saved it, or expect `InconsistentVersionWarning` and possibly wrong answers.
- `weekday` must reach `encode` as a number. The string `"4"` (as read from a CSV) matches no column of `one_hot(..., range(7))`; `4.0` is fine, numpy compares it equal to `4`.
- Shareable links: `fromLink` sets a dropdown only if the value is one of its options, picks the matching radio button, and ticks a checkbox for `1`, `true` or `on`. Setting `.value` on a radio group or a checkbox does nothing useful.

## apps/classify.py

Digit classifier, `64 → 64 → 10` net (relu, then softmax), trained from scratch on sklearn's bundled 8×8 digits plus 9 varied copies of each training digit. Run `python3 -m apps.classify` (about 40 s).

- Loss: mean cross-entropy over the batch. Gradient at the logits is `(probs - one_hot) / n`, then the chain rule carries it back through `W2`, relu, `W1`.
- Gradient check against finite differences: relative error `~6e-11`.
- Full-batch gradient descent, `lr 0.5`, 3,000 steps, 80/20 shuffled split, 14,370 training rows (1,437 originals + 9 copies each):

```
step    0  train loss 2.481  test loss 2.515
step 3000  train loss 0.043  test loss 0.048
accuracy  train 0.999  test 0.983  guessing 0.108
accuracy on varied copies of the unseen test digits 0.961
```

Why the copies (`augment()`): the first model (`64 → 32 → 10`, originals only, 500 steps) also scored 98.3% on the test scans, but drawings in the browser broke it. A round 0 read as 3, an open-looped 6 read as 3, 98% sure. The 1,437 scans show each digit one tidy way. Each copy is a training digit at 64×64, rotated up to 10°, stretched sideways 0.7 to 1.3, slanted up to 0.3, cut back to ink at a random threshold (thicker or thinner strokes), then prepared exactly as the UI prepares a drawing (`normalise()`, the Python twin of `photoToPixels()` in `ui/logic.js`). Copies come from training rows only, so the test stays unseen.

| Test (unseen digits) | Before | After |
|---|---|---|
| Clean scans | 98.3% | 98.3% |
| Drawn small, off-centre, flat, then prepared | 91% | 97% |
| Drawn with the UI's 18 px brush | 84% | 89% |
| Blurred, rotated photos | 92% | 97% |
| Digits typed in 8 fonts | 66% | 85% |
| Round and flat 0s (12) | 50% | 100% |

With 32 hidden units and 500 steps the copies cost clean accuracy (97.5%); 64 units and 3,000 steps win it back.

Watch out for:
- Shuffle before splitting. Data is often stored in some order (by class, time or source), and a plain cut carries that order into the test set.
- Scale pixels to 0..1 (`/ 16`). With raw 0..16 inputs, the same `lr 0.5` blows up and test accuracy drops to 8%, below guessing.
- Use `log_softmax` for the loss, not `log(softmax(z))`.
