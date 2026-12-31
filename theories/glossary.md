# Glossary

Every term used in the Python files and the API: what it means, then a small example you can check by hand.

1. [Vectors](#1-vectors) (`vectors.py`)
2. [Matrices and layers](#2-matrices-and-layers) (`matrices.py`)
3. [Derivatives and gradients](#3-derivatives-and-gradients) (`gradients.py`)
4. [Training a model](#4-training-a-model) (`gradients.py`)
5. [Chain rule and backprop](#5-chain-rule-and-backprop) (`chain_rule.py`)
6. [Mean, variance, distributions](#6-mean-variance-distributions) (`distributions.py`)
7. [Typical values and losses](#7-typical-values-and-losses) (`delivery_times.py`)
8. [Exponentials, logs and softmax](#8-exponentials-logs-and-softmax) (`softmax.py`)
9. [Anomaly detection](#9-anomaly-detection) (`apps/anomaly.py`)
10. [Classifier](#10-classifier) (`apps/classify.py`)
11. [Serving a model over an API](#11-serving-a-model-over-an-api) (`api/`)
12. [Delivery-time net](#12-delivery-time-net) (`apps/train.py`)
13. [Semantic search](#13-semantic-search) (`apps/search.py`)
14. [Recommendation engine](#14-recommendation-engine) (`apps/recommend.py`)
15. [Tabular regression](#15-tabular-regression) (`apps/delivery_v2.py`)

## 1. Vectors

**Vector**: an ordered list of numbers. It can be a point, a direction, or the features of one example.
- Example: a delivery with distance 5 km, 2 items and 1 stop is `[5, 2, 1]`.

**Dot product** (`dot`): multiply matching elements, then add. Large and positive when two vectors point the same way, 0 when they are perpendicular.
- Formula: `a · b = sum(a_i * b_i)`
- Example: `[1, 2, 3] · [4, -5, 6] = 4 - 10 + 18 = 12`

**Element-wise product**: multiply matching elements and stop there. The result is still a vector. In numpy, `*` is element-wise and `@` is the dot product.
- Example: `[1, 2, 3] * [4, -5, 6] = [4, -10, 18]`

**Norm** (`norm`): the length of a vector.
- Formula: `‖a‖ = sqrt(a · a)`
- Example: `‖[3, 4]‖ = sqrt(9 + 16) = 5`

**Cosine similarity** (`cosine`): how closely two directions match, ignoring length. 1 is the same direction, 0 is perpendicular, -1 is opposite. Undefined for a zero vector.
- Formula: `cos = (a · b) / (‖a‖ ‖b‖)`
- Example: `[1, 0]` and `[1, 1]` give `1 / (1 * 1.414) = 0.707`

**Angle** (`angle`): the angle between two vectors, found by undoing the cosine. The code returns radians.
- Example: cosine `0.707` is 45 degrees, or about `0.785` radians.

**Euclidean distance** (`distance`): straight-line distance between two points. Unlike cosine, it notices size.
- Formula: `‖a - b‖`
- Example: `[1, 2]` to `[4, 6]` is `sqrt(9 + 16) = 5`

## 2. Matrices and layers

**Matrix**: a grid of numbers, `rows × columns`.
- Example: `[[1, 2, 3], [4, 5, 6]]` is `2 × 3`.

**Shape** (`shape`): the size along each axis. Check it first when something breaks.
- Example: 32 deliveries with 3 features each have shape `(32, 3)`.

**Transpose** (`transpose`): rows become columns.
- Example: `[[1, 2, 3], [4, 5, 6]]` becomes `[[1, 4], [2, 5], [3, 6]]`

**Matrix multiplication** (`matmul`): each output cell is the dot product of a left row and a right column. The inner sizes must match: `(m × n) @ (n × p) = (m × p)`. Order matters.
- Example: `[[1, 2], [3, 4]] @ [[5, 6], [7, 8]] = [[19, 22], [43, 50]]`. The top-left cell is `1*5 + 2*7 = 19`.

**Identity matrix** (`identity`): 1 on the diagonal, 0 elsewhere. Multiplying by it changes nothing.
- Example: `[[1, 0], [0, 1]] @ [[5, 6], [7, 8]] = [[5, 6], [7, 8]]`

**Rank**: how many rows are truly independent, meaning not buildable from the others.
- Example: `[[1, 2], [2, 4]]` has rank 1, because row 2 is just twice row 1.

**Broadcasting**: numpy stretches a smaller array to fit a larger one. Shapes are compared from the right, and each pair must be equal or contain a 1.
- Example: `[[1, 2], [3, 4]] + [10, 20] = [[11, 22], [13, 24]]`
- Trap: `(32, 1) - (32,)` silently becomes `(32, 32)`.

**Weight**: a learned number saying how strongly an input affects an output.
- Example: in `time = 3 * distance + 10`, the weight is 3 minutes per km.

**Bias**: a learned number added at the end, giving the output when every input is 0.
- Example: in `time = 3 * distance + 10`, the bias is 10 minutes.

**Parameters**: all the learned numbers, weights and biases together. A layer has `in * out + out`.
- Example: a `3 → 16` layer has `3*16 + 16 = 64`.

**Dense layer** (`dense`): every input connects to every output.
- Formula: `X @ W + b`
- Example: input `[1, 2]`, weights `[[3], [4]]`, bias `[5]` gives `1*3 + 2*4 + 5 = 16`

**Batch**: several examples processed together, one per row.
- Example: `(32, 3) @ (3, 16) = (32, 16)` handles 32 examples in one multiply.

**Activation function**: a non-linear function applied after a layer. Without one, stacked layers collapse into a single linear layer.
- Example: doubling then tripling is only multiplying by 6, so the second layer added nothing.

**ReLU** (`relu`): an activation that keeps positives and turns negatives into 0.
- Formula: `max(0, z)`
- Example: `[-2, 0, 3]` becomes `[0, 0, 3]`

**Embedding**: a vector representing something such as a word or document, where similar meanings get similar directions.
- Example (made-up numbers): cat `[0.9, 0.1]`, kitten `[0.8, 0.2]`, car `[0.1, 0.9]`. Cat is closest to kitten.

**Vector search** (`cosine_all`): score every stored embedding against a query and return the best match.
- Example: query `[1, 0]` against `[1, 1]` and `[2, 0]` scores `0.707` and `1.0`, so the second wins.

## 3. Derivatives and gradients

**Derivative**: the slope of a function at one point, or how much the output changes per tiny change in input.
- Example: for `f(x) = x²` the derivative is `2x`. At `x = 3` the slope is 6, so moving `x` by 0.01 moves `f` by about 0.06.

**Finite difference**: estimating a derivative without calculus, using two nearby points. Central difference looks on both sides and is more accurate than looking on one.
- Forward (`forward_diff`): `(f(x+h) - f(x)) / h`
- Backward (`backward_diff`): `(f(x) - f(x-h)) / h`
- Central (`numerical_derivative`): `(f(x+h) - f(x-h)) / 2h`
- Example: `x³` at `x = 1` with `h = 0.1` (true slope 3). Forward gives 3.31, backward 2.71, central 3.01.

**Truncation error**: error from `h` being too big, so the two points miss the curve between them.
- Example: the extra 0.01 in the central result 3.01 above.

**Rounding error**: error from `h` being too small. The two values agree in nearly every digit, so subtracting them leaves mostly floating-point noise.
- Example: in floating point, `0.1 + 0.2` is `0.30000000000000004`. Dividing noise like that by a tiny `h` makes it large.

**Partial derivative**: the slope along one input while the others stay fixed.
- Example: for `f(x, y) = x² + 3y`, the partial for `x` is `2x` and for `y` is `3`.

**Gradient** (`numerical_gradient`): all the partial derivatives together. It points in the steepest uphill direction and has the same shape as the input.
- Example: for `f(x, y) = x² + 3y` at `(2, 5)`, the gradient is `[4, 3]`.

## 4. Training a model

**Prediction**: the model's output for an input.
- Example: with `w = 3` and `b = 10`, a 5 km delivery is predicted at `3*5 + 10 = 25` minutes.

**Loss**: one number saying how wrong the predictions are. Lower is better.
- Example: predicting 25 when the truth is 27 has squared loss `(25 - 27)² = 4`.

**Mean squared error, MSE** (`mse`): the average of the squared errors.
- Example: predictions `[3, 5]`, targets `[2, 7]`. Errors are `1` and `-2`, so MSE is `(1 + 4) / 2 = 2.5`.

**MSE gradient** (`mse_grad`): how the loss changes with each weight.
- Formula: `dL/dw = 2/n * Xᵀ(p - y)`
- Example: `x = [1, 2]`, `y = [2, 4]`, `w = 1`, no bias. Errors are `[-1, -2]`, so the gradient is `2/2 * (1*-1 + 2*-2) = -5`. It is negative, so `w` should go up.

**Gradient descent** (`descend`, `train`): step against the gradient, repeatedly, to lower the loss.
- Formula: `w = w - lr * grad`
- Example: loss `(w - 3)²` at `w = 0` has gradient `-6`. With `lr = 0.1`, the new `w` is `0 - 0.1 * -6 = 0.6`, closer to 3.

**Learning rate** (`lr`): the step size. Too small crawls, too big overshoots.
- Example: same loss, also from `w = 0`. With `lr = 1.1`, `w` jumps to 6.6, further from 3 than where it started.

**Convergence and divergence**: converging means settling towards an answer. Diverging means getting further away each step.
- Example: on `(w - 3)²`, `lr = 0.1` converges to 3 and `lr = 1.1` diverges.

**Linear regression**: fitting a straight line, or a flat plane with several inputs, to data.
- Example: learning `time = 3 * distance + 10` from past deliveries.

**Least squares**: the line with the smallest total squared error. For linear models it can be solved directly, without descent.
- Example: points `(0, 1)`, `(1, 3)`, `(2, 5)` give exactly `y = 2x + 1`.

**Noise**: random variation the inputs do not explain.
- Example: two 5 km deliveries take 24 and 27 minutes because of traffic.

**Minibatch**: a small random sample of the data used for one step.
- Example: 16 of 100 rows.

**SGD, stochastic gradient descent** (`sgd`): gradient descent using a minibatch per step. Noisier, but much cheaper.
- Example: with 1,000,000 rows and a batch of 16, each step reads 16 rows instead of a million.

**Momentum**: a running average of past gradients, so steps keep moving in a consistent direction.
- Example: gradients `+1, -1, +1, -1` mostly cancel out, while `+1, +1, +1, +1` build up.

**Adam** (`adam`): an optimiser that combines momentum with a separate step size for each weight.
- Example: on the first step with `lr = 0.01`, a weight with gradient 100 and one with gradient 0.1 both move by about 0.01.

**Standardisation**: rescaling a feature to mean 0 and standard deviation 1, so that one learning rate suits every weight. The result is called a **z-score**.
- Formula: `z = (x - mean) / std`
- Example: with mean 5 and std 2, the value 9 becomes `(9 - 5) / 2 = 2`, or 2 standard deviations above the mean.
- With the sample std `s ≈ 2.138` instead, `z ≈ 1.87`. Either works for scaling, as long as you use the same one everywhere.

**Training, validation and test sets**: separate parts of the data. Train on the first, choose settings with the second, and measure the final result once on the third.
- Example: 200 deliveries split into 140, 30 and 30.

**Data leakage**: information from validation or test data getting into training, which makes the score look better than it really is. To avoid it when standardising, compute the mean and std on training data only, then reuse them.
- Example: training distances `2, 4, 6` have mean 4 and std 1.633, so a 10 km test trip becomes `(10 - 4) / 1.633 ≈ 3.67`.

## 5. Chain rule and backprop

**Composite function**: one function inside another, `f(g(x))`. The inner one runs first.
- Example: in `(3x + 1)²`, the inner function is `3x + 1` and the outer is squaring.

**Chain rule** (`chain_rule`): the slope of a composite function is the outer slope, measured at the inner value, times the inner slope.
- Formula: `f'(g(x)) * g'(x)`
- Example: `(3x + 1)²` at `x = 1`. The inner value is 4, the outer slope is `2*4 = 8`, the inner slope is 3, and the result is `8 * 3 = 24`.

**Neuron**: a weighted sum plus a bias, passed through an activation.
- Example: `x = 2`, `w = 0.5`, `b = -1` gives `z = 0`, and `sigmoid(0) = 0.5`.

**Sigmoid** (`sigmoid`): squashes any number into the range 0 to 1. Its slope is `a(1 - a)`, where `a` is its output.
- Formula: `1 / (1 + e^(-z))`
- Example: `sigmoid(0) = 0.5` and `sigmoid(2) ≈ 0.881`

**Tanh**: squashes any number into the range -1 to 1. Its slope is `1 - p²`, where `p` is its output.
- Example: `tanh(0) = 0` and `tanh(1) ≈ 0.762`

**Forward pass** (`neuron_forward`): compute from input to loss, saving the values needed later.
- Example: `x = 2`, `w = 0.5`, `b = -1`, target 1. Then `z = 0`, `a = 0.5`, `loss = (0.5 - 1)² = 0.25`.

**Backward pass** (`neuron_backward`): go from the loss back to the weights, multiplying slopes.
- Example: for the same neuron, `dL/dw = 2(0.5 - 1) * 0.5(1 - 0.5) * 2 = -1 * 0.25 * 2 = -0.5`

**Backpropagation**: the chain rule applied through the whole network, reusing shared slopes. One backward pass gives the gradient of every weight.
- Example: `dL/dw` and `dL/db` above share `-1 * 0.25`. Multiply by `x = 2` for `w` and by 1 for `b`, giving `-0.5` and `-0.25`.

**Cache**: values saved in the forward pass for use in the backward pass.
- Example: `neuron_forward` returns `(x, y, z, a)`.

**Gradient check** (`relative_error`): comparing a hand-written gradient with a numerical one.
- Formula: `|hand - numerical| / max(|hand|, |numerical|)`
- Example: 2.0 against 2.1 gives `0.1 / 2.1 ≈ 0.048`. That is far above `1e-4`, so there is almost certainly a bug.

**Saturation**: when an activation is so far along its flat part that its slope is almost 0, and the neuron barely learns.
- Example: `sigmoid(10) ≈ 0.99995`, where the slope is only about 0.000045.

**Vanishing gradient**: gradients shrinking towards 0 as they pass back through many layers.
- Example: sigmoid's slope is at most 0.25, so ten layers contribute at most `0.25¹⁰ ≈ 0.000001`.

## 6. Mean, variance, distributions

The examples use `2, 4, 4, 4, 5, 5, 7, 9`.

**Mean** (`mean`): the sum divided by the count. It is the balance point of the data, and outliers pull it.
- Example: `40 / 8 = 5`

**Variance** (`variance`): the average squared distance from the mean. Bigger means more spread out.
- Example: the squared distances add up to 32, so the variance is `32 / 8 = 4`.

**Standard deviation** (`std`): the square root of the variance, back in the data's own units.
- Example: `sqrt(4) = 2`

**Population and sample**: a population is everything you care about, and a sample is the part you measured. To estimate the population's variance from a sample, divide by `n - 1` (`sample=True`).
- Example: treated as a sample, the variance is `32 / 7 ≈ 4.57`.

**ddof**: the number subtracted from `n` when dividing. NumPy's `std()` and `var()` use `ddof=0` by default, and pandas uses `ddof=1`.
- Example: `np.std(data)` is 2.0 and `np.std(data, ddof=1)` is about 2.138.

**Standard error**: how much an average would typically vary if you collected a new sample. It shrinks as `n` grows, while the standard deviation does not.
- Formula: `SE = s / sqrt(n)`
- Example: with `s = 40`, 400 samples give `40 / 20 = 2` and 1600 samples give `40 / 40 = 1`. Half the error needs 4 times the data.

**Running mean** (`running_mean`): the average of the first 1, 2, 3, ... values. It settles towards the true mean as `n` grows, which is called the law of large numbers.
- Example: `2, 4, 9` gives `2, 3, 5`.

**Outlier**: a value far from the rest.
- Example: in `10, 12, 11, 90`, the outlier is 90.

**Distribution**: which values are possible and how likely each one is.
- Example: a fair coin is heads with probability 0.5 and tails with probability 0.5.

**Uniform distribution** (`uniform_die`): every outcome is equally likely.
- Example: each face of a fair die has probability 1/6, and the mean is 3.5.

**Bernoulli distribution** (`bernoulli`): one yes/no event, 1 with probability `p` and 0 otherwise. The mean is `p` and the variance is `p(1 - p)`.
- Example: with `p = 0.3`, the mean is 0.3 and the variance is `0.3 * 0.7 = 0.21`.

**Normal distribution** (`normal`): the bell curve. Most values are near the mean and few are far away. It is fully described by its mean `μ` and standard deviation `σ`.
- Example: test scores with `μ = 70` and `σ = 10`.

**Exponential distribution**: values from 0 upwards, where small ones are common and large ones are rare. Often used for waiting times and delays.
- Example: `simulate_delivery_times` adds a delay averaging 20 minutes to about 10% of trips.

**Skew**: when one tail is longer than the other. Right-skewed data has a long tail of high values, which usually pulls the mean above the median.
- Example: delivery times with mean 55 and median 47 are probably right-skewed, because of a few very late trips.

**68-95-99.7 rule** (`within`): in a normal distribution, about 68% of values lie within 1σ of the mean, 95% within 2σ and 99.7% within 3σ.
- Example: about 95% of those test scores are between 50 and 90.

**Histogram** (`histogram`): a chart that splits values into ranges, called bins, and counts each one. It shows the shape of the data.
- Example: `1, 2, 2, 3, 3, 3` has counts 1, 2 and 3 for the values 1, 2 and 3.

**Random seed**: a starting number that makes random results repeatable.
- Example: `random.seed(0)` gives the same "random" values on every run.

## 7. Typical values and losses

The examples use delivery times `10, 12, 13, 14, 15, 16, 17, 18, 20, 25, 60`.

**Median**: the middle value once sorted. Outliers barely affect it. With an even count, average the middle two.
- Example: the 6th of 11 values is 16. The mean is 20, pulled up by the 60.

**90th percentile, p90**: the value that about 90% of cases are at or below.
- Example: `0.9 * 11 = 9.9`, rounded up to the 10th value, is 25. Some tools interpolate and give a slightly different answer.
- For skewed data, report the median and p90. The mean alone hides the slow tail.

**Constant guess** (`constant_guess_losses`): using one number as the prediction for every case. Trying many guesses shows which typical value each loss prefers.
- Example: in `delivery_times.py`, MSE is lowest at the mean (31.9) and MAE at the median (30.6).

**Squared loss**: `(actual - guess)²`. Big misses cost far more than small ones. Its average is MSE. The best single guess is the **mean**.
- Example: a miss of 2 costs 4, and a miss of 10 costs 100. The best guess is 20.

**Absolute loss**: `|actual - guess|`. Cost grows in step with the miss. Its average is MAE, mean absolute error. Rare huge values pull it around less than MSE. The best single guess is the **median**.
- Example: a miss of 2 costs 2, and a miss of 10 costs 10. The best guess is 16.

**Pinball loss** (not in code yet): charges different amounts for guessing too low and too high. With `q = 0.9`, the best single guess is the **p90**.
- Example: guessing 10 too low costs `0.9 * 10 = 9`, and 10 too high costs `0.1 * 10 = 1`. The best guess is 25.

## 8. Exponentials, logs and softmax

The examples use logits `[2.0, 1.0, 0.1]` for the words cat, dog, car.

**Exponential**: `e^x`, where `e ≈ 2.718`. It turns any number into a positive one and keeps the order.
- Example: `e^(-2) ≈ 0.135`, `e^0 = 1`, `e^2 ≈ 7.389`

**Logarithm, log**: undoes the exponential, so `log(e^x) = x`. It only accepts positive numbers, and it turns products into sums.
- Formula: `log(a * b) = log(a) + log(b)`
- Example: `log(1) = 0` and `log(0.01) ≈ -4.605`

**Log-probability** (`sequence_log_prob`): the log of a probability. It is 0 for a certain event and negative otherwise, so closer to 0 is more likely. Add log-probabilities instead of multiplying probabilities.
- Example: two tokens with probability 0.01 each give `-4.605 + -4.605 = -9.21`, the log of 0.0001.

**Underflow**: a number too close to 0 for a float, so it becomes 0.0.
- Example: 1,000 probabilities of 0.01 multiply to `0.0`, while their logs add up to `-4605.17`.

**Overflow**: a number too large for a float, so numpy gives `inf`.
- Example: `np.exp(1000)` is `inf`.

**nan**: "not a number", the result of an undefined calculation.
- Example: `inf / inf` and `0 / 0` in numpy. `naive_softmax([1000, 999, 998])` gives all `nan`.

**Logit**: a raw score from a model, before softmax. It can be any number, and only the gaps between logits matter to softmax.
- Example: `[2.0, 1.0, 0.1]` and `[102.0, 101.0, 100.1]` give the same probabilities.

**Softmax** (`softmax`): turns logits into probabilities that are positive and add up to 1.
- Formula: `softmax(z)_i = e^(z_i) / sum(e^(z_j))`
- Example: `7.389 / (7.389 + 2.718 + 1.105) = 0.659` for cat. All three are `[0.659, 0.242, 0.099]`.

**Stable softmax**: subtract the largest logit, `m`, before exponentiating. The answer is the same, but nothing overflows.
- Formula: `e^(z_i - m) / sum(e^(z_j - m))`
- Example: `[1000, 999, 998]` becomes `[0, -1, -2]`, giving `[0.665, 0.245, 0.090]`.

**Temperature**: a number that divides the logits before softmax. Below 1 sharpens the probabilities, above 1 flattens them, and the ranking stays the same.
- Example: cat has probability 0.659 at `T = 1`, 0.864 at `T = 0.5` and 0.502 at `T = 2`.

**Batch axis**: the direction softmax adds along. With one example per row, use `axis=-1` so that each row adds up to 1.
- Example: a batch of shape `(2, 3)` is 2 examples with 3 logits each.

**Log-softmax** (`log_softmax`): the log of softmax, computed straight from the logits. This avoids `log(0)` when a probability rounds to 0.
- Formula: `(z_i - m) - log(sum(e^(z_j - m)))`
- Example: `[1000, 0]` gives `[0, -1000]`, while `log(softmax(z))` gives `[0, -inf]`.

**Cross-entropy** (`cross_entropy`): the classification loss, minus the log-probability of the correct answer `y`. Confident wrong answers cost a lot.
- Formula: `L = -log softmax(z)_y`
- Example: `-log(0.659) = 0.417` if cat is correct, and 2.317 if car is correct.

**One-hot vector**: 1 at the correct answer and 0 everywhere else.
- Example: car is the third word, so it is `[0, 0, 1]`.

**Cross-entropy gradient** (`cross_entropy_grad`): the slope of the loss for each logit, which is predicted minus actual. It always adds up to 0.
- Formula: `dL/dz = softmax(z) - onehot(y)`
- Example: if car is correct, `[0.659, 0.242, 0.099] - [0, 0, 1] = [0.659, 0.242, -0.901]`

## 9. Anomaly detection

**Anomaly**: a value far from what recent history predicts.
- Example: request latency steady around 100 ms, then one request at 180 ms.

**Trailing window** (`window`): the `w` values just before point `i`. Point `i` itself is left out, so a spike can't widen its own standard deviation.
- Example: in `[10, 11, 9, 12]` with `w = 3`, the window for `12` is `[10, 11, 9]`.

**Rolling z-score** (`zscores`): how many standard deviations a point sits from the mean of its trailing window.
- Formula: `z_i = (x_i - mean(window)) / std(window)`
- Example: window `[10, 11, 9]` has mean 10 and std 0.816, so `12` scores `2 / 0.816 = 2.45`.

**Threshold** (`k`): flag a point when `|z| > k`. Lower `k` flags more, higher flags less. Using `|z|` catches drops as well as spikes.
- Example: with `k = 3`, plain normal noise is flagged only about 0.27% of the time.

**False alarm** (false positive): a normal point that gets flagged. **Missed anomaly** (false negative): a real anomaly that doesn't.
- Example: the demo catches all 10 injected spikes and raises 9 false alarms in about 1,940 normal points (0.46%).

**Cumulative sum trick**: the sum of any window is a difference of two running totals, so every window costs the same, however wide. That makes the whole pass O(n) instead of O(n × window).
- Formula: `c = [0, x0, x0+x1, ...]`, then `sum(x[i-w:i]) = c[i] - c[i-w]`
- Example: `x = [1, 2, 3, 4]`, `c = [0, 1, 3, 6, 10]`, so `x[1:3]` sums to `c[3] - c[1] = 6 - 1 = 5`.

**Catastrophic cancellation**: subtracting two nearly equal large numbers wipes out most of the digits. It's why `variance = mean(x²) - mean(x)²` fails on raw data.
- Example: values `1e9 ± 1` give squares near `1e18`, where a float can't see a difference of 1. Subtract the mean first and the numbers stay small.

**Overflow in squares**: values beyond about `1e154` become `inf` when squared, and the maths after that quietly gives `nan`. Scaling every value by the same power of 2 first is exact and leaves every z-score unchanged.
- Example: `(1e200)²` is `inf`. A 50% jump after flat values of `1e200` went unflagged until the scaling was added.

## 10. Classifier

**Classification**: choosing one class out of a fixed set, as opposed to predicting a number (regression).
- Example: an 8×8 image goes in, and one digit out of 0..9 comes out.

**Hidden layer**: a layer between the input and the output. Its outputs are internal features, not answers.
- Example: `64 → 32 → 10` has one hidden layer of 32 relu neurons.

**He initialisation** (`init`): random starting weights with std `sqrt(2 / n_in)`. Activations then keep about the same size through relu layers, instead of shrinking or blowing up.
- Example: 64 inputs give std `sqrt(2 / 64) = 0.177`.

**Batch cross-entropy**: the mean of the per-example cross-entropy. The gradient is divided by `n` as well, because the loss is a mean.
- Formula: `dL/dZ = (softmax(Z) - onehot(y)) / n`
- Example: with 1,437 training images, each row of `probs - onehot` is divided by 1,437.

**Accuracy** (`accuracy`): the share of predictions that are correct.
- Example: 354 right out of 360 test images is `0.983`.

**Baseline**: the score from guessing without a model, such as always predicting the most common class. A model is only useful if it clearly beats this.
- Example: always guessing the most common digit scores `0.108`. The model scores `0.983`.

**Overfitting**: learning the training data's quirks instead of the pattern, which shows up as a train score much better than the test score.
- Example: train `0.994` against test `0.983` is a small gap. Train `1.00` against test `0.70` would be overfitting.

**Confusion matrix**: counts of `[true class, predicted class]`. Correct answers sit on the diagonal, and every other cell is one kind of mistake.
- Example: the busiest off-diagonal cell is "1 read as 4", once.

**Inference**: using a trained model, which means a forward pass only, with no gradients and no training.
- Example: the API loads the saved weights once and runs one `forward()` per request.

**Confidence threshold** (`UNSURE_BELOW`): below a set top probability, the answer is marked unsure and handed to a person. Softmax always picks some class, even for garbage input.
- Example: a blank image comes out as digit 4 with probability 0.24, so `unsure` is `true`.

**Distribution shift**: real inputs differ from the training data, so accuracy drops, often without any error.
- Example: the net was trained on clean, centred 8×8 scans. Phone photos of handwriting score lower until they are cropped, centred, shrunk and scaled the same way.

## 11. Serving a model over an API

**Endpoint**: an HTTP method plus a path that does one job.
- Example: `POST /classify` takes an image and returns a digit.

**Request and response body**: the JSON sent to and returned from an endpoint.
- Example: `{"pixels": [64 numbers]}` in, and `{"digit": 3, "probability": 0.9996, ...}` out.

**Status code**: a number that says how the request went: `200` ok, `401` no or wrong key, `405` wrong method, `413` body too large, `422` input failed validation.
- Example: `{"pixels": [1, 2]}` gets `422`, because 64 values are required.

**Schema validation** (`api/schemas/`): rules the input must pass before any code runs, such as types, lengths and ranges. pydantic checks them.
- Example: a pixel of `17` is rejected, because the allowed range is 0..16.

**Strict mode**: no type coercion. A string or a boolean is not a number, and unknown fields are errors.
- Example: `"3"`, `true` and `{"windw": 10}` are all rejected. The last one would otherwise have run silently with the default window of 50.

**API key**: a long random secret the client sends in a header (`X-API-Key`) to prove it is allowed in.
- Example: `secrets.token_urlsafe(32)` gives 43 random characters.

**Constant-time comparison** (`secrets.compare_digest`): comparing secrets in a way that takes the same time wherever they differ, so response timing doesn't reveal how much of a guess was right.
- Example: `==` stops at the first wrong character, so a guess with the right first character answers slightly later.

**Fail closed**: when a security setting is missing, refuse to run rather than run unprotected.
- Example: with no `API_KEY`, or one under 32 characters, the server won't start.

**Middleware** (`guard`): code that runs on every request before the route. It is the place for checks that must happen before any work, such as reading the body.
- Example: `guard` returns `401` for a missing key before the JSON body is parsed.

**HTTPS / TLS**: encrypts traffic between the client and the server, so the key and the data can't be read in transit. It needs a certificate, and a **self-signed certificate** is fine for local testing.
- Example: `uvicorn ... --ssl-keyfile key.pem --ssl-certfile cert.pem`.

**Liveness check** (`/health`): an open endpoint that only says the server is up. Load balancers call it.
- Example: `GET /health` returns `{"status": "ok"}`.

**Layers** (`routes → controllers → services`): routes handle the URL and auth, controllers turn the request into the response, and services hold the model. Each layer only calls the one below it.
- Example: `POST /classify` goes from `routes/classify.py` to `controllers/classify.py` to `services/classifier.py` to `apps/classify.py`.

**Event loop, thread pool and workers**: one server process answers many requests on one event loop. A plain `def` endpoint runs its maths in a thread pool, off the loop. Parsing the JSON body still happens on the loop, so a huge body pauses every other request in that process. `--workers 4` starts 4 processes, so the other 3 keep answering.
- Example: during a 1,000,000-value `/anomaly` request (0.6 s), `/health` on the same single process waited up to 450 ms.

**Enum field** (`Literal`): a text field that only accepts values from a fixed list. A typo is a `422`, not a value the model has never seen.
- Example: `/delivery/v2` with `"zone": "centr"` gets `422`. Without the list, one-hot encoding would quietly turn it into all zeros and the model would still answer.

**Optional field**: a field that may be left out or sent as `null`, meaning "not known". The model must have been trained to handle missing values in the same way.
- Example: `/delivery/v2` without `weight_kg` gets the training median weight plus `weight_missing = 1`, exactly as a missing weight was handled in training.

**Model file (serialisation)**: the trained model written to disk, so the server loads it at startup instead of training. Weights alone can go in `.npz`; a library model with its settings goes in a `pickle`.
- Example: `apps/delivery_v2_model.pkl` is 240 KB: the boosting model plus the training statistics (fill values, means, stds, categories).

**Unpickling runs code**: loading a pickle can run any code the file asks for, so only load files your own training wrote. It must also be loaded by the same library version that saved it.
- Example: the server loads the `.pkl` baked into the image, never one from a request. `scikit-learn==1.10.0` is pinned once, in `requirements-server.txt`.

**Training–serving skew**: the server prepares inputs slightly differently from training, so the model gets numbers it never learnt from and is quietly wrong. Fix: both call the same function.
- Example: `weekday` read from a CSV as the string `"4"` matches no column in `one_hot(..., range(7))`, so the model sees no weekday at all. The API and the training asserts both call `delivery_v2.predict_minutes`, and a test checks they agree to 0.1 min.

## 12. Delivery-time net

**Regression net**: a net that predicts a number rather than a class. It has one output, no softmax and an MSE loss.
- Example: distance, traffic and hour go in, and minutes come out.

**Parameter count**: add `in * out + out` for each layer.
- Example: `3 → 16 → 1` has `3*16 + 16 + 16*1 + 1 = 81` parameters, so the backward pass returns 81 gradients.

**Training loop** (`train`): forward, loss, backward, update, then repeat. Each pass through it is one step.
- Example: `apps/train.py` takes 3,000 steps, and each step updates all 81 parameters once.

**Full-batch gradient descent**: every step uses every training row. It suits data that fits in one matmul. Minibatches are for data that doesn't.
- Example: all 1,600 training deliveries go through each step.

**MSE gradient for a batch**: the slope of the loss with respect to each prediction. Divide by `n` because the loss is a mean.
- Formula: `dL/dP = 2 * (P - y) / n`
- Example: predictions `[3, 5]` and targets `[2, 7]` give `2 * [1, -2] / 2 = [1, -2]`.

**ReLU gradient**: ReLU passes the incoming gradient through where `z > 0` and blocks it where `z ≤ 0`.
- Formula: `dZ = dH * (Z > 0)`
- Example: `Z = [-1, 2]` and `dH = [0.5, 0.5]` give `dZ = [0, 0.5]`.

**Standardised target**: the target is scaled like the inputs, so the net predicts z-scores. Undo the scaling to get the real units back.
- Formula: `minutes = z * std + mean`
- Example: with mean 40 and std 20, a prediction of `0.5` means `0.5 * 20 + 40 = 50` minutes.

**RMSE, root mean squared error**: the square root of the MSE, which puts the error back in the target's units.
- Example: test MSE `0.022` on standardised minutes with std `20.56` gives `sqrt(0.022) * 20.56 ≈ 3.05` minutes.

**Noise floor**: the error no model can get below, because the noise in the data is random.
- Example: the simulated noise has std 2 minutes, so a test RMSE of 3.05 is close to the best possible.

**Loss curve**: train and test loss plotted at every step. Both should fall together. If test turns upward while train keeps falling, the net is overfitting.
- Example: `assests/train_loss.png`, where both curves end at `0.022`.

**Generalisation gap**: test loss minus train loss. A small gap means the net learned the pattern, not just the training rows.
- Example: `0.022 - 0.022 ≈ 0`. The script fails if the gap is above `0.05`.

## 13. Semantic search

**Keyword search**: match the words of the question against the words of the text. It misses answers that use different words.
- Example: "how do I measure angle between vectors" shares no word with the Cosine similarity entry, which says "directions" and "perpendicular".

**Semantic search** (`Index.search`): embed the question and every entry with the same model, then return the entries whose embeddings point the closest way. Meaning counts, not shared words.
- Example: the angle question returns Angle, Euclidean distance and Cosine similarity as the top 3.

**Sentence embedding model**: a trained net that turns a whole sentence into one vector. `all-MiniLM-L6-v2` gives 384 numbers per text and runs locally.
- Example: each glossary entry becomes one row of `M`, so `k` entries give shape `(k, 384)`.

**Chunking** (`entries`): splitting a document into the pieces that get one embedding each. Too big blurs topics together, and too small loses context.
- Example: one chunk per bold term, with its example lines, and its section name in front (`"Vectors. **Angle** ..."`).

**Normalise once** (`normalise_rows`): divide every row of `M` by its length when building the index. Then each cosine is a plain dot product, and one `M @ q` scores every entry.
- Example: row `[3, 4]` becomes `[0.6, 0.8]`. Against the unit query `[1, 0]`, `M @ q` gives `0.6`, the same as the full cosine formula.

**Top-k**: the `k` best scores, best first.
- Example: scores `[0.2, 0.9, 0.5]` with `k = 2` return entries 1 and 2, in that order.

**Similarity score**: the cosine between question and entry. It ranks entries for one question, but a score of 0.5 doesn't mean the same thing for every question.
- Example: the overfitting question's best match scores 0.53, and the softmax question's best match scores 0.36. Both are right.

## 14. Recommendation engine

**Recommender system**: predicts how much a user will like items they haven't seen yet, then shows the best ones first.
- Example: `POST /recommend {"user": 0}` returns the 10 items user 0 is predicted to rate highest, out of the ones they haven't rated.

**Ratings matrix**: one row per user, one column per item, each cell a rating. Almost every cell is empty, because each user rates only a few items.
- Example: 2,000 users × 1,000 items is 2,000,000 cells, and only 100,000 (5%) are known.

**Sparse storage** (`simulate`): keep only the known cells, as three arrays (user, item, rating), instead of the whole grid. Work per step then grows with the number of ratings, not users × items.
- Example: user 3 gave item 7 a 4.5, and user 9 gave item 2 a 3: `u = [3, 9]`, `i = [7, 2]`, `r = [4.5, 3]`. At 50,000 × 10,000 a dense grid is 500,000,000 cells; 1,000,000 ratings stay 1,000,000 entries.

**Matrix factorisation**: approximate the ratings matrix as `U @ Vᵀ`, one short vector per user (`U`) and per item (`V`). Learned only from the known cells, it fills in the empty ones.
- Example: with `k = 8`, the 2,000 × 1,000 grid becomes `U (2000, 8)` and `V (1000, 8)`: 24,000 numbers instead of 2,000,000.

**Latent factors**: the `k` numbers in each user and item vector. Nobody labels them. Training finds whatever directions explain the ratings, often something like genres.
- Example: the model is never told item genres, yet the most similar item shares the genre 100% of the time.

**Global mean** (`mu`): the average of all training ratings. Every prediction starts from it.
- Example: ratings `[4, 2, 3]` give `mu = 3`.

**User and item bias** (`bu`, `bi`): one learned number per user (harsh or generous) and per item (good or bad overall), added before the taste match.
- Example: a user who rates everything 0.5 above average has `bu ≈ 0.5`.

**Predicted rating** (`predict`): mean, plus both biases, plus how well the user's taste vector matches the item's vector.
- Formula: `mu + bu[u] + bi[i] + U[u] · V[i]`
- Example: `mu = 3`, `bu = 0.5`, `bi = -0.2`, `U[u] = [1, 0]`, `V[i] = [0.8, 0.3]` give `3 + 0.5 - 0.2 + 0.8 = 4.1`.

**L2 regularisation** (`lam`): adds `lam × (sum of squared weights)` to the loss, so weights only grow large when the data really demands it. It stops users with few ratings from being memorised.
- Example: weights `[3, 4]` with `lam = 0.05` add `0.05 × (9 + 16) = 1.25` to the loss.

**Scatter-add** (`np.add.at`, `np.bincount`): each rating's gradient is added to the row of its user and its item. A user with 3 ratings collects 3 contributions. `np.add.at` adds repeated indices correctly, `g[u] += x` doesn't.
- Example: `g = [0, 0]`, users `[0, 0, 1]`, values `[1, 2, 5]`: `np.add.at` gives `[3, 5]`, while `g[u] += x` gives `[2, 5]`, because the second write to row 0 overwrites the first.

**Early stopping** (`patience`): watch the validation error after every step, keep the best weights seen so far, and stop once it hasn't improved for `patience` steps.
- Example: validation RMSE bottomed out at 0.385, stayed flat for 50 steps, and training stopped at step 345.

**Cold start** (`cold_start`): a user with no ratings has no trained taste vector, so there's nothing personal to go on. Fall back to the best items overall, `mu + bi`.
- Example: `POST /recommend {}` returns the highest-bias items with `"cold_start": true`.

**Already-seen filter**: items the user has already rated are ruled out before picking, so nothing is recommended twice. In code their predicted rating is set to `-inf`.
- Example: predicted ratings `[4.1, 3.9, 4.5]`, and the user already rated item 2. It becomes `-inf`, so the best pick is item 0.

**Item similarity** (`similar`): the cosine between two rows of `V`. Items liked by the same people end up pointing the same way.
- Example: `V[0] = [1, 0]` and `V[1] = [1, 1]` give `0.707`.

**Partial sort** (`top_n`, `np.argpartition`): find the `n` best out of many without sorting them all, then sort only those `n`. Cost is about `O(items)` instead of `O(items × log items)`.
- Example: the top 10 of 10,000 items sorts 10 numbers, not 10,000.

**Recall@k** (`recall_at`): of the held-out items a user liked, the share that appear in their top `k`. It grades the ranking, which is what a user actually sees, rather than the rating error.
- Example: a user liked 4 hidden items and 1 of them made the top 10: recall@10 is `1 / 4 = 0.25`.

**Popularity baseline**: show everyone the same list of best-rated items. A personal recommender has to beat it.
- Example: recall@10 is 0.054 for the model and 0.031 for the best-rated list.

## 15. Tabular regression

**Features and labels**: features are the inputs a model sees, and the label is the answer it learns to predict. Supervised learning means every training row has its label.
- Example: distance, zone, hour, weekday, weight and payment are the features. Minutes from pickup to delivery is the label.

**Data cleaning** (`clean`): dropping rows whose label is impossible, before training. They're recording errors, not hard cases, and squared error lets one of them swamp thousands of normal rows.
- Example: a 3-day "delivery" (an order never closed) is 4,320 minutes, so a model predicting 30 misses by 4,290. Squared, that one miss outweighs 20,000 rows that miss by 30 minutes.

**One-hot encoding** (`one_hot`): one 0/1 column per category, so the model gets no fake order. Coding zones as 0, 1, 2 would claim zone 2 is "twice" zone 1.
- Example: payments `[card, cash, wallet]`. "cash" becomes `[0, 1, 0]`. A category never seen in training becomes `[0, 0, 0]`.

**Missing indicator** (`weight_missing`): fill a missing value with the training median, and add a 0/1 column saying it was missing. The model can then learn whether being missing matters.
- Example: weights `[2, NaN, 4]` become `[2, 3, 4]` plus a missing column `[0, 1, 0]`.

**Cyclical encoding**: turn hour of day into `sin` and `cos` of `2π · hour / 24`, so the end of the day sits next to the start.
- Example: 23:00 and 01:00 are 22 apart as plain numbers. As `(sin, cos)` they are `(-0.26, 0.97)` and `(0.26, 0.97)`, close together.

**Per-group baseline**: predict the training median of the row's group instead of one number for everyone. It's a fairer bar to beat than the overall median.
- Example: median 39 min in the centre and 24 min in the suburbs. A suburb order gets a guess of 24.

**Ridge regression**: linear regression plus L2 regularisation, with the strength `alpha` picked on the validation set. It helps when there are few rows or many columns.
- Example: with 30,000 rows and ~20 columns, alpha 10 gives the same MAE as plain linear regression, 5.48. There's nothing to overfit.

**Gradient-boosted trees** (`HistGradientBoostingRegressor`): a sum of small decision trees, each fitted to the errors left by the trees before it. Trees split on thresholds, so they find interactions and step changes that one weight per feature can't.
- Example: rush hour adds more time in the centre than in the suburbs. Linear regression stops at 5.48 MAE and boosting gets 4.15.

**Interaction**: one feature's effect depends on another's. A linear model adds effects up, so it can't represent it without a hand-made product column.
- Example: rush hour adds 15 min in the centre (`10 × 1.5`) and 4 min in the suburbs (`10 × 0.4`).

**Time-based split** (`time_split`): train on older rows and test on the newest, the way a model runs in production. A random split lets the model see the future.
- Example: months 1–8 train, 9–10 validation, 11–12 test.

**Final fit**: once the splits have picked the model and its settings and measured it, train once more on all the rows for serving. The test score stays the one measured before.
- Example: `fit_final` trains boosting on all 12 months with lr 0.1, so the served model has seen the newest, slowest months the time split held back.

**Drift**: the data changes over time, so a model trained on the past is off on the present. Only a time-based split shows it.
- Example: delivery times creep up 1% a month. On the newest months, boosting's predictions come out 2.28 min too low.

**Mean error (prediction bias)**: the average of `actual - predicted`. Near 0 means misses cancel out; far from 0 means the model is wrong in one direction. MAE can stay flat while this moves, so check both.
- Example: misses `[+3, -3]` give mean error 0 and MAE 3. Misses `[+3, +3]` give mean error 3 and MAE 3.

**Learning-rate limit**: gradient descent is stable only while `lr < 2 / (steepest curvature of the loss)`. Unscaled columns make the loss steeper, so the same lr diverges.
- Example: steepest curvature 3.6 for standardised features, 88.8 for raw kg and km. The limits are about 0.55 and 0.023, so lr 0.1 works only on the scaled ones.
