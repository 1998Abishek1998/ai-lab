# Glossary

Every term used in the Python files: what it means, then a small example you can check by hand.

1. [Vectors](#1-vectors) (`vectors.py`)
2. [Matrices and layers](#2-matrices-and-layers) (`matrices.py`)
3. [Derivatives and gradients](#3-derivatives-and-gradients) (`gradients.py`)
4. [Training a model](#4-training-a-model) (`gradients.py`)
5. [Chain rule and backprop](#5-chain-rule-and-backprop) (`chain_rule.py`)
6. [Mean, variance, distributions](#6-mean-variance-distributions) (`distributions.py`)
7. [Typical values and losses](#7-typical-values-and-losses) (`delivery_times.py`)
8. [Exponentials, logs and softmax](#8-exponentials-logs-and-softmax) (`softmax.py`)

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
