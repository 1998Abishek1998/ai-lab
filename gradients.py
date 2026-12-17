import numpy as np


# ============================================================
# Part 1: numerical derivative by finite differences (plain Python)
# ============================================================
# f'(x) = slope of f at x = how much f changes per tiny step in x.
#   f'(x) > 0: f goes up to the right, so step left to go down.
#   f'(x) < 0: f goes down to the right, so step right.
#   f'(x) = 0: flat, a minimum (or max / saddle).
# Gradient descent: w = w - lr * f'(w). Always steps downhill.
#
# Finite difference: no calculus, just evaluate f at two nearby points
# and divide rise by run. Definition of derivative with h kept small, not -> 0.
#   forward   (f(x+h) - f(x))   / h     error ~ h      (one-sided, leans right)
#   backward  (f(x)   - f(x-h)) / h     error ~ h      (one-sided, leans left)
#   central   (f(x+h) - f(x-h)) / 2h    error ~ h^2    (symmetric, errors cancel)
# Choosing h:
#   too big:   chord misses the curve (truncation error)
#   too small: f(x+h) and f(x) agree in almost every digit, subtraction
#              leaves floating-point noise (rounding error)
#   central sweet spot ~1e-5 for float64.

def forward_diff(f, x, h=1e-5):
    return (f(x + h) - f(x)) / h


def backward_diff(f, x, h=1e-5):
    return (f(x) - f(x - h)) / h


def derivative(f, x, h=1e-5):
    """Central difference: (f(x+h) - f(x-h)) / 2h. Slope from two nearby points."""
    return (f(x + h) - f(x - h)) / (2 * h)


def gradient(f, w, h=1e-5):
    """Partial derivative per input: nudge one coordinate, hold the rest still.
    Result is a list, same length as w, pointing uphill."""
    grad = []
    for i in range(len(w)):
        up, down = list(w), list(w)
        up[i] += h
        down[i] -= h
        grad.append((f(up) - f(down)) / (2 * h))
    return grad


def descend(grad_fn, w, lr, steps):
    """Repeat w = w - lr * grad(w). Works for a number or a list."""
    for _ in range(steps):
        g = grad_fn(w)
        w = [wi - lr * gi for wi, gi in zip(w, g)] if isinstance(w, list) else w - lr * g
    return w


# ============================================================
# Part 2: training a linear model (numpy)
# ============================================================
# prediction  p = X @ w + b          X (n, d), w (d,), b scalar -> p (n,)
# loss        L = mean((p - y)**2)   one number: how wrong we are
# gradients   dL/dw = 2/n * X.T @ (p - y)    (d,)  same shape as w
#             dL/db = 2/n * sum(p - y)       scalar, same shape as b
# Chain rule: L depends on p, p depends on w. dL/dw = dL/dp * dp/dw.
#   dL/dp = 2/n (p - y),  dp/dw = X  ->  X.T @ (2/n (p - y))

def mse(X, w, b, y):
    p = X @ w + b
    assert p.shape == y.shape  # the (32,1) - (32,) broadcasting trap from matrices.py
    return np.mean((p - y) ** 2)


def mse_grad(X, w, b, y):
    err = X @ w + b - y           # (n,)
    n = len(y)
    return 2 / n * X.T @ err, 2 / n * err.sum()


def train(X, y, lr=0.1, steps=500):
    w, b = np.zeros(X.shape[1]), 0.0
    losses = []
    for _ in range(steps):
        losses.append(mse(X, w, b, y))
        gw, gb = mse_grad(X, w, b, y)
        w, b = w - lr * gw, b - lr * gb
    return w, b, losses


# ============================================================
# Part 3: optimisers, all variations on w = w - lr * grad
# ============================================================
# GD    grad from all n examples. Exact downhill, slow per step on big data.
# SGD   grad from a random minibatch. Noisy downhill, much cheaper per step.
# Adam  same minibatch grad, but each weight gets its own step:
#         m = running mean of grad      (momentum: keep rolling the same way)
#         v = running mean of grad^2    (how big this weight's grads usually are)
#         w = w - lr * m / (sqrt(v) + eps)
#       Big noisy grads get smaller steps, small steady grads get bigger ones.

def sgd(X, y, lr=0.1, steps=2000, batch=16, seed=0):
    rng = np.random.default_rng(seed)
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        i = rng.choice(len(y), batch, replace=False)
        gw, gb = mse_grad(X[i], w, b, y[i])
        w, b = w - lr * gw, b - lr * gb              # same update, smaller data
    return w, b


def adam(X, y, lr=0.01, steps=2000, batch=16, beta1=0.9, beta2=0.999, eps=1e-8, seed=0):
    rng = np.random.default_rng(seed)
    p = np.zeros(X.shape[1] + 1)                     # [w..., b] as one vector
    m, v = np.zeros_like(p), np.zeros_like(p)
    for t in range(1, steps + 1):
        i = rng.choice(len(y), batch, replace=False)
        gw, gb = mse_grad(X[i], p[:-1], p[-1], y[i])
        g = np.append(gw, gb)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g ** 2
        m_hat, v_hat = m / (1 - beta1 ** t), v / (1 - beta2 ** t)  # undo zero-start bias
        p = p - lr * m_hat / (np.sqrt(v_hat) + eps)  # w = w - lr * (rescaled grad)
    return p[:-1], p[-1]


# ============================================================
# Demo + checks
# ============================================================

if __name__ == "__main__":
    # --- derivatives ---
    f = lambda x: x ** 2                  # f'(x) = 2x
    assert abs(derivative(f, 3) - 6) < 1e-6
    assert abs(derivative(f, -2) + 4) < 1e-6   # negative slope left of the bottom
    assert abs(derivative(f, 0)) < 1e-6        # flat at the minimum

    # --- finite differences: forward vs backward vs central ---
    # x^3 at x=1: true slope 3. Forward/backward miss by ~3h, central by ~h^2.
    cube, true = lambda x: x ** 3, 3.0
    print("--- finite differences on x^3 at x=1 (true 3) ---")
    print(f"{'h':>7} {'forward err':>12} {'backward err':>13} {'central err':>12}")
    for h in [1e-1, 1e-2, 1e-3, 1e-5, 1e-8, 1e-12]:
        fe = abs(forward_diff(cube, 1, h) - true)
        be = abs(backward_diff(cube, 1, h) - true)
        ce = abs(derivative(cube, 1, h) - true)
        print(f"{h:>7.0e} {fe:>12.2e} {be:>13.2e} {ce:>12.2e}")

    # central beats one-sided at the same h
    assert abs(derivative(cube, 1, 1e-2) - true) < abs(forward_diff(cube, 1, 1e-2) - true)
    # shrinking h 10x: one-sided error shrinks ~10x, central ~100x
    assert 9 < abs(forward_diff(cube, 1, 1e-2) - 3) / abs(forward_diff(cube, 1, 1e-3) - 3) < 11
    assert 90 < abs(derivative(cube, 1, 1e-2) - 3) / abs(derivative(cube, 1, 1e-3) - 3) < 110
    # too small h: rounding noise wins, worse than a sensible h
    assert abs(derivative(cube, 1, 1e-12) - 3) > abs(derivative(cube, 1, 1e-5) - 3)

    # --- gradient: f(x, y) = x^2 + 3y  ->  [2x, 3] ---
    g = gradient(lambda v: v[0] ** 2 + 3 * v[1], [2.0, 5.0])
    assert np.allclose(g, [4, 3])

    # --- 1D descent: loss (w - 3)^2 has its bottom at w = 3 ---
    loss = lambda w: (w - 3) ** 2
    w = descend(lambda w: derivative(loss, w), w=0.0, lr=0.1, steps=100)
    print("--- 1D descent ---")
    print("w:", round(w, 4), "loss:", round(loss(w), 8))
    assert abs(w - 3) < 1e-4

    # learning rate: too small crawls, too big overshoots and blows up
    slow = descend(lambda w: derivative(loss, w), w=0.0, lr=0.001, steps=100)
    wild = descend(lambda w: derivative(loss, w), w=0.0, lr=1.1, steps=100)
    print("lr 0.001:", round(slow, 4), " lr 1.1:", f"{wild:.2e}")
    assert 0 < slow < 1          # barely moved
    assert abs(wild) > 1e6       # each step lands further away: diverged

    # --- 2D descent on a bowl: (a - 1)^2 + (c + 2)^2, bottom at (1, -2) ---
    bowl = lambda v: (v[0] - 1) ** 2 + (v[1] + 2) ** 2
    v = descend(lambda v: gradient(bowl, v), w=[5.0, 5.0], lr=0.1, steps=200)
    assert np.allclose(v, [1, -2], atol=1e-4)

    # --- linear regression: recover y = 2*x0 - 3*x1 + 0.5 from data ---
    rng = np.random.default_rng(0)
    X = rng.random((100, 2))
    y = X @ np.array([2.0, -3.0]) + 0.5

    # analytic gradient must match the numerical one: the standard sanity check
    w0, b0 = rng.standard_normal(2), 0.1
    gw, gb = mse_grad(X, w0, b0, y)
    num_gw = gradient(lambda w: mse(X, np.array(w), b0, y), list(w0))
    num_gb = derivative(lambda b: mse(X, w0, b, y), b0)
    assert np.allclose(gw, num_gw, atol=1e-6) and np.isclose(gb, num_gb, atol=1e-6)
    assert gw.shape == w0.shape   # a gradient always has its parameter's shape

    w, b, losses = train(X, y, lr=0.5, steps=2000)
    print("--- linear regression ---")
    print("w:", w.round(3), "b:", round(b, 3))
    print("loss: start", round(losses[0], 4), "-> end", f"{losses[-1]:.2e}")
    assert np.allclose(w, [2, -3], atol=1e-2) and abs(b - 0.5) < 1e-2
    assert all(a >= c for a, c in zip(losses, losses[1:]))  # never went uphill

    # --- optimisers: same target, same update rule underneath ---
    print("--- optimisers ---")
    for name, (wo, bo) in {"GD": (w, b), "SGD": sgd(X, y), "Adam": adam(X, y)}.items():
        print(f"{name:>4} w: {wo.round(3)} b: {bo:.3f} loss: {mse(X, wo, bo, y):.2e}")
        assert np.allclose(wo, [2, -3], atol=0.05) and abs(bo - 0.5) < 0.05

    print("ok")
