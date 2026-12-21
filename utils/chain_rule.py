import math

from utils.gradients import numerical_derivative, numerical_gradient


# ============================================================
# Part 1: the rule
# ============================================================
#   d/dx f(g(x)) = f'(g(x)) * g'(x)
#
#   g(x)       inner function, runs first
#   f          outer function, runs on g's output
#   f'(g(x))   slope of outer, measured AT g(x), not at x
#   g'(x)      slope of inner, measured at x
#
# Why multiply: nudge x by a tiny dx.
#   g's output moves by   g'(x) * dx
#   f's output moves by   f'(g(x)) * (that)  =  f'(g(x)) * g'(x) * dx
# Like gears: 3x faster, then 2x faster = 6x faster.

def chain_rule(df, g, dg, x):
    """Slope of f(g(x)). f itself isn't needed, only its derivative."""
    return df(g(x)) * dg(x)


# ============================================================
# Part 2: longer chains, f3(f2(f1(x)))
# ============================================================
# One factor per function: f3'(u2) * f2'(u1) * f1'(x)
# Forward pass:  compute and remember the input to each function.
# Backward pass: multiply slopes from the output back to x.
# That is backpropagation.

def chain(layers, x):
    """layers = [(f, df), ...], innermost first. Returns (output, d output / dx)."""
    inputs = []
    for f, _ in layers:                              # forward
        inputs.append(x)
        x = f(x)
    grad = 1.0                                       # d output / d output
    for (_, df), u in zip(reversed(layers), reversed(inputs)):  # backward
        grad *= df(u)
    return x, grad


# ============================================================
# Part 3: one neuron, by hand
# ============================================================
#   z = w*x + b      dz/dw = x    dz/db = 1
#   p = tanh(z)      dp/dz = 1 - p^2
#   L = (p - y)^2    dL/dp = 2(p - y)
#
#   dL/dw = dL/dp * dp/dz * dz/dw
#   dL/db = dL/dp * dp/dz * dz/db
# First two factors are shared: compute once (dL_dz), reuse.

def neuron_loss(w, b, x, y):
    return (math.tanh(w * x + b) - y) ** 2


def neuron_grad(w, b, x, y):
    p = math.tanh(w * x + b)                         # forward
    dL_dp = 2 * (p - y)                              # backward
    dL_dz = dL_dp * (1 - p ** 2)
    return dL_dz * x, dL_dz * 1                      # dL/dw, dL/db


# ============================================================
# Part 4: same neuron with a sigmoid
# ============================================================
#   x -> z = w*x + b -> a = sigmoid(z) -> L = (a - y)^2
#
#   dL/dw = 2(a - y) * a(1 - a) * x
#           dL/da      da/dz      dz/dw
#   dL/db = 2(a - y) * a(1 - a) * 1
# Only the middle link differs from tanh: 1 - p^2 becomes a(1 - a).

def sigmoid(z):
    """Squash any number into (0, 1)."""
    return 1 / (1 + math.exp(-z))


def neuron_forward(w, b, x, y):
    """Left to right. Returns the loss and the stored values backward needs."""
    z = w * x + b
    a = sigmoid(z)
    return (a - y) ** 2, (x, y, z, a)


def neuron_backward(cache):
    """Right to left, one slope per link. Returns dL/dw, dL/db."""
    x, y, z, a = cache                               # z unused: sigmoid's slope only needs a
    dL_da = 2 * (a - y)
    da_dz = a * (1 - a)
    dz_dw, dz_db = x, 1
    dL_dz = dL_da * da_dz                            # shared by w and b
    return dL_dz * dz_dw, dL_dz * dz_db


def sigmoid_neuron_grad(w, b, x, y):
    _, cache = neuron_forward(w, b, x, y)
    return neuron_backward(cache)


# ============================================================
# Part 5: gradient check, then train
# ============================================================
# relative error = |hand - numerical| / max(|hand|, |numerical|)
# Why relative: being off by 0.001 is fine for a gradient of 1000,
# terrible for a gradient of 0.001. Dividing by size makes one threshold fit both.
#   below 1e-7   excellent
#   above 1e-4   almost always a bug

def relative_error(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-12)   # 1e-12: avoid 0/0


def train_neuron(w, b, x, y, lr=0.5, steps=200):
    losses = []
    for _ in range(steps):
        loss, cache = neuron_forward(w, b, x, y)
        dw, db = neuron_backward(cache)
        w, b = w - lr * dw, b - lr * db
        losses.append(loss)
    return w, b, losses


# ============================================================
# Your turn: replace None with the derivative, then run the file
# ============================================================

def exercise_1(x):
    """y = (5x - 2)^3"""
    return None


def exercise_2(x):
    """y = e^(x^2)"""
    return None


def exercise_3(x):
    """y = sin(x)^2      (which function is the outer one?)"""
    return None


# ============================================================
# Demo + checks
# ============================================================

if __name__ == "__main__":
    # --- y = (3x + 1)^2 at x = 1, one piece at a time ---
    g, dg = lambda x: 3 * x + 1, lambda x: 3
    f, df = lambda u: u ** 2, lambda u: 2 * u
    x = 1
    print("--- y = (3x + 1)^2 at x = 1 ---")
    print("inner value  g(x)     =", g(x))
    print("outer slope  f'(g(x)) =", df(g(x)))
    print("inner slope  g'(x)    =", dg(x))
    print("chain rule   product  =", chain_rule(df, g, dg, x))
    print("numerical check       =", round(numerical_derivative(lambda x: f(g(x)), x), 6))
    assert chain_rule(df, g, dg, x) == 24
    assert abs(numerical_derivative(lambda x: f(g(x)), x) - 24) < 1e-6

    # --- two classic mistakes ---
    print("--- mistakes ---")
    print("forgot g'(x):          ", df(g(x)), "(should be 24)")
    print("outer slope at x:      ", df(x) * dg(x), "(should be 24)")
    assert df(g(x)) != 24 and df(x) * dg(x) != 24

    # --- two links: sin(x^2)  ->  cos(x^2) * 2x, at 13 points ---
    # --- three links: exp(sin(x^2))  ->  exp(sin(x^2)) * cos(x^2) * 2x ---
    two = [(lambda x: x ** 2, lambda x: 2 * x), (math.sin, math.cos)]
    three = two + [(math.exp, math.exp)]             # one more link, one more factor
    points = [-3 + 0.5 * i for i in range(13)]       # -3, -2.5, ..., 3
    print("--- sin(x^2) and exp(sin(x^2)), chain rule vs numerical ---")
    print(f"{'x':>5} {'sin(x^2)':>10} {'error':>8} {'exp(sin)':>10} {'error':>8}")
    for x in points:
        d2, d3 = chain(two, x)[1], chain(three, x)[1]
        assert math.isclose(d2, math.cos(x ** 2) * 2 * x)
        assert math.isclose(d3, math.exp(math.sin(x ** 2)) * math.cos(x ** 2) * 2 * x)
        e2 = abs(d2 - numerical_derivative(lambda x: math.sin(x ** 2), x))
        e3 = abs(d3 - numerical_derivative(lambda x: math.exp(math.sin(x ** 2)), x))
        print(f"{x:>5.1f} {d2:>10.5f} {e2:>8.0e} {d3:>10.5f} {e3:>8.0e}")
        assert e2 < 1e-6 and e3 < 1e-6

    # --- three functions: sin(e^(2x)) ---
    layers = [(lambda x: 2 * x, lambda x: 2), (math.exp, math.exp), (math.sin, math.cos)]
    out, grad = chain(layers, 0.3)
    num = numerical_derivative(lambda x: math.sin(math.exp(2 * x)), 0.3)
    print("--- sin(e^(2x)) at x = 0.3 ---")
    print(f"chain {grad:.6f}  numerical {num:.6f}")
    assert math.isclose(out, math.sin(math.exp(0.6))) and abs(grad - num) < 1e-6

    # --- neuron: hand gradient matches the numerical one ---
    w, b, x, y = 0.5, 0.1, 2.0, -1.0
    hand = neuron_grad(w, b, x, y)
    num = numerical_gradient(lambda v: neuron_loss(v[0], v[1], x, y), [w, b])
    print("--- neuron ---")
    print(f"dL/dw: hand {hand[0]:.6f}  numerical {num[0]:.6f}")
    print(f"dL/db: hand {hand[1]:.6f}  numerical {num[1]:.6f}")
    assert all(abs(h - n) < 1e-6 for h, n in zip(hand, num))
    # one step against the gradient lowers the loss
    assert neuron_loss(w - 0.1 * hand[0], b - 0.1 * hand[1], x, y) < neuron_loss(w, b, x, y)

    # --- sigmoid neuron: z = 0, a = 0.5, so dL/dw = -1 * 0.25 * 2 = -0.5 ---
    w, b, x, y = 0.5, -1.0, 2.0, 1.0
    hand = sigmoid_neuron_grad(w, b, x, y)
    num = numerical_gradient(lambda v: neuron_forward(v[0], v[1], x, y)[0], [w, b])
    print("--- sigmoid neuron ---")
    print(f"dL/dw: hand {hand[0]:.6f}  numerical {num[0]:.6f}")
    print(f"dL/db: hand {hand[1]:.6f}  numerical {num[1]:.6f}")
    assert hand == (-0.5, -0.25)
    assert all(abs(h - n) < 1e-6 for h, n in zip(hand, num))

    # --- gradient check: relative error, right formula vs broken one ---
    print("--- gradient check ---")
    for name, h, n in zip(["dL/dw", "dL/db"], hand, num):
        print(f"{name} relative error {relative_error(h, n):.1e}")
        assert relative_error(h, n) < 1e-7
    broken = hand[0] / x                             # forgot the last link, dz/dw = x
    print(f"dL/dw without x      {relative_error(broken, num[0]):.1e}  <- caught")
    assert relative_error(broken, num[0]) > 1e-4

    # --- 200 steps using neuron_backward only, no numerical gradients ---
    w2, b2, losses = train_neuron(w, b, x, y)
    final, (_, _, _, a) = neuron_forward(w2, b2, x, y)
    print("--- training, target y = 1 ---")
    for step in [0, 10, 50, 100, 199]:
        print(f"step {step:>3}  loss {losses[step]:.6f}")
    print(f"w {w:.3f} -> {w2:.3f}  b {b:.3f} -> {b2:.3f}  a 0.500 -> {a:.3f}  loss {final:.6f}")
    assert all(p > q for p, q in zip(losses, losses[1:]))  # every step went downhill
    assert a > 0.95

    # --- self-check answers ---
    print("--- self-check ---")
    # Q1: outer u^5 -> 5u^4, inner 3x + 1 -> 3. Product: 15(3x + 1)^4
    q1 = 15 * (3 * 1 + 1) ** 4
    num = numerical_derivative(lambda x: (3 * x + 1) ** 5, 1)
    print(f"Q1: at x = 1, chain {q1}  numerical {num:.4f}")
    assert relative_error(q1, num) < 1e-7
    # Q2: a(1 - a) peaks at a = 0.5, where z = 0. Ten sigmoids: at most 0.25^10.
    slopes = [sigmoid(z / 10) * (1 - sigmoid(z / 10)) for z in range(-100, 101)]
    print(f"Q2: max slope {max(slopes)}, ten layers at best {max(slopes) ** 10:.1e}")
    assert max(slopes) == 0.25 and slopes.index(0.25) == 100   # index 100 is z = 0
    # Q3: one loss, many weights. Backward: one pass gives every gradient,
    #     because shared slopes (dL_dz) are computed once and reused.

    # --- your turn ---
    print("--- exercises ---")
    exercises = [
        (exercise_1, lambda x: (5 * x - 2) ** 3),
        (exercise_2, lambda x: math.exp(x ** 2)),
        (exercise_3, lambda x: math.sin(x) ** 2),
    ]
    for ex, fn in exercises:
        tests = [(ex(x), numerical_derivative(fn, x)) for x in (-0.5, 0.3, 1.0)]
        if any(got is None for got, _ in tests):
            result = "todo"
        elif all(abs(got - want) < 1e-4 for got, want in tests):
            result = "correct"
        else:
            result = "not yet: did you multiply by the inner derivative?"
        print(f"{ex.__name__}  {ex.__doc__}: {result}")

    print("ok")
