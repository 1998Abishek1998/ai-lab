import math

from gradients import numerical_derivative, numerical_gradient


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


def sigmoid_neuron_loss(w, b, x, y):
    return (sigmoid(w * x + b) - y) ** 2


def sigmoid_neuron_grad(w, b, x, y):
    z = w * x + b                                    # forward: store z and a
    a = sigmoid(z)
    dL_da = 2 * (a - y)                              # backward: one slope per link
    da_dz = a * (1 - a)
    dz_dw, dz_db = x, 1
    dL_dz = dL_da * da_dz                            # shared by w and b
    return dL_dz * dz_dw, dL_dz * dz_db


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
    num = numerical_gradient(lambda v: sigmoid_neuron_loss(v[0], v[1], x, y), [w, b])
    print("--- sigmoid neuron ---")
    print(f"dL/dw: hand {hand[0]:.6f}  numerical {num[0]:.6f}")
    print(f"dL/db: hand {hand[1]:.6f}  numerical {num[1]:.6f}")
    assert hand == (-0.5, -0.25)
    assert all(abs(h - n) < 1e-6 for h, n in zip(hand, num))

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
