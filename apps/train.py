"""Delivery-time net: 3 -> 16 -> 1, relu hidden layer, MSE loss, trained from scratch.

Run:  python3 -m apps.train
Data: simulated deliveries (distance, traffic, hour of day) -> minutes.
"""
from pathlib import Path

import numpy as np

from apps.classify import split
from utils.gradients import numerical_gradient
from utils.matrices import dense, relu


# ============================================================
# Part 1: data
# ============================================================

def simulate(n, rng):
    """Minutes = 10 pickup + 3 per km, slowed by traffic, +8 in rush hours, + noise.
    Traffic multiplies distance and rush hour is a bump, so a straight line can't fit it."""
    distance = rng.uniform(0.5, 15, n)          # km
    traffic = rng.uniform(0, 1, n)              # 0 empty roads .. 1 jammed
    hour = rng.uniform(0, 24, n)
    rush = np.exp(-((hour - 8.5) / 1.5) ** 2) + np.exp(-((hour - 17.5) / 1.5) ** 2)
    minutes = 10 + 3 * distance * (1 + traffic) + 8 * rush + rng.normal(0, 2, n)
    return np.column_stack([distance, traffic, hour]), minutes[:, None]


# ============================================================
# Part 2: the net
# ============================================================
#   Z1 = X @ W1 + b1      (n, 3) @ (3, 16) -> (n, 16)
#   H  = relu(Z1)
#   P  = H @ W2 + b2      (n, 16) @ (16, 1) -> (n, 1)
#   L  = mean((P - y)^2)
# parameters: 3*16 + 16 + 16*1 + 1 = 81

def init(n_in, n_hidden, rng):
    # He init, same as apps/classify.py
    return {
        "W1": rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)),
        "b1": np.zeros(n_hidden),
        "W2": rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, 1)),
        "b2": np.zeros(1),
    }


def forward(p, X):
    Z1 = dense(X, p["W1"], p["b1"])
    H = relu(Z1)
    return dense(H, p["W2"], p["b2"]), (Z1, H)


def loss(p, X, y):
    return ((forward(p, X)[0] - y) ** 2).mean()


def backward(p, X, y):
    """Gradient of the MSE for every parameter, chain rule from the loss back to W1."""
    P, (Z1, H) = forward(p, X)
    dP = 2 * (P - y) / len(y)          # d mean((P - y)^2) / dP
    dH = dP @ p["W2"].T
    dZ1 = dH * (Z1 > 0)                # relu slope: 1 where z > 0, else 0
    return {
        "W2": H.T @ dP, "b2": dP.sum(axis=0),
        "W1": X.T @ dZ1, "b1": dZ1.sum(axis=0),
    }


# ============================================================
# Part 3: training
# ============================================================

def train(X, y, X_test, y_test, hidden=16, lr=0.05, steps=3000, seed=0):
    """Full-batch gradient descent, W -= lr * dW. Returns params and per-step losses."""
    p = init(X.shape[1], hidden, np.random.default_rng(seed))
    train_losses, test_losses = [], []
    for _ in range(steps):
        train_losses.append(loss(p, X, y))
        test_losses.append(loss(p, X_test, y_test))
        for k, g in backward(p, X, y).items():
            p[k] -= lr * g
    return p, train_losses, test_losses


# ============================================================
# Demo and checks
# ============================================================

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X, y = simulate(2000, rng)
    X_train, y_train, X_test, y_test = split(X, y)

    # standardise with train stats only: test must stay unseen
    mu, sd = X_train.mean(axis=0), X_train.std(axis=0)
    y_mu, y_sd = y_train.mean(), y_train.std()
    X_train, X_test = (X_train - mu) / sd, (X_test - mu) / sd
    y_train, y_test = (y_train - y_mu) / y_sd, (y_test - y_mu) / y_sd
    print(f"train {X_train.shape}  test {X_test.shape}")

    # gradient check: all 81 hand-written gradients vs finite differences
    p0 = init(3, 16, np.random.default_rng(1))
    shapes = {k: v.shape for k, v in p0.items()}
    flat = np.concatenate([v.ravel() for v in p0.values()])
    assert flat.size == 81

    def unflatten(w):
        out, i = {}, 0
        for k, s in shapes.items():
            size = int(np.prod(s))
            out[k] = np.asarray(w[i:i + size]).reshape(s)
            i += size
        return out

    Xs, ys = X_train[:20], y_train[:20]
    numeric = np.array(numerical_gradient(lambda w: loss(unflatten(w), Xs, ys), list(flat)))
    hand = np.concatenate([backward(p0, Xs, ys)[k].ravel() for k in shapes])
    rel = np.abs(hand - numeric).max() / np.abs(numeric).max()
    print(f"gradient check: relative error {rel:.1e}")
    assert rel < 1e-6, "backward() disagrees with finite differences"

    # train
    p, train_losses, test_losses = train(X_train, y_train, X_test, y_test)
    tr, te = train_losses[-1], test_losses[-1]
    rmse = np.sqrt(te) * y_sd                  # back to minutes
    baseline = np.sqrt(((y_test * y_sd) ** 2).mean())   # always guess the train mean
    print(f"loss  start {test_losses[0]:.3f}  train {tr:.3f}  test {te:.3f}")
    print(f"test RMSE {rmse:.2f} min  (guessing the mean: {baseline:.2f} min)")

    assert te < test_losses[0] / 10, "test loss should fall"
    assert abs(te - tr) < 0.05, "big train/test gap means overfitting"

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(train_losses, label="train")
    ax.plot(test_losses, label="test")
    ax.set(xlabel="step", ylabel="MSE (standardised)", yscale="log", title="3 -> 16 -> 1 delivery-time net")
    ax.legend()
    out = Path(__file__).resolve().parent.parent / "assests" / "train_loss.png"
    fig.savefig(out, dpi=120)
    print(f"saved {out.name}")
    print("ok")
