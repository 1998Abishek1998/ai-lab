"""Digit classifier: 64 -> 32 -> 10 net, relu hidden layer, softmax output.

Run:  python3 -m apps.classify
Data: sklearn's bundled 8x8 digits (1,797 images, no download needed).
"""
from pathlib import Path

import numpy as np

from utils.gradients import numerical_gradient
from utils.softmax import log_softmax, softmax


# ============================================================
# Part 1: the net
# ============================================================
#   Z1 = X @ W1 + b1      (n, 64) @ (64, h) -> (n, h)
#   H  = relu(Z1)
#   Z2 = H @ W2 + b2      (n, h) @ (h, 10)  -> (n, 10)   logits
#   L  = mean over rows of -log_softmax(Z2)[y]

def init(n_in, n_hidden, n_out, rng):
    # He init: keeps relu activations from shrinking or blowing up layer to layer
    return {
        "W1": rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)),
        "b1": np.zeros(n_hidden),
        "W2": rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_out)),
        "b2": np.zeros(n_out),
    }


def forward(p, X):
    Z1 = X @ p["W1"] + p["b1"]
    H = np.maximum(Z1, 0)
    return H @ p["W2"] + p["b2"], (X, Z1, H)


def loss(p, X, y):
    logits, _ = forward(p, X)
    return -log_softmax(logits)[np.arange(len(y)), y].mean()


def backward(p, X, y):
    """Gradient of the mean cross-entropy for every parameter, by chain rule."""
    logits, (X, Z1, H) = forward(p, X)
    n = len(y)
    dZ2 = softmax(logits)
    dZ2[np.arange(n), y] -= 1          # probs - one_hot
    dZ2 /= n                           # loss is a mean over n rows
    dH = dZ2 @ p["W2"].T
    dZ1 = dH * (Z1 > 0)                # relu passes slope 1 where z > 0, else 0
    return {
        "W2": H.T @ dZ2, "b2": dZ2.sum(axis=0),
        "W1": X.T @ dZ1, "b1": dZ1.sum(axis=0),
    }


def predict(p, X):
    return forward(p, X)[0].argmax(axis=1)


def predict_proba(p, X):
    """(n, 10) probabilities, each row sums to 1."""
    return softmax(forward(p, X)[0])


def accuracy(p, X, y):
    return (predict(p, X) == y).mean()


# ============================================================
# Part 2: training
# ============================================================

def train(X, y, X_test, y_test, hidden=32, lr=0.5, steps=500, seed=0, log_every=100):
    """Full-batch gradient descent. 1,437 rows fit in one matmul, so no minibatches."""
    p = init(X.shape[1], hidden, int(y.max()) + 1, np.random.default_rng(seed))
    for step in range(steps + 1):
        if log_every and step % log_every == 0:
            print(f"step {step:4d}  train loss {loss(p, X, y):.3f}  test loss {loss(p, X_test, y_test):.3f}")
        if step < steps:
            for k, g in backward(p, X, y).items():
                p[k] -= lr * g
    return p


WEIGHTS = Path(__file__).with_name("classify_weights.npz")


def save(p, path=WEIGHTS):
    np.savez(path, **p)


def load(path=WEIGHTS):
    """Trained weights. Train once with `python3 -m apps.classify`, then serve from this file."""
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def split(X, y, test=0.2, seed=0):
    """Shuffle, then cut. Data is often stored in some order (by class, time or source), and a plain cut would carry that order into the test set."""
    idx = np.random.default_rng(seed).permutation(len(y))
    cut = int(len(y) * (1 - test))
    return X[idx[:cut]], y[idx[:cut]], X[idx[cut:]], y[idx[cut:]]


# ============================================================
# Demo and checks
# ============================================================

if __name__ == "__main__":
    from sklearn.datasets import load_digits  # training only: the server never imports sklearn
    digits = load_digits()
    X = digits.data / 16.0   # pixels 0..16 -> 0..1, same scale for every input
    y = digits.target
    X_train, y_train, X_test, y_test = split(X, y)
    print(f"train {X_train.shape}  test {X_test.shape}  classes {len(set(y))}")

    # gradient check on a tiny net: hand-written backward vs finite differences
    rng = np.random.default_rng(1)
    small = init(64, 4, 10, rng)
    Xs, ys = X_train[:5], y_train[:5]
    shapes = {k: v.shape for k, v in small.items()}
    flat = np.concatenate([v.ravel() for v in small.values()])

    def unflatten(w):
        out, i = {}, 0
        for k, s in shapes.items():
            size = int(np.prod(s))
            out[k] = np.asarray(w[i:i + size]).reshape(s)
            i += size
        return out

    numeric = np.array(numerical_gradient(lambda w: loss(unflatten(w), Xs, ys), list(flat)))
    hand = np.concatenate([backward(small, Xs, ys)[k].ravel() for k in shapes])
    rel = np.abs(hand - numeric).max() / max(np.abs(hand).max(), np.abs(numeric).max())
    print(f"gradient check: relative error {rel:.1e}")
    assert rel < 1e-6, "backward() disagrees with finite differences"

    # train and evaluate
    p = train(X_train, y_train, X_test, y_test)
    train_acc, test_acc = accuracy(p, X_train, y_train), accuracy(p, X_test, y_test)
    guess = np.bincount(y_train).max() / len(y_train)  # always predict the most common digit
    print(f"accuracy  train {train_acc:.3f}  test {test_acc:.3f}  guessing {guess:.3f}")

    # which mistakes: confusion[true, predicted]
    confusion = np.zeros((10, 10), dtype=int)
    np.add.at(confusion, (y_test, predict(p, X_test)), 1)
    np.fill_diagonal(confusion, 0)
    t, pr = np.unravel_index(confusion.argmax(), confusion.shape)
    print(f"most common mistake: {t} read as {pr} ({confusion[t, pr]} times)")

    assert test_acc > 0.9, "test accuracy must be clearly above guessing"
    assert train_acc - test_acc < 0.05, "big train/test gap means overfitting"

    # only a model that passed the checks gets saved for serving
    save(p)
    assert accuracy(load(), X_test, y_test) == test_acc
    print(f"saved {WEIGHTS.name}")
    print("ok")
