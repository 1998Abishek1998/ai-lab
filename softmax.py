import math

import numpy as np

from gradients import numerical_gradient


# ============================================================
# Part 1: logs turn products into sums
# ============================================================
#   log(e^x) = x                   log undoes exp
#   log(a * b) = log(a) + log(b)
#
# Multiplying many small probabilities underflows to 0.0.
# Adding their logs gives an ordinary negative number instead.

def sequence_log_prob(probs):
    """Log-probability of a whole sequence. Closer to 0 = more likely."""
    return sum(math.log(p) for p in probs)


# ============================================================
# Part 2: softmax, raw scores (logits) to probabilities
# ============================================================
#   softmax(x)_i = e^(x_i) / sum_j e^(x_j)
#
#   e^x         makes every score positive and keeps the order
#   / total     makes them add up to 1
#
# Only the gaps between logits matter: adding the same number to all of
# them changes nothing. So subtract the max first. The largest exponent is
# then e^0 = 1, which can't overflow.

def naive_softmax(x):
    """Straight from the formula. Breaks on large logits: inf / inf = nan."""
    e = np.exp(x)
    return e / e.sum()


def softmax(x, temperature=1.0):
    """Stable softmax of a 1-D array. Low temperature = sharper, high = flatter."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    x = np.asarray(x, dtype=float) / temperature
    e = np.exp(x - x.max())
    return e / e.sum()


# ============================================================
# Part 3: cross-entropy loss, straight from logits
# ============================================================
#   log softmax(x)_i = x_i - log(sum_j e^(x_j))
#   loss = -log(probability of the correct answer)
#
# Don't compute log(softmax(x)): a tiny probability can round to 0, and
# log(0) = -inf. Simplify on paper first, then compute.

def log_softmax(x):
    x = np.asarray(x, dtype=float)
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def cross_entropy(logits, target):
    """target = index of the correct answer."""
    return -log_softmax(logits)[target]


# Gradient: dL/dz = softmax(z) - onehot(y), i.e. predicted minus actual.
#   L = -z_y + log(sum_j e^(z_j))
#   d/dz_i of the first term:   -1 if i == y, else 0   (that's -onehot)
#   d/dz_i of the second term:  e^(z_i) / sum_j e^(z_j) = softmax(z)_i

def cross_entropy_grad(logits, target):
    """Slope of the loss for each logit. Always sums to 0."""
    grad = softmax(logits)
    grad[target] -= 1  # same as subtracting the one-hot vector
    return grad


# ============================================================
# Demo and checks
# ============================================================

if __name__ == "__main__":
    # Part 1: 200 tokens, probability 0.01 each
    probs = [0.01] * 200
    print("product:", math.prod(probs))
    print("log sum:", round(sequence_log_prob(probs), 2))
    assert math.prod(probs) == 0.0  # underflow: true value is 1e-400
    assert math.isclose(sequence_log_prob(probs), 200 * math.log(0.01))

    # Part 2: three words
    words = ["cat", "dog", "car"]
    logits = np.array([2.0, 1.0, 0.1])
    p = softmax(logits)
    print("\nword  logit  probability")
    for word, logit, prob in zip(words, logits, p):
        print(f"{word}   {logit:5.1f}  {prob:.3f}")
    assert np.allclose(p, [0.659, 0.242, 0.099], atol=1e-3)
    assert np.isclose(p.sum(), 1)
    assert np.allclose(p, naive_softmax(logits))
    assert np.allclose(p, softmax(logits + 100))  # only gaps matter

    big = np.array([1000.0, 999.0, 998.0])
    with np.errstate(over="ignore", invalid="ignore"):  # overflow is the point here
        broken = naive_softmax(big)
    print("\nbig logits, naive: ", broken)
    print("big logits, stable:", softmax(big).round(3))
    assert np.isnan(broken).all()
    assert np.allclose(softmax(big), softmax([2, 1, 0]))

    print()
    for t in (0.5, 1.0, 2.0):
        print(f"temperature {t}: {softmax(logits, t).round(3)}")
    assert softmax(logits, 0.5)[0] > p[0] > softmax(logits, 2.0)[0]

    # Part 3: the loss is large when the correct answer got a low probability
    print()
    for i, word in enumerate(words):
        print(f"loss if {word} is correct: {cross_entropy(logits, i):.3f}")
        assert np.isclose(cross_entropy(logits, i), -np.log(p[i]))
    # log(softmax(x)) would be -inf here
    assert np.isclose(cross_entropy([1000.0, 0.0], 1), 1000)

    # gradient: formula must match finite differences
    print()
    for i, word in enumerate(words):
        grad = cross_entropy_grad(logits, i)
        numeric = numerical_gradient(lambda z: cross_entropy(z, i), logits.tolist())
        print(f"gradient if {word} is correct: {grad.round(3)}")
        assert np.allclose(grad, numeric, atol=1e-6)
        assert np.isclose(grad.sum(), 0)

    # one step downhill must lower the loss
    stepped = logits - 0.5 * cross_entropy_grad(logits, 2)
    print(f"car loss after one step: {cross_entropy(logits, 2):.3f} -> {cross_entropy(stepped, 2):.3f}")
    assert cross_entropy(stepped, 2) < cross_entropy(logits, 2)

    print("ok")
