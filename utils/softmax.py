import math

import numpy as np

from utils.gradients import numerical_gradient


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
#   softmax(z)_i = e^(z_i) / sum_j e^(z_j)
#
#   e^x         makes every score positive and keeps the order
#   / total     makes them add up to 1
#
# Only the gaps between logits matter: adding the same number to all of
# them changes nothing. So subtract the max first. The largest exponent is
# then e^0 = 1, which can't overflow.

def naive_softmax(z):
    """Straight from the formula. nan when e^z overflows (inf / inf) or
    when every e^z underflows (0 / 0)."""
    e = np.exp(z)
    return e / e.sum()


def softmax(z, axis=-1, temperature=1.0):
    """Stable softmax along one axis. For a batch with one example per row,
    the default axis=-1 makes each row sum to 1.
    Low temperature = sharper, high = flatter."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    z = np.asarray(z, dtype=float) / temperature
    # keepdims: max and sum keep shape (rows, 1), so they broadcast per row
    e = np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


# ============================================================
# Part 3: cross-entropy loss, straight from logits
# ============================================================
#   log softmax(z)_i = z_i - log(sum_j e^(z_j))
#   loss = -log(probability of the correct answer)
#
# Don't compute log(softmax(z)): a tiny probability can round to 0, and
# log(0) = -inf. Simplify on paper first, then compute.

def log_softmax(z, axis=-1):
    z = np.asarray(z, dtype=float)
    z = z - z.max(axis=axis, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=axis, keepdims=True))


def cross_entropy(logits, target):
    """Loss for one example. target = index of the correct answer."""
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
    # Part 1: 1,000 tokens, probability 0.01 each
    probs = [0.01] * 1000
    print("product:", math.prod(probs))
    print("log sum:", round(sequence_log_prob(probs), 2))
    assert math.prod(probs) == 0.0  # underflow: true value is 1e-2000
    assert math.isclose(sequence_log_prob(probs), 1000 * math.log(0.01))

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

    print()
    for z in ([1000.0, 999.0, 998.0],      # overflow: inf / inf
              [-1000.0, -1001.0, -1002.0],  # underflow: 0 / 0
              [1000.0, 0.0, -1000.0]):      # both at once
        with np.errstate(over="ignore", invalid="ignore"):  # breaking is the point here
            broken = naive_softmax(z)
        print(f"{z}: naive {broken}, stable {softmax(z).round(3)}")
        assert np.isnan(broken).any()
        assert np.isfinite(softmax(z)).all()
    assert np.allclose(softmax([1000, 999, 998]), softmax([2, 1, 0]))
    assert np.allclose(softmax([-1000, -1001, -1002]), softmax([2, 1, 0]))

    # batch: each row is its own example
    batch = np.array([[2.0, 1.0, 0.1], [1000.0, 999.0, 998.0]])
    print("\nbatch, one example per row:")
    print(softmax(batch).round(3))
    assert np.allclose(softmax(batch), [softmax(row) for row in batch])
    assert np.allclose(softmax(batch.T, axis=0), softmax(batch).T)
    assert np.allclose(log_softmax(batch), np.log(softmax(batch)))

    # temperature: "The cat sat on the ..."
    next_words = ["mat", "sofa", "floor", "roof", "moon"]
    next_logits = [3.0, 2.0, 1.5, 0.5, -1.0]
    temperatures = (0.3, 1.0, 3.0)
    columns = [softmax(next_logits, temperature=t) for t in temperatures]
    print("\nword   logit" + "".join(f"   T={t:.1f}" for t in temperatures))
    for i, (word, logit) in enumerate(zip(next_words, next_logits)):
        print(f"{word:5}  {logit:5.1f}" + "".join(f"  {c[i]:6.3f}" for c in columns))
    cold, normal, hot = columns
    assert cold[0] > normal[0] > hot[0]     # top word: sharper when cold
    assert cold[-1] < normal[-1] < hot[-1]  # last word: gains when hot

    # Part 3: the loss is large when the correct answer got a low probability
    print()
    for i, word in enumerate(words):
        print(f"loss if {word} is correct: {cross_entropy(logits, i):.3f}")
        assert np.isclose(cross_entropy(logits, i), -np.log(p[i]))
    # log(softmax(z)) would be -inf here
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
