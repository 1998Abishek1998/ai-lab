import math
import random
import statistics


# ============================================================
# Part 1: mean, variance, standard deviation (from scratch)
# ============================================================

def mean(xs):
    """mu = sum(x_i) / n"""
    if not xs:
        raise ValueError("mean needs at least one value")
    return sum(xs) / len(xs)


def variance(xs, sample=False):
    """Average squared distance from the mean.

    sample=False: divide by n      (xs is the whole population)
    sample=True:  divide by n - 1  (xs is a sample, estimating the population)
    """
    n = len(xs) - 1 if sample else len(xs)
    if n < 1:
        raise ValueError("not enough values")
    mu = mean(xs)
    return sum((x - mu) ** 2 for x in xs) / n


def std(xs, sample=False):
    """sigma = sqrt(variance). Same unit as the data."""
    return math.sqrt(variance(xs, sample))


# ============================================================
# Part 2: distributions (draw n random values from each)
# ============================================================

def uniform_die(n):
    """Fair die: each face has probability 1/6."""
    return [random.randint(1, 6) for _ in range(n)]


def bernoulli(p, n):
    """1 with probability p, otherwise 0. mean = p, variance = p(1 - p)."""
    return [1 if random.random() < p else 0 for _ in range(n)]


def normal(mu, sigma, n):
    """Bell curve centered at mu, with width sigma."""
    return [random.gauss(mu, sigma) for _ in range(n)]


def within(xs, mu, sigma, k):
    """Fraction of values within k standard deviations of mu."""
    return sum(abs(x - mu) <= k * sigma for x in xs) / len(xs)


def histogram(xs, lo, hi, bins=15, width=40):
    """Print a text histogram of the values in [lo, hi)."""
    step = (hi - lo) / bins
    counts = [0] * bins
    for x in xs:
        if lo <= x < hi:
            # min: float rounding can push x just below hi into bin `bins`
            counts[min(int((x - lo) / step), bins - 1)] += 1
    biggest = max(counts) or 1
    for i, count in enumerate(counts):
        print(f"{lo + i * step:7.1f} | {'#' * round(width * count / biggest)}")


# ============================================================
# Demo and checks
# ============================================================

if __name__ == "__main__":
    random.seed(0)  # same random numbers every run
    n = 100_000

    data = [2, 4, 4, 4, 5, 5, 7, 9]
    print("data:", data)
    print("mean:", mean(data))
    print("variance (n):", variance(data))
    print("variance (n - 1):", round(variance(data, sample=True), 3))
    print("std:", std(data))

    # our formulas must match the standard library
    assert math.isclose(mean(data), statistics.mean(data))
    assert math.isclose(variance(data), statistics.pvariance(data))
    assert math.isclose(variance(data, sample=True), statistics.variance(data))

    die = uniform_die(n)
    print("\ndie: expect mean 3.5, variance 2.917")
    print(f"     got    mean {mean(die):.3f}, variance {variance(die):.3f}")
    histogram(die, 1, 7, bins=6)

    coin = bernoulli(0.3, n)
    print("\nbernoulli p=0.3: expect mean 0.3, variance 0.21")
    print(f"                 got    mean {mean(coin):.3f}, variance {variance(coin):.3f}")

    scores = normal(70, 10, n)
    print("\nnormal mu=70, sigma=10")
    for k, expected in [(1, 0.683), (2, 0.954), (3, 0.997)]:
        got = within(scores, 70, 10, k)
        print(f"within {k} sigma: expect {expected}, got {got:.3f}")
        assert abs(got - expected) < 0.01
    histogram(scores, 40, 100)

    print("ok")
