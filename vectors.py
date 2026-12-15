import math


def dot(a, b):
    """Algebraic form: a . b = sum(a_i * b_i)"""
    if len(a) != len(b):
        raise ValueError("vectors must have same length")
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    """||a|| = sqrt(a . a)"""
    return math.sqrt(dot(a, a))


def cosine(a, b):
    """cos(a, b) = (a . b) / (||a|| ||b||). Range [-1, 1]."""
    denom = norm(a) * norm(b)
    if denom == 0:
        raise ValueError("cosine undefined for zero vector")
    # clamp: float error can push it slightly outside [-1, 1]
    return max(-1.0, min(1.0, dot(a, b) / denom))


def angle(a, b):
    """theta from a . b = ||a|| ||b|| cos(theta). Radians."""
    return math.acos(cosine(a, b))


def dot_geometric(a, b):
    """Geometric form: ||a|| ||b|| cos(theta)"""
    return norm(a) * norm(b) * math.cos(angle(a, b))


if __name__ == "__main__":
    a, b = [1, 2, 3], [4, -5, 6]
    print("sum form:      ", dot(a, b))
    print("geometric form:", dot_geometric(a, b))
    print("theta (deg):   ", math.degrees(angle(a, b)))
    print("cosine:        ", cosine(a, b))

    assert dot(a, b) == 12
    assert math.isclose(dot(a, b), dot_geometric(a, b))
    assert math.isclose(angle([1, 0], [0, 1]), math.pi / 2)
    assert math.isclose(cosine([1, 2], [2, 4]), 1.0)    # same direction
    assert math.isclose(cosine([1, 0], [-3, 0]), -1.0)  # opposite
    assert math.isclose(norm([3, 4]), 5.0)
    print("ok")
