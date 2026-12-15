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
    a, b = [2,2,2], [4, 1, 6]
    print("sum form:      ", dot(a, b))
    print("geometric form:", dot_geometric(a, b))
    print("theta (deg):   ", math.degrees(angle(a, b)))
    print("cosine:        ", cosine(a, b))

    assert dot(a, b) == 22
    assert math.isclose(dot(a, b), dot_geometric(a, b))
    assert math.isclose(angle([1, 0], [0, 1]), math.pi / 2)
    assert math.isclose(cosine([1, 2], [2, 4]), 1.0)    # same direction
    assert math.isclose(cosine([1, 0], [-3, 0]), -1.0)  # opposite
    assert math.isclose(norm([3, 4]), 5.0)

    # 1. zero vector: cosine must raise, not return garbage
    try:
        cosine([0, 0, 0], [1, 2, 3])
        raise AssertionError("expected ValueError for zero vector")
    except ValueError as e:
        print("zero vector:   ", "ValueError ->", e)

    # 2. Euclidean distance sees size, cosine only sees direction
    small, big = [1, 2, 3], [10, 20, 30]  # same mix, 10x volume
    print("euclidean:     ", math.dist(small, big))  # large: "far apart"
    print("cosine:        ", cosine(small, big))      # 1.0: "identical"
    assert math.dist(small, big) > 30
    assert math.isclose(cosine(small, big), 1.0)

    # 3. numpy: * is element-wise, @ is the dot product
    import numpy as np
    na, nb = np.array([1, 2, 3]), np.array([4, -5, 6])
    print("a * b:         ", na * nb)  # [ 4 -10 18]  still a vector
    print("a @ b:         ", na @ nb)  # 12            one number
    assert (na * nb).tolist() == [4, -10, 18]
    assert na @ nb == dot([1, 2, 3], [4, -5, 6]) == 12
    print("ok")
