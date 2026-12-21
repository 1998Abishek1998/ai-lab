import math

import numpy as np


# ============================================================
# Part 1: basic math (plain Python lists, no libraries)
# ============================================================

def dot(a, b):
    """a . b = sum(a_i * b_i)"""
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
    """theta in radians, from cos(theta) = cosine(a, b)"""
    return math.acos(cosine(a, b))


def distance(a, b):
    """Euclidean: sqrt(sum((a_i - b_i)^2)). Same as math.dist(a, b)."""
    if len(a) != len(b):
        raise ValueError("vectors must have same length")
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


# ============================================================
# Part 2: numpy (same formulas, numpy does the loops)
# ============================================================

def np_dot(a, b):
    """a @ b is the dot product. (a * b would be element-wise.)"""
    return np.asarray(a) @ np.asarray(b)  # raises ValueError on length mismatch


def np_norm(a):
    """||a||"""
    return np.linalg.norm(a)


def np_cosine(a, b):
    """cos(a, b) = (a . b) / (||a|| ||b||)"""
    denom = np_norm(a) * np_norm(b)
    if denom == 0:
        raise ValueError("cosine undefined for zero vector")
    return np.clip(np_dot(a, b) / denom, -1.0, 1.0)


def np_angle(a, b):
    """theta in radians"""
    return np.arccos(np_cosine(a, b))


def np_distance(a, b):
    """Euclidean: ||a - b||"""
    return np.linalg.norm(np.asarray(a) - np.asarray(b))


# ============================================================
# Demo + checks: run the same tests on both versions
# ============================================================

def raises_value_error(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return True
    return False


if __name__ == "__main__":
    a, b = [2, 2, 2], [4, 1, 6]
    small, big = [1, 2, 3], [10, 20, 30]  # same mix, 10x volume

    versions = {
        "basic math": (dot, norm, cosine, angle, distance),
        "numpy": (np_dot, np_norm, np_cosine, np_angle, np_distance),
    }

    for name, (d, n, c, ang, dist) in versions.items():
        print(f"--- {name} ---")
        print("a . b:             ", d(a, b))
        print("||a|| ||b|| cos:   ", n(a) * n(b) * math.cos(ang(a, b)))
        print("cosine(a, b):      ", c(a, b))
        print("theta (deg):       ", math.degrees(ang(a, b)))
        print("small vs big dist: ", dist(small, big))
        print("small vs big cos:  ", c(small, big))

        # both forms of the dot product agree
        assert d(a, b) == 22
        assert math.isclose(d(a, b), n(a) * n(b) * math.cos(ang(a, b)))
        # geometry
        assert math.isclose(n([3, 4]), 5.0)
        assert math.isclose(ang([1, 0], [0, 1]), math.pi / 2)  # perpendicular
        assert math.isclose(c([1, 2], [2, 4]), 1.0)            # same direction
        assert math.isclose(c([1, 0], [-3, 0]), -1.0)          # opposite
        # Euclidean sees size, cosine only sees direction
        assert dist(small, big) > 30
        assert math.isclose(c(small, big), 1.0)
        # bad input must error, not return garbage
        assert raises_value_error(c, [0, 0, 0], [1, 2, 3])  # zero vector
        assert raises_value_error(d, [1, 2], [1, 2, 3])     # length mismatch

    # numpy gotcha: * is element-wise, @ is the dot product
    na, nb = np.array([1, 2, 3]), np.array([4, -5, 6])
    print("--- numpy * vs @ ---")
    print("a * b:", na * nb)  # [ 4 -10 18]  still a vector
    print("a @ b:", na @ nb)  # 12            one number
    assert (na * nb).tolist() == [4, -10, 18]
    assert na @ nb == dot([1, 2, 3], [4, -5, 6]) == 12

    print("ok")
