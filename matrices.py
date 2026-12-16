import numpy as np

from vectors import dot


# ============================================================
# Part 1: basic math (plain Python lists of rows, no libraries)
# ============================================================
# A is m x n, B is n x p  ->  C = A B is m x p
# C[i][j] = row i of A . column j of B = sum_k A[i][k] * B[k][j]

def shape(A):
    """(rows, cols). Rejects ragged rows like [[1, 2], [3]]."""
    if not A or any(len(row) != len(A[0]) for row in A):
        raise ValueError("matrix must be non-empty with equal-length rows")
    return len(A), len(A[0])


def transpose(A):
    """rows become columns: T[j][i] = A[i][j]"""
    shape(A)
    return [list(col) for col in zip(*A)]


def matmul(A, B):
    """C[i][j] = dot(row i of A, column j of B). Inner sizes must match."""
    m, n = shape(A)
    n2, p = shape(B)
    if n != n2:
        raise ValueError(f"cannot multiply {m}x{n} by {n2}x{p}: inner sizes differ")
    cols = transpose(B)
    return [[dot(row, col) for col in cols] for row in A]


def matmul_loops(A, B):
    """Same thing, triple loop, to see every multiply-add."""
    m, n = shape(A)
    n2, p = shape(B)
    if n != n2:
        raise ValueError(f"cannot multiply {m}x{n} by {n2}x{p}: inner sizes differ")
    C = [[0] * p for _ in range(m)]
    for i in range(m):
        for j in range(p):
            for k in range(n):
                C[i][j] += A[i][k] * B[k][j]
    return C


def identity(n):
    """I: 1 on diagonal, 0 elsewhere. A I = I A = A."""
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


# ============================================================
# Part 2: numpy (same formulas, numpy does the loops)
# ============================================================

def np_matmul(A, B):
    """A @ B is matrix multiply. (A * B would be element-wise.)"""
    return np.asarray(A) @ np.asarray(B)  # raises ValueError on size mismatch


# ============================================================
# Demo + checks: run the same tests on every version
# ============================================================

def raises_value_error(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return True
    return False


if __name__ == "__main__":
    A = [[1, 2, 3],
         [4, 5, 6]]          # 2x3
    B = [[7, 8],
         [9, 10],
         [11, 12]]           # 3x2
    # C[0][0] = 1*7 + 2*9 + 3*11 = 58, etc.
    expected = [[58, 64],
                [139, 154]]  # 2x2

    versions = {
        "basic math": matmul,
        "triple loop": matmul_loops,
        "numpy": lambda X, Y: np_matmul(X, Y).tolist(),
    }

    for name, mm in versions.items():
        print(f"--- {name} ---")
        print("A @ B:", mm(A, B))
        print("B @ A:", mm(B, A))  # 3x3, different result

        assert mm(A, B) == expected
        # order matters: AB is 2x2, BA is 3x3
        assert len(mm(B, A)) == 3
        # identity does nothing
        assert mm(A, identity(3)) == A
        assert mm(identity(2), A) == A
        # (AB)^T = B^T A^T
        assert transpose(mm(A, B)) == mm(transpose(B), transpose(A))
        # square matrices still don't commute in general
        S, T = [[1, 2], [3, 4]], [[0, 1], [1, 0]]
        assert mm(S, T) != mm(T, S)
        # bad input must error, not return garbage
        assert raises_value_error(mm, A, A)  # 2x3 @ 2x3: inner 3 != 2

    assert raises_value_error(matmul, [[1, 2], [3]], [[1], [2]])  # ragged rows

    # numpy gotcha: * is element-wise, @ is matrix multiply
    nS, nT = np.array([[1, 2], [3, 4]]), np.array([[5, 6], [7, 8]])
    print("--- numpy * vs @ ---")
    print("S * T:\n", nS * nT)  # [[ 5 12] [21 32]]
    print("S @ T:\n", nS @ nT)  # [[19 22] [43 50]]
    assert (nS * nT).tolist() == [[5, 12], [21, 32]]
    assert (nS @ nT).tolist() == matmul(nS.tolist(), nT.tolist()) == [[19, 22], [43, 50]]

    print("ok")
