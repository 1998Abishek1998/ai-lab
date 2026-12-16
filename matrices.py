import numpy as np

from vectors import dot, np_cosine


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


def identity(n):
    """I: 1 on diagonal, 0 elsewhere. A I = I A = A."""
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


# ============================================================
# Part 2: where matmul shows up in AI (numpy)
# ============================================================

def dense(X, W, b):
    """One layer: X (batch, in) @ W (in, out) + b (out,) -> (batch, out).
    b is added to every row (numpy broadcasting)."""
    return X @ W + b


def relu(Z):
    """max(0, z) per element: keeps positives, zeros out negatives."""
    return np.maximum(0, Z)


def two_layer(X, W1, b1, W2, b2):
    """in -> 16 -> 1: dense, relu, dense."""
    return dense(relu(dense(X, W1, b1)), W2, b2)


def cosine_all(M, q):
    """Cosine of q with every row of M in one shot.
    M @ q gives every dot product at once; divide by each row's norm and q's norm."""
    M, q = np.asarray(M, dtype=float), np.asarray(q, dtype=float)
    norms = np.linalg.norm(M, axis=1) * np.linalg.norm(q)  # one norm per row
    if np.any(norms == 0):
        raise ValueError("cosine undefined for zero vector")
    return np.clip((M @ q) / norms, -1.0, 1.0)


# ============================================================
# Demo + checks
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

    versions = {
        "basic math": matmul,
        "numpy": lambda X, Y: (np.asarray(X) @ np.asarray(Y)).tolist(),
    }

    for name, mm in versions.items():
        print(f"--- {name} ---")
        print("A @ B:", mm(A, B))  # 2x2
        print("B @ A:", mm(B, A))  # 3x3: order matters

        assert mm(A, B) == [[58, 64], [139, 154]]
        assert len(mm(B, A)) == 3
        assert mm(A, identity(3)) == mm(identity(2), A) == A
        assert transpose(mm(A, B)) == mm(transpose(B), transpose(A))  # (AB)^T = B^T A^T
        assert mm([[1, 2], [3, 4]], [[0, 1], [1, 0]]) != mm([[0, 1], [1, 0]], [[1, 2], [3, 4]])
        assert raises_value_error(mm, A, A)  # 2x3 @ 2x3: inner 3 != 2

    assert raises_value_error(matmul, [[1, 2], [3]], [[1], [2]])  # ragged rows

    # numpy: * is element-wise, @ is matrix multiply
    S, T = np.array([[1, 2], [3, 4]]), np.array([[5, 6], [7, 8]])
    assert (S * T).tolist() == [[5, 12], [21, 32]]
    assert (S @ T).tolist() == [[19, 22], [43, 50]]

    # --- network on a batch: 32 deliveries, 3 features each ---
    rng = np.random.default_rng(0)
    X = rng.random((32, 3))
    W1, b1 = rng.standard_normal((3, 16)), np.zeros(16)
    W2, b2 = rng.standard_normal((16, 1)), np.zeros(1)

    Z1 = dense(X, W1, b1)
    H = relu(Z1)
    Y = dense(H, W2, b2)
    print("--- network shapes ---")
    print("X", X.shape, "@ W1", W1.shape, "->", Z1.shape, "-> relu", H.shape,
          "@ W2", W2.shape, "->", Y.shape)
    assert Z1.shape == (32, 16)   # (32x3) @ (3x16): inner 3 matches, 3 vanishes
    assert H.shape == (32, 16)    # relu never changes shape
    assert Y.shape == (32, 1)     # one prediction per delivery
    assert (H >= 0).all()

    # --- size mismatch: (32x4) @ (3x16), 4 != 3 ---
    X_bad = rng.random((32, 4))
    try:
        two_layer(X_bad, W1, b1, W2, b2)
        raise AssertionError("expected a shape error")
    except ValueError as e:
        print("mismatch error:", e)

    # fix 1: wrong data -> keep the 3 features W1 expects
    assert two_layer(X_bad[:, :3], W1, b1, W2, b2).shape == (32, 1)
    # fix 2: 4 real features -> W1 needs 4 rows
    assert two_layer(X_bad, rng.standard_normal((4, 16)), b1, W2, b2).shape == (32, 1)

    # --- every cosine similarity at once: (k, d) @ (d,) -> (k,) ---
    docs = np.array([[2, 2, 2],
                     [4, 1, 6],
                     [10, 20, 30],
                     [-1, -2, -3]])
    query = np.array([1, 2, 3])
    sims = cosine_all(docs, query)
    print("--- cosine_all ---")
    print("sims:", sims, " best row:", sims.argmax())
    assert np.allclose(sims, [np_cosine(row, query) for row in docs])  # same as looping
    assert np.allclose(sims[2:], [1.0, -1.0])    # same direction, opposite
    assert raises_value_error(cosine_all, [[0, 0, 0]], query)

    # --- gotchas ---
    # (32, 1) - (32,) does NOT fail: it silently broadcasts to (32, 32)
    target = rng.random(32)
    assert (Y - target).shape == (32, 32)
    assert (Y.ravel() - target).shape == (32,)   # ravel: (32, 1) -> (32,)

    # PyTorch nn.Linear stores W as (out, in) and computes X @ W.T + b: same maths
    W_torch = W1.T                               # (16, 3)
    assert np.allclose(X @ W_torch.T + b1, Z1)

    # often only one order is valid: (3x16) @ (32x3), 16 != 32
    assert raises_value_error(lambda: W1 @ X)

    # --- self-check answers ---
    # Q1: (64, 10) @ (10, 3) -> (64, 3); cell [i, j] = example i . column j of W
    Xq, Wq = rng.random((64, 10)), rng.random((10, 3))
    assert (Xq @ Wq).shape == (64, 3)
    assert np.isclose((Xq @ Wq)[5, 2], Xq[5] @ Wq[:, 2])
    # Q2: 128 -> 64 layer: 128*64 weights + 64 biases
    assert 128 * 64 + 64 == 8256
    # Q3: (32, 4) + (4,): shapes align from the right, bias row added to all 32 rows
    assert ((np.zeros((32, 4)) + np.arange(4)) == np.arange(4)).all()

    print("ok")
