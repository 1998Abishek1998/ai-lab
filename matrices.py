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
# Part 3: where matmul shows up in AI
# ============================================================

def dense(X, W, b):
    """One layer: X (batch, in) @ W (in, out) + b (out,) -> (batch, out).
    b is added to every row (numpy broadcasting)."""
    return X @ W + b


def relu(Z):
    """max(0, z) per element: keeps positives, zeros out negatives."""
    return np.maximum(0, Z)


def two_layer(X, W1, b1, W2, b2):
    """3 -> 16 -> 1: dense, relu, dense."""
    H = relu(dense(X, W1, b1))  # (batch, 16)
    return dense(H, W2, b2)     # (batch, 1)


def cosine_all(M, q):
    """Cosine of q with every row of M in one shot.
    M @ q gives every dot product at once; divide by each row's norm and q's norm."""
    M, q = np.asarray(M, dtype=float), np.asarray(q, dtype=float)
    norms = np.linalg.norm(M, axis=1) * np.linalg.norm(q)  # one norm per row
    if np.any(norms == 0):
        raise ValueError("cosine undefined for zero vector")
    return np.clip((M @ q) / norms, -1.0, 1.0)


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

    # --- dense layer on a batch: 32 deliveries, 3 features each ---
    # (features could be: distance km, package kg, traffic level)
    rng = np.random.default_rng(0)
    X = rng.random((32, 3))                       # (batch, in)
    W1, b1 = rng.standard_normal((3, 16)), np.zeros(16)
    W2, b2 = rng.standard_normal((16, 1)), np.zeros(1)

    Z1 = dense(X, W1, b1)
    H = relu(Z1)
    Y = dense(H, W2, b2)
    print("--- network shapes ---")
    print("X", X.shape, "@ W1", W1.shape, "->", Z1.shape, "-> relu", H.shape,
          "@ W2", W2.shape, "->", Y.shape)
    assert X.shape == (32, 3)
    assert Z1.shape == (32, 16)   # (32x3) @ (3x16): inner 3 matches, 3 vanishes
    assert H.shape == (32, 16)    # relu never changes shape
    assert Y.shape == (32, 1)     # one prediction per delivery
    assert np.allclose(Y, two_layer(X, W1, b1, W2, b2))
    assert (H >= 0).all()         # relu output never negative
    # row i of the output only depends on row i of X
    assert np.allclose(dense(X[:1], W1, b1), Z1[:1])

    # --- size mismatch: W1 expects 3 features, give it 4 ---
    X_bad = rng.random((32, 4))
    try:
        two_layer(X_bad, W1, b1, W2, b2)
    except ValueError as e:
        print("mismatch error:", e)
    assert raises_value_error(two_layer, X_bad, W1, b1, W2, b2)
    assert raises_value_error(dense, X, W1.T, b1)  # (32x3) @ (16x3): 3 != 16

    # --- the fix: make the inner sizes match ---
    # broken: (32x4) @ (3x16)  -> 4 != 3
    # rule:   X's columns (features) must equal W1's rows
    print("--- fixing the mismatch ---")

    # fix 1: data is wrong -> give the layer the 3 features it expects
    X_fixed = X_bad[:, :3]                       # keep first 3 columns: (32, 4) -> (32, 3)
    Y1 = two_layer(X_fixed, W1, b1, W2, b2)
    print("fix 1: X", X_fixed.shape, "@ W1", W1.shape, "->", Y1.shape)
    assert X_fixed.shape[1] == W1.shape[0] == 3  # inner sizes match
    assert Y1.shape == (32, 1)

    # fix 2: we really have 4 features -> build W1 with 4 rows
    W1_4 = rng.standard_normal((4, 16))          # (in=4, out=16)
    Y2 = two_layer(X_bad, W1_4, b1, W2, b2)
    print("fix 2: X", X_bad.shape, "@ W1", W1_4.shape, "->", Y2.shape)
    assert X_bad.shape[1] == W1_4.shape[0] == 4  # inner sizes match
    assert Y2.shape == (32, 1)                   # output shape unchanged

    # --- every cosine similarity at once: (k, d) @ (d,) -> (k,) ---
    docs = np.array([[2, 2, 2],
                     [4, 1, 6],
                     [10, 20, 30],
                     [-1, -2, -3]])
    query = np.array([1, 2, 3])
    sims = cosine_all(docs, query)
    print("--- cosine_all ---")
    print("sims:", sims, " best row:", sims.argmax())
    assert sims.shape == (4,)                    # one score per row
    one_by_one = [np_cosine(row, query) for row in docs]
    assert np.allclose(sims, one_by_one)         # same as looping
    assert np.isclose(sims[2], 1.0)              # same direction
    assert np.isclose(sims[3], -1.0)             # opposite
    assert raises_value_error(cosine_all, [[0, 0, 0]], query)

    # ============================================================
    # Gotchas
    # ============================================================
    print("--- gotchas ---")

    # gotcha 1: (32, 1) - (32,) does NOT fail, it silently becomes (32, 32)
    pred = Y                                  # (32, 1)  column
    target = rng.random(32)                   # (32,)    flat
    wrong = pred - target
    print("(32,1) - (32,) ->", wrong.shape)   # (32, 32): every pred minus every target
    assert wrong.shape == (32, 32)            # no error, just wrong
    right = pred.ravel() - target             # ravel: (32, 1) -> (32,)
    assert right.shape == (32,)               # one error per delivery
    assert np.allclose(right, pred[:, 0] - target)

    # gotcha 2: PyTorch nn.Linear stores W as (out, in) and does X @ W.T + b
    W_torch = W1.T                            # (16, 3): same numbers, stored flipped
    assert W_torch.shape == (16, 3)
    assert np.allclose(X @ W_torch.T + b1, dense(X, W1, b1))  # same maths

    # gotcha 3: A @ B is not B @ A, often only one order is even valid
    assert (X @ W1).shape == (32, 16)
    assert raises_value_error(np_matmul, W1, X)  # (3x16) @ (32x3): 16 != 32

    # ============================================================
    # Self-check (answer before reading the asserts)
    # ============================================================
    # Q1: X (64, 10) @ W (10, 3) -> ?
    Xq, Wq = rng.random((64, 10)), rng.random((10, 3))
    out = Xq @ Wq
    assert out.shape == (64, 3)
    # out[i][j] = example i's 10 features dotted with W's column j (output unit j)
    assert np.isclose(out[5, 2], Xq[5] @ Wq[:, 2])

    # Q2: layer 128 -> 64: weights = 128 * 64, biases = 64 (one per output)
    W128, b64 = np.zeros((128, 64)), np.zeros(64)
    assert W128.size == 8192 and b64.size == 64  # 8256 parameters total

    # Q3: (32, 4) + (4,) works: shapes line up from the right, 4 == 4,
    # so the same bias row is added to all 32 rows
    Z, bias = np.zeros((32, 4)), np.array([1, 2, 3, 4])
    assert (Z + bias).shape == (32, 4)
    assert ((Z + bias) == bias).all()            # every row got the same bias

    print("ok")
