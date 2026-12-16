# ai-lab

Practising the linear algebra behind AI, first in plain Python, then in numpy.
Each file runs its own checks: `python3 <file>.py` prints `ok` when every assert passes.

```
pip install numpy
python3 vectors.py
python3 matrices.py
```

## vectors.py

| Function | Formula | Meaning |
|---|---|---|
| `dot(a, b)` | `sum(a_i * b_i)` | How much two vectors point the same way, scaled by size |
| `norm(a)` | `sqrt(a . a)` | Length of a vector |
| `cosine(a, b)` | `a . b / (‖a‖ ‖b‖)` | Direction only, range [-1, 1] |
| `angle(a, b)` | `acos(cosine)` | Angle between vectors |
| `distance(a, b)` | `‖a - b‖` | Euclidean distance, sees size too |

Learned:
- `a . b = ‖a‖ ‖b‖ cos θ`: the algebra and geometry forms agree.
- Cosine ignores size: `[1, 2, 3]` and `[10, 20, 30]` have cosine 1 but are far apart in distance.
- Cosine is undefined for a zero vector. Raise an error, don't return garbage.
- In numpy, `a * b` is element-wise and `a @ b` is the dot product.

## matrices.py

**Shape rule:** `(m×n) @ (n×p) = (m×p)`. The inner sizes must match and they vanish.
Each cell `C[i][j]` is one dot product: row `i` of A with column `j` of B.

Learned:
- **Order matters.** `(2×3) @ (3×2)` is 2×2, `(3×2) @ (2×3)` is 3×3. Even square matrices usually give `AB ≠ BA`.
- **A matrix is a function.** An `m×n` matrix maps n numbers to m numbers. `A @ B` chains them, right side first.
- **Bigger output isn't more information.** `(3×2) @ (2×3)` is 3×3 but has rank at most 2: it passed through a 2-number bottleneck.
- Identity does nothing: `A I = I A = A`. Transpose flips order: `(AB)ᵀ = BᵀAᵀ`.

### In neural networks

- **Dense layer:** `X (batch, in) @ W (in, out) + b (out,) -> (batch, out)`.
  32 deliveries × 3 features through a `3 → 16 → 1` network: `(32,3) -> (32,16) -> relu -> (32,16) -> (32,1)`.
- **ReLU** is `max(0, z)` per element and never changes shape.
- **Parameters** of a layer `in → out`: `in*out` weights + `out` biases. `128 → 64` has 8256.
- **All cosine similarities at once:** `M (k, d) @ q (d,) -> (k,)`, then divide by the norms. This is how vector search scores every document in one multiply.

### Reading a shape error

```
matmul: Input operand 1 has a mismatch in its core dimension 0 ... (size 3 is different from 4)
```

`X` is `(32, 4)` but `W1` is `(3, 16)`: 4 features in, layer expects 3. Print `.shape` of both sides, compare the inner numbers, then fix one side:
- the data is wrong: drop the extra column, `X[:, :3]`
- the feature is real: give `W1` 4 rows, `(4, 16)`

### Gotchas

- **Silent broadcasting:** `(32, 1) - (32,)` doesn't fail, it becomes `(32, 32)`. Use `.ravel()` and assert shapes.
- **Broadcasting rule:** shapes line up from the right; sizes must be equal or 1. That's why a bias `(4,)` adds to every row of `(32, 4)`.
- **PyTorch `nn.Linear`** stores `W` as `(out, in)` and computes `X @ W.T + b`. Same maths, transposed storage.
- **Wrong order:** `W @ X` instead of `X @ W` usually fails on shapes. Check order first.
