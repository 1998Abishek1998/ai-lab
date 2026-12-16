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
  - Each row of `X` is one example. Each column of `W` is one neuron's weights.
  - `Z[i, j]` is example `i` dotted with neuron `j`, plus `b[j]`. One matmul handles the whole batch, so there's no Python loop.
  - 32 deliveries × 3 features through a `3 → 16 → 1` network:
    ```
    X (32,3) @ W1 (3,16)  -> (32,16)   inner 3 matches and vanishes
             relu         -> (32,16)   shape unchanged
    H (32,16) @ W2 (16,1) -> (32,1)    one prediction per delivery
    ```
- **ReLU** is `max(0, z)` per element. Negatives become 0, positives pass through, and the shape never changes.
  - Why it matters: without it, two layers collapse into one. `(X @ W1) @ W2 = X @ (W1 @ W2)`, and `W1 @ W2` is just a `(3,1)` matrix. Stack as many layers as you like and it's still one linear map. ReLU bends it, so the network can learn curves.
- **Parameters** of a layer `in → out`: `in*out` weights (one per input-output pair, the cells of `W`) + `out` biases (one per neuron).
  - `128 → 64`: `128*64 + 64 = 8256`.
  - The `3 → 16 → 1` net: `(3*16 + 16) + (16*1 + 1) = 64 + 17 = 81`.
- **All cosine similarities at once:** `M (k, d) @ q (d,) -> (k,)`, then divide by the norms.
  - Each row of `M` is one document's embedding (`k` docs, `d` numbers each) and `q` is the query embedding.
  - `M @ q` gives all `k` dot products. `np.linalg.norm(M, axis=1)` gives one norm per row. Divide both by `‖q‖` and you have `k` cosines. `argmax` picks the best match.
  - This is how vector search scores every document in one multiply. If the rows are normalised to length 1 ahead of time, the division goes away and scoring is just `M @ q`.

### Reading a shape error

```
matmul: Input operand 1 has a mismatch in its core dimension 0 ... (size 3 is different from 4)
```

How to decode it:
- **operand 1** is the right side of `@` (numpy counts from 0, so operand 0 is the left), here `W1`.
- **core dimension 0** is its first axis, the rows.
- **size 3 vs 4:** `W1` has 3 rows, but the left side has 4 columns. Those are the inner sizes, and they must be equal.

So `X` is `(32, 4)` but `W1` is `(3, 16)`: 4 features in, layer expects 3. Print `.shape` of both sides, compare the inner numbers, then fix one side:
- the data is wrong (an ID column or label slipped in): drop the extra column, `X[:, :3]`
- the feature is real: give `W1` 4 rows, `(4, 16)`. The old trained weights no longer fit, so the layer has to be retrained.

The plain-Python `matmul` says the same thing more plainly: `cannot multiply 32x4 by 3x16: inner sizes differ`.

### Gotchas

- **Silent broadcasting:** `(32, 1) - (32,)` doesn't fail, it becomes `(32, 32)`.
  - `(32,)` is treated as `(1, 32)`, so every prediction gets subtracted from every target: 1024 differences instead of 32.
  - A loss like `mean((Y - target)**2)` still returns one sensible-looking number, so training runs and quietly learns the wrong thing.
  - Fix: `Y.ravel()` turns `(32, 1)` into `(32,)`. Also `assert Y.shape == target.shape` before computing a loss.
- **Broadcasting rule:** shapes line up from the right; each pair of sizes must be equal or 1 (a missing axis counts as 1).
  - `(32, 4) + (4,)` works: 4 = 4, so the bias row is added to every one of the 32 rows.
  - `(32, 4) + (32, 1)` works: one number per row, stretched across 4 columns.
  - `(32, 4) + (32,)` fails: from the right it compares 4 with 32.
- **PyTorch `nn.Linear(3, 16)`** stores `weight` as `(16, 3)`, i.e. `(out, in)`, one row per neuron, and computes `X @ W.T + b`. Same maths, transposed storage. Keep it in mind when loading weights from one library into another.
- **Wrong order:** `W @ X` instead of `X @ W`. With `W1 (3,16) @ X (32,3)` the inner sizes are 16 vs 32, so it fails, which is the lucky case. When the sizes happen to match (e.g. `out == batch`) it runs and returns a wrongly shaped result with no error. Check order first, then assert the output shape.
