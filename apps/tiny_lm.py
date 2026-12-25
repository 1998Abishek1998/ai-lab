"""Tiny byte-level language model: embeddings + one causal self-attention head.

Run:  python3 -m apps.tiny_lm                    (trains on the repo's notes, theories/*.md, ~83 KB)
      python3 -m apps.tiny_lm my.txt other.txt   (trains on any text files instead)
Saves the weights only if every check passes; the API serves whatever was saved last.
"""
import sys
from pathlib import Path

import numpy as np

from utils.gradients import numerical_gradient
from utils.softmax import log_softmax, softmax


# ============================================================
# Part 1: the model
# ============================================================
# Tokens are UTF-8 bytes, so the vocabulary is always 0..255 and any text in any
# language encodes. A non-ASCII character is 2-4 bytes, predicted one byte at a time.
VOCAB = 256


def encode(text):
    return list(text.encode())


def decode(ids):
    """Sampled bytes aren't always valid UTF-8; a broken sequence becomes U+FFFD, never an error."""
    return bytes(int(i) for i in ids).decode(errors="replace")

#   x  (B, T)  byte ids
#   H  = E[x] + P[:T]                   (B, T, d)   what each byte is + where it is
#   Q, K, V = H @ Wq, H @ Wk, H @ Wv    (B, T, d)
#   S  = Q @ Kᵀ / √d                    (B, T, T)   how much byte i cares about byte j
#   S[j > i] = -inf                     causal: can't look at the future
#   A  = softmax(S)                     each row sums to 1
#   H2 = H + A @ V                      residual: keep the byte, add context
#   logits = H2 @ Wo + bo               (B, T, vocab)
#   L  = mean of -log_softmax(logits)[next byte]

def init(vocab, d, T, rng):
    s = 1 / np.sqrt(d)
    return {
        "E": rng.normal(0, 0.1, (vocab, d)), "P": rng.normal(0, 0.1, (T, d)),
        "Wq": rng.normal(0, s, (d, d)), "Wk": rng.normal(0, s, (d, d)), "Wv": rng.normal(0, s, (d, d)),
        "Wo": rng.normal(0, s, (d, vocab)), "bo": np.zeros(vocab),
    }


def forward(p, x):
    T, d = x.shape[1], p["E"].shape[1]
    H = p["E"][x] + p["P"][:T]
    Q, K, V = H @ p["Wq"], H @ p["Wk"], H @ p["Wv"]
    S = Q @ K.transpose(0, 2, 1) / np.sqrt(d)
    S = np.where(np.tri(T, dtype=bool), S, -np.inf)   # exp(-inf) = 0: future gets weight 0
    A = softmax(S)
    H2 = H + A @ V
    return H2 @ p["Wo"] + p["bo"], (H, Q, K, V, A, H2)


def loss(p, x, y):
    logits, _ = forward(p, x)
    return -np.take_along_axis(log_softmax(logits), y[..., None], -1).mean()


def backward(p, x, y):
    """Gradient of the mean cross-entropy for every parameter, by chain rule."""
    logits, (H, Q, K, V, A, H2) = forward(p, x)
    T, d = x.shape[1], p["E"].shape[1]
    dz = softmax(logits)
    np.put_along_axis(dz, y[..., None], np.take_along_axis(dz, y[..., None], -1) - 1, -1)  # probs - one_hot
    dz /= y.size                                       # loss is a mean over every position
    g = {"Wo": np.einsum("btd,btv->dv", H2, dz), "bo": dz.sum((0, 1))}
    dH2 = dz @ p["Wo"].T
    # H2 = H + A @ V
    dA = dH2 @ V.transpose(0, 2, 1)
    dV = A.transpose(0, 2, 1) @ dH2
    # softmax backward, per row: dS = A * (dA - sum(dA * A))
    # masked cells have A = 0, so they get no gradient for free
    dS = A * (dA - (dA * A).sum(-1, keepdims=True)) / np.sqrt(d)
    dQ = dS @ K
    dK = dS.transpose(0, 2, 1) @ Q
    for name, dX in (("Wq", dQ), ("Wk", dK), ("Wv", dV)):
        g[name] = np.einsum("btd,bte->de", H, dX)
    dH = dH2 + dQ @ p["Wq"].T + dK @ p["Wk"].T + dV @ p["Wv"].T
    g["P"] = np.zeros_like(p["P"])
    g["P"][:T] = dH.sum(0)
    g["E"] = np.zeros_like(p["E"])
    np.add.at(g["E"], x, dH)                           # a byte seen twice gets both gradients
    return g


# ============================================================
# Part 2: data and training
# ============================================================

def batch(ids, B, T, rng):
    """B random windows of T bytes, targets shifted one to the right."""
    starts = rng.integers(0, len(ids) - T - 1, B)
    x = np.stack([ids[s:s + T] for s in starts])
    return x, np.stack([ids[s + 1:s + T + 1] for s in starts])


def train(train_ids, test_ids, vocab, d=64, T=32, B=32, lr=0.01, steps=3000, seed=0, log_every=500):
    """Minibatch Adam (same update as apps/recommend.py)."""
    rng = np.random.default_rng(seed)
    p = init(vocab, d, T, rng)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    s = {k: np.zeros_like(v) for k, v in p.items()}
    for t in range(1, steps + 1):
        g = backward(p, *batch(train_ids, B, T, rng))
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            s[k] = 0.999 * s[k] + 0.001 * g[k] ** 2
            p[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(s[k] / (1 - 0.999 ** t)) + 1e-8)
        if log_every and t % log_every == 0:
            print(f"step {t:5d}  train loss {evaluate(p, train_ids, T):.3f}  test loss {evaluate(p, test_ids, T):.3f}")
    return p


def evaluate(p, ids, T, n=64):
    """Loss on n fixed windows, so numbers are comparable step to step."""
    return loss(p, *batch(ids, n, T, np.random.default_rng(123)))


def bigram_loss(train_ids, test_ids, vocab):
    """Baseline with no context: P(next | current) from counts, add-one smoothed."""
    counts = np.ones((vocab, vocab))
    np.add.at(counts, (train_ids[:-1], train_ids[1:]), 1)
    probs = counts / counts.sum(1, keepdims=True)
    return -np.log(probs[test_ids[:-1], test_ids[1:]]).mean()


def generate(p, start_ids, n, rng, temperature=0.8):
    """Sample one byte at a time, feeding each back in. Context is the last T bytes."""
    T = p["P"].shape[0]
    out = list(start_ids)
    for _ in range(n):
        logits, _ = forward(p, np.array([out[-T:]]))
        out.append(rng.choice(len(p["bo"]), p=softmax(logits[0, -1], temperature=temperature)))
    return out


WEIGHTS = Path(__file__).with_name("tiny_lm_weights.npz")


def save(p, path=WEIGHTS):
    np.savez(path, **p)


def load(path=WEIGHTS):
    """Trained weights. Train once with `python3 -m apps.tiny_lm`, then serve from this file."""
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


# ============================================================
# Demo and checks
# ============================================================

if __name__ == "__main__":
    files = [Path(a) for a in sys.argv[1:]] or sorted(Path(__file__).parents[1].glob("theories/*.md"))
    data = b"\n".join(f.read_bytes() for f in files)   # bytes, not text: any encoding trains, nothing to decode
    if len(data) < 10_000:
        sys.exit(f"{len(data)} bytes is too little to learn from: give at least 10,000")
    ids = np.frombuffer(data, dtype=np.uint8).astype(int)
    cut = int(len(ids) * 0.9)                          # last 10% unseen: no shuffling, order is the data
    train_ids, test_ids = ids[:cut], ids[cut:]
    V = VOCAB
    print(f"{len(files)} files  {len(ids)} bytes  {len(np.unique(ids))} distinct  train {len(train_ids)}  test {len(test_ids)}")

    # gradient check on a tiny model: hand-written backward vs finite differences
    rng = np.random.default_rng(1)
    small = init(V, 4, 5, rng)
    xs, ys = batch(train_ids, 2, 5, rng)
    shapes = {k: v.shape for k, v in small.items()}
    flat = np.concatenate([v.ravel() for v in small.values()])

    def unflatten(w):
        out, i = {}, 0
        for k, s in shapes.items():
            size = int(np.prod(s))
            out[k] = np.asarray(w[i:i + size]).reshape(s)
            i += size
        return out

    numeric = np.array(numerical_gradient(lambda w: loss(unflatten(w), xs, ys), list(flat)))
    hand = np.concatenate([backward(small, xs, ys)[k].ravel() for k in shapes])
    rel = np.abs(hand - numeric).max() / np.abs(numeric).max()
    print(f"gradient check: relative error {rel:.1e}")
    assert rel < 1e-6, "backward() disagrees with finite differences"

    # causal: changing a later byte must not change earlier predictions
    x2 = xs.copy()
    x2[:, -1] = (x2[:, -1] + 1) % V
    assert np.allclose(forward(small, xs)[0][:, :-1], forward(small, x2)[0][:, :-1]), "attention sees the future"

    p = train(train_ids, test_ids, V)
    uniform, bigram = np.log(V), bigram_loss(train_ids, test_ids, V)
    test = evaluate(p, test_ids, 32)
    print(f"test loss  random {uniform:.3f}  bigram {bigram:.3f}  attention {test:.3f}")

    sample = decode(generate(p, encode("The "), 300, np.random.default_rng(0)))
    print("\n--- sample ---\n" + sample + "\n--------------")

    assert test < bigram < uniform, "attention must beat a no-context model, which must beat random"

    # only a model that passed the checks gets saved for serving
    save(p)
    assert np.isclose(evaluate(load(), test_ids, 32), test)
    print(f"saved {WEIGHTS.name}")
    print("ok")
