"""Recommendation engine: matrix factorisation trained with gradient descent.

Run:  python3 -m apps.recommend      (checks, prints ok)
Data: fake ratings from hidden genre tastes, so we know what "right" looks like.
"""
import numpy as np

from utils.gradients import numerical_gradient
from utils.matrices import cosine_all


# ============================================================
# Part 1: fake ratings
# ============================================================
# Each item has one genre. Each user likes some genres, dislikes others.
# rating = 3 + taste(user, genre) + noise. Users only rated a few items.

def simulate(n_users, n_items, n_genres, known, rng, noise=0.3):
    """R (users, items) with NaN for unrated cells, each item's genre, and the
    hidden tastes (users, genres), kept only to grade the recommendations."""
    genre = rng.integers(n_genres, size=n_items)
    taste = rng.normal(0, 1, (n_users, n_genres))
    R = 3 + taste[:, genre] + rng.normal(0, noise, (n_users, n_items))
    R[rng.random(R.shape) > known] = np.nan
    return R, genre, taste


def split(R, test, rng):
    """Hide a fraction of the known cells for testing."""
    train, held = R.copy(), np.full_like(R, np.nan)
    i, j = np.nonzero(~np.isnan(R))
    pick = rng.random(len(i)) < test
    train[i[pick], j[pick]] = np.nan
    held[i[pick], j[pick]] = R[i[pick], j[pick]]
    return train, held


# ============================================================
# Part 2: the model
# ============================================================
#   prediction  P = mu + U @ V.T        U (users, k), V (items, k)
#   error       E = (P - R) on known cells, 0 elsewhere
#   loss        L = sum(E^2) / n_known + lam * (|U|^2 + |V|^2)
#   gradients   dU = 2/n * E @ V + 2 lam U
#               dV = 2/n * E.T @ U + 2 lam V
# lam (L2 penalty) stops U, V from memorising the few known cells.

def init(n_users, n_items, k, rng):
    return {"U": rng.normal(0, 0.1, (n_users, k)), "V": rng.normal(0, 0.1, (n_items, k))}


def errors(p, R, mu):
    E = mu + p["U"] @ p["V"].T - R
    return np.where(np.isnan(R), 0.0, E)          # unknown cells add no error


def loss(p, R, mu, lam):
    E = errors(p, R, mu)
    n = np.count_nonzero(~np.isnan(R))
    return (E ** 2).sum() / n + lam * ((p["U"] ** 2).sum() + (p["V"] ** 2).sum())


def backward(p, R, mu, lam):
    E = errors(p, R, mu)
    n = np.count_nonzero(~np.isnan(R))
    return {"U": 2 / n * E @ p["V"] + 2 * lam * p["U"],
            "V": 2 / n * E.T @ p["U"] + 2 * lam * p["V"]}


def rmse(p, R, mu):
    E = errors(p, R, mu)
    return np.sqrt((E ** 2).sum() / np.count_nonzero(~np.isnan(R)))


def train(R, R_test, k=8, lam=1e-4, lr=None, steps=3000, seed=0, log_every=500):
    """Full-batch gradient descent. Returns (params, mu)."""
    rng = np.random.default_rng(seed)
    mu = np.nanmean(R)
    p = init(*R.shape, k, rng)
    # lr scales with cells per row/column: each U row sums n/users errors
    lr = lr or 0.5 * np.count_nonzero(~np.isnan(R)) / max(R.shape)
    for step in range(steps + 1):
        if step % log_every == 0:
            print(f"step {step:5d}  train rmse {rmse(p, R, mu):.3f}  test rmse {rmse(p, R_test, mu):.3f}")
        g = backward(p, R, mu, lam)
        p["U"] -= lr * g["U"]
        p["V"] -= lr * g["V"]
    return p, mu


# ============================================================
# Part 3: use it
# ============================================================

def recommend(p, mu, R, user, n=5):
    """Top-n items the user hasn't rated, best predicted first."""
    scores = mu + p["V"] @ p["U"][user]
    scores[~np.isnan(R[user])] = -np.inf           # already seen
    return np.argsort(-scores)[:n].tolist()


def similar(p, item, n=5):
    """Items whose V row points the same way: cosine between rows of V."""
    scores = cosine_all(p["V"], p["V"][item])
    scores[item] = -np.inf                          # not itself
    return np.argsort(-scores)[:n].tolist()


# ============================================================
# Demo and checks
# ============================================================

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    R, genre, taste = simulate(n_users=500, n_items=300, n_genres=6, known=0.1, rng=rng)
    R_train, R_test = split(R, test=0.2, rng=rng)
    print(f"R {R.shape}  known {np.mean(~np.isnan(R)):.0%}  "
          f"train cells {np.count_nonzero(~np.isnan(R_train))}  test cells {np.count_nonzero(~np.isnan(R_test))}")

    # gradient check on a tiny problem: hand-written backward vs finite differences
    Rs = R_train[:6, :5].copy()
    Rs[0, 0] = 4.0                                  # make sure at least one cell is known
    small = init(6, 5, 3, np.random.default_rng(1))
    mu_s, lam = np.nanmean(Rs), 0.01

    def unflatten(w):
        w = np.asarray(w)
        return {"U": w[:18].reshape(6, 3), "V": w[18:].reshape(5, 3)}

    flat = np.concatenate([small["U"].ravel(), small["V"].ravel()])
    numeric = np.array(numerical_gradient(lambda w: loss(unflatten(w), Rs, mu_s, lam), list(flat)))
    g = backward(small, Rs, mu_s, lam)
    hand = np.concatenate([g["U"].ravel(), g["V"].ravel()])
    rel = np.abs(hand - numeric).max() / max(np.abs(hand).max(), np.abs(numeric).max())
    print(f"gradient check: relative error {rel:.1e}")
    assert rel < 1e-6, "backward() disagrees with finite differences"

    p, mu = train(R_train, R_test)

    # baselines: predict the global mean, or each item's own mean
    global_rmse = np.sqrt(np.nanmean((R_test - mu) ** 2))
    item_mean = np.where(np.isnan(np.nanmean(R_train, axis=0)), mu, np.nanmean(R_train, axis=0))
    item_rmse = np.sqrt(np.nanmean((R_test - item_mean) ** 2))
    test_rmse = rmse(p, R_test, mu)
    print(f"test rmse  model {test_rmse:.3f}  item mean {item_rmse:.3f}  global mean {global_rmse:.3f}  "
          f"(noise floor 0.3)")
    assert test_rmse < 0.8 * item_rmse, "model must clearly beat the item-mean baseline"

    # recommendations: never already rated, and from genres the user actually likes
    hits = []
    for u in range(500):
        recs = recommend(p, mu, R_train, u)
        assert all(np.isnan(R_train[u, i]) for i in recs), "recommended an already-rated item"
        hits.append(np.mean([taste[u, genre[i]] > 0 for i in recs]))
    print(f"recommended items from a genre the user likes: {np.mean(hits):.0%} (random: about 50%)")
    assert np.mean(hits) > 0.85

    # similar items: nearest V row should share the genre
    same = np.mean([genre[similar(p, i, n=1)[0]] == genre[i] for i in range(300)])
    print(f"most similar item has the same genre: {same:.0%} (random: about 17%)")
    assert same > 0.85

    print(f"user 0 likes genres {np.flatnonzero(taste[0] > 0).tolist()}, "
          f"recommended {recommend(p, mu, R_train, 0)} with genres {genre[recommend(p, mu, R_train, 0)].tolist()}")
    print("ok")
