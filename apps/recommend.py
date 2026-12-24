"""Recommendation engine: matrix factorisation with biases, trained with gradient descent.

Run:  python3 -m apps.recommend      (checks, prints ok)
Data: fake ratings from hidden user/item biases and genre tastes, so we know what "right" looks like.

Ratings are stored sparse, as three arrays (user, item, rating), one entry per
known rating. Cost per step is O(ratings * k), never O(users * items).
"""
import time

import numpy as np

from utils.gradients import numerical_gradient
from utils.matrices import cosine_all


# ============================================================
# Part 1: fake ratings
# ============================================================
# rating = 3 + user bias (harsh or generous) + item bias (good or bad item)
#            + taste(user, item's genre) + noise

def simulate(n_users, n_items, n_genres, n_ratings, rng, noise=0.3):
    """(users, items, ratings) arrays, each item's genre, and the hidden
    tastes (users, genres), kept only to grade the recommendations."""
    genre = rng.integers(n_genres, size=n_items)
    taste = rng.normal(0, 1, (n_users, n_genres))
    bu, bi = rng.normal(0, 0.5, n_users), rng.normal(0, 0.5, n_items)
    # unique random (user, item) cells: a user rates an item at most once
    cells = np.unique(rng.integers(0, n_users * n_items, int(n_ratings * 1.1)))
    cells = rng.permutation(cells)[:n_ratings]
    u, i = cells // n_items, cells % n_items
    r = 3 + bu[u] + bi[i] + taste[u, genre[i]] + rng.normal(0, noise, len(u))
    return (u, i, r), genre, taste


def split(data, frac, rng):
    """Hide a random fraction of the ratings. Returns (kept, hidden)."""
    pick = rng.random(len(data[0])) < frac
    return tuple(a[~pick] for a in data), tuple(a[pick] for a in data)


# ============================================================
# Part 2: the model
# ============================================================
#   prediction  p = mu + bu[u] + bi[i] + U[u] . V[i]       one per known rating
#   error       e = p - r
#   loss        L = mean(e^2) + lam * mean(|U[u]|^2 + |V[i]|^2 + bu[u]^2 + bi[i]^2)
#
# The penalty is averaged over the same ratings as the error, so lam is on the
# same scale as the loss, and a row is penalised once per rating it appears in.
# Rows nobody rated get no gradient at all.
#
# Gradients (n = number of ratings), scattered back to the rows they came from:
#   dU[u] += 2/n * (e * V[i] + lam * U[u])
#   dV[i] += 2/n * (e * U[u] + lam * V[i])
#   dbu[u] += 2/n * (e + lam * bu[u]),  dbi[i] likewise

def init(n_users, n_items, k, rng):
    return {"U": rng.normal(0, 0.1, (n_users, k)), "V": rng.normal(0, 0.1, (n_items, k)),
            "bu": np.zeros(n_users), "bi": np.zeros(n_items)}


def predict(p, mu, u, i):
    return mu + p["bu"][u] + p["bi"][i] + np.einsum("nk,nk->n", p["U"][u], p["V"][i])


def loss(p, mu, data, lam):
    u, i, r = data
    e = predict(p, mu, u, i) - r
    reg = (p["U"][u] ** 2).sum(1) + (p["V"][i] ** 2).sum(1) + p["bu"][u] ** 2 + p["bi"][i] ** 2
    return np.mean(e ** 2) + lam * np.mean(reg)


def backward(p, mu, data, lam):
    u, i, r = data
    e = predict(p, mu, u, i) - r
    c = 2 / len(r)
    g = {k: np.zeros_like(v) for k, v in p.items()}
    np.add.at(g["U"], u, c * (e[:, None] * p["V"][i] + lam * p["U"][u]))
    np.add.at(g["V"], i, c * (e[:, None] * p["U"][u] + lam * p["V"][i]))
    g["bu"] = np.bincount(u, c * (e + lam * p["bu"][u]), minlength=len(p["bu"]))
    g["bi"] = np.bincount(i, c * (e + lam * p["bi"][i]), minlength=len(p["bi"]))
    return g


def rmse(p, mu, data):
    u, i, r = data
    return float(np.sqrt(np.mean((predict(p, mu, u, i) - r) ** 2)))


def train(train_data, val_data, n_users, n_items, k=8, lam=0.05, lr=0.02, steps=2000,
          patience=50, seed=0, log_every=100):
    """Full-batch Adam with early stopping on the validation ratings.
    Returns (best params, mu).

    Adam, not plain gradient descent: with a mean loss, a user with 3 ratings
    gets a gradient 100x smaller than one with 300. Adam scales each weight's
    step by its own gradient size, so both learn at the same speed."""
    rng = np.random.default_rng(seed)
    mu = float(np.mean(train_data[2]))
    p = init(n_users, n_items, k, rng)
    m = {key: np.zeros_like(v) for key, v in p.items()}
    s = {key: np.zeros_like(v) for key, v in p.items()}
    best, best_p, since = np.inf, None, 0
    for t in range(1, steps + 1):
        g = backward(p, mu, train_data, lam)
        for key in p:
            m[key] = 0.9 * m[key] + 0.1 * g[key]
            s[key] = 0.999 * s[key] + 0.001 * g[key] ** 2
            p[key] -= lr * (m[key] / (1 - 0.9 ** t)) / (np.sqrt(s[key] / (1 - 0.999 ** t)) + 1e-8)
        val = rmse(p, mu, val_data)
        if t % log_every == 0:
            print(f"step {t:5d}  train rmse {rmse(p, mu, train_data):.3f}  val rmse {val:.3f}")
        if val < best:
            best, best_p, since = val, {key: v.copy() for key, v in p.items()}, 0
        else:
            since += 1
            if since == patience:                  # val stopped improving: overfitting from here on
                print(f"early stop at step {t}, best val rmse {best:.3f}")
                break
    return best_p, mu


# ============================================================
# Part 3: use it
# ============================================================

def recommend(p, mu, seen, user, n=10):
    """Top-n items the user hasn't rated, best predicted first.
    A user with no ratings has U[user] near 0 and bu = 0, so this falls back to
    the best items overall (mu + bi): cold start handled by the biases."""
    scores = mu + p["bi"] + p["V"] @ p["U"][user]  # bu is the same for every item, skip it
    scores[list(seen)] = -np.inf
    top = np.argpartition(-scores, n)[:n]           # O(items), then sort only the n winners
    return top[np.argsort(-scores[top])].tolist()


def similar(p, item, n=5):
    """Items whose V row points the same way: cosine between rows of V."""
    scores = cosine_all(p["V"], p["V"][item])
    scores[item] = -np.inf                          # not itself
    return np.argsort(-scores)[:n].tolist()


def seen_by_user(data, n_users):
    """[set of item ids] per user."""
    out = [set() for _ in range(n_users)]
    for u, i in zip(data[0].tolist(), data[1].tolist()):
        out[u].add(i)
    return out


def recall_at(rank_fn, seen, test_data, n=10, liked=4.0):
    """Of the test items each user liked (rating >= liked), what fraction made
    their top-n? Averaged over users who liked at least one. The real job of a
    recommender: put the good items on the first screen."""
    u, i, r = test_data
    hits = []
    for user in np.unique(u[r >= liked]):
        want = set(i[(u == user) & (r >= liked)].tolist())
        top = set(rank_fn(user, seen[user], n))
        hits.append(len(want & top) / len(want))
    return float(np.mean(hits))


# ============================================================
# Demo and checks
# ============================================================

if __name__ == "__main__":
    n_users, n_items, n_genres = 2000, 1000, 6
    rng = np.random.default_rng(0)
    data, genre, taste = simulate(n_users, n_items, n_genres, n_ratings=100_000, rng=rng)
    rest, test = split(data, 0.1, rng)
    tr, val = split(rest, 0.1, rng)
    print(f"{n_users} users x {n_items} items, ratings: train {len(tr[2])}  val {len(val[2])}  test {len(test[2])}")

    # gradient check on a tiny problem: hand-written backward vs finite differences
    small_data = (np.array([0, 0, 1, 2, 2, 3]), np.array([0, 2, 1, 0, 2, 1]),
                  np.array([4.0, 2.0, 5.0, 3.0, 1.0, 4.5]))
    small = init(4, 3, 2, np.random.default_rng(1))
    small["bu"], small["bi"] = np.random.default_rng(2).normal(0, 0.3, 4), np.random.default_rng(3).normal(0, 0.3, 3)
    shapes = {k: v.shape for k, v in small.items()}

    def unflatten(w):
        out, at = {}, 0
        for key, sh in shapes.items():
            size = int(np.prod(sh))
            out[key] = np.asarray(w[at:at + size]).reshape(sh)
            at += size
        return out

    flat = np.concatenate([v.ravel() for v in small.values()])
    numeric = np.array(numerical_gradient(lambda w: loss(unflatten(w), 3.0, small_data, 0.1), list(flat)))
    g = backward(small, 3.0, small_data, 0.1)
    hand = np.concatenate([g[key].ravel() for key in shapes])
    rel = np.abs(hand - numeric).max() / max(np.abs(hand).max(), np.abs(numeric).max())
    print(f"gradient check: relative error {rel:.1e}")
    assert rel < 1e-6, "backward() disagrees with finite differences"

    p, mu = train(tr, val, n_users, n_items)

    # rating accuracy vs baselines
    item_sum = np.bincount(tr[1], tr[2], minlength=n_items)
    item_cnt = np.bincount(tr[1], minlength=n_items)
    item_mean = (item_sum + 5 * mu) / (item_cnt + 5)   # shrink items with few ratings toward mu
    item_rmse = float(np.sqrt(np.mean((item_mean[test[1]] - test[2]) ** 2)))
    test_rmse = rmse(p, mu, test)
    print(f"test rmse  model {test_rmse:.3f}  item mean {item_rmse:.3f}  (noise floor 0.3)")
    assert test_rmse < 0.6 * item_rmse, "model must clearly beat the item-mean baseline"

    # ranking: recall@10 vs recommending the best-rated items to everyone
    seen = seen_by_user(rest, n_users)               # val counts as seen: it was used for training
    model_rank = lambda user, s, n: recommend(p, mu, s, user, n)

    def popular_rank(user, s, n):
        scores = item_mean.copy()
        scores[list(s)] = -np.inf
        return np.argsort(-scores)[:n].tolist()

    rec_model, rec_pop = recall_at(model_rank, seen, test), recall_at(popular_rank, seen, test)
    print(f"recall@10  model {rec_model:.3f}  best-rated-for-everyone {rec_pop:.3f}")
    assert rec_model > 1.5 * rec_pop, "personal picks must beat one list for everyone"

    # never recommends something already rated; picks fit the user's hidden taste
    fit = []
    for user in range(n_users):
        recs = recommend(p, mu, seen[user], user)
        assert not seen[user] & set(recs), "recommended an already-rated item"
        fit.append(np.mean(taste[user, genre[recs]] > 0))
    print(f"recommended items from a genre the user likes: {np.mean(fit):.0%} (random: about 50%)")
    assert np.mean(fit) > 0.85

    # similar items: nearest V row should share the genre
    same = np.mean([genre[similar(p, i, n=1)[0]] == genre[i] for i in range(n_items)])
    print(f"most similar item has the same genre: {same:.0%} (random: about 17%)")
    assert same > 0.85

    # cold start: a user with no ratings gets the best items overall, not noise
    cold = {**p, "U": np.vstack([p["U"], np.zeros(p["U"].shape[1])])}
    top_new = recommend(cold, mu, set(), n_users, n=10)
    assert set(top_new) == set(np.argsort(-p["bi"])[:10].tolist())
    print(f"new user gets the 10 best items overall: {top_new}")

    # scale: 1M ratings over 50k users x 10k items. Dense would be 500M cells per step.
    big, _, _ = simulate(50_000, 10_000, 6, 1_000_000, np.random.default_rng(1))
    bp = init(50_000, 10_000, 8, np.random.default_rng(0))
    t0 = time.perf_counter()
    for _ in range(3):
        backward(bp, 3.0, big, 0.05)
    print(f"1,000,000 ratings, 50k users x 10k items: {(time.perf_counter() - t0) / 3:.2f}s per step")
    print("ok")
