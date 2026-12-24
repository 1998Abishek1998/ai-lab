"""Serving side of apps/recommend.py: the trained factors, loaded once."""
from apps import recommend

# once at startup; the server never trains
try:
    params, mu, seen, _ = recommend.load()
except FileNotFoundError:
    raise RuntimeError(f"no trained model at {recommend.WEIGHTS}: run python3 -m apps.recommend first") from None

n_users, n_items = len(params["U"]), len(params["V"])


def for_user(user, n):
    """[(item, predicted rating)]. user=None: a new user, best items overall.
    One (items, k) @ (k,) matvec, microseconds: no cache needed."""
    return recommend.recommend(params, mu, seen[user] if user is not None else set(), user, n)


def similar(item, n):
    """[(item, cosine)]."""
    return recommend.similar(params, item, n)
