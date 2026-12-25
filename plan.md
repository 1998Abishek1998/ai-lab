# Plan

What to build with the maths already in this repo (vectors, matrices, gradients, chain rule, distributions, softmax), in order.
Each step reuses the files before it. Same rule as the rest of the repo: plain Python + numpy, every file prints `ok` when its asserts pass.

## Order

| # | Project | Uses | Status |
|---|---|---|---|
| 1 | Delivery-time neural net, trained from scratch | matrices, gradients, chain_rule, delivery_times | done (`apps/train.py`) |
| 2 | Semantic search over `theories/glossary.md` | vectors, matrices | done (`apps/search.py`) |
| 3 | Anomaly detection | distributions | done ([notes](contexts/anomaly.md)) |
| 4 | Classifier (softmax + cross-entropy) | softmax + step 1 | done (`apps/classify.py`) |
| 5 | Recommendation engine | vectors, matrices, gradients | done (`apps/recommend.py`) |
| 6 | Tiny character-level language model + attention | everything | done (`apps/tiny_lm.py`) |
| 7 | Ship one as a service | any of the above | done (`api/`, `Dockerfile`, `docker-compose.yml`) |

---

## 1. Delivery-time neural net (`train.py`)

The `3 → 16 → 1` net from the matrices notes, trained end to end.

- Forward: `X @ W1 + b1 -> relu -> @ W2 + b2`.
- Loss: mean squared error.
- Backward: chain rule by hand, one gradient per parameter (81 total).
- Update: gradient descent, `W -= lr * dW`.
- Split data into train/test, plot both losses.

Done when:
- Gradients match a numerical check (`(f(w+h) - f(w-h)) / 2h`, already done in gradients.py).
- Test loss falls and is close to train loss (no overfitting).

Learn: training loop, learning rate, overfitting, train/test split.

## 2. Semantic search (`search.py`)

Ask a question and get back the closest glossary entries.

- Split the glossary into entries, embed each one (embedding API or `sentence-transformers`).
- Stack them into `M (k, d)` and normalise the rows once.
- Score with `M @ q`, return the top-k.

Done when: "how do I measure angle between vectors" returns the cosine entry.

Next: add an LLM on top, so it answers from the retrieved entries (RAG). Switch to pgvector/FAISS only once numpy gets slow (~1M rows).

## 3. Anomaly detection (`anomaly.py`)

Flag values far from normal.

- Mean and standard deviation over a rolling window, z-score per point, flag `|z| > 3`.
- Data: fake latency, delivery times, or transactions.

Done when: injected spikes get flagged and normal noise doesn't.

## 4. Classifier (`classify.py`)

The step 1 net, with a softmax output.

- Loss: cross-entropy. Its gradient with softmax is just `probs - one_hot`.
- Data: MNIST digits or spam/not spam.

Done when: test accuracy is clearly above guessing.

## 5. Recommendation engine (`recommend.py`)

- Ratings matrix `R (users, items)`, learn `U` and `V` so that `R ≈ U @ Vᵀ` on the known cells.
- Train with gradient descent, recommend the highest predicted unseen items.
- Similar items = cosine between rows of `V`.

## 6. Tiny language model (`apps/tiny_lm.py`)

How GPT-style models work inside.

- Byte vocabulary (UTF-8, 256 ids, any language), embedding matrix, predict the next byte with softmax. Started as characters; bytes removed the "unknown character" error.
- Then add attention: `softmax(Q @ Kᵀ / √d) @ V`.
- Generate text by sampling from the softmax.

Done when: generated text looks like the training text more than random characters do.

## 7. Ship it

Pick step 1 or step 2 and put it behind an API.

- FastAPI endpoint (`POST /predict` or `POST /search`).
- Dockerfile.
- A DB only if something needs to be stored.

---

## Later, once numpy versions work

- PyTorch: rebuild step 1 and compare. Autograd should match the hand-written gradients.
- Batching, Adam optimiser, regularisation.

## Note

"Networks" here means neural networks. Computer networking isn't covered by this maths, except as data for step 3 (anomaly detection on traffic).
