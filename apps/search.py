"""Semantic search over theories/glossary.md: ask a question, get the closest entries.

Run:  python3 -m apps.search                         (checks, prints ok)
      python3 -m apps.search "how do I stop overfitting"
Model: sentence-transformers all-MiniLM-L6-v2, runs locally (about 90 MB, downloaded once).
"""
import re
import sys
from pathlib import Path

import numpy as np

GLOSSARY = Path(__file__).resolve().parent.parent / "theories" / "glossary.md"
MODEL = "all-MiniLM-L6-v2"


# ============================================================
# Part 1: split the glossary into entries
# ============================================================
# An entry is a "**Term** ..." line plus the "- Example/Formula" lines under it.

def entries(text):
    """[(section, term, full entry text)] in file order."""
    out, section = [], ""
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:].split(". ", 1)[-1]          # "## 4. Training a model" -> "Training a model"
        elif line.startswith("**"):
            out.append([section, line[2:line.index("**", 2)], line])
        elif line.startswith("- ") and out:
            out[-1][2] += "\n" + line
    return [tuple(e) for e in out]


# ============================================================
# Part 2: embed once, score with one matmul
# ============================================================
#   M (k, d): one row per entry, each row length 1
#   q (d,):   the question, length 1
#   M @ q:    k dot products = k cosines, because both sides are already unit length

def normalise_rows(M):
    """Divide each row by its length once, so later cosine is just a dot product."""
    return M / np.linalg.norm(M, axis=1, keepdims=True)


class Index:
    def __init__(self, path=GLOSSARY, model_name=MODEL):
        from sentence_transformers import SentenceTransformer  # slow import, only when building
        try:
            # from the local cache, no network: a server must start even when the Hub is down
            self.model = SentenceTransformer(model_name, local_files_only=True)
        except OSError:
            self.model = SentenceTransformer(model_name)          # first run: download once
        self.entries = entries(path.read_text())
        # section in front: "Vectors. Angle: ..." helps short entries that lean on their heading
        texts = [f"{s}. {e}" for s, _, e in self.entries]
        self.M = normalise_rows(self.model.encode(texts))

    def search(self, question, k=5):
        """Top-k [(score, section, term, entry)] for a question, best first."""
        q = self.model.encode([question])[0]
        scores = self.M @ (q / np.linalg.norm(q))
        top = np.argsort(-scores)[:k]
        return [(float(scores[i]), *self.entries[i]) for i in top]


# ============================================================
# Demo and checks
# ============================================================

def show(results):
    for score, _, term, _ in results:
        print(f"  {score:.3f}  {term}")


if __name__ == "__main__":
    from utils.matrices import cosine_all

    # parsing: every bold line is one entry, examples stay attached
    es = entries(GLOSSARY.read_text())
    assert len(es) == GLOSSARY.read_text().count("\n**"), "an entry was lost or split"
    cos = next(e for e in es if e[1] == "Cosine similarity")
    assert cos[0] == "Vectors" and "- Example:" in cos[2]
    print(f"{len(es)} entries")

    index = Index()
    print(f"M {index.M.shape}")
    assert np.allclose(np.linalg.norm(index.M, axis=1), 1)

    # normalised once + M @ q gives the same scores as cosine_all, which divides every time
    q = index.model.encode(["angle"])[0]
    assert np.allclose(index.M @ (q / np.linalg.norm(q)), cosine_all(index.M, q), atol=1e-5)

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print(question)
        show(index.search(question))
        sys.exit()

    # done when: the angle question finds the cosine entry
    checks = {
        "how do I measure angle between vectors": "Cosine similarity",
        "why is my test score much worse than train": "Overfitting",
        "step size too big and the loss blows up": "Learning rate",
        "turn scores into probabilities that sum to one": "Softmax",
        "how do I find items similar to one a user liked": "Item similarity",
    }
    for question, want in checks.items():
        results = index.search(question)
        print(question)
        show(results)
        assert want in [t for _, _, t, _ in results[:3]], f"{want!r} not in top 3"
    print("ok")
