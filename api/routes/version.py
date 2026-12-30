"""Which code and which model files this process is serving. Behind the key: it names files."""
import hashlib
from pathlib import Path

from fastapi import APIRouter

from api.core.config import GIT_SHA
from api.core.security import secured

router = APIRouter(tags=["health"], dependencies=secured)

ROOT = Path(__file__).parents[2]


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


# hashed once at startup: identifies the exact weights, so two servers can be compared
# and a bad answer traced back to the file that produced it
MODELS = {p.name: _sha(p) for p in sorted([*ROOT.glob("apps/*_weights.npz"), *ROOT.glob("apps/*_model.pkl"), ROOT / "theories/glossary.md"]) if p.exists()}


@router.get("/version")
def version():
    return {"git_sha": GIT_SHA, "models": MODELS}
