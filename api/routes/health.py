from fastapi import APIRouter

router = APIRouter(tags=["health"])  # open, no key: load balancers call it


@router.get("/health")
def health():
    return {"status": "ok"}
