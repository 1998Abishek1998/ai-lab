"""POST /login: the UI password for a 12-hour session token. Only served when UI_PASSWORD_HASH is set."""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from api.core.config import UI_PASSWORD_HASH
from api.core.password import SESSION, check, make_token

router = APIRouter(tags=["login"])  # open: this is how the UI gets in


class Login(BaseModel):
    password: str = Field(min_length=1, max_length=200)  # a cap: scrypt on a 32 MB "password" would still run


# plain def: scrypt takes ~50 ms of CPU, so it runs in the thread pool, not on the event loop
@router.post("/login")
def login(body: Login):
    if not check(body.password, UI_PASSWORD_HASH):
        raise HTTPException(401, "wrong password")
    return {"token": make_token(UI_PASSWORD_HASH), "expires_in": SESSION}
