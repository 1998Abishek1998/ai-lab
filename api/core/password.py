"""UI password: an scrypt hash in the env, and stateless session tokens signed from it.

Make a hash:   python3 -m api.core.password       (asks twice, prints one line)
Then:          UI_PASSWORD_HASH=scrypt:16384:8:1:<salt>:<hash>   in .env
Change it:     make a new hash and replace the line. Every session signed with the old one stops working.

A hash can't be decrypted. check() hashes the typed password again with the stored salt and compares.
":" separates the parts, not "$": docker compose and shells expand "$" inside .env values.
"""
import getpass
import hashlib
import hmac
import secrets
import time

N, R, P = 2**14, 8, 1    # 16 MB and about 50 ms per check: slow on purpose, so guessing offline is expensive
SESSION = 12 * 3600      # seconds a login lasts


def make_hash(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=N, r=R, p=P)
    return f"scrypt:{N}:{R}:{P}:{salt.hex()}:{digest.hex()}"


def parse(stored: str):
    """(n, r, p, salt, digest), or ValueError: the server refuses to start on a malformed hash."""
    parts = stored.split(":")
    if len(parts) != 6 or parts[0] != "scrypt":
        raise ValueError("UI_PASSWORD_HASH must look like scrypt:16384:8:1:<salt>:<hash>. Make one with: python3 -m api.core.password")
    n, r, p = (int(x) for x in parts[1:4])
    salt, digest = bytes.fromhex(parts[4]), bytes.fromhex(parts[5])
    if len(salt) < 16 or len(digest) < 32:
        raise ValueError("UI_PASSWORD_HASH: salt or hash too short. Make a new one with: python3 -m api.core.password")
    return n, r, p, salt, digest


def check(password: str, stored: str) -> bool:
    n, r, p, salt, digest = parse(stored)
    typed = hashlib.scrypt(password.encode(), salt=salt, n=n, r=r, p=p, dklen=len(digest))
    return secrets.compare_digest(typed, digest)


# ponytail: the signing key comes from the hash, so whoever can read the env can mint sessions; they can read
# the API keys there too. A separate SESSION_SECRET if the hash ever lives somewhere the keys don't.
def _sign(stored: str, expiry: str) -> str:
    key = hashlib.sha256(b"ai-lab session\0" + stored.encode()).digest()
    return hmac.new(key, expiry.encode(), hashlib.sha256).hexdigest()


def make_token(stored: str, now: float | None = None) -> str:
    expiry = str(int(now if now is not None else time.time()) + SESSION)
    return f"{expiry}.{_sign(stored, expiry)}"


def token_ok(token: str, stored: str, now: float | None = None) -> bool:
    expiry, _, sig = token.partition(".")
    if not expiry.isdecimal() or not secrets.compare_digest(sig.encode(), _sign(stored, expiry).encode()):
        return False
    return int(expiry) > (now if now is not None else time.time())


if __name__ == "__main__":
    first = getpass.getpass("New UI password: ")
    if len(first) < 12:
        raise SystemExit("Use 12 characters or more.")
    if getpass.getpass("Again: ") != first:
        raise SystemExit("The two don't match.")
    print(make_hash(first))
