"""Authenticated encryption for persisted engine files."""
import base64
import os
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b"SPOT-AESGCM-1\0"
STATE_FILES = (
    "state.json", "banned.json", "watchlist.json",
    "heartbeat.log", "ENABLED", "PAUSE_NEW_ENTRIES",
)
REQUIRED = ("state.json", "banned.json", "ENABLED")
ALLOWED_ENCRYPTED = {n + ".enc" for n in STATE_FILES} | {"last_run.enc"}


def cipher(key=None):
    raw = key if key is not None else os.environ["STATE_KEY"]
    decoded = base64.b64decode(raw.strip(), altchars=b"-_", validate=True)
    if len(decoded) != 32:
        raise ValueError("invalid key")
    return AESGCM(decoded)


def encrypt(data, name, key=None):
    nonce = os.urandom(12)
    return MAGIC + nonce + cipher(key).encrypt(nonce, data, MAGIC + name.encode())


def decrypt(data, name, key=None):
    if not data.startswith(MAGIC):
        raise ValueError("invalid encrypted file")
    nonce = data[len(MAGIC):len(MAGIC) + 12]
    return cipher(key).decrypt(nonce, data[len(MAGIC) + 12:], MAGIC + name.encode())
