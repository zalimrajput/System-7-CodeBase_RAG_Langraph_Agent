"""Deterministic, key-managed encryption for stored GitHub tokens.

The GitHub OAuth tokens in ``github_accounts`` are single-use secrets that the
backend needs repeatedly (every GitHub read and index is a GET with the acting
user's token).  Storing them as plaintext in Postgres means any database
read/write path, backup, or support view exposes them.  This module keeps an
encrypted blob instead.

Key handling
------------
* ``GITHUB_ENCRYPTION_KEY`` is the only credential that can decrypt the tokens.
  It is a single 32 byte URL-safe base64 key (Fernet).
* If it is not set, this module generates one and writes it to
  ``backend/github_encryption_key.txt`` so restarts keep the same key.  Deployments
  that want a fixed key should export the env var instead.
* The key file is gitignored.  Changing the key re-encrypts every row and makes
  old tokens undecryptable, so treat it like a password.

Usage in the data layer
-----------------------
    from crypto import encrypt_blob, decrypt_blob

    stored = encrypt_blob(raw_token)
    raw = decrypt_blob(stored)   # raises if tampered
"""
from __future__ import annotations

import os
import pathlib
from typing import Optional

from cryptography.fernet import Fernet

BASE_DIR = pathlib.Path(__file__).resolve().parent
_KEY_FILE = BASE_DIR / "github_encryption_key.txt"

_DEFAULT_PREFIX = b"fernet-v1:"


def _load_or_create_key() -> bytes:
    env_key = os.getenv("GITHUB_ENCRYPTION_KEY")
    if env_key:
        raw = env_key.strip()
        if len(raw) != 44 or not all(c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-" for c in raw):
            raise RuntimeError(
                "GITHUB_ENCRYPTION_KEY must be a 32-byte URL-safe base64 value (44 chars). "
                "Generate one with: python -c \"from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())\""
            )
        return raw.encode("ascii")

    key = _KEY_FILE.read_bytes() if _KEY_FILE.exists() else None
    if key is None or len(key) != 44:
        key = Fernet.generate_key()
        _KEY_FILE.write_bytes(key)
        _KEY_FILE.chmod(0o600)
    return key


_KEY = _load_or_create_key()
_FERNET = Fernet(_KEY)


def encrypt_blob(plaintext: Optional[str | bytes]) -> Optional[str]:
    """Encrypt a token and return a self-identifying text blob."""
    if plaintext is None:
        return None
    raw = plaintext.encode("utf-8") if isinstance(plaintext, str) else plaintext
    return (_DEFAULT_PREFIX + _FERNET.encrypt(raw)).decode("ascii")


def decrypt_blob(ciphertext: Optional[str | bytes]) -> Optional[bytes]:
    """Return the plaintext for a stored blob, or raise on tamper/format."""
    if ciphertext is None:
        return None
    blob = ciphertext.encode("utf-8") if isinstance(ciphertext, str) else bytes(ciphertext)
    if not blob.startswith(_DEFAULT_PREFIX):
        return blob
    return _FERNET.decrypt(blob[len(_DEFAULT_PREFIX):])


def is_encrypted(blob: Optional[str | bytes]) -> bool:
    if blob is None:
        return False
    raw = blob.encode("utf-8") if isinstance(blob, str) else bytes(blob)
    return raw.startswith(_DEFAULT_PREFIX)
