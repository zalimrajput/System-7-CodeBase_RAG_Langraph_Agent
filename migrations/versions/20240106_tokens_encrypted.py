"""Store GitHub OAuth tokens encrypted at rest.

Every GitHub read and index is a read-only GET that reuses the acting user's
stored OAuth token, so that secret lives in the database.  This migration adds
two encrypted columns (``access_token_encrypted`` / ``refresh_token_encrypted``),
fernets the existing plaintext values, and drops the plaintext columns.  The
application layer now stores/reads the encrypted forms and decrypts them only in
the owning process.

Revision ID: 20240106_tokens_encrypted
Revises: 20240105_repos_per_user
Create Date: 2024-01-06 00:00:00.000000
"""
import os
import pathlib
from typing import Any

from alembic import op
import sqlalchemy as sa
from sqlalchemy.engine import Connection

TEXT = sa.Text()

revision = "20240106_tokens_encrypted"
down_revision = "20240105_repos_per_user"
branch_labels = None
depends_on = None

_ENCRYPTION_KEY_FILE = pathlib.Path(__file__).resolve().parents[2] / "backend" / "github_encryption_key.txt"


def _fernet_key() -> bytes:
    env_key = os.getenv("GITHUB_ENCRYPTION_KEY")
    if env_key:
        raw = env_key.strip()
        if len(raw) != 44 or not all(c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-" for c in raw):
            raise RuntimeError(
                "GITHUB_ENCRYPTION_KEY must be a 32-byte URL-safe base64 value (44 chars)."
            )
        return raw.encode("ascii")
    if _ENCRYPTION_KEY_FILE.exists():
        key = _ENCRYPTION_KEY_FILE.read_bytes()
        if len(key) == 44:
            return key
    import cryptography.fernet as fernet_lib

    key = fernet_lib.Fernet.generate_key()
    _ENCRYPTION_KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    _ENCRYPTION_KEY_FILE.write_bytes(key)
    _ENCRYPTION_KEY_FILE.chmod(0o600)
    return key


def _encrypt_batch(conn: Connection, column: str, plaintext_col: str) -> int:
    """Fernet-encrypt every non-null plaintext value and store the blob."""
    rows = conn.execute(sa.text(f"SELECT id, {plaintext_col} FROM github_accounts WHERE {plaintext_col} IS NOT NULL")).fetchall()
    if not rows:
        return 0
    import cryptography.fernet as fernet_lib

    f = fernet_lib.Fernet(_fernet_key())
    prefix = b"fernet-v1:"
    written = 0
    for row in rows:
        value = row._mapping[plaintext_col]
        plaintext = value if isinstance(value, bytes) else str(value).encode("utf-8")
        blob = (
            plaintext
            if plaintext.startswith(prefix)
            else prefix + f.encrypt(plaintext)
        )
        conn.execute(
            sa.text(f"UPDATE github_accounts SET {column} = :blob WHERE id = :id"),
            {"blob": blob.decode("ascii"), "id": row._mapping["id"]},
        )
        written += 1
    return written


def upgrade() -> None:
    # Add the encrypted columns (keep the plaintext columns so the backfill is
    # reversible at the migration level if ever needed).
    op.add_column("github_accounts", sa.Column("access_token_encrypted", TEXT, nullable=True))
    op.add_column("github_accounts", sa.Column("refresh_token_encrypted", TEXT, nullable=True))

    # Backfill: fernet-encrypt every existing token into the new columns.
    conn = op.get_bind()
    written = _encrypt_batch(conn, "access_token_encrypted", "access_token")
    written += _encrypt_batch(conn, "refresh_token_encrypted", "refresh_token")
    if written:
        print(f"[token-migration] encrypted {written} stored tokens at revision {revision}")

    # Drop the plaintext columns now that every existing row is encrypted.
    op.drop_column("github_accounts", "access_token")
    op.drop_column("github_accounts", "refresh_token")


def downgrade() -> None:
    # Recreate the plaintext columns and decrypt the blobs back into them.
    import cryptography.fernet as fernet_lib

    op.add_column("github_accounts", sa.Column("access_token", TEXT, nullable=True))
    op.add_column("github_accounts", sa.Column("refresh_token", TEXT, nullable=True))

    conn = op.get_bind()
    f = fernet_lib.Fernet(_fernet_key())
    prefix = b"fernet-v1:"
    rows = conn.execute(
        sa.text(
            "SELECT id, access_token_encrypted, refresh_token_encrypted "
            "FROM github_accounts"
        )
    ).fetchall()
    for row in rows:
        for token_column, plaintext_column in (
            ("access_token_encrypted", "access_token"),
            ("refresh_token_encrypted", "refresh_token"),
        ):
            value = row._mapping[token_column]
            if value is None:
                continue
            ciphertext = (
                value if isinstance(value, bytes) else str(value).encode("utf-8")
            )
            plaintext = (
                f.decrypt(ciphertext[len(prefix):])
                if ciphertext.startswith(prefix)
                else ciphertext
            )
            conn.execute(
                sa.text(
                    f"UPDATE github_accounts SET {plaintext_column} = :plain "
                    "WHERE id = :id"
                ),
                {
                    "plain": plaintext.decode("utf-8"),
                    "id": row._mapping["id"],
                },
            )
    op.drop_column("github_accounts", "access_token_encrypted")
    op.drop_column("github_accounts", "refresh_token_encrypted")
