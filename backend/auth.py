"""
JWT authentication.

Two token types are accepted, both as ``Authorization: Bearer <token>``:

1. **Supabase access tokens** — issued by Supabase Auth. Verified with the
   project's public JWKS endpoint (ES256/RS256, the default for new projects) or,
   for older projects that still sign with the shared secret, with
   ``SUPABASE_JWT_SECRET`` (HS256).
2. **Backend session tokens** — short-lived HS256 tokens minted by
   ``/api/auth/github/callback`` for the GitHub OAuth login flow, signed with
   ``SESSION_JWT_SECRET``. This keeps the GitHub sign-in working without a
   Supabase client on the frontend.

Every token must carry a ``sub`` claim; that value is the user id used for the
ownership checks against ``profiles.id``.
"""

from __future__ import annotations

import os
import secrets
import threading
import time
import uuid
from typing import Any, Optional

import jwt
from dotenv import load_dotenv
from fastapi import Header, HTTPException, status

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

SUPABASE_URL = (os.getenv("SUPABASE_URL") or "").rstrip("/")
SUPABASE_JWT_SECRET = os.getenv("SUPABASE_JWT_SECRET") or ""
SESSION_JWT_SECRET = os.getenv("SESSION_JWT_SECRET") or ""

SESSION_ISSUER = "codebase-rag-backend"
SESSION_AUDIENCE = "authenticated"
SUPABASE_AUDIENCE = "authenticated"  # Supabase's default authenticated audience
SESSION_TTL_SECONDS = int(os.getenv("SESSION_TTL_HOURS", "168")) * 3600  # 7 days
SUPABASE_ISSUER = f"{SUPABASE_URL}/auth/v1" if SUPABASE_URL else None
SUPABASE_JWKS_URL = f"{SUPABASE_ISSUER}/.well-known/jwks.json" if SUPABASE_URL else None

# Supabase tokens are signed with ES256 (new projects) or RS256; older projects
# use HS256 with the shared JWT secret.
ASYMMETRIC_ALGS = ["ES256", "RS256", "EdDSA"]

_jwks_client: Optional[jwt.PyJWKClient] = None
_jwks_lock = threading.Lock()

_warned_no_secret = False


class AuthError(Exception):
    """Raised when a token is missing, malformed, expired or unverifiable."""


# ───────────────────────────── session tokens ─────────────────────────────


def _session_secret() -> str:
    """Secret for backend-issued sessions.

    Falls back to a random per-process secret (sessions then die on restart)
    so a missing env var degrades safely instead of accepting unsigned tokens.
    """
    global SESSION_JWT_SECRET, _warned_no_secret
    if not SESSION_JWT_SECRET:
        if not _warned_no_secret:
            print(
                "[auth] SESSION_JWT_SECRET is not set — generating an ephemeral "
                "secret; GitHub sessions will be invalidated when the server restarts."
            )
            _warned_no_secret = True
        SESSION_JWT_SECRET = secrets.token_urlsafe(48)
    return SESSION_JWT_SECRET


def create_session_token(user_id: str, username: Optional[str] = None) -> str:
    """Mint a signed session token for a GitHub-authenticated user."""
    now = int(time.time())
    payload = {
        "iss": SESSION_ISSUER,
        "aud": SESSION_AUDIENCE,
        "sub": user_id,
        "iat": now,
        "exp": now + SESSION_TTL_SECONDS,
        "provider": "github",
        "username": username,
    }
    return jwt.encode(payload, _session_secret(), algorithm="HS256")


def _verify_session_token(token: str) -> dict[str, Any]:
    try:
        return jwt.decode(
            token,
            _session_secret(),
            algorithms=["HS256"],
            audience=SESSION_AUDIENCE,
            issuer=SESSION_ISSUER,
            options={"require": ["exp", "sub"]},
        )
    except jwt.PyJWTError as exc:
        raise AuthError(f"Invalid session token: {exc}") from exc


# ──────────────────────────── supabase tokens ─────────────────────────────


def _jwks() -> jwt.PyJWKClient:
    global _jwks_client
    if _jwks_client is None:
        with _jwks_lock:
            if _jwks_client is None:
                if not SUPABASE_JWKS_URL:
                    raise AuthError("SUPABASE_URL is not configured")
                _jwks_client = jwt.PyJWKClient(SUPABASE_JWKS_URL, cache_keys=True, lifespan=300)
    return _jwks_client


def _verify_supabase_token(token: str, alg: Optional[str]) -> dict[str, Any]:
    if not SUPABASE_ISSUER:
        raise AuthError("SUPABASE_URL is not configured")

    decode_opts = {"require": ["exp", "sub"]}

    # 1. Shared-secret projects (HS256) — only possible when the secret is known.
    if alg == "HS256" or SUPABASE_JWT_SECRET:
        if SUPABASE_JWT_SECRET:
            try:
                return jwt.decode(
                    token,
                    SUPABASE_JWT_SECRET,
                    algorithms=["HS256"],
                    audience=SUPABASE_AUDIENCE,
                    issuer=SUPABASE_ISSUER,
                    options=decode_opts,
                )
            except jwt.PyJWTError:
                pass  # fall through to JWKS (mixed signing keys are possible)

    # 2. Asymmetric projects (ES256/RS256) verified against the public JWKS.
    try:
        signing_key = _jwks().get_signing_key_from_jwt(token)
    except Exception as exc:
        raise AuthError(f"Unknown signing key: {exc}") from exc

    try:
        return jwt.decode(
            token,
            signing_key.key,
            algorithms=ASYMMETRIC_ALGS,
            audience=SUPABASE_AUDIENCE,
            issuer=SUPABASE_ISSUER,
            options=decode_opts,
        )
    except jwt.PyJWTError as exc:
        raise AuthError(f"Invalid Supabase token: {exc}") from exc


# ─────────────────────────────── public API ───────────────────────────────


def verify_token(token: str) -> dict[str, Any]:
    """Verify a bearer token and return the authenticated user."""
    try:
        header = jwt.get_unverified_header(token)
        # ``iss`` is read unverified only to choose the verification path; it is
        # checked again during signature verification.
        claims = jwt.decode(
            token,
            options={"verify_signature": False, "verify_aud": False, "verify_exp": False},
        )
    except jwt.PyJWTError as exc:
        raise AuthError(f"Malformed token: {exc}") from exc

    if claims.get("iss") == SESSION_ISSUER:
        payload = _verify_session_token(token)
    else:
        payload = _verify_supabase_token(token, header.get("alg"))

    user_id = payload.get("sub")
    if not user_id:
        raise AuthError("Token has no subject")
    # All ownership columns are UUIDs; reject anything else instead of failing
    # later inside a database call.
    try:
        uuid.UUID(str(user_id))
    except (ValueError, AttributeError, TypeError) as exc:
        raise AuthError("Token subject is not a UUID") from exc

    metadata = payload.get("user_metadata") or {}
    username = (
        metadata.get("user_name")
        or metadata.get("preferred_username")
        or payload.get("username")
    )
    email = payload.get("email") or metadata.get("email")

    return {
        "id": str(user_id),
        "email": email,
        "username": username,
        "provider": payload.get("provider") or ("github" if payload.get("iss") == SESSION_ISSUER else "supabase"),
        "claims": payload,
    }


def current_user(authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """FastAPI dependency: require a valid bearer token."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = authorization.split(" ", 1)[1].strip()
    try:
        return verify_token(token)
    except AuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
        ) from exc
