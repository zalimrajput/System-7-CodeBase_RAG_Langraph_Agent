"""
FastAPI backend for Codebase-RAG-LangGraph-Agent.

Run with:
    cd backend
    uvicorn main:app --reload --port 8000

All non-public endpoints require ``Authorization: Bearer <jwt>``. The token is
either a Supabase access token or a session token issued by the GitHub OAuth
callback (see ``auth.py``). Ownership is always derived from the token's
``sub`` claim — the client can no longer name itself.
"""

from __future__ import annotations

import os
import secrets
import uuid
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

import agent
import app as db
import auth
import github_auth as gh
import indexer

FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:3000")

# Repository access is per user. The shared GitHub App installation is only a
# fallback for deployments that explicitly opt in (useful before the frontend
# starts sending personal tokens); by default an account without its own token
# cannot list or index the installation's repositories.
ALLOW_INSTALLATION_FALLBACK = os.getenv(
    "GITHUB_ALLOW_INSTALLATION_FALLBACK", "0"
).strip().lower() in {"1", "true", "yes", "on"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Warm the DB pool (each Supabase pooler handshake costs ~1s).
    db.prewarm(4)
    yield


app = FastAPI(title="Codebase RAG Agent API", version="0.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL, "http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    # Lets the browser read the reconnect flag on GitHub authorization errors.
    expose_headers=["X-GitHub-Reconnect"],
)

# In-memory OAuth state store (single-process dev server): state -> redirect target.
_oauth_states: dict[str, str] = {}


# ─────────────────────────────── schemas ──────────────────────────────────


class ChatRequest(BaseModel):
    repo_id: str
    question: str = Field(min_length=1, max_length=4000)
    conversation_id: Optional[str] = None


class ConversationRequest(BaseModel):
    repo_id: Optional[str] = None
    title: str = Field(default="New conversation", max_length=200)


class GitHubLinkRequest(BaseModel):
    # GitHub OAuth token exposed by Supabase as ``session.provider_token``.
    access_token: str = Field(min_length=20, max_length=255)


def auth_profile_id(github_user_id: int) -> str:
    """Stable UUID for a GitHub account (profiles.id is a UUID column)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"github:{github_user_id}"))


# ──────────────────────────── auth dependencies ───────────────────────────


def current_user(user: dict[str, Any] = Depends(auth.current_user)) -> dict[str, Any]:
    """Authenticated user, with a guaranteed ``profiles`` row."""
    db.ensure_profile(user["id"], username=user.get("username"))
    return user


def owned_repo(repo_id: str, user: dict[str, Any]) -> dict[str, Any]:
    repo = db.get_repository(repo_id)
    # 404 (not 403) so a token cannot be used to probe for existing repo ids.
    if not repo or str(repo["user_id"]) != user["id"]:
        raise HTTPException(status_code=404, detail="Repository not found")
    return repo


def owned_conversation(conversation_id: str, user: dict[str, Any]) -> dict[str, Any]:
    conversation = db.get_conversation(conversation_id)
    if not conversation or str(conversation["user_id"]) != user["id"]:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conversation


# ──────────────────────────────── health ──────────────────────────────────


@app.get("/api/health")
def health() -> dict[str, Any]:
    try:
        return {"status": "ok", **db.health()}
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}


# ─────────────────────────────── auth ─────────────────────────────────────


@app.get("/api/auth/github/login")
def github_login(redirect_to: str = FRONTEND_URL) -> dict[str, str]:
    state = secrets.token_urlsafe(16)
    _oauth_states[state] = redirect_to
    return {"url": gh.get_authorization_url(state), "state": state}


@app.get("/api/auth/github/callback")
def github_callback(code: str = Query(...), state: Optional[str] = None):
    redirect_to = _oauth_states.pop(state or "", None)
    if state and redirect_to is None:
        raise HTTPException(status_code=400, detail="Invalid or expired OAuth state")

    try:
        token = gh.exchange_code_for_token(code)
        user = gh.get_authenticated_user(token["access_token"])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    user_id = auth_profile_id(user["id"])
    db.upsert_profile(
        user_id=user_id,
        username=user["login"],
        full_name=user.get("name"),
        avatar_url=user.get("avatar_url"),
    )
    db.upsert_github_account(
        user_id=user_id,
        github_user_id=user["id"],
        github_username=user["login"],
        access_token=token["access_token"],
        refresh_token=token.get("refresh_token"),
    )

    session = auth.create_session_token(user_id, username=user["login"])

    if redirect_to:
        # The token goes in the fragment so it is never sent to (or logged by) a
        # server; the UI reads it from window.location.hash.
        return RedirectResponse(f"{redirect_to}#token={session}", status_code=302)

    # Non-browser clients (curl, scripts) get the token directly.
    return {"access_token": session, "token_type": "bearer", "user_id": user_id}


@app.get("/api/auth/me")
def me(user: dict[str, Any] = Depends(current_user)) -> dict[str, Any]:
    account = db.get_github_account(user["id"])
    return {
        "user": db.get_profile(user["id"]),
        "provider": user["provider"],
        # Never return stored tokens to the browser.
        "github": (
            {
                "github_user_id": account.get("github_user_id"),
                "github_username": account.get("github_username"),
                "connected_at": account.get("connected_at"),
                "has_repository_token": bool(account.get("access_token")),
            }
            if account
            else None
        ),
    }


@app.post("/api/auth/github/link")
def link_github_account(
    body: GitHubLinkRequest,
    user: dict[str, Any] = Depends(current_user),
) -> dict[str, Any]:
    """Store the caller's GitHub OAuth token for their own repository access.

    Supabase performs the sign-in and exposes the GitHub token as
    ``session.provider_token``; the frontend posts it here once so the backend
    can list and index that user's repositories instead of the shared app
    installation.
    """
    try:
        github_user = gh.get_authenticated_user(body.access_token)
    except Exception as exc:
        raise HTTPException(
            status_code=401, detail=f"GitHub rejected the token: {exc}"
        ) from exc

    account = db.adopt_github_account(
        user_id=user["id"],
        github_user_id=github_user["id"],
        github_username=github_user["login"],
        access_token=body.access_token,
    )
    if account is None:
        raise HTTPException(
            status_code=409,
            detail="That GitHub account is already connected to another user.",
        )
    return {
        "linked": True,
        "github_username": account.get("github_username"),
    }


# ───────────────────────────── repositories ───────────────────────────────


def personal_github_token(user: dict[str, Any]) -> Optional[str]:
    """The caller's own GitHub token, or 403 when repository access needs one."""
    account = db.get_github_account(user["id"]) or {}
    token = account.get("access_token")
    if token or ALLOW_INSTALLATION_FALLBACK:
        return token
    raise HTTPException(
        status_code=403,
        detail=(
            "Connect your GitHub account to access your own repositories. "
            "Sign in with GitHub and allow repository access, then try again."
        ),
        headers={"X-GitHub-Reconnect": "1"},
    )


@app.post("/api/repos/sync")
def sync_repos(user: dict[str, Any] = Depends(current_user)) -> dict[str, Any]:
    """Import the repositories the signed-in user can access with their own token.

    Accounts without a personal GitHub token are refused unless the deployment
    opts into ``GITHUB_ALLOW_INSTALLATION_FALLBACK``.
    """
    user_token = personal_github_token(user)

    try:
        if user_token:
            repos = gh.list_user_repositories(user_token)
            source = "user"
        else:
            repos = gh.list_installation_repositories()
            source = "app_installation"
    except Exception as exc:
        if "(401)" in str(exc):
            raise HTTPException(
                status_code=401,
                detail=(
                    "Your GitHub authorization is no longer valid. "
                    "Sign in again to reconnect your repositories."
                ),
                headers={"X-GitHub-Reconnect": "1"},
            ) from exc
        raise HTTPException(status_code=502, detail=f"GitHub error: {exc}") from exc

    saved = [
        db.upsert_repository(
            user_id=user["id"],
            github_repo_id=r["github_repo_id"],
            name=r["name"],
            owner=r["owner"],
            url=r["url"],
            default_branch=r["default_branch"],
        )
        for r in repos
    ]
    # The user's own repository list is authoritative: drop rows for repos they
    # no longer own (unshared, transferred or deleted), e.g. a collaborator's
    # repo that an earlier sync imported.
    removed = (
        db.prune_repositories(user["id"], [r["github_repo_id"] for r in repos])
        if source == "user"
        else 0
    )
    return {
        "count": len(saved),
        "repositories": saved,
        "source": source,
        "removed": removed,
    }


@app.get("/api/repos")
def get_repos(user: dict[str, Any] = Depends(current_user)) -> dict[str, Any]:
    return {"repositories": db.list_repositories(user["id"])}


@app.get("/api/repos/{repo_id}")
def get_repo(repo_id: str, user: dict[str, Any] = Depends(current_user)) -> dict[str, Any]:
    repo = owned_repo(repo_id, user)
    return {
        "repository": repo,
        "job": db.latest_ingestion_job(repo_id),
        "chunks": db.count_chunks(repo_id),
    }


@app.post("/api/repos/{repo_id}/index")
def index_repo(
    repo_id: str,
    background: BackgroundTasks,
    user: dict[str, Any] = Depends(current_user),
) -> dict[str, Any]:
    owned_repo(repo_id, user)
    # Indexing reads from GitHub, so it needs the caller's own token unless the
    # deployment explicitly allows the shared installation.
    personal_github_token(user)
    job_id = db.create_ingestion_job(repo_id)
    background.add_task(_safe_index, repo_id, job_id)
    return {"status": "started", "repo_id": repo_id, "job_id": job_id}


def _safe_index(repo_id: str, job_id: str) -> None:
    try:
        indexer.index_repository(repo_id, job_id)
    except Exception as exc:  # already recorded in ingestion_jobs
        print(f"[index] repo {repo_id} failed: {exc}")


# ──────────────────────────── conversations ───────────────────────────────


@app.post("/api/conversations")
def create_conversation(
    body: ConversationRequest,
    user: dict[str, Any] = Depends(current_user),
) -> dict[str, Any]:
    if body.repo_id:
        owned_repo(body.repo_id, user)
    return db.create_conversation(user["id"], body.repo_id, body.title)


@app.get("/api/conversations")
def get_conversations(user: dict[str, Any] = Depends(current_user)) -> dict[str, Any]:
    return {"conversations": db.list_conversations(user["id"])}


@app.get("/api/conversations/{conversation_id}/messages")
def get_messages(
    conversation_id: str,
    user: dict[str, Any] = Depends(current_user),
) -> dict[str, Any]:
    owned_conversation(conversation_id, user)
    return {"messages": db.list_messages(conversation_id)}


# ──────────────────────────────── chat ────────────────────────────────────


@app.post("/api/chat")
def chat(body: ChatRequest, user: dict[str, Any] = Depends(current_user)) -> dict[str, Any]:
    owned_repo(body.repo_id, user)

    if db.count_chunks(body.repo_id) == 0:
        raise HTTPException(
            status_code=409,
            detail="Repository has not been indexed yet. Start indexing and try again.",
        )

    conversation_id = body.conversation_id
    if conversation_id:
        owned_conversation(conversation_id, user)
    else:
        conversation = db.create_conversation(user["id"], body.repo_id, body.question[:80])
        conversation_id = str(conversation["id"])

    db.add_message(conversation_id, "user", body.question, user_id=user["id"])

    try:
        result = agent.run_agent(body.repo_id, body.question, user["id"])
    except Exception as exc:
        db.add_message(conversation_id, "assistant", f"Agent error: {exc}", user_id=user["id"])
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    db.add_message(
        conversation_id,
        "assistant",
        result["answer"],
        user_id=user["id"],
        retrieved_chunks=result["sources"],
        token_usage={"tokens": result["tokens"]},
    )
    db.touch_conversation(conversation_id)

    return {"conversation_id": conversation_id, **result}


@app.get("/api/runs/{run_id}/checkpoints")
def get_checkpoints(
    run_id: str,
    user: dict[str, Any] = Depends(current_user),
) -> dict[str, Any]:
    run = db.get_agent_run(run_id)
    if not run or str(run["user_id"]) != user["id"]:
        raise HTTPException(status_code=404, detail="Run not found")
    return {"run": run, "checkpoints": db.list_checkpoints(run_id)}
