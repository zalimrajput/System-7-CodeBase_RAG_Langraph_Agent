"""
GitHub integration: OAuth login and GitHub App installation access.

Two distinct credentials are used by this project:

* OAuth App credentials (GITHUB_CLIENT_ID / GITHUB_CLIENT_SECRET) — identify the
  user and give a user access token with ``repo`` scope.
* GitHub App credentials (GITHUB_APP_ID / GITHUB_INSTALLATION_ID / private key) —
  give an installation token that can read the repositories the app was
  installed on, without depending on a user session.

Per-user repository access uses the OAuth token, so each account sees and
indexes its own repositories. The installation token remains only as a
fallback for accounts that have no stored OAuth token (e.g. Supabase-only
logins).

Every repository call in this module is a ``GET``: indexing is strictly
read-only and never creates, edits or deletes anything in the user's
repository. Keep it that way when adding helpers.
"""

from __future__ import annotations

import base64
import os
import time
from typing import Any, Optional
from urllib.parse import quote, quote_plus

import requests
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

GITHUB_API = "https://api.github.com"
GITHUB_OAUTH_AUTHORIZE = "https://github.com/login/oauth/authorize"
GITHUB_OAUTH_TOKEN = "https://github.com/login/oauth/access_token"

APP_ID = os.getenv("GITHUB_APP_ID")
CLIENT_ID = os.getenv("GITHUB_CLIENT_ID")
CLIENT_SECRET = os.getenv("GITHUB_CLIENT_SECRET")
INSTALLATION_ID = os.getenv("GITHUB_INSTALLATION_ID")
REDIRECT_URI = os.getenv("GITHUB_REDIRECT_URI", "http://localhost:8000/api/auth/github/callback")

_token_cache: dict[str, Any] = {"token": None, "expires_at": 0.0}


# ───────────────────────────── private key ────────────────────────────────


def _load_private_key() -> str:
    """Read the GitHub App private key from env var contents or a file."""
    inline = os.getenv("GITHUB_PRIVATE_KEY")
    if inline:
        return inline.replace("\\n", "\n")

    path = os.getenv("GITHUB_PRIVATE_KEY_PATH", "./github-app.private-key.pem")
    if not os.path.isabs(path):
        path = os.path.join(BASE_DIR, path)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"GitHub App private key not found at {path}. "
            "Set GITHUB_PRIVATE_KEY_PATH in backend/.env to the .pem file."
        )
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def _app_jwt() -> str:
    import jwt

    now = int(time.time())
    payload = {"iat": now - 60, "exp": now + 540, "iss": APP_ID}
    return jwt.encode(payload, _load_private_key(), algorithm="RS256")


# ─────────────────────────────── OAuth ────────────────────────────────────


def get_authorization_url(state: str, redirect_uri: Optional[str] = None) -> str:
    """Build the GitHub OAuth consent URL the browser should be sent to."""
    params = {
        "client_id": CLIENT_ID,
        "redirect_uri": redirect_uri or REDIRECT_URI,
        "scope": "read:user user:email repo",
        "state": state,
        "allow_signup": "false",
    }
    query = "&".join(f"{k}={quote_plus(str(v))}" for k, v in params.items())
    return f"{GITHUB_OAUTH_AUTHORIZE}?{query}"


def exchange_code_for_token(code: str, redirect_uri: Optional[str] = None) -> dict[str, Any]:
    """Trade the OAuth ``code`` for a user access token."""
    resp = requests.post(
        GITHUB_OAUTH_TOKEN,
        data={
            "client_id": CLIENT_ID,
            "client_secret": CLIENT_SECRET,
            "code": code,
            "redirect_uri": redirect_uri or REDIRECT_URI,
        },
        headers={"Accept": "application/json"},
        timeout=20,
    )
    data = resp.json()
    if resp.status_code != 200 or "access_token" not in data:
        raise RuntimeError(f"GitHub token exchange failed: {data}")
    return data


def get_authenticated_user(user_token: str) -> dict[str, Any]:
    """Return the GitHub user for a user access token."""
    resp = requests.get(
        f"{GITHUB_API}/user",
        headers={"Authorization": f"Bearer {user_token}", "Accept": "application/vnd.github+json"},
        timeout=20,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"GitHub /user failed ({resp.status_code}): {resp.text}")
    u = resp.json()
    return {
        "id": u["id"],
        "login": u["login"],
        "name": u.get("name"),
        "avatar_url": u.get("avatar_url"),
        "email": u.get("email"),
    }


# ──────────────────────── installation access token ───────────────────────


def get_installation_token() -> str:
    """Return a cached installation token, refreshing it when near expiry."""
    if _token_cache["token"] and _token_cache["expires_at"] - 60 > time.time():
        return _token_cache["token"]

    resp = requests.post(
        f"{GITHUB_API}/app/installations/{INSTALLATION_ID}/access_tokens",
        headers={"Authorization": f"Bearer {_app_jwt()}", "Accept": "application/vnd.github+json"},
        timeout=20,
    )
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"Installation token failed ({resp.status_code}): {resp.text}")

    data = resp.json()
    _token_cache["token"] = data["token"]
    # expires_at is ISO-8601; GitHub tokens last one hour.
    _token_cache["expires_at"] = time.time() + 3000
    return data["token"]


def _gh_get(
    path: str,
    params: Optional[dict[str, Any]] = None,
    token: Optional[str] = None,
) -> Any:
    """Read-only GitHub API call.

    ``token`` is the acting user's OAuth access token; without it the shared
    installation token is used. Read-only by construction: this is the only
    request helper in the module and it only ever issues ``GET``.
    """
    resp = requests.get(
        f"{GITHUB_API}{path}",
        headers={
            "Authorization": f"Bearer {token or get_installation_token()}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        params=params,
        timeout=30,
    )
    if resp.status_code == 404:
        return None
    if resp.status_code >= 400:
        raise RuntimeError(f"GitHub GET {path} failed ({resp.status_code}): {resp.text}")
    return resp.json()


# ─────────────────────────────── repositories ─────────────────────────────


def _repo_summary(repo: dict[str, Any]) -> dict[str, Any]:
    return {
        "github_repo_id": repo["id"],
        "name": repo["name"],
        "owner": repo["owner"]["login"],
        "url": repo["html_url"],
        "default_branch": repo["default_branch"],
        "private": repo["private"],
        "description": repo.get("description"),
        "language": repo.get("language"),
    }


def list_installation_repositories() -> list[dict[str, Any]]:
    """All repositories this GitHub App installation can read."""
    repos: list[dict[str, Any]] = []
    page = 1
    while True:
        data = _gh_get("/installation/repositories", {"per_page": 100, "page": page})
        if not data:
            break
        batch = data.get("repositories", [])
        repos.extend(batch)
        if len(batch) < 100:
            break
        page += 1

    return [_repo_summary(r) for r in repos]


def list_user_repositories(user_token: str) -> list[dict[str, Any]]:
    """Repositories the *signed-in user owns*, read with their own token.

    ``affiliation=owner`` excludes repositories someone else owns that this user
    merely collaborates on, so the list matches the user's own GitHub projects
    (private ones included via the ``repo`` OAuth scope).
    """
    repos: list[dict[str, Any]] = []
    page = 1
    while True:
        batch = _gh_get(
            "/user/repos",
            {
                "affiliation": "owner",
                "per_page": 100,
                "page": page,
                "sort": "updated",
            },
            token=user_token,
        )
        if not batch:
            break
        repos.extend(batch)
        if len(batch) < 100:
            break
        page += 1

    return [_repo_summary(r) for r in repos]


def get_repository(
    owner: str, repo: str, token: Optional[str] = None
) -> Optional[dict[str, Any]]:
    return _gh_get(f"/repos/{owner}/{repo}", token=token)


def list_branches(
    owner: str, repo: str, token: Optional[str] = None
) -> list[dict[str, Any]]:
    branches: list[dict[str, Any]] = []
    page = 1
    while True:
        data = _gh_get(
            f"/repos/{owner}/{repo}/branches",
            {"per_page": 100, "page": page},
            token=token,
        )
        if not data:
            break
        branches.extend(data)
        if len(data) < 100:
            break
        page += 1
    return [{"name": b["name"], "sha": b["commit"]["sha"]} for b in branches]


def list_commits(
    owner: str,
    repo: str,
    sha: Optional[str] = None,
    limit: int = 30,
    token: Optional[str] = None,
) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"per_page": min(limit, 100)}
    if sha:
        params["sha"] = sha
    data = _gh_get(f"/repos/{owner}/{repo}/commits", params, token=token) or []
    return [
        {
            "commit_sha": c["sha"],
            "commit_message": (c["commit"].get("message") or "").split("\n")[0],
            "author": c["commit"].get("author", {}).get("name"),
            "committed_at": c["commit"].get("author", {}).get("date"),
        }
        for c in data
    ]


# ──────────────────────────────── file tree ───────────────────────────────


def get_tree(
    owner: str, repo: str, ref: str, token: Optional[str] = None
) -> list[dict[str, Any]]:
    """Recursive file listing for a ref (branch name or commit SHA)."""
    data = _gh_get(
        f"/repos/{owner}/{repo}/git/trees/{ref}",
        {"recursive": "1"},
        token=token,
    )
    if not data:
        return []
    if not data.get("truncated"):
        return [
            {"path": item["path"], "size": item.get("size", 0), "sha": item["sha"]}
            for item in data.get("tree", [])
            if item.get("type") == "blob"
        ]

    files: list[dict[str, Any]] = []
    pending_trees = [(ref, "")]
    while pending_trees:
        tree_ref, prefix = pending_trees.pop()
        subtree = _gh_get(
            f"/repos/{owner}/{repo}/git/trees/{tree_ref}", token=token
        )
        if not subtree:
            raise RuntimeError(f"GitHub tree became unavailable while listing {owner}/{repo}")
        if subtree.get("truncated"):
            raise RuntimeError(
                f"GitHub returned a truncated non-recursive tree for {owner}/{repo}"
            )
        for item in subtree.get("tree", []):
            item_path = f"{prefix}/{item['path']}".strip("/")
            if item.get("type") == "blob":
                files.append({
                    "path": item_path,
                    "size": item.get("size", 0),
                    "sha": item["sha"],
                })
            elif item.get("type") == "tree":
                pending_trees.append((item["sha"], item_path))
    return files


def _decode_blob_content(data: Optional[dict[str, Any]]) -> Optional[str]:
    if not data or data.get("encoding") != "base64":
        return None
    encoded = data.get("content")
    if encoded is None:
        return None
    try:
        return base64.b64decode(encoded).decode("utf-8")
    except (UnicodeDecodeError, ValueError):
        return None


def get_file_content(
    owner: str,
    repo: str,
    path: str,
    ref: Optional[str] = None,
    blob_sha: Optional[str] = None,
    token: Optional[str] = None,
) -> Optional[str]:
    """Fetch text by immutable Git blob SHA, falling back to the Contents API."""
    if blob_sha:
        content = _decode_blob_content(
            _gh_get(f"/repos/{owner}/{repo}/git/blobs/{blob_sha}", token=token)
        )
        if content is not None:
            return content

    encoded_path = quote(path, safe="/")
    data = _gh_get(
        f"/repos/{owner}/{repo}/contents/{encoded_path}",
        {"ref": ref} if ref else None,
        token=token,
    )
    if not data or data.get("type") != "file":
        return None
    return _decode_blob_content(data)


def get_head_sha(
    owner: str, repo: str, branch: str, token: Optional[str] = None
) -> Optional[str]:
    data = _gh_get(f"/repos/{owner}/{repo}/branches/{branch}", token=token)
    return data["commit"]["sha"] if data else None
