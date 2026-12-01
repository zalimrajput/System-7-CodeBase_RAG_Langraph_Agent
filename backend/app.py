"""
Codebase-RAG-LangGraph-Agent — database access layer.

Thin psycopg2 layer over the 12 Supabase tables created by the Alembic
migration in ``migrations/versions/20240101_initial_tables.py``.

Schema summary (do not change these names without a migration):

    profiles            (id, username, full_name, role, avatar_url, ...)
    github_accounts     (id, user_id, github_user_id, github_username, access_token_encrypted, ...)
    repositories        (id, user_id, github_repo_id, name, owner, url, default_branch, indexed_commit_sha)
    repository_files    (id, repo_id, file_path, language, file_size, last_commit_sha, ...)
    code_chunks         (id, repo_id, file_id, chunk_index, line_number, content, embedding vector(768))
    ingestion_jobs      (id, repo_id, status, progress, error_message, started_at, completed_at, finished_at)
    conversations       (id, user_id, repo_id, title, ...)
    messages            (id, conversation_id, user_id, role, content, retrieved_chunks, token_usage, ...)
    agent_checkpoints   (id, run_id, agent_name, graph_state, checkpoint_data, ...)
    agent_runs          (id, agent_name, user_id, query, retrieval_count, tokens_used, status, metadata, ...)
    repository_branches (id, repo_id, branch_name, commit_sha, is_default, ...)   UNIQUE(repo_id, branch_name)
    repository_commits  (id, repo_id, commit_sha, commit_message, author, committed_at, is_indexed, ...)
                                                                            UNIQUE(repo_id, commit_sha)
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterable, Optional

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

from crypto import decrypt_blob, encrypt_blob, is_encrypted

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is not set — add it to backend/.env")

logger = logging.getLogger(__name__)

# Words ignored by the keyword-search fallback.
STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can",
    "has", "have", "how", "what", "where", "when", "why", "who", "which",
    "this", "that", "these", "those", "does", "did", "was", "were", "will",
    "would", "could", "should", "with", "from", "into", "about", "there",
    "their", "them", "they", "then", "than", "its", "our", "your", "use",
    "used", "using", "get", "got", "please", "explain", "tell", "give",
}


# ─────────────────────────── connection helpers ───────────────────────────


# Connecting through the Supabase pooler costs ~1s, and a single agent run does
# ~15 queries, so connections are reused instead of opened per query.
_POOL: "queue.LifoQueue[psycopg2.extensions.connection]" = queue.LifoQueue(maxsize=10)


def _connect():
    conn = psycopg2.connect(DATABASE_URL)
    conn.autocommit = False
    return conn


def prewarm(pool_size: int = 4) -> int:
    """Open connections up front; let the app start if the database is unavailable."""
    opened = 0
    for _ in range(pool_size):
        if _POOL.full():
            break
        try:
            _POOL.put_nowait(_connect())
            opened += 1
        except queue.Full:
            break
        except psycopg2.OperationalError as exc:
            logger.warning(
                "Database prewarm failed (%s); check DATABASE_URL host and network. "
                "The server will start, but database-backed requests need connectivity.",
                type(exc).__name__,
            )
            break
    return opened


@contextmanager
def db():
    """Yield a pooled connection with a RealDictCursor."""
    conn = None
    while conn is None:
        try:
            candidate = _POOL.get_nowait()
            conn = candidate if not candidate.closed else _connect()
        except queue.Empty:
            conn = _connect()

    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            yield cur
        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except Exception:
            conn.close()
            raise
        raise
    finally:
        if not conn.closed:
            try:
                _POOL.put_nowait(conn)
            except queue.Full:
                conn.close()


def _rows(cur) -> list[dict[str, Any]]:
    return [dict(r) for r in cur.fetchall()] if cur.description else []


def fetch_all(sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
    with db() as cur:
        cur.execute(sql, tuple(params))
        return _rows(cur)


def fetch_one(sql: str, params: Iterable[Any] = ()) -> Optional[dict[str, Any]]:
    with db() as cur:
        cur.execute(sql, params and tuple(params) or None)
        rows = _rows(cur)
        return rows[0] if rows else None


def execute(sql: str, params: Iterable[Any] = ()) -> None:
    with db() as cur:
        cur.execute(sql, tuple(params))


def vector_literal(embedding: Optional[Iterable[float]]) -> Optional[str]:
    """Convert a float list into pgvector's text format: '[0.1,0.2,...]'."""
    if embedding is None:
        return None
    return "[" + ",".join(f"{float(x):.8g}" for x in embedding) + "]"


# ─────────────────────────────── profiles ─────────────────────────────────


def upsert_profile(
    user_id: str,
    username: Optional[str] = None,
    full_name: Optional[str] = None,
    avatar_url: Optional[str] = None,
    role: str = "user",
) -> dict[str, Any]:
    sql = """
        INSERT INTO profiles (id, username, full_name, avatar_url, role)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (id) DO UPDATE SET
            username   = COALESCE(EXCLUDED.username, profiles.username),
            full_name  = COALESCE(EXCLUDED.full_name, profiles.full_name),
            avatar_url = COALESCE(EXCLUDED.avatar_url, profiles.avatar_url),
            updated_at = NOW()
        RETURNING *
    """
    row = fetch_one(sql, (user_id, username, full_name, avatar_url, role))
    assert row is not None
    return row


def ensure_profile(user_id: str, username: Optional[str] = None) -> None:
    """Create the profile row on first sight (idempotent, no update)."""
    execute(
        """
        INSERT INTO profiles (id, username, role)
        VALUES (%s, %s, 'user')
        ON CONFLICT (id) DO NOTHING
        """,
        (user_id, username),
    )


def get_profile(user_id: str) -> Optional[dict[str, Any]]:
    return fetch_one("SELECT * FROM profiles WHERE id = %s", (user_id,))


# ──────────────────────────── github accounts ─────────────────────────────


def upsert_github_account(
    user_id: str,
    github_user_id: Optional[int],
    github_username: Optional[str],
    access_token: Optional[str],
    refresh_token: Optional[str] = None,
    expires_at: Optional[datetime] = None,
) -> dict[str, Any]:
    # github_user_id is UNIQUE but nullable: update-by-user first, then insert.
    existing = fetch_one("SELECT id FROM github_accounts WHERE user_id = %s", (user_id,))
    if existing:
        sql = """
            UPDATE github_accounts SET
                github_user_id   = %s,
                github_username  = %s,
                access_token_encrypted = %s,
                refresh_token_encrypted = %s,
                expires_at       = %s,
                connected_at     = NOW()
            WHERE user_id = %s
            RETURNING *
        """
        params = (github_user_id, github_username, encrypt_blob(access_token), encrypt_blob(refresh_token), expires_at, user_id)
    else:
        sql = """
            INSERT INTO github_accounts
                (user_id, github_user_id, github_username, access_token_encrypted, refresh_token_encrypted, expires_at)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING *
        """
        params = (user_id, github_user_id, github_username, encrypt_blob(access_token), encrypt_blob(refresh_token), expires_at)
    row = fetch_one(sql, params)
    assert row is not None
    return row


def get_github_account(user_id: str) -> Optional[dict[str, Any]]:
    row = fetch_one("SELECT * FROM github_accounts WHERE user_id = %s", (user_id,))
    if row is None:
        return None

    for token_name in ("access_token", "refresh_token"):
        encrypted_name = f"{token_name}_encrypted"
        stored = row.pop(encrypted_name, None)
        if stored is None:
            stored = row.get(token_name)
        if is_encrypted(stored):
            plaintext = decrypt_blob(stored)
            row[token_name] = plaintext.decode("utf-8") if plaintext else None
        elif encrypted_name in row or token_name not in row:
            row[token_name] = stored
    return row


def adopt_github_account(
    user_id: str,
    github_user_id: int,
    github_username: Optional[str],
    access_token: str,
    refresh_token: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Attach a GitHub account to ``user_id``, merging any legacy profile.

    The backend OAuth callback keys profiles by ``uuid5("github:<id>")`` while
    Supabase sign-in uses Supabase's own UUID for the same person, and
    ``github_accounts.github_user_id`` is unique. When the account is already
    linked to such a legacy profile, move its repositories, conversations and
    runs to ``user_id`` and drop the now-empty profile instead of failing.

    Returns ``None`` when the account belongs to a different user that cannot be
    merged (the caller should answer 409). Safe under concurrent calls.
    """
    with db() as cur:
        cur.execute(
            "SELECT user_id FROM github_accounts WHERE github_user_id = %s",
            (github_user_id,),
        )
        row = cur.fetchone()
        previous_user_id = str(row["user_id"]) if row else None

        if previous_user_id and previous_user_id != user_id:
            # Drop legacy copies of repositories this account already has, then
            # move the rest. Deleting a repository cascades to its chunks/jobs.
            cur.execute(
                """
                DELETE FROM repositories
                WHERE user_id = %s
                  AND github_repo_id IN (
                      SELECT github_repo_id FROM repositories WHERE user_id = %s
                  )
                """,
                (previous_user_id, user_id),
            )
            for table in ("repositories", "conversations", "messages", "agent_runs"):
                cur.execute(
                    f"UPDATE {table} SET user_id = %s WHERE user_id = %s",
                    (user_id, previous_user_id),
                )
            cur.execute(
                "UPDATE github_accounts SET user_id = %s WHERE github_user_id = %s",
                (user_id, github_user_id),
            )
            cur.execute("DELETE FROM profiles WHERE id = %s", (previous_user_id,))

        cur.execute(
            """
            INSERT INTO github_accounts
                (user_id, github_user_id, github_username, access_token_encrypted, refresh_token_encrypted, expires_at)
            VALUES (%s, %s, %s, %s, %s, NULL)
            ON CONFLICT (github_user_id) DO UPDATE SET
                access_token_encrypted = EXCLUDED.access_token_encrypted,
                refresh_token_encrypted = EXCLUDED.refresh_token_encrypted,
                github_username = EXCLUDED.github_username,
                connected_at    = NOW()
            WHERE github_accounts.user_id = EXCLUDED.user_id
            RETURNING *
            """,
            (
                user_id,
                github_user_id,
                github_username,
                encrypt_blob(access_token),
                encrypt_blob(refresh_token),
            ),
        )
        row = cur.fetchone()
        return dict(row) if row else None


# ───────────────────────────── repositories ───────────────────────────────


def upsert_repository(
    user_id: str,
    github_repo_id: int,
    name: str,
    owner: str,
    url: str,
    default_branch: str = "main",
    indexed_commit_sha: Optional[str] = None,
) -> dict[str, Any]:
    sql = """
        INSERT INTO repositories (user_id, github_repo_id, name, owner, url, default_branch, indexed_commit_sha)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (user_id, github_repo_id) DO UPDATE SET
            name               = EXCLUDED.name,
            owner              = EXCLUDED.owner,
            url                = EXCLUDED.url,
            default_branch     = EXCLUDED.default_branch,
            indexed_commit_sha = COALESCE(EXCLUDED.indexed_commit_sha, repositories.indexed_commit_sha),
            updated_at         = NOW()
        RETURNING *
    """
    row = fetch_one(sql, (user_id, github_repo_id, name, owner, url, default_branch, indexed_commit_sha))
    assert row is not None
    return row


def prune_repositories(user_id: str, keep_github_repo_ids: Iterable[int]) -> int:
    """Delete the caller's repositories whose GitHub ids are no longer returned.

    Keeps the repository list in sync with the account's own projects (a repo
    that was unshared, transferred or deleted disappears from the list).
    Returns the number of removed rows.
    """
    ids = sorted({int(repo_id) for repo_id in keep_github_repo_ids})
    with db() as cur:
        if ids:
            cur.execute(
                """
                DELETE FROM repositories
                WHERE user_id = %s AND github_repo_id NOT IN %s
                RETURNING id
                """,
                (user_id, tuple(ids)),
            )
        else:
            cur.execute(
                "DELETE FROM repositories WHERE user_id = %s RETURNING id",
                (user_id,),
            )
        return len(cur.fetchall())


def list_repositories(user_id: str) -> list[dict[str, Any]]:
    return fetch_all(
        """
        SELECT r.*,
               (SELECT COUNT(*) FROM code_chunks c WHERE c.repo_id = r.id) AS chunk_count
        FROM repositories r
        WHERE r.user_id = %s
        ORDER BY r.updated_at DESC
        """,
        (user_id,),
    )


def get_repository(repo_id: str) -> Optional[dict[str, Any]]:
    return fetch_one("SELECT * FROM repositories WHERE id = %s", (repo_id,))


def set_indexed_commit(repo_id: str, sha: str) -> None:
    execute("UPDATE repositories SET indexed_commit_sha = %s, updated_at = NOW() WHERE id = %s", (sha, repo_id))


# ──────────────────────────── repository files ────────────────────────────

# NOTE: repository_files has no UNIQUE(repo_id, file_path) constraint, so the
# upsert is done with an explicit select-then-write.
def upsert_repository_file(
    repo_id: str,
    file_path: str,
    language: Optional[str] = None,
    file_size: Optional[int] = None,
    last_commit_sha: Optional[str] = None,
) -> str:
    existing = fetch_one(
        "SELECT id FROM repository_files WHERE repo_id = %s AND file_path = %s", (repo_id, file_path)
    )
    if existing:
        execute(
            """
            UPDATE repository_files SET
                language = %s, file_size = %s, last_commit_sha = %s, last_checked_at = NOW()
            WHERE id = %s
            """,
            (language, file_size, last_commit_sha, existing["id"]),
        )
        return str(existing["id"])

    row = fetch_one(
        """
        INSERT INTO repository_files (repo_id, file_path, language, file_size, last_commit_sha)
        VALUES (%s, %s, %s, %s, %s)
        RETURNING id
        """,
        (repo_id, file_path, language, file_size, last_commit_sha),
    )
    assert row is not None
    return str(row["id"])


def list_files(repo_id: str) -> list[dict[str, Any]]:
    return fetch_all(
        "SELECT * FROM repository_files WHERE repo_id = %s ORDER BY file_path", (repo_id,)
    )


def update_repository_file_structure(file_id: str, structure: dict[str, Any]) -> None:
    execute(
        "UPDATE repository_files SET structure = %s WHERE id = %s",
        (psycopg2.extras.Json(structure), file_id),
    )


def codebase_map(repo_id: str) -> list[dict[str, Any]]:
    return fetch_all(
        """
        SELECT file_path, language, structure
        FROM repository_files
        WHERE repo_id = %s
        ORDER BY file_path
        """,
        (repo_id,),
    )


# ────────────────────────────── code chunks ───────────────────────────────


def insert_code_chunk(
    repo_id: str,
    chunk_index: int,
    content: str,
    embedding: Optional[Iterable[float]] = None,
    file_id: Optional[str] = None,
    line_number: Optional[int] = None,
) -> None:
    execute(
        """
        INSERT INTO code_chunks (repo_id, file_id, chunk_index, line_number, content, embedding)
        VALUES (%s, %s, %s, %s, %s, %s::vector)
        """,
        (repo_id, file_id, chunk_index, line_number, content, vector_literal(embedding)),
    )


def insert_code_chunks_bulk(repo_id: str, rows: list[tuple[Any, ...]]) -> None:
    """Insert many chunks in one round trip.

    ``rows`` items are (file_id, chunk_index, line_number, content, embedding).
    """
    if not rows:
        return
    values = [
        (repo_id, file_id, idx, line, content, vector_literal(embedding))
        for file_id, idx, line, content, embedding in rows
    ]
    with db() as cur:
        psycopg2.extras.execute_values(
            cur,
            """
            INSERT INTO code_chunks (repo_id, file_id, chunk_index, line_number, content, embedding)
            VALUES %s
            """,
            values,
            template="(%s, %s, %s, %s, %s, %s::vector)",
            page_size=200,
        )


def get_embedded_chunk_contents(file_id: str) -> set[str]:
    rows = fetch_all(
        """
        SELECT DISTINCT content
        FROM code_chunks
        WHERE file_id = %s AND embedding IS NOT NULL
        """,
        (file_id,),
    )
    return {str(row["content"]) for row in rows}


def replace_file_code_chunks(
    repo_id: str,
    file_id: str,
    rows: list[tuple[int, int, str, Optional[Iterable[float]]]],
) -> None:
    """Replace one file's chunks while retaining vectors for unchanged content."""
    with db() as cur:
        cur.execute(
            """
            SELECT content, embedding::text AS embedding
            FROM code_chunks
            WHERE file_id = %s AND embedding IS NOT NULL
            """,
            (file_id,),
        )
        preserved_embeddings = {
            row["content"]: row["embedding"] for row in cur.fetchall()
        }
        cur.execute("DELETE FROM code_chunks WHERE file_id = %s", (file_id,))

        values = []
        for chunk_index, line_number, content, embedding in rows:
            vector = (
                vector_literal(embedding)
                if embedding is not None
                else preserved_embeddings.get(content)
            )
            values.append(
                (repo_id, file_id, chunk_index, line_number, content, vector)
            )
        if values:
            psycopg2.extras.execute_values(
                cur,
                """
                INSERT INTO code_chunks
                    (repo_id, file_id, chunk_index, line_number, content, embedding)
                VALUES %s
                """,
                values,
                template="(%s, %s, %s, %s, %s, %s::vector)",
                page_size=200,
            )


def prune_repository_files(repo_id: str, keep_paths: list[str]) -> None:
    """Remove indexed files no longer eligible in the repository tree."""
    if not keep_paths:
        return
    with db() as cur:
        cur.execute(
            """
            DELETE FROM code_chunks
            WHERE file_id IN (
                SELECT id FROM repository_files
                WHERE repo_id = %s AND NOT (file_path = ANY(%s))
            )
            """,
            (repo_id, keep_paths),
        )
        cur.execute(
            """
            DELETE FROM repository_files
            WHERE repo_id = %s AND NOT (file_path = ANY(%s))
            """,
            (repo_id, keep_paths),
        )


def delete_chunks(repo_id: str) -> None:
    execute("DELETE FROM code_chunks WHERE repo_id = %s", (repo_id,))


def count_chunks(repo_id: str) -> int:
    row = fetch_one("SELECT COUNT(*) AS n FROM code_chunks WHERE repo_id = %s", (repo_id,))
    return int(row["n"]) if row else 0


def embedding_coverage(repo_id: str) -> dict[str, int]:
    row = fetch_one(
        """
        SELECT COUNT(*) AS total_chunks,
               COUNT(*) FILTER (WHERE embedding IS NOT NULL) AS embedded_chunks,
               COUNT(*) FILTER (WHERE embedding IS NULL) AS pending_chunks
        FROM code_chunks
        WHERE repo_id = %s
        """,
        (repo_id,),
    )
    return {
        key: int(row[key]) if row else 0
        for key in ("total_chunks", "embedded_chunks", "pending_chunks")
    }


def similarity_search(
    repo_id: str,
    embedding: Optional[Iterable[float]] = None,
    query_text: Optional[str] = None,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Run semantic and keyword retrieval, then fuse both rankings with RRF."""
    candidate_k = max(top_k * 2, top_k)
    semantic_hits: list[dict[str, Any]] = []
    keyword_hits: list[dict[str, Any]] = []

    if embedding is not None:
        sql = """
            SELECT c.id, c.file_id, c.chunk_index, c.line_number, c.content,
                   f.file_path,
                   (c.embedding <-> %s::vector) AS distance
            FROM code_chunks c
            LEFT JOIN repository_files f ON f.id = c.file_id
            WHERE c.repo_id = %s AND c.embedding IS NOT NULL
            ORDER BY c.embedding <-> %s::vector
            LIMIT %s
        """
        vec = vector_literal(embedding)
        semantic_hits = fetch_all(sql, (vec, repo_id, vec, candidate_k))

    terms = [t for t in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{2,}", (query_text or "").lower())]
    terms = [t for t in dict.fromkeys(terms) if t not in STOPWORDS][:8]
    if terms:
        score_parts, where_parts = [], []
        score_params, where_params = [], []
        for term in terms:
            pattern = f"%{term}%"
            tsquery = f"{term}:*"
            score_parts.append(
                "(CASE WHEN c.content ILIKE %s OR to_tsvector('english', c.content) "
                "@@ to_tsquery('english', %s) THEN 1 ELSE 0 END)"
            )
            score_params.extend([pattern, tsquery])
            where_parts.append(
                "(c.content ILIKE %s OR to_tsvector('english', c.content) @@ to_tsquery('english', %s))"
            )
            where_params.extend([pattern, tsquery])

        sql = f"""
            SELECT c.id, c.file_id, c.chunk_index, c.line_number, c.content, f.file_path,
                   NULL::float AS distance,
                   ({' + '.join(score_parts)}) AS term_hits
            FROM code_chunks c
            LEFT JOIN repository_files f ON f.id = c.file_id
            WHERE c.repo_id = %s AND ({' OR '.join(where_parts)})
            ORDER BY term_hits DESC, chunk_index
            LIMIT %s
        """
        keyword_hits = fetch_all(sql, (*score_params, repo_id, *where_params, candidate_k))
    elif query_text:
        keyword_hits = fetch_all(
            """
            SELECT c.id, c.file_id, c.chunk_index, c.line_number, c.content, f.file_path,
                   NULL::float AS distance
            FROM code_chunks c
            LEFT JOIN repository_files f ON f.id = c.file_id
            WHERE c.repo_id = %s
            ORDER BY c.created_at DESC LIMIT %s
            """,
            (repo_id, candidate_k),
        )

    rrf_k = 60
    fused: dict[str, dict[str, Any]] = {}
    for rank, hit in enumerate(semantic_hits, start=1):
        chunk = fused.setdefault(hit["id"], dict(hit))
        chunk["rrf_score"] = chunk.get("rrf_score", 0.0) + 1.0 / (rrf_k + rank)
    for rank, hit in enumerate(keyword_hits, start=1):
        chunk = fused.setdefault(hit["id"], dict(hit))
        chunk["rrf_score"] = chunk.get("rrf_score", 0.0) + 1.0 / (rrf_k + rank)

    ranked = sorted(
        fused.values(),
        key=lambda hit: (-hit.get("rrf_score", 0.0), hit.get("chunk_index", 0)),
    )
    return ranked[:top_k]


def chunks_for_file_paths(repo_id: str, file_paths: list[str]) -> list[dict[str, Any]]:
    """Return every indexed chunk for the selected repository file paths."""
    if not file_paths:
        return []
    return fetch_all(
        """
        SELECT c.id, c.file_id, c.chunk_index, c.line_number, c.content,
               f.file_path, NULL::float AS distance
        FROM code_chunks c
        JOIN repository_files f ON f.id = c.file_id
        WHERE c.repo_id = %s AND f.file_path = ANY(%s::text[])
        ORDER BY f.file_path, c.chunk_index
        """,
        (repo_id, file_paths),
    )


def first_chunks_for_file_paths(repo_id: str, file_paths: list[str]) -> list[dict[str, Any]]:
    """Return the first indexed chunk from each selected file."""
    if not file_paths:
        return []
    return fetch_all(
        """
        SELECT DISTINCT ON (c.file_id)
               c.id, c.file_id, c.chunk_index, c.line_number, c.content,
               f.file_path, NULL::float AS distance
        FROM code_chunks c
        JOIN repository_files f ON f.id = c.file_id
        WHERE c.repo_id = %s AND f.file_path = ANY(%s::text[])
        ORDER BY c.file_id, c.chunk_index
        """,
        (repo_id, file_paths),
    )


# ───────────────────────────── ingestion jobs ─────────────────────────────


def create_ingestion_job(repo_id: str) -> str:
    row = fetch_one(
        """
        INSERT INTO ingestion_jobs (repo_id, status, progress, started_at)
        VALUES (%s, 'running', 0, NOW())
        RETURNING id
        """,
        (repo_id,),
    )
    assert row is not None
    return str(row["id"])


def update_ingestion_job(
    job_id: str,
    status: Optional[str] = None,
    progress: Optional[int] = None,
    error_message: Optional[str] = None,
    finished: bool = False,
) -> None:
    execute(
        """
        UPDATE ingestion_jobs SET
            status        = COALESCE(%s, status),
            progress      = COALESCE(%s, progress),
            error_message = COALESCE(%s, error_message),
            completed_at  = CASE WHEN %s THEN NOW() ELSE completed_at END,
            finished_at   = CASE WHEN %s THEN NOW() ELSE finished_at END
        WHERE id = %s
        """,
        (status, progress, error_message, finished, finished, job_id),
    )


def latest_ingestion_job(repo_id: str) -> Optional[dict[str, Any]]:
    return fetch_one(
        "SELECT * FROM ingestion_jobs WHERE repo_id = %s ORDER BY started_at DESC NULLS LAST LIMIT 1",
        (repo_id,),
    )


# ───────────────────────────── conversations ──────────────────────────────


def create_conversation(user_id: str, repo_id: Optional[str], title: str = "New conversation") -> dict[str, Any]:
    row = fetch_one(
        """
        INSERT INTO conversations (user_id, repo_id, title)
        VALUES (%s, %s, %s) RETURNING *
        """,
        (user_id, repo_id, title),
    )
    assert row is not None
    return row


def list_conversations(user_id: str) -> list[dict[str, Any]]:
    return fetch_all(
        "SELECT * FROM conversations WHERE user_id = %s ORDER BY updated_at DESC", (user_id,)
    )


def get_conversation(conversation_id: str) -> Optional[dict[str, Any]]:
    return fetch_one("SELECT * FROM conversations WHERE id = %s", (conversation_id,))


def touch_conversation(conversation_id: str) -> None:
    execute("UPDATE conversations SET updated_at = NOW() WHERE id = %s", (conversation_id,))


# ──────────────────────────────── messages ────────────────────────────────


def add_message(
    conversation_id: str,
    role: str,
    content: str,
    user_id: Optional[str] = None,
    retrieved_chunks: Any = None,
    token_usage: Any = None,
) -> dict[str, Any]:
    row = fetch_one(
        """
        INSERT INTO messages (conversation_id, user_id, role, content, retrieved_chunks, token_usage)
        VALUES (%s, %s, %s, %s, %s::json, %s::json)
        RETURNING *
        """,
        (
            conversation_id,
            user_id,
            role,
            content,
            json.dumps(retrieved_chunks or []),
            json.dumps(token_usage or {}),
        ),
    )
    assert row is not None
    return row


def list_messages(conversation_id: str) -> list[dict[str, Any]]:
    return fetch_all(
        "SELECT * FROM messages WHERE conversation_id = %s ORDER BY created_at ASC",
        (conversation_id,),
    )


# ───────────────────────────── agent checkpoints ──────────────────────────


def save_checkpoint(
    run_id: Optional[str],
    agent_name: str,
    graph_state: dict[str, Any],
    checkpoint_data: Optional[dict[str, Any]] = None,
) -> None:
    execute(
        """
        INSERT INTO agent_checkpoints (run_id, agent_name, graph_state, checkpoint_data)
        VALUES (%s, %s, %s::json, %s::json)
        """,
        (run_id, agent_name, json.dumps(graph_state, default=str), json.dumps(checkpoint_data or {}, default=str)),
    )


def list_checkpoints(run_id: str) -> list[dict[str, Any]]:
    return fetch_all(
        "SELECT * FROM agent_checkpoints WHERE run_id = %s ORDER BY created_at ASC", (run_id,)
    )


# ──────────────────────────────── agent runs ──────────────────────────────


def create_agent_run(agent_name: str, user_id: str, query: str) -> str:
    row = fetch_one(
        """
        INSERT INTO agent_runs (agent_name, user_id, query, status)
        VALUES (%s, %s, %s, 'running')
        RETURNING id
        """,
        (agent_name, user_id, query),
    )
    assert row is not None
    return str(row["id"])


def finish_agent_run(
    run_id: str,
    status: str = "completed",
    retrieval_count: int = 0,
    tokens_used: int = 0,
    metadata: Optional[dict[str, Any]] = None,
) -> None:
    execute(
        """
        UPDATE agent_runs SET
            status = %s, retrieval_count = %s, tokens_used = %s,
            metadata = %s::json, completed_at = NOW()
        WHERE id = %s
        """,
        (status, retrieval_count, tokens_used, json.dumps(metadata or {}, default=str), run_id),
    )


def get_agent_run(run_id: str) -> Optional[dict[str, Any]]:
    return fetch_one("SELECT * FROM agent_runs WHERE id = %s", (run_id,))


# ─────────────────────────── repository branches ──────────────────────────


def upsert_branch(repo_id: str, branch_name: str, commit_sha: Optional[str], is_default: bool = False) -> None:
    execute(
        """
        INSERT INTO repository_branches (repo_id, branch_name, commit_sha, is_default)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (repo_id, branch_name) DO UPDATE SET
            commit_sha = EXCLUDED.commit_sha,
            is_default = EXCLUDED.is_default,
            last_checked_at = NOW()
        """,
        (repo_id, branch_name, commit_sha, is_default),
    )


# ─────────────────────────── repository commits ───────────────────────────


def upsert_commit(
    repo_id: str,
    commit_sha: str,
    commit_message: Optional[str] = None,
    author: Optional[str] = None,
    committed_at: Optional[str] = None,
    is_indexed: bool = False,
) -> None:
    execute(
        """
        INSERT INTO repository_commits (repo_id, commit_sha, commit_message, author, committed_at, is_indexed)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (repo_id, commit_sha) DO UPDATE SET
            commit_message = EXCLUDED.commit_message,
            author         = EXCLUDED.author,
            committed_at   = EXCLUDED.committed_at,
            is_indexed     = EXCLUDED.is_indexed
        """,
        (repo_id, commit_sha, commit_message, author, committed_at, is_indexed),
    )


# ─────────────────────────────── diagnostics ──────────────────────────────


def health() -> dict[str, Any]:
    row = fetch_one("SELECT current_database() AS database, version() AS version")
    ext = fetch_one("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    tables = fetch_all(
        """
        SELECT table_name FROM information_schema.tables
        WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
        ORDER BY table_name
        """
    )
    return {
        "database": row["database"] if row else None,
        "postgres": (row["version"].split(",")[0] if row else None),
        "pgvector": ext["extversion"] if ext else None,
        "tables": [t["table_name"] for t in tables],
    }
