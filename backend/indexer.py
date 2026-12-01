"""
Repository indexing: GitHub tree → code chunks → embeddings → pgvector.

Runs synchronously (called from a FastAPI background task) and records progress
in ``ingestion_jobs`` so the UI can poll it.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections import deque
from typing import Any, Optional

import requests
from tree_sitter_language_pack import detect_language_from_path

import app as db
from code_structure import extract_code_structure
import github_auth as gh
from retrieval_intent import prioritize_files

logger = logging.getLogger(__name__)

MAX_FILES = max(0, int(os.getenv("INDEX_MAX_FILES", "0")))
MAX_FILE_BYTES = max(0, int(os.getenv("INDEX_MAX_FILE_BYTES", "0")))
CHUNK_LINES = int(os.getenv("INDEX_CHUNK_LINES", "60"))
CHUNK_OVERLAP = int(os.getenv("INDEX_CHUNK_OVERLAP", "10"))

# Known binary formats are skipped; text data and generated/vendor source files
# remain indexable because repository-specific code can depend on them.
SKIP_EXTENSIONS = {
    ".parquet", ".feather", ".npy", ".npz", ".pkl",
    ".pickle", ".joblib", ".h5", ".hdf5", ".onnx", ".pt", ".pth", ".ckpt",
    ".safetensors", ".bin", ".zip", ".gz", ".tar", ".tgz", ".7z", ".rar",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico",
    ".pdf", ".docx", ".xlsx", ".pptx", ".woff", ".woff2", ".ttf", ".otf",
    ".eot", ".mp3", ".mp4", ".mov", ".wav", ".flac", ".db", ".sqlite",
    ".sqlite3", ".pyc", ".pyo", ".class", ".jar", ".war", ".o", ".obj",
    ".so", ".dylib", ".dll", ".exe", ".a", ".lib", ".wasm", ".node",
    ".pdb",
}
SENSITIVE_FILENAMES = {
    ".netrc", ".npmrc", ".pypirc", "credentials", "credentials.json",
    "secrets.json", "service-account.json", "id_rsa", "id_ed25519",
}
SENSITIVE_EXTENSIONS = {".pem", ".key", ".p12", ".pfx", ".jks", ".keystore"}
SAFE_ENV_SUFFIXES = (".example", ".sample", ".template")

def _suffix(name: str) -> str:
    return "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""


def language_for(path: str) -> Optional[str]:
    if _suffix(path) == ".ipynb":
        return "jupyter"
    return detect_language_from_path(path)


def file_exclusion_reason(path: str, size: int) -> Optional[str]:
    parts = path.replace("\\", "/").split("/")
    name = parts[-1].lower()
    if name == ".env" or (
        name.startswith(".env.")
        and not name.endswith(SAFE_ENV_SUFFIXES)
    ):
        return "sensitive_file"
    if name in SENSITIVE_FILENAMES or _suffix(name) in SENSITIVE_EXTENSIONS:
        return "sensitive_file"
    if any(part.lower() in {"credentials", "secrets"} for part in parts[:-1]):
        return "sensitive_directory"
    if name in {".ds_store", "thumbs.db"}:
        return "system_metadata"
    if MAX_FILE_BYTES and size > MAX_FILE_BYTES:
        return "file_too_large"
    ext = _suffix(name)
    if ext in SKIP_EXTENSIONS:
        return "binary_file"
    return None


def should_index(path: str, size: int) -> bool:
    return file_exclusion_reason(path, size) is None


def _record_exclusion(
    excluded: dict[str, dict[str, Any]],
    reason: str,
    path: str,
) -> None:
    record = excluded.setdefault(reason, {"count": 0, "examples": []})
    record["count"] += 1
    if len(record["examples"]) < 2:
        record["examples"].append(path)


def _index_coverage_message(
    repository_file_count: int,
    eligible_file_count: int,
    indexed_file_count: int,
    excluded: dict[str, dict[str, Any]],
    total_chunk_count: int = 0,
    embedded_chunk_count: int = 0,
    pending_chunk_count: int = 0,
) -> str:
    embedding_detail = (
        f"embeddings: {embedded_chunk_count}/{total_chunk_count} chunks; "
        f"{pending_chunk_count} pending."
    )
    skipped_count = sum(item["count"] for item in excluded.values())
    if not skipped_count:
        return (
            f"Index coverage: indexed all {indexed_file_count} eligible files "
            f"({repository_file_count} files in the repository tree); "
            f"{embedding_detail}"
        )

    details = []
    for reason, record in sorted(excluded.items()):
        label = reason.replace("_", " ")
        examples = ", ".join(record["examples"])
        detail = f"{label}: {record['count']}"
        if examples:
            detail += f" (e.g. {examples})"
        details.append(detail)
    summary = (
        f"Index coverage: indexed {indexed_file_count} of {eligible_file_count} "
        f"eligible files ({repository_file_count} files in the repository tree); "
        f"{embedding_detail} {skipped_count} excluded: {'; '.join(details)}."
    )
    return summary[:1900]


def chunk_text(text: str) -> list[tuple[int, str]]:
    """Split content into overlapping line windows → list of (start_line, chunk)."""
    lines = text.splitlines()
    if not lines:
        return []

    chunks: list[tuple[int, str]] = []
    step = max(1, CHUNK_LINES - CHUNK_OVERLAP)
    for start in range(0, len(lines), step):
        window = lines[start : start + CHUNK_LINES]
        # Keep leading blank lines: stripping them would shift every stored line
        # number and make verified citations point at the wrong source line.
        body = "\n".join(window).rstrip()
        if len(body.strip()) >= 30:  # ignore near-empty chunks
            chunks.append((start + 1, body))
        if start + CHUNK_LINES >= len(lines):
            break
    return chunks


# ─────────────────────────────── embeddings ───────────────────────────────

_genai_ready: Optional[bool] = None
_genai_client = None
# Client creation is lazy; temporary API cooldowns are tracked below.
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")
OPENROUTER_EMBEDDING_MODEL = os.getenv("OPENROUTER_EMBEDDING_MODEL", "").strip()
EMBEDDING_BATCH = max(1, min(8, int(os.getenv("EMBEDDING_BATCH", "8"))))
GEMINI_EMBEDDING_TPM = max(1, int(os.getenv("GEMINI_EMBEDDING_TPM", "24000")))
GEMINI_TIMEOUT = int(os.getenv("GEMINI_TIMEOUT", "30"))
_EMBEDDING_WINDOW_SECONDS = 60
_GEMINI_MAX_COOLDOWN = 6 * 3600
_gemini_embedding_cooldown_until = 0.0
_embedding_usage: deque[tuple[float, int]] = deque()
_embedding_usage_lock = threading.Lock()


def _embedding_token_estimate(texts: list[str]) -> int:
    return sum(max(1, (len(text) + 2) // 3) for text in texts)


def _reserve_gemini_embedding_budget(texts: list[str]) -> None:
    """Keep local embedding traffic below the configured rolling TPM budget."""
    tokens = _embedding_token_estimate(texts)
    while True:
        with _embedding_usage_lock:
            now = time.monotonic()
            while (
                _embedding_usage
                and now - _embedding_usage[0][0] >= _EMBEDDING_WINDOW_SECONDS
            ):
                _embedding_usage.popleft()
            used = sum(count for _timestamp, count in _embedding_usage)
            if used + tokens <= GEMINI_EMBEDDING_TPM or not _embedding_usage:
                _embedding_usage.append((now, tokens))
                return
            wait = max(
                0.1,
                _EMBEDDING_WINDOW_SECONDS - (now - _embedding_usage[0][0]),
            )
        time.sleep(wait)


def _embedding_status_code(exc: Exception) -> Optional[int]:
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    match = re.search(r"\b(403|404|429|500|502|503|504)\b", str(exc))
    return int(match.group(1)) if match else None


def _embedding_retry_delay(text: str) -> Optional[int]:
    match = re.search(r"retryDelay['\"]?\s*:\s*['\"]?([\d.]+)s", text)
    if match:
        return int(float(match.group(1)))
    match = re.search(r"retry in ([\d.]+)s", text, re.IGNORECASE)
    return int(float(match.group(1))) if match else None


def _embedding_batches(texts: list[str]) -> list[list[str]]:
    batches: list[list[str]] = []
    current: list[str] = []
    current_tokens = 0
    for text in texts:
        bounded = text[:8000]
        tokens = _embedding_token_estimate([bounded])
        if current and (
            len(current) >= EMBEDDING_BATCH
            or current_tokens + tokens > GEMINI_EMBEDDING_TPM
        ):
            batches.append(current)
            current = []
            current_tokens = 0
        current.append(bounded)
        current_tokens += tokens
    if current:
        batches.append(current)
    return batches


def _genai():
    global _genai_client, _genai_ready
    if _genai_ready is False:
        return None
    if _genai_client is not None:
        return _genai_client
    key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not key:
        _genai_ready = False
        logger.warning("GEMINI_API_KEY is not configured; Gemini is disabled.")
        return None
    try:
        from google import genai

        _genai_client = genai.Client(api_key=key)
        _genai_ready = True
        return _genai_client
    except Exception as exc:
        _genai_ready = False
        detail = str(exc).replace(key, "[redacted]") if key else str(exc)
        logger.warning(
            "Could not initialize Gemini client (%s): %s",
            type(exc).__name__,
            detail,
        )
        return None


def _gemini_vectors(client, batch: list[str], task_type: str) -> list[list[float]]:
    from google.genai import types

    result = client.models.embed_content(
        model=EMBEDDING_MODEL.removeprefix("models/"),
        contents=batch,
        config=types.EmbedContentConfig(
            task_type=task_type.upper(),
            output_dimensionality=(
                EMBEDDING_DIM if "gemini-embedding" in EMBEDDING_MODEL else None
            ),
            http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT * 1000),
        ),
    )
    embeddings = result.embeddings
    if not embeddings or len(embeddings) != len(batch):
        raise ValueError("unexpected embedding shape")
    vectors = [
        [float(value) for value in (embedding.values or [])]
        for embedding in embeddings
    ]
    if any(len(v) != EMBEDDING_DIM for v in vectors):
        raise ValueError(f"embedding dimension mismatch (expected {EMBEDDING_DIM})")
    return vectors


def _openrouter_vectors(batch: list[str]) -> list[Optional[list[float]]]:
    key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if not key or not OPENROUTER_EMBEDDING_MODEL:
        return [None] * len(batch)
    try:
        resp = requests.post(
            "https://openrouter.ai/api/v1/embeddings",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "X-Title": "Codebase RAG",
            },
            json={
                "model": OPENROUTER_EMBEDDING_MODEL,
                "input": batch,
                "dimensions": EMBEDDING_DIM,
            },
            timeout=60,
        )
        resp.raise_for_status()
        rows = sorted(resp.json().get("data", []), key=lambda r: r.get("index", 0))
        vectors = [r["embedding"] for r in rows]
        if len(vectors) != len(batch) or any(len(v) != EMBEDDING_DIM for v in vectors):
            raise ValueError("unexpected embedding shape")
        return [[float(x) for x in v] for v in vectors]
    except Exception as exc:
        detail = str(exc).replace(key, "[redacted]") if key else str(exc)
        logger.warning(
            "OpenRouter embeddings failed for model %s (%s): %s",
            OPENROUTER_EMBEDDING_MODEL,
            type(exc).__name__,
            detail,
        )
        return [None] * len(batch)


def embed_texts(texts: list[str], task_type: str = "retrieval_document") -> list[Optional[list[float]]]:
    """Embed texts with Gemini, then optional OpenRouter if an embedding model is configured.

    Returns ``[None, ...]`` when no configured embedding provider is available, so
    callers degrade to keyword search instead of failing the whole ingestion.
    """
    global _gemini_embedding_cooldown_until
    if not texts:
        return []

    client = (
        _genai()
        if time.monotonic() >= _gemini_embedding_cooldown_until
        else None
    )
    vectors: list[Optional[list[float]]] = []
    for batch in _embedding_batches(texts):
        batch_vectors: Optional[list[Optional[list[float]]]] = None
        if client is not None:
            for attempt in range(2):
                _reserve_gemini_embedding_budget(batch)
                try:
                    batch_vectors = _gemini_vectors(client, batch, task_type)
                    break
                except Exception as exc:
                    key = (os.getenv("GEMINI_API_KEY") or "").strip()
                    detail = str(exc).replace(key, "[redacted]") if key else str(exc)
                    code = _embedding_status_code(exc)
                    retry_after = _embedding_retry_delay(detail)
                    if (
                        attempt == 0
                        and code in {429, 503, 504}
                        and retry_after is not None
                        and 0 < retry_after <= 60
                    ):
                        logger.warning(
                            "Gemini embeddings were rate limited; retrying in %ss.",
                            retry_after,
                        )
                        time.sleep(retry_after)
                        continue

                    cooldown = min(
                        float(retry_after or (600 if code == 429 else 60)),
                        _GEMINI_MAX_COOLDOWN,
                    )
                    _gemini_embedding_cooldown_until = (
                        time.monotonic() + max(30.0, cooldown)
                    )
                    logger.warning(
                        "Gemini embeddings failed for model %s (%s); "
                        "cooling down for %ss: %s",
                        EMBEDDING_MODEL,
                        type(exc).__name__,
                        int(max(30.0, cooldown)),
                        detail,
                    )
                    client = None
                    break
        if batch_vectors is None:
            batch_vectors = _openrouter_vectors(batch)
        vectors.extend(batch_vectors)
    return vectors


def embed_query(text: str) -> Optional[list[float]]:
    vectors = embed_texts([text], task_type="retrieval_query")
    return vectors[0] if vectors else None


# ───────────────────────────────── indexing ───────────────────────────────


def index_repository(repo_id: str, job_id: Optional[str] = None) -> dict[str, int]:
    """Index a repository end to end. Returns counters."""
    job_id = job_id or db.create_ingestion_job(repo_id)
    stats = {
        "files": 0,
        "chunks": 0,
        "embedded": 0,
        "pending_chunks": 0,
        "repository_files": 0,
        "eligible_files": 0,
        "skipped_files": 0,
    }

    try:
        repo = db.get_repository(repo_id)
        if not repo:
            raise ValueError(f"Repository {repo_id} not found")

        owner, name = repo["owner"], repo["name"]
        branch = repo.get("default_branch") or "main"
        # Read the repository with the owner's own token so each account indexes
        # its own repositories (including private ones) without the shared app
        # installation. All GitHub calls below are read-only GETs.
        account = (
            db.get_github_account(str(repo["user_id"]))
            if repo.get("user_id")
            else None
        )
        token = (account or {}).get("access_token") or None  # decrypted in get_github_account()
        head_sha = gh.get_head_sha(owner, name, branch, token=token)
        tree = gh.get_tree(owner, name, head_sha or branch, token=token)

        excluded: dict[str, dict[str, Any]] = {}
        eligible_files = []
        for item in tree:
            reason = file_exclusion_reason(item["path"], item["size"])
            if reason:
                _record_exclusion(excluded, reason, item["path"])
            else:
                eligible_files.append(item)

        candidates = prioritize_files(eligible_files, MAX_FILES)
        for item in eligible_files[len(candidates):]:
            _record_exclusion(excluded, "index_file_limit", item["path"])

        stats["repository_files"] = len(tree)
        stats["eligible_files"] = len(eligible_files)
        stats["skipped_files"] = sum(item["count"] for item in excluded.values())
        if not candidates:
            coverage = db.embedding_coverage(repo_id)
            db.update_ingestion_job(
                job_id, status="completed", progress=100,
                error_message=(
                    "No eligible files were found; the existing index was left unchanged. "
                    + _index_coverage_message(
                        len(tree),
                        len(eligible_files),
                        0,
                        excluded,
                        coverage["total_chunks"],
                        coverage["embedded_chunks"],
                        coverage["pending_chunks"],
                    )
                ),
                finished=True,
            )
            stats["chunks"] = coverage["total_chunks"]
            stats["embedded"] = coverage["embedded_chunks"]
            stats["pending_chunks"] = coverage["pending_chunks"]
            return stats

        total = len(candidates)
        for idx, item in enumerate(candidates, start=1):
            path = item["path"]
            content = gh.get_file_content(
                owner, name, path, head_sha, blob_sha=item.get("sha"), token=token
            )
            if content is None:
                _record_exclusion(excluded, "github_content_unavailable", path)
                stats["skipped_files"] += 1
                continue

            file_id = db.upsert_repository_file(
                repo_id=repo_id,
                file_path=path,
                language=language_for(path),
                file_size=item.get("size") or len(content.encode("utf-8")),
                last_commit_sha=head_sha,
            )
            db.update_repository_file_structure(
                file_id,
                extract_code_structure(path, content),
            )
            stats["files"] += 1

            chunks = chunk_text(content)
            if chunks:
                embedded_contents = db.get_embedded_chunk_contents(file_id)
                pending_chunks = [
                    (chunk_index, start_line, body)
                    for chunk_index, (start_line, body) in enumerate(chunks)
                    if body not in embedded_contents
                ]
                vectors = (
                    embed_texts([body for _, _, body in pending_chunks])
                    if pending_chunks
                    else []
                )
                if len(vectors) != len(pending_chunks):
                    raise ValueError(
                        "Embedding provider returned a different number of vectors "
                        "than requested"
                    )

                vectors_by_index = {
                    chunk_index: vector
                    for (chunk_index, _, _), vector in zip(pending_chunks, vectors)
                }
                rows = [
                    (
                        chunk_index,
                        start_line,
                        body,
                        vectors_by_index.get(chunk_index),
                    )
                    for chunk_index, (start_line, body) in enumerate(chunks)
                ]
                db.replace_file_code_chunks(repo_id, file_id, rows)
                stats["chunks"] += len(chunks)
                stats["embedded"] += sum(
                    vector is not None for vector in vectors
                )
            else:
                db.replace_file_code_chunks(repo_id, file_id, [])

            if idx % 10 == 0 or idx == total:
                db.update_ingestion_job(job_id, progress=int(idx * 100 / total))

        db.prune_repository_files(
            repo_id, [item["path"] for item in eligible_files]
        )
        coverage = db.embedding_coverage(repo_id)
        stats["chunks"] = coverage["total_chunks"]
        stats["embedded"] = coverage["embedded_chunks"]
        stats["pending_chunks"] = coverage["pending_chunks"]

        # Baseline repo metadata.
        if head_sha:
            db.set_indexed_commit(repo_id, head_sha)
        for b in gh.list_branches(owner, name, token=token):
            db.upsert_branch(repo_id, b["name"], b["sha"], b["name"] == branch)
        for c in gh.list_commits(owner, name, head_sha, limit=20, token=token):
            db.upsert_commit(
                repo_id,
                c["commit_sha"],
                c["commit_message"],
                c["author"],
                c["committed_at"],
                is_indexed=c["commit_sha"] == head_sha,
            )

        db.update_ingestion_job(
            job_id,
            status="completed",
            progress=100,
            error_message=_index_coverage_message(
                len(tree),
                len(eligible_files),
                stats["files"],
                excluded,
                coverage["total_chunks"],
                coverage["embedded_chunks"],
                coverage["pending_chunks"],
            ),
            finished=True,
        )
        return stats

    except Exception as exc:
        db.update_ingestion_job(
            job_id, status="failed", error_message=str(exc)[:2000], finished=True
        )
        raise
