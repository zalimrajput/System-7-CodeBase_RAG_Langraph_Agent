"""Intent detection and direct database retrieval executed before LangGraph.

Some questions are deterministic: listing indexed folders and files, showing a
complete indexed file, locating a file path, or reporting index metadata. Those
are answered straight from PostgreSQL without an LLM, plan, retrieval or
rerank. Everything that needs reasoning (explanation, comparison, flow tracing,
relationships, algorithms) is routed to the existing LangGraph RAG workflow.

The detector is pure: it takes the question and the indexed file paths and
returns a plain dictionary, so it can be tested without a database or a model.
Only ``answer_direct`` touches the database, and every answer it produces is
assembled from indexed rows.
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Optional

import app as db
import indexer
from retrieval_intent import (
    explicit_file_reference,
    is_directory_file_listing_question,
    is_file_content_request,
    is_folder_listing_question,
    requested_directory_paths,
    requested_file_path,
)

# Deterministic intents: answer from the index, never from the LLM.
DIRECT_INTENTS = {
    "metadata",
    "folder_listing",
    "file_listing",
    "directory_listing",
    "file_content",
    "file_paths",
}

# Listings are useful but a whole repository can be large; report the cut.
MAX_LISTED_FILES = 400

_EXPLANATION_TERMS = (
    "purpose", "purposes", "explain", "explains", "describe", "summar",
    "overview", "what does", "what do", "role", "roles", "used for",
    "responsib", "why", "how do", "how does", "how is", "how are", "compare",
    "difference", "differences", "relationship", "work", "works", "working",
    "mean", "meaning", "trace", "flow", "walk through",
)

_LIST_VERB_RE = re.compile(
    r"\b(list|show|display|enumerate|name|what files?|which files?)\b", re.I
)
_FILES_RE = re.compile(r"\bfiles?\b", re.I)
_ALL_RE = re.compile(r"\b(all|every|each|entire|available)\b", re.I)

_METADATA_NOUN_RE = re.compile(
    r"\b(metadata|stats?|statistics|coverage|status|progress|summary)\b", re.I
)
_INDEX_NOUN_RE = re.compile(
    r"\b(index|indexed|indexing|embeddings?|vectors?|chunks?|repository|repo|codebase)\b",
    re.I,
)
_COUNT_RE = re.compile(r"\b(how many|number of|count|total)\b", re.I)

_STRUCTURE_RE = re.compile(
    r"(?:\b(?:repo|repository|project|codebase)\s+structure\b)|"
    r"(?:\bstructure\s+of\s+(?:the\s+)?(?:repo|repository|project|codebase)\b)",
    re.I,
)

# A listing that also filters by what the code does needs the agent, not a
# raw file list: "show all files that handle auth" is a code question.
_CONTENT_FILTER_RE = re.compile(
    r"\b(handle|handles|handling|contain|contains|containing|use|uses|using|"
    r"call|calls|calling|import|imports|importing|related|responsible|"
    r"implement|implements|implementing|define|defines|defining|reference|"
    r"references|referenced)\b",
    re.I,
)

_PATH_QUESTION_RE = re.compile(
    r"\b(find|locate|search|where\s+(?:is|are)|which\s+file|"
    r"what\s+is\s+the\s+path|path\s+(?:of|to)|file\s*path)\b",
    re.I,
)
_PATH_NOUN_RE = re.compile(
    r"\b(files?|paths?|filename|file name|directories|directory|folders?)\b", re.I
)

# Words that describe the request rather than the path being looked for.
_PATH_STOPWORDS = {
    "all", "and", "are", "does", "file", "files", "filename", "find", "folder",
    "folders", "for", "from", "give", "has", "have", "index", "indexed", "in",
    "inside", "is", "list", "locate", "me", "name", "named", "of", "on", "or",
    "path", "paths", "please", "repo", "repository", "search", "show", "that",
    "the", "their", "them", "this", "to", "what", "where", "which", "with",
}


# Stems that mean the same verb for any ending ("summarize", "summarised").
_EXPLANATION_PREFIXES = ("responsib", "summar")
# Plain substring matching made filenames look like reasoning requests:
# "networks.md" contains "work" and "show docs/app.py" contains "how do".
_EXPLANATION_RE = re.compile(
    r"\b(?:"
    + "|".join(
        re.escape(term).replace(r"\ ", r"\s+")
        for term in _EXPLANATION_TERMS
        if not term.startswith(_EXPLANATION_PREFIXES)
    )
    + r")\b",
    re.I,
)


def _asks_for_explanation(question: str) -> bool:
    normalized = " ".join(question.lower().split())
    if any(prefix in normalized for prefix in _EXPLANATION_PREFIXES):
        return True
    return bool(_EXPLANATION_RE.search(normalized))


def _asks_for_index_metadata(question: str) -> bool:
    """True for questions about the index itself, not about the code."""
    if _COUNT_RE.search(question):
        if _INDEX_NOUN_RE.search(question):
            return True
        return False
    if re.search(r"\bwhat('s| is)\s+indexed\b", question, re.I):
        return True
    return bool(_METADATA_NOUN_RE.search(question) and _INDEX_NOUN_RE.search(question))


def _asks_for_files(question: str) -> bool:
    return bool(_LIST_VERB_RE.search(question) and _FILES_RE.search(question))


def _normalize_name(value: str) -> str:
    """Lower-case and collapse whitespace so names compare regardless of spacing."""
    return " ".join(value.replace("\\", "/").split()).lower()


def _name_pattern(name: str) -> Optional[str]:
    """Regex matching ``name`` as a whole word, tolerating any whitespace inside.

    File names can contain spaces (``Neural Networks.md``), which the generic
    filename regex cannot express, so the indexed name is escaped and its words
    are joined by ``\\s+``. The name must not continue into a longer word, and a
    shorter extension (``file.md`` inside ``file.md.txt``) is a different file.
    """
    words = [re.escape(word) for word in name.split(" ") if word]
    if not words:
        return None
    body = "\\s+".join(words)
    return rf"(?<![\w.-]){body}(?![\w-])(?!\.[a-z0-9])"


def _mentioned_name(question: str, name: str) -> Optional[str]:
    """The text of ``name`` exactly as the question wrote it, if present."""
    pattern = _name_pattern(name)
    if not pattern:
        return None
    match = re.search(pattern, question.replace("\\", "/"), re.I)
    return match.group(0) if match else None


# Words shorter than this only match exactly; longer ones tolerate a typo.
_NEAR_MISS_MIN_LENGTH = 4
_NEAR_MISS_RATIO = 0.85


def _name_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _token_mentioned(token: str, question_tokens: set[str]) -> bool:
    """True when the question contains ``token`` verbatim or a close spelling."""
    if token in question_tokens:
        return True
    if len(token) < _NEAR_MISS_MIN_LENGTH:
        return False
    return any(
        difflib.SequenceMatcher(None, token, candidate).ratio() >= _NEAR_MISS_RATIO
        for candidate in question_tokens
        if len(candidate) >= _NEAR_MISS_MIN_LENGTH
    )


def near_miss_paths(question: str, file_paths: list[str]) -> list[str]:
    """Indexed files whose whole name the question uses, allowing a typo.

    Every word of the indexed file name must appear in the question, and the
    file type must be named exactly, so a misspelled name ("Svm Clustring.md"
    for an indexed "Svm Clustering.md") resolves while a question that shares
    only some words does not.
    """
    question_tokens = set(_name_tokens(question))
    if not question_tokens:
        return []

    matches: list[str] = []
    for path in file_paths:
        words = _name_tokens(_normalize_name(path).rsplit("/", 1)[-1])
        if len(words) < 2:
            # A single-word name carries too little detail to match loosely.
            continue
        name_words, extension = words[:-1], words[-1]
        if extension not in question_tokens:
            continue
        if all(_token_mentioned(word, question_tokens) for word in name_words):
            matches.append(path)
    return matches


def mentioned_file(question: str, file_paths: list[str]) -> dict[str, Any]:
    """Resolve the complete file name the question mentions against the index.

    Users copy a file name verbatim, spaces included, so the whole name is
    matched against the indexed paths before any generic filename regex runs.
    Matching is case-insensitive and accepts a full relative path or a bare file
    name. When several indexed files share the name, a path suffix or the folder
    the question names narrows it to one; if that still leaves more than one,
    the candidates are returned so the answer can ask which file was meant.
    """
    empty: dict[str, Any] = {"path": None, "reference": None, "candidates": []}
    if not question or not file_paths:
        return empty

    full_matches: list[tuple[int, str, str]] = []
    name_matches: list[tuple[int, str, str]] = []
    for path in file_paths:
        normalized_path = _normalize_name(path)
        mentioned = _mentioned_name(question, normalized_path)
        if mentioned:
            full_matches.append((len(normalized_path), path, mentioned))
            continue
        basename = normalized_path.rsplit("/", 1)[-1]
        mentioned = _mentioned_name(question, basename) if basename else None
        if mentioned:
            name_matches.append((len(basename), path, mentioned))

    if full_matches:
        # The longest full path wins: "a/x.md" is more specific than "x.md".
        longest = max(length for length, _path, _text in full_matches)
        best = [(path, text) for length, path, text in full_matches if length == longest]
        paths = list(dict.fromkeys(path for path, _text in best))
        if len(paths) == 1:
            return {"path": paths[0], "reference": best[0][1], "candidates": []}
        return {"path": None, "reference": best[0][1], "candidates": paths}

    if not name_matches:
        # The name is not spelled exactly as indexed; accept a close spelling of
        # the whole name ("Svm Clustring.md" for "Svm Clustering.md").
        close = near_miss_paths(question, file_paths)
        if close:
            reference = explicit_file_reference(question)
            if len(close) == 1:
                return {"path": close[0], "reference": reference, "candidates": []}
            return {"path": None, "reference": reference, "candidates": close}
        return empty

    longest = max(length for length, _path, _text in name_matches)
    best = [(path, text) for length, path, text in name_matches if length == longest]
    paths = list(dict.fromkeys(path for path, _text in best))
    reference = best[0][1]
    if len(paths) == 1:
        return {"path": paths[0], "reference": reference, "candidates": []}

    # The same file name exists in several folders. A path suffix the question
    # repeats ("b/x.md") is the strongest hint, then the folder it names.
    suffixes: list[tuple[int, str]] = []
    for path in paths:
        parts = _normalize_name(path).split("/")
        for index in range(1, len(parts)):
            suffix = "/".join(parts[index:])
            if suffix != reference and _mentioned_name(question, suffix):
                suffixes.append((len(suffix), path))
    if suffixes:
        longest_suffix = max(length for length, _path in suffixes)
        narrowed = list(dict.fromkeys(
            path for length, path in suffixes if length == longest_suffix
        ))
        if len(narrowed) == 1:
            return {"path": narrowed[0], "reference": reference, "candidates": []}

    for folder in requested_directory_paths(question, paths):
        prefix = _normalize_name(folder) + "/"
        under = [path for path in paths if _normalize_name(path).startswith(prefix)]
        if len(under) == 1:
            return {"path": under[0], "reference": reference, "candidates": []}

    return {"path": None, "reference": reference, "candidates": paths}


def _path_lookup_matches(question: str, file_paths: list[str]) -> list[str]:
    """Indexed paths the question points at, or an empty list when unsure."""
    mention = mentioned_file(question, file_paths)
    if mention["path"]:
        return [mention["path"]]
    reference = explicit_file_reference(question)
    if reference:
        resolved = requested_file_path(question, file_paths)
        if resolved:
            return [resolved]
        basename = reference.replace("\\", "/").rsplit("/", 1)[-1].lower()
        matches = [
            path for path in file_paths
            if path.replace("\\", "/").rsplit("/", 1)[-1].lower() == basename
        ]
        if matches:
            return matches
        stem = basename.rsplit(".", 1)[0]
        if len(stem) < 3:
            return []
        return [
            path for path in file_paths
            if stem in path.replace("\\", "/").lower()
        ][:MAX_LISTED_FILES]

    words = {
        word for word in re.findall(r"[a-z][a-z0-9_]{2,}", question.lower())
        if word not in _PATH_STOPWORDS
    }
    if not words:
        return []
    matches = [
        path for path in file_paths
        if words & set(re.split(r"[^a-z0-9_]+", path.lower()))
    ]
    return matches[:MAX_LISTED_FILES]


def detect_intent(question: str, file_paths: list[str]) -> dict[str, Any]:
    """Route the question to direct database retrieval or the LangGraph agent.

    Returns a dict with ``intent`` (one of ``DIRECT_INTENTS`` or ``"agent"``),
    ``route`` (``"direct_db"`` / ``"langgraph"``), ``requires_llm`` and the
    resolved targets the answer builder needs.
    """
    question = (question or "").strip()
    explanation = _asks_for_explanation(question)
    intent = "agent"
    file_path: Optional[str] = None
    file_reference: Optional[str] = None
    file_candidates: list[str] = []
    directories: list[str] = []
    path_matches: list[str] = []

    if question and _asks_for_index_metadata(question) and not explanation:
        intent = "metadata"
    elif question:
        reference = explicit_file_reference(question)
        # The indexed name is matched before the generic filename regex, which
        # stops at the first space and turns "Svm Clustring.md" into
        # "Clustring.md" -- a name the index does not have.
        mention = mentioned_file(question, file_paths)
        resolved = mention["path"] or (
            requested_file_path(question, file_paths) if reference else None
        )
        content_request = is_file_content_request(question) and bool(
            reference or mention["path"] or mention["candidates"]
        )
        if content_request and not explanation:
            # A named file is a direct lookup whether or not it is indexed: the
            # answer either shows its indexed source or says it is not indexed.
            intent = "file_content"
            file_reference = mention["reference"] or reference
            file_path = resolved
            file_candidates = mention["candidates"]
        elif not explanation:
            directories = requested_directory_paths(question, file_paths)
            filtered_listing = bool(_CONTENT_FILTER_RE.search(question))
            if directories and not filtered_listing and (
                is_directory_file_listing_question(question)
                or _asks_for_files(question)
            ):
                intent = "directory_listing"
            elif not filtered_listing and (
                is_directory_file_listing_question(question)
                or (_asks_for_files(question) and _ALL_RE.search(question))
            ) and not directories:
                intent = "file_listing"
            elif not filtered_listing and (
                is_folder_listing_question(question) or _STRUCTURE_RE.search(question)
            ):
                intent = "folder_listing"
            elif _PATH_QUESTION_RE.search(question) and (
                _PATH_NOUN_RE.search(question) or explicit_file_reference(question)
            ):
                path_matches = _path_lookup_matches(question, file_paths)
                if path_matches:
                    intent = "file_paths"

    reason = {
        "metadata": "question asks about indexed metadata",
        "file_content": f"question requests the indexed source of {file_reference}",
        "directory_listing": "question lists files under a named indexed folder",
        "file_listing": "question lists the indexed files",
        "folder_listing": "question lists the indexed folders",
        "file_paths": "question looks up indexed file paths",
        "agent": "question needs explanation, reasoning or cross-file understanding",
    }[intent]

    return {
        "intent": intent,
        "route": "direct_db" if intent in DIRECT_INTENTS else "langgraph",
        "requires_llm": intent not in DIRECT_INTENTS,
        "reason": reason,
        "file_paths": file_paths,
        "file_path": file_path,
        "file_reference": file_reference,
        "file_candidates": file_candidates,
        "directories": directories,
        "path_matches": path_matches,
    }


# ───────────────────────────── answer formatting ──────────────────────────


def _comma(value: int) -> str:
    return f"{value:,}"


def format_indexed_file(path: str, chunks: list[dict[str, Any]]) -> str:
    """Render a complete indexed file from its (overlapping) chunks."""
    lines: dict[int, str] = {}
    for chunk in chunks:
        start_line = int(chunk.get("line_number") or 1)
        for offset, line in enumerate(chunk.get("content", "").splitlines()):
            lines[start_line + offset] = line

    content = "\n".join(lines[line] for line in sorted(lines))
    language = indexer.language_for(path) or ""
    fence = "```"
    while fence in content:
        fence += "`"
    return f"**{path}**\n\n{fence}{language}\n{content}\n{fence}"


def _chunk_sources(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": chunk.get("id"),
            "file_path": chunk.get("file_path"),
            "line_number": chunk.get("line_number"),
            "distance": chunk.get("distance"),
            "rrf_score": chunk.get("rrf_score"),
        }
        for chunk in chunks
    ]


def _folder_counts(file_paths: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for path in file_paths:
        normalized = path.replace("\\", "/")
        top_level = normalized.split("/", 1)[0] if "/" in normalized else ""
        counts[top_level] = counts.get(top_level, 0) + 1
    return counts


def _metadata_answer(routing: dict[str, Any], repo_id: str) -> dict[str, Any]:
    repo = db.get_repository(repo_id) or {}
    coverage = db.embedding_coverage(repo_id)
    job = db.latest_ingestion_job(repo_id)
    file_paths = routing.get("file_paths") or []

    owner = str(repo.get("owner") or "").strip()
    name = str(repo.get("name") or "").strip()
    title = f"{owner}/{name}".strip("/") or "repository"

    total_chunks = coverage.get("total_chunks", 0)
    embedded = coverage.get("embedded_chunks", 0)
    pending = coverage.get("pending_chunks", 0)
    percentage = (embedded / total_chunks * 100) if total_chunks else 0.0

    folders = _folder_counts(file_paths)
    top_level = sorted(folder for folder in folders if folder)

    languages: dict[str, int] = {}
    for path in file_paths:
        language = indexer.language_for(path) or "unknown"
        languages[language] = languages.get(language, 0) + 1
    language_summary = ", ".join(
        f"{language} ({count})"
        for language, count in sorted(languages.items(), key=lambda item: (-item[1], item[0]))[:6]
    )

    lines = [
        f"**Indexed metadata — `{title}`**",
        "",
        f"- Default branch: `{repo.get('default_branch') or 'unknown'}`",
        f"- Indexed commit: `{str(repo.get('indexed_commit_sha') or 'not recorded')[:12]}`",
        f"- Indexed files: {_comma(len(file_paths))}",
        f"- Code chunks: {_comma(total_chunks)}",
        f"- Chunks with embeddings: {_comma(embedded)} ({percentage:.1f}%)",
        f"- Pending embeddings: {_comma(pending)}",
        f"- Top-level folders: {len(top_level)}",
    ]
    if language_summary:
        lines.append(f"- Languages: {language_summary}")
    if job:
        state = str(job.get("status") or "unknown")
        progress = job.get("progress")
        job_line = f"- Latest indexing job: `{state}`"
        if progress is not None:
            job_line += f" · {progress}%"
        lines.append(job_line)
        if job.get("error_message"):
            lines.append(f"- Last indexing error: {job['error_message']}")
    if top_level:
        lines.extend(["", "Top-level folders: " + ", ".join(f"`{folder}/`" for folder in top_level)])

    return {"intent": "metadata", "answer": "\n".join(lines), "sources": []}


def _folder_listing_answer(routing: dict[str, Any]) -> dict[str, Any]:
    counts = _folder_counts(routing.get("file_paths") or [])
    folders = sorted(folder for folder in counts if folder)
    root_files = counts.get("", 0)

    lines = ["**Top-level folders (indexed)**", ""]
    if not folders:
        lines.append(
            f"This repository has no indexed subfolders; all "
            f"{_comma(root_files)} indexed files are at the repository root."
        )
    else:
        for folder in folders:
            lines.append(f"- `{folder}/` — {_comma(counts[folder])} indexed files")
        lines.append("")
        lines.append(f"Root files: {_comma(root_files)}")
    return {"intent": "folder_listing", "answer": "\n".join(lines), "sources": []}


def _file_listing_answer(routing: dict[str, Any]) -> dict[str, Any]:
    file_paths = list(routing.get("file_paths") or [])
    shown = file_paths[:MAX_LISTED_FILES]
    groups: dict[str, list[str]] = {}
    for path in shown:
        normalized = path.replace("\\", "/")
        folder = normalized.split("/", 1)[0] if "/" in normalized else ""
        groups.setdefault(folder, []).append(path)

    lines = [f"**Indexed files ({_comma(len(file_paths))})**", ""]
    for folder in sorted(groups):
        heading = f"`{folder}/`" if folder else "repository root"
        lines.append(f"{heading} ({len(groups[folder])})")
        lines.extend(f"- `{path}`" for path in groups[folder])
        lines.append("")
    if len(file_paths) > len(shown):
        lines.append(
            f"Showing the first {_comma(len(shown))} files; "
            f"{_comma(len(file_paths) - len(shown))} more are indexed. "
            "Name a folder to list the rest."
        )
    return {"intent": "file_listing", "answer": "\n".join(lines).rstrip(), "sources": []}


def _directory_listing_answer(routing: dict[str, Any]) -> dict[str, Any]:
    directories = [name for name in routing.get("directories") or [] if name]
    file_paths = list(routing.get("file_paths") or [])
    blocks: list[str] = []
    missing: list[str] = []
    for directory in directories:
        prefix = directory.rstrip("/") + "/"
        under = [
            path for path in file_paths
            if path.replace("\\", "/").startswith(prefix)
        ]
        if not under:
            missing.append(directory)
            continue
        blocks.append(
            f"Indexed files under `{prefix}` ({len(under)}):\n\n"
            + "\n".join(f"- `{path}`" for path in under)
        )
    if missing:
        blocks.append(
            "No indexed files were found under "
            + ", ".join(f"`{directory}/`" for directory in missing)
            + "."
        )
    if not blocks:
        answer = (
            "I could not identify that folder in the indexed repository. "
            "Check the folder name or re-index the repository."
        )
    else:
        answer = "\n\n".join(blocks)
    return {"intent": "directory_listing", "answer": answer, "sources": []}


def _file_content_answer(routing: dict[str, Any], repo_id: str) -> dict[str, Any]:
    path = routing.get("file_path")
    reference = routing.get("file_reference") or path
    candidates = list(routing.get("file_candidates") or [])
    if not path and candidates:
        # The name is indexed more than once and the question named no folder.
        listed = "\n".join(f"- `{candidate}`" for candidate in candidates[:MAX_LISTED_FILES])
        return {
            "intent": "file_content",
            "answer": (
                f"`{reference}` matches {len(candidates)} indexed files. "
                "Which one did you mean? Reply with the folder path:\n\n" + listed
            ),
            "sources": [],
        }
    if not path:
        return {
            "intent": "file_content",
            "answer": (
                f"I could not find `{reference}` in the indexed repository. "
                "Check the file name and re-index the repository if needed."
            ),
            "sources": [],
        }
    chunks = db.chunks_for_file_paths(repo_id, [path])
    if not chunks:
        return {
            "intent": "file_content",
            "answer": (
                f"`{path}` is indexed, but it has no stored source content. "
                "Re-index the repository and try again."
            ),
            "sources": [],
        }
    return {
        "intent": "file_content",
        "answer": format_indexed_file(path, chunks),
        "sources": _chunk_sources(chunks),
    }


def _file_paths_answer(routing: dict[str, Any]) -> dict[str, Any]:
    matches = list(routing.get("path_matches") or [])
    lines = [f"**Indexed files matching your request ({len(matches)})**", ""]
    lines.extend(f"- `{path}`" for path in matches)
    return {"intent": "file_paths", "answer": "\n".join(lines), "sources": []}


def answer_direct(routing: dict[str, Any], repo_id: str) -> dict[str, Any]:
    """Execute a direct intent against the index; never calls an LLM."""
    intent = routing.get("intent")
    if intent == "metadata":
        return _metadata_answer(routing, repo_id)
    if intent == "folder_listing":
        return _folder_listing_answer(routing)
    if intent == "file_listing":
        return _file_listing_answer(routing)
    if intent == "directory_listing":
        return _directory_listing_answer(routing)
    if intent == "file_content":
        return _file_content_answer(routing, repo_id)
    if intent == "file_paths":
        return _file_paths_answer(routing)
    raise ValueError(f"intent {intent!r} is not a direct database intent")
