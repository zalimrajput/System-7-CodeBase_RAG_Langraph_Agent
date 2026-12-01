"""One structured question plan shared by every node in the retrieval graph.

Instead of scattering independent regex checks across the graph, the question is
analysed once and turned into a plan that says:

    * what kind of question it is (overview, listing, symbol, flow, ...)
    * which files, folders and symbols it names (resolved against the index)
    * which relationships must be followed (callers, callees, imports, routes)
    * which evidence would prove an answer
    * which searches to fall back on when structure is not enough

The plan is deliberately pure: it takes the question, the indexed file paths and
the parsed ``repository_files.structure`` map, and returns plain dictionaries so
it can be checkpointed and tested without a database or an LLM.
"""

from __future__ import annotations

import os
import re
from typing import Any, Optional

from retrieval_intent import (
    collection_file_paths,
    explicit_file_reference,
    folder_summary_file_paths,
    is_directory_file_listing_question,
    is_architecture_question,
    is_exhaustive_question,
    is_file_content_request,
    is_folder_listing_question,
    is_overview_question,
    overview_file_paths,
    requested_directory_path,
    requested_directory_paths,
    requested_file_path,
)

MAX_REQUESTED_SYMBOLS = 4
MAX_SYMBOL_CANDIDATES = 8
MAX_SEARCH_QUERIES = 4
MAX_SPAN_LINES = max(1, int(os.getenv("MAX_SPAN_LINES", "200")))

# One- or two-word names that appear in almost any question and would turn every
# question into a symbol lookup.
GENERIC_SYMBOL_NAMES = {
    "get", "set", "run", "main", "init", "new", "call", "test", "update", "delete",
    "create", "handle", "render", "index", "app", "data", "value", "self", "this",
    "item", "items", "list", "dict", "str", "int", "add", "load", "read", "write",
    "start", "stop", "check", "parse", "build", "make", "do", "process", "query",
}

KIND_WORDS = {
    "function", "functions", "method", "methods", "class", "classes",
    "symbol", "symbols", "definition", "defined", "implemented", "implementation",
    "component", "components", "hook", "hooks", "handler", "handlers",
}

CALLER_TERMS = (
    "caller", "callers", "called by", "who calls", "invoked by", "used by",
    "usage", "references", "reference to", "depends on it",
)
CALLEE_TERMS = (
    "callee", "callees", "what it calls", "internally calls", "calls into",
    "delegates", "downstream", "inside it",
)
IMPORT_TERMS = ("import", "imports", "dependency", "dependencies", "depends")
ROUTE_TERMS = (
    "route", "routes", "endpoint", "endpoints", "api", "request path",
    "handler", "controller", "controller layer", "url path",
)
FLOW_TERMS = (
    "flow", "flows", "trace", "end to end", "execution", "what happens when",
    "request lifecycle", "lifecycle", "pipeline", "walk through", "step by step",
    "sequence", "from start to finish", "request path", "call chain",
)

# "from starting a review session to submitting a rating" describes ordered
# stages, which is a flow even though no single stage is a named symbol.
FLOW_STAGE_RE = re.compile(r"\bfrom\b[^.?!]{0,100}?\b(?:to|until|through)\b", re.I)
# The gerund that introduces each stage plus the short object it acts on.
_STAGE_ARTICLES = {"a", "an", "the", "its", "their", "each", "all"}
# Words that end one stage's noun phrase instead of describing it.
_STAGE_CONNECTORS = (
    "to|and|then|from|until|through|when|that|which|of|in|on|for|with|by|into|"
    "it|this|is|are|will|can|before|after|while"
)
_STAGE_PHRASE_RE = re.compile(
    r"\b([a-z]{3,}ing)\b"
    r"((?:\s+(?:a|an|the|its|their|each|all))?"
    r"(?:\s+(?!(?:" + _STAGE_CONNECTORS + r")\b)[a-z0-9][\w-]*){0,4})",
    re.I,
)

# Explicit file references inside the question, e.g. ``backend/agent.py``.
_FILE_REFERENCE_RE = re.compile(
    # A sentence period may follow the name ("... schemas.py and models.py.");
    # another extension (``.bak``) may not be swallowed into it.
    r"(?<![\w.-])(?:[\w.-]+[\\/])*[\w.-]+\.[a-z0-9]{1,8}(?![\w-])(?!\.[a-z0-9])",
    re.IGNORECASE,
)
# Identifiers that look like code (snake_case, camelCase, dotted, or backticked).
_IDENTIFIER_RE = re.compile(r"`([^`\n]{2,60})`|\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b")
_CAMEL_RE = re.compile(r"\b([a-z]+[A-Z][A-Za-z0-9]*)\b")


def word_stream(text: str) -> str:
    """Lower-cased space-separated words, so ``run_agent`` matches ``run agent``."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    text = re.sub(r"[^A-Za-z0-9]+", " ", text)
    return " " + " ".join(text.lower().split()) + " "


def _normalized_name(name: str) -> str:
    return " ".join(word_stream(name).split())


def _mentions_symbol(question_stream: str, name: str) -> bool:
    normalized = _normalized_name(name)
    if len(normalized) < 3 or normalized in GENERIC_SYMBOL_NAMES:
        return False
    return f" {normalized} " in question_stream


def symbol_candidates(code_map: list[dict[str, Any]]):
    """Yield ``(file_path, symbol)`` pairs from the parsed code map."""
    for entry in code_map:
        structure = entry.get("structure") or {}
        for symbol in structure.get("symbols") or []:
            if not isinstance(symbol, dict):
                continue
            if not symbol.get("name") or not symbol.get("start_line"):
                continue
            yield entry.get("file_path") or "", symbol


def _span(symbol: dict[str, Any], *, max_lines: int) -> tuple[int, int]:
    start = int(symbol.get("start_line") or 1)
    end = int(symbol.get("end_line") or start)
    end = max(start, min(end, start + max_lines - 1))
    return start, end


def resolve_symbols(
    question: str,
    code_map: list[dict[str, Any]],
    *,
    max_symbols: int = MAX_REQUESTED_SYMBOLS,
    max_lines: int = MAX_SPAN_LINES,
) -> list[dict[str, Any]]:
    """Symbols the question names, resolved to exact file spans."""
    stream = word_stream(question)
    resolved: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for path, symbol in symbol_candidates(code_map):
        if not _mentions_symbol(stream, str(symbol.get("name") or "")):
            continue
        start, end = _span(symbol, max_lines=max_lines)
        key = (path, start)
        if key in seen:
            continue
        seen.add(key)
        resolved.append(
            {
                "name": str(symbol.get("name")),
                "qualified_name": str(symbol.get("qualified_name") or symbol.get("name")),
                "kind": str(symbol.get("kind") or "symbol"),
                "file_path": path,
                "start_line": start,
                "end_line": end,
                "truncated": int(symbol.get("end_line") or start) > end,
            }
        )
    resolved.sort(key=lambda item: (-len(item["qualified_name"]), item["file_path"]))
    return resolved[:max_symbols]


def referenced_identifiers(question: str) -> list[str]:
    """Code-looking names in the question, including ones missing from the index."""
    names: list[str] = []
    for match in _IDENTIFIER_RE.finditer(question):
        candidate = (match.group(1) or match.group(2) or "").strip()
        if candidate:
            names.append(candidate)
    names.extend(match.group(1) for match in _CAMEL_RE.finditer(question))
    cleaned: list[str] = []
    for name in names:
        base = name.rsplit(".", 1)[-1]
        normalized = _normalized_name(base)
        if len(base) < 3 or normalized in GENERIC_SYMBOL_NAMES:
            continue
        if base.lower() in {"readme", "todo", "fixme"}:
            continue
        cleaned.append(base)
    return list(dict.fromkeys(cleaned))[:8]


def relationships(question: str) -> list[str]:
    """Which structural edges the answer needs, in canonical order."""
    stream = word_stream(question)
    found: list[str] = []
    if any(term in stream for term in CALLER_TERMS):
        found.append("callers")
    if any(term in stream for term in CALLEE_TERMS):
        found.append("callees")
    if any(term in stream for term in IMPORT_TERMS):
        found.append("imports")
    if any(term in stream for term in ROUTE_TERMS):
        found.append("routes")
    return found


def _is_flow_question(question: str) -> bool:
    lowered = question.lower()
    return any(term in lowered for term in FLOW_TERMS) or bool(
        FLOW_STAGE_RE.search(question)
    )


def flow_stage_queries(question: str) -> list[str]:
    """Searches for the stages of a multi-step question, in the order asked.

    A question that walks from starting a review session to submitting a
    rating yields "review session", "rating" and "next review date", which is
    what finds the endpoint and the persistence code that a single
    whole-question search never ranks high enough.
    """
    stages: list[str] = []
    for match in _STAGE_PHRASE_RE.finditer(question):
        words = [
            word.lower() for word in match.group(2).split()
            if word.lower() not in _STAGE_ARTICLES
        ]
        phrase = " ".join(words[:3])
        if phrase and phrase not in stages:
            stages.append(phrase)
    return stages[:3]


def _directory_files(
    question: str,
    file_paths: list[str],
) -> tuple[list[str], list[str]]:
    directories = requested_directory_paths(question, file_paths)
    if not directories:
        # "files in frontend/" names the folder through its path alone.
        directory = requested_directory_path(question, file_paths)
        directories = [directory] if directory else []
    files: list[str] = []
    for directory in directories:
        prefix = directory.rstrip("/").replace("\\", "/").lower() + "/"
        files.extend(
            path for path in file_paths
            if path.replace("\\", "/").lower().startswith(prefix)
        )
    return directories, list(dict.fromkeys(files))


def _asks_for_files(question: str) -> bool:
    """True when the question asks to list files, with or without "folder"."""
    normalized = question.lower()
    return bool(
        re.search(r"\b(list|show|display|enumerate|what files?)\b", normalized)
        and re.search(r"\bfiles?\b", normalized)
    )


def _kind_word_mention(question: str, identifiers: list[str]) -> bool:
    stream = set(word_stream(question).split())
    return bool(stream & KIND_WORDS) or bool(identifiers)


def analyze_question(
    question: str,
    file_paths: list[str],
    code_map: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the structured plan that every later node reads."""
    identifiers = referenced_identifiers(question)
    symbols = resolve_symbols(question, code_map)
    rels = relationships(question)
    flow = _is_flow_question(question)

    directory_file_listing = is_directory_file_listing_question(question)
    directories: list[str] = []
    directory_files: list[str] = []
    if directory_file_listing or _asks_for_files(question):
        directories, directory_files = _directory_files(question, file_paths)
        # "list files in frontend/" resolves the folder from the path alone.
        directory_file_listing = directory_file_listing or bool(directories)
    directory: Optional[str] = directories[0] if directories else None
    folder_listing = is_folder_listing_question(question) and not directory_file_listing
    exhaustive = is_exhaustive_question(question, file_paths)
    file_content = is_file_content_request(question)
    overview = is_overview_question(question)
    architecture = is_architecture_question(question)

    reference = explicit_file_reference(question)
    # Every file the question names, not just the first one: "schemas.py and
    # models.py" must anchor both.
    requested_files: list[str] = []
    for candidate in [
        *([reference] if reference else []),
        *_FILE_REFERENCE_RE.findall(question),
    ]:
        resolved = requested_file_path(candidate, file_paths)
        if resolved and resolved not in requested_files:
            requested_files.append(resolved)

    # Priority order matters: a question that names a symbol or a flow must not
    # fall through to the generic "summarise" overview branch.
    if directory_file_listing:
        question_type = "directory_listing"
    elif folder_listing:
        question_type = "folder_listing"
    elif exhaustive:
        question_type = "exhaustive"
    elif file_content:
        question_type = "file_content"
    elif flow:
        # Ordered stages outrank a phrase-level symbol match: "review session"
        # in a from/to question names a stage, not the thing to explain.
        question_type = "flow"
    elif symbols:
        question_type = "symbol"
    elif overview:
        question_type = "overview"
    elif rels and _kind_word_mention(question, identifiers):
        question_type = "relationship"
    else:
        question_type = "concept"

    if question_type in {"symbol", "relationship"} and not rels:
        rels = []
    if question_type == "flow":
        rels = list(dict.fromkeys([*rels, "callers", "callees"]))

    anchor_files: list[str] = []
    if question_type == "overview":
        anchor_files = overview_file_paths(file_paths)
        if architecture:
            anchor_files = list(dict.fromkeys([
                *anchor_files,
                *folder_summary_file_paths(file_paths),
            ]))
    elif question_type == "folder_listing":
        anchor_files = folder_summary_file_paths(file_paths)
    elif question_type == "exhaustive":
        anchor_files = collection_file_paths(question, file_paths)
    elif question_type == "directory_listing":
        anchor_files = directory_files
    elif question_type == "file_content":
        anchor_files = requested_files
    elif requested_files and not symbols:
        # The question names one file but not a symbol: that file is the anchor.
        anchor_files = requested_files

    required_evidence: list[dict[str, Any]] = []
    for path in requested_files or anchor_files[:6]:
        required_evidence.append(
            {
                "kind": "file",
                "target": path,
                "description": f"indexed source of {path}",
            }
        )
    for symbol in symbols:
        required_evidence.append(
            {
                "kind": "symbol",
                "target": symbol["qualified_name"],
                "file_path": symbol["file_path"],
                "start_line": symbol["start_line"],
                "end_line": symbol["end_line"],
                "description": (
                    f"definition of {symbol['qualified_name']} "
                    f"({symbol['file_path']}:{symbol['start_line']}-{symbol['end_line']})"
                ),
            }
        )
    subject = symbols[0]["qualified_name"] if symbols else (
        requested_files[0] if requested_files else "the implementation"
    )
    for relationship in rels:
        required_evidence.append(
            {
                "kind": relationship[:-1] if relationship.endswith("s") else relationship,
                "target": subject,
                "description": f"{relationship} of {subject}",
            }
        )
    if question_type == "flow":
        required_evidence.extend(
            [
                {
                    "kind": "entry_point",
                    "target": subject,
                    "description": "entry point that starts the flow",
                },
                {
                    "kind": "implementation",
                    "target": subject,
                    "description": "implementation steps in call order",
                },
            ]
        )

    # Requested files are read through their exact indexed chunks, not searched.
    queries = [question]
    flow_stages = flow_stage_queries(question) if question_type == "flow" else []
    if question_type == "flow":
        # Exact symbol spans are still retrieved structurally; the budget is
        # better spent searching for the stages the question walks through.
        queries.extend(flow_stages)
    else:
        for symbol in symbols[:2]:
            search = " ".join(
                dict.fromkeys([symbol["name"], symbol["qualified_name"]])
            )
            queries.append(search)
        # Relationship searches need a concrete target; without a symbol the
        # graph follows imports/calls during expansion instead of guessing.
        if symbols:
            for relationship in rels[:2]:
                queries.append(f"{relationship} of {symbols[0]['name']}")
    search_queries = list(dict.fromkeys(q.strip() for q in queries if q.strip()))
    search_queries = search_queries[:MAX_SEARCH_QUERIES]

    priority_files = list(dict.fromkeys([
        *requested_files,
        *(symbol["file_path"] for symbol in symbols),
        *anchor_files,
    ]))

    return {
        "question_type": question_type,
        "requested_files": requested_files,
        "file_references": sorted({
            ref for ref in [
                *([reference] if reference else []),
                *_FILE_REFERENCE_RE.findall(question),
            ]
        }),
        "identifiers": identifiers,
        "requested_symbols": symbols,
        "relationships": rels,
        "flow_stages": flow_stages,
        "required_evidence": required_evidence,
        "search_queries": search_queries,
        "anchor_files": anchor_files,
        "priority_files": priority_files,
        "directory": directory,
        "directories": directories,
        "directory_files": directory_files,
        "exhaustive": question_type == "exhaustive",
        "folder_listing": question_type == "folder_listing",
        "directory_listing": question_type == "directory_listing",
        "overview": question_type == "overview",
        "architecture": question_type == "overview" and architecture,
        "file_content": question_type == "file_content",
        "anchored": bool(requested_files or symbols or anchor_files),
    }
