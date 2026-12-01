"""Extract language-aware file, symbol, import, call, and route metadata."""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

from tree_sitter_language_pack import Error as TreeSitterError
from tree_sitter_language_pack import get_parser, process

logger = logging.getLogger(__name__)

HTTP_METHODS = {"get", "post", "put", "patch", "delete", "options", "head", "route", "api_route"}


def _node_text(node: Any, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _walk(node: Any):
    yield node
    for child in node.children:
        yield from _walk(child)


def _qualified_name(name: str, parents: tuple[str, ...]) -> str:
    return ".".join((*parents, name))


def _flatten_structure(items: list[Any], source: str) -> list[dict[str, Any]]:
    flattened: list[dict[str, Any]] = []

    def visit(items: list[Any], parents: tuple[str, ...]) -> None:
        for item in items:
            name = item.name
            if not isinstance(name, str) or not name.strip():
                visit(item.children, parents)
                continue

            span = item.span
            qualified_name = _qualified_name(name, parents)
            kind = str(item.kind).rsplit(".", 1)[-1].lower()
            flattened.append(
                {
                    "name": name,
                    "qualified_name": qualified_name,
                    "kind": kind,
                    "signature": item.signature or "",
                    "docstring": item.doc_comment or "",
                    "start_line": span.start_line + 1,
                    "end_line": span.end_line + 1,
                    "exported": False,
                }
            )
            visit(item.children, (*parents, name))

    visit(items, ())
    return flattened


def _import_module(statement: str, language: str) -> str:
    """Best-effort module name for an import statement of any language."""
    statement = (statement or "").strip()
    if not statement:
        return ""
    if language in {"python", "py"}:
        match = re.match(r"\s*from\s+([.\w]+)\s+import\b", statement)
        if match:
            return match.group(1)
        match = re.match(r"\s*import\s+([\w.]+)", statement)
        return match.group(1) if match else ""
    # C/C++ system headers use angle brackets instead of quotes.
    match = re.search(r"#\s*include\s*[<\"]([^>\"]+)[>\"]", statement)
    if match:
        return match.group(1)
    # Any language that imports through a string literal: Go, JS/TS, PHP, ...
    match = re.search(r"['\"]([^'\"]+)['\"]", statement)
    if match:
        return match.group(1)
    # Path-style imports without quotes: Rust ``use a::b``, Java ``import a.b``.
    match = re.match(r"\s*use\s+([\w:{}*, ]+?)\s*;", statement)
    if match:
        return match.group(1).split(" as ")[0].strip()
    match = re.match(r"\s*import\s+(?:static\s+)?([\w.*]+)\s*;?", statement)
    if match:
        return match.group(1)
    # Ruby/Lua ``require 'x'``, R ``library(x)`` / ``require(x)``.
    match = re.search(r"\brequire\s*\(?\s*([\w./:-]+)", statement)
    if match:
        return match.group(1)
    match = re.search(r"\b(?:library|include|source)\s*\(?\s*['\"]?([\w./:-]+)", statement)
    return match.group(1) if match else ""


# Import forms the parser may not report (e.g. C includes, R library calls).
_IMPORT_LINE_RE = re.compile(
    r"^\s*(?:#\s*include|import\s|from\s+\S+\s+import\s|use\s|require\s|library\s*\()"
)


def _call_name(node: Any, source: bytes) -> str:
    function = node.child_by_field_name("function")
    return _node_text(function, source).strip() if function else ""


def _string_value(node: Any, source: bytes) -> Optional[str]:
    if node is None or node.type not in {"string", "string_literal", "template_string"}:
        return None
    value = _node_text(node, source).strip()
    if len(value) >= 2 and value[0] in {"'", '"', "`"} and value[-1] == value[0]:
        return value[1:-1]
    return None


def _enclosing_symbol(line: int, symbols: list[dict[str, Any]]) -> Optional[str]:
    matches = [
        symbol for symbol in symbols
        if symbol["start_line"] <= line <= symbol["end_line"]
    ]
    if not matches:
        return None
    return min(matches, key=lambda symbol: symbol["end_line"] - symbol["start_line"])[
        "qualified_name"
    ]


def _decorated_handler(node: Any, source: bytes) -> Optional[str]:
    parent = node.parent
    while parent is not None:
        if parent.type == "decorated_definition":
            definition = parent.child_by_field_name("definition")
            name = definition.child_by_field_name("name") if definition else None
            return _node_text(name, source) if name else None
        parent = parent.parent
    return None


def _extract_calls_and_routes(
    root: Any,
    source: bytes,
    symbols: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    endpoints: list[dict[str, Any]] = []
    for node in _walk(root):
        if node.type not in {"call", "call_expression"}:
            continue

        callee = _call_name(node, source)
        if not callee:
            continue
        line = node.start_point.row + 1
        caller = _decorated_handler(node, source) or _enclosing_symbol(line, symbols)
        calls.append({"caller": caller or "<module>", "callee": callee, "line": line})

        method = callee.rsplit(".", 1)[-1].lower()
        if method not in HTTP_METHODS:
            continue
        arguments = node.child_by_field_name("arguments")
        named_arguments = [child for child in arguments.children if child.is_named] if arguments else []
        if not named_arguments:
            continue
        route_path = _string_value(named_arguments[0], source)
        if route_path is None:
            continue
        handler = _decorated_handler(node, source)
        if handler is None and len(named_arguments) > 1:
            handler = _node_text(named_arguments[1], source).strip()
        endpoints.append(
            {
                "method": method.upper(),
                "path": route_path,
                "handler": handler or caller or "<unknown>",
                "line": line,
            }
        )
    return calls, endpoints


# Grammars for languages where a function is a value report the node kind as
# its name (R ``train_model <- function(...)``); recover the real name.
_ANONYMOUS_NAMES = {"function", "func", "def", "fn", "lambda", "anonymous", "method"}


def _repair_anonymous_symbols(
    symbols: list[dict[str, Any]],
    source_text: str,
) -> None:
    lines = source_text.splitlines()
    for symbol in symbols:
        name = str(symbol.get("name") or "")
        if name.lower() not in _ANONYMOUS_NAMES:
            continue
        start = int(symbol.get("start_line") or 1) - 1
        if not (0 <= start < len(lines)):
            continue
        line = lines[start]
        match = re.search(
            r"([A-Za-z_][\w.]*)\s*(?:<-|=|:=)\s*(?:function|func|def|fn|lambda)\b",
            line,
        ) or re.search(r"\b(?:function|func|def|fn)\s+([A-Za-z_][\w.]*)\s*[({]", line)
        if not match:
            continue
        recovered = match.group(1)
        parent = symbol.get("qualified_name", "")
        prefix = parent[: -len(name)] if parent.endswith(name) else ""
        symbol["name"] = recovered
        symbol["qualified_name"] = f"{prefix}{recovered}"


def extract_code_structure(path: str, source_text: str) -> dict[str, Any]:
    """Return best-effort structural metadata; parser failures do not block indexing."""
    empty: dict[str, Any] = {
        "parser_language": None,
        "parse_error": None,
        "imports": [],
        "symbols": [],
        "calls": [],
        "endpoints": [],
        "exports": [],
    }

    try:
        from tree_sitter_language_pack import detect_language_from_path

        language = detect_language_from_path(path)
        if not language:
            return empty
        parse_result = process(source_text, {"language": language})
        parser = get_parser(language)
        source = source_text.encode("utf-8")
        tree = parser.parse(source)
    except TreeSitterError as exc:
        logger.warning(
            "Could not extract code structure for %s (%s): %s",
            path,
            type(exc).__name__,
            exc,
        )
        return {**empty, "parse_error": type(exc).__name__}

    symbols = _flatten_structure(parse_result.structure, source_text)
    _repair_anonymous_symbols(symbols, source_text)
    exported_names = {
        item.name
        for item in parse_result.exports
        if isinstance(item.name, str) and item.name.strip()
    }
    for symbol in symbols:
        symbol["exported"] = symbol["name"] in exported_names

    imports = [
        {
            "module": _import_module(item.source, language),
            "statement": item.source,
            "names": list(item.items),
            "line": item.span.start_line + 1,
        }
        for item in parse_result.imports
    ]
    if not imports:
        # Some grammars do not expose imports; read the declaration lines so a
        # C/Go/R file still reports what it depends on.
        for number, line in enumerate(source_text.splitlines(), start=1):
            if not _IMPORT_LINE_RE.match(line):
                continue
            module = _import_module(line, language)
            if module:
                imports.append(
                    {"module": module, "statement": line.strip(), "names": [], "line": number}
                )
    calls, endpoints = _extract_calls_and_routes(tree.root_node, source, symbols)
    return {
        "parser_language": language,
        "parse_error": "syntax_error" if tree.root_node.has_error else None,
        "imports": imports,
        "symbols": symbols,
        "calls": calls,
        "endpoints": endpoints,
        "exports": sorted(exported_names),
    }
