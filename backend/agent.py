"""
Stateful agentic RAG over a repository.

LangGraph workflow:

    plan ──► retrieve ──► rerank ──► reflect ──┬─(gaps)──► expand ──► rerank …
                                               └─(enough)──► assemble ──► answer ──► verify

The plan is one structured question plan (question type, resolved files and
symbols with exact spans, required evidence). Retrieval pulls exact symbol spans
before hybrid RRF search; rerank scores each candidate with a cross-encoder over
(question, passage) on top of the semantic/lexical/structural/graph blend;
reflect only asks for the evidence it can name as missing; expand follows
callers/callees/imports and runs those targeted lookups; assemble merges the
retrieved chunks into one numbered evidence block; answer is generated from that
block only and verify checks it back against the same numbered lines.

Every node persists its state to ``agent_checkpoints`` so a run can be
inspected/replayed, and the whole run is recorded in ``agent_runs``.
"""

from __future__ import annotations

import logging
import os
import re
import time
import json
from typing import Any, Optional, TypedDict

import requests
from langgraph.graph import END, START, StateGraph

import app as db
import cross_encoder
import indexer
import intent_router
from question_plan import MAX_SPAN_LINES, analyze_question, symbol_candidates, word_stream


MAX_ATTEMPTS = 5
TOP_K = max(1, int(os.getenv("TOP_K", "8")))
EXHAUSTIVE_TOP_K = max(TOP_K, int(os.getenv("EXHAUSTIVE_TOP_K", "48")))
MAX_EXPANSION_FILES = max(1, int(os.getenv("MAX_EXPANSION_FILES", "20")))
MAX_EXPANSION_SPANS = max(1, int(os.getenv("MAX_EXPANSION_SPANS", "40")))
MAX_SYMBOL_CANDIDATES = 6
MAX_ANSWER_CONTEXT_CHARS = max(
    1000, int(os.getenv("MAX_ANSWER_CONTEXT_CHARS", "60000"))
)
# How many of the plan's searches the first retrieval pass runs.
MAX_PLAN_SEARCHES = max(1, int(os.getenv("MAX_PLAN_SEARCHES", "4")))
# How many times per question the model may judge evidence sufficiency. Free
# model quotas are per day, so one review per question is the affordable limit.
MAX_EVIDENCE_REVIEWS = 1
# How many top candidates the cross-encoder reads. Scoring is one model call for
# the whole batch, so this trades latency for reranking quality.
CROSS_ENCODER_CANDIDATES = max(1, int(os.getenv("RERANK_CANDIDATES", "40")))
CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")
OPENROUTER_TIMEOUT = int(os.getenv("OPENROUTER_TIMEOUT", "90"))
# Reasoning models spend output tokens on hidden reasoning before emitting any
# content, so a small budget can be consumed entirely and return empty text.
OPENROUTER_MAX_TOKENS = int(os.getenv("OPENROUTER_MAX_TOKENS", "8192"))
# Longest rate-limit wait spent inline instead of switching/deferring a model.
OPENROUTER_SHORT_WAIT = int(os.getenv("OPENROUTER_SHORT_WAIT", "10"))
GEMINI_TIMEOUT = int(os.getenv("GEMINI_TIMEOUT", "60"))
# Thinking tokens count against the output budget on Gemini flash models, so a
# small budget cuts a detailed answer off mid-sentence.
GEMINI_MAX_TOKENS = int(os.getenv("GEMINI_MAX_TOKENS", "8192"))


def _model_chain(env_name: str, defaults: list[str]) -> list[str]:
    """Ordered model names from ``env_name`` (comma separated) or ``defaults``."""
    raw = (os.getenv(env_name) or "").strip()
    names = raw.split(",") if raw else defaults
    chain: list[str] = []
    for name in names:
        name = name.strip()
        if name and name not in chain:
            chain.append(name)
    return chain


# Free tiers are limited per model (20/day for the Gemini flash models), so one
# exhausted model must not disable the agent: each provider is tried as a chain
# and an unavailable model is skipped until its own cooldown expires.
# Only models that answer with this key are listed: gemini-3.6-flash,
# gemini-3.7-flash and gemini-3.8-flash return 503/504 on the free tier, and the
# 2.x models are no longer available to new keys.
GEMINI_CHAT_MODELS = _model_chain(
    "GEMINI_CHAT_MODELS",
    [
        CHAT_MODEL,
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
    ],
)
# Free OpenRouter models are rate limited per model, so the fallback keeps a
# short chain of models that answer grounded questions instead of one.
OPENROUTER_MODELS = _model_chain(
    "OPENROUTER_MODELS",
    [
        OPENROUTER_MODEL,
        "baidu/ernie-5.5-flash-preview:free",
        "openrouter/free",
    ],
)
# Longest a model is skipped after the provider says it is exhausted.
MAX_MODEL_COOLDOWN = 6 * 3600
_model_cooldowns: dict[str, float] = {}
logger = logging.getLogger(__name__)


def _cool_down(provider: str, model: str, seconds: Optional[float]) -> int:
    """Skip ``model`` for ``seconds`` and return the cooldown actually applied."""
    wait = int(max(30, min(float(seconds or 60), MAX_MODEL_COOLDOWN)))
    _model_cooldowns[f"{provider}:{model}"] = time.time() + wait
    return wait


def _model_ready(provider: str, model: str) -> bool:
    return _model_cooldowns.get(f"{provider}:{model}", 0.0) <= time.time()


def _status_code(exc: Exception) -> Optional[int]:
    """HTTP status of an SDK/request error, when it has one."""
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    match = re.search(r"['\"]code['\"]:\s*(\d{3})", str(exc))
    return int(match.group(1)) if match else None


def _retry_delay(text: str) -> Optional[int]:
    """Seconds a provider asks us to wait before retrying (quota/rate limits)."""
    match = re.search(r"retryDelay['\"]?\s*:\s*['\"]?([\d.]+)s", text)
    if match:
        return int(float(match.group(1)))
    match = re.search(r"retry_after_seconds['\"]?\s*:\s*([\d.]+)", text)
    if match:
        return int(float(match.group(1)))
    match = re.search(r"retry in (\d+)h(\d+)m([\d.]+)s", text)
    if match:
        hours, minutes, seconds = match.groups()
        return int(int(hours) * 3600 + int(minutes) * 60 + float(seconds))
    match = re.search(r"retry in (\d+)m([\d.]+)s", text)
    if match:
        minutes, seconds = match.groups()
        return int(int(minutes) * 60 + float(seconds))
    match = re.search(r"retry in ([\d.]+)s", text)
    if match:
        return int(float(match.group(1)))
    return None


def _finish_reason(resp: Any) -> str:
    """Finish reason name of a Gemini response, or ``""`` when absent."""
    try:
        reason = resp.candidates[0].finish_reason
    except Exception:
        return ""
    return str(getattr(reason, "name", reason) or "")


def _redacted(detail: str) -> str:
    for name in ("GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        key = (os.getenv(name) or "").strip()
        if key:
            detail = detail.replace(key, "[redacted]")
    return detail


class AgentState(TypedDict, total=False):
    question: str
    repo_id: str
    run_id: str
    file_paths: list[str]
    plan: list[str]
    question_plan: dict[str, Any]
    next_actions: list[dict[str, Any]]
    attempted_actions: list[str]
    pending: list[str]
    attempts: int
    retrieved: list[dict[str, Any]]
    context_hits: list[dict[str, Any]]
    notes: list[str]
    answer: str
    tokens: int
    enough: bool
    exhaustive: bool
    folder_listing: bool
    overview: bool
    file_content_request: bool
    requested_file_path: str
    directory_file_listing: bool
    requested_directory_path: str
    requested_directory_paths: list[str]
    listed_file_paths: list[str]
    code_map: list[dict[str, Any]]
    map_hints: list[dict[str, Any]]
    map_paths: list[str]
    evidence_sufficient: bool
    evidence_gaps: list[dict[str, Any]]
    evidence_text: str
    rerank_method: str
    missing_evidence: list[str]
    answer_needs_verification: bool
    evidence_reviews: int


# ─────────────────────────────── LLM helper ───────────────────────────────


def _openrouter_model(
    prompt: str, model: str, key: str, max_tokens: int
) -> Optional[str]:
    """Single OpenRouter model call; applies its own cooldown on rate limits."""
    budget = max_tokens
    for attempt in range(2):
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                    "X-Title": "Codebase RAG",
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": budget,
                },
                timeout=OPENROUTER_TIMEOUT,
            )
            if resp.status_code == 429:
                delay = _retry_delay(resp.text) or 60
                if delay <= OPENROUTER_SHORT_WAIT and attempt == 0:
                    # A brief per-minute limit: waiting it out is cheaper than
                    # losing the answer, since the free chain has few models.
                    logger.warning(
                        "OpenRouter model %s is briefly rate limited; retrying in %ss.",
                        model,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                wait = _cool_down("openrouter", model, delay)
                logger.warning(
                    "OpenRouter model %s is rate limited; skipping it for %ss.",
                    model,
                    wait,
                )
                return None
            if resp.status_code == 402:
                _cool_down("openrouter", model, MAX_MODEL_COOLDOWN)
                logger.warning(
                    "OpenRouter model %s needs credits that the key does not have; "
                    "skipping it.",
                    model,
                )
                return None
            if resp.status_code in (403, 404):
                _cool_down("openrouter", model, 3600)
                logger.warning(
                    "OpenRouter model %s is not available (%s); trying the next model.",
                    model,
                    resp.status_code,
                )
                return None
            resp.raise_for_status()
            payload = resp.json()
            choice = (payload.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            text = (message.get("content") or "").strip()
            if text:
                return text
            usage = payload.get("usage") or {}
            finish_reason = choice.get("finish_reason")
            reasoning_tokens = (usage.get("completion_tokens_details") or {}).get(
                "reasoning_tokens"
            )
            logger.warning(
                "OpenRouter model %s returned no content (finish_reason=%s, "
                "completion_tokens=%s, reasoning_tokens=%s, max_tokens=%s).",
                model,
                finish_reason,
                usage.get("completion_tokens"),
                reasoning_tokens,
                budget,
            )
            # A reasoning model can spend the whole budget before writing text.
            if finish_reason == "length" and attempt == 0:
                budget *= 2
                logger.warning(
                    "Retrying OpenRouter model %s with max_tokens=%s.", model, budget
                )
                continue
            return None
        except Exception as exc:
            logger.warning(
                "OpenRouter request failed for model %s (%s): %s",
                model,
                type(exc).__name__,
                _redacted(str(exc)),
            )
            return None
    return None


def _openrouter_llm(prompt: str, max_tokens: Optional[int] = None) -> Optional[str]:
    """Single-turn chat over the configured OpenRouter models, in order."""
    key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if not key:
        logger.warning("OPENROUTER_API_KEY is not configured; chat fallback is disabled.")
        return None
    budget = max_tokens or OPENROUTER_MAX_TOKENS
    cooling: list[str] = []
    for model in OPENROUTER_MODELS:
        if not _model_ready("openrouter", model):
            cooling.append(model)
            continue
        text = _openrouter_model(prompt, model, key, budget)
        if text:
            return text
    if cooling and len(cooling) == len(OPENROUTER_MODELS):
        # Otherwise a transient rate limit makes the whole fallback vanish with
        # no trace in the log, which looks like a broken key.
        logger.warning(
            "Every OpenRouter model is cooling down after a rate limit (%s); "
            "the next question will retry them.",
            ", ".join(cooling),
        )
    return None


def _gemini_llm(prompt: str) -> Optional[str]:
    """Single-turn chat over the configured Gemini models, in order."""
    client = indexer._genai()
    if client is None:
        return None
    try:
        from google.genai import types
    except Exception:  # pragma: no cover - SDK import failure
        return None
    budget = GEMINI_MAX_TOKENS
    for model in GEMINI_CHAT_MODELS:
        if not _model_ready("gemini", model):
            continue
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        max_output_tokens=budget,
                        http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT * 1000),
                    ),
                )
                text = (getattr(resp, "text", None) or "").strip()
                truncated = _finish_reason(resp) == "MAX_TOKENS"
                if truncated and attempt == 0:
                    # The model spent the budget on thinking and the visible
                    # answer was cut off; retry with room to finish it.
                    budget *= 2
                    logger.warning(
                        "Gemini model %s hit its output limit; retrying with "
                        "max_output_tokens=%s.",
                        model,
                        budget,
                    )
                    continue
                if truncated:
                    # A fragment that starts mid-sentence is worse than asking
                    # the next model, which gets the same question.
                    logger.warning(
                        "Gemini model %s still hit its output limit; trying the "
                        "next model.",
                        model,
                    )
                    break
                if text:
                    return text
                break
            except Exception as exc:
                code = _status_code(exc)
                if code in (503, 504) and attempt == 0:
                    logger.warning(
                        "Gemini request for model %s failed with retryable status %s; "
                        "retrying once.",
                        model,
                        code,
                    )
                    time.sleep(1)
                    continue
                if code in (403, 404, 429):
                    # Per-model limits: keep this model out of the rotation and
                    # let the next configured model try the same question.
                    wait = _cool_down(
                        "gemini",
                        model,
                        _retry_delay(str(exc)) or (MAX_MODEL_COOLDOWN if code == 404 else 600),
                    )
                    logger.warning(
                        "Gemini model %s is unavailable (%s); skipping it for %ss and "
                        "trying the next model.",
                        model,
                        code,
                        wait,
                    )
                    break
                if code in (503, 504):
                    # The retry above already failed, so the model is having an
                    # outage rather than a one-off blip: park it briefly instead
                    # of paying this timeout on every following question.
                    wait = _cool_down("gemini", model, 120)
                    logger.warning(
                        "Gemini model %s is still unavailable (%s); skipping it "
                        "for %ss and trying the next model.",
                        model,
                        code,
                        wait,
                    )
                    break
                logger.warning(
                    "Gemini request failed for model %s (%s): %s; trying the next "
                    "model.",
                    model,
                    type(exc).__name__,
                    _redacted(str(exc)),
                )
                # A deadline/outage on one model says nothing about the others:
                # keep the rest of the chain available for this same question.
                break
    return None


def _llm(prompt: str) -> Optional[str]:
    """Single-turn completion: Gemini models first, then OpenRouter models."""
    text = _gemini_llm(prompt) or _openrouter_llm(prompt)
    if not text:
        logger.error(
            "Every chat model failed for this request; falling back to indexed "
            "source excerpts."
        )
    return text


def _tokens(resp_text: str) -> int:
    # Rough estimate when the API does not return usage metadata.
    return max(1, len(resp_text) // 4)


def _format_source_chunk(hit: dict[str, Any]) -> str:
    path = hit.get("file_path") or "file"
    line = hit.get("line_number") or "?"
    heading = f"**{path}:{line}**"
    content = hit["content"]
    if path.lower().endswith((".md", ".mdx", ".rst")):
        return f"{heading}\n\n{content}"
    return f"{heading}\n```text\n{content}\n```"


def _format_indexed_file(path: str, chunks: list[dict[str, Any]]) -> str:
    return intent_router.format_indexed_file(path, chunks)


def _file_line_map(chunks: list[dict[str, Any]]) -> tuple[dict[int, str], Optional[str]]:
    """Rebuild file lines from indexed chunks; overlapping windows collapse by line."""
    lines: dict[int, str] = {}
    file_id: Optional[str] = None
    for chunk in chunks:
        start_line = int(chunk.get("line_number") or 1)
        file_id = file_id or chunk.get("file_id")
        for offset, line in enumerate(chunk.get("content", "").splitlines()):
            lines.setdefault(start_line + offset, line)
    return lines, file_id


def _span_hits(
    repo_id: str,
    spans: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Turn exact line spans into evidence hits using the indexed source.

    Retrieval normally returns 60-line windows, which cut functions in half and
    duplicate lines between overlapping windows. A span hit instead carries the
    exact ``start_line``/``end_line`` recorded by Tree-sitter, so the model sees
    a whole function or class with numbers that match the file.
    """
    if not spans:
        return []
    by_path: dict[str, dict[int, str]] = {}
    file_ids: dict[str, Optional[str]] = {}
    for path in dict.fromkeys(span["file_path"] for span in spans):
        lines, file_id = _file_line_map(db.chunks_for_file_paths(repo_id, [path]))
        by_path[path] = lines
        file_ids[path] = file_id

    hits: list[dict[str, Any]] = []
    for span in spans:
        path = span.get("file_path") or ""
        lines = by_path.get(path) or {}
        start = max(1, int(span.get("start_line") or 1))
        end = max(start, int(span.get("end_line") or start))
        body: list[str] = []
        first_line: Optional[int] = None
        for line_number in range(start, end + 1):
            if line_number not in lines:
                break
            first_line = line_number if first_line is None else first_line
            body.append(lines[line_number])
        if not body or first_line is None:
            continue
        last_line = first_line + len(body) - 1
        hits.append(
            {
                "id": f"span:{path}:{first_line}:{last_line}",
                "file_id": file_ids.get(path),
                "chunk_index": -1,
                "line_number": first_line,
                "content": "\n".join(body),
                "file_path": path,
                "distance": None,
                "rrf_score": 0.0,
                "structural": True,
                "required": bool(span.get("required")),
                "symbol": span.get("symbol") or "",
                "reason": span.get("reason") or "exact symbol span",
            }
        )
    return hits


def _normalized(name: str) -> str:
    return " ".join(word_stream(name).split())


def _symbol_records(
    code_map: list[dict[str, Any]],
    *,
    max_lines: int = MAX_SPAN_LINES,
) -> list[dict[str, Any]]:
    records = []
    for path, symbol in symbol_candidates(code_map):
        start = int(symbol.get("start_line") or 1)
        end = int(symbol.get("end_line") or start)
        records.append(
            {
                "name": str(symbol.get("name")),
                "qualified_name": str(symbol.get("qualified_name") or symbol.get("name")),
                "kind": str(symbol.get("kind") or "symbol"),
                "file_path": path,
                "start_line": start,
                "end_line": max(start, min(end, start + max_lines - 1)),
            }
        )
    return records


def _find_symbol_records(
    target: str,
    code_map: list[dict[str, Any]],
    path: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Resolve a name (or ``file.py:name``) to exact symbol records."""
    query = target.strip()
    if ":" in query and not query.split(":", 1)[1].replace("_", "").isdigit():
        maybe_path, maybe_name = query.rsplit(":", 1)
        if maybe_name.strip():
            path = path or maybe_path.strip()
            query = maybe_name.strip()
    wanted = _normalized(query.rsplit(".", 1)[-1])
    required = _normalized(query)
    if not wanted:
        return []
    records = _symbol_records(code_map)
    if path:
        same_file = [
            record for record in records
            if record["file_path"].replace("\\", "/").lower()
            == path.replace("\\", "/").lower()
        ]
        if same_file:
            records = same_file
    exact_qualified = [
        record for record in records
        if _normalized(record["qualified_name"]) == required
    ]
    exact_name = [record for record in records if _normalized(record["name"]) == wanted]
    if exact_qualified:
        return exact_qualified[:MAX_SYMBOL_CANDIDATES]
    if exact_name:
        return exact_name[:MAX_SYMBOL_CANDIDATES]
    partial = [
        record for record in records
        if wanted in _normalized(record["name"])
        or _normalized(record["name"]) in wanted
    ]
    return partial[:MAX_SYMBOL_CANDIDATES]


def _call_edges(code_map: list[dict[str, Any]]) -> list[dict[str, Any]]:
    edges: list[dict[str, Any]] = []
    for entry in code_map:
        path = entry.get("file_path") or ""
        structure = entry.get("structure") or {}
        for call in structure.get("calls") or []:
            callee = str(call.get("callee") or "")
            if not callee:
                continue
            edges.append(
                {
                    "file_path": path,
                    "caller": str(call.get("caller") or "<module>"),
                    "callee": callee,
                    "callee_name": callee.rsplit(".", 1)[-1],
                    "line": int(call.get("line") or 0),
                }
            )
    return edges


def _resolve_repo_path(target: str, file_paths: list[str]) -> Optional[str]:
    normalized = target.replace("\\", "/").strip().lower()
    if not normalized:
        return None
    by_normalized = {path.replace("\\", "/").lower(): path for path in file_paths}
    exact = by_normalized.get(normalized)
    if exact:
        return exact
    suffix = [
        path for key, path in by_normalized.items()
        if key.endswith("/" + normalized)
    ]
    if len(suffix) == 1:
        return suffix[0]
    basename = normalized.rsplit("/", 1)[-1]
    basename_matches = [
        path for key, path in by_normalized.items()
        if key.rsplit("/", 1)[-1] == basename
    ]
    return basename_matches[0] if len(basename_matches) == 1 else None


def _query_terms(text: str) -> set[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    terms = {term.lower() for term in re.findall(r"[A-Za-z0-9_]+", text)}
    return {
        term for term in terms
        if len(term) > 2 and term not in db.STOPWORDS
    }


def _rank_code_map(question: str, code_map: list[dict[str, Any]]) -> list[dict[str, Any]]:
    query_terms = _query_terms(question)
    ranked: list[tuple[int, dict[str, Any]]] = []
    for entry in code_map:
        structure = entry.get("structure") or {}
        path = entry.get("file_path") or ""
        path_terms = _query_terms(path.replace("/", " ").replace(".", " "))
        symbols = structure.get("symbols", [])
        symbol_text = " ".join(
            " ".join(
                str(symbol.get(field, ""))
                for field in ("name", "qualified_name", "signature", "docstring")
            )
            for symbol in symbols
        )
        symbol_text += " " + " ".join(
            f"{item.get('module', '')} {item.get('statement', '')}"
            for item in structure.get("imports", [])
        )
        symbol_text += " " + " ".join(
            f"{item.get('caller', '')} {item.get('callee', '')}"
            for item in structure.get("calls", [])
        )
        symbol_terms = _query_terms(symbol_text)
        endpoint_text = " ".join(
            f"{item.get('method', '')} {item.get('path', '')} {item.get('handler', '')}"
            for item in structure.get("endpoints", [])
        )
        endpoint_terms = _query_terms(endpoint_text)
        path_score = len(query_terms & path_terms)
        symbol_score = len(query_terms & symbol_terms)
        endpoint_score = len(query_terms & endpoint_terms)
        score = path_score * 5 + symbol_score * 4 + endpoint_score * 5
        normalized_question = question.replace("\\", "/").lower()
        if path and path.lower() in normalized_question:
            score += 20
        if score:
            ranked.append(
                (
                    score,
                    {
                        "file_path": path,
                        "score": score,
                        "symbols": [
                            symbol for symbol in symbols
                            if query_terms
                            & _query_terms(
                                f"{symbol.get('name', '')} "
                                f"{symbol.get('qualified_name', '')} "
                                f"{symbol.get('signature', '')}"
                            )
                        ][:12],
                        "imports": structure.get("imports", [])[:8],
                        "endpoints": structure.get("endpoints", [])[:8],
                    },
                )
            )
    ranked.sort(key=lambda row: (-row[0], row[1]["file_path"]))
    return [entry for _score, entry in ranked[:12]]


def _relation_paths(
    plan: dict[str, Any],
    code_map: list[dict[str, Any]],
) -> dict[str, int]:
    """Count caller/callee/import links between the plan targets and files."""
    targets = {
        _normalized(symbol["name"])
        for symbol in plan.get("requested_symbols", [])
    }
    targets |= {_normalized(name) for name in plan.get("identifiers", [])}
    targets.discard("")
    seed_files = set(plan.get("priority_files") or [])
    if not targets and not seed_files:
        return {}

    symbol_files = {
        _normalized(record["name"]): record["file_path"]
        for record in _symbol_records(code_map)
    }
    scores: dict[str, int] = {}
    for edge in _call_edges(code_map):
        path = edge["file_path"]
        if not path:
            continue
        # Files that call a target are related evidence (callers).
        if _normalized(edge["callee_name"]) in targets:
            scores[path] = scores.get(path, 0) + 1
        # Files defining something a target calls are related too (callees).
        if _normalized(edge["caller"].rsplit(".", 1)[-1]) in targets:
            callee_file = symbol_files.get(_normalized(edge["callee_name"]))
            if callee_file:
                scores[callee_file] = scores.get(callee_file, 0) + 1

    known_paths = {entry.get("file_path") for entry in code_map if entry.get("file_path")}
    for entry in code_map:
        path = entry.get("file_path")
        if path not in seed_files:
            continue
        structure = entry.get("structure") or {}
        for import_entry in structure.get("imports") or []:
            resolved = _resolve_local_import(
                path,
                str(import_entry.get("module") or ""),
                known_paths,
            )
            if resolved:
                scores[resolved] = scores.get(resolved, 0) + 1
    return scores


def _rerank_hits(
    question: str,
    hits: list[dict[str, Any]],
    code_map: list[dict[str, Any]],
    plan: Optional[dict[str, Any]] = None,
    stats: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Rank candidates: deterministic blend, then cross-encoder over the shortlist.

    The blend is a cheap recall-oriented pre-order:

    * semantic  – vector distance when the hit came from the pgvector side
    * lexical   – share of question terms present in the excerpt
    * structural– exact symbol matches and required file/symbol anchors
    * graph     – files that call, are called by, or import the targets

    The top ``CROSS_ENCODER_CANDIDATES`` of that list are then scored by the
    cross-encoder on (question, passage) pairs, which is what decides their final
    order. If the model is unavailable the blend order is kept unchanged.
    """
    plan = plan or {}
    query_terms = _query_terms(question)
    map_by_path = {entry.get("file_path"): entry for entry in code_map}
    required_paths = {
        path.replace("\\", "/").lower()
        for path in plan.get("priority_files", [])
    }
    required_symbols = {
        _normalized(symbol["qualified_name"])
        for symbol in plan.get("requested_symbols", [])
    } | {
        _normalized(symbol["name"])
        for symbol in plan.get("requested_symbols", [])
    }
    required_symbols.discard("")
    relation_scores = _relation_paths(plan, code_map)

    ranked = []
    for hit in hits:
        path = hit.get("file_path") or ""
        normalized_path = path.replace("\\", "/").lower()
        structure = (map_by_path.get(path) or {}).get("structure") or {}
        distance = hit.get("distance")
        semantic = (
            1.0 / (1.0 + max(0.0, float(distance)))
            if distance is not None
            else 0.0
        )
        content = hit.get("content", "")
        keyword_coverage = (
            len(query_terms & _query_terms(content)) / max(1, len(query_terms))
        )
        symbol_names = " ".join(
            f"{symbol.get('name', '')} {symbol.get('qualified_name', '')} "
            f"{symbol.get('signature', '')}"
            for symbol in structure.get("symbols", [])
        )
        symbol_stream = word_stream(f"{symbol_names} {hit.get('symbol', '')}")
        exact_symbols = sum(
            1 for name in required_symbols if f" {name} " in symbol_stream
        )
        if not required_symbols:
            exact_symbols = len(
                query_terms & _query_terms(symbol_names)
            )
        path_matches = len(
            query_terms & _query_terms(path.replace("/", " ").replace(".", " "))
        )
        if required_paths and any(
            normalized_path == candidate
            or normalized_path.endswith("/" + candidate)
            for candidate in required_paths
        ):
            path_matches += 2
        score = (
            float(hit.get("rrf_score") or 0) * 100
            + 6.0 * semantic
            + 2.0 * keyword_coverage
            + 8.0 * exact_symbols
            + 10.0 * path_matches
            + 6.0 * relation_scores.get(path, 0)
        )
        if hit.get("required"):
            score += 12.0
        if hit.get("structural"):
            score += 4.0
        ranked.append(({**hit, "rerank_score": score}, score))
    ranked.sort(
        key=lambda row: (
            -row[1],
            row[0].get("file_path") or "",
            row[0].get("line_number") or 0,
            row[0].get("chunk_index", 0),
        )
    )
    blended = [hit for hit, _score in ranked]
    blend_scores = [score for _hit, score in ranked]
    if stats is not None:
        stats.update({"method": "blend", "candidates": len(blended)})
    cross_ranked = _cross_encoder_order(question, blended, blend_scores, stats)
    return cross_ranked if cross_ranked is not None else blended


def _cross_encoder_passage(hit: dict[str, Any]) -> str:
    """Passage text for the reranker: path and line anchor plus the excerpt."""
    path = hit.get("file_path") or ""
    start = hit.get("line_number")
    header = f"{path}:{start}" if start else path
    return f"{header}\n{hit.get('content') or ''}"


def _cross_encoder_order(
    question: str,
    hits: list[dict[str, Any]],
    blend_scores: list[float],
    stats: Optional[dict[str, Any]] = None,
) -> Optional[list[dict[str, Any]]]:
    """Reorder the shortlist by cross-encoder score (``None`` = no signal)."""
    if not hits or not question.strip():
        return None
    window = min(len(hits), max(1, CROSS_ENCODER_CANDIDATES))
    scores = cross_encoder.score_pairs(
        question, [_cross_encoder_passage(hit) for hit in hits[:window]]
    )
    if not scores or len(scores) != window:
        return None

    low, high = min(scores), max(scores)
    spread = high - low
    scored: list[dict[str, Any]] = []
    for position, (hit, raw) in enumerate(zip(hits[:window], scores)):
        relevance = 0.5 if spread <= 1e-9 else (raw - low) / spread
        # The cross-encoder reads text only, so the plan's anchors get a small
        # explicit bonus: it cannot know the question named this exact symbol.
        anchor = 6.0 * bool(hit.get("required")) + 3.0 * bool(hit.get("structural"))
        hit["cross_score"] = round(raw, 4)
        hit["rerank_score"] = round(
            100.0 * relevance + anchor + 0.5 * blend_scores[position], 4
        )
        scored.append(hit)
    scored.sort(key=lambda hit: (-hit["rerank_score"], hit.get("file_path") or ""))

    # Candidates the model never read keep their blend score and stay behind the
    # reranked window instead of being mixed into an incomparable scale.
    tail = [
        {**hit, "rerank_score": blend_scores[position + window]}
        for position, hit in enumerate(hits[window:])
    ]
    if stats is not None:
        stats["method"] = f"cross-encoder:{cross_encoder.model_name()}"
        stats["scored"] = window
    return scored + tail


def _resolve_local_import(
    source_path: str,
    module: str,
    known_paths: set[str],
) -> Optional[str]:
    if not module:
        return None
    normalized_paths = {path.replace("\\", "/").lower(): path for path in known_paths}
    source_path = source_path.replace("\\", "/")
    is_relative = module.startswith(".")
    if is_relative:
        base = os.path.dirname(source_path)
        dots = len(module) - len(module.lstrip("."))
        for _ in range(max(0, dots - 1)):
            base = os.path.dirname(base)
        module_path = module[dots:].replace(".", "/")
        base_path = os.path.normpath(os.path.join(base, module_path)).replace("\\", "/")
    else:
        base_path = module.replace(".", "/").lstrip("/")

    # Resolution uses the extensions the index actually contains instead of a
    # fixed language list, so Go/Rust/R/... modules resolve the same way.
    base = base_path.lower()
    exact = normalized_paths.get(base)
    if exact:
        return exact
    prefixed = [
        path for normalized, path in normalized_paths.items()
        if normalized.startswith(base + ".")
        or normalized.startswith(base + "/index.")
        or normalized.startswith(base + "/__init__.")
        or normalized.startswith(base + "/mod.")
    ]
    if len(prefixed) == 1:
        return prefixed[0]
    suffix_matches = [
        path for normalized, path in normalized_paths.items()
        if normalized.startswith(base + "/")
        or normalized.endswith("/" + base + ".py")
        or normalized.endswith("/" + base + "/__init__.py")
    ]
    return suffix_matches[0] if len(suffix_matches) == 1 else None


def _related_source_paths(
    hits: list[dict[str, Any]],
    code_map: list[dict[str, Any]],
) -> list[str]:
    map_by_path = {entry.get("file_path"): entry for entry in code_map}
    known_paths = {path for path in map_by_path if path}
    selected = list(dict.fromkeys(
        hit.get("file_path") for hit in hits[:4] if hit.get("file_path")
    ))
    related: list[str] = []
    selected_symbols: set[str] = set()
    for path in selected:
        entry = map_by_path.get(path) or {}
        structure = entry.get("structure") or {}
        selected_symbols.update(
            symbol.get("name", "").lower()
            for symbol in structure.get("symbols", [])
            if symbol.get("name")
        )
        for import_entry in structure.get("imports", []):
            local_path = _resolve_local_import(
                path,
                import_entry.get("module", ""),
                known_paths,
            )
            if local_path and local_path not in selected and local_path not in related:
                related.append(local_path)
        for call in structure.get("calls", []):
            target_name = call.get("callee", "").rsplit(".", 1)[-1].lower()
            if not target_name:
                continue
            for entry_path, map_entry in map_by_path.items():
                candidate_structure = map_entry.get("structure") or {}
                if any(
                    symbol.get("name", "").lower() == target_name
                    for symbol in candidate_structure.get("symbols", [])
                ) and entry_path not in selected and entry_path not in related:
                    related.append(entry_path)

    if selected_symbols:
        for path, entry in map_by_path.items():
            if path in selected or path in related:
                continue
            structure = entry.get("structure") or {}
            if any(
                call.get("callee", "").rsplit(".", 1)[-1].lower() in selected_symbols
                for call in structure.get("calls", [])
            ):
                related.append(path)
    return (selected + related)[:MAX_EXPANSION_FILES]


def _merge_hits(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged = {hit["id"]: dict(hit) for hit in existing}
    for rank, hit in enumerate(incoming, start=1):
        candidate = dict(hit)
        candidate_score = float(candidate.get("rrf_score") or 1 / (60 + rank))
        if candidate["id"] in merged:
            current = merged[candidate["id"]]
            current["rrf_score"] = float(current.get("rrf_score") or 0) + candidate_score
        else:
            candidate["rrf_score"] = candidate_score
            merged[candidate["id"]] = candidate
    return list(merged.values())


def _merge_hit_runs(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge overlapping chunks and symbol spans into contiguous line runs.

    Retrieval returns 60-line windows that overlap by 10 lines, plus exact
    Tree-sitter spans that sit inside those windows. Merging them line-by-line
    removes the duplicates and gives each file one numbered excerpt per
    contiguous region, so citations map back to real file lines.
    """
    per_file: dict[str, dict[int, tuple[str, int, bool]]] = {}
    order: dict[str, int] = {}
    for rank, hit in enumerate(hits):
        path = hit.get("file_path") or "unknown"
        order.setdefault(path, rank)
        start = int(hit.get("line_number") or 1)
        required = bool(hit.get("required"))
        bucket = per_file.setdefault(path, {})
        for offset, line in enumerate(str(hit.get("content") or "").splitlines()):
            number = start + offset
            previous = bucket.get(number)
            if previous is None:
                bucket[number] = (line, rank, required)
            elif rank < previous[1] or (required and not previous[2]):
                bucket[number] = (line, min(rank, previous[1]), required or previous[2])

    runs: list[dict[str, Any]] = []
    for path, lines in per_file.items():
        if not lines:
            continue
        numbers = sorted(lines)
        group = [numbers[0]]
        for number in numbers[1:]:
            if number == group[-1] + 1:
                group.append(number)
                continue
            runs.append(_make_run(path, group, lines, order[path]))
            group = [number]
        runs.append(_make_run(path, group, lines, order[path]))
    return runs


def _make_run(
    path: str,
    numbers: list[int],
    lines: dict[int, tuple[str, int, bool]],
    base_rank: int,
) -> dict[str, Any]:
    return {
        "id": f"run:{path}:{numbers[0]}:{numbers[-1]}",
        "file_path": path,
        "line_number": numbers[0],
        "end_line": numbers[-1],
        "content": "\n".join(lines[number][0] for number in numbers),
        "required": any(lines[number][2] for number in numbers),
        "rank": min(base_rank, *(lines[number][1] for number in numbers)),
    }


def _format_evidence(
    hits: list[dict[str, Any]],
    max_chars: int = MAX_ANSWER_CONTEXT_CHARS,
) -> tuple[str, list[dict[str, Any]]]:
    """Pack merged, numbered source runs into the answer budget.

    Overlapping excerpts collapse into one run per contiguous line range so no
    line is shown twice and no function is cut at a chunk boundary. Required
    evidence (requested files, exact symbol spans) is packed first; runs that do
    not fit are skipped rather than ending the loop. When even the top run is
    too large, a line-aligned prefix is kept so the model still has citable
    evidence instead of an empty context.
    """
    if not hits:
        return "", []
    runs = _merge_hit_runs(hits)
    runs.sort(
        key=lambda run: (
            0 if run["required"] else 1,
            run["rank"],
            run["file_path"],
            run["line_number"],
        )
    )

    sections: list[str] = []
    included: list[dict[str, Any]] = []
    used = 0
    trimmed = False
    for run in runs:
        start_line = int(run["line_number"])
        numbered_lines = [
            f"{start_line + offset}: {line}"
            for offset, line in enumerate(run["content"].splitlines())
        ]
        if not numbered_lines:
            continue
        end_line = start_line + len(numbered_lines) - 1
        header = f"SOURCE {run['file_path']}:{start_line}-{end_line}"
        section = header + "\n" + "\n".join(numbered_lines)
        if used + len(section) <= max_chars:
            sections.append(section)
            included.append({**run, "end_line": end_line})
            used += len(section)
            continue
        if trimmed:
            continue
        # Only the highest-priority run may be split across the budget.
        trimmed = True
        remaining = max_chars - len(header) - used
        kept: list[str] = []
        for entry in numbered_lines:
            if len(entry) + 1 > remaining:
                break
            kept.append(entry)
            remaining -= len(entry) + 1
        if not kept:
            continue
        header = f"SOURCE {run['file_path']}:{start_line}-{start_line + len(kept) - 1}"
        kept_section = header + "\n" + "\n".join(kept)
        sections.append(kept_section)
        included.append(
            {
                **run,
                "content": "\n".join(
                    entry.split(": ", 1)[1] if ": " in entry else entry
                    for entry in kept
                ),
                "end_line": start_line + len(kept) - 1,
            }
        )
        used += len(kept_section)
    return "\n\n".join(sections), included


def _parse_json_object(text: str) -> Optional[dict[str, Any]]:
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
    start, end = candidate.find("{"), candidate.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        value = json.loads(candidate[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


# Models cite single lines ``[path:42]``, ranges ``[path:34-37]``, and several
# sources in one bracket ``[a.py:1-2; b.py:8]``.
# A path may itself contain brackets: ``frontend/src/app/review/[id]/page.tsx``.
_CITATION_GROUP_RE = re.compile(
    r"\[([^\[\]\n]*(?:\[[^\[\]\n]*\][^\[\]\n]*)*)\]"
)
_CITATION_PART_RE = re.compile(r"([^;,\n]+?):(\d+)(?:\s*[-–]\s*(\d+))?")


# Models also write the citation as inline code, `` `path:42` ``.
_INLINE_REF_RE = re.compile(r"`([^`\n]+)`")


def _citation_refs(answer: str) -> list[tuple[str, int, int]]:
    refs: list[tuple[str, int, int]] = []
    blocks = [group.group(1) for group in _CITATION_GROUP_RE.finditer(answer)]
    blocks.extend(span.group(1) for span in _INLINE_REF_RE.finditer(answer))
    for block in blocks:
        for part in _CITATION_PART_RE.finditer(block):
            path = part.group(1).strip()
            # Only something that looks like a file can anchor a citation, so
            # an inline `note: 3` in prose is not mistaken for one.
            if not path or ("." not in path and "/" not in path):
                continue
            start = int(part.group(2))
            end = int(part.group(3)) if part.group(3) else start
            refs.append((path, min(start, end), max(start, end)))
    return refs


def _has_citation(text: str) -> bool:
    return bool(_citation_refs(text))


def _is_lead_in(text: str) -> bool:
    """A short opening sentence such as "Here is how the flow works".

    It frames the answer instead of claiming anything about the repository, so
    it needs no source line of its own.
    """
    stripped = text.strip()
    return (
        0 < len(stripped) <= 200
        and "`" not in stripped
        and not re.search(r"[\w.-]+\.(?:py|ts|tsx|js|jsx|md|json|sql|css|html|ya?ml)\b", stripped)
    )


# Section labels are not claims: headings, bold labels and "What it shows:"
# lines organise an answer and carry no citation of their own.
_HEADING_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s|(?:\*\*|__)[^*_]+(?:\*\*|__)\s*$|[^.!?]{1,80}:$)"
)
# Phrases that state evidence is absent. They are conclusions about the
# retrieval, not claims that need a source line of their own.
_UNVERIFIED_PHRASES = (
    "not in the supplied", "not in the retrieved", "not in source", "not in evidence",
    "not shown", "not available", "unavailable", "cannot be verified",
    "could not be verified", "not verified", "no source", "no indexed", "missing",
)


def _is_label_or_caveat(line: str) -> bool:
    """True for headings and "this is not in the evidence" remarks."""
    text = line.strip().lstrip("-*+ ").strip()
    if not text or re.fullmatch(r"[-*_#` ]+", text):
        return True
    if _HEADING_LINE_RE.match(text):
        return True
    lowered = text.lower()
    if any(phrase in lowered for phrase in _UNVERIFIED_PHRASES):
        return True
    # A short line with no sentence punctuation is a section label.
    return len(text) <= 80 and not re.search(r"[.!?]\s*$", text)


def _answer_citations_valid(answer: str, hits: list[dict[str, Any]]) -> bool:
    source_lines: dict[str, set[int]] = {}
    for hit in hits:
        path = hit.get("file_path")
        if not path:
            continue
        start = int(hit.get("line_number") or 1)
        end = start + len(hit.get("content", "").splitlines()) - 1
        source_lines.setdefault(path, set()).update(range(start, end + 1))

    citations = _citation_refs(answer)
    if not citations:
        return False
    for path, start, end in citations:
        supplied = source_lines.get(path)
        if not supplied or start not in supplied or end not in supplied:
            return False

    # A fenced block is quoted evidence, not a prose claim: the sentence above
    # it carries the citation, so its lines must not each need one.
    prose_only = re.sub(r"```.*?```", "", answer, flags=re.DOTALL)
    for index, paragraph in enumerate(re.split(r"\n\s*\n", prose_only)):
        prose = [
            line for line in paragraph.splitlines()
            if line.strip() and not _is_label_or_caveat(line)
        ]
        if prose and not any(_has_citation(line) for line in prose):
            if index == 0 and _is_lead_in(paragraph):
                continue
            return False
        for line in prose:
            # Only top-level bullets are claims of their own; an indented item
            # is detail under the bullet that carries the citation.
            if re.match(r"^(?:[-*+]|\d+[.)])\s+", line) and not _has_citation(line):
                return False
    return True


def _code_fence(content: str) -> str:
    fence = "```"
    while fence in content:
        fence += "`"
    return fence


def _architecture_source_answer(
    hits: list[dict[str, Any]],
    code_map: list[dict[str, Any]],
) -> str:
    """Build a bounded repository map when no chat model can synthesize one."""
    entries = [
        entry for entry in code_map
        if isinstance(entry.get("file_path"), str) and entry["file_path"]
    ]
    grouped_paths: dict[str, list[str]] = {}
    for entry in entries:
        path = entry["file_path"].replace("\\", "/")
        group = path.split("/", 1)[0] if "/" in path else "repository root"
        grouped_paths.setdefault(group, []).append(path)

    answer = [
        "No chat model responded for this request, so this is a deterministic map "
        "of indexed repository structure, not an AI-generated architecture synthesis.",
        "",
        "## Indexed repository layout",
    ]
    for group, paths in sorted(grouped_paths.items()):
        paths = sorted(set(paths))
        examples = ", ".join(f"`{path}`" for path in paths[:5])
        more = f" (+{len(paths) - 5} more)" if len(paths) > 5 else ""
        answer.append(f"- **`{group}`** — {len(paths)} indexed files: {examples}{more}")

    structure_lines: list[str] = []
    for entry in entries:
        path = entry["file_path"]
        structure = entry.get("structure") or {}
        symbols = [
            symbol for symbol in structure.get("symbols") or []
            if isinstance(symbol, dict) and symbol.get("name")
        ]
        endpoints = [
            endpoint for endpoint in structure.get("endpoints") or []
            if isinstance(endpoint, dict) and endpoint.get("path")
        ]
        if not symbols and not endpoints:
            continue
        details = [
            f"`{symbol.get('kind', 'symbol')} {symbol['name']}` "
            f"[{path}:{int(symbol.get('start_line') or 1)}-"
            f"{int(symbol.get('end_line') or symbol.get('start_line') or 1)}]"
            for symbol in symbols[:3]
        ]
        details.extend(
            f"`{endpoint.get('method', '')} {endpoint['path']}` "
            f"[{path}:{int(endpoint.get('line') or 1)}]"
            for endpoint in endpoints[:3]
        )
        structure_lines.append(f"- `{path}`: " + "; ".join(details))
        if len(structure_lines) >= 24:
            break
    if structure_lines:
        answer.extend(["", "## Parser-detected code and routes", *structure_lines])
    else:
        answer.extend([
            "",
            "The indexed files do not have parser-derived symbols or routes available.",
        ])

    docs = []
    for hit in hits:
        path = str(hit.get("file_path") or "")
        if path.lower().endswith((".md", ".mdx", ".rst", ".adoc")):
            docs.append(hit)
    if docs:
        answer.extend(["", "## Retrieved documentation"])
        for hit in docs[:3]:
            answer.append(_format_source_chunk(hit))

    answer.extend([
        "",
        "This map reflects indexed text and parser results; unsupported formats or "
        "relationships not detected by the parser may be missing.",
    ])
    return "\n\n".join(answer)


def _source_answer(
    question: str,
    hits: list[dict[str, Any]],
    code_map: Optional[list[dict[str, Any]]] = None,
    plan: Optional[dict[str, Any]] = None,
) -> str:
    """Answer from the indexed source alone when no model can write the answer.

    Built only from indexed facts: file paths, the symbol spans recorded in
    ``repository_files.structure``, and the exact source lines that were
    retrieved. It leads with the file that best matches the question instead of
    apologising, so a rate-limited provider still yields the code that answers
    it, and every block carries a citation the index can back.
    """
    if not hits:
        return (
            "No indexed source matched this question. Re-index the repository or "
            "ask about a file that is indexed."
        )
    if (plan or {}).get("architecture"):
        return _architecture_source_answer(hits, code_map or [])

    symbols_by_path: dict[str, list[dict[str, Any]]] = {}
    for entry in code_map or []:
        path = entry.get("file_path") or ""
        structure = entry.get("structure") or {}
        symbols_by_path[path] = [
            symbol for symbol in (structure.get("symbols") or [])
            if isinstance(symbol, dict)
            and symbol.get("name")
            and symbol.get("start_line")
        ]

    # A symbol the question named is more useful than whichever definition the
    # file happens to declare first, so it leads the list and pulls its own
    # source lines into the excerpt.
    requested_by_path: dict[str, list[dict[str, Any]]] = {}
    for symbol in (plan or {}).get("requested_symbols") or []:
        path = symbol.get("file_path") or ""
        if path and symbol.get("start_line"):
            requested_by_path.setdefault(path, []).append(symbol)
    for path, requested in requested_by_path.items():
        symbols_by_path[path] = requested + [
            symbol for symbol in symbols_by_path.get(path, [])
            if symbol.get("start_line") not in {
                item.get("start_line") for item in requested
            }
        ]

    def _hit_covering(path: str) -> Optional[dict[str, Any]]:
        """The hit for ``path`` that actually holds a requested definition."""
        spans = requested_by_path.get(path) or []
        for hit in hits:
            if hit.get("file_path") != path:
                continue
            start = int(hit.get("line_number") or 1)
            end = start + len(str(hit.get("content") or "").splitlines()) - 1
            if any(
                start <= int(symbol["start_line"])
                and end >= int(symbol.get("end_line") or symbol["start_line"])
                for symbol in spans
            ):
                return hit
        return None

    order: list[str] = []
    for hit in hits:
        path = hit.get("file_path")
        if path and path not in order:
            order.append(path)

    blocks: list[str] = []
    for rank, path in enumerate(order[:2]):
        # A second file earns quoted source only when it contributes indexed
        # definitions; anything else is listed as a path instead of noise.
        if rank and not symbols_by_path.get(path):
            continue
        first = _hit_covering(path) or next(
            hit for hit in hits if hit.get("file_path") == path
        )
        start = int(first.get("line_number") or 1)
        excerpt = (first.get("content") or "").strip("\n")[:1600]
        if not excerpt:
            continue
        lines = [f"**`{path}`**", ""]
        symbols = symbols_by_path.get(path) or []
        if symbols:
            lines.append("Indexed definitions:")
            lines.extend(
                f"- `{symbol['name']}` — [{path}:{int(symbol['start_line'])}-"
                f"{int(symbol.get('end_line') or symbol['start_line'])}]"
                for symbol in symbols[:4]
            )
            lines.append("")
        fence = _code_fence(excerpt)
        lines.extend(
            [
                f"{fence}{indexer.language_for(path) or 'text'}",
                excerpt,
                fence,
                f"[{path}:{start}]",
            ]
        )
        blocks.append("\n".join(lines))

    parts = [f"Best indexed match for “{question}”:", "", "\n\n".join(blocks)]
    if len(order) > 2:
        parts.extend(
            ["", "Also retrieved: " + ", ".join(f"`{path}`" for path in order[2:8])]
        )
    required = [
        item.get("description") or ""
        for item in (plan or {}).get("required_evidence") or []
    ]
    if required:
        parts.extend(["", "Evidence this question requires: " + "; ".join(required[:6])])
    parts.extend([
        "",
        "_No chat model responded; this answer is assembled from indexed source, "
        "not generated._",
    ])
    return "\n".join(parts)


# ──────────────────────────────── nodes ───────────────────────────────────


def _file_paths(repo_id: str) -> list[str]:
    return [
        file["file_path"] for file in db.list_files(repo_id)
        if file.get("file_path")
    ]


def _extra_queries(
    question: str,
    map_hints: list[dict[str, Any]],
) -> list[str]:
    """Ask the model for extra searches only when structure found no anchors."""
    hint_lines = []
    for item in map_hints[:8]:
        symbols = ", ".join(symbol["qualified_name"] for symbol in item["symbols"])
        routes = ", ".join(
            f"{route['method']} {route['path']}" for route in item["endpoints"]
        )
        hint_lines.append(f"- {item['file_path']}: symbols={symbols}; routes={routes}")
    hints = "\n".join(hint_lines) or "(no parsed code map entries match yet)"
    prompt = (
        "You are planning source-code searches, not answering the developer.\n"
        f"Question: {question}\n\n"
        f"Relevant indexed code map (observed paths/symbols only):\n{hints}\n\n"
        "Produce up to three distinct searches, one per line: the direct concept or "
        "symbol, its callers/callees or imports, and the relevant route/database/"
        "model layer when the question asks for a flow. Do not invent file paths. "
        "Return only the search lines."
    )
    out = _llm(prompt)
    if not out:
        return []
    suggestions = [
        re.sub(r"^\d+[.)]\s*", "", line.strip(" -•\t"))
        for line in out.splitlines()
        if line.strip()
    ]
    return [line for line in suggestions if line and line != question][:3]


def plan_node(state: AgentState) -> AgentState:
    """Build one structured plan the rest of the graph reads.

    The plan resolves what the question names to real index entries (files,
    folders, symbols with exact line spans), records the relationships the
    answer needs, and lists the evidence that would prove it. Everything after
    this node consumes the plan instead of re-parsing the question.
    """
    question = state["question"]
    repo_id = state.get("repo_id")
    code_map = db.codebase_map(repo_id) if repo_id else []
    # run_agent already loaded the paths for intent detection; reuse them so a
    # question does not cost two identical repository_files round trips.
    file_paths = state.get("file_paths")
    if file_paths is None:
        file_paths = _file_paths(repo_id) if repo_id else []
    question_plan = analyze_question(question, file_paths, code_map)
    map_hints = _rank_code_map(question, code_map)

    search_queries = list(question_plan["search_queries"])
    # Only open-ended questions benefit from model-written extra searches; the
    # structural types already know exactly which files and symbols to read.
    if (
        question_plan["question_type"] in {"concept", "relationship", "flow"}
        and not question_plan["anchored"]
        and not question_plan["requested_symbols"]
    ):
        search_queries.extend(_extra_queries(question, map_hints))
    search_queries = list(dict.fromkeys(q for q in search_queries if q)) or [question]

    db.save_checkpoint(state.get("run_id"), "plan", {
        "question": question,
        "question_type": question_plan["question_type"],
        "requested_files": question_plan["requested_files"],
        "requested_symbols": [
            symbol["qualified_name"] for symbol in question_plan["requested_symbols"]
        ],
        "relationships": question_plan["relationships"],
        "required_evidence": [
            item["description"] for item in question_plan["required_evidence"]
        ],
        "anchor_files": question_plan["anchor_files"],
        "search_queries": search_queries,
    })
    return {
        **state,
        "plan": search_queries,
        "question_plan": question_plan,
        "pending": search_queries[1:],
        "next_actions": [],
        "attempted_actions": [],
        "attempts": 0,
        "retrieved": [],
        "notes": [],
        "exhaustive": question_plan["exhaustive"],
        "folder_listing": question_plan["folder_listing"],
        "overview": question_plan["overview"],
        "file_content_request": question_plan["file_content"],
        "directory_file_listing": question_plan["directory_listing"],
        "requested_file_path": (
            question_plan["requested_files"][0]
            if question_plan["requested_files"]
            else (question_plan["file_references"][0] if question_plan["file_references"] else "")
        ),
        "requested_directory_path": question_plan["directory"] or "",
        "requested_directory_paths": question_plan.get("directories") or [],
        "listed_file_paths": question_plan["directory_files"],
        "code_map": code_map,
        "map_hints": map_hints,
        "map_paths": [entry["file_path"] for entry in map_hints[:3]],
    }


def _plan_symbol_spans(plan: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "file_path": symbol["file_path"],
            "start_line": symbol["start_line"],
            "end_line": symbol["end_line"],
            "symbol": symbol["qualified_name"],
            "required": True,
            "reason": f"definition of {symbol['qualified_name']}",
        }
        for symbol in plan.get("requested_symbols", [])
    ]


def _initial_retrieval(
    state: AgentState,
    plan: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str], str]:
    """First pass: exact plan anchors, exact symbol spans, then hybrid search."""
    repo_id = state["repo_id"]
    question = state["question"]
    question_type = plan.get("question_type")
    hits: list[dict[str, Any]] = []
    matching_paths: list[str] = []

    if question_type == "directory_listing":
        return [], list(plan.get("directory_files") or []), question

    anchor_files = list(plan.get("anchor_files") or [])
    if anchor_files:
        matching_paths = anchor_files
        whole_files = bool(plan.get("requested_files")) or question_type in {
            "file_content", "exhaustive",
        }
        if whole_files:
            anchor_hits = db.chunks_for_file_paths(repo_id, anchor_files)
        else:
            anchor_hits = db.first_chunks_for_file_paths(repo_id, anchor_files)
        hits.extend({**hit, "required": True} for hit in anchor_hits)

    spans = _plan_symbol_spans(plan)
    if spans:
        hits.extend(_span_hits(repo_id, spans))
        matching_paths.extend(
            path for path in dict.fromkeys(span["file_path"] for span in spans)
            if path not in matching_paths
        )

    if question_type == "file_content" and plan.get("file_references") and not anchor_files:
        # A named file that is not in the index: do not answer from unrelated
        # search hits, report that the file is missing instead.
        return [], [], question

    structural_only = bool(anchor_files) or question_type in {
        "file_content", "exhaustive", "overview", "folder_listing",
    }
    if not structural_only or not hits:
        # Search every planned query here, not only the question: stage queries
        # and model-written searches are what surface the route and persistence
        # code that a whole-question search ranks below the README.
        queries = [question]
        for query in state.get("plan") or []:
            if query and query not in queries:
                queries.append(query)
        top_k = EXHAUSTIVE_TOP_K if plan.get("exhaustive") else TOP_K
        for query in queries[:MAX_PLAN_SEARCHES]:
            embedding = indexer.embed_query(query)
            hits = _merge_hits(
                hits,
                db.similarity_search(
                    repo_id=repo_id,
                    embedding=embedding,
                    query_text=query,
                    top_k=top_k,
                ),
            )

    if not matching_paths and state.get("map_paths"):
        hits = _merge_hits(
            hits,
            db.chunks_for_file_paths(repo_id, state["map_paths"][:2]),
        )
    return hits, list(dict.fromkeys(matching_paths)), question


def _call_site_spans(
    code_map: list[dict[str, Any]],
    names: set[str],
    *,
    caller: Optional[str] = None,
    context_lines: int = 3,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Spans around call sites of ``names`` (or of one caller's own calls)."""
    spans: list[dict[str, Any]] = []
    for edge in _call_edges(code_map):
        if caller is not None:
            if _normalized(edge["caller"].rsplit(".", 1)[-1]) != caller:
                continue
        elif _normalized(edge["callee_name"]) not in names:
            continue
        if not edge["line"]:
            continue
        spans.append(
            {
                "file_path": edge["file_path"],
                "start_line": max(1, edge["line"] - context_lines),
                "end_line": edge["line"] + context_lines,
                "symbol": (
                    f"{edge['callee']} called by {edge['caller']}"
                    if caller is None
                    else f"{edge['caller']} calls {edge['callee']}"
                ),
                "reason": "call site",
            }
        )
        if len(spans) >= limit:
            break
    return spans


def _definition_spans(records: list[dict[str, Any]], reason: str) -> list[dict[str, Any]]:
    return [
        {
            "file_path": record["file_path"],
            "start_line": record["start_line"],
            "end_line": record["end_line"],
            "symbol": record["qualified_name"],
            "required": True,
            "reason": reason,
        }
        for record in records
    ]


def _execute_action(
    state: AgentState,
    plan: dict[str, Any],
    action: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str], str]:
    """Run one structured retrieval action produced by reflect_node."""
    repo_id = state["repo_id"]
    code_map = state.get("code_map") or []
    kind = str(action.get("action") or "search")
    target = str(action.get("target") or "").strip()
    note = f"{kind}: {target}"
    if not target and kind != "search":
        return [], [], note

    if kind == "find_file":
        path = _resolve_repo_path(target, _file_paths(repo_id))
        if not path:
            return [], [], note + " (not found)"
        return (
            [{**hit, "required": True} for hit in db.chunks_for_file_paths(repo_id, [path])],
            [path],
            note,
        )

    if kind == "find_symbol":
        records = _find_symbol_records(target, code_map, action.get("file_path"))
        if not records:
            embedding = indexer.embed_query(target)
            return (
                db.similarity_search(repo_id, embedding, target, TOP_K),
                [],
                note + " (searched instead)",
            )
        spans = _definition_spans(records, f"definition of {target}")
        names = {_normalized(record["name"]) for record in records}
        spans.extend(_call_site_spans(code_map, names))
        hits = _span_hits(repo_id, spans)
        return hits, list(dict.fromkeys(record["file_path"] for record in records)), note

    if kind == "find_caller":
        records = _find_symbol_records(target, code_map)
        names = {_normalized(target.rsplit(".", 1)[-1])}
        names |= {_normalized(record["name"]) for record in records}
        spans = _call_site_spans(code_map, names)
        if not spans:
            embedding = indexer.embed_query(f"{target} caller invocation")
            return db.similarity_search(repo_id, embedding, target, TOP_K), [], note
        hits = _span_hits(repo_id, spans)
        matching = list(dict.fromkeys(span["file_path"] for span in spans))
        caller_names = {
            _normalized(span["symbol"].split(" called by ")[-1])
            for span in spans
            if " called by " in span["symbol"]
        }
        caller_records = [
            record for record in _symbol_records(code_map)
            if _normalized(record["name"]) in caller_names
        ]
        hits.extend(_span_hits(repo_id, _definition_spans(caller_records, "caller definition")))
        return hits, matching, note

    if kind == "find_callee":
        records = _find_symbol_records(target, code_map)
        names = {_normalized(record["name"]) for record in records} or {
            _normalized(target.rsplit(".", 1)[-1])
        }
        spans: list[dict[str, Any]] = []
        for name in names:
            spans.extend(_call_site_spans(code_map, set(), caller=name))
        callee_names = {
            _normalized(edge["callee_name"])
            for edge in _call_edges(code_map)
            if _normalized(edge["caller"].rsplit(".", 1)[-1]) in names
        }
        callee_records = [
            record for record in _symbol_records(code_map)
            if _normalized(record["name"]) in callee_names
        ]
        spans.extend(_definition_spans(callee_records, "callee definition"))
        if not spans:
            return [], [], note + " (no calls found)"
        hits = _span_hits(repo_id, spans)
        return hits, list(dict.fromkeys(span["file_path"] for span in spans)), note

    if kind == "find_import":
        path = _resolve_repo_path(target, _file_paths(repo_id))
        source_entry = next(
            (entry for entry in code_map if entry.get("file_path") == path), None
        )
        if source_entry is None:
            return [], [], note + " (not found)"
        known_paths = {entry.get("file_path") for entry in code_map if entry.get("file_path")}
        imported: list[str] = []
        for entry in (source_entry.get("structure") or {}).get("imports") or []:
            resolved = _resolve_local_import(
                path or "", str(entry.get("module") or ""), known_paths
            )
            if resolved and resolved not in imported:
                imported.append(resolved)
        if not imported:
            return [], [], note + " (no local imports)"
        hits = [
            {**hit, "required": True}
            for hit in db.first_chunks_for_file_paths(repo_id, imported[:MAX_EXPANSION_FILES])
        ]
        return hits, imported[:MAX_EXPANSION_FILES], note

    if kind == "find_route":
        spans: list[dict[str, Any]] = []
        wanted = _normalized(target)
        for entry in code_map:
            for endpoint in (entry.get("structure") or {}).get("endpoints") or []:
                haystack = _normalized(
                    f"{endpoint.get('path', '')} {endpoint.get('handler', '')} "
                    f"{endpoint.get('method', '')}"
                )
                if not wanted or wanted in haystack or any(
                    word in haystack for word in wanted.split() if len(word) > 3
                ):
                    handler = str(endpoint.get("handler") or "")
                    records = _find_symbol_records(handler, code_map, entry.get("file_path")) if handler else []
                    spans.extend(
                        _definition_spans(records, f"route {endpoint.get('method')} {endpoint.get('path')}")
                    )
        if not spans:
            embedding = indexer.embed_query(f"{target} route handler endpoint")
            return db.similarity_search(repo_id, embedding, target, TOP_K), [], note
        hits = _span_hits(repo_id, spans)
        return hits, list(dict.fromkeys(span["file_path"] for span in spans)), note

    embedding = indexer.embed_query(target)
    return db.similarity_search(repo_id, embedding, target, TOP_K), [], note


def retrieve_node(state: AgentState) -> AgentState:
    """Hybrid retrieval + RRF for the plan: exact spans first, then search.

    The first pass runs the plan's searches. Everything reflect asks for
    afterwards (targeted lookups, extra queries) is executed by ``expand_node``.
    """
    plan = state.get("question_plan") or {}
    if not plan:
        # Nodes stay usable when invoked directly (tests, replay of old runs).
        plan = analyze_question(
            state["question"],
            _file_paths(state["repo_id"]),
            state.get("code_map") or [],
        )
        state = {**state, "question_plan": plan}
    if not state.get("requested_file_path") and plan.get("requested_files"):
        state = {**state, "requested_file_path": plan["requested_files"][0]}
    matching_paths: list[str] = []
    hits, matching_paths, query = _initial_retrieval(state, plan)

    retrieved = _merge_hits(state.get("retrieved", []), hits)
    notes = list(state.get("notes", [])) + [f"Searched: {query}"]

    db.save_checkpoint(
        state.get("run_id"),
        "retrieve",
        {
            "query": query,
            "hits": len(hits),
            "matching_files": matching_paths,
            "total": len(retrieved),
        },
    )
    return {
        **state,
        "retrieved": retrieved,
        # The first pass already ran every planned query, so reflect only has
        # to judge the evidence instead of re-running the same searches.
        "pending": [],
        "notes": notes,
        "attempts": state.get("attempts", 0) + 1,
    }


def rerank_node(state: AgentState) -> AgentState:
    stats: dict[str, Any] = {}
    hits = _rerank_hits(
        state["question"],
        state.get("retrieved", []),
        state.get("code_map", []),
        state.get("question_plan") or {},
        stats,
    )
    db.save_checkpoint(
        state.get("run_id"),
        "rerank",
        {
            "candidate_count": len(hits),
            "method": stats.get("method"),
            "scored": stats.get("scored"),
            "top_files": list(dict.fromkeys(
                hit.get("file_path") for hit in hits[:8] if hit.get("file_path")
            )),
        },
    )
    return {**state, "retrieved": hits, "rerank_method": str(stats.get("method"))}


def _span_is_covered(hit: dict[str, Any], symbol: dict[str, Any]) -> bool:
    if (hit.get("file_path") or "") != symbol.get("file_path"):
        return False
    start = int(hit.get("line_number") or 1)
    end = start + len(str(hit.get("content") or "").splitlines()) - 1
    symbol_start = int(symbol["start_line"])
    symbol_end = int(symbol["end_line"])
    # A symbol counts as retrieved once its definition is present up to at least
    # halfway: an indexed chunk boundary must not trigger endless re-retrieval.
    needed_end = min(
        symbol_end, symbol_start + max(1, (symbol_end - symbol_start) // 2)
    )
    return start <= symbol_start and end >= needed_end


def _route_files_for(
    words: set[str],
    code_map: list[dict[str, Any]],
) -> set[str]:
    """Files whose declared endpoints mention any of ``words``."""
    files: set[str] = set()
    for entry in code_map:
        for endpoint in (entry.get("structure") or {}).get("endpoints") or []:
            haystack = _normalized(
                f"{endpoint.get('path', '')} {endpoint.get('handler', '')}"
            )
            if any(word in haystack for word in words):
                files.add(entry.get("file_path") or "")
    files.discard("")
    return files


def _evidence_gaps(
    plan: dict[str, Any],
    hits: list[dict[str, Any]],
    code_map: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Deterministic check: is the evidence the plan asked for actually here?"""
    gaps: list[dict[str, Any]] = []
    retrieved_paths = {hit.get("file_path") for hit in hits}

    for path in plan.get("requested_files") or []:
        if path not in retrieved_paths:
            gaps.append(
                {
                    "kind": "file",
                    "target": path,
                    "reason": f"the contents of {path} have not been retrieved",
                }
            )

    for symbol in plan.get("requested_symbols") or []:
        if not any(_span_is_covered(hit, symbol) for hit in hits):
            gaps.append(
                {
                    "kind": "symbol",
                    "target": symbol["qualified_name"],
                    "file_path": symbol["file_path"],
                    "reason": (
                        f"the definition of {symbol['qualified_name']} "
                        f"({symbol['file_path']}:{symbol['start_line']}-{symbol['end_line']}) "
                        "has not been retrieved"
                    ),
                }
            )

    relationships = plan.get("relationships") or []
    targets = {
        _normalized(symbol["name"]) for symbol in plan.get("requested_symbols") or []
    } | {_normalized(name) for name in plan.get("identifiers") or []}
    targets.discard("")
    edges = _call_edges(code_map) if targets else []
    subject = next(
        (symbol["qualified_name"] for symbol in plan.get("requested_symbols") or []),
        plan.get("identifiers", ["the implementation"])[0]
        if plan.get("identifiers")
        else "the implementation",
    )
    if "callers" in relationships:
        caller_files = {
            edge["file_path"] for edge in edges
            if _normalized(edge["callee_name"]) in targets
        }
        if caller_files and not (caller_files & retrieved_paths):
            gaps.append(
                {
                    "kind": "caller",
                    "target": subject,
                    "reason": f"no call site of {subject} has been retrieved",
                }
            )
    if "callees" in relationships:
        callee_names = {
            _normalized(edge["callee_name"]) for edge in edges
            if _normalized(edge["caller"].rsplit(".", 1)[-1]) in targets
        }
        callee_files = {
            record["file_path"] for record in _symbol_records(code_map)
            if _normalized(record["name"]) in callee_names
        }
        if callee_files and not (callee_files & retrieved_paths):
            gaps.append(
                {
                    "kind": "callee",
                    "target": subject,
                    "reason": f"code called by {subject} has not been retrieved",
                }
            )
    if plan.get("question_type") == "flow":
        # A flow answer needs the handler that starts each stage. The route
        # table already names it, so ask for it instead of hoping a vector
        # search ranks backend code above the README.
        for stage in plan.get("flow_stages") or []:
            words = {word for word in _normalized(stage).split() if len(word) > 3}
            files = _route_files_for(words, code_map) if words else set()
            if files and not (files & retrieved_paths):
                gaps.append(
                    {
                        "kind": "route",
                        "target": stage,
                        "reason": f"the handler for {stage} has not been retrieved",
                    }
                )
    if "imports" in relationships:
        known_paths = {entry.get("file_path") for entry in code_map if entry.get("file_path")}
        imported: set[str] = set()
        for entry in code_map:
            if entry.get("file_path") not in set(plan.get("priority_files") or []):
                continue
            for import_entry in (entry.get("structure") or {}).get("imports") or []:
                resolved = _resolve_local_import(
                    entry.get("file_path") or "",
                    str(import_entry.get("module") or ""),
                    known_paths,
                )
                if resolved:
                    imported.add(resolved)
        if imported and not (imported & retrieved_paths):
            gaps.append(
                {
                    "kind": "import",
                    "target": subject,
                    "reason": f"local dependencies of {subject} have not been retrieved",
                }
            )
    return gaps


_ACTION_FOR_GAP = {
    "file": "find_file",
    "symbol": "find_symbol",
    "caller": "find_caller",
    "callee": "find_callee",
    "import": "find_import",
    "route": "find_route",
}


def _action_key(item: dict[str, Any]) -> str:
    kind = str(item.get("kind") or item.get("action") or "search").lower()
    action = _ACTION_FOR_GAP.get(kind, kind if kind in _ACTION_FOR_GAP.values() else "search")
    return f"{action}:{str(item.get('target') or '').strip()}"


def _actions_from_missing(
    missing: list[dict[str, Any]],
    *,
    limit: int = 3,
    attempted: Optional[set[str]] = None,
) -> list[dict[str, Any]]:
    """Turn missing-evidence entries into retrieve actions, skipping dead ends."""
    attempted = attempted or set()
    actions: list[dict[str, Any]] = []
    keys: set[str] = set()
    for item in missing:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "").strip().lower()
        target = str(item.get("target") or "").strip()
        if not target:
            continue
        key = _action_key({**item, "kind": kind})
        if key in attempted or key in keys:
            continue
        keys.add(key)
        actions.append(
            {
                "action": _ACTION_FOR_GAP.get(kind, "search"),
                "target": target,
                "reason": str(item.get("reason") or ""),
                "file_path": item.get("file_path"),
            }
        )
        if len(actions) >= limit:
            break
    return actions


def _evidence_status_review(state: AgentState) -> Optional[dict[str, Any]]:
    """Ask the model for structured missing-evidence actions (or ``None``)."""
    retrieved = state.get("retrieved", [])
    plan = state.get("question_plan") or {}
    excerpts = "\n\n".join(
        f"{hit.get('file_path')}:{hit.get('line_number')}\n{str(hit.get('content') or '')[:600]}"
        for hit in retrieved[:12]
    ) or "(nothing retrieved)"
    map_summary = "\n".join(
        f"- {item['file_path']}: "
        f"{', '.join(symbol['qualified_name'] for symbol in item['symbols'][:8])}"
        for item in state.get("map_hints", [])[:8]
    ) or "(no matching code structure)"
    requirements = "\n".join(
        f"- {item['description']}" for item in plan.get("required_evidence") or []
    ) or "- none recorded"
    prompt = (
        "Assess whether the retrieved source proves enough to answer the question. "
        "For request-flow questions, check for the actual caller, route, business logic, "
        "and persistence code rather than inferring missing steps. Only report a gap "
        "for evidence that is genuinely required and genuinely absent.\n"
        f"Question: {state['question']}\n\n"
        f"Question plan: type={plan.get('question_type')}; "
        f"symbols={[s['qualified_name'] for s in plan.get('requested_symbols') or []]}; "
        f"files={plan.get('requested_files')}\n"
        f"Evidence the plan requires:\n{requirements}\n\n"
        f"Relevant code map:\n{map_summary}\n\n"
        f"Retrieved source:\n{excerpts}\n\n"
        'Return only JSON: {"evidence_status": "sufficient"|"insufficient", '
        '"missing_evidence": [{"kind": "symbol|file|caller|callee|import|route|'
        'implementation|concept", "target": "exact symbol, file path, route or concept", '
        '"reason": "why it is needed"}]}. Use an empty list when sufficient.'
    )
    raw_review = _llm(prompt)
    return _parse_json_object(raw_review or "")


def reflect_node(state: AgentState) -> AgentState:
    """Check evidence completeness and emit structured retrieval actions."""
    retrieved = state.get("retrieved", [])
    plan = state.get("question_plan") or {}
    if (
        state.get("exhaustive")
        or state.get("directory_file_listing")
        or state.get("file_content_request")
        or state.get("folder_listing")
        or state.get("overview")
    ):
        db.save_checkpoint(
            state.get("run_id"), "reflect", {"enough": True, "chunks": len(retrieved)}
        )
        return {
            **state,
            "enough": True,
            "evidence_sufficient": True,
            "next_actions": [],
        }

    if state.get("attempts", 0) >= MAX_ATTEMPTS:
        gaps = _evidence_gaps(plan, retrieved, state.get("code_map") or [])
        return {
            **state,
            "enough": True,
            "next_actions": [],
            "evidence_sufficient": False,
            "evidence_gaps": gaps,
            "missing_evidence": [gap["reason"] for gap in gaps]
            or state.get("missing_evidence", [])
            or ["The search limit was reached before evidence sufficiency was confirmed."],
        }

    attempted = set(state.get("attempted_actions") or [])
    gaps = _evidence_gaps(plan, retrieved, state.get("code_map") or [])
    fresh = [gap for gap in gaps if _action_key(gap) not in attempted]
    if fresh:
        actions = _actions_from_missing(fresh, attempted=attempted)
        if actions:
            db.save_checkpoint(
                state.get("run_id"),
                "reflect",
                {
                    "enough": False,
                    "next_actions": actions,
                    "chunks": len(retrieved),
                    "missing_evidence": [gap["reason"] for gap in gaps],
                },
            )
            return {
                **state,
                "enough": False,
                "next_actions": actions,
                "evidence_sufficient": False,
                "evidence_gaps": gaps,
                "missing_evidence": [gap["reason"] for gap in gaps],
            }
    elif gaps:
        # Every structured action for these gaps already ran and the evidence is
        # still absent: stop searching and tell the answer stage what is missing.
        db.save_checkpoint(
            state.get("run_id"),
            "reflect",
            {
                "enough": True,
                "chunks": len(retrieved),
                "missing_evidence": [gap["reason"] for gap in gaps],
            },
        )
        return {
            **state,
            "enough": True,
            "next_actions": [],
            "evidence_sufficient": False,
            "evidence_gaps": gaps,
            "missing_evidence": [gap["reason"] for gap in gaps],
        }

    if state.get("pending") and len(retrieved) < max(1, TOP_K // 2):
        # Thin evidence and planned searches left: run them before asking the model.
        return {**state, "enough": False, "evidence_sufficient": False}

    if state.get("evidence_reviews", 0) >= MAX_EVIDENCE_REVIEWS:
        # The model has judged this evidence once already. Another round costs a
        # scarce free-tier call without adding any deterministic structure.
        gaps = _evidence_gaps(plan, retrieved, state.get("code_map") or [])
        db.save_checkpoint(
            state.get("run_id"),
            "reflect",
            {
                "enough": True,
                "review_limited": True,
                "chunks": len(retrieved),
                "missing_evidence": [gap["reason"] for gap in gaps],
            },
        )
        return {
            **state,
            "enough": True,
            "next_actions": [],
            "evidence_sufficient": not gaps,
            "evidence_gaps": gaps,
            "missing_evidence": [gap["reason"] for gap in gaps],
        }

    review = _evidence_status_review(state)
    if review is None:
        # The reviewer model is unavailable (quota, outage, unusable reply).
        # Keep the retrieved evidence instead of looping searches we cannot judge.
        gaps = _evidence_gaps(plan, retrieved, state.get("code_map") or [])
        db.save_checkpoint(
            state.get("run_id"),
            "reflect",
            {
                "enough": True,
                "review_unavailable": True,
                "chunks": len(retrieved),
                "missing_evidence": [gap["reason"] for gap in gaps],
            },
        )
        return {
            **state,
            "enough": True,
            "next_actions": [],
            "evidence_sufficient": not gaps,
            "evidence_gaps": gaps,
            "missing_evidence": [gap["reason"] for gap in gaps],
        }

    status = str(review.get("evidence_status") or "").strip().lower()
    missing = [item for item in (review.get("missing_evidence") or []) if isinstance(item, dict)]
    sufficient = status == "sufficient" or (status not in {"insufficient"} and not missing)
    actions = [] if sufficient else _actions_from_missing(missing, attempted=attempted)
    if not sufficient and not actions:
        fallback = {
            "action": "search",
            "target": f"{state['question']} implementation callers imports",
            "reason": "the reviewer could not confirm the evidence is sufficient",
        }
        if _action_key(fallback) in attempted:
            # Already searched for this and it did not help: report the gap
            # instead of looping, and keep the caveat visible to the answer.
            db.save_checkpoint(
                state.get("run_id"),
                "reflect",
                {
                    "enough": True,
                    "chunks": len(retrieved),
                    "missing_evidence": [
                        str(item.get("reason") or item.get("target") or "")
                        for item in missing
                    ],
                },
            )
            return {
                **state,
                "enough": True,
                "next_actions": [],
                "evidence_sufficient": False,
                "missing_evidence": [
                    str(item.get("reason") or item.get("target") or "")
                    for item in missing
                ] or state.get("missing_evidence", []),
                "evidence_gaps": missing,
            }
        actions = [fallback]

    db.save_checkpoint(
        state.get("run_id"),
        "reflect",
        {
            "enough": sufficient,
            "status": status or "unknown",
            "next_actions": actions,
            "chunks": len(retrieved),
            "missing_evidence": [
                str(item.get("reason") or item.get("target") or "")
                for item in missing
            ],
        },
    )
    return {
        **state,
        "enough": sufficient,
        "next_actions": actions,
        "evidence_reviews": state.get("evidence_reviews", 0) + 1,
        "evidence_sufficient": sufficient,
        "missing_evidence": (
            [] if sufficient else [
                str(item.get("reason") or item.get("target") or "")
                for item in missing
            ]
        ),
        "evidence_gaps": [] if sufficient else missing,
    }


def _expansion_spans(
    plan: dict[str, Any],
    hits: list[dict[str, Any]],
    code_map: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Follow callers, callees and imports one hop from the current evidence.

    Only relationship-relevant symbols are pulled, so expansion adds the code
    that actually participates in the answer instead of whole unrelated files.
    """
    requested = plan.get("relationships") or []
    flow = plan.get("question_type") == "flow"
    seed_paths = list(dict.fromkeys(
        [
            *(hit.get("file_path") for hit in hits[:4] if hit.get("file_path")),
            *(plan.get("priority_files") or []),
        ]
    ))[:4]
    if not seed_paths:
        return []

    records = _symbol_records(code_map)
    seeds = {
        _normalized(record["name"])
        for record in records
        if record["file_path"] in seed_paths
    }
    seeds |= {
        _normalized(symbol["name"]) for symbol in plan.get("requested_symbols") or []
    }
    seeds.discard("")

    spans: list[dict[str, Any]] = []

    # Callers: files that invoke a seed symbol.
    if seeds and ("callers" in requested or flow):
        for edge in _call_edges(code_map):
            if _normalized(edge["callee_name"]) not in seeds or not edge["line"]:
                continue
            spans.append(
                {
                    "file_path": edge["file_path"],
                    "start_line": max(1, edge["line"] - 3),
                    "end_line": edge["line"] + 3,
                    "symbol": f"{edge['caller']} calls {edge['callee']}",
                    "reason": "caller of required evidence",
                }
            )

    # Callees: definitions of what the seed symbols call.
    if seeds and ("callees" in requested or flow):
        callee_names = {
            _normalized(edge["callee_name"])
            for edge in _call_edges(code_map)
            if edge["file_path"] in seed_paths
            or _normalized(edge["caller"].rsplit(".", 1)[-1]) in seeds
        }
        for record in records:
            if _normalized(record["name"]) in callee_names:
                spans.append(
                    {
                        "file_path": record["file_path"],
                        "start_line": record["start_line"],
                        "end_line": record["end_line"],
                        "symbol": f"callee {record['qualified_name']}",
                        "reason": "callee of required evidence",
                    }
                )

    # Imports: the modules the evidence depends on.
    known_paths = {entry.get("file_path") for entry in code_map if entry.get("file_path")}
    imported = []
    for entry in code_map:
        if entry.get("file_path") not in seed_paths:
            continue
        for import_entry in (entry.get("structure") or {}).get("imports") or []:
            resolved = _resolve_local_import(
                entry.get("file_path") or "",
                str(import_entry.get("module") or ""),
                known_paths,
            )
            if resolved and resolved not in imported:
                imported.append(resolved)
    for path in imported:
        top_level = [record for record in records if record["file_path"] == path][:2]
        for record in top_level:
            spans.append(
                {
                    "file_path": record["file_path"],
                    "start_line": record["start_line"],
                    "end_line": record["end_line"],
                    "symbol": f"dependency {record['qualified_name']}",
                    "reason": "imported dependency",
                }
            )

    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()
    for span in spans:
        key = (span["file_path"], span["start_line"], span["end_line"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(span)
        if len(deduped) >= MAX_EXPANSION_SPANS:
            break
    return deduped


def _targeted_lookup(
    state: AgentState,
    plan: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str], list[str], list[str]]:
    """Run reflect's actions: exact lookups first, then the planned extra queries."""
    repo_id = state["repo_id"]
    actions = list(state.get("next_actions") or [])
    pending = list(state.get("pending") or [])
    attempted = list(state.get("attempted_actions") or [])
    notes: list[str] = []
    hits: list[dict[str, Any]] = []

    for action in actions:
        action_hits, _paths, note = _execute_action(state, plan, action)
        hits.extend(action_hits)
        attempted.append(_action_key(action))
        notes.append(f"Lookup: {note}")

    if not actions and pending:
        # A named lookup outranks a generic extra query, so the planned search
        # only runs once reflect has nothing exact left to ask for.
        query = pending.pop(0)
        embedding = indexer.embed_query(query)
        hits.extend(
            db.similarity_search(
                repo_id=repo_id,
                embedding=embedding,
                query_text=query,
                top_k=EXHAUSTIVE_TOP_K if plan.get("exhaustive") else TOP_K,
            )
        )
        notes.append(f"Searched: {query}")
    return hits, notes, attempted, pending


def expand_node(state: AgentState) -> AgentState:
    """Expand + targeted lookup, then hand the new evidence to rerank again."""
    plan = state.get("question_plan") or {}
    code_map = state.get("code_map") or []
    lookup_hits, lookup_notes, attempted, pending = _targeted_lookup(state, plan)
    spans = _expansion_spans(plan, state.get("retrieved", []), code_map)
    expansion_hits = _span_hits(state["repo_id"], spans)
    if not expansion_hits:
        # No usable structure: fall back to files linked by imports/calls.
        paths = _related_source_paths(state.get("retrieved", []), code_map)
        expansion_hits = db.chunks_for_file_paths(state["repo_id"], paths)
    retrieved = _merge_hits(
        state.get("retrieved", []), [*lookup_hits, *expansion_hits]
    )
    db.save_checkpoint(
        state.get("run_id"),
        "expand",
        {
            "lookups": [note for note in lookup_notes if note.startswith("Lookup")],
            "searches": [note for note in lookup_notes if note.startswith("Searched")],
            "source_files": list(dict.fromkeys(
                span["file_path"] for span in spans
            )),
            "expanded_spans": len(expansion_hits),
            "total_chunks": len(retrieved),
        },
    )
    return {
        **state,
        "retrieved": retrieved,
        "notes": list(state.get("notes") or []) + lookup_notes,
        "attempted_actions": attempted,
        "pending": pending,
        "next_actions": [],
        "attempts": state.get("attempts", 0) + 1,
    }


def assemble_node(state: AgentState) -> AgentState:
    """Evidence assembly: the single numbered block answer and verify both use."""
    context, context_hits = _format_evidence(state.get("retrieved", []))
    db.save_checkpoint(
        state.get("run_id"),
        "assemble",
        {
            "runs": len(context_hits),
            "chars": len(context),
            "files": list(dict.fromkeys(
                hit.get("file_path") for hit in context_hits if hit.get("file_path")
            )),
        },
    )
    return {**state, "evidence_text": context, "context_hits": context_hits}


def answer_node(state: AgentState) -> AgentState:
    if state.get("directory_file_listing"):
        paths = state.get("listed_file_paths", [])
        directories = [
            name for name in (state.get("requested_directory_paths") or [])
            if name
        ] or [value for value in [state.get("requested_directory_path")] if value]
        if not directories:
            answer = (
                "I could not identify that folder in the indexed repository. "
                "Check the folder name or re-index the repository."
            )
        elif paths:
            blocks: list[str] = []
            for directory in directories:
                prefix = directory.rstrip("/") + "/"
                under = [path for path in paths if path.startswith(prefix)]
                if not under:
                    continue
                blocks.append(
                    f"Indexed files under `{prefix}` ({len(under)}):\n\n"
                    + "\n".join(f"- `{path}`" for path in under)
                )
            missing = [
                directory for directory in directories
                if not any(path.startswith(directory.rstrip("/") + "/") for path in paths)
            ]
            if missing:
                blocks.append(
                    "No indexed files were found under "
                    + ", ".join(f"`{directory}/`" for directory in missing)
                    + "."
                )
            answer = "\n\n".join(blocks)
        else:
            answer = (
                "No indexed files were found under "
                + ", ".join(f"`{directory}/`" for directory in directories)
                + "."
            )
        db.save_checkpoint(state.get("run_id"), "answer", {"answer": answer})
        return {
            **state,
            "answer": answer,
            "tokens": _tokens(answer),
            "answer_needs_verification": False,
        }

    retrieved = state.get("retrieved", [])
    if not retrieved:
        requested_path = state.get("requested_file_path")
        if requested_path:
            answer = (
                f"I could not find indexed source content for `{requested_path}`. "
                "Check the file name and re-index the repository if needed."
            )
        elif state.get("file_content_request") and state.get("requested_file_path"):
            answer = (
                f"I could not find indexed source content for "
                f"`{state['requested_file_path']}`. Check the file name and re-index "
                "the repository if needed."
            )
        elif state.get("missing_evidence"):
            answer = (
                "I could not retrieve the source needed to answer this question. "
                "The index does not contain:\n\n"
                + "\n".join(f"- {gap}" for gap in state["missing_evidence"])
                + "\n\nRe-index the repository or ask about a file that is indexed."
            )
        else:
            answer = (
                "I could not find relevant code in this repository index. "
                "Make sure the repository has been indexed, then try a more specific question."
            )
        db.save_checkpoint(state.get("run_id"), "answer", {"answer": answer})
        return {
            **state,
            "answer": answer,
            "tokens": _tokens(answer),
            "answer_needs_verification": False,
        }

    if state.get("file_content_request"):
        counts: dict[str, int] = {}
        first_seen: dict[str, int] = {}
        for position, hit in enumerate(retrieved):
            path = hit.get("file_path")
            if path:
                counts[path] = counts.get(path, 0) + 1
                first_seen.setdefault(path, position)
        if not counts:
            answer = (
                "I found relevant code, but could not identify its file path. "
                "Ask again with the file name or path."
            )
            db.save_checkpoint(state.get("run_id"), "answer", {"answer": answer})
            return {
                **state,
                "answer": answer,
                "tokens": _tokens(answer),
                "answer_needs_verification": False,
            }
        code_paths = [
            candidate for candidate in counts
            if indexer.language_for(candidate) not in (None, "markdown")
        ]
        if code_paths:
            counts = {candidate: counts[candidate] for candidate in code_paths}
        path = min(counts, key=lambda candidate: (-counts[candidate], first_seen[candidate]))
        file_chunks = db.chunks_for_file_paths(state["repo_id"], [path])
        if file_chunks:
            answer = _format_indexed_file(path, file_chunks)
            retrieved = file_chunks
        else:
            answer = f"I found `{path}` in search results, but it has no indexed source content."
        db.save_checkpoint(state.get("run_id"), "answer", {"answer": answer})
        return {
            **state,
            "retrieved": retrieved,
            "answer": answer,
            "tokens": _tokens(answer),
            "answer_needs_verification": False,
        }

    if "evidence_text" in state:
        # assemble_node already merged and numbered exactly what verify will see.
        context = state.get("evidence_text") or ""
        context_hits = state.get("context_hits") or []
    else:
        # Direct node calls (tests, replay) assemble the evidence here.
        context, context_hits = _format_evidence(retrieved)
    map_summary = "\n".join(
        f"- {item['file_path']}: "
        f"{', '.join(symbol['qualified_name'] for symbol in item['symbols'][:8])}"
        for item in state.get("map_hints", [])[:8]
    )
    plan = state.get("question_plan") or {}
    plan_lines: list[str] = []
    if plan.get("question_type"):
        plan_lines.append(f"detected question type: {plan['question_type']}")
    if plan.get("requested_files"):
        plan_lines.append(
            "requested files: " + ", ".join(plan["requested_files"])
        )
    if plan.get("requested_symbols"):
        plan_lines.append(
            "requested symbols: "
            + ", ".join(
                f"{symbol['qualified_name']} "
                f"({symbol['file_path']}:{symbol['start_line']}-{symbol['end_line']})"
                for symbol in plan["requested_symbols"]
            )
        )
    if plan.get("relationships"):
        plan_lines.append("relationships: " + ", ".join(plan["relationships"]))
    required = [
        item["description"] for item in plan.get("required_evidence") or []
    ]
    plan_block = ""
    if plan_lines or required:
        plan_block = "Question plan:\n" + "\n".join(
            f"- {line}" for line in plan_lines
        )
        if required:
            plan_block += "\nEvidence this answer must cover:\n" + "\n".join(
                f"- {line}" for line in required
            )
        plan_block += "\n\n"

    prompt_prefix = (
        "You are an evidence-bound software repository assistant. Answer only from "
        "the numbered source lines below. The code map is discovery metadata, not "
        "proof. Never invent files, frameworks, functions, routes, database queries, "
        "or behavior. If evidence is missing, say exactly what could not be verified. "
        "Cite every factual paragraph or bullet with one or more exact citations in "
        "the form [path/to/file.ext:LINE] or [path/to/file.ext:START-END], where the "
        "path and line numbers appear in the supplied source. Do not cite a line "
        "outside the supplied excerpts.\n\n"
    )
    if state.get("folder_listing"):
        prompt_prefix += (
            "This is a repository folder-listing request. List every top-level folder "
            "represented in the supplied source paths. Explain each purpose only when "
            "supported by its source excerpt; otherwise say the purpose is unclear.\n\n"
        )
    elif state.get("exhaustive"):
        prompt_prefix += (
            "This is an exhaustive listing request. Include every matching task or file "
            "found in the supplied repository context; do not stop after a few examples. "
            "Mention clearly if the indexed context does not contain a complete list.\n\n"
        )
    elif state.get("overview"):
        prompt_prefix += (
            "This is a repository-overview request. Summarize the repository's purpose, "
            "major subjects or components, and notable technologies based on the provided "
            "documentation. Do not mix in unrelated examples or claim facts not supported "
            "by the source excerpts.\n\n"
        )
    prompt_prefix += (
        "Answer the question the plan describes, not a neighbouring topic. Prefer the "
        "exact symbol definitions and required files when they are supplied; when the "
        "evidence does not contain a definition or step the question asks about, say "
        "plainly that it is not in the retrieved source instead of inferring it.\n\n"
    )
    if state.get("evidence_sufficient") is False:
        prompt_prefix += (
            "The evidence review could not confirm enough evidence to answer fully. Give "
            "only the conclusions directly supported below, then state exactly what is "
            "missing, using this list: "
            + "; ".join(state.get("missing_evidence", []))
            + ".\n\n"
        )
    prompt = (
        prompt_prefix
        + plan_block
        + f"Question: {state['question']}\n\n"
        + f"Code map hints (not claim evidence):\n{map_summary}\n\n"
        + f"Numbered source evidence:\n{context}\n\n"
        + "Answer concisely. Use short paragraphs or bullets and include an exact "
        "citation for every technical claim."
    )
    text = _llm(prompt)
    if not text:
        text = _source_answer(
            state["question"], context_hits, state.get("code_map"), plan
        )
        needs_verification = False
    else:
        needs_verification = True

    db.save_checkpoint(state.get("run_id"), "answer", {"answer": text})
    return {
        **state,
        "retrieved": retrieved,
        "context_hits": context_hits,
        "answer": text,
        "tokens": _tokens(text),
        "answer_needs_verification": needs_verification,
    }


def verify_node(state: AgentState) -> AgentState:
    answer = state.get("answer", "")
    hits = state.get("context_hits", [])
    if not state.get("answer_needs_verification"):
        return state

    evidence, _included = _format_evidence(hits)
    plan = state.get("question_plan") or {}
    required = [
        item["description"] for item in plan.get("required_evidence") or []
    ]
    prompt = (
        "Verify the draft answer against the numbered source evidence. Check each "
        "technical claim, file path, function, endpoint, database statement, and "
        "citation. Remove or qualify anything not directly supported. First decide "
        "whether the evidence is sufficient for the question; if it is not, keep only "
        "the supported parts and name what is missing. Citations must "
        "be [path:line] or [path:start-end] and refer to numbered source lines. "
        "Return only JSON "
        'with keys "supported" (boolean), "evidence_sufficient" (boolean), '
        '"answer" (the corrected concise answer), "missing_evidence" (array of strings), '
        '"unsupported_claims" (array of strings).\n\n'
        f"Question: {state['question']}\n\n"
        + ("Evidence the question requires:\n" + "\n".join(f"- {line}" for line in required) + "\n\n" if required else "")
        + f"Draft:\n{answer}\n\n"
        f"Source evidence:\n{evidence}"
    )
    raw_review = _llm(prompt)
    review = _parse_json_object(raw_review or "")
    unsupported: list[str] = []
    if review is None:
        # The verifier model is unavailable. Fall back to the deterministic
        # citation check so an answer that already cites supplied lines is not
        # discarded just because the provider failed.
        if _answer_citations_valid(answer, hits):
            verified_status = True
        else:
            answer = _source_answer(
                state.get("question", ""),
                hits,
                state.get("code_map"),
                plan,
            )
            verified_status = False
        unsupported = [] if verified_status else ["Verification model was unavailable."]
    else:
        verified = review.get("answer")
        # ``supported`` describes the draft the reviewer was given; it is False
        # exactly when the reviewer removed unsupported claims, so the corrected
        # answer is what we show. Citations are still checked against the
        # supplied source lines, which is what rejects invented line numbers.
        if (
            isinstance(verified, str)
            and verified.strip()
            and _answer_citations_valid(verified, hits)
        ):
            answer = verified.strip()
            verified_status = True
        elif _answer_citations_valid(answer, hits):
            # The reviewer's rewrite was unusable, but the draft itself cites
            # supplied lines: keep the explanation instead of replacing it with
            # raw excerpts just because the rewrite failed.
            verified_status = True
        else:
            answer = _source_answer(
                state.get("question", ""),
                hits,
                state.get("code_map"),
                plan,
            )
            verified_status = False
        unsupported = review.get("unsupported_claims", [])

    db.save_checkpoint(
        state.get("run_id"),
        "verify",
        {
            "verified": verified_status,
            "evidence_sufficient": (
                review.get("evidence_sufficient") if review is not None else None
            ),
            "missing_evidence": review.get("missing_evidence", []) if review else [],
            "unsupported_claims": unsupported,
            "review_unavailable": review is None,
        },
    )
    return {
        **state,
        "answer": answer,
        "tokens": _tokens(answer),
        "answer_needs_verification": False,
    }


def _route_after_reflect(state: AgentState) -> str:
    """Expand + targeted lookup while evidence is missing, then assemble."""
    if not state.get("enough") and state.get("attempts", 0) < MAX_ATTEMPTS:
        return "expand"
    return "assemble"


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("plan", plan_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("rerank", rerank_node)
    graph.add_node("reflect", reflect_node)
    graph.add_node("expand", expand_node)
    graph.add_node("assemble", assemble_node)
    graph.add_node("answer", answer_node)
    graph.add_node("verify", verify_node)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "reflect")
    graph.add_conditional_edges(
        "reflect",
        _route_after_reflect,
        {"expand": "expand", "assemble": "assemble"},
    )
    graph.add_edge("expand", "rerank")
    graph.add_edge("assemble", "answer")
    graph.add_edge("answer", "verify")
    graph.add_edge("verify", END)

    return graph.compile()


_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_agent(repo_id: str, question: str, user_id: str) -> dict[str, Any]:
    """Detect the intent, then answer from the index or through the graph.

    Deterministic questions (indexed metadata, folder/file listings, complete
    file contents, file-path lookups) are executed directly against PostgreSQL
    and never call a model. Everything else runs the LangGraph RAG workflow.

    Returns the answer + sources and records the run in ``agent_runs`` with one
    checkpoint per executed step in ``agent_checkpoints``.
    """
    run_id = db.create_agent_run("codebase_rag", user_id, question)
    file_paths = _file_paths(repo_id)
    routing = intent_router.detect_intent(question, file_paths)

    db.save_checkpoint(run_id, "intent", {
        "question": question,
        "intent": routing["intent"],
        "route": routing["route"],
        "reason": routing["reason"],
        "file_path": routing.get("file_path"),
        "directories": routing.get("directories"),
        "path_matches": routing.get("path_matches"),
    })

    if not routing["requires_llm"]:
        try:
            direct = intent_router.answer_direct(routing, repo_id)
        except Exception as exc:
            db.finish_agent_run(
                run_id, status="failed", metadata={"intent": routing["intent"], "error": str(exc)}
            )
            raise
        db.save_checkpoint(run_id, "direct_retrieval", {
            "intent": direct["intent"],
            "sources": len(direct["sources"]),
        })
        db.save_checkpoint(run_id, "answer", {"answer": direct["answer"]})
        db.finish_agent_run(
            run_id,
            status="completed",
            retrieval_count=len(direct["sources"]),
            tokens_used=0,
            metadata={
                "intent": direct["intent"],
                "route": "direct_db",
                "llm_used": False,
            },
        )
        return {
            "run_id": run_id,
            "answer": direct["answer"],
            "plan": [],
            "sources": direct["sources"],
            "tokens": 0,
            "intent": direct["intent"],
        }

    initial: AgentState = {
        "question": question,
        "repo_id": repo_id,
        "run_id": run_id,
        "file_paths": file_paths,
        "retrieved": [],
        "notes": [],
        "attempts": 0,
    }

    try:
        final: AgentState = get_graph().invoke(initial, {"recursion_limit": 25})
    except Exception as exc:
        db.finish_agent_run(
            run_id,
            status="failed",
            metadata={"intent": routing["intent"], "error": str(exc)},
        )
        raise

    source_hits = final.get("context_hits") or final.get("retrieved", [])
    sources = [
        {
            "chunk_id": h.get("id"),
            "file_path": h.get("file_path"),
            "line_number": h.get("line_number"),
            "distance": h.get("distance"),
            "rrf_score": h.get("rrf_score"),
        }
        for h in source_hits
    ]

    db.finish_agent_run(
        run_id,
        status="completed",
        retrieval_count=len(source_hits),
        tokens_used=final.get("tokens", 0),
        metadata={
            "intent": routing["intent"],
            "route": "langgraph",
            "llm_used": True,
            "plan": final.get("plan"),
            "question_type": (final.get("question_plan") or {}).get("question_type"),
            "rerank_method": final.get("rerank_method"),
            "notes": final.get("notes"),
            "evidence_sufficient": final.get("evidence_sufficient"),
            "missing_evidence": final.get("missing_evidence", []),
        },
    )

    return {
        "run_id": run_id,
        "answer": final.get("answer", ""),
        "plan": final.get("plan", []),
        "sources": sources,
        "tokens": final.get("tokens", 0),
        "intent": routing["intent"],
    }
