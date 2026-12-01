"""Cross-encoder reranking for retrieved code passages.

The hybrid retriever ranks candidates independently of the question (vector
distance, keyword overlap, RRF). A cross-encoder reads the question and a
passage *together* and scores how well that passage answers it, which is what
``agent.rerank_node`` uses to reorder the candidate list before the evidence
review.

The model is loaded lazily so importing the agent stays cheap, and every
failure path (package missing, weights unavailable, offline machine) returns
``None``. The caller then keeps its deterministic blend, so retrieval never
depends on the reranker being reachable.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Optional

# transformers imports TensorFlow when it is installed, and a TF/protobuf
# mismatch in the host environment would otherwise break model loading (and cost
# ~10s of import time) for a reranker that only needs torch.
os.environ.setdefault("USE_TF", "0")

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# The question + passage pair is truncated: ms-marco cross-encoders accept 512
# tokens, and passages are individual code spans, not whole files.
MAX_PASSAGE_CHARS = int(os.getenv("RERANK_MAX_CHARS", "2000"))

logger = logging.getLogger(__name__)

_model = None
_load_failed = False
_lock = threading.Lock()


def model_name() -> str:
    return os.getenv("RERANK_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def enabled() -> bool:
    flag = os.getenv("RERANK_ENABLED", "1").strip().lower()
    return flag not in {"0", "false", "off", "no"}


def _load():
    """Return the loaded cross-encoder, or ``None`` once loading has failed."""
    global _model, _load_failed
    if not enabled():
        return None
    if _model is not None or _load_failed:
        return _model
    with _lock:
        if _model is not None or _load_failed:
            return _model
        try:
            from sentence_transformers import CrossEncoder

            logger.info("Loading cross-encoder %s for reranking.", model_name())
            _model = CrossEncoder(model_name())
        except Exception as exc:  # package absent, no weights, no network
            _load_failed = True
            logger.warning(
                "Cross-encoder %s unavailable (%s); reranking keeps the "
                "deterministic blend for this process.",
                model_name(),
                type(exc).__name__,
            )
        return _model


def passage_text(text: str, limit: int = MAX_PASSAGE_CHARS) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit]


def score_pairs(question: str, passages: list[str]) -> Optional[list[float]]:
    """Score each passage against the question, higher is more relevant.

    Returns ``None`` when the cross-encoder cannot run, so callers can tell
    "no signal" apart from a real list of scores.
    """
    if not passages:
        return []
    model = _load()
    if model is None:
        return None
    try:
        raw = model.predict(
            [(question, passage_text(passage)) for passage in passages],
            show_progress_bar=False,
        )
    except Exception as exc:
        logger.warning("Cross-encoder scoring failed (%s).", type(exc).__name__)
        return None
    try:
        return [float(score) for score in raw]
    except (TypeError, ValueError):
        logger.warning("Cross-encoder returned non-numeric scores; ignoring them.")
        return None
