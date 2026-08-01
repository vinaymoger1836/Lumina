"""Cross-encoder reranking of retrieval candidates.

The retriever compares a query embedding against chunk embeddings computed
independently, which is fast enough to scan a whole collection but blunt: the
two texts never meet. A cross-encoder reads the query and one chunk *together*
and scores the pair directly, which ranks far better and costs far more — so it
runs only over the handful of candidates retrieval already shortlisted.

Reranking is an enhancement, never a dependency: if the model cannot be loaded
(no local cache, no network on a cold Space) scoring returns None and the caller
keeps the order retrieval produced.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Sequence
from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.config import settings

logger = logging.getLogger(__name__)

_model_lock = threading.Lock()


@lru_cache(maxsize=1)
def _load_model() -> CrossEncoder:
    """Load and cache the cross-encoder (thread-safe, once per process)."""
    with _model_lock:
        logger.info("Loading reranker model: %s", settings.rerank_model)
        model = CrossEncoder(settings.rerank_model)
        logger.info("Reranker ready")
        return model


def _sigmoid(x: float) -> float:
    """Squash a raw cross-encoder logit into a [0, 1] relevance probability."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    # Mirrored form: exp(x) stays finite for large negative logits, where
    # exp(-x) would overflow.
    e = math.exp(x)
    return e / (1.0 + e)


def rerank_scores(query: str, texts: Sequence[str]) -> list[float] | None:
    """Score each text against the query, or return None if reranking is unavailable.

    Scores are relevance probabilities in [0, 1] and are aligned with `texts`;
    ordering is left to the caller.
    """
    if not texts:
        return []
    try:
        raw = _load_model().predict(
            [(query, text) for text in texts], show_progress_bar=False
        )
    except Exception as exc:  # noqa: BLE001 - reranking degrades, never fails a search
        logger.warning("Reranking unavailable, keeping retrieval order: %s", exc)
        return None
    return [_sigmoid(float(score)) for score in raw]
