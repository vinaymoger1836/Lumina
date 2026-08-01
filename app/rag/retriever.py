"""Hybrid retrieval from Qdrant: dense + lexical search, fused, then reranked.

A query runs down two paths at once — dense embeddings for meaning, sparse term
vectors for literal wording — and Qdrant fuses the two rankings with Reciprocal
Rank Fusion. The fused shortlist is then reordered by a cross-encoder that reads
the query and each chunk together.

Every stage degrades rather than fails: a collection without the sparse column
falls back to dense-only search, and an unavailable reranker leaves the fused
order intact.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace

from qdrant_client.http import models as qmodels

from app.config import settings
from app.rag.embeddings import embed_query
from app.rag.rerank import rerank_scores
from app.rag.sparse import encode_query, is_empty
from app.rag.vectorstore import ensure_collection, get_client, supports_hybrid

logger = logging.getLogger(__name__)

# How a chunk's `score` was produced. The three stages use incomparable scales —
# cosine similarity in [0, 1], RRF's 1/(k+rank) sum, and the reranker's relevance
# probability — so anything displaying a score should say which it is.
SCORE_COSINE = "cosine"
SCORE_RRF = "rrf"
SCORE_RERANK = "rerank"


@dataclass(frozen=True)
class RetrievedChunk:
    """A single retrieved chunk with its provenance and ranking score."""

    text: str
    source: str
    source_type: str
    title: str
    page: int | None
    score: float
    score_kind: str = SCORE_COSINE

    def citation(self) -> str:
        """Human-readable source label, e.g. 'report.pdf (p.3)'."""
        if self.source_type == "pdf" and self.page is not None:
            return f"{self.title} (p.{self.page})"
        return self.title or self.source


def _source_filter(sources: Sequence[str] | None) -> qmodels.Filter | None:
    """Build a Qdrant filter restricting retrieval to the given documents.

    Returns None when no usable source is given, which searches the whole
    collection. Relies on the `source` keyword index created with the collection.
    """
    values = [s.strip() for s in (sources or []) if s and s.strip()]
    if not values:
        return None
    return qmodels.Filter(
        must=[
            qmodels.FieldCondition(key="source", match=qmodels.MatchAny(any=values))
        ]
    )


def _to_chunks(points: list, score_kind: str) -> list[RetrievedChunk]:
    """Map Qdrant points onto RetrievedChunk, tagging how they were scored."""
    return [
        RetrievedChunk(
            text=(p.payload or {}).get("text", ""),
            source=(p.payload or {}).get("source", ""),
            source_type=(p.payload or {}).get("source_type", ""),
            title=(p.payload or {}).get("title", ""),
            page=(p.payload or {}).get("page"),
            score=float(p.score),
            score_kind=score_kind,
        )
        for p in points
    ]


def _dense_search(
    vector: list[float],
    collection: str,
    limit: int,
    query_filter: qmodels.Filter | None,
) -> list[RetrievedChunk]:
    """Pure vector search — the path used when a collection has no sparse column."""
    points = get_client().query_points(
        collection_name=collection,
        query=vector,
        limit=limit,
        score_threshold=settings.min_relevance_score,
        query_filter=query_filter,
        with_payload=True,
    ).points
    return _to_chunks(points, SCORE_COSINE)


def _hybrid_search(
    query: str,
    vector: list[float],
    collection: str,
    limit: int,
    query_filter: qmodels.Filter | None,
) -> list[RetrievedChunk] | None:
    """Dense + lexical search fused with RRF, or None if hybrid is unavailable.

    Returns None (rather than raising) when the collection predates hybrid search
    or the query has no searchable terms left after stopword removal, leaving the
    caller to fall back to dense-only.
    """
    if not settings.hybrid_search or not supports_hybrid(collection):
        return None

    sparse = encode_query(query)
    if is_empty(sparse):
        logger.info("Query has no lexical terms; using dense-only retrieval")
        return None

    points = get_client().query_points(
        collection_name=collection,
        prefetch=[
            # The dense branch keeps the relevance floor: a weak cosine match is
            # noise whether or not the lexical branch also surfaced it. The
            # sparse branch has no equivalent cutoff — BM25 scores are unbounded
            # and not comparable across queries.
            qmodels.Prefetch(
                query=vector,
                using="",
                limit=limit,
                score_threshold=settings.min_relevance_score,
                filter=query_filter,
            ),
            qmodels.Prefetch(
                query=sparse,
                using=settings.sparse_vector_name,
                limit=limit,
                filter=query_filter,
            ),
        ],
        query=qmodels.FusionQuery(fusion=qmodels.Fusion.RRF),
        limit=limit,
        with_payload=True,
    ).points
    return _to_chunks(points, SCORE_RRF)


def _rerank(query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Reorder candidates with the cross-encoder, or return them untouched."""
    scores = rerank_scores(query, [c.text for c in chunks])
    if scores is None or len(scores) != len(chunks):
        return chunks
    rescored = [
        replace(c, score=s, score_kind=SCORE_RERANK)
        for c, s in zip(chunks, scores, strict=True)
        if s >= settings.rerank_min_score
    ]
    rescored.sort(key=lambda c: c.score, reverse=True)
    return rescored


def search(
    query: str,
    top_k: int | None = None,
    sources: Sequence[str] | None = None,
) -> list[RetrievedChunk]:
    """Return the top-k most relevant chunks for a query, optionally scoped to documents."""
    if not query or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    k = top_k or settings.top_k
    collection = ensure_collection()
    vector = embed_query(query)
    query_filter = _source_filter(sources)

    # Reranking can only promote what retrieval already returned, so it needs a
    # deeper shortlist than the k chunks the caller asked for.
    rerank_on = settings.rerank_enabled
    limit = max(k, settings.retrieval_candidates) if rerank_on else k

    results = _hybrid_search(query, vector, collection, limit, query_filter)
    hybrid = results is not None
    if results is None:
        results = _dense_search(vector, collection, limit, query_filter)

    if rerank_on and len(results) > 1:
        results = _rerank(query, results)
    results = results[:k]

    logger.info(
        "Retrieved %d chunks for query (len=%d chars, hybrid=%s, scoped=%s, scored=%s)",
        len(results),
        len(query),
        hybrid,
        query_filter is not None,
        results[0].score_kind if results else "n/a",
    )
    return results
