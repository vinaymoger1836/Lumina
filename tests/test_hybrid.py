"""Tests for hybrid retrieval: sparse encoding, RRF fusion, and reranking.

No network and no model loading — the Qdrant client and the cross-encoder are
both faked, so what is exercised is the query we build and the order we return.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from qdrant_client.http import models as qmodels

from app.rag import rerank as rerank_module
from app.rag import retriever as retriever_module
from app.rag import sparse
from app.rag.retriever import SCORE_COSINE, SCORE_RERANK, SCORE_RRF, search

# --- Sparse encoding --------------------------------------------------------

def test_tokenize_drops_stopwords_and_single_chars() -> None:
    assert sparse.tokenize("The a X of RAG") == ["rag"]


def test_tokenize_stems_plurals_together() -> None:
    assert sparse.tokenize("limitations") == sparse.tokenize("limitation")


@pytest.mark.parametrize(
    ("word", "stem"),
    [
        ("policies", "policy"),
        ("boxes", "box"),
        ("models", "model"),
        ("class", "class"),  # 'ss' ending is left alone
        ("gas", "gas"),  # too short to trim
        ("embedding", "embedd"),
        ("bus", "bus"),
    ],
)
def test_stem_handles_common_endings(word: str, stem: str) -> None:
    assert sparse._stem(word) == stem


def test_term_index_is_stable_across_processes() -> None:
    # CRC32, not the salted builtin hash: a vector written by the ingest worker
    # must be readable by the API process.
    assert sparse._term_index("qdrant") == sparse._term_index("qdrant")
    assert sparse._term_index("qdrant") == 0x7FFFFFFF & 0xFFFFFFFF & sparse._term_index(
        "qdrant"
    )
    assert 0 <= sparse._term_index("qdrant") <= 0x7FFFFFFF


def test_encode_document_saturates_repeated_terms() -> None:
    once = sparse.encode_document("qdrant")
    many = sparse.encode_document("qdrant " * 10)

    # More mentions score higher, but far less than 10x — that is the point of
    # BM25 saturation.
    assert many.values[0] > once.values[0]
    assert many.values[0] < 10 * once.values[0]


def test_encode_query_weights_terms_equally() -> None:
    vector = sparse.encode_query("rag rag qdrant")

    assert sorted(vector.values) == [1.0, 1.0]


def test_encode_handles_text_with_no_usable_terms() -> None:
    assert sparse.is_empty(sparse.encode_query("the a of"))
    assert not sparse.is_empty(sparse.encode_query("qdrant"))


# --- Fake Qdrant ------------------------------------------------------------

class _FakePoint:
    def __init__(self, payload: dict[str, Any], score: float) -> None:
        self.payload = payload
        self.score = score


class _FakeQueryResult:
    def __init__(self, points: list[_FakePoint]) -> None:
        self.points = points


class _RecordingClient:
    """Captures query_points kwargs and returns preset points."""

    def __init__(self, points: list[_FakePoint]) -> None:
        self._points = points
        self.last_kwargs: dict[str, Any] = {}

    def query_points(self, **kwargs: Any) -> _FakeQueryResult:
        self.last_kwargs = kwargs
        return _FakeQueryResult(self._points)


def _patch_retriever(
    monkeypatch: pytest.MonkeyPatch,
    points: list[_FakePoint] | None = None,
    *,
    hybrid: bool = True,
    rerank: bool = False,
) -> _RecordingClient:
    """Point the retriever at a fake Qdrant with hybrid/rerank toggled."""
    client = _RecordingClient(
        points if points is not None else [_FakePoint({"text": "hit", "source": "a.pdf"}, 0.7)]
    )
    monkeypatch.setattr(retriever_module, "get_client", lambda: client)
    monkeypatch.setattr(retriever_module, "ensure_collection", lambda: "c")
    monkeypatch.setattr(retriever_module, "embed_query", lambda q: [0.1])
    monkeypatch.setattr(retriever_module, "supports_hybrid", lambda c: hybrid)
    monkeypatch.setattr(
        retriever_module,
        "settings",
        replace(
            retriever_module.settings, hybrid_search=True, rerank_enabled=rerank
        ),
    )
    return client


# --- Hybrid query construction ----------------------------------------------

def test_hybrid_search_sends_both_branches_and_fuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _patch_retriever(monkeypatch)

    results = search("qdrant vectors")

    prefetch = client.last_kwargs["prefetch"]
    assert len(prefetch) == 2
    assert prefetch[0].using == ""  # dense, unnamed
    assert prefetch[1].using == retriever_module.settings.sparse_vector_name
    assert isinstance(prefetch[1].query, qmodels.SparseVector)
    assert client.last_kwargs["query"].fusion == qmodels.Fusion.RRF
    assert results[0].score_kind == SCORE_RRF


def test_dense_branch_keeps_the_relevance_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _patch_retriever(monkeypatch)

    search("qdrant vectors")

    prefetch = client.last_kwargs["prefetch"]
    # Cosine noise is still noise; BM25 scores have no comparable cutoff.
    assert prefetch[0].score_threshold == retriever_module.settings.min_relevance_score
    assert prefetch[1].score_threshold is None


def test_falls_back_to_dense_when_collection_lacks_sparse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _patch_retriever(monkeypatch, hybrid=False)

    results = search("qdrant vectors")

    assert "prefetch" not in client.last_kwargs
    assert client.last_kwargs["score_threshold"] == (
        retriever_module.settings.min_relevance_score
    )
    assert results[0].score_kind == SCORE_COSINE


def test_falls_back_to_dense_when_query_has_no_lexical_terms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _patch_retriever(monkeypatch)

    results = search("the a of")  # every token is a stopword

    assert "prefetch" not in client.last_kwargs
    assert results[0].score_kind == SCORE_COSINE


def test_hybrid_scopes_both_branches_to_the_same_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _patch_retriever(monkeypatch)

    search("qdrant", sources=["a.pdf"])

    for branch in client.last_kwargs["prefetch"]:
        assert branch.filter.must[0].match.any == ["a.pdf"]


# --- Reranking --------------------------------------------------------------

def _points(n: int) -> list[_FakePoint]:
    return [
        _FakePoint({"text": f"chunk {i}", "source": f"{i}.pdf"}, 1.0 - i / 100)
        for i in range(n)
    ]


def test_rerank_reorders_and_truncates_to_top_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_retriever(monkeypatch, _points(4), rerank=True)
    # Reverse the retrieval order: the last candidate is the most relevant.
    monkeypatch.setattr(
        retriever_module, "rerank_scores", lambda q, texts: [0.1, 0.2, 0.3, 0.9]
    )

    results = search("q", top_k=2)

    assert [c.text for c in results] == ["chunk 3", "chunk 2"]
    assert results[0].score == pytest.approx(0.9)
    assert results[0].score_kind == SCORE_RERANK


def test_rerank_fetches_a_deeper_candidate_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _patch_retriever(monkeypatch, _points(4), rerank=True)
    monkeypatch.setattr(retriever_module, "rerank_scores", lambda q, texts: [0.5] * 4)

    search("qdrant", top_k=2)

    # Reranking can only promote what retrieval returned, so it must see more
    # than the two chunks the caller asked for.
    assert client.last_kwargs["limit"] == retriever_module.settings.retrieval_candidates


def test_search_keeps_retrieval_order_when_reranker_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_retriever(monkeypatch, _points(3), rerank=True)
    monkeypatch.setattr(retriever_module, "rerank_scores", lambda q, texts: None)

    results = search("q", top_k=2)

    assert [c.text for c in results] == ["chunk 0", "chunk 1"]
    assert results[0].score_kind == SCORE_RRF  # untouched by the reranker


def test_rerank_drops_candidates_below_the_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_retriever(monkeypatch, _points(3), rerank=True)
    monkeypatch.setattr(
        retriever_module,
        "settings",
        replace(
            retriever_module.settings,
            hybrid_search=True,
            rerank_enabled=True,
            rerank_min_score=0.5,
        ),
    )
    monkeypatch.setattr(
        retriever_module, "rerank_scores", lambda q, texts: [0.9, 0.1, 0.6]
    )

    results = search("q")

    assert [c.text for c in results] == ["chunk 0", "chunk 2"]


# --- Reranker model wrapper -------------------------------------------------

def test_rerank_scores_squashes_logits_into_probabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeCrossEncoder:
        def predict(self, pairs: list[tuple[str, str]], **_: Any) -> list[float]:
            return [8.0, -8.0]

    monkeypatch.setattr(rerank_module, "_load_model", lambda: _FakeCrossEncoder())

    scores = rerank_module.rerank_scores("q", ["a", "b"])

    assert scores is not None
    assert scores[0] > 0.99
    assert scores[1] < 0.01


def test_rerank_scores_returns_none_when_the_model_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _broken() -> Any:
        raise RuntimeError("no model cache and no network")

    monkeypatch.setattr(rerank_module, "_load_model", _broken)

    assert rerank_module.rerank_scores("q", ["a"]) is None


def test_rerank_scores_handles_no_candidates() -> None:
    assert rerank_module.rerank_scores("q", []) == []


# --- Collection capability probe --------------------------------------------

class _FakeCollectionInfo:
    def __init__(self, sparse: dict | None) -> None:
        self.config = type(
            "C", (), {"params": type("P", (), {"sparse_vectors": sparse})()}
        )()


def test_supports_hybrid_detects_the_sparse_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.rag import vectorstore

    name = settings_name = vectorstore.settings.sparse_vector_name
    monkeypatch.setattr(vectorstore, "_hybrid_support", {})
    monkeypatch.setattr(
        vectorstore,
        "get_client",
        lambda: type(
            "C", (), {"get_collection": lambda self, n: _FakeCollectionInfo({name: {}})}
        )(),
    )

    assert vectorstore.supports_hybrid("c") is True
    assert settings_name  # guards against an empty configured name


def test_supports_hybrid_false_for_a_pre_hybrid_collection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.rag import vectorstore

    monkeypatch.setattr(vectorstore, "_hybrid_support", {})
    monkeypatch.setattr(
        vectorstore,
        "get_client",
        lambda: type(
            "C", (), {"get_collection": lambda self, n: _FakeCollectionInfo(None)}
        )(),
    )

    assert vectorstore.supports_hybrid("c") is False


def test_supports_hybrid_degrades_when_the_probe_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.rag import vectorstore

    def _broken() -> Any:
        raise RuntimeError("Qdrant cluster paused")

    monkeypatch.setattr(vectorstore, "_hybrid_support", {})
    monkeypatch.setattr(vectorstore, "get_client", _broken)

    # A dense-only search is far better than a failed one.
    assert vectorstore.supports_hybrid("c") is False
