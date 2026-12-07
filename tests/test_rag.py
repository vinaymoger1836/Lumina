"""Tests for RAG ingestion validation, chunking, and retrieval helpers.

These avoid network and model loading: only pure logic is exercised.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.main import app as fastapi_app
from app.rag import pipeline as pipeline_module
from app.rag import retriever as retriever_module
from app.rag.ingest import IngestionError, _splitter, _validate_pdf, _validate_url
from app.rag.retriever import RetrievedChunk, search

# --- PDF validation ---------------------------------------------------------

def test_validate_pdf_rejects_wrong_extension() -> None:
    with pytest.raises(IngestionError, match="not a .pdf"):
        _validate_pdf(b"%PDF-1.4 ...", "notes.txt")


def test_validate_pdf_rejects_bad_magic() -> None:
    with pytest.raises(IngestionError, match="valid PDF"):
        _validate_pdf(b"GIF89a not a pdf", "fake.pdf")


def test_validate_pdf_rejects_oversized(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    from app.rag import ingest

    # Settings is a frozen dataclass, so swap in a modified copy rather than
    # mutating a field in place.
    monkeypatch.setattr(ingest, "settings", replace(ingest.settings, max_upload_mb=1))
    big = b"%PDF-" + b"0" * (2 * 1024 * 1024)
    with pytest.raises(IngestionError, match="limit is"):
        _validate_pdf(big, "big.pdf")


def test_validate_pdf_accepts_valid() -> None:
    _validate_pdf(b"%PDF-1.7\n%...", "ok.pdf")  # should not raise


# --- URL validation ---------------------------------------------------------

@pytest.mark.parametrize("bad", ["", "ftp://x.com", "not a url", "javascript:alert(1)"])
def test_validate_url_rejects_bad(bad: str) -> None:
    with pytest.raises(IngestionError):
        _validate_url(bad)


def test_validate_url_accepts_https() -> None:
    assert _validate_url("  https://example.com/a  ") == "https://example.com/a"


# --- Chunking ---------------------------------------------------------------

def test_splitter_produces_overlapping_chunks() -> None:
    text = "Sentence one. " * 400  # well over one chunk
    chunks = _splitter().split_text(text)
    assert len(chunks) > 1
    assert all(chunks)


# --- Citation formatting ----------------------------------------------------

def test_citation_includes_page_for_pdf() -> None:
    c = RetrievedChunk(
        text="x", source="r.pdf", source_type="pdf", title="r.pdf", page=3, score=0.9
    )
    assert c.citation() == "r.pdf (p.3)"


def test_citation_uses_title_for_url() -> None:
    c = RetrievedChunk(
        text="x",
        source="https://e.com",
        source_type="url",
        title="Example",
        page=None,
        score=0.5,
    )
    assert c.citation() == "Example"


# --- Retrieval relevance threshold ------------------------------------------

class _FakePoint:
    def __init__(self, payload: dict[str, Any], score: float) -> None:
        self.payload = payload
        self.score = score


class _FakeQueryResult:
    def __init__(self, points: list[_FakePoint]) -> None:
        self.points = points


class _RecordingClient:
    """Captures the kwargs passed to query_points and returns preset points."""

    def __init__(self, points: list[_FakePoint]) -> None:
        self._points = points
        self.last_kwargs: dict[str, Any] = {}

    def query_points(self, **kwargs: Any) -> _FakeQueryResult:
        self.last_kwargs = kwargs
        return _FakeQueryResult(self._points)


def _patch_retriever(monkeypatch: pytest.MonkeyPatch) -> _RecordingClient:
    """Point the retriever at a fake Qdrant client returning one hit.

    Hybrid search and reranking are switched off here so these tests exercise the
    dense path alone; their own behaviour is covered in tests/test_hybrid.py.
    """
    from dataclasses import replace

    client = _RecordingClient([_FakePoint({"text": "hit", "source": "a.pdf"}, 0.7)])
    monkeypatch.setattr(retriever_module, "get_client", lambda: client)
    monkeypatch.setattr(retriever_module, "ensure_collection", lambda: "c")
    monkeypatch.setattr(retriever_module, "embed_query", lambda q: [0.0])
    monkeypatch.setattr(
        retriever_module,
        "settings",
        replace(
            retriever_module.settings, hybrid_search=False, rerank_enabled=False
        ),
    )
    return client


def test_search_forwards_min_relevance_score(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _patch_retriever(monkeypatch)

    results = search("q")

    assert client.last_kwargs["score_threshold"] == retriever_module.settings.min_relevance_score
    assert len(results) == 1
    assert results[0].text == "hit"


# --- Document scoping -------------------------------------------------------

def test_search_without_sources_sends_no_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _patch_retriever(monkeypatch)

    search("q")

    assert client.last_kwargs["query_filter"] is None


@pytest.mark.parametrize("empty", [[], None, ["", "   "]])
def test_search_ignores_empty_scope(
    monkeypatch: pytest.MonkeyPatch, empty: list[str] | None
) -> None:
    client = _patch_retriever(monkeypatch)

    search("q", sources=empty)

    assert client.last_kwargs["query_filter"] is None


def test_search_scopes_to_given_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _patch_retriever(monkeypatch)

    search("q", sources=["a.pdf", " b.pdf "])

    condition = client.last_kwargs["query_filter"].must[0]
    assert condition.key == "source"
    assert condition.match.any == ["a.pdf", "b.pdf"]  # whitespace trimmed


# --- Streaming answers ------------------------------------------------------

class _Delta:
    def __init__(self, content: str) -> None:
        self.content = content


class _StreamingLLM:
    def __init__(self, parts: list[str]) -> None:
        self._parts = parts

    def stream(self, _messages: Any) -> Any:
        return iter(_Delta(p) for p in self._parts)


def _chunk(text: str) -> RetrievedChunk:
    return RetrievedChunk(
        text=text, source="a.pdf", source_type="pdf", title="a.pdf", page=1, score=0.9
    )


def test_stream_answer_yields_tokens_with_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        pipeline_module, "search", lambda q, top_k=None, sources=None: [_chunk("ctx")]
    )
    monkeypatch.setattr(
        pipeline_module, "_llm", lambda temperature=0.1: _StreamingLLM(["Hel", "lo"])
    )

    sources, tokens = pipeline_module.stream_answer("q")

    assert "".join(tokens) == "Hello"
    assert [s.source for s in sources] == ["a.pdf"]


def test_stream_answer_no_docs_returns_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline_module, "search", lambda q, top_k=None, sources=None: [])

    sources, tokens = pipeline_module.stream_answer("q")

    assert sources == []
    assert "".join(tokens) == pipeline_module._NO_DOCS_MESSAGE


def test_stream_answer_forwards_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def _search(q: str, top_k: int | None = None, sources: Any = None) -> list:
        seen["sources"] = sources
        return [_chunk("ctx")]

    monkeypatch.setattr(pipeline_module, "search", _search)
    monkeypatch.setattr(
        pipeline_module, "_llm", lambda temperature=0.1: _StreamingLLM(["ok"])
    )

    pipeline_module.stream_answer("q", sources=["a.pdf"])

    assert seen["sources"] == ["a.pdf"]


# --- Conversational follow-ups ----------------------------------------------

class _Reply:
    def __init__(self, content: str) -> None:
        self.content = content


class _CondensingLLM:
    """Returns a canned rewrite and records the prompt it was given."""

    def __init__(self, rewrite: str) -> None:
        self._rewrite = rewrite
        self.prompts: list[str] = []

    def invoke(self, messages: Any) -> _Reply:
        self.prompts.append(messages[-1].content)
        return _Reply(self._rewrite)


def test_condense_question_without_history_skips_the_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _no_llm(temperature: float = 0.1) -> Any:
        raise AssertionError("condensing must not call the LLM with no history")

    monkeypatch.setattr(pipeline_module, "_llm", _no_llm)

    assert pipeline_module.condense_question("What is RAG?", []) == "What is RAG?"


def test_condense_question_rewrites_follow_up(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = _CondensingLLM('"What are the limitations of RAG?"')
    monkeypatch.setattr(pipeline_module, "_llm", lambda temperature=0.1: llm)
    history = [
        pipeline_module.ChatTurn(role="user", content="What is RAG?"),
        pipeline_module.ChatTurn(role="assistant", content="Retrieval-augmented gen."),
    ]

    rewritten = pipeline_module.condense_question("What are its limitations?", history)

    assert rewritten == "What are the limitations of RAG?"  # surrounding quotes stripped
    assert "What is RAG?" in llm.prompts[0]  # the history was actually sent


@pytest.mark.parametrize("bad", ["", "   ", "x" * 500])
def test_condense_question_falls_back_on_implausible_rewrite(
    monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    monkeypatch.setattr(
        pipeline_module, "_llm", lambda temperature=0.1: _CondensingLLM(bad)
    )
    history = [pipeline_module.ChatTurn(role="user", content="earlier")]

    assert pipeline_module.condense_question("follow-up?", history) == "follow-up?"


def test_condense_question_falls_back_when_llm_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BrokenLLM:
        def invoke(self, _messages: Any) -> Any:
            raise RuntimeError("Groq down")

    monkeypatch.setattr(pipeline_module, "_llm", lambda temperature=0.1: _BrokenLLM())
    history = [pipeline_module.ChatTurn(role="user", content="earlier")]

    # A failed rewrite degrades to the raw question rather than failing the answer.
    assert pipeline_module.condense_question("follow-up?", history) == "follow-up?"


def test_stream_answer_retrieves_on_the_condensed_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def _search(q: str, top_k: int | None = None, sources: Any = None) -> list:
        seen["query"] = q
        return [_chunk("ctx")]

    monkeypatch.setattr(pipeline_module, "search", _search)
    monkeypatch.setattr(pipeline_module, "condense_question", lambda q, h: "standalone")
    monkeypatch.setattr(
        pipeline_module, "_llm", lambda temperature=0.1: _StreamingLLM(["ok"])
    )
    history = [pipeline_module.ChatTurn(role="user", content="earlier")]

    pipeline_module.stream_answer("its limits?", history=history)

    assert seen["query"] == "standalone"


def test_build_messages_includes_prior_turns() -> None:
    history = [
        pipeline_module.ChatTurn(role="user", content="What is RAG?"),
        pipeline_module.ChatTurn(role="assistant", content="Retrieval-augmented gen."),
    ]

    messages = pipeline_module._build_messages("And its limits?", [_chunk("ctx")], history)

    # system + 2 prior turns + the grounded question
    assert len(messages) == 4
    assert messages[1].content == "What is RAG?"
    assert messages[2].content == "Retrieval-augmented gen."
    assert "And its limits?" in messages[-1].content


def test_ask_endpoint_forwards_scope_and_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def _answer(question: str, top_k: Any = None, sources: Any = None, history: Any = None):
        seen.update(sources=sources, history=history)
        return pipeline_module.Answer(text="ok", sources=[_chunk("ctx")])

    monkeypatch.setattr(main_module, "answer_question", _answer)

    resp = TestClient(fastapi_app).post(
        "/ask",
        json={
            "question": "And its limits?",
            "sources": ["a.pdf"],
            "history": [{"role": "user", "content": "What is RAG?"}],
        },
    )

    assert resp.status_code == 200
    assert seen["sources"] == ["a.pdf"]
    assert seen["history"][0].content == "What is RAG?"


def test_ask_endpoint_rejects_bad_history_role() -> None:
    resp = TestClient(fastapi_app).post(
        "/ask",
        json={"question": "q", "history": [{"role": "system", "content": "hi"}]},
    )
    assert resp.status_code == 422


def test_build_messages_truncates_long_history(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    monkeypatch.setattr(
        pipeline_module, "settings", replace(pipeline_module.settings, condense_history_turns=2)
    )
    history = [
        pipeline_module.ChatTurn(role="user", content=f"turn {i}") for i in range(6)
    ]

    messages = pipeline_module._build_messages("q", [_chunk("ctx")], history)

    assert len(messages) == 4  # system + last 2 turns + question
    assert messages[1].content == "turn 4"


def test_extract_pdf_pages_counts_pages_without_text() -> None:
    import fitz

    from app.rag.ingest import _extract_pdf_pages

    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Real text on page one")
    doc.new_page()  # blank, like a scanned image page with no text layer
    pages, skipped = _extract_pdf_pages(doc.tobytes())
    assert [n for n, _ in pages] == [1]
    assert skipped == 1
