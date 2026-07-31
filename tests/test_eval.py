"""Tests for the evaluation harness: dataset parsing, metrics, and the runner.

No network and no model loading: the answer function and judge are injected or
monkeypatched, so only the scoring and aggregation logic is exercised.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.eval import harness as harness_module
from app.eval.dataset import DatasetError, EvalCase, load_dataset, parse_dataset
from app.eval.harness import run_evaluation
from app.eval.metrics import JudgeError, JudgeScores, parse_verdict, retrieval_metrics
from app.rag.pipeline import Answer
from app.rag.retriever import RetrievedChunk

# --- Dataset parsing --------------------------------------------------------

def test_parse_dataset_accepts_cases_object() -> None:
    cases = parse_dataset(
        {"cases": [{"question": "Q1", "ground_truth": "A1", "expected_sources": "a.pdf"}]}
    )
    assert cases[0].question == "Q1"
    assert cases[0].ground_truth == "A1"
    assert cases[0].expected_sources == ["a.pdf"]  # a bare string is wrapped


def test_parse_dataset_accepts_bare_list() -> None:
    cases = parse_dataset([{"question": "Q1"}])
    assert len(cases) == 1
    assert cases[0].ground_truth is None
    assert not cases[0].has_expected_sources


@pytest.mark.parametrize(
    "payload",
    [
        {"cases": []},
        {"cases": [{"question": "  "}]},
        {"cases": ["not an object"]},
        {"cases": [{"question": "Q", "expected_sources": 5}]},
        "not a dataset",
    ],
)
def test_parse_dataset_rejects_malformed(payload: Any) -> None:
    with pytest.raises(DatasetError):
        parse_dataset(payload)


def test_load_dataset_reads_file(tmp_path: Path) -> None:
    path = tmp_path / "ds.json"
    path.write_text(json.dumps({"cases": [{"question": "Q"}]}), encoding="utf-8")
    assert load_dataset(path)[0].question == "Q"


def test_load_dataset_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(tmp_path / "nope.json")


# --- Retrieval metrics ------------------------------------------------------

def test_retrieval_metrics_all_relevant() -> None:
    m = retrieval_metrics(["a.pdf", "a.pdf"], ["a.pdf"])
    assert (m.hit_rate, m.precision, m.reciprocal_rank) == (1.0, 1.0, 1.0)


def test_retrieval_metrics_ranks_first_hit() -> None:
    m = retrieval_metrics(["b.pdf", "a.pdf", "c.pdf"], ["a.pdf"])
    assert m.hit_rate == 1.0
    assert m.precision == pytest.approx(1 / 3)
    assert m.reciprocal_rank == pytest.approx(0.5)


def test_retrieval_metrics_no_hits() -> None:
    m = retrieval_metrics(["b.pdf"], ["a.pdf"])
    assert (m.hit_rate, m.precision, m.reciprocal_rank) == (0.0, 0.0, 0.0)


def test_retrieval_metrics_matches_path_suffix() -> None:
    # The dataset names a file; the stored source is a full URL/path.
    m = retrieval_metrics(["https://x.com/docs/a.pdf"], ["a.pdf"])
    assert m.hit_rate == 1.0


def test_retrieval_metrics_empty_retrieval() -> None:
    m = retrieval_metrics([], ["a.pdf"])
    assert (m.hit_rate, m.precision, m.reciprocal_rank) == (0.0, 0.0, 0.0)


def test_retrieval_metrics_requires_expected_sources() -> None:
    with pytest.raises(ValueError, match="expected source"):
        retrieval_metrics(["a.pdf"], [])


# --- Judge verdict parsing --------------------------------------------------

def test_parse_verdict_extracts_fenced_json() -> None:
    raw = (
        "Here is my verdict:\n```json\n"
        '{"faithfulness": 0.9, "answer_relevance": 1.0, '
        '"correctness": 0.8, "reasoning": "Well grounded."}\n```'
    )
    scores = parse_verdict(raw, has_reference=True)
    assert scores.faithfulness == 0.9
    assert scores.correctness == 0.8
    assert scores.reasoning == "Well grounded."


def test_parse_verdict_clamps_out_of_range_scores() -> None:
    raw = '{"faithfulness": 1.7, "answer_relevance": -0.4}'
    scores = parse_verdict(raw, has_reference=False)
    assert scores.faithfulness == 1.0
    assert scores.answer_relevance == 0.0
    assert scores.correctness is None  # no reference answer was given


def test_parse_verdict_ignores_correctness_without_reference() -> None:
    raw = '{"faithfulness": 1, "answer_relevance": 1, "correctness": 0.5}'
    assert parse_verdict(raw, has_reference=False).correctness is None


@pytest.mark.parametrize(
    "raw",
    [
        "no json here",
        '{"faithfulness": 0.5,}',  # invalid JSON
        '{"answer_relevance": 0.5}',  # missing faithfulness
        '{"faithfulness": "high", "answer_relevance": 1}',  # not a number
    ],
)
def test_parse_verdict_rejects_bad_output(raw: str) -> None:
    with pytest.raises(JudgeError):
        parse_verdict(raw, has_reference=False)


# --- Harness ----------------------------------------------------------------

def _answer(text: str, sources: list[str]) -> Answer:
    chunks = [
        RetrievedChunk(
            text=f"context from {s}",
            source=s,
            source_type="pdf",
            title=s,
            page=1,
            score=0.8,
        )
        for s in sources
    ]
    return Answer(text=text, sources=chunks)


def _fake_judge(*_args: Any, **_kwargs: Any) -> JudgeScores:
    return JudgeScores(
        faithfulness=1.0, answer_relevance=0.5, correctness=0.5, reasoning="ok"
    )


def test_run_evaluation_scores_and_aggregates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(harness_module, "judge_answer", _fake_judge)
    cases = [
        EvalCase(question="Q1", ground_truth="A1", expected_sources=["a.pdf"]),
        EvalCase(question="Q2", expected_sources=["b.pdf"]),
    ]

    report = run_evaluation(
        cases, answer_fn=lambda q, top_k=None: _answer("answer", ["a.pdf"])
    )

    agg = report.aggregate()
    assert agg["faithfulness"] == 1.0
    assert agg["answer_relevance"] == 0.5
    # Q1 retrieved its expected doc, Q2 did not.
    assert agg["retrieval_hit_rate"] == 0.5
    assert report.failures == []


def test_run_evaluation_skips_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_args: Any, **_kwargs: Any) -> JudgeScores:
        raise AssertionError("judge must not be called when judging is off")

    monkeypatch.setattr(harness_module, "judge_answer", _boom)
    report = run_evaluation(
        [EvalCase(question="Q", expected_sources=["a.pdf"])],
        judge=False,
        answer_fn=lambda q, top_k=None: _answer("answer", ["a.pdf"]),
    )

    assert report.results[0].scores is None
    assert report.results[0].retrieval is not None
    assert "faithfulness" not in report.aggregate()


def test_run_evaluation_records_answer_failure() -> None:
    def _explode(_q: str, top_k: int | None = None) -> Answer:
        raise RuntimeError("Groq down")

    report = run_evaluation([EvalCase(question="Q")], answer_fn=_explode)

    assert not report.results[0].ok
    assert "Groq down" in report.results[0].error
    assert len(report.failures) == 1


def test_run_evaluation_records_judge_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def _bad_judge(*_args: Any, **_kwargs: Any) -> JudgeScores:
        raise JudgeError("judge offline")

    monkeypatch.setattr(harness_module, "judge_answer", _bad_judge)
    report = run_evaluation(
        [EvalCase(question="Q")], answer_fn=lambda q, top_k=None: _answer("a", ["a.pdf"])
    )

    result = report.results[0]
    assert result.scores is None
    assert "judge offline" in result.error
    assert result.answer == "a"  # the answer is still kept


def test_run_evaluation_rejects_empty_dataset() -> None:
    with pytest.raises(ValueError, match="No evaluation cases"):
        run_evaluation([])


def test_report_markdown_contains_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(harness_module, "judge_answer", _fake_judge)
    report = run_evaluation(
        [EvalCase(question="What | why?", ground_truth="A", expected_sources=["a.pdf"])],
        answer_fn=lambda q, top_k=None: _answer("answer", ["a.pdf"]),
    )

    md = report.to_markdown()
    assert "# Lumina RAG evaluation" in md
    assert "faithfulness" in md
    assert r"What \| why?" in md  # pipes escaped so the table isn't broken
