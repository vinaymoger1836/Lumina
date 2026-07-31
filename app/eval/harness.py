"""Runs the golden question set through the RAG pipeline and scores the results.

One case = one question answered by `answer_question`, then scored two ways:
retrieval metrics against the documents the case expected, and judge scores on
the generated answer. A case that blows up is recorded and the run continues —
a single bad question must not cost you the whole report.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from statistics import mean

from app.eval.dataset import EvalCase
from app.eval.metrics import (
    JudgeScores,
    RetrievalMetrics,
    judge_answer,
    retrieval_metrics,
)
from app.rag.pipeline import Answer, answer_question

logger = logging.getLogger(__name__)

AnswerFn = Callable[..., Answer]


@dataclass(frozen=True)
class CaseResult:
    """The outcome of evaluating a single case."""

    case: EvalCase
    answer: str
    retrieved_sources: list[str]
    retrieval: RetrievalMetrics | None = None
    scores: JudgeScores | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        """True when the case ran to completion."""
        return self.error is None


@dataclass(frozen=True)
class EvalReport:
    """All case results plus their aggregate scores."""

    results: list[CaseResult]
    generated_at: datetime

    @property
    def failures(self) -> list[CaseResult]:
        """Cases that errored instead of producing an answer."""
        return [r for r in self.results if not r.ok]

    def aggregate(self) -> dict[str, float]:
        """Mean of each metric across the cases that produced it."""
        buckets: dict[str, list[float]] = {
            "faithfulness": [],
            "answer_relevance": [],
            "correctness": [],
            "retrieval_hit_rate": [],
            "retrieval_precision": [],
            "retrieval_mrr": [],
        }
        for r in self.results:
            if r.scores is not None:
                buckets["faithfulness"].append(r.scores.faithfulness)
                buckets["answer_relevance"].append(r.scores.answer_relevance)
                if r.scores.correctness is not None:
                    buckets["correctness"].append(r.scores.correctness)
            if r.retrieval is not None:
                buckets["retrieval_hit_rate"].append(r.retrieval.hit_rate)
                buckets["retrieval_precision"].append(r.retrieval.precision)
                buckets["retrieval_mrr"].append(r.retrieval.reciprocal_rank)
        return {name: mean(values) for name, values in buckets.items() if values}

    def to_markdown(self) -> str:
        """Render the report as Markdown, suitable for committing or pasting."""
        stamp = self.generated_at.strftime("%Y-%m-%d %H:%M UTC")
        lines = [
            "# Lumina RAG evaluation",
            "",
            f"Run at {stamp} · {len(self.results)} case(s) · "
            f"{len(self.failures)} error(s)",
            "",
            "## Aggregate",
            "",
            "| Metric | Score |",
            "| --- | ---: |",
        ]
        aggregate = self.aggregate()
        if aggregate:
            lines += [f"| {name} | {value:.3f} |" for name, value in aggregate.items()]
        else:
            lines.append("| (no scored cases) | — |")

        lines += [
            "",
            "## Cases",
            "",
            "| # | Question | Faith. | Relev. | Corr. | Hit | MRR | Note |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for i, r in enumerate(self.results, start=1):
            question = r.case.question.replace("|", "\\|")
            note = (r.error or (r.scores.reasoning if r.scores else "")).replace("|", "\\|")
            lines.append(
                f"| {i} | {question} | {_fmt(r.scores, 'faithfulness')} | "
                f"{_fmt(r.scores, 'answer_relevance')} | {_fmt(r.scores, 'correctness')} | "
                f"{_fmt(r.retrieval, 'hit_rate')} | {_fmt(r.retrieval, 'reciprocal_rank')} | "
                f"{note} |"
            )
        return "\n".join(lines) + "\n"


def _fmt(holder: object | None, field: str) -> str:
    """Format one optional metric for the report table."""
    value = getattr(holder, field, None) if holder is not None else None
    return f"{value:.2f}" if isinstance(value, int | float) else "—"


def evaluate_case(
    case: EvalCase,
    top_k: int | None = None,
    judge: bool = True,
    answer_fn: AnswerFn = answer_question,
) -> CaseResult:
    """Answer one case and score it; any failure is captured, not raised."""
    try:
        answer = answer_fn(case.question, top_k=top_k)
    except Exception as exc:  # noqa: BLE001 - one bad case must not abort the run
        logger.error("Case failed to answer (%s): %s", case.question[:60], exc)
        return CaseResult(
            case=case, answer="", retrieved_sources=[], error=f"answer failed: {exc}"
        )

    retrieved = [c.source for c in answer.sources]
    retrieval = (
        retrieval_metrics(retrieved, case.expected_sources)
        if case.has_expected_sources
        else None
    )

    scores: JudgeScores | None = None
    error: str | None = None
    if judge:
        try:
            scores = judge_answer(
                case.question,
                answer.text,
                [c.text for c in answer.sources],
                case.ground_truth,
            )
        except Exception as exc:  # noqa: BLE001 - judge failure degrades, not aborts
            logger.error("Judge failed for case (%s): %s", case.question[:60], exc)
            error = f"judge failed: {exc}"

    return CaseResult(
        case=case,
        answer=answer.text,
        retrieved_sources=retrieved,
        retrieval=retrieval,
        scores=scores,
        error=error,
    )


def run_evaluation(
    cases: Sequence[EvalCase],
    top_k: int | None = None,
    judge: bool = True,
    answer_fn: AnswerFn = answer_question,
) -> EvalReport:
    """Evaluate every case and return the scored report."""
    if not cases:
        raise ValueError("No evaluation cases were provided.")
    logger.info("Evaluating %d case(s) (judge=%s)", len(cases), judge)
    results = [evaluate_case(c, top_k=top_k, judge=judge, answer_fn=answer_fn) for c in cases]
    return EvalReport(results=results, generated_at=datetime.now(UTC))
