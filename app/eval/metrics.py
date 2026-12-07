"""Metrics for RAG quality: deterministic retrieval scores + an LLM judge.

Retrieval is scored arithmetically from the chunks that came back, so those
numbers are exact and free. Generation quality (faithfulness, relevance,
correctness) has no closed form, so it is graded by the LLM itself against a
fixed rubric — the standard "LLM-as-judge" approach, run at temperature 0 so
repeat runs are comparable.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage

from app.llm import build_chat_model, describe_llm_failure

logger = logging.getLogger(__name__)


class JudgeError(RuntimeError):
    """Raised when the judge model fails or returns an unusable verdict."""


@dataclass(frozen=True)
class RetrievalMetrics:
    """How well retrieval found the documents a case expected."""

    hit_rate: float  # 1.0 if any expected document was retrieved at all
    precision: float  # fraction of retrieved chunks from an expected document
    reciprocal_rank: float  # 1/rank of the first expected document, 0.0 if absent


@dataclass(frozen=True)
class JudgeScores:
    """The judge's verdict on one answer, each score in [0, 1]."""

    faithfulness: float  # is every claim supported by the retrieved context?
    answer_relevance: float  # does it actually address the question?
    correctness: float | None  # agreement with ground truth, None if none given
    reasoning: str


def _matches(retrieved: str, expected: str) -> bool:
    """True if a retrieved source refers to the same document as an expected one.

    Exact match, or a suffix match so a dataset can name `report.pdf` while the
    stored source is a full path or URL ending in it.
    """
    r, e = retrieved.strip().lower(), expected.strip().lower()
    return bool(e) and (r == e or r.endswith(f"/{e}") or r.endswith(f"\\{e}"))


def retrieval_metrics(
    retrieved_sources: Sequence[str], expected_sources: Sequence[str]
) -> RetrievalMetrics:
    """Score retrieved chunk sources (in rank order) against the expected documents."""
    if not expected_sources:
        raise ValueError("retrieval_metrics requires at least one expected source.")

    flags = [
        any(_matches(src, exp) for exp in expected_sources) for src in retrieved_sources
    ]
    hits = sum(flags)
    first = next((i for i, ok in enumerate(flags, start=1) if ok), None)
    return RetrievalMetrics(
        hit_rate=1.0 if hits else 0.0,
        precision=hits / len(flags) if flags else 0.0,
        reciprocal_rank=1.0 / first if first else 0.0,
    )


_JUDGE_SYSTEM = (
    "You are a strict evaluator of retrieval-augmented answers. Score the answer "
    "on each metric from 0.0 to 1.0:\n"
    "- faithfulness: 1.0 if every claim in the answer is supported by the CONTEXT; "
    "0.0 if the answer asserts things the context does not contain.\n"
    "- answer_relevance: 1.0 if the answer directly addresses the QUESTION; "
    "0.0 if it is off-topic or evasive.\n"
    "- correctness: agreement with the REFERENCE answer; use null if no reference "
    "is provided.\n"
    "An honest 'I don't know' when the context lacks the answer is faithful "
    "(1.0) but not correct.\n"
    'Reply with ONLY a JSON object: {"faithfulness": <num>, "answer_relevance": '
    '<num>, "correctness": <num|null>, "reasoning": "<one sentence>"}'
)

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(raw: str) -> dict:
    """Pull the JSON verdict out of the judge's reply, tolerating stray prose/fences."""
    match = _JSON_OBJECT.search(raw or "")
    if not match:
        raise JudgeError(f"Judge returned no JSON object: {raw[:200]!r}")
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise JudgeError(f"Judge returned invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise JudgeError("Judge verdict was not a JSON object.")
    return payload


def _score(payload: dict, key: str, *, allow_none: bool = False) -> float | None:
    """Read one clamped [0, 1] score out of the judge's verdict."""
    value = payload.get(key)
    if value is None:
        if allow_none:
            return None
        raise JudgeError(f"Judge verdict is missing '{key}'.")
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError) as exc:
        raise JudgeError(f"Judge score '{key}' is not a number: {value!r}") from exc


def parse_verdict(raw: str, *, has_reference: bool) -> JudgeScores:
    """Turn the judge's raw reply into scores, clamping them into [0, 1]."""
    payload = _extract_json(raw)
    faithfulness = _score(payload, "faithfulness")
    relevance = _score(payload, "answer_relevance")
    correctness = _score(payload, "correctness", allow_none=True) if has_reference else None
    reasoning = str(payload.get("reasoning", "")).strip()
    # _score only returns None where allow_none was passed, so these are floats.
    return JudgeScores(
        faithfulness=float(faithfulness),
        answer_relevance=float(relevance),
        correctness=correctness,
        reasoning=reasoning,
    )


def judge_answer(
    question: str,
    answer: str,
    contexts: Sequence[str],
    ground_truth: str | None = None,
) -> JudgeScores:
    """Grade one answer against its retrieved context and optional reference answer."""
    context_block = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, start=1))
    reference = ground_truth or "(none provided)"
    prompt = (
        f"QUESTION:\n{question}\n\n"
        f"CONTEXT:\n{context_block or '(no context retrieved)'}\n\n"
        f"ANSWER:\n{answer}\n\n"
        f"REFERENCE:\n{reference}\n\n"
        "Verdict:"
    )
    try:
        response = build_chat_model(temperature=0.0).invoke(
            [SystemMessage(content=_JUDGE_SYSTEM), HumanMessage(content=prompt)]
        )
    except Exception as exc:  # noqa: BLE001 - reported per case, never aborts the run
        logger.error("Judge model call failed: %s", exc)
        raise JudgeError(describe_llm_failure(exc, "The judge model")) from exc

    content = response.content if isinstance(response.content, str) else str(response.content)
    return parse_verdict(content, has_reference=bool(ground_truth))
