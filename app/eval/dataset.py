"""The golden question set the RAG pipeline is evaluated against.

A dataset is a JSON file of cases. Each case is a question, optionally with the
answer we expect (`ground_truth`) and the documents the answer should be found
in (`expected_sources`). Both are optional: without a ground truth the judge
still scores faithfulness and relevance, and without expected sources the
retrieval metrics are simply skipped.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class DatasetError(ValueError):
    """Raised when an evaluation dataset is missing or malformed."""


@dataclass(frozen=True)
class EvalCase:
    """One question to evaluate, with what a good answer would look like."""

    question: str
    ground_truth: str | None = None
    expected_sources: list[str] = field(default_factory=list)

    @property
    def has_expected_sources(self) -> bool:
        """True when this case can be scored on retrieval, not just generation."""
        return bool(self.expected_sources)


def _parse_case(raw: Any, index: int) -> EvalCase:
    """Validate one raw JSON case into an EvalCase."""
    if not isinstance(raw, dict):
        raise DatasetError(f"Case {index} must be an object, got {type(raw).__name__}.")

    question = str(raw.get("question", "")).strip()
    if not question:
        raise DatasetError(f"Case {index} is missing a non-empty 'question'.")

    ground_truth = raw.get("ground_truth")
    if ground_truth is not None:
        ground_truth = str(ground_truth).strip() or None

    sources = raw.get("expected_sources", [])
    if isinstance(sources, str):
        sources = [sources]
    if not isinstance(sources, list):
        raise DatasetError(f"Case {index}: 'expected_sources' must be a list.")

    return EvalCase(
        question=question,
        ground_truth=ground_truth,
        expected_sources=[str(s).strip() for s in sources if str(s).strip()],
    )


def parse_dataset(payload: Any) -> list[EvalCase]:
    """Validate a decoded dataset (either ``{"cases": [...]}`` or a bare list)."""
    cases_raw = payload.get("cases") if isinstance(payload, dict) else payload
    if not isinstance(cases_raw, list):
        raise DatasetError(
            "Dataset must be a JSON list of cases or an object with a 'cases' list."
        )
    if not cases_raw:
        raise DatasetError("Dataset contains no cases.")
    return [_parse_case(raw, i) for i, raw in enumerate(cases_raw, start=1)]


def load_dataset(path: str | Path) -> list[EvalCase]:
    """Load and validate an evaluation dataset from a JSON file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise DatasetError(f"Dataset file not found: {file_path}")
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"{file_path} is not valid JSON: {exc}") from exc
    return parse_dataset(payload)
