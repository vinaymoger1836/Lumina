"""CLI to evaluate the RAG pipeline against a golden question set.

    python scripts/run_eval.py --dataset eval/dataset.json --out eval/report.md

The documents a dataset expects must already be ingested; the run starts with a
preflight that names any missing ones, since a knowledge base that lost a
document reads exactly like a retrieval regression.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow `import app...` when this file is run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import ConfigError  # noqa: E402
from app.eval.dataset import DatasetError, load_dataset  # noqa: E402
from app.eval.harness import run_evaluation  # noqa: E402
from app.logging_config import configure_logging  # noqa: E402
from app.rag.vectorstore import list_documents  # noqa: E402

logger = logging.getLogger(__name__)


def _preflight(expected: set[str]) -> None:
    """Warn about documents the dataset expects but the knowledge base lacks."""
    if not expected:
        return
    try:
        present = {d.source for d in list_documents()}
    except Exception as exc:  # noqa: BLE001 - advisory only, never blocks the run
        print(f"! Could not read the knowledge base for preflight: {exc}")
        return
    missing = {
        e for e in expected if not any(p == e or p.endswith(e) for p in present)
    }
    if missing:
        print("! Not ingested (retrieval metrics will score 0 for these):")
        for m in sorted(missing):
            print(f"    - {m}")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the Lumina RAG pipeline.")
    parser.add_argument(
        "--dataset", default="eval/dataset.json", help="Path to the golden question set."
    )
    parser.add_argument("--out", help="Write the Markdown report to this path.")
    parser.add_argument(
        "--top-k", type=int, default=None, help="Chunks to retrieve per question."
    )
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help="Skip LLM grading; report retrieval metrics only (free and fast).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the evaluation and print the aggregate scores."""
    configure_logging()
    args = _parse_args(argv)

    try:
        cases = load_dataset(args.dataset)
    except DatasetError as exc:
        print(f"Dataset error: {exc}", file=sys.stderr)
        return 2

    print(f"Loaded {len(cases)} case(s) from {args.dataset}")
    _preflight({s for c in cases for s in c.expected_sources})

    try:
        report = run_evaluation(cases, top_k=args.top_k, judge=not args.no_judge)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 3

    print("\nAggregate scores")
    for name, value in report.aggregate().items():
        print(f"  {name:<22} {value:.3f}")

    failures = report.failures
    if failures:
        print(f"\n{len(failures)} case(s) errored:")
        for r in failures:
            print(f"  - {r.case.question[:70]}: {r.error}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.to_markdown(), encoding="utf-8")
        print(f"\nReport written to {out_path}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
