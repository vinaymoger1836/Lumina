"""CLI to copy an existing collection into one that supports hybrid retrieval.

    python scripts/migrate_hybrid.py --target lumina_docs_hybrid

Qdrant cannot add a sparse vector to a collection after the fact — the request
fails with "Not existing vector name". So enabling hybrid search on a knowledge
base built before it means creating a new collection that declares both vectors
and copying the points across, computing each chunk's lexical vector from the
`text` payload already stored alongside it. No re-ingestion, no re-embedding.

The source collection is left untouched, so the switch is a config change
(`QDRANT_COLLECTION`) that can be rolled back.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow `import app...` when this file is run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qdrant_client.http import models as qmodels  # noqa: E402

from app.config import ConfigError, settings  # noqa: E402
from app.logging_config import configure_logging  # noqa: E402
from app.rag.sparse import encode_document  # noqa: E402
from app.rag.vectorstore import ensure_collection, get_client  # noqa: E402

logger = logging.getLogger(__name__)


def _dense_vector(raw: object) -> list[float] | None:
    """Pull the dense vector out of a scrolled point, named or unnamed."""
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        # "" is the unnamed dense vector; skip any sparse entries.
        value = raw.get("")
        if isinstance(value, list):
            return value
    return None


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy a collection into a hybrid-capable one."
    )
    parser.add_argument(
        "--source",
        default=settings.qdrant_collection,
        help="Collection to copy from (default: the configured collection).",
    )
    parser.add_argument(
        "--target", required=True, help="Collection to create and copy into."
    )
    parser.add_argument(
        "--batch", type=int, default=256, help="Points per scroll/upsert batch."
    )
    return parser.parse_args(argv)


def migrate(source: str, target: str, batch: int) -> int:
    """Copy every point from `source` into `target`, adding lexical vectors."""
    client = get_client()
    if not client.collection_exists(source):
        raise ConfigError(f"Source collection '{source}' does not exist.")
    if source == target:
        raise ConfigError("Source and target must differ; Qdrant cannot alter in place.")

    ensure_collection(target)  # creates it with both dense and sparse vectors

    copied = 0
    skipped = 0
    offset = None
    while True:
        records, offset = client.scroll(
            collection_name=source,
            limit=batch,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )
        points = []
        for r in records:
            dense = _dense_vector(r.vector)
            payload = r.payload or {}
            if dense is None:
                # Nothing to carry over: without the dense vector the point
                # cannot be searched, and re-embedding here would be a different
                # (much slower) job than a copy.
                logger.warning("Skipping point %s: no dense vector", r.id)
                skipped += 1
                continue
            points.append(
                qmodels.PointStruct(
                    id=r.id,
                    vector={
                        "": dense,
                        settings.sparse_vector_name: encode_document(
                            payload.get("text", "")
                        ),
                    },
                    payload=payload,
                )
            )
        if points:
            client.upsert(collection_name=target, points=points)
            copied += len(points)
            print(f"  copied {copied} point(s)…")
        if offset is None:
            break

    if skipped:
        print(f"! Skipped {skipped} point(s) with no dense vector.")
    return copied


def main(argv: list[str] | None = None) -> int:
    """Run the migration and report what to change afterwards."""
    configure_logging()
    args = _parse_args(argv)

    print(f"Copying '{args.source}' -> '{args.target}' (adding lexical vectors)")
    try:
        copied = migrate(args.source, args.target, args.batch)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI boundary: report, don't traceback
        print(f"Migration failed: {exc}", file=sys.stderr)
        return 1

    print(f"\nDone — {copied} point(s) in '{args.target}'.")
    print(f"Set QDRANT_COLLECTION={args.target} to start using it.")
    print(f"'{args.source}' is unchanged, so you can switch back at any time.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
