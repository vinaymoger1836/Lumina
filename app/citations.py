"""Normalize the citation markers models emit into the app's `[n]` style.

The prompts ask for bracketed numbers (`[1]`), but gpt-oss models sometimes
fall back to their training format, `【1†L63-L64】` or `【1†p.1】`, which would
show up verbatim in the UI. Rewriting the output is deterministic, whereas
prompting alone is not.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

_MARKER = re.compile(r"【\s*(\d+)\s*(?:†[^】]*)?】")
_OPEN = "【"
# An opening bracket with no close within this many characters is not a citation
# marker, so stop holding it back from the stream.
_MAX_MARKER_LEN = 64


def normalize_citations(text: str) -> str:
    """Rewrite `【n†…】` citation markers as `[n]`."""
    return _MARKER.sub(r"[\1]", text)


def normalize_citation_stream(parts: Iterable[str]) -> Iterator[str]:
    """Normalize citations in streamed text, where a marker may span several parts."""
    pending = ""
    for part in parts:
        pending += part
        start = pending.rfind(_OPEN)
        if start != -1 and "】" not in pending[start:] and len(pending) - start < _MAX_MARKER_LEN:
            # Possibly an unfinished marker: emit what precedes it, hold the rest.
            ready, pending = pending[:start], pending[start:]
        else:
            ready, pending = pending, ""
        if ready:
            yield normalize_citations(ready)
    if pending:
        yield normalize_citations(pending)
