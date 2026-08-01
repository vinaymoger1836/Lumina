"""Lexical (sparse) vectors for the keyword half of hybrid retrieval.

Dense embeddings compress meaning, so they reliably miss literal strings: error
codes, version numbers, surnames, acronyms that appear a handful of times. A
sparse vector keeps the words themselves, one dimension per term, so a chunk can
be found by either route and the two rankings fused.

Two deliberate choices worth knowing:

* **Term indices are CRC32 hashes, not Python's `hash()`.** `hash()` is salted
  per process, so vectors written by the ingest worker would be unreadable by
  the API process. CRC32 is stable across processes, machines and releases.
* **IDF is applied by Qdrant, not here.** The sparse column is declared with
  `Modifier.IDF`, so the server weights each term by how rare it is across the
  whole collection — a corpus-wide statistic this module cannot see while
  encoding one chunk at a time.
"""

from __future__ import annotations

import re
from zlib import crc32

from qdrant_client.http import models as qmodels

# BM25's term-frequency saturation constant: the 6th mention of a word says much
# less than the 2nd. The length-normalisation term (b) is skipped because the
# splitter already emits near-uniform chunks, so there is little length to
# normalise away.
_K1 = 1.5

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Words carrying no retrieval signal; dropping them keeps the vectors small and
# stops every chunk from matching every query on "the".
_STOPWORDS = frozenset(
    """
    a an and are as at be been but by can could did do does for from had has have
    he her his how i if in into is it its me my no not of on or our so some such
    than that the their them then there these they this those to too us was we
    were what when where which who why will with would you your
    """.split()
)


def _stem(token: str) -> str:
    """Trim the few word endings that cause the most obvious query/document misses.

    Deliberately not a real stemmer — no Porter, no extra dependency. It exists
    so "limitations" in a chunk still matches "limitation" in a question, and it
    never shortens a token below four characters, where over-stemming starts
    merging unrelated words.
    """
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("es") and token[-3] in "sxzh":
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    if len(token) > 6 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 5 and token.endswith("ed"):
        return token[:-2]
    return token


def tokenize(text: str) -> list[str]:
    """Split text into the normalised terms used as sparse dimensions."""
    tokens = _TOKEN_RE.findall(text.lower())
    return [_stem(t) for t in tokens if len(t) > 1 and t not in _STOPWORDS]


def _term_index(token: str) -> int:
    """Map a term to its sparse dimension, stably across processes and runs."""
    # Masked to 31 bits: Qdrant indices are unsigned 32-bit, and staying clear of
    # the sign bit avoids any signedness surprises in transport.
    return crc32(token.encode("utf-8")) & 0x7FFFFFFF


def _counts(text: str) -> dict[int, int]:
    """Count term occurrences per sparse dimension."""
    counts: dict[int, int] = {}
    for token in tokenize(text):
        index = _term_index(token)
        counts[index] = counts.get(index, 0) + 1
    return counts


def encode_document(text: str) -> qmodels.SparseVector:
    """Encode a chunk into a sparse vector of saturated term frequencies."""
    counts = _counts(text)
    indices = list(counts)
    values = [(tf * (_K1 + 1)) / (tf + _K1) for tf in counts.values()]
    return qmodels.SparseVector(indices=indices, values=values)


def encode_query(text: str) -> qmodels.SparseVector:
    """Encode a query into a sparse vector weighting each distinct term equally.

    Repeating a word in a question is a quirk of phrasing, not a statement about
    importance, so query terms get a flat weight and let Qdrant's IDF decide
    which of them actually discriminate.
    """
    indices = list(_counts(text))
    return qmodels.SparseVector(indices=indices, values=[1.0] * len(indices))


def is_empty(vector: qmodels.SparseVector) -> bool:
    """True when a sparse vector has no terms and cannot be searched with."""
    return not vector.indices
