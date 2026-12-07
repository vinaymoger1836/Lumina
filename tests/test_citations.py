"""Tests for normalizing model citation markers to the app's [n] style."""

from __future__ import annotations

import pytest

from app.citations import normalize_citation_stream, normalize_citations


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Mendeleev【1†63】.", "Mendeleev[1]."),
        ("cell”【1†p.1】.", "cell”[1]."),
        ("a【1†L63-L64】 b【2†L1-L4】", "a[1] b[2]"),
        ("both【1】【3†x】", "both[1][3]"),
        ("already [1] fine", "already [1] fine"),
        ("not a cite【note】", "not a cite【note】"),
    ],
)
def test_normalize_citations(raw: str, expected: str) -> None:
    assert normalize_citations(raw) == expected


def test_stream_marker_split_across_tokens() -> None:
    parts = ["ATP is the energy currency", "【", "1†", "p.1", "】", ". Done"]
    assert "".join(normalize_citation_stream(parts)) == "ATP is the energy currency[1]. Done"


def test_stream_does_not_hold_text_without_markers() -> None:
    parts = ["Hello ", "world"]
    assert list(normalize_citation_stream(parts)) == ["Hello ", "world"]


def test_stream_releases_unclosed_bracket() -> None:
    parts = ["odd 【 bracket", " " + "x" * 80]
    assert "".join(normalize_citation_stream(parts)) == "odd 【 bracket " + "x" * 80


def test_stream_flushes_trailing_unclosed_bracket() -> None:
    assert "".join(normalize_citation_stream(["end 【1†"])) == "end 【1†"
