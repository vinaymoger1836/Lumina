"""Tests for SSRF-safe URL fetching and HTML text extraction (no real network)."""

from __future__ import annotations

import socket
from collections.abc import Iterator
from typing import Any

import pytest

from app.rag import ingest, safe_fetch
from app.rag.ingest import IngestionError, _html_to_text
from app.rag.safe_fetch import (
    FetchError,
    UnsafeURLError,
    check_url_is_public,
    fetch_public_page,
)

_PUBLIC = "93.184.216.34"


def _fake_dns(monkeypatch: pytest.MonkeyPatch, table: dict[str, list[str]]) -> None:
    """Make getaddrinfo answer from `table` (host -> addresses)."""

    def getaddrinfo(host: str, *_: Any, **__: Any) -> list[tuple]:
        if host not in table:
            raise socket.gaierror("unknown host")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0)) for ip in table[host]]

    monkeypatch.setattr(safe_fetch.socket, "getaddrinfo", getaddrinfo)


class _FakeResponse:
    def __init__(
        self, status: int = 200, headers: dict[str, str] | None = None, body: bytes = b""
    ) -> None:
        self.status_code = status
        self.headers = headers or {}
        self._body = body

    @property
    def is_redirect(self) -> bool:
        return self.status_code in {301, 302, 303, 307, 308} and "Location" in self.headers

    def iter_content(self, chunk_size: int) -> Iterator[bytes]:
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i : i + chunk_size]

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_: object) -> None:
        return None


def _fake_http(monkeypatch: pytest.MonkeyPatch, routes: dict[str, _FakeResponse]) -> list[str]:
    """Serve `routes` (url -> response) from requests.Session.get; return the URLs hit."""
    hits: list[str] = []

    def get(self: Any, url: str, **kwargs: Any) -> _FakeResponse:
        assert kwargs["allow_redirects"] is False
        hits.append(url)
        return routes[url]

    monkeypatch.setattr(safe_fetch.requests.Session, "get", get)
    return hits


@pytest.mark.parametrize(
    "ip",
    ["127.0.0.1", "10.0.0.5", "172.16.3.4", "192.168.1.1", "169.254.169.254", "0.0.0.0"],
)
def test_private_and_metadata_addresses_blocked(
    monkeypatch: pytest.MonkeyPatch, ip: str
) -> None:
    _fake_dns(monkeypatch, {"evil.example": [ip]})
    with pytest.raises(UnsafeURLError):
        check_url_is_public("http://evil.example/")


def test_mixed_public_and_private_records_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_dns(monkeypatch, {"mixed.example": [_PUBLIC, "10.0.0.1"]})
    with pytest.raises(UnsafeURLError):
        check_url_is_public("https://mixed.example/")


@pytest.mark.parametrize(
    "url",
    [
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://127.0.0.1/",
        "http://localhost/",
    ],
)
def test_literal_loopback_hosts_blocked(url: str) -> None:
    with pytest.raises(UnsafeURLError):
        check_url_is_public(url)


@pytest.mark.parametrize(
    "url",
    ["http://user:pw@site.example/", "http://site.example:5678/", "ftp://site.example/"],
)
def test_credentials_ports_and_schemes_rejected(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    _fake_dns(monkeypatch, {"site.example": [_PUBLIC]})
    with pytest.raises(UnsafeURLError):
        check_url_is_public(url)


def test_public_host_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_dns(monkeypatch, {"site.example": [_PUBLIC]})
    check_url_is_public("https://site.example/page")


def test_redirect_to_internal_address_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_dns(monkeypatch, {"site.example": [_PUBLIC], "meta.internal": ["169.254.169.254"]})
    hits = _fake_http(
        monkeypatch,
        {
            "https://site.example/a": _FakeResponse(
                302, {"Location": "http://meta.internal/latest/meta-data/"}
            )
        },
    )
    with pytest.raises(UnsafeURLError):
        fetch_public_page("https://site.example/a")
    assert hits == ["https://site.example/a"]  # the internal URL was never requested


def test_relative_redirect_followed(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_dns(monkeypatch, {"site.example": [_PUBLIC]})
    _fake_http(
        monkeypatch,
        {
            "https://site.example/a": _FakeResponse(301, {"Location": "/b"}),
            "https://site.example/b": _FakeResponse(
                200, {"Content-Type": "text/html; charset=utf-8"}, b"<p>hi</p>"
            ),
        },
    )
    page = fetch_public_page("https://site.example/a")
    assert page.url == "https://site.example/b"
    assert page.charset == "utf-8"
    assert page.body == b"<p>hi</p>"


def test_redirect_loop_gives_up(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_dns(monkeypatch, {"site.example": [_PUBLIC]})
    _fake_http(monkeypatch, {"https://site.example/a": _FakeResponse(302, {"Location": "/a"})})
    with pytest.raises(FetchError, match="redirects"):
        fetch_public_page("https://site.example/a")


def test_oversized_and_non_html_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_dns(monkeypatch, {"site.example": [_PUBLIC]})
    monkeypatch.setattr(safe_fetch, "MAX_BYTES", 10)
    _fake_http(
        monkeypatch,
        {
            "https://site.example/big": _FakeResponse(
                200, {"Content-Type": "text/html"}, b"x" * 50
            ),
            "https://site.example/img": _FakeResponse(200, {"Content-Type": "image/png"}),
        },
    )
    with pytest.raises(FetchError, match="larger"):
        fetch_public_page("https://site.example/big")
    with pytest.raises(FetchError, match="not a web page"):
        fetch_public_page("https://site.example/img")


def test_ingest_url_surfaces_block_as_ingestion_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_dns(monkeypatch, {"evil.example": ["10.1.2.3"]})
    monkeypatch.setattr(
        ingest, "_upsert", lambda **_: pytest.fail("blocked URL must not be stored")
    )
    with pytest.raises(IngestionError, match="private or reserved"):
        ingest.ingest_url("http://evil.example/")


def test_html_to_text_strips_scripts_and_finds_title() -> None:
    html = (
        b"<html><head><title> My Page </title><style>p{}</style></head>"
        b"<body><script>alert(1)</script><h1>Heading</h1>\n\n\n\n"
        b"<p>Body&nbsp;text   here</p></body></html>"
    )
    text, title = _html_to_text(html, None)
    assert title == "My Page"
    assert "alert" not in text and "p{}" not in text
    assert "Heading" in text and "Body text here" in text
    assert "\n\n\n" not in text


def test_html_to_text_honours_meta_charset() -> None:
    html = '<meta charset="utf-8"><p>naïve café</p>'.encode()
    text, _ = _html_to_text(html, None)
    assert text == "naïve café"
