"""Fetch a user-supplied web page without letting it reach private networks.

URL ingestion is a server-side request on behalf of whoever typed the URL. Left
unchecked, `http://169.254.169.254/...` (cloud metadata), `http://localhost:5678`
(n8n) or any RFC 1918 address would be fetched, chunked, stored and then
readable through ordinary Q&A — a server-side request forgery (SSRF) with a
built-in exfiltration channel.

Every hop is therefore checked, including redirect targets (a public URL can
302 to an internal one): http(s) only, default ports only, no embedded
credentials, and every address the hostname resolves to must be globally
routable. Responses are size-capped and must be HTML or plain text.

Residual risk: the hostname is resolved once for the check and again by the
HTTP client when it connects, so a DNS-rebinding attacker controlling a domain's
resolver could in principle answer differently the second time.
"""

from __future__ import annotations

import ipaddress
import logging
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

import requests

logger = logging.getLogger(__name__)

USER_AGENT = "Lumina/0.1 research-agent"
MAX_REDIRECTS = 5
MAX_BYTES = 5 * 1024 * 1024
TIMEOUT_SECONDS = (5, 20)  # (connect, read)
_ALLOWED_PORTS = {None, 80, 443}
_ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")


class UnsafeURLError(ValueError):
    """Raised when a URL, or a redirect it leads to, targets a disallowed host."""


class FetchError(RuntimeError):
    """Raised when a permitted URL cannot be fetched or returns unusable content."""


@dataclass(frozen=True)
class FetchedPage:
    """A successfully fetched page."""

    url: str  # final URL after redirects
    content_type: str
    body: bytes
    charset: str | None  # only if the server declared one; else let the parser sniff


def _resolve(host: str) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """Resolve a hostname (or literal IP) to every address it maps to."""
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise FetchError(f"Could not resolve host '{host}'.") from exc
    addresses = []
    for info in infos:
        raw = info[4][0].split("%", 1)[0]  # strip any IPv6 zone id
        addresses.append(ipaddress.ip_address(raw))
    return addresses


def _is_public(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True only for globally routable unicast addresses."""
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return address.is_global and not address.is_multicast


def check_url_is_public(url: str) -> None:
    """Raise UnsafeURLError unless `url` may be fetched from this server."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise UnsafeURLError(f"'{url}' is not an http(s) URL.")
    if parsed.username or parsed.password:
        raise UnsafeURLError("URLs with embedded credentials are not allowed.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise UnsafeURLError(f"'{url}' has an invalid port.") from exc
    if port not in _ALLOWED_PORTS:
        raise UnsafeURLError(f"Port {port} is not allowed; use a standard web port.")

    addresses = _resolve(parsed.hostname)
    # Reject if ANY record is private: otherwise a host with one public and one
    # private record could be connected to via the private one.
    blocked = [a for a in addresses if not _is_public(a)]
    if not addresses or blocked:
        logger.warning("Blocked fetch of '%s' (resolves to %s)", url, blocked or "nothing")
        raise UnsafeURLError(
            f"'{parsed.hostname}' resolves to a private or reserved address; "
            "only public web pages can be ingested."
        )


def _declared_charset(content_type: str) -> str | None:
    """Return the charset parameter of a Content-Type header, if present."""
    for part in content_type.split(";")[1:]:
        key, _, value = part.strip().partition("=")
        if key.lower() == "charset" and value:
            return value.strip().strip('"')
    return None


def _read_capped(response: requests.Response) -> bytes:
    """Read the body, refusing anything larger than MAX_BYTES."""
    declared = response.headers.get("Content-Length")
    if declared and declared.isdigit() and int(declared) > MAX_BYTES:
        raise FetchError(f"Page is larger than the {MAX_BYTES // (1024 * 1024)} MB limit.")
    body = bytearray()
    for chunk in response.iter_content(chunk_size=64 * 1024):
        body.extend(chunk)
        if len(body) > MAX_BYTES:
            raise FetchError(f"Page is larger than the {MAX_BYTES // (1024 * 1024)} MB limit.")
    return bytes(body)


def fetch_public_page(url: str) -> FetchedPage:
    """Fetch `url`, validating it and every redirect hop, and return its text."""
    current = url
    with requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        for _ in range(MAX_REDIRECTS + 1):
            check_url_is_public(current)
            try:
                response = session.get(
                    current, allow_redirects=False, stream=True, timeout=TIMEOUT_SECONDS
                )
            except requests.RequestException as exc:
                raise FetchError(f"Request to '{current}' failed: {exc}") from exc

            with response:
                if response.is_redirect:
                    location = response.headers.get("Location", "")
                    current = urljoin(current, location)
                    logger.debug("Following redirect to %s", current)
                    continue
                if response.status_code >= 400:
                    raise FetchError(f"'{current}' returned HTTP {response.status_code}.")

                content_type = response.headers.get("Content-Type", "").lower()
                if not content_type.startswith(_ALLOWED_CONTENT_TYPES):
                    raise FetchError(
                        f"'{current}' is '{content_type or 'unknown'}', not a web page."
                    )
                return FetchedPage(
                    url=current,
                    content_type=content_type,
                    body=_read_capped(response),
                    charset=_declared_charset(content_type),
                )

    raise FetchError(f"Too many redirects (more than {MAX_REDIRECTS}).")
