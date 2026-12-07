"""Document ingestion: PDF/URL -> text -> chunks -> embeddings -> Qdrant.

Entry points are `ingest_pdf` and `ingest_url`. Both validate their input,
split text into overlapping chunks, embed them locally, and upsert the vectors
into Qdrant with metadata used later for retrieval and citations.
"""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass
from urllib.parse import urlparse

import fitz  # PyMuPDF
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client.http import models as qmodels

from app.config import settings
from app.rag.embeddings import embed_texts
from app.rag.safe_fetch import FetchError, UnsafeURLError, fetch_public_page
from app.rag.sparse import encode_document
from app.rag.vectorstore import (
    delete_by_source,
    ensure_collection,
    get_client,
    supports_hybrid,
)

logger = logging.getLogger(__name__)

_PDF_MAGIC = b"%PDF-"
# Elements whose text is never part of the readable page: code, styling, and
# site chrome (menus, headers, footers, sidebars, forms) repeated on every page.
_NON_CONTENT_TAGS = (
    "script", "style", "noscript", "template", "svg", "head",
    "nav", "header", "footer", "aside", "form",
)
# Elements that start a new line in a rendered page. Text inside inline elements
# (links, <b>, footnote markers) must stay on its sentence's line, or the
# splitter sees "( / RAG / )" fragments instead of prose.
_BLOCK_TAGS = (
    "p", "div", "section", "article", "main", "li", "ul", "ol", "dl", "dt", "dd",
    "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote", "table", "tr",
    "figcaption", "caption",
)


class IngestionError(ValueError):
    """Raised when input is invalid or yields no usable text."""


@dataclass(frozen=True)
class IngestResult:
    """Summary of one ingestion run."""

    source: str
    source_type: str  # "pdf" | "url"
    title: str
    chunks: int
    # PDF pages with no text layer (typically scanned images) that were skipped.
    skipped_pages: int = 0


def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def _validate_pdf(data: bytes, filename: str) -> None:
    """Reject non-PDF or oversized uploads with a clear message."""
    if not filename.lower().endswith(".pdf"):
        raise IngestionError(f"'{filename}' is not a .pdf file.")
    size_mb = len(data) / (1024 * 1024)
    if size_mb > settings.max_upload_mb:
        raise IngestionError(
            f"File is {size_mb:.1f} MB; limit is {settings.max_upload_mb} MB."
        )
    if not data.startswith(_PDF_MAGIC):
        raise IngestionError(f"'{filename}' does not look like a valid PDF.")


def _validate_url(url: str) -> str:
    """Validate and normalise an http(s) URL."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise IngestionError(f"'{url}' is not a valid http(s) URL.")
    return parsed.geturl()


def _extract_pdf_pages(data: bytes) -> tuple[list[tuple[int, str]], int]:
    """Return (page_number, text) for each page with text, plus the empty-page count."""
    pages: list[tuple[int, str]] = []
    empty = 0
    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            for i, page in enumerate(doc, start=1):
                text = page.get_text("text").strip()
                if text:
                    pages.append((i, text))
                else:
                    empty += 1
    except Exception as exc:  # PyMuPDF raises various low-level errors
        raise IngestionError(f"Failed to parse PDF: {exc}") from exc
    if not pages:
        raise IngestionError(
            "No extractable text found: the PDF looks scanned (images only) or empty. "
            "Run it through OCR first so it has a text layer."
        )
    return pages, empty


def _html_to_text(body: bytes, charset: str | None) -> tuple[str, str | None]:
    """Return (readable text, <title>) from an HTML document."""
    soup = BeautifulSoup(body, "html.parser", from_encoding=charset)
    title = soup.title.get_text(strip=True) if soup.title else None
    for tag in soup(_NON_CONTENT_TAGS):
        tag.decompose()
    for br in soup("br"):
        br.replace_with("\n")
    for block in soup(_BLOCK_TAGS):
        block.insert_before("\n")
        block.insert_after("\n")
    lines = (
        re.sub(r"[ \t\xa0]+", " ", line).strip() for line in soup.get_text().splitlines()
    )
    # Collapse the runs of blank lines left behind by layout markup.
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return text, title or None


def _upsert(
    *,
    texts: list[str],
    source: str,
    source_type: str,
    title: str,
    pages: list[int | None],
) -> int:
    """Embed chunks and upsert them into Qdrant. Returns the chunk count.

    Re-ingesting the same source replaces its chunks rather than duplicating
    them: we delete any prior chunks for this `source` before upserting.
    """
    collection = ensure_collection()
    delete_by_source(source, collection)
    vectors = embed_texts(texts)
    hybrid = supports_hybrid(collection)
    points = [
        qmodels.PointStruct(
            id=str(uuid.uuid4()),
            # Dense-only collections take a bare vector; hybrid ones take the map
            # form, where "" addresses the unnamed dense vector.
            vector=(
                {
                    "": vector,
                    settings.sparse_vector_name: encode_document(text),
                }
                if hybrid
                else vector
            ),
            payload={
                "text": text,
                "source": source,
                "source_type": source_type,
                "title": title,
                "chunk_index": idx,
                "page": page,
            },
        )
        for idx, (text, vector, page) in enumerate(zip(texts, vectors, pages, strict=True))
    ]
    get_client().upsert(collection_name=collection, points=points)
    logger.info(
        "Upserted %d chunks from '%s' into '%s' (hybrid=%s)",
        len(points),
        source,
        collection,
        hybrid,
    )
    return len(points)


def ingest_pdf(data: bytes, filename: str) -> IngestResult:
    """Ingest a PDF (raw bytes) and return an ingestion summary."""
    _validate_pdf(data, filename)
    pages, skipped = _extract_pdf_pages(data)
    if skipped:
        logger.warning(
            "'%s': %d page(s) had no text layer (scanned?) and were skipped",
            filename,
            skipped,
        )
    splitter = _splitter()

    texts: list[str] = []
    page_nums: list[int | None] = []
    for page_num, page_text in pages:
        for chunk in splitter.split_text(page_text):
            texts.append(chunk)
            page_nums.append(page_num)

    if not texts:
        raise IngestionError(f"'{filename}' produced no chunks after splitting.")

    count = _upsert(
        texts=texts,
        source=filename,
        source_type="pdf",
        title=filename,
        pages=page_nums,
    )
    return IngestResult(
        source=filename,
        source_type="pdf",
        title=filename,
        chunks=count,
        skipped_pages=skipped,
    )


def ingest_url(url: str) -> IngestResult:
    """Ingest the readable text of a public web page and return a summary."""
    clean_url = _validate_url(url)
    try:
        page = fetch_public_page(clean_url)
    except UnsafeURLError as exc:
        raise IngestionError(str(exc)) from exc
    except FetchError as exc:
        raise IngestionError(f"Failed to fetch '{clean_url}': {exc}") from exc

    if page.content_type.startswith("text/plain"):
        full_text = page.body.decode(page.charset or "utf-8", errors="replace").strip()
        title = clean_url
    else:
        full_text, html_title = _html_to_text(page.body, page.charset)
        title = html_title or clean_url
    if not full_text:
        raise IngestionError(f"No readable text found at '{clean_url}'.")

    chunks = _splitter().split_text(full_text)
    if not chunks:
        raise IngestionError(f"'{clean_url}' produced no chunks after splitting.")

    count = _upsert(
        texts=chunks,
        source=clean_url,
        source_type="url",
        title=title,
        pages=[None] * len(chunks),
    )
    return IngestResult(source=clean_url, source_type="url", title=title, chunks=count)
