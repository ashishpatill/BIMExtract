"""Resolve document paths/URLs and extract text with graceful fallbacks."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)


class DocumentLoadError(Exception):
    """Raised when a document cannot be loaded or parsed."""


def _is_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _download_to_temp(url: str) -> Path:
    try:
        with httpx.Client(timeout=60.0, follow_redirects=True) as client:
            response = client.get(url)
            response.raise_for_status()
    except httpx.HTTPError as exc:
        raise DocumentLoadError(f"Failed to download document: {exc}") from exc

    suffix = Path(urlparse(url).path).suffix or ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(response.content)
        return Path(tmp.name)


def _extract_pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentLoadError("pypdf is not installed") from exc

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise DocumentLoadError(f"Corrupt or unreadable PDF: {exc}") from exc

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise DocumentLoadError(f"Encrypted PDF cannot be read: {exc}") from exc

    pages: list[str] = []
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if text.strip():
            pages.append(text.strip())

    if not pages:
        raise DocumentLoadError("PDF contains no extractable text")

    return "\n".join(pages)


def _extract_plain_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1", errors="replace")


def load_document_text(doc_path: str, text_content: str = "") -> tuple[str, dict]:
    """Load document text from URL/path or fall back to inline content.

    Returns (text, metadata) where metadata includes source and loader used.
    """
    source = doc_path or "inline"
    metadata: dict = {"source": source}

    if text_content.strip():
        metadata["loader"] = "inline"
        return text_content.strip(), metadata

    if not doc_path:
        raise DocumentLoadError("No document path or text content provided")

    local_path: Path | None = None
    temp_path: Path | None = None

    try:
        if _is_url(doc_path):
            temp_path = _download_to_temp(doc_path)
            local_path = temp_path
            metadata["loader"] = "url"
            metadata["resolved_path"] = str(temp_path)
        else:
            local_path = Path(doc_path)
            if not local_path.exists():
                raise DocumentLoadError(f"Document not found: {doc_path}")
            metadata["loader"] = "local"

        suffix = local_path.suffix.lower()
        if suffix == ".pdf":
            text = _extract_pdf_text(local_path)
            metadata["format"] = "pdf"
            return text, metadata

        if suffix in {".txt", ".md", ".json"}:
            text = _extract_plain_text(local_path)
            metadata["format"] = suffix.lstrip(".")
            return text.strip(), metadata

        # Unknown extension — attempt PDF then plain text.
        try:
            text = _extract_pdf_text(local_path)
            metadata["format"] = "pdf"
            return text, metadata
        except DocumentLoadError:
            text = _extract_plain_text(local_path)
            metadata["format"] = "text"
            return text.strip(), metadata
    finally:
        if temp_path and temp_path.exists():
            try:
                os.unlink(temp_path)
            except OSError:
                logger.warning("Failed to remove temp file %s", temp_path)
