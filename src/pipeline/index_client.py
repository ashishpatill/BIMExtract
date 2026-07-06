"""POST extracted chunks to BIMIndex /ingest."""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx

logger = logging.getLogger(__name__)

BIMINDEX_URL = os.getenv("BIMINDEX_URL", "http://localhost:8001").rstrip("/")


def chunks_to_documents(
    chunks: list[dict[str, Any]],
    *,
    title_prefix: str = "chunk",
    source: str | None = None,
) -> list[dict[str, str]]:
    """Convert enriched chunks to BIMIndex ingest payload."""
    documents: list[dict[str, str]] = []
    for index, chunk in enumerate(chunks):
        body = chunk.get("content") or chunk.get("original_content") or chunk.get("text") or ""
        if not str(body).strip():
            continue
        doc_id = str(chunk.get("id") or f"{title_prefix}_{index}")
        title = str(chunk.get("title") or doc_id)
        doc: dict[str, str] = {"title": title, "body": str(body)}
        if source:
            doc["metadata"] = source
        documents.append(doc)
    return documents


def index_chunks(
    chunks: list[dict[str, Any]],
    *,
    base_url: str | None = None,
    source: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Index chunks in BIMIndex. Returns the ingest API response."""
    documents = chunks_to_documents(chunks, source=source)
    if not documents:
        return {"status": "skipped", "indexed": 0, "reason": "no non-empty chunks"}

    url = (base_url or BIMINDEX_URL).rstrip("/")
    endpoint = f"{url}/ingest"
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.post(endpoint, json={"documents": documents})
            response.raise_for_status()
            data = response.json()
            logger.info("Indexed %s chunk(s) via BIMIndex", data.get("indexed", len(documents)))
            return data
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text
        raise RuntimeError(f"BIMIndex ingest failed ({exc.response.status_code}): {detail}") from exc
    except httpx.RequestError as exc:
        raise RuntimeError(f"BIMIndex unreachable at {endpoint}: {exc}") from exc
