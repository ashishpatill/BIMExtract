"""Tests for document loading and BIMIndex handoff."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.pipeline.document_loader import DocumentLoadError, load_document_text
from src.pipeline.index_client import chunks_to_documents, index_chunks


def test_load_inline_text_skips_path() -> None:
    text, meta = load_document_text("", "Hello world")
    assert text == "Hello world"
    assert meta["loader"] == "inline"


def test_load_missing_path_raises() -> None:
    with pytest.raises(DocumentLoadError):
        load_document_text("/no/such/file.pdf")


def test_chunks_to_documents_skips_empty() -> None:
    docs = chunks_to_documents(
        [
            {"id": "a", "content": "Revenue grew"},
            {"id": "b", "content": ""},
        ],
        source="demo.pdf",
    )
    assert len(docs) == 1
    assert docs[0]["title"] == "a"
    assert "Revenue" in docs[0]["body"]


@patch("src.pipeline.index_client.httpx.Client")
def test_index_chunks_posts_to_bimindex(mock_client_cls: MagicMock) -> None:
    mock_response = MagicMock()
    mock_response.json.return_value = {"status": "ok", "indexed": 1}
    mock_response.raise_for_status.return_value = None

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.post.return_value = mock_response
    mock_client_cls.return_value = mock_client

    result = index_chunks([{"id": "c0", "content": "Fire rating is 2 hours"}], base_url="http://index:8001")
    assert result["indexed"] == 1
    mock_client.post.assert_called_once()
    args, kwargs = mock_client.post.call_args
    assert args[0] == "http://index:8001/ingest"
    assert kwargs["json"]["documents"][0]["body"].startswith("Fire rating")


def test_load_plain_text_file(tmp_path: Path) -> None:
    doc = tmp_path / "notes.txt"
    doc.write_text("Line one\nLine two\n", encoding="utf-8")
    text, meta = load_document_text(str(doc))
    assert "Line one" in text
    assert meta["format"] == "txt"
