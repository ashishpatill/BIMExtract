"""Tests for KV-cache materialization in the ingest pipeline."""

from __future__ import annotations

from pathlib import Path

from src.pipeline.kv_cache import materialize_chunk_kv_cache


def test_materialize_chunk_kv_cache_produces_states(tmp_path: Path) -> None:
    chunks = [
        {"id": "node_0", "content": "[Source: demo.pdf] Revenue grew", "original_content": "Revenue grew"},
        {"id": "node_1", "content": "[Source: demo.pdf] Margins improved", "original_content": "Margins improved"},
    ]
    result = materialize_chunk_kv_cache(chunks, output_dir=str(tmp_path), persist=True)

    assert len(result["cached_states"]) == 2
    assert result["cached_states"][0]["status"] == "materialized"
    assert result["cache_file"] is not None
    assert Path(result["cache_file"]).exists()


def test_materialize_empty_chunks() -> None:
    result = materialize_chunk_kv_cache([])
    assert result["cached_states"] == []
    assert result["cache_file"] is None
