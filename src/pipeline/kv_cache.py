"""Inverse-HyDE + KV-cache materialization step for ingest pipeline."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from skills import SkillRegistry

logger = logging.getLogger(__name__)


def materialize_chunk_kv_cache(
    chunks: list[dict[str, Any]],
    *,
    output_dir: str = "./output",
    persist: bool = True,
) -> dict[str, Any]:
    """Run inverse_hyde → kv_cache_materialization on enriched chunks."""
    if not chunks:
        return {"synthetic_queries": [], "cached_states": [], "cache_file": None}

    registry = SkillRegistry()
    registry.discover()

    hyde_skill = registry.get("inverse_hyde")
    hyde_result = hyde_skill.run({"chunks": chunks})
    synthetic_queries = hyde_result.get("synthetic_queries") or []

    kv_input = [
        {
            "chunk_id": item.get("chunk_id") or item.get("id"),
            "chunk_content": item.get("chunk_content") or item.get("content", ""),
        }
        for item in synthetic_queries
    ]

    kv_skill = registry.get("kv_cache_materialization")
    kv_result = kv_skill.run({"queries": kv_input})
    cached_states = kv_result.get("cached_states") or []

    cache_file: str | None = None
    if persist and cached_states:
        cache_dir = Path(output_dir) / "kv_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        source = chunks[0].get("id", "document")
        cache_path = cache_dir / f"{source}_kv_cache.json"
        payload = {
            "synthetic_queries": synthetic_queries,
            "cached_states": cached_states,
        }
        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        cache_file = str(cache_path)
        logger.info("Persisted KV cache to %s", cache_file)

    return {
        "synthetic_queries": synthetic_queries,
        "cached_states": cached_states,
        "cache_file": cache_file,
    }
