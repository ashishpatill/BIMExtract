"""Full ingest → page-index → enrich → KV-cache → BIMIndex pipeline."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable

from skills import SkillRegistry

from src.pipeline.document_loader import DocumentLoadError, load_document_text
from src.pipeline.index_client import index_chunks
from src.pipeline.kv_cache import materialize_chunk_kv_cache
from src.pipeline.runtime import prefer_ultra_pipeline

logger = logging.getLogger(__name__)


StatusCallback = Callable[[str], None]


async def _try_ultra_pipeline(doc_path: str, output_dir: str) -> dict[str, Any] | None:
    """Run ultra-cost-optimized pipeline when GPU + deps are available."""
    if not prefer_ultra_pipeline():
        return None
    if not doc_path or doc_path.startswith("inline:"):
        return None

    import sys

    ultra_root = Path(__file__).resolve().parents[2] / "ultra_cost_optimized_pipeline"
    if not ultra_root.exists():
        return None

    inserted = False
    try:
        sys.path.insert(0, str(ultra_root))
        inserted = True
        from run import PipelineRunner  # type: ignore[import-not-found]

        runner = PipelineRunner(mode="langchain")
        await runner.initialize()
        outcome = await runner.process_single_document(doc_path)
        if outcome.get("status") != "success":
            logger.info("Ultra pipeline returned non-success; falling back to skills")
            return None

        result = outcome.get("result") or {}
        text_content = ""
        if isinstance(result, dict):
            text_content = (
                result.get("text_content")
                or result.get("text")
                or result.get("extracted_text")
                or ""
            )
        if not text_content:
            return None

        return {
            "text_content": text_content,
            "metadata": {"source": doc_path, "pipeline": "ultra_cost_optimized"},
            "latex_formulas": [],
            "tables": [],
            "layout_info": {},
        }
    except Exception as exc:  # noqa: BLE001
        logger.debug("Ultra pipeline unavailable, using skills fallback: %s", exc)
        return None
    finally:
        if inserted and str(ultra_root) in sys.path:
            sys.path.remove(str(ultra_root))


def _enrich_tree(tree_data: dict[str, Any], output_dir: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Enrich chunks and materialize KV cache."""
    registry = SkillRegistry()
    registry.discover()

    enrich_skill = registry.get("contextual_enrichment")
    enrich_result = enrich_skill.run({"tree_data": tree_data})
    chunks = enrich_result.get("enriched_chunks") or []

    kv_result = materialize_chunk_kv_cache(chunks, output_dir=output_dir, persist=True)
    return chunks, kv_result


def _run_skills_chain(
    doc_path: str,
    text_content: str,
    output_dir: str,
    on_status: StatusCallback | None = None,
) -> dict[str, Any]:
    """Run vlm_ingestion → page_index → enrich → kv_cache via registered skills."""
    registry = SkillRegistry()
    registry.discover()

    if on_status:
        on_status("parsing")

    ingested: dict[str, Any]
    try:
        text, metadata = load_document_text(doc_path, text_content)
        ingested = {
            "text_content": text,
            "metadata": metadata,
            "latex_formulas": [],
            "tables": [],
            "layout_info": {},
        }
    except DocumentLoadError:
        ingest_skill = registry.get("vlm_ingestion")
        ingested = ingest_skill.run({"doc_path": doc_path or "/tmp/demo.pdf", "output_dir": output_dir})

    page_skill = registry.get("page_index_navigation")
    tree_result = page_skill.run({"ingested_data": ingested})
    tree_data = tree_result.get("tree") or tree_result

    if on_status:
        on_status("indexing")

    chunks, kv_result = _enrich_tree(tree_data, output_dir)

    return {
        "ingested": ingested,
        "tree": tree_data,
        "enriched_chunks": chunks,
        "chunks": chunks,
        "chunk_count": len(chunks),
        "kv_cache": kv_result,
        "pipeline_backend": "skills",
    }


async def run_ingest_pipeline(
    *,
    doc_path: str = "",
    text_content: str = "",
    output_dir: str = "./output",
    payload: dict[str, Any] | None = None,
    on_status: StatusCallback | None = None,
    index_to_bimindex: bool = True,
    bimindex_url: str | None = None,
) -> dict[str, Any]:
    """Execute the full ingestion pipeline and optionally index into BIMIndex."""
    payload = payload or {}
    started = time.time()

    if on_status:
        on_status("parsing")

    ingested = await _try_ultra_pipeline(doc_path, output_dir)
    if ingested is None:
        result = _run_skills_chain(doc_path, text_content, output_dir, on_status=on_status)
    else:
        registry = SkillRegistry()
        registry.discover()
        page_skill = registry.get("page_index_navigation")
        tree_result = page_skill.run({"ingested_data": ingested})
        tree_data = tree_result.get("tree") or tree_result

        if on_status:
            on_status("indexing")

        chunks, kv_result = _enrich_tree(tree_data, output_dir)
        result = {
            "ingested": ingested,
            "tree": tree_data,
            "enriched_chunks": chunks,
            "chunks": chunks,
            "chunk_count": len(chunks),
            "kv_cache": kv_result,
            "pipeline_backend": "ultra_cost_optimized",
        }

    index_result: dict[str, Any] | None = None
    if index_to_bimindex and result.get("chunks"):
        source = (result.get("ingested") or {}).get("metadata", {}).get("source", doc_path)
        try:
            index_result = index_chunks(
                result["chunks"],
                base_url=bimindex_url,
                source=str(source) if source else None,
            )
        except RuntimeError as exc:
            raise RuntimeError(str(exc)) from exc

    elapsed = time.time() - started
    return {
        **result,
        "index_result": index_result,
        "indexed": index_result.get("indexed", 0) if index_result else 0,
        "processing_time_s": round(elapsed, 3),
    }


async def run_single_stage(
    name: str,
    *,
    doc_path: str = "",
    text_content: str = "",
    output_dir: str = "./output",
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a single pipeline stage (page-index or enrich only)."""
    payload = payload or {}
    registry = SkillRegistry()
    registry.discover()

    if name == "page-index":
        ingested = payload.get("ingested_data") or {
            "text_content": text_content or "Line one.\nLine two.\nLine three.",
            "metadata": {"source": doc_path or "demo.pdf"},
        }
        skill = registry.get("page_index_navigation")
        return skill.run({"ingested_data": ingested})

    if name == "enrich":
        tree_data = payload.get("tree_data") or {
            "root": "document",
            "metadata": {"source": doc_path or "demo.pdf"},
            "children": [{"id": "node_0", "content": text_content or "Sample chunk"}],
        }
        chunks, kv_result = _enrich_tree(tree_data, output_dir)
        return {
            "enriched_chunks": chunks,
            "chunks": chunks,
            "chunk_count": len(chunks),
            "kv_cache": kv_result,
        }

    raise ValueError(f"Unknown pipeline stage: {name}")
