"""BIMExtract ingestion FastAPI server (T-ROOT-2).

Exposes the ingestion skills as async pipeline jobs (with status polling that
the BIMAgent `BIMExtractSkill` and BIMWeb `BIMExtractClient` expect) and the
four research modules (SLT/LGAP parsers, SuperRAG graph, Auto-RAG, MDocAgent)
as direct endpoints.

Endpoints
---------
- GET  /health
- GET  /metrics
- POST /pipeline/{name}          trigger a job (ingest | page-index | enrich)
- GET  /pipeline/{name}/{job_id}/status   poll job status
- POST /parsers/parse            auto-detect + parse SLT/LGAP text
- POST /graph/build              build SuperRAG graph from a PageIndex tree or SLT
- POST /graph/search             attention-weighted search over a graph
- POST /auto-rag/run             classify -> strategy -> fallback loop
- POST /mdoc/run                 MDocAgent decompose -> dispatch -> fuse
- GET  /skills                   list registered ingestion skills

Run: PYTHONPATH=. python -m uvicorn server:app --port 8200
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).parent))

from skills import SkillRegistry  # noqa: E402
from src.agents import MDocCoordinator  # noqa: E402
from src.auto_rag import AutoRAGOrchestrator  # noqa: E402
from src.graph import SuperRAGBuilder, SuperRAGGraph, SuperRAGSearcher  # noqa: E402
from src.monitoring.metrics import PipelineMetrics  # noqa: E402
from src.parsers import auto_route  # noqa: E402
from src.parsers.lgap_parser import LGAPGraph  # noqa: E402
from src.parsers.slt_parser import SLTNode  # noqa: E402
from src.pipeline.ingest_runner import run_ingest_pipeline, run_single_stage  # noqa: E402
from src.pipeline.runtime import get_runtime_capabilities  # noqa: E402
from src.pipeline.system_checks import get_system_status  # noqa: E402

app = FastAPI(title="BIMExtract", version="0.2.0", description="Document Ingestion Agent")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_JOBS: dict[str, dict[str, Any]] = {}
_METRICS = PipelineMetrics()
_TERMINAL_STATUSES = frozenset({"completed", "ready", "failed", "error", "cancelled"})


class PipelineRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    doc_path: str = ""
    file_url: str = ""
    text_content: str = ""
    output_dir: str = "./output"
    document_id: str | int | None = None
    index_to_bimindex: bool = True
    payload: dict[str, Any] = Field(default_factory=dict)

    def resolved_doc_path(self) -> str:
        return self.doc_path or self.file_url or ""


class ParseRequest(BaseModel):
    text: str
    format: str | None = None


class GraphBuildRequest(BaseModel):
    source: str = Field("page_index", description="page_index | slt")
    tree: dict[str, Any] | None = None
    slt: str | None = None


class GraphSearchRequest(BaseModel):
    query: str
    graph: dict[str, Any]
    k: int = 5
    expand_context: bool = True
    context_depth: int = 1


class AutoRAGRequest(BaseModel):
    query: str
    context: str | list[dict[str, Any]] = ""


class MDocRequest(BaseModel):
    query: str
    context: str | list[dict[str, Any]] = ""


def _set_job_status(job_id: str, status: str) -> None:
    job = _JOBS.get(job_id)
    if job is not None:
        job["status"] = status
        job["updated_at"] = time.time()


async def _run_pipeline_job(job_id: str, name: str, req: PipelineRequest) -> None:
    """Execute a pipeline stage asynchronously and update the job store."""
    job = _JOBS[job_id]
    started = time.time()

    def on_status(status: str) -> None:
        _set_job_status(job_id, status)

    try:
        if name == "ingest":
            _set_job_status(job_id, "parsing")
            result = await run_ingest_pipeline(
                doc_path=req.resolved_doc_path(),
                text_content=req.text_content,
                output_dir=req.output_dir,
                payload=req.payload,
                on_status=on_status,
                index_to_bimindex=req.index_to_bimindex,
                bimindex_url=os.getenv("BIMINDEX_URL"),
            )
            chunk_count = int(result.get("chunk_count") or len(result.get("chunks") or []))
            job["result"] = result
            job["chunks"] = chunk_count
            job["chunk_count"] = chunk_count
            job["indexed"] = result.get("indexed", 0)
            job["status"] = "ready"
        elif name in {"page-index", "enrich"}:
            _set_job_status(job_id, "running")
            result = await run_single_stage(
                name,
                doc_path=req.resolved_doc_path(),
                text_content=req.text_content,
                output_dir=req.output_dir,
                payload=req.payload,
            )
            chunk_count = int(result.get("chunk_count") or len(result.get("chunks") or result.get("enriched_chunks") or []))
            job["result"] = result
            job["chunks"] = chunk_count
            job["chunk_count"] = chunk_count
            job["status"] = "completed"
        else:
            job["status"] = "failed"
            job["error"] = f"Unknown pipeline '{name}'"
            _METRICS.record_error(name, "unknown_pipeline")
            return

        job["completed_at"] = time.time()
        _METRICS.record_latency(name, time.time() - started)
        _METRICS.increment_counter("documents_processed")
    except Exception as exc:  # noqa: BLE001
        job["status"] = "failed"
        job["error"] = str(exc)
        job["completed_at"] = time.time()
        _METRICS.record_error(name, type(exc).__name__)


@app.get("/health")
async def health():
    system = get_system_status()
    runtime = get_runtime_capabilities()
    return {
        "status": "ok",
        "service": "bimextract",
        "system": system,
        "runtime": runtime,
    }


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics():
    return _METRICS.to_prometheus()


@app.get("/skills")
async def list_skills():
    reg = SkillRegistry()
    reg.discover()
    return {"skills": reg.list_skills()}


@app.post("/pipeline/{name}")
async def trigger_pipeline(name: str, req: PipelineRequest):
    """Trigger an ingestion pipeline job. Returns job_id + status_url for polling."""
    if name not in {"ingest", "page-index", "enrich"}:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown pipeline '{name}'. Use: ingest, page-index, enrich",
        )

    job_id = uuid.uuid4().hex[:12]
    _JOBS[job_id] = {
        "job_id": job_id,
        "pipeline": name,
        "status": "queued",
        "created_at": time.time(),
        "updated_at": time.time(),
        "result": None,
        "error": None,
        "chunks": None,
        "chunk_count": None,
    }
    asyncio.create_task(_run_pipeline_job(job_id, name, req))
    return {
        "job_id": job_id,
        "status_url": f"/pipeline/{name}/{job_id}/status",
        "status": "queued",
    }


@app.get("/pipeline/{name}/{job_id}/status")
async def pipeline_status(name: str, job_id: str):
    job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    if job.get("pipeline") != name:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found for pipeline '{name}'")
    return job


@app.post("/parsers/parse")
async def parse(req: ParseRequest):
    """Auto-detect SLT/LGAP format and parse."""
    try:
        result = auto_route(req.text)
        if isinstance(result, SLTNode):
            return {"format": "slt", "ast": result.to_dict()}
        if isinstance(result, LGAPGraph):
            return {"format": "lgap", "graph": result.to_dict()}
        raise HTTPException(status_code=500, detail="Unknown parse result type")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/graph/build")
async def graph_build(req: GraphBuildRequest):
    """Build a SuperRAG graph from a PageIndex tree or an SLT string."""
    builder = SuperRAGBuilder()
    if req.source == "slt":
        if not req.slt:
            raise HTTPException(status_code=400, detail="slt field required when source=slt")
        from src.parsers import SLTParser

        ast = SLTParser().parse(req.slt)
        graph = builder.build_from_slt(ast)
    else:
        if not req.tree:
            raise HTTPException(status_code=400, detail="tree field required when source=page_index")
        graph = builder.build_from_page_index(req.tree)
    return graph.to_dict()


@app.post("/graph/search")
async def graph_search(req: GraphSearchRequest):
    """Attention-weighted, layout-aware search over a SuperRAG graph."""
    graph = SuperRAGGraph.from_dict(req.graph)
    results = SuperRAGSearcher().search(
        req.query,
        graph,
        k=req.k,
        expand_context=req.expand_context,
        context_depth=req.context_depth,
    )
    return {"query": req.query, "results": results, "total": len(results)}


@app.post("/auto-rag/run")
async def auto_rag_run(req: AutoRAGRequest):
    """Run the Auto-RAG classify -> strategy -> self-eval -> fallback loop."""
    orch = AutoRAGOrchestrator()

    def execute(strategy):
        return req.context

    result = orch.run(req.query, execute)
    return result.to_dict()


@app.post("/mdoc/run")
async def mdoc_run(req: MDocRequest):
    """Run the MDocAgent decompose -> dispatch -> fuse pipeline."""
    coord = MDocCoordinator()
    return coord.run(req.query, req.context)


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("BIMEXTRACT_PORT", "8200"))
    uvicorn.run("server:app", host="127.0.0.1", port=port, reload=False)
