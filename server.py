"""BIMExtract ingestion FastAPI server (T-ROOT-2).

Exposes the ingestion skills as async pipeline jobs (with status polling that
the BIMAgent `BIMExtractSkill` expects) and the four research modules
(SLT/LGAP parsers, SuperRAG graph, Auto-RAG, MDocAgent) as direct endpoints.

Endpoints
---------
- GET  /health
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
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent))

from skills import SkillRegistry  # noqa: E402
from src.agents import MDocCoordinator  # noqa: E402
from src.auto_rag import AutoRAGOrchestrator  # noqa: E402
from src.graph import SuperRAGBuilder, SuperRAGGraph, SuperRAGSearcher  # noqa: E402
from src.parsers import auto_route  # noqa: E402
from src.parsers.lgap_parser import LGAPGraph  # noqa: E402
from src.parsers.slt_parser import SLTNode  # noqa: E402

app = FastAPI(title="BIMExtract", version="0.1.0", description="Document Ingestion Agent")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job store (sufficient for single-node demo).
_JOBS: dict[str, dict[str, Any]] = {}


# --- shared models ---


class PipelineRequest(BaseModel):
    doc_path: str = ""
    text_content: str = ""
    output_dir: str = "./output"
    payload: dict[str, Any] = Field(default_factory=dict)


class ParseRequest(BaseModel):
    text: str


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


# --- pipeline job helpers ---


async def _run_pipeline_job(job_id: str, name: str, req: PipelineRequest) -> None:
    """Execute a pipeline stage asynchronously and update the job store."""
    job = _JOBS[job_id]
    try:
        if name == "ingest":
            skill = SkillRegistry().get("vlm_ingestion")
            data = {"doc_path": req.doc_path or "/tmp/demo.pdf", "output_dir": req.output_dir}
            result = skill.run(data)
            job["result"] = result
        elif name == "page-index":
            skill = SkillRegistry().get("page_index_navigation")
            ingested = req.payload.get("ingested_data") or {
                "text_content": req.text_content or "Line one.\nLine two.\nLine three.",
                "metadata": {"source": req.doc_path or "demo.pdf"},
            }
            result = skill.run({"ingested_data": ingested})
            job["result"] = result
        elif name == "enrich":
            skill = SkillRegistry().get("contextual_enrichment")
            tree_data = req.payload.get("tree_data") or {
                "root": "document",
                "metadata": {"source": req.doc_path or "demo.pdf"},
                "children": [{"id": "node_0", "content": req.text_content or "Sample chunk"}],
            }
            result = skill.run({"tree_data": tree_data})
            job["result"] = result
        else:
            job["status"] = "failed"
            job["error"] = f"Unknown pipeline '{name}'"
            return
        job["status"] = "completed"
        job["completed_at"] = time.time()
    except Exception as e:  # noqa: BLE001
        job["status"] = "failed"
        job["error"] = str(e)


# --- endpoints ---


@app.get("/health")
async def health():
    return {"status": "ok", "service": "bimextract"}


@app.get("/skills")
async def list_skills():
    reg = SkillRegistry()
    reg.discover()
    return {"skills": reg.list_skills()}


@app.post("/pipeline/{name}")
async def trigger_pipeline(name: str, req: PipelineRequest):
    """Trigger an ingestion pipeline job. Returns job_id + status_url for polling."""
    if name not in {"ingest", "page-index", "enrich"}:
        raise HTTPException(status_code=400, detail=f"Unknown pipeline '{name}'. Use: ingest, page-index, enrich")
    job_id = uuid.uuid4().hex[:12]
    _JOBS[job_id] = {
        "job_id": job_id,
        "pipeline": name,
        "status": "running",
        "created_at": time.time(),
        "result": None,
        "error": None,
    }
    asyncio.create_task(_run_pipeline_job(job_id, name, req))
    return {
        "job_id": job_id,
        "status_url": f"/pipeline/{name}/{job_id}/status",
        "status": "running",
    }


@app.get("/pipeline/{name}/{job_id}/status")
async def pipeline_status(name: str, job_id: str):
    job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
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
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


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
        req.query, graph, k=req.k, expand_context=req.expand_context, context_depth=req.context_depth
    )
    return {"query": req.query, "results": results, "total": len(results)}


@app.post("/auto-rag/run")
async def auto_rag_run(req: AutoRAGRequest):
    """Run the Auto-RAG classify -> strategy -> self-eval -> fallback loop.

    Uses an in-process executor that returns the supplied context, so callers
    can see the full attempt trace without an external extraction backend.
    """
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
