# Implementation Plan: BIMExtract

This document tracks the implementation progress, technical debt, and future roadmap for the `BIMExtract` repository.

**Last updated: 2026-06-25** — 10 of 14 tasks complete. 4 mid-to-long-term modules remain: SLT/LGAP parser, SuperRAG, Auto-RAG, MDocAgent. Also missing: `pyproject.toml` and CI/CD.

## Currently Implemented

### Agentic Orchestration
- `[x]` Google Antigravity `preprocessing_agent.py` integration for managing the ingestion workflow.
- `[x]` Pre-tool call hooks and session initialization logic.

### Ultra-Cost-Optimized Pipeline
- `[x]` Stage 1: Visual Parsing using `PaddleOCR`.
- `[x]` Stage 2: Qwen3-30B-A3B LangChain orchestration for complexity-routed chunking.
- `[x]` Redis caching layer achieving ~95% cache hit rates.
- `[x]` Unified CLI runner (`run.py`) supporting local, langchain, and runpod modes.
- `[x]` RunPod deployment generation script (`deploy_runpod.py`).
- `[x]` Comprehensive test suites (`simple_pdf_test.py`, `test_pdf_extraction.py`, `test_pipeline_comprehensive.py`, `test_runpod_deployment.py`).

### Processing Features
- `[x]` Basic PDF conversion and error handling.
- `[x]` Inverse-HyDE and Contextual Enrichment foundations.

### Skills Layer (`skills/`)
- `[x]` `BaseSkill` abstract class with Pydantic I/O schemas (`skills/base.py`).
- `[x]` `SkillRegistry` with auto-discovery via `pkgutil.iter_modules` (`skills/__init__.py`).
- `[x]` 5 skills implemented:
  - `vlm_ingestion` — VLM-based PDF/image extraction
  - `page_index_navigation` — PageIndex tree builder
  - `contextual_enrichment` — Chunk enrichment with document context
  - `inverse_hyde` — Synthetic query generation
  - `kv_cache_materialization` — KV cache for intermediate results
- `[x]` Each skill has a CLI script under `skills/<name>/scripts/`.

### ML Pipeline Modules (`src/`)
- `[x]` `src/embeddings/colpali.py` (91 lines) — `ColPaliEncoder` with lazy import, mixed precision, batched encoding.
- `[x]` `src/stores/milvus.py` (110 lines) — `MilvusStore` with IVF_FLAT index, ANN search.
- `[x]` `src/distillation/teacher_student.py` — `DistillationTrainer` with KL-divergence loss.
- `[x]` `src/attention/sparse.py` — `SparseAttention` with sliding window and dilated patterns.
- `[x]` `src/quantization/dynamic.py` — `apply_dynamic_quantization()` wrapper.
- `[x]` `src/edge/runner.py` — `EdgeExtractionRunner` with SQLite-backed offline queue.
- `[x]` `src/streaming/processor.py` — `StreamingProcessor` with WebSocket notifications.
- `[x]` `src/monitoring/metrics.py` — `PipelineMetrics` with Prometheus export.

### Security
- `[x]` No actual RunPod API keys exposed. All credentials via `os.getenv()`.

### Tests (9 test files, 748 lines)
- `[x]` `tests/test_skills.py` (167 lines) — SkillRegistry + all 5 skills.
- `[x]` `tests/test_colpali.py` (58 lines) — ColPaliEncoder.
- `[x]` `tests/test_distillation.py` (77 lines) — DistillationTrainer.
- `[x]` `tests/test_edge_runner.py` (82 lines) — EdgeExtractionRunner.
- `[x]` `tests/test_metrics.py` (99 lines) — PipelineMetrics + Prometheus.
- `[x]` `tests/test_milvus.py` (28 lines) — MilvusStore.
- `[x]` `tests/test_quantization.py` (49 lines) — Dynamic quantization.
- `[x]` `tests/test_sparse_attention.py` (73 lines) — SparseAttention.
- `[x]` `tests/test_streaming_processor.py` (115 lines) — StreamingProcessor.

## Remaining Work & Roadmap

### High Priority
- `[ ]` **T-EXTRACT-3: SLT/LGAP Parser** — `src/parsers/slt_parser.py` + `lgap_parser.py`. Parse SLT format into AST and LGAP format into attention graph. Needs sample SLT/LGAP files for tests.
- `[ ]` **T-EXTRACT-4: SuperRAG Graph** — `src/graph/superrag_builder.py`. Layout-aware BFS, attention-weighted search, graph serialization. Depends on T-EXTRACT-1 and T-EXTRACT-3.
- `[ ]` **Add `pyproject.toml`** — Currently no top-level package config; only `ultra_cost_optimized_pipeline/requirements.txt`.
- `[ ]` **Add CI/CD pipeline** (`.github/workflows/ci.yml`) — Only repo in the ecosystem without CI.

### Medium Priority
- `[ ]` **T-EXTRACT-6: Auto-RAG** — `src/auto_rag/classifier.py`. Query classification (factoid/complex/exploratory), strategy selector, self-evaluation, fallback chain. Depends on T-EXTRACT-1.
- `[ ]` **T-EXTRACT-7: MDocAgent** — `src/agents/mdoc_coordinator.py` + 3 workers (summarizer, comparer, extractor). Result fusion, inter-agent communication.

### Low Priority (Short-Term Tasks from existing IMPLEMENTATION_PLAN)
- `[ ]` **Robust Error Handling**: Enhance fallback mechanisms for corrupted or complex PDF types.
- `[ ]` **Poppler Checks**: Add explicit system-level checks for `poppler-utils` in the initialization sequence.
- `[ ]` **KV-Cache Materialization**: Complete the end-to-end integration of pre-computed KV-cache storing logic (stub exists in skills/, needs live integration).

### Long-Term
- `[ ]` **HPC-ColPali Production Deployment**: Wire `ColPaliEncoder` into the ultra-cost-optimized pipeline as a replacement for Stage 1.
- `[ ]` **SLT/LGAP Production Parser**: Use the parser in Stage 2 chunking for academic documents with formulas and tables.
- `[ ]` **SuperRAG Integration**: Build layout-aware graph over text blocks, tables, and figures to maintain spatial hierarchy.
- `[ ]` **Milvus 2.6 Production Deployment**: Establish vector storage using Milvus 2.6 with Int8 compression and tiered hot/cold storage.
