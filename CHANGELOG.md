# Changelog: BIMExtract

All notable changes to the `BIMExtract` repository will be documented in this file.

## [v1.0.0] - Current Baseline State

### Added
- **Antigravity Orchestration**: `preprocessing_agent.py` with hooks to oversee document ingestion and caching.
- **Ultra-Cost-Optimized Pipeline**:
  - Implementation of Qwen3-30B-A3B Stage 2 chunking via LangChain.
  - Stage 1 Visual Parsing utilizing PaddleOCR, pdf2image, and PIL.
  - Redis caching logic for optimizing repetitive document processing.
  - RunPod deployment configurations and script (`deploy_runpod.py`) for scaling A5000 cloud instances.
  - Unified CLI runner (`run.py`) handling different execution modes.
- **Testing Suite**: Basic and comprehensive PDF extraction tests (`simple_pdf_test.py`, `test_pdf_extraction.py`, `test_pipeline_comprehensive.py`, `test_runpod_deployment.py`).
- **Research Documents**: Architectural blueprints in `AgenticPipeline` folder for future integration (HPC-ColPali, SuperRAG, Milvus 2.6).

### Changed
- Standardized the documentation to accurately reflect the multi-stage pipeline and extreme cost reductions ($0.012/1K pages).

## [v1.1.0] - Skills Layer + ML Pipeline Modules

### Added
- **Skills Layer** (`skills/`):
  - `BaseSkill` abstract class with Pydantic I/O schemas (`skills/base.py`).
  - `SkillRegistry` with auto-discovery via `pkgutil.iter_modules`.
  - 5 skills implemented: `vlm_ingestion`, `page_index_navigation`, `contextual_enrichment`, `inverse_hyde`, `kv_cache_materialization`.
  - Each skill has a CLI script under `skills/<name>/scripts/`.
- **ML Pipeline Modules** (`src/`):
  - `src/embeddings/colpali.py` (91 lines) — `ColPaliEncoder` with lazy import, mixed precision, batched encoding for HPC.
  - `src/stores/milvus.py` (110 lines) — `MilvusStore` with IVF_FLAT index and ANN search.
  - `src/distillation/teacher_student.py` — `DistillationTrainer` with KL-divergence loss.
  - `src/attention/sparse.py` — `SparseAttention` with sliding window and dilated patterns.
  - `src/quantization/dynamic.py` — `apply_dynamic_quantization()` wrapper.
  - `src/edge/runner.py` — `EdgeExtractionRunner` with SQLite-backed offline queue.
  - `src/streaming/processor.py` — `StreamingProcessor` with `WebSocketNotifier`.
  - `src/monitoring/metrics.py` — `PipelineMetrics` with Prometheus export.
- **Tests** (9 files, 748 lines): `test_skills.py`, `test_colpali.py`, `test_distillation.py`, `test_edge_runner.py`, `test_metrics.py`, `test_milvus.py`, `test_quantization.py`, `test_sparse_attention.py`, `test_streaming_processor.py`.

### Security
- Verified no actual RunPod API keys exposed. All credentials use `os.getenv()` pattern.
