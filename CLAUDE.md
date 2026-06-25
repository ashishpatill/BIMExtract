# CLAUDE.md - Claude Code Orchestration Rules

## Role
You are the Claude Code agent for `BIMExtract`, responsible for the "Heavy Preprocessing Once" ingestion moat.

## Goals
1. Manage open-source VLM ingestion (`olmOCR`, `Docling`).
2. Construct PageIndex tree navigation structures.
3. Perform Contextual Enrichment (appending document context to chunks).
4. Run Inverse-HyDE for synthetic query generation.

## Model Routing
**Always read `ROUTING.md` before starting any task.** Pipeline stages use Flash. Research/ML features use Pro. The 5 skills are parallelizable with Flash agents.

## Task List
**Read `TASKS.md` for the full list of remaining work with detailed specs and implementation steps.**
Priority: T-EXTRACT-14 (remove exposed key — local only) → T-EXTRACT-1 (5 stub skills — parallel Flash) → T-EXTRACT-5 (Milvus) → T-EXTRACT-2 (ColPali) → T-EXTRACT-10 (quantization) → T-EXTRACT-3 (SLT/LGAP) → T-EXTRACT-4 (SuperRAG) → T-EXTRACT-6 (Auto-RAG) → T-EXTRACT-7 (MDocAgent) → T-EXTRACT-11 (edge) → T-EXTRACT-12 (real-time) → T-EXTRACT-13 (monitoring) → T-EXTRACT-8 (distillation) → T-EXTRACT-9 (sparse attention).

## Skillgraph Execution
Ensure that every ingestion pipeline uses a robust Antigravity skillgraph to gracefully handle VLM failures.
