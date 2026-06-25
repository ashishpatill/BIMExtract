# BIMExtract — Model Routing Guide

## RouteFusion Offload Scoring

```
offload_score = (blast_radius × 3 + ambiguity × 2 + quality_sensitivity × 2) / verification_strength
```

| Axis | 1 | 2 | 3 |
|------|---|---|---|
| blast_radius | local | module | system |
| ambiguity | low | medium | high |
| quality_sensitivity | low | medium | high |
| verification_strength | weak | moderate | strong |

| Score | Tier | Pattern |
|-------|------|---------|
| < 3 | free | Free model |
| 3–5 | flash | DeepSeek V4 Flash alone |
| 5–7 | flash→pro | Flash writes, Pro verifies |
| > 7 | pro | DeepSeek V4 Pro from scratch |

## Provider Setup

| Provider | Access | Models |
|----------|--------|--------|
| **OpenCode Zen** | Built-in (free) | `opencode/deepseek-v4-flash-free` |
| **OpenRouter** | Connected via opencode | `openrouter/...` |
| **Local Ollama** | `ollama pull` | `nanbeige4.1-3b`, `phi-4`, `qwen3.5-9b` |

> OpenRouter key is configured in opencode. If API calls fail, run `/connect` → OpenRouter.

## Available Models (Use These Exact Model IDs)

| Model | Model ID | Cost/M | Ctx | License | Best at |
|-------|----------|--------|-----|---------|---------|
| DeepSeek V4 Flash *(free)* | `opencode/deepseek-v4-flash-free` | $0 | 1M | MIT | Free tier: trivial/docs |
| DeepSeek V4 Flash *(paid)* | `openrouter/deepseek/deepseek-v4-flash` | $0.09 | 1M | MIT | Bounded implementation |
| DeepSeek V4 Pro | `openrouter/deepseek/deepseek-v4-pro` | $0.435 | 1M | MIT | Planning, debugging, research |
| Qwen3 Coder Plus | `openrouter/qwen/qwen3-coder-plus` | $0.65 | 1M | Apache 2.0 | Complex coding (I.90) |
| Qwen3.7 Plus | `openrouter/qwen/qwen3.7-plus` | $0.32 | 1M | Apache 2.0 | Cheaper Pro alternative |
| GLM-5.2 | `openrouter/z-ai/glm-5.2` | $0.15 | 1M | MIT | Cross-repo, large context |
| MiMo V2.5 Pro | `openrouter/xiaomi/mimo-v2.5-pro` | $0.435 | 1M | Proprietary | Terminal/debug loops |
| Phi-4 | `openrouter/microsoft/phi-4` | $0.07 | 16K | MIT | Small code tasks, tests |
| Llama 3.3 70B | `openrouter/meta-llama/llama-3.3-70b-instruct` | $0.10 | 131K | Llama 3 | Research features, ML tasks |
| Gemini 3.5 Flash | `openrouter/google/gemini-3.5-flash` | $0.0375 | 1M | Proprietary | Cheap trivial tasks |
| Codestral 2508 | `openrouter/mistralai/codestral-2508` | $0.30 | 256K | MS Research | Code specialist |
| Qwen3 Coder *(free)* | `openrouter/qwen/qwen3-coder:free` | $0 | 1M | Apache 2.0 | Free code generation |
| Gemma 4 31B *(free)* | `openrouter/google/gemma-4-31b-it:free` | $0 | 262K | Apache 2.0 | Free generalist |
| Nanbeige 4.1 3B | *(local Ollama)* | $0 | — | Apache 2.0 | Private, sensitive material |

## Provider Selection Rules

| Scenario | Use |
|----------|-----|
| Trivial task, no sensitivity | `opencode/deepseek-v4-flash-free` (Zen free) |
| Pipeline stage, SDK wiring | `openrouter/deepseek/deepseek-v4-flash` (OpenRouter) |
| ML research, architecture | `openrouter/deepseek/deepseek-v4-pro` (OpenRouter) |
| Exposed credentials / secrets | `nanbeige4.1-3b` (local — never to API) |
| 5 parallel skills | 5× `openrouter/deepseek/deepseek-v4-flash` in parallel agents |

## Scaffolding

### Confirm Model Access
```bash
opencode run -m openrouter/deepseek/deepseek-v4-flash "test"
opencode run -m openrouter/deepseek/deepseek-v4-pro "test"
ollama run nanbeige4.1-3b "test"
```

### Local Models
```bash
ollama pull nanbeige4.1-3b    # Already installed
ollama pull phi-4
ollama pull qwen3.5-9b
```

## Task-to-Model Routing

| Task | Offload | Tier | Model | Notes |
|------|---------|------|-------|-------|
| **5 stub skills** (vlm_ingestion, page_index, enrichment, inverse_hyde, kv_cache) | 4.7 | flash | **DeepSeek V4 Flash** × 5 parallel | Each is bounded. Run all 5 in parallel agents. |
| HPC-ColPali | 6.0 | flash→pro | Qwen3 Coder Plus write, V4 Pro verify | Vision+embedding code |
| SLT/LGAP parser | 8.0 | pro | **DeepSeek V4 Pro** | Novel parsing architecture |
| SuperRAG graph | 8.0 | pro | **DeepSeek V4 Pro** | Layout-aware graph design |
| Milvus 2.6 | 4.7 | flash | **DeepSeek V4 Flash** | Standard vector DB SDK wiring |
| Auto-RAG | 9.0 | pro | **DeepSeek V4 Pro** | Autonomous decision logic |
| MDocAgent (4 agents) | 8.0 | pro | **DeepSeek V4 Pro** | Multi-agent orchestration arch |
| Knowledge distillation | 9.0 | pro | **DeepSeek V4 Pro** | ML training pipeline — debug heavy |
| Sparse attention | 9.0 | pro | **DeepSeek V4 Pro** | Transformer arch — debug heavy |
| Dynamic quantization | 4.7 | flash | **DeepSeek V4 Flash** | Small ML feature |
| Edge computing | 9.5 | pro | **DeepSeek V4 Pro** | Infrastructure planning |
| Real-time processing | 8.5 | pro | **Qwen3 Coder Plus** | Async pipeline, top coding score |
| Quality monitoring | 7.0 | flash→pro | DeepSeek V4 Flash write, V4 Pro verify | Metrics pipeline |
| **Remove exposed RunPod API key** | 3.7 | flash | **Nanbeige-3B (local)** | ⚠️ Security — never send key material to any API |

## Decision Matrix

| If you need to... | Use this model | Why |
|-------------------|----------------|-----|
| Implement a pipeline stage | DeepSeek V4 Flash | I.88, bounded, testable |
| Design extraction architecture | DeepSeek V4 Pro | P.95 for complex pipelines |
| Research/implement ML feature | DeepSeek V4 Pro | D.92 for debugging |
| Write tests | Phi-4 or DeepSeek V4 Flash | Cheap, standard patterns |
| Integrate a DB/API SDK | DeepSeek V4 Flash | Bounded wiring |
| Work on novel academic features | Llama 3.3 70B + Pro verify | Research + correctness |
| Handle exposed credentials | Nanbeige-3B (local only) | Never send to any API |
| Run terminal-heavy experiments | MiMo V2.5 Pro | TC.90 for shell loops |
| Multi-file feature across stages | Qwen3 Coder Plus | I.90 best coding score |
