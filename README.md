# CPU-ARC Demo (`cpu-arc-demo`)

Implementation of **CPU-ARC: Agentic Reasoning Caching for on-CPU Reasoning Reuse** ([arXiv:2611.09891v1](https://arxiv.org/abs/2611.09891), NVIDIA, Nov 2026) — Tier 1 framework mechanics and SciBench ideal gas law worked example (Appendix A).

## Why Cache Reasoning?

Frontier models should be reserved for genuinely novel reasoning, not billed repeatedly to re-derive the same solution structure over slightly different inputs. CPU-ARC decouples **finding a solution** (one-time frontier reasoning + 5-phase cache construction) from **executing it** (inspectable Python on CPU plus a small local or lightweight target model $\mathcal{T}$ for elementary NLP steps). Built-in engineering safeguards draw on **Loop Engineering** (deterministic gates interleaved before LLM judges, hard retry/call ceilings), **ARCANE** (bounded execution timeouts and optional cross-family judges), **JEV-as-a-Judge** (explicit similarity/threshold $\tau$ telemetry), and **CPU-ARC Appendix D** (optional invocation-role logging for future small-model distillation).

## What CPU-ARC Does

Instead of re-solving recurring problem classes from scratch on a frontier model, CPU-ARC compiles an expensive source reasoning trace $\mathcal{S}(q(o))$ into a network of inspectable Python **semantic functions** whose runtime dependencies are referenced by natural-language description rather than rigid variable names:

1. **Runtime primitives (`arc/context.py`):** `Context` layered memory stack + `load`, `do`, `narrate`, `lm`, `extract`, `convert`, `smart_convert`, `invoke_tool`, plus an optional `invocation_logger` hook (`role ∈ {"target", "extractor", "converter"}`) for Appendix D Stage 1 log harvesting.
2. **5-Phase Construction (`arc/builder.py`):** Input–output isolation → Decomposition → Parameter recognition → Planning → Bottom-up agentic implementation + two-stage root verification (`claude-sonnet-4-6` by default via `ANTHROPIC_API_KEY`, with Anthropic prompt caching, deterministic-first gates, 60 s execution timeout, hard `max_retries` / `max_builder_calls` ceilings, and optional separate `judge_model`).
3. **4-Step Invocation (`arc/invoker.py`):** `IS1` Entry-point semantic search → `IS2` Parameter extraction (`T`) → `IS3` Dispatch → `IS4` Structured outputs + human-readable narration trace.
4. **Static Compilation (`arc/compiler.py`):** Walks the semantic function AST, lowers `do()` into direct Python calls and `load()` into typed parameters / dictionary lookups, and emits a standalone `.py` module with zero embedding or vector-store dependencies (`lm()` and `extract()` survive compilation where `T` is still needed).
5. **Gated Serving (`serve.py`):** Tries `cache.use(request)` first; falls back to the source LLM on cache miss (`False`) or any runtime error, exposing entry-point `similarity` and `threshold` ($\tau$) in every response.

## Security & Fidelity Notes

## Security & Fidelity Notes

- **Trust boundary (`AgenticReasoningCache.load()`):** AST filtering in `arc/cache.py` is a defence-in-depth guardrail, **not** a security sandbox. **Only load caches you built or reviewed**; `AgenticReasoningCache.load()` executes cached semantic functions.
- **Offline demo scope:** The cold-start `demo.py` exercises the **mechanics** (scoping, semantic dispatch, compilation, gating, and fallback) using a deterministic hashing embedder (`threshold=0.28`) and `OfflineRuleTargetModel` — not frontier or 1B model accuracy. The `--live` Anthropic API and `faiss-cpu`/`sentence-transformers` paths require installing `requirements.txt` and are untested in this offline staging build.
- **Execution timeout:** The 60 s builder timeout (`_execution_timeout`) is best-effort and POSIX main-thread only. Candidate code with a broad `try/except Exception` could swallow a `TimeoutError`; this is low risk since candidates come from controlled model calls, not user input.
- **Cross-family judging:** `judge_model` in `CacheBuilder` defaults to the builder's own source model. Cross-family judging (using a separate model family for independent verification) requires passing `judge_model` explicitly to `CacheBuilder`.
- **Secrets:** Never commit API keys; `ANTHROPIC_API_KEY` is read from the environment only.

## Repository Structure

```
cpu-arc-demo/
├── README.md
├── requirements.txt
├── serve.py
├── arc/
│   ├── __init__.py
│   ├── context.py       # Context stack + runtime primitives + Appendix D logger hook
│   ├── entry.py         # CacheEntry, ParameterSpec, SemanticFunctionSpec
│   ├── index.py         # FAISS / SentenceTransformers + deterministic CPU cosine fallback
│   ├── builder.py       # 5-phase CacheBuilder (prompt cache, timeout, budget, cross-family judge)
│   ├── invoker.py       # IS1-IS4 invocation chain
│   ├── compiler.py      # Static AST compiler -> standalone Python
│   └── cache.py         # JSON serialisation + AST-validated loading
├── examples/
│   └── ideal_gas_law/
│       ├── traces/seed_traces.jsonl
│       ├── cache/       # Pre-built cache artefacts (runs without API key)
│       ├── compiled/    # Pre-compiled standalone Python module
│       ├── build_cache.py
│       └── demo.py
└── tests/
    ├── test_context.py
    ├── test_invocation.py
    └── test_compiler.py
```

## Quick Start (No API Key Required)

```bash
python3 examples/ideal_gas_law/demo.py
```

Runs cold against the pre-built `examples/ideal_gas_law/cache/` and `examples/ideal_gas_law/compiled/ideal_gas_law_compiled.py`, exercising:
- Original SciBench question (`10.0 mol C2H6`, `4.860 dm^3`, `27 C` → `5132.10 kPa` / `5.13 MPa`)
- Phrasal perturbation
- Parametric perturbation (`5.0 mol nitrogen`, `2.50 dm^3`, `300 K`)
- Cache miss falling back via `serve.py`
- Direct execution of the statically compiled module

## Regenerating the Cache with Claude (`claude-sonnet-4-6`)

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY="your-key-here"
python3 examples/ideal_gas_law/build_cache.py --live
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
