"""Gated serving wrapper implementing Figure 1 of the CPU-ARC paper with calibrated similarity telemetry."""

from __future__ import annotations

from typing import Any, Callable

from arc.cache import AgenticReasoningCache, CacheInvocationError


def serve(
    request: str,
    cache: AgenticReasoningCache,
    llm_fallback: Callable[[str], Any],
    target_model: Any | None = None,
    threshold: float | None = None,
    invocation_logger: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Try the ARC cache first; fall through to the full LLM on miss (False) or any runtime error (A2)."""
    effective_threshold = getattr(cache, "similarity_threshold", None) if threshold is None else threshold
    best_sim: float | None = None

    try:
        best_sim = cache.best_similarity(request) if hasattr(cache, "best_similarity") else None
        kwargs: dict[str, Any] = {"target_model": target_model}
        if threshold is not None:
            kwargs["similarity_threshold"] = threshold
        if invocation_logger is not None:
            kwargs["invocation_logger"] = invocation_logger
        result = cache.use(request, **kwargs)
        if result is not False:
            return {
                "source": "arc_cache",
                "similarity": result.get("similarity", best_sim) if isinstance(result, dict) else best_sim,
                "threshold": effective_threshold,
                "result": result,
            }
    except CacheInvocationError as exc:
        fallback_out = llm_fallback(request)
        return {
            "source": "llm_fallback",
            "reason": f"cache_error: {exc}",
            "similarity": best_sim,
            "threshold": effective_threshold,
            "result": fallback_out,
        }
    except Exception as exc:
        fallback_out = llm_fallback(request)
        return {
            "source": "llm_fallback",
            "reason": f"unexpected_cache_error: {type(exc).__name__}: {exc}",
            "similarity": best_sim,
            "threshold": effective_threshold,
            "result": fallback_out,
        }

    fallback_out = llm_fallback(request)
    return {
        "source": "llm_fallback",
        "reason": "cache_miss",
        "similarity": best_sim,
        "threshold": effective_threshold,
        "result": fallback_out,
    }