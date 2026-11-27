"""CPU-ARC: Agentic Reasoning Caching for on-CPU Reasoning Reuse."""

from .entry import CacheEntry, ParameterSpec, SemanticFunctionSpec
from .index import SemanticIndex, Embedder, create_embedder
from .context import (
    Context,
    TargetModel,
    AnthropicTargetModel,
    OfflineRuleTargetModel,
    load,
    do,
    narrate,
    lm,
    extract,
    convert,
    smart_convert,
    invoke_tool,
)
from .cache import AgenticReasoningCache, CacheInvocationError
from .invoker import ARCInvoker, InvocationResult
from .compiler import ARCCompiler
from .builder import CacheBuilder, AnthropicBuilderModel, BuildBudgetExceededError

__all__ = [
    "CacheEntry",
    "ParameterSpec",
    "SemanticFunctionSpec",
    "SemanticIndex",
    "Embedder",
    "create_embedder",
    "Context",
    "TargetModel",
    "AnthropicTargetModel",
    "OfflineRuleTargetModel",
    "load",
    "do",
    "narrate",
    "lm",
    "extract",
    "convert",
    "smart_convert",
    "invoke_tool",
    "AgenticReasoningCache",
    "CacheInvocationError",
    "ARCInvoker",
    "InvocationResult",
    "ARCCompiler",
    "CacheBuilder",
    "AnthropicBuilderModel",
    "BuildBudgetExceededError",
]
