"""IS1-IS4 runtime invocation chain for Agentic Reasoning Caches (Section 2.2.2)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .cache import AgenticReasoningCache, CacheInvocationError
from .context import Context, OfflineRuleTargetModel, TargetModel, _coerce_value
from .entry import CacheEntry, ParameterSpec


_TYPE_MAP: dict[str, type] = {
    "str": str,
    "float": float,
    "int": int,
    "bool": bool,
    "list": list,
    "set": set,
    "dict": dict,
}


@dataclass
class InvocationResult:
    """Structured result returned by IS4 (output dictionary + human-readable narration trace)."""

    entry_id: str
    similarity: float
    matched_entry_point: str
    extracted_params: dict[str, Any]
    outputs: dict[str, Any]
    narration: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ARCInvoker:
    """Executes the 4-stage IS1-IS4 invocation protocol against an AgenticReasoningCache."""

    def __init__(
        self,
        cache: AgenticReasoningCache,
        similarity_threshold: float = 0.28,
    ) -> None:
        self.cache = cache
        self.similarity_threshold = similarity_threshold

    def search_entry_point(self, request: str) -> tuple[float, str, CacheEntry] | None:
        """IS1: Embed user input and compare via cosine similarity against entry-point registry."""
        hit = self.cache.entry_point_index.best_match(request, min_score=self.similarity_threshold)
        if hit is None:
            return None
        score, matched_text, entry_id = hit
        entry = self.cache.entries.get(entry_id)
        if entry is None:
            raise CacheInvocationError(f"Indexed entry_id {entry_id!r} missing from cache.")
        return score, matched_text, entry

    def extract_parameters(
        self,
        request: str,
        entry: CacheEntry,
        target_model: TargetModel,
        invocation_logger: Any | None = None,
    ) -> dict[str, Any]:
        """IS2: Extract each expected parameter from user input using target model T."""
        extracted: dict[str, Any] = {}
        for param in entry.parameters:
            value = self._extract_one(request, param, target_model, invocation_logger=invocation_logger)
            extracted[param.description] = value
        return extracted

    @staticmethod
    def _extract_one(
        request: str,
        param: ParameterSpec,
        target_model: TargetModel,
        invocation_logger: Any | None = None,
    ) -> Any:
        prompt = (
            "Extract the value for the parameter described below from the query. "
            "Return only the extracted value with no commentary.\n"
            f"Parameter description: {param.description}\n"
            f"Expected type: {param.d_type}\n"
            f"Format example: {param.format_example}\n"
            f"Query: {request}"
        )
        raw = target_model.complete(prompt).strip()
        if invocation_logger is not None:
            invocation_logger({"role": "extractor", "prompt": prompt, "response": raw})
        if not raw:
            raise CacheInvocationError(f"Target model returned empty extraction for parameter {param.name!r}.")
        py_type = _TYPE_MAP.get(param.d_type, str)
        try:
            return _coerce_value(raw, py_type)
        except Exception as exc:
            raise CacheInvocationError(f"Failed to coerce parameter {param.name!r} ({raw!r}) to {param.d_type}: {exc}") from exc

    def invoke(
        self,
        request: str,
        target_model: TargetModel | None = None,
        invocation_logger: Any | None = None,
    ) -> InvocationResult | bool:
        """Run IS1 -> IS2 -> IS3 -> IS4. Returns False on cache miss; raises CacheInvocationError on failure."""
        # IS1: Entry-point search
        hit = self.search_entry_point(request)
        if hit is None:
            return False
        score, matched_text, entry = hit

        model = target_model or OfflineRuleTargetModel()

        # IS2: Parameter value extraction
        extracted = self.extract_parameters(request, entry, model, invocation_logger=invocation_logger)

        # IS3: Dispatch in a fresh Context populated with extracted parameter payloads
        root_fn = self.cache.compiled_callables.get(entry.root_function_name)
        if root_fn is None:
            raise CacheInvocationError(f"Root function {entry.root_function_name!r} is not compiled/loaded.")

        ctx = Context(
            initial_payload=extracted,
            target_model=model,
            embedder=self.cache.embedder,
            function_registry=self.cache.compiled_callables,
            function_index=self.cache.function_index,
            invocation_logger=invocation_logger,
        )
        try:
            outputs = root_fn(ctx)
        except CacheInvocationError:
            raise
        except Exception as exc:
            raise CacheInvocationError(f"Execution failed inside {entry.root_function_name!r}: {exc}") from exc

        # IS4: Return structured dictionary + narration trace
        return InvocationResult(
            entry_id=entry.entry_id,
            similarity=score,
            matched_entry_point=matched_text,
            extracted_params=extracted,
            outputs=outputs,
            narration=list(ctx.narration_trace),
        )
