"""5-phase CPU-ARC CacheBuilder (Section 2.2.1): source model S = claude-sonnet-4-6.

Incorporates cross-paper engineering safeguards:
- Anthropic prompt caching (`cache_control: ephemeral`) matching Appendix C cost structure.
- Deterministic-first Phase 5 gates (AST safety, narration quality, finite-output/key check,
  hard wall-clock execution timeout) before calling LLM Judge J (Loop Engineering / ARCANE).
- Hard retry and total builder-call ceilings (Loop Engineering / Doctrine Control 5.1).
- Optional separate/cross-family `judge_model` J to avoid self-enforcement bias (ARCANE / JEV).
- Explicit two-stage root verification: Stage 1 (concrete parameters o) -> Stage 2 (N-round extraction).
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import signal
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Protocol

from .cache import AgenticReasoningCache, validate_semantic_function_ast
from .context import Context, OfflineRuleTargetModel, TargetModel
from .entry import CacheEntry, ParameterSpec, SemanticFunctionSpec
from .invoker import ARCInvoker


DEFAULT_SOURCE_MODEL = "claude-sonnet-4-6"


class BuildBudgetExceededError(RuntimeError):
    """Raised when CacheBuilder hits its hard LLM call or token budget ceiling (Control 5.1)."""


class BuilderModel(Protocol):
    """Protocol for source/builder/judge model calls during cache construction."""

    model_name: str

    def complete(self, system: str, prompt: str) -> str:
        ...


class AnthropicBuilderModel:
    """Anthropic API client for Phases 1-5 using ANTHROPIC_API_KEY from environment only."""

    def __init__(
        self,
        model_name: str = DEFAULT_SOURCE_MODEL,
        api_key: str | None = None,
        max_tokens: int = 4096,
        enable_prompt_cache: bool = True,
    ) -> None:
        import anthropic

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY environment variable is required to build caches via Anthropic API."
            )
        self._client = anthropic.Anthropic(api_key=key)
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.enable_prompt_cache = enable_prompt_cache
        self.usage_totals: dict[str, int] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        }

    def complete(self, system: str, prompt: str) -> str:
        system_payload: Any = (
            [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
            if self.enable_prompt_cache
            else system
        )
        resp = self._client.messages.create(
            model=self.model_name,
            max_tokens=self.max_tokens,
            temperature=0.0,
            system=system_payload,
            messages=[{"role": "user", "content": prompt}],
        )
        usage = getattr(resp, "usage", None)
        if usage is not None:
            for key in self.usage_totals:
                self.usage_totals[key] += int(getattr(usage, key, 0) or 0)
        parts = [block.text for block in resp.content if getattr(block, "type", None) == "text"]
        return "\n".join(parts).strip()


def _parse_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    fence = re.search(r"```(?:python)?\s*(def semantic_function.*)```", text, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip()
    return text


@contextmanager
def _execution_timeout(seconds: float | None) -> Iterator[None]:
    """Enforce a hard wall-clock timeout on candidate execution (POSIX main thread)."""
    if seconds is None or seconds <= 0 or not hasattr(signal, "SIGALRM"):
        yield
        return
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _on_timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"Candidate semantic function exceeded {seconds}s execution timeout.")

    prev_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _on_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, prev_handler)


def check_narration_quality(source_code: str) -> list[str]:
    """Static analysis verifying AST safety and that narrate() calls match control-flow complexity."""
    issues: list[str] = []
    tree = validate_semantic_function_ast(source_code)
    fn_def = tree.body[0]
    narrate_count = 0
    branch_count = 0
    for node in ast.walk(fn_def):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "narrate":
            narrate_count += 1
        if isinstance(node, (ast.If, ast.For, ast.While)):
            branch_count += 1
    if narrate_count == 0:
        issues.append("Semantic function must contain at least one narrate(ctx, ...) call.")
    if branch_count >= 2 and narrate_count < 2:
        issues.append("Control-flow complexity warrants at least two narrate(ctx, ...) steps.")
    return issues


def _deterministic_output_check(fn_plan: dict[str, Any], output: Any) -> list[str]:
    """Deterministic Stage-1 output gate run BEFORE calling LLM Judge J (Loop Engineering / ARCANE)."""
    issues: list[str] = []
    if not isinstance(output, dict) or not output:
        return ["Semantic function must return a non-empty dict."]
    for key in fn_plan.get("expected_keys", []):
        if key not in output:
            issues.append(f"Missing expected output key: {key!r}")
    for k, v in output.items():
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            issues.append(f"Non-finite float value for key {k!r}: {v}")
    return issues


@dataclass
class BuildTrace:
    """Seed trace tuple (query q(o), source reasoning transcript S(q(o)), optional golden label)."""

    entry_id: str
    query: str
    transcript: str
    golden_answer: Any = None


class CacheBuilder:
    """Implements the 5-phase CPU-ARC construction pipeline (Section 2.2.1)."""

    def __init__(
        self,
        builder_model: BuilderModel,
        target_model: TargetModel | None = None,
        judge_model: BuilderModel | None = None,
        granularity: str = "medium",
        max_retries: int = 3,
        robustness_rounds: int = 2,
        exec_timeout_seconds: float = 60.0,
        max_builder_calls: int = 40,
    ) -> None:
        if granularity not in {"fine", "medium", "coarse"}:
            raise ValueError("granularity must be one of: fine, medium, coarse")
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1")
        if max_builder_calls < 1:
            raise ValueError("max_builder_calls must be >= 1")
        self.builder = builder_model
        self.judge = judge_model or builder_model
        self.target = target_model or OfflineRuleTargetModel()
        self.granularity = granularity
        self.max_retries = max_retries
        self.robustness_rounds = robustness_rounds
        self.exec_timeout_seconds = exec_timeout_seconds
        self.max_builder_calls = max_builder_calls
        self.model_calls_used = 0

    def _call_model(self, model: BuilderModel, system: str, prompt: str) -> str:
        if self.model_calls_used >= self.max_builder_calls:
            raise BuildBudgetExceededError(
                f"Builder exceeded hard model call budget ({self.max_builder_calls} calls)."
            )
        self.model_calls_used += 1
        return model.complete(system, prompt)

    def phase1_isolate_io(self, trace: BuildTrace) -> dict[str, Any]:
        """Phase 1: Isolate user input and expected final answer from transcript."""
        prompt = (
            "Extract the user input and expected final output from the query and source transcript.\n"
            "Return JSON: {\"user_input\": str, \"expected_output\": any}.\n\n"
            f"Query:\n{trace.query}\n\nTranscript:\n{trace.transcript}"
        )
        return _parse_json_object(self._call_model(self.builder, "You are Phase 1 I/O isolation.", prompt))

    def phase2_decompose(self, user_input: str, transcript: str) -> list[dict[str, Any]]:
        """Phase 2: Decompose reasoning into imperative logical steps and reusable sub-computations."""
        prompt = (
            "Decompose the reasoning transcript into a hierarchical list of logical operations "
            "(function-sized units naming basic inputs and marking reusable sub-computations).\n"
            "Return JSON: {\"operations\": [{\"name\": str, \"description\": str, "
            "\"inputs\": [str], \"reusable\": bool}]}.\n\n"
            f"User input:\n{user_input}\n\nTranscript:\n{transcript}"
        )
        data = _parse_json_object(self._call_model(self.builder, "You are Phase 2 decomposition.", prompt))
        return list(data.get("operations", []))

    def phase3_recognize_parameters(
        self,
        user_input: str,
        operations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Phase 3: Produce generic query template q(•1..•n), ParameterSpecs, concrete values, and ranges."""
        prompt = (
            "Identify the problem class and natural input parameters that vary across instances.\n"
            "Return JSON: {\"problem_class\": str, \"query_template\": str, "
            "\"parameters\": [{\"name\": str, \"description\": str, \"d_type\": str, "
            "\"format_example\": str, \"validity_range\": str}], "
            "\"concrete_values\": {<description>: <value>}}.\n\n"
            f"User input:\n{user_input}\n\nOperations:\n{json.dumps(operations)}"
        )
        return _parse_json_object(self._call_model(self.builder, "You are Phase 3 parameter recognition.", prompt))

    def phase4_plan(
        self,
        transcript: str,
        operations: list[dict[str, Any]],
        param_info: dict[str, Any],
    ) -> dict[str, Any]:
        """Phase 4: Produce bottom-up implementation plan respecting configurable granularity."""
        prompt = (
            f"Produce a bottom-up structural plan for semantic functions (granularity={self.granularity}).\n"
            "Return JSON: {\"root_function\": str, \"functions\": [{\"name\": str, "
            "\"description\": str, \"dependencies\": [str], \"is_root\": bool, "
            "\"sample_payload\": dict, \"expected_keys\": [str]}]}.\n\n"
            f"Parameters:\n{json.dumps(param_info)}\n\nOperations:\n{json.dumps(operations)}\n\n"
            f"Transcript:\n{transcript}"
        )
        return _parse_json_object(self._call_model(self.builder, "You are Phase 4 planner.", prompt))

    def _judge_output(self, fn_name: str, output: dict[str, Any], reference: str) -> tuple[bool, str]:
        prompt = (
            "Judge whether the semantic function output is faithful and mathematically/logically correct "
            "against the reference.\n"
            "Return JSON: {\"passed\": bool, \"feedback\": str}.\n\n"
            f"Function: {fn_name}\nOutput: {json.dumps(output)}\nReference: {reference}"
        )
        verdict = _parse_json_object(self._call_model(self.judge, "You are Judge J.", prompt))
        return bool(verdict.get("passed", False)), str(verdict.get("feedback", ""))

    def phase5_implement(
        self,
        trace: BuildTrace,
        io_info: dict[str, Any],
        param_info: dict[str, Any],
        plan: dict[str, Any],
        cache: AgenticReasoningCache,
    ) -> CacheEntry:
        """Phase 5: Bottom-up agentic implementation loop with deterministic-first gates + 2-stage root test."""
        specs: dict[str, SemanticFunctionSpec] = {}
        existing_descriptions = cache.function_index.to_records()

        for fn_plan in plan.get("functions", []):
            fn_name = fn_plan["name"]
            fn_desc = fn_plan["description"]
            feedback = ""
            accepted_spec: SemanticFunctionSpec | None = None

            for _attempt in range(self.max_retries):
                prompt = (
                    "Implement `def semantic_function(ctx):` using runtime primitives "
                    "`load`, `do`, `narrate`, `lm`, `extract`, `convert`, `smart_convert`.\n"
                    "Return Python code only.\n\n"
                    f"Function name: {fn_name}\nDescription: {fn_desc}\n"
                    f"Dependencies already registered: {list(specs.keys())}\n"
                    f"Existing registry entries: {json.dumps(existing_descriptions[:10])}\n"
                    f"Parameters: {json.dumps(param_info)}\n"
                    f"Previous feedback (if retry): {feedback}"
                )
                code = _strip_code_fences(self._call_model(self.builder, "You are Phase 5 implementer.", prompt))
                try:
                    # Deterministic Gate 1: AST safety + narration-quality static checks
                    issues = check_narration_quality(code)
                    if issues:
                        feedback = "; ".join(issues)
                        continue

                    candidate = SemanticFunctionSpec(
                        name=fn_name,
                        description=fn_desc,
                        source_code=code,
                        dependencies=list(fn_plan.get("dependencies", [])),
                        is_root=bool(fn_plan.get("is_root", False)),
                    )
                    temp_entry = CacheEntry(
                        entry_id=f"_cand_{fn_name}",
                        problem_class=param_info.get("problem_class", "general"),
                        query_template=param_info.get("query_template", trace.query),
                        original_query=trace.query,
                        root_description=fn_desc,
                        root_function_name=fn_name,
                        parameters=[],
                        functions={**specs, fn_name: candidate},
                    )
                    temp_cache = AgenticReasoningCache(embedder=cache.embedder, use_faiss=False)
                    temp_cache.register_entry(temp_entry)

                    payload = fn_plan.get("sample_payload") or param_info.get("concrete_values", {})
                    ctx = Context(
                        initial_payload=payload,
                        target_model=self.target,
                        embedder=temp_cache.embedder,
                        function_registry=temp_cache.compiled_callables,
                        function_index=temp_cache.function_index,
                    )
                    # Deterministic Gate 2: Bounded execution timeout
                    with _execution_timeout(self.exec_timeout_seconds):
                        out = temp_cache.compiled_callables[fn_name](ctx)

                    # Deterministic Gate 3: Non-empty dict, expected keys, finite floats (zero judge tokens on failure)
                    det_issues = _deterministic_output_check(fn_plan, out)
                    if det_issues:
                        feedback = "; ".join(det_issues)
                        continue

                    # Stage 2 Verification: LLM Judge J (optionally separate/cross-family model)
                    passed, judge_msg = self._judge_output(
                        fn_name,
                        out,
                        json.dumps(io_info.get("expected_output", trace.golden_answer)),
                    )
                    if passed:
                        accepted_spec = candidate
                        specs[fn_name] = candidate
                        break
                    feedback = judge_msg or "Judge rejected candidate output."
                except BuildBudgetExceededError:
                    raise
                except Exception as exc:
                    feedback = f"Runtime/AST error: {exc}"

            if accepted_spec is None:
                raise RuntimeError(f"Phase 5 failed to implement {fn_name!r} after {self.max_retries} attempts: {feedback}")

        parameters = [ParameterSpec.from_dict(p) for p in param_info.get("parameters", [])]
        root_name = plan["root_function"]
        root_desc = specs[root_name].description
        entry = CacheEntry(
            entry_id=trace.entry_id,
            problem_class=param_info.get("problem_class", "general"),
            query_template=param_info.get("query_template", trace.query),
            original_query=trace.query,
            root_description=root_desc,
            root_function_name=root_name,
            parameters=parameters,
            functions=specs,
            expected_output=io_info.get("expected_output", trace.golden_answer),
            source_model=self.builder.model_name,
            granularity=self.granularity,
        )

        cache.register_entry(entry)
        reference_json = json.dumps(entry.expected_output)

        # End-to-end Stage 1: Root correctness with concrete original parameters o
        concrete_ctx = Context(
            initial_payload=dict(param_info.get("concrete_values", {})),
            target_model=self.target,
            embedder=cache.embedder,
            function_registry=cache.compiled_callables,
            function_index=cache.function_index,
        )
        with _execution_timeout(self.exec_timeout_seconds):
            stage1_out = cache.compiled_callables[root_name](concrete_ctx)
        passed1, msg1 = self._judge_output(root_name, stage1_out, reference_json)
        if not passed1:
            raise RuntimeError(f"End-to-end Stage 1 (concrete parameters) failed judge check: {msg1}")

        # End-to-end Stage 2: N-round extraction robustness simulation via target model T
        invoker = ARCInvoker(cache, similarity_threshold=0.20)
        for _ in range(self.robustness_rounds):
            with _execution_timeout(self.exec_timeout_seconds):
                res = invoker.invoke(trace.query, target_model=self.target)
            if res is False:
                raise RuntimeError("End-to-end Stage 2 missed the newly registered entry.")
            passed2, msg2 = self._judge_output(root_name, res.outputs, reference_json)
            if not passed2:
                raise RuntimeError(f"End-to-end Stage 2 (extraction robustness) failed judge check: {msg2}")
        return entry

    def build(self, trace: BuildTrace, cache: AgenticReasoningCache | None = None) -> CacheEntry:
        """Execute all 5 phases on a BuildTrace and register the resulting CacheEntry."""
        self.model_calls_used = 0
        target_cache = cache or AgenticReasoningCache(use_faiss=False)
        io_info = self.phase1_isolate_io(trace)
        operations = self.phase2_decompose(io_info["user_input"], trace.transcript)
        param_info = self.phase3_recognize_parameters(io_info["user_input"], operations)
        plan = self.phase4_plan(trace.transcript, operations, param_info)
        return self.phase5_implement(trace, io_info, param_info, plan, target_cache)
