"""Runtime Context and primitives (load, do, narrate, lm, extract, convert, smart_convert, invoke_tool)."""

from __future__ import annotations

import ast
import os
import re
from typing import Any, Callable, Protocol

from .index import Embedder, SemanticIndex, create_embedder


class TargetModel(Protocol):
    """Protocol for the small, cost-efficient target model T used at invocation time."""

    def complete(self, prompt: str) -> str:
        ...


class AnthropicTargetModel:
    """Live Anthropic API target model T (uses ANTHROPIC_API_KEY from env, never hardcoded)."""

    def __init__(
        self,
        model: str = "claude-haiku-4-5-20251001",
        api_key: str | None = None,
        max_tokens: int = 256,
    ) -> None:
        import anthropic

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY environment variable is required for AnthropicTargetModel.")
        self._client = anthropic.Anthropic(api_key=key)
        self.model = model
        self.max_tokens = max_tokens

    def complete(self, prompt: str) -> str:
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
        )
        parts = [block.text for block in resp.content if getattr(block, "type", None) == "text"]
        return "\n".join(parts).strip()


class OfflineRuleTargetModel:
    """Deterministic offline target model T so pre-built caches and demos run cold without an API key."""

    def complete(self, prompt: str) -> str:
        lower = prompt.lower()

        # Temperature unit classification (Appendix A Figure 5a)
        if "temperature unit" in lower and "reply with exactly one of: c, k" in lower:
            m = re.search(r"'([^']+)'", prompt)
            sample = m.group(1) if m else prompt
            if re.search(r"(?:°\s*c|\bcelsius\b|\bc\b)", sample, flags=re.IGNORECASE):
                return "C"
            if re.search(r"(?:\bkelvin\b|\bk\b)", sample, flags=re.IGNORECASE):
                return "K"
            return "K"

        # Structured parameter extraction from user query
        if "extract the value for the parameter" in lower:
            return self._extract_parameter(prompt)

        # Generic numeric value extraction (Appendix A extract())
        if "extract only" in lower or "numeric" in lower:
            quoted = re.findall(r"text:\s*(.+)", prompt, flags=re.IGNORECASE)
            source = quoted[-1] if quoted else prompt
            num_match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", source)
            if num_match:
                return num_match.group(0)

        # Smart literal conversion fallback
        if "rewrite" in lower and "python literal" in lower:
            quoted = re.findall(r"value:\s*(.+)", prompt, flags=re.IGNORECASE)
            raw = quoted[-1].strip() if quoted else ""
            if raw.lower() in {"true", "yes"}:
                return "True"
            if raw.lower() in {"false", "no"}:
                return "False"
            num_match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", raw)
            if num_match:
                return num_match.group(0)
            return repr(raw)

        return ""

    @staticmethod
    def _extract_parameter(prompt: str) -> str:
        desc_match = re.search(r"parameter description:\s*(.+)", prompt, flags=re.IGNORECASE)
        query_match = re.search(r"query:\s*(.+)", prompt, flags=re.IGNORECASE | re.DOTALL)
        desc = desc_match.group(1).strip().lower() if desc_match else ""
        query = query_match.group(1).strip() if query_match else prompt

        if "molar" in desc or "amount" in desc:
            m = re.search(r"(\d+(?:\.\d+)?\s*(?:mmol|mol(?:es)?))", query, flags=re.IGNORECASE)
            if m:
                return m.group(1).strip()
        if "volume" in desc:
            m = re.search(
                r"(\d+(?:\.\d+)?\s*(?:dm\^?3|dm³|cm\^?3|cm³|m\^?3|m³|liters?|litres?|L|mL))",
                query,
                flags=re.IGNORECASE,
            )
            if m:
                return m.group(1).replace("³", "^3").strip()
        if "temperature" in desc:
            m = re.search(
                r"([-+]?\d+(?:\.\d+)?\s*(?:°\s*C|○\s*C|deg\s*C|C\b|K\b|Celsius|Kelvin))",
                query,
                flags=re.IGNORECASE,
            )
            if m:
                return m.group(1).replace("○", "°").strip()
        if "gas" in desc and ("name" in desc or "identity" in desc):
            m = re.search(
                r"\b(ethane|methane|nitrogen|oxygen|helium|argon|hydrogen|carbon dioxide|C2H6|CH4|N2|O2|CO2|He|Ar|H2)\b",
                query,
                flags=re.IGNORECASE,
            )
            if m:
                return m.group(1)
            return "gas"
        if "model" in desc or "assumption" in desc:
            if re.search(r"\bvan der waals\b", query, flags=re.IGNORECASE):
                return "van der Waals"
            if re.search(r"\bperfect gas\b", query, flags=re.IGNORECASE):
                return "perfect gas"
            return "ideal gas"
        return ""


class Context:
    """Layered context memory stack with CPU semantic retrieval and narration trace (Section 2.1)."""

    def __init__(
        self,
        initial_payload: dict[str, Any] | None = None,
        target_model: TargetModel | None = None,
        embedder: Embedder | None = None,
        function_registry: dict[str, Callable[["Context"], dict[str, Any]]] | None = None,
        function_index: SemanticIndex | None = None,
        tools: dict[str, Callable[..., Any]] | None = None,
        invocation_logger: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.embedder: Embedder = embedder or create_embedder(prefer_transformer=False)
        self.target_model: TargetModel = target_model or OfflineRuleTargetModel()
        self.layers: list[tuple[dict[str, Any], SemanticIndex]] = []
        self.narration_trace: list[str] = []
        self._indent_level: int = 0
        self.function_registry: dict[str, Callable[["Context"], dict[str, Any]]] = dict(function_registry or {})
        self.function_index: SemanticIndex = function_index or SemanticIndex(embedder=self.embedder, use_faiss=False)
        self.tools: dict[str, Callable[..., Any]] = dict(tools or {})
        self.invocation_logger = invocation_logger
        self.push_layer(initial_payload or {})

    def log_invocation(self, role: str, prompt: str, response: str) -> None:
        """Emit an Appendix D Stage 1 invocation log record (role in {target, extractor, converter})."""
        if self.invocation_logger is not None:
            self.invocation_logger({"role": role, "prompt": prompt, "response": response})

    def push_layer(self, payloads: dict[str, Any]) -> None:
        idx = SemanticIndex(embedder=self.embedder, use_faiss=False)
        store = dict(payloads)
        for key in store:
            idx.add(key, key)
        self.layers.append((store, idx))

    def pop_layer(self) -> dict[str, Any]:
        if len(self.layers) <= 1:
            raise RuntimeError("Cannot pop the root context layer.")
        store, _ = self.layers.pop()
        return store

    def register_function(
        self,
        name: str,
        description: str,
        fn: Callable[["Context"], dict[str, Any]],
    ) -> None:
        self.function_registry[name] = fn
        self.function_index.add(description, name)


def _coerce_value(value: Any, d_type: type) -> Any:
    """Programmatic type coercion (first tier of convert/smart_convert)."""
    if d_type is Any or value is None:
        return value
    if isinstance(value, d_type) and not (d_type is int and isinstance(value, bool)):
        return value
    if d_type is str:
        return str(value)
    if d_type is bool:
        if isinstance(value, str):
            low = value.strip().lower()
            if low in {"true", "1", "yes"}:
                return True
            if low in {"false", "0", "no"}:
                return False
            raise ValueError(f"Cannot coerce {value!r} to bool")
        return bool(value)
    if d_type is int:
        if isinstance(value, (int, float)):
            return int(value)
        s = str(value).strip()
        try:
            return int(s)
        except ValueError:
            m = re.search(r"[-+]?\d+", s)
            if m:
                return int(m.group(0))
            raise
    if d_type is float:
        if isinstance(value, (int, float)):
            return float(value)
        s = str(value).strip()
        try:
            return float(s)
        except ValueError:
            m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
            if m:
                return float(m.group(0))
            raise
    if d_type in (list, set, tuple, dict):
        if isinstance(value, str):
            parsed = ast.literal_eval(value.strip())
            return d_type(parsed)
        return d_type(value)
    return d_type(value)


def convert(ctx: Context, value: Any, d_type: type) -> Any:
    """Programmatic type coercion primitive."""
    return _coerce_value(value, d_type)


def smart_convert(ctx: Context, text: Any, d_type: type) -> Any:
    """Multi-tier type coercion: programmatic first, then TargetModel rewrite + ast.literal_eval."""
    try:
        return _coerce_value(text, d_type)
    except Exception:
        prompt = (
            f"Rewrite the following value as a valid Python literal of type {d_type.__name__}. "
            f"Reply with only the Python literal.\nValue: {text}"
        )
        rewritten = ctx.target_model.complete(prompt).strip()
        ctx.log_invocation("converter", prompt, rewritten)
        parsed = ast.literal_eval(rewritten)
        return _coerce_value(parsed, d_type)


def load(
    source: Context | dict[str, Any],
    query: str,
    d_type: type | None = None,
    ctx: Context | None = None,
) -> Any:
    """Retrieve a value from layered Context memory or an output dict via semantic similarity."""
    if isinstance(source, Context):
        for store, idx in reversed(source.layers):
            if query in store:
                val = store[query]
                return smart_convert(source, val, d_type) if d_type else val
            hit = idx.best_match(query, min_score=0.15)
            if hit is not None:
                _, _, key = hit
                val = store[key]
                return smart_convert(source, val, d_type) if d_type else val
        raise KeyError(f"Could not resolve {query!r} from Context memory.")

    if isinstance(source, dict):
        if query in source:
            val = source[query]
        else:
            embedder = ctx.embedder if ctx is not None else create_embedder(prefer_transformer=False)
            tmp_idx = SemanticIndex(embedder=embedder, use_faiss=False)
            for k in source:
                tmp_idx.add(k, k)
            hit = tmp_idx.best_match(query, min_score=0.15)
            if hit is None:
                raise KeyError(f"Could not resolve {query!r} from result dictionary.")
            _, _, key = hit
            val = source[key]
        if d_type is not None:
            if ctx is not None:
                return smart_convert(ctx, val, d_type)
            return _coerce_value(val, d_type)
        return val

    raise TypeError(f"load() expects Context or dict, got {type(source).__name__}")


def narrate(ctx: Context, message: str) -> None:
    """Record a human-readable reasoning step in the context's narration trace."""
    indent = "    " * ctx._indent_level
    ctx.narration_trace.append(f"{indent}{message}")


def lm(ctx: Context, prompt: str) -> str:
    """Query the target model T for an elementary NLP task."""
    response = ctx.target_model.complete(prompt)
    ctx.log_invocation("target", prompt, response)
    return response


def extract(ctx: Context, text: str, prompt: str, d_type: type | None = None) -> Any:
    """Use target model T to extract a value from text, with optional type coercion."""
    full_prompt = (
        f"Extract only {prompt} from the text below. Return just the extracted value.\n"
        f"Text: {text}"
    )
    raw = ctx.target_model.complete(full_prompt).strip()
    ctx.log_invocation("extractor", full_prompt, raw)
    if not raw:
        raw = text
    if d_type is not None:
        return smart_convert(ctx, raw, d_type)
    return raw


def do(
    ctx: Context,
    query: str,
    payloads: dict[str, Any] | None = None,
    min_score: float = 0.15,
) -> dict[str, Any]:
    """Discover and invoke a semantic function in an isolated memory layer."""
    hit = ctx.function_index.best_match(query, min_score=min_score)
    if hit is None:
        raise LookupError(f"No semantic function matched description: {query!r}")
    _, _, fn_name = hit
    fn = ctx.function_registry[fn_name]

    ctx.push_layer(payloads or {})
    ctx._indent_level += 1
    try:
        result = fn(ctx)
        if not isinstance(result, dict):
            raise TypeError(f"Semantic function {fn_name!r} must return dict, got {type(result).__name__}")
        return result
    finally:
        ctx._indent_level -= 1
        ctx.pop_layer()


def invoke_tool(ctx: Context, name: str, args: dict[str, Any] | None = None) -> Any:
    """Invoke a registered external tool by exact name (fail-closed if unregistered)."""
    if name not in ctx.tools:
        raise KeyError(f"Tool {name!r} is not registered in Context.tools.")
    return ctx.tools[name](**(args or {}))
