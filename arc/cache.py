"""Serialisation, deserialisation, and safe AST validation/loading for Agentic Reasoning Caches."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any, Callable

from .entry import CacheEntry, SemanticFunctionSpec
from .index import Embedder, SemanticIndex, create_embedder


class CacheInvocationError(Exception):
    """Raised when cache invocation fails (missing function, extraction failure, or execution error)."""


_FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr", "globals", "locals", "vars"})


def validate_semantic_function_ast(source_code: str) -> ast.Module:
    """Parse and statically validate a semantic function's AST against unsafe primitives."""
    tree = ast.parse(source_code)
    fn_defs = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(fn_defs) != 1 or fn_defs[0].name != "semantic_function":
        raise ValueError("Semantic function module must define a single top-level `semantic_function(ctx)`.")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("Imports are not permitted inside semantic functions.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"Dunder attribute access is forbidden: {node.attr}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError(f"Dunder identifier is forbidden: {node.id}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _FORBIDDEN_CALLS:
                raise ValueError(f"Forbidden builtin call in semantic function: {node.func.id}")
    return tree


def compile_semantic_callable(spec: SemanticFunctionSpec) -> Callable[..., dict[str, Any]]:
    """Compile a validated SemanticFunctionSpec into an isolated Python callable."""
    from .context import convert, do, extract, invoke_tool, lm, load, narrate, smart_convert

    validate_semantic_function_ast(spec.source_code)
    safe_builtins = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "True": True,
        "False": False,
        "None": None,
    }
    namespace: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "math": math,
        "load": load,
        "do": do,
        "narrate": narrate,
        "lm": lm,
        "extract": extract,
        "convert": convert,
        "smart_convert": smart_convert,
        "invoke_tool": invoke_tool,
    }
    code_obj = compile(spec.source_code, filename=f"<arc:{spec.name}>", mode="exec")
    exec(code_obj, namespace)  # noqa: S102 - AST-validated sandboxed namespace
    fn = namespace["semantic_function"]
    fn.__name__ = spec.name
    return fn


class AgenticReasoningCache:
    """In-memory and on-disk container for CacheEntries and their semantic entry-point index."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        use_faiss: bool = True,
        similarity_threshold: float = 0.28,
    ) -> None:
        self.embedder: Embedder = embedder or create_embedder(prefer_transformer=False)
        self.use_faiss = use_faiss
        self.similarity_threshold = similarity_threshold
        self.entries: dict[str, CacheEntry] = {}
        self.entry_point_index = SemanticIndex(embedder=self.embedder, use_faiss=use_faiss)
        self.function_index = SemanticIndex(embedder=self.embedder, use_faiss=use_faiss)
        self.compiled_callables: dict[str, Callable[..., dict[str, Any]]] = {}

    def register_entry(self, entry: CacheEntry) -> None:
        """Validate, compile, and index a CacheEntry and all its semantic functions."""
        for fn_name, fn_spec in entry.functions.items():
            fn_callable = compile_semantic_callable(fn_spec)
            self.compiled_callables[fn_name] = fn_callable
            self.function_index.add(fn_spec.description, fn_name)

        self.entries[entry.entry_id] = entry
        for ep in entry.entry_points:
            self.entry_point_index.add(ep, entry.entry_id)

    def best_similarity(self, request: str) -> float:
        """Return the top cosine similarity score for a request against indexed entry points (0.0 if empty)."""
        hits = self.entry_point_index.search(request, top_k=1)
        return float(hits[0][0]) if hits else 0.0

    def use(
        self,
        request: str,
        target_model: Any | None = None,
        similarity_threshold: float | None = None,
        invocation_logger: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any] | bool:
        """Invoke the cache on a natural-language request (returns False on miss, raises CacheInvocationError on error)."""
        from .invoker import ARCInvoker

        thresh = self.similarity_threshold if similarity_threshold is None else similarity_threshold
        invoker = ARCInvoker(self, similarity_threshold=thresh)
        result = invoker.invoke(
            request,
            target_model=target_model,
            invocation_logger=invocation_logger,
        )
        if result is False:
            return False
        return result.to_dict()

    def save(self, directory: str | Path) -> Path:
        """Serialise entries and index records to disk in a human-inspectable directory."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        entries_payload = {
            "similarity_threshold": self.similarity_threshold,
            "entries": {eid: entry.to_dict() for eid, entry in self.entries.items()},
        }
        (out_dir / "entries.json").write_text(json.dumps(entries_payload, indent=2) + "\n", encoding="utf-8")

        index_payload = {
            "embedder_backend": self.embedder.backend_name,
            "entry_points": self.entry_point_index.to_records(),
            "functions": self.function_index.to_records(),
        }
        (out_dir / "index.json").write_text(json.dumps(index_payload, indent=2) + "\n", encoding="utf-8")

        # Write readable function source snapshot for human/AI inspection (Section 1 / 4)
        fn_dir = out_dir / "functions"
        fn_dir.mkdir(exist_ok=True)
        for entry in self.entries.values():
            for fn_name, fn_spec in entry.functions.items():
                header = f'"""{fn_spec.description}"""\n\n'
                (fn_dir / f"{fn_name}.py").write_text(header + fn_spec.source_code.rstrip() + "\n", encoding="utf-8")
        return out_dir

    @classmethod
    def load(
        cls,
        directory: str | Path,
        embedder: Embedder | None = None,
        use_faiss: bool = True,
    ) -> "AgenticReasoningCache":
        """Deserialise a saved AgenticReasoningCache from disk."""
        in_dir = Path(directory)
        raw = json.loads((in_dir / "entries.json").read_text(encoding="utf-8"))
        cache = cls(
            embedder=embedder,
            use_faiss=use_faiss,
            similarity_threshold=float(raw.get("similarity_threshold", 0.28)),
        )
        for entry_data in raw.get("entries", {}).values():
            cache.register_entry(CacheEntry.from_dict(entry_data))
        return cache
