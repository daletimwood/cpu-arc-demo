"""Data structures for Agentic Reasoning Cache (ARC) entries and semantic functions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ParameterSpec:
    """Natural-language specification of a variable parameter in a query template."""

    name: str
    description: str
    d_type: str = "str"
    format_example: str = ""
    validity_range: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ParameterSpec":
        return cls(
            name=data["name"],
            description=data["description"],
            d_type=data.get("d_type", "str"),
            format_example=data.get("format_example", ""),
            validity_range=data.get("validity_range", ""),
        )


@dataclass
class SemanticFunctionSpec:
    """An independently invokable semantic function in an ARC entry."""

    name: str
    description: str
    source_code: str
    input_descriptions: list[str] = field(default_factory=list)
    output_descriptions: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    is_root: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SemanticFunctionSpec":
        return cls(
            name=data["name"],
            description=data["description"],
            source_code=data["source_code"],
            input_descriptions=list(data.get("input_descriptions", [])),
            output_descriptions=list(data.get("output_descriptions", [])),
            dependencies=list(data.get("dependencies", [])),
            is_root=bool(data.get("is_root", False)),
        )


@dataclass
class CacheEntry:
    """Complete Agentic Reasoning Cache entry produced by the 5-phase Builder."""

    entry_id: str
    problem_class: str
    query_template: str
    original_query: str
    root_description: str
    root_function_name: str
    parameters: list[ParameterSpec] = field(default_factory=list)
    functions: dict[str, SemanticFunctionSpec] = field(default_factory=dict)
    expected_output: Any = None
    source_model: str = "claude-sonnet-4-6"
    granularity: str = "medium"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def entry_points(self) -> list[str]:
        """Both the generic input template and the original query are indexed (Section 2.2.1)."""
        points = []
        for text in (self.query_template, self.original_query, self.root_description):
            if text and text not in points:
                points.append(text)
        return points

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "problem_class": self.problem_class,
            "query_template": self.query_template,
            "original_query": self.original_query,
            "root_description": self.root_description,
            "root_function_name": self.root_function_name,
            "parameters": [p.to_dict() for p in self.parameters],
            "functions": {k: v.to_dict() for k, v in self.functions.items()},
            "expected_output": self.expected_output,
            "source_model": self.source_model,
            "granularity": self.granularity,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CacheEntry":
        return cls(
            entry_id=data["entry_id"],
            problem_class=data["problem_class"],
            query_template=data["query_template"],
            original_query=data["original_query"],
            root_description=data["root_description"],
            root_function_name=data["root_function_name"],
            parameters=[ParameterSpec.from_dict(p) for p in data.get("parameters", [])],
            functions={
                k: SemanticFunctionSpec.from_dict(v)
                for k, v in data.get("functions", {}).items()
            },
            expected_output=data.get("expected_output"),
            source_model=data.get("source_model", "claude-sonnet-4-6"),
            granularity=data.get("granularity", "medium"),
            metadata=dict(data.get("metadata", {})),
        )
