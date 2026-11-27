"""Unit tests for arc.context runtime primitives and layered scoping."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arc.context import (  # noqa: E402
    Context,
    convert,
    do,
    extract,
    invoke_tool,
    lm,
    load,
    narrate,
    smart_convert,
)


class _DummyLiteralTarget:
    def complete(self, prompt: str) -> str:
        if "python literal" in prompt.lower():
            return "[1, 2, 3]"
        if "temperature unit" in prompt.lower():
            return "C"
        return "42.5"


class TestContextPrimitives(unittest.TestCase):
    def test_layered_scoping_and_load(self) -> None:
        ctx = Context(initial_payload={"the temperature value": "27 C"})
        self.assertEqual(load(ctx, "temperature value", d_type=str), "27 C")

        ctx.push_layer({"the temperature value": "300 K"})
        self.assertEqual(load(ctx, "temperature value", d_type=str), "300 K")

        ctx.pop_layer()
        self.assertEqual(load(ctx, "temperature value", d_type=str), "27 C")

    def test_do_isolates_layer_and_indents_narration(self) -> None:
        ctx = Context(initial_payload={"outer value": 10})

        def child(c: Context) -> dict:
            val = load(c, "input integer value", d_type=int)
            narrate(c, f"Child received {val}")
            return {"doubled result": val * 2}

        ctx.register_function("double_it", "Double an integer value", child)
        res = do(ctx, "Double an integer value", payloads={"input integer value": "21"})
        self.assertEqual(load(res, "doubled result", d_type=int, ctx=ctx), 42)
        self.assertEqual(len(ctx.layers), 1)
        self.assertEqual(ctx.narration_trace, ["    Child received 21"])

    def test_lm_extract_convert_smart_convert_and_tool(self) -> None:
        logs: list[dict] = []
        ctx = Context(
            target_model=_DummyLiteralTarget(),
            tools={"add": lambda a, b: a + b},
            invocation_logger=logs.append,
        )
        self.assertEqual(lm(ctx, "What is the temperature unit?"), "C")
        self.assertEqual(extract(ctx, "mass 42.5 kg", "numeric mass", d_type=float), 42.5)
        self.assertEqual(convert(ctx, "12", int), 12)
        self.assertEqual(smart_convert(ctx, "unparseable-list", list), [1, 2, 3])
        self.assertEqual(invoke_tool(ctx, "add", {"a": 3, "b": 4}), 7)
        self.assertEqual([r["role"] for r in logs], ["target", "extractor", "converter"])
        with self.assertRaises(KeyError):
            invoke_tool(ctx, "missing_tool", {})


if __name__ == "__main__":
    unittest.main()
