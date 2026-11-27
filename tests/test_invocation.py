"""Unit tests for IS1-IS4 cache invocation, persistence, gating wrapper, and perturbations."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arc.builder import BuildBudgetExceededError, BuildTrace, CacheBuilder  # noqa: E402
from arc.cache import AgenticReasoningCache, CacheInvocationError, validate_semantic_function_ast  # noqa: E402
from serve import serve  # noqa: E402


CACHE_DIR = ROOT / "examples" / "ideal_gas_law" / "cache"


class TestIdealGasInvocation(unittest.TestCase):
    def setUp(self) -> None:
        self.cache = AgenticReasoningCache.load(CACHE_DIR, use_faiss=False)

    def test_original_scibench_query_matches_appendix_a(self) -> None:
        q = (
            "Suppose that 10.0 mol C2H6(g) is confined to 4.860 dm^3 at 27 C. "
            "Predict the pressure exerted by the ethane from the perfect gas."
        )
        res = self.cache.use(q)
        self.assertIsInstance(res, dict)
        assert isinstance(res, dict)
        outputs = res["outputs"]
        self.assertAlmostEqual(outputs["the calculated pressure in kPa"], 5132.10, places=2)
        self.assertAlmostEqual(outputs["the calculated pressure in MPa"], 5.13, places=2)
        self.assertAlmostEqual(outputs["the calculated pressure in bar"], 51.32, places=2)
        self.assertAlmostEqual(outputs["the calculated pressure in atm"], 50.65, places=2)
        self.assertGreaterEqual(len(res["narration"]), 10)

    def test_phrasal_and_parametric_perturbations(self) -> None:
        phrasal = (
            "10.0 mol of ethane gas is held inside a 4.860 dm^3 vessel at 27 C. "
            "What pressure does it exert under the perfect gas law?"
        )
        res_p = self.cache.use(phrasal)
        self.assertIsInstance(res_p, dict)
        assert isinstance(res_p, dict)
        self.assertAlmostEqual(res_p["outputs"]["the calculated pressure in kPa"], 5132.10, places=2)

        parametric = (
            "Suppose that 5.0 mol nitrogen is confined to 2.50 dm^3 at 300 K. "
            "Predict the pressure exerted by the gas from the ideal gas law."
        )
        res_v = self.cache.use(parametric)
        self.assertIsInstance(res_v, dict)
        assert isinstance(res_v, dict)
        # P = 5.0 * 8.314 * 300 / 2.50 = 4988.40 kPa
        self.assertAlmostEqual(res_v["outputs"]["the calculated pressure in kPa"], 4988.40, places=2)

    def test_serve_falls_back_on_miss_and_error(self) -> None:
        miss = serve(
            "Compare HTTP/2 multiplexing with HTTP/3 QUIC transport.",
            cache=self.cache,
            llm_fallback=lambda req: f"LLM:{req}",
        )
        self.assertEqual(miss["source"], "llm_fallback")
        self.assertEqual(miss["reason"], "cache_miss")
        self.assertIsNotNone(miss["similarity"])
        self.assertEqual(miss["threshold"], self.cache.similarity_threshold)

        class _BrokenCache:
            similarity_threshold = 0.28

            def best_similarity(self, request: str) -> float:
                return 0.9

            def use(self, request: str, **kwargs):
                raise CacheInvocationError("boom")

        err = serve("anything", cache=_BrokenCache(), llm_fallback=lambda req: "fallback_ok")  # type: ignore[arg-type]
        self.assertEqual(err["source"], "llm_fallback")
        self.assertEqual(err["result"], "fallback_ok")

        # C-008 A2: unexpected non-CacheInvocationError also falls through cleanly to LLM
        class _UnexpectedErrorCache:
            similarity_threshold = 0.28

            def best_similarity(self, request: str) -> float:
                return 0.9

            def use(self, request: str, **kwargs):
                raise KeyError("unregistered tool")

        err2 = serve("anything", cache=_UnexpectedErrorCache(), llm_fallback=lambda req: "fallback_a2")  # type: ignore[arg-type]
        self.assertEqual(err2["source"], "llm_fallback")
        self.assertIn("unexpected_cache_error", err2["reason"])
        self.assertEqual(err2["result"], "fallback_a2")

    def test_serve_invocation_logger_tags_appendix_d_roles(self) -> None:
        logs: list[dict] = []
        q = (
            "Suppose that 10.0 mol C2H6(g) is confined to 4.860 dm^3 at 27 C. "
            "Predict the pressure exerted by the ethane from the perfect gas."
        )
        resp = serve(q, cache=self.cache, llm_fallback=lambda req: "fallback", invocation_logger=logs.append)
        self.assertEqual(resp["source"], "arc_cache")
        roles = {r["role"] for r in logs}
        self.assertIn("extractor", roles)
        self.assertIn("target", roles)

    def test_builder_timeout_deterministic_gate_budget_and_separate_judge(self) -> None:
        import json

        class _StubModel:
            def __init__(self, model_name: str, code: str) -> None:
                self.model_name = model_name
                self.code = code
                self.calls = 0

            def complete(self, system: str, prompt: str) -> str:
                self.calls += 1
                if "Phase 1" in system:
                    return json.dumps({"user_input": "compute x", "expected_output": {"ans": 4}})
                if "Phase 2" in system:
                    return json.dumps({"operations": [{"name": "f", "description": "compute", "inputs": [], "reusable": False}]})
                if "Phase 3" in system:
                    return json.dumps({"problem_class": "demo", "query_template": "compute <x>", "parameters": [], "concrete_values": {}})
                if "Phase 4" in system:
                    return json.dumps({
                        "root_function": "f",
                        "functions": [{"name": "f", "description": "compute", "dependencies": [], "is_root": True, "sample_payload": {}, "expected_keys": ["ans"]}],
                    })
                if "Phase 5" in system:
                    return self.code
                return json.dumps({"passed": True, "feedback": "ok"})

        class _RecordingJudge:
            model_name = "cross-family-judge"

            def __init__(self) -> None:
                self.calls = 0

            def complete(self, system: str, prompt: str) -> str:
                self.calls += 1
                return json.dumps({"passed": True, "feedback": "ok"})

        trace = BuildTrace(entry_id="t1", query="compute x", transcript="answer is 4", golden_answer={"ans": 4})

        # 1. Execution timeout stops infinite loop before judge is called
        loop_code = "def semantic_function(ctx):\n    narrate(ctx, 'loop')\n    while True:\n        pass\n    return {'ans': 4}\n"
        judge1 = _RecordingJudge()
        b1 = CacheBuilder(_StubModel("b", loop_code), judge_model=judge1, max_retries=1, exec_timeout_seconds=0.15)
        with self.assertRaises(RuntimeError) as ctx1:
            b1.build(trace)
        self.assertIn("timeout", str(ctx1.exception).lower())
        self.assertEqual(judge1.calls, 0)

        # 2. Deterministic output check rejects missing expected_keys before judge is called
        bad_key_code = "def semantic_function(ctx):\n    narrate(ctx, 'ok')\n    return {'wrong': 4}\n"
        judge2 = _RecordingJudge()
        b2 = CacheBuilder(_StubModel("b", bad_key_code), judge_model=judge2, max_retries=1)
        with self.assertRaises(RuntimeError) as ctx2:
            b2.build(trace)
        self.assertIn("Missing expected output key", str(ctx2.exception))
        self.assertEqual(judge2.calls, 0)

        # 3. Hard call budget raises BuildBudgetExceededError
        good_code = "def semantic_function(ctx):\n    narrate(ctx, 'ok')\n    return {'ans': 4}\n"
        b3 = CacheBuilder(_StubModel("b", good_code), judge_model=_RecordingJudge(), max_builder_calls=2)
        with self.assertRaises(BuildBudgetExceededError):
            b3.build(trace)

        # 4. Separate cross-family judge is called (unit + Stage 1 concrete + Stage 2 robustness)
        judge4 = _RecordingJudge()
        b4 = CacheBuilder(_StubModel("b", good_code), judge_model=judge4, robustness_rounds=1)
        b4.build(trace)
        self.assertEqual(judge4.calls, 3)

    def test_save_and_reload_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.cache.save(tmp)
            reloaded = AgenticReasoningCache.load(tmp, use_faiss=False)
            res = reloaded.use(
                "Suppose that 10.0 mol C2H6(g) is confined to 4.860 dm^3 at 27 C. Predict the pressure exerted by the ethane from the perfect gas."
            )
            self.assertIsInstance(res, dict)

    def test_ast_validator_blocks_unsafe_code(self) -> None:
        unsafe = "import os\ndef semantic_function(ctx):\n    return {}\n"
        with self.assertRaises(ValueError):
            validate_semantic_function_ast(unsafe)


if __name__ == "__main__":
    unittest.main()
