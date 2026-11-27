"""Unit tests for static ARCCompiler (Section 2.2.3)."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arc.cache import AgenticReasoningCache  # noqa: E402
from arc.compiler import ARCCompiler  # noqa: E402


CACHE_DIR = ROOT / "examples" / "ideal_gas_law" / "cache"
COMPILED_PATH = ROOT / "examples" / "ideal_gas_law" / "compiled" / "ideal_gas_law_compiled.py"


class TestARCCompiler(unittest.TestCase):
    def test_compiled_module_has_no_dynamic_lookup_and_matches_runtime(self) -> None:
        cache = AgenticReasoningCache.load(CACHE_DIR, use_faiss=False)
        entry = cache.entries["scibench_ideal_gas_001"]
        compiled_src = ARCCompiler().compile_entry(entry)

        # No load()/do()/SemanticIndex remain in compiled code; lm() and extract() survive
        self.assertNotIn("do(ctx", compiled_src)
        self.assertNotIn("load(ctx", compiled_src)
        self.assertNotIn("SemanticIndex", compiled_src)
        self.assertIn("extract(ctx", compiled_src)
        self.assertIn("lm(ctx", compiled_src)

        with tempfile.TemporaryDirectory() as tmp:
            mod_path = Path(tmp) / "compiled_test.py"
            mod_path.write_text(compiled_src, encoding="utf-8")
            spec = importlib.util.spec_from_file_location("compiled_test", mod_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            res = mod.run(
                molar_amount="10.0 mol",
                volume="4.860 dm^3",
                temperature="27 C",
                gas_name="ethane",
                gas_model="perfect gas",
            )
            self.assertAlmostEqual(res["outputs"]["the calculated pressure in kPa"], 5132.10, places=2)
            self.assertAlmostEqual(res["outputs"]["the calculated pressure in atm"], 50.65, places=2)

    def test_committed_compiled_artifact_matches_compiler_output(self) -> None:
        cache = AgenticReasoningCache.load(CACHE_DIR, use_faiss=False)
        entry = cache.entries["scibench_ideal_gas_001"]
        expected = ARCCompiler().compile_entry(entry)
        actual = COMPILED_PATH.read_text(encoding="utf-8")
        self.assertEqual(actual, expected)

    def test_appendix_b_thermodynamics_compiles_and_returns_zero_work(self) -> None:
        from arc.entry import CacheEntry, ParameterSpec, SemanticFunctionSpec

        classify_src = '''def semantic_function(ctx):
    volume_constraint = load(ctx, "constraint on the volume during the process", d_type=str)
    narrate(ctx, f"Volume constraint: {volume_constraint}")
    is_const = any(kw in volume_constraint.lower() for kw in ["fixed", "constant", "unchanging"])
    ptype = "isochoric" if is_const else "general"
    return {"process type": ptype, "is volume constant": is_const}
'''
        root_src = '''def semantic_function(ctx):
    volume_constraint = load(ctx, "constraint on the volume during the process", d_type=str)
    equation_of_state = load(ctx, "equation of state governing the gas behavior", d_type=str)
    res = do(
        ctx,
        "Classify the thermodynamic process type based on volume constraint",
        payloads={"constraint on the volume during the process": volume_constraint},
    )
    is_const = load(res, "is volume constant", d_type=bool, ctx=ctx)
    narrate(ctx, f"Isochoric={is_const}, EOS={equation_of_state}")
    work_value = 0 if is_const else None
    return {"work value": work_value}
'''
        entry = CacheEntry(
            entry_id="scibench_thermo_appendix_b",
            problem_class="thermodynamics_work",
            query_template="Calculate work w for a gas under <volume_constraint> using <equation_of_state>.",
            original_query="A sample of 2.0 mol CO2 occupies a fixed volume of 15.0 dm^3 using van der Waals. Calculate w.",
            root_description="Calculate work done by a gas during a thermodynamic process",
            root_function_name="calculate_work",
            parameters=[
                ParameterSpec("volume_constraint", "constraint on the volume during the process", "str", "fixed"),
                ParameterSpec("equation_of_state", "equation of state governing the gas behavior", "str", "van der Waals"),
            ],
            functions={
                "classify_process": SemanticFunctionSpec(
                    name="classify_process",
                    description="Classify the thermodynamic process type based on volume constraint",
                    source_code=classify_src,
                    dependencies=[],
                    is_root=False,
                ),
                "calculate_work": SemanticFunctionSpec(
                    name="calculate_work",
                    description="Calculate work done by a gas during a thermodynamic process",
                    source_code=root_src,
                    dependencies=["classify_process"],
                    is_root=True,
                ),
            },
        )
        compiled_src = ARCCompiler().compile_entry(entry)
        self.assertNotIn("do(ctx", compiled_src)
        self.assertNotIn("load(ctx", compiled_src)
        with tempfile.TemporaryDirectory() as tmp:
            mod_path = Path(tmp) / "thermo_compiled.py"
            mod_path.write_text(compiled_src, encoding="utf-8")
            spec = importlib.util.spec_from_file_location("thermo_compiled", mod_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            out = mod.run(volume_constraint="fixed", equation_of_state="van der Waals")
            self.assertEqual(out["outputs"]["work value"], 0)


if __name__ == "__main__":
    unittest.main()
