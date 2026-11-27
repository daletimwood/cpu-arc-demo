#!/usr/bin/env python3
"""Build and compile the ideal gas law CPU-ARC cache (Appendix A).

Usage:
    python3 examples/ideal_gas_law/build_cache.py           # Offline Appendix A reference build
    ANTHROPIC_API_KEY=... python3 examples/ideal_gas_law/build_cache.py --live
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arc import (  # noqa: E402
    ARCCompiler,
    AgenticReasoningCache,
    AnthropicBuilderModel,
    AnthropicTargetModel,
    CacheBuilder,
)
from arc.builder import BuildTrace, DEFAULT_SOURCE_MODEL  # noqa: E402


CONVERT_TEMP_CODE = '''def semantic_function(ctx):
    """Convert a temperature value from Celsius or Kelvin to Kelvin."""
    temp_with_unit = load(ctx, "the temperature value with unit", d_type=str)
    narrate(ctx, f"Received temperature specification: {temp_with_unit}")

    temp_value = extract(ctx, temp_with_unit, "the numeric temperature value", d_type=float)
    narrate(ctx, f"Extracted numeric temperature value: {temp_value}")

    temp_unit = lm(
        ctx,
        f"What is the temperature unit in '{temp_with_unit}'? Reply with exactly one of: C, K",
    )
    temp_unit = temp_unit.strip().upper()
    narrate(ctx, f"Detected temperature unit: {temp_unit}")

    if "C" in temp_unit:
        temp_kelvin = temp_value + 273.0
        narrate(ctx, f"{temp_value} C + 273 = {temp_kelvin} K")
    else:
        temp_kelvin = temp_value
        narrate(ctx, f"Already in Kelvin: {temp_kelvin} K")

    return {"the temperature in Kelvin": temp_kelvin}
'''

CONVERT_PRESSURE_CODE = '''def semantic_function(ctx):
    """Convert a pressure value from kPa to multiple common units including MPa, bar, and atm."""
    pressure_kpa = load(ctx, "the pressure value in kilopascals (kPa)", d_type=float)
    pressure_mpa = round(pressure_kpa / 1000.0, 4)
    pressure_bar = round(pressure_kpa / 100.0, 2)
    pressure_atm = round(pressure_kpa / 101.325, 2)

    narrate(ctx, f"{pressure_kpa:.2f} kPa / 1000 = {pressure_mpa:.2f} MPa")
    narrate(ctx, f"{pressure_kpa:.2f} kPa / 100 = {pressure_bar:.2f} bar")
    narrate(ctx, f"{pressure_kpa:.2f} kPa / 101.325 = {pressure_atm:.2f} atm")

    return {
        "the pressure in kPa": round(pressure_kpa, 2),
        "the pressure in MPa": round(pressure_mpa, 2),
        "the pressure in bar": pressure_bar,
        "the pressure in atm": pressure_atm,
    }
'''

COMPUTE_IDEAL_GAS_CODE = '''def semantic_function(ctx):
    """Calculate the pressure exerted by a gas using PV = nRT, rearranged to P = nRT/V."""
    molar_amount_str = load(ctx, "the molar amount of gas with unit", d_type=str)
    volume_str = load(ctx, "the volume of the container with unit", d_type=str)
    temperature_str = load(ctx, "the temperature with unit", d_type=str)
    gas_name = load(ctx, "the common name of the gas", d_type=str)
    gas_model = load(ctx, "the gas model or assumption to use", d_type=str)

    narrate(ctx, f"Calculating pressure for {gas_name} using the {gas_model} law")
    narrate(ctx, f"Given: n = {molar_amount_str}, V = {volume_str}, T = {temperature_str}")

    n = extract(ctx, molar_amount_str, "the numeric molar amount", d_type=float)
    narrate(ctx, f"Extracted amount of substance: n = {n} mol")

    volume_value = extract(ctx, volume_str, "the numeric volume value", d_type=float)
    narrate(ctx, f"Extracted volume: V = {volume_value} dm^3")

    narrate(ctx, "Converting temperature...")
    temp_result = do(
        ctx,
        "Convert a temperature value from Celsius or Kelvin to Kelvin given a temperature string with unit",
        payloads={"the temperature value with unit": temperature_str},
    )
    T = load(temp_result, "the temperature in Kelvin", d_type=float, ctx=ctx)
    narrate(ctx, f"Temperature in Kelvin: T = {T} K")

    R = 8.314
    narrate(ctx, f"Using R = {R} kPa*dm^3*mol^-1*K^-1")
    narrate(ctx, f"P = nRT/V = {n} * {R} * {T} / {volume_value}")

    pressure_kpa = round(n * R * T / volume_value, 2)
    narrate(ctx, f"P = {pressure_kpa:.2f} kPa")

    narrate(ctx, "Converting pressure to other units...")
    pressure_result = do(
        ctx,
        "Convert a pressure value from kPa to multiple common units including MPa, bar, and atm",
        payloads={"the pressure value in kilopascals (kPa)": pressure_kpa},
    )

    pressure_mpa = load(pressure_result, "the pressure in MPa", d_type=float, ctx=ctx)
    pressure_bar = load(pressure_result, "the pressure in bar", d_type=float, ctx=ctx)
    pressure_atm = load(pressure_result, "the pressure in atm", d_type=float, ctx=ctx)
    summary = (
        f"The pressure exerted by {n} mol of {gas_name} in {volume_value} dm^3 "
        f"at {T} K is {pressure_mpa:.2f} MPa ({pressure_kpa:.2f} kPa)"
    )
    narrate(
        ctx,
        f"Final: {pressure_kpa:.2f} kPa = {pressure_mpa:.2f} MPa = "
        f"{pressure_bar:.2f} bar = {pressure_atm:.2f} atm",
    )

    return {
        "the calculated pressure in kPa": pressure_kpa,
        "the calculated pressure in MPa": pressure_mpa,
        "the calculated pressure in bar": pressure_bar,
        "the calculated pressure in atm": pressure_atm,
        "summary of the calculation": summary,
    }
'''


class OfflineAppendixABuilderModel:
    """Deterministic BuilderModel B implementing the exact Appendix A decomposition and functions."""

    def __init__(self, model_name: str = DEFAULT_SOURCE_MODEL) -> None:
        self.model_name = model_name

    def complete(self, system: str, prompt: str) -> str:
        if "Phase 1" in system:
            return json.dumps(
                {
                    "user_input": "Suppose that 10.0 mol C2H6(g) is confined to 4.860 dm^3 at 27 C. Predict the pressure exerted by the ethane from the perfect gas.",
                    "expected_output": {"kpa": 5132.10, "mpa": 5.13, "bar": 51.32, "atm": 50.65},
                }
            )
        if "Phase 2" in system:
            return json.dumps(
                {
                    "operations": [
                        {
                            "name": "convert_temperature",
                            "description": "Convert a temperature value from Celsius or Kelvin to Kelvin",
                            "inputs": ["the temperature value with unit"],
                            "reusable": True,
                        },
                        {
                            "name": "convert_pressure",
                            "description": "Convert a pressure value from kPa to multiple common units including MPa, bar, and atm",
                            "inputs": ["the pressure value in kilopascals (kPa)"],
                            "reusable": True,
                        },
                        {
                            "name": "compute_ideal_gas_pressure",
                            "description": "Calculate the pressure exerted by a gas using PV = nRT, rearranged to P = nRT/V",
                            "inputs": [
                                "the molar amount of gas with unit",
                                "the volume of the container with unit",
                                "the temperature with unit",
                                "the common name of the gas",
                                "the gas model or assumption to use",
                            ],
                            "reusable": False,
                        },
                    ]
                }
            )
        if "Phase 3" in system:
            return json.dumps(
                {
                    "problem_class": "ideal_gas_law_pressure",
                    "query_template": "Suppose that <molar_amount> <gas_name> is confined to <volume> at <temperature>. Predict the pressure exerted by the gas from the <gas_model>.",
                    "parameters": [
                        {
                            "name": "molar_amount",
                            "description": "the molar amount of gas with unit",
                            "d_type": "str",
                            "format_example": "10.0 mol",
                            "validity_range": "> 0 mol",
                        },
                        {
                            "name": "volume",
                            "description": "the volume of the container with unit",
                            "d_type": "str",
                            "format_example": "4.860 dm^3",
                            "validity_range": "> 0 dm^3",
                        },
                        {
                            "name": "temperature",
                            "description": "the temperature with unit",
                            "d_type": "str",
                            "format_example": "27 C",
                            "validity_range": "> 0 K",
                        },
                        {
                            "name": "gas_name",
                            "description": "the common name of the gas",
                            "d_type": "str",
                            "format_example": "ethane",
                            "validity_range": "non-empty gas identifier",
                        },
                        {
                            "name": "gas_model",
                            "description": "the gas model or assumption to use",
                            "d_type": "str",
                            "format_example": "perfect gas",
                            "validity_range": "perfect gas | ideal gas",
                        },
                    ],
                    "concrete_values": {
                        "the molar amount of gas with unit": "10.0 mol",
                        "the volume of the container with unit": "4.860 dm^3",
                        "the temperature with unit": "27 C",
                        "the common name of the gas": "ethane",
                        "the gas model or assumption to use": "perfect gas",
                    },
                }
            )
        if "Phase 4" in system:
            return json.dumps(
                {
                    "root_function": "compute_ideal_gas_pressure",
                    "functions": [
                        {
                            "name": "convert_temperature",
                            "description": "Convert a temperature value from Celsius or Kelvin to Kelvin given a temperature string with unit",
                            "dependencies": [],
                            "is_root": False,
                            "sample_payload": {"the temperature value with unit": "27 C"},
                            "expected_keys": ["the temperature in Kelvin"],
                        },
                        {
                            "name": "convert_pressure",
                            "description": "Convert a pressure value from kPa to multiple common units including MPa, bar, and atm",
                            "dependencies": [],
                            "is_root": False,
                            "sample_payload": {"the pressure value in kilopascals (kPa)": 5132.10},
                            "expected_keys": [
                                "the pressure in kPa",
                                "the pressure in MPa",
                                "the pressure in bar",
                                "the pressure in atm",
                            ],
                        },
                        {
                            "name": "compute_ideal_gas_pressure",
                            "description": "Calculate the pressure exerted by a gas using PV = nRT, rearranged to P = nRT/V",
                            "dependencies": ["convert_temperature", "convert_pressure"],
                            "is_root": True,
                            "sample_payload": {
                                "the molar amount of gas with unit": "10.0 mol",
                                "the volume of the container with unit": "4.860 dm^3",
                                "the temperature with unit": "27 C",
                                "the common name of the gas": "ethane",
                                "the gas model or assumption to use": "perfect gas",
                            },
                            "expected_keys": [
                                "the calculated pressure in kPa",
                                "the calculated pressure in MPa",
                                "the calculated pressure in bar",
                                "the calculated pressure in atm",
                            ],
                        },
                    ],
                }
            )
        if "Phase 5" in system:
            if "Function name: convert_temperature" in prompt:
                return CONVERT_TEMP_CODE
            if "Function name: convert_pressure" in prompt:
                return CONVERT_PRESSURE_CODE
            return COMPUTE_IDEAL_GAS_CODE
        if "Judge" in system:
            return json.dumps({"passed": True, "feedback": "Matches Appendix A reference."})
        return "{}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and compile the ideal gas law CPU-ARC cache.")
    parser.add_argument(
        "--live",
        action="store_true",
        help=f"Use live Anthropic API ({DEFAULT_SOURCE_MODEL}) via ANTHROPIC_API_KEY instead of offline Appendix A build.",
    )
    args = parser.parse_args()

    example_dir = Path(__file__).resolve().parent
    trace_file = example_dir / "traces" / "seed_traces.jsonl"
    raw_trace = json.loads(trace_file.read_text(encoding="utf-8").splitlines()[0])
    trace = BuildTrace(
        entry_id=raw_trace["entry_id"],
        query=raw_trace["query"],
        transcript=raw_trace["transcript"],
        golden_answer=raw_trace.get("golden_answer"),
    )

    if args.live:
        builder_model = AnthropicBuilderModel(model_name=DEFAULT_SOURCE_MODEL)
        target_model = AnthropicTargetModel()
    else:
        builder_model = OfflineAppendixABuilderModel(model_name=DEFAULT_SOURCE_MODEL)
        target_model = None

    cache = AgenticReasoningCache(use_faiss=False, similarity_threshold=0.28)
    builder = CacheBuilder(builder_model=builder_model, target_model=target_model)
    entry = builder.build(trace, cache=cache)

    cache_dir = example_dir / "cache"
    cache.save(cache_dir)

    compiled_dir = example_dir / "compiled"
    compiled_dir.mkdir(parents=True, exist_ok=True)
    compiled_source = ARCCompiler().compile_entry(entry)
    compiled_path = compiled_dir / "ideal_gas_law_compiled.py"
    compiled_path.write_text(compiled_source, encoding="utf-8")

    print(f"Built entry {entry.entry_id} ({len(entry.functions)} semantic functions)")
    print(f"Saved cache to: {cache_dir}")
    print(f"Saved compiled module to: {compiled_path}")


if __name__ == "__main__":
    main()
