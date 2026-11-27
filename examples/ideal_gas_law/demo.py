#!/usr/bin/env python3
"""Cold-start CPU-ARC demo on the ideal gas law example (runs without an API key)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arc import AgenticReasoningCache  # noqa: E402
from serve import serve  # noqa: E402


def mock_frontier_llm(request: str) -> str:
    return f"[SOURCE LLM FALLBACK] Solved outside cache for request: {request}"


def load_compiled_module(path: Path):
    spec = importlib.util.spec_from_file_location("ideal_gas_law_compiled", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    example_dir = Path(__file__).resolve().parent
    cache = AgenticReasoningCache.load(example_dir / "cache", use_faiss=False)
    print(f"Loaded pre-built CPU-ARC cache ({len(cache.entries)} entries, backend={cache.entry_point_index.backend_name})\n")

    queries = [
        ("Original SciBench", "Suppose that 10.0 mol C2H6(g) is confined to 4.860 dm^3 at 27 C. Predict the pressure exerted by the ethane from the perfect gas."),
        ("Phrasal perturbation", "10.0 mol of ethane gas is held inside a 4.860 dm^3 vessel at a temperature of 27 C. What pressure does it exert under the perfect gas law?"),
        ("Parametric perturbation", "Suppose that 5.0 mol nitrogen is confined to 2.50 dm^3 at 300 K. Predict the pressure exerted by the gas from the ideal gas law."),
        ("Cache miss (out-of-domain)", "Summarize the key differences between HTTP/2 multiplexing and HTTP/3 QUIC streams."),
    ]

    for label, query in queries:
        response = serve(query, cache=cache, llm_fallback=mock_frontier_llm)
        print(f"=== {label} ===")
        print(f"Source: {response['source']}")
        if response["source"] == "arc_cache":
            res = response["result"]
            print(f"Similarity: {res['similarity']:.3f} | Params: {res['extracted_params']}")
            print(f"Outputs: {res['outputs']}")
            print("Narration trace:")
            for line in res["narration"]:
                print(f"  {line}")
        else:
            print(f"Reason: {response['reason']}")
            print(f"Output: {response['result']}")
        print()

    compiled_mod = load_compiled_module(example_dir / "compiled" / "ideal_gas_law_compiled.py")
    compiled_out = compiled_mod.run(
        molar_amount="10.0 mol",
        volume="4.860 dm^3",
        temperature="27 C",
        gas_name="ethane",
        gas_model="perfect gas",
    )
    print("=== Compiled Standalone Python (Section 2.2.3) ===")
    print(f"Outputs: {compiled_out['outputs']}")


if __name__ == "__main__":
    main()
