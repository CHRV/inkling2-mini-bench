"""Local client of UnitBench (deployed app "inkling-mini-unit-bench"): sends the SOURCE of a candidate, returns the
gate table (numerical first, then fwd / recompute / bwd and memory), and measures the end-to-end latency
of each call (first call = snapshot restore or creation; the following ones = warm container).

  python bench/cmp.py --unit moe_swiglu_softcap --candidate bench/cand/glu_fused.py --points 1024x1
  python bench/cmp.py --time-units [--points 1024x1] [--units attn_residual,short_conv]
  python bench/cmp.py --info
  python bench/cmp.py --cpu ...      # UnitBenchCPU (tiny bundle of the smoke test): no GPU
Results: bench/results/cmp/<timestamp>_<unit>.{md,json}."""

# ruff: noqa: T201

import argparse
import json
import time
from pathlib import Path

import modal

APP = "inkling-mini-unit-bench"
HERE = Path(__file__).resolve().parent


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--unit")
    p.add_argument("--candidate", help="Python file defining candidate(base) (sent as a string)")
    p.add_argument("--factory", help="file exposing FACTORIES (e.g. bench/examples/glu_unit.py): name of the factory "
                   "to use as candidate(base); the file is not modified, one line is appended to the string")
    p.add_argument("--points", help="comma-separated list; default: all the captures in the bundle")
    p.add_argument("--rtol", type=float)
    p.add_argument("--warmup", type=int)
    p.add_argument("--reps", type=int)
    p.add_argument("--repeat", type=int, default=1, help="repeat the call to measure the warm latency")
    p.add_argument("--time-units", action="store_true")
    p.add_argument("--units")
    p.add_argument("--info", action="store_true")
    p.add_argument("--cpu", action="store_true", help="UnitBenchCPU instead of UnitBench (GPU)")
    a = p.parse_args()
    cls = modal.Cls.from_name(APP, "UnitBenchCPU" if a.cpu else "UnitBench")
    bench = cls()
    points = a.points.split(",") if a.points else None
    opts = {k: v for k, v in {"warmup": a.warmup, "reps": a.reps}.items() if v is not None}
    out_dir = HERE / "results" / "cmp"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    latencies = []
    result = None
    for i in range(a.repeat):
        t0 = time.perf_counter()
        if a.info:
            result = bench.info.remote()
        elif a.time_units:
            result = bench.time_units.remote(a.units.split(",") if a.units else None, points, **opts)
        else:
            if not a.candidate:
                p.error("--candidate is required (or --time-units / --info)")
            src = Path(a.candidate).read_text()
            if a.factory:
                src += f"\n\ncandidate = FACTORIES[{a.factory!r}]\n"
            result = bench.compare.remote(a.unit, src, points, a.rtol, **opts)
        latencies.append(time.perf_counter() - t0)
        print(f"[cmp] call {i + 1}: {latencies[-1]:.2f} s end to end"
              + (f" (server {result.get('server_s', 0):.2f} s)" if isinstance(result, dict) and "server_s" in result else ""))
    name = "info" if a.info else ("time_units" if a.time_units else (result or {}).get("unit", "cmp"))
    (out_dir / f"{stamp}_{name}.json").write_text(json.dumps({"latency_s": latencies, "result": result}, indent=1, default=str))
    if a.info:
        print(json.dumps(result, indent=1, default=str)[:6000])
    elif a.time_units:
        text = "\n\n".join(v["markdown"] for v in result.values())
        (out_dir / f"{stamp}_{name}.md").write_text(text)
        print(text[:12000])
    else:
        (out_dir / f"{stamp}_{name}.md").write_text(result["table"])
        print(result["table"])
        print(f"verdict {result['verdict']} (rtol {result['rtol']}) ; gain ms/step per point: {result['gain_ms_per_step']}")
    print(f"[cmp] latencies: {', '.join(f'{x:.2f}' for x in latencies)} s ; written to {out_dir}")
    return 0 if (a.info or a.time_units or result["verdict"] == "pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
