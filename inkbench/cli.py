"""Runs one problem in a fresh process, to launch it under ncu or nsys (which must start the process).

python -m inkbench.cli --unit U --point P [--solution F] [--cache-key K] [--reps 1] [--rounds 1] [--seeds 0]
The phases carry the NVTX ranges ink:<unit>:halo and ink:<unit>:solution."""

import argparse
import json
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", required=True)
    ap.add_argument("--point", required=True)
    ap.add_argument("--solution")
    ap.add_argument("--cache-dir")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--opts", default="{}")
    ap.add_argument("--cases", help="indices of the cases to keep, e.g. 0,3 (default: all)")
    ap.add_argument("--profile", action="store_true", help="one pass per phase under NVTX 'prof' (for ncu/nsys)")
    ap.add_argument("--impl", default="halo", choices=["halo", "solution"])
    ap.add_argument("--table", help="JSON file to write the case table to (--profile mode)")
    a = ap.parse_args()
    if a.cache_dir:
        os.environ["TRITON_CACHE_DIR"] = a.cache_dir
    from inkbench import harness

    src = Path(a.solution).read_text() if a.solution else None
    if a.profile:
        import torch

        arch = torch.cuda.get_device_capability()
        table = harness.profile_pass(a.unit, a.point, src, a.impl, arch=arch[0] * 10 + arch[1], opts=json.loads(a.opts))
        if a.table:
            Path(a.table).write_text(json.dumps(table, indent=1))
        print(f"[profile] {len(table)} cases")
        return
    cases = None
    if a.cases:
        import torch

        from inkbench import problems

        every = problems.cases(a.unit, a.point, torch.device("cuda"), **json.loads(a.opts))
        cases = [every[int(i)] for i in a.cases.split(",")]
    res = harness.run(a.unit, a.point, src, warmup=a.warmup, reps=a.reps, rounds=a.rounds,
                      seeds=tuple(int(s) for s in a.seeds.split(",")), opts=json.loads(a.opts), cases=cases)
    print(harness.to_markdown(res))


if __name__ == "__main__":
    main()
