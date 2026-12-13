"""Local client for inkbench (the deployed 'inkbench' app).

Bench (one server per problem, inputs cached on the GPU in its snapshot):
  python -m inkbench.ib --unit moe_swiglu_softcap --points 8192x1,1024x8 --solution inkbench/solutions/glu_triton.py
Options: --reps N --rounds N --warmup N --seeds 0,1 --skew 1.0 --rtol-bf16 8e-3
Nsight on a fresh process: --nsight ncu|nsys [--nsight-args "..."] [--impl halo|solution]"""

import argparse
import json
import time
from pathlib import Path

import modal

from inkbench.rev import PACKAGE, code_rev

HERE = PACKAGE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", required=True)
    ap.add_argument("--points", default="1024x1,8192x1")
    ap.add_argument("--solution")
    ap.add_argument("--gpu", default="H100", choices=["RTX-PRO-6000", "H200", "H100", "B200"])
    ap.add_argument("--app", help="default: inkbench (RTX) or inkbench-<gpu>")
    ap.add_argument("--recipe", default="sol", choices=["sol", "full", "source"],
                    help="ncu: recipes from the ncu-report skill")
    ap.add_argument("--profile", action="store_true",
                    help="nsight: one pass per phase and per case, report weighted by step")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--skew", type=float)
    ap.add_argument("--rank", type=int, help="LoRA rank of the proj_lora_* problems (16 by default, the line's rank)")
    ap.add_argument("--rtol-bf16", type=float, default=8e-3)
    ap.add_argument("--nsight", choices=["ncu", "nsys"])
    ap.add_argument("--nsight-args", default="")
    ap.add_argument("--memory", action="store_true", help="memory profile (phases, kept tensors, peak, HTML timeline)")
    ap.add_argument("--cases", help="case indices for --memory, e.g. 0,1")
    ap.add_argument("--impl", default="solution", choices=["halo", "solution"])
    a = ap.parse_args()
    a.app = a.app or ("inkbench" if a.gpu == "RTX-PRO-6000" else f"inkbench-{a.gpu.lower()}")
    arch = {"RTX-PRO-6000": 120, "H100": 90, "H200": 90, "B200": 100}[a.gpu]
    src = Path(a.solution).read_text() if a.solution else None
    prep = None
    if src and "def prepare" in src:
        t0 = time.perf_counter()
        prep = modal.Function.from_name(a.app, "prepare_cpu").remote(src, a.unit, a.points.split(",")[0], arch)
        print(f"[prepare CPU] {prep['prepare_s']:.1f} s, {prep['cache_files']} cached files, triton {prep['triton']}, "
              f"round trip {time.perf_counter() - t0:.1f} s")
    opts = json.dumps({k: v for k, v in (("skew", a.skew), ("rank", a.rank)) if v is not None})
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    name = f"{stamp}_{a.unit}" + (f"_{Path(a.solution).stem}" if a.solution else "")
    if a.nsight:
        f = modal.Function.from_name(a.app, "nsight")
        calls = [f.spawn(a.unit, p, a.nsight, a.nsight_args, src, prep and prep["key"], a.impl, 1, a.seeds.split(",")[0],
                         a.recipe, a.profile) for p in a.points.split(",")]
        res = [c.get() for c in calls]
        if a.profile and a.nsight == "ncu":  # analysis on CPU, from the report placed on the Volume
            analyze = modal.Function.from_name(a.app, "ncu_analyze")
            for r, p in zip(res, a.points.split(",")):
                if r["returncode"] == 0:
                    r["summary"] = analyze.remote(r["dir"], f"{a.unit} @ {p} — {a.impl} — {a.gpu} — ncu {a.recipe}")
        for r in res:
            print(f"[{a.nsight}] return code {r['returncode']}, {r['seconds']:.0f} s, report {r['dir']}")
            print(r["summary"][:12000] or r["stderr_tail"] or r["stdout_tail"])
        (out_dir / f"{name}_{a.nsight}_{a.recipe}.md").write_text("\n\n".join(r["summary"] for r in res) + "\n")
        (out_dir / f"{name}_{a.nsight}.json").write_text(json.dumps(res, indent=1))
        return
    server = modal.Cls.from_name(a.app, "ProblemServer")
    rev, results = code_rev(), []
    if a.memory:
        ids = [int(c) for c in a.cases.split(",")] if a.cases else None
        mem_dir = out_dir / "memory"
        mem_dir.mkdir(exist_ok=True)
        for p in a.points.split(","):
            srv = server(unit=a.unit, point=p, seeds=a.seeds, opts=opts, rev=rev)
            res = srv.memory.remote(src, prep and prep["key"], prep and prep["artifacts"], ids,
                                    cache_files=prep and prep.get("files"))
            for row in res["cases"]:
                for label, m in row["impls"].items():
                    html = mem_dir / f"{name}_{p}_c{row['case']}_{label}.html"
                    html.write_text(m.pop("html"))
                    print(f"[timeline] {html}")
            (mem_dir / f"{name}_{p}.md").write_text(res["markdown"])
            (mem_dir / f"{name}_{p}.json").write_text(json.dumps(res, indent=1))
            print(res["markdown"])
        return
    calls = []
    for p in a.points.split(","):  # one server per point, launched in parallel
        srv = server(unit=a.unit, point=p, seeds=a.seeds, opts=opts, rev=rev)
        calls.append((p, time.perf_counter(), srv.run.spawn(src, prep and prep["key"], prep and prep["artifacts"],
                                                             a.reps, a.rounds, a.warmup, a.rtol_bf16,
                                                             cache_files=prep and prep.get("files"))))
    for p, t0, call in calls:
        r = call.get()
        r["roundtrip_s"] = time.perf_counter() - t0
        results.append(r)
        print(f"[{p}] round trip {r['roundtrip_s']:.1f} s (server {r['server_s']:.1f} s)")
    (out_dir / f"{name}.json").write_text(json.dumps({"prepare": prep, "results": results}, indent=1, default=str))
    md = "\n\n".join(r["markdown"] for r in results)
    (out_dir / f"{name}.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
