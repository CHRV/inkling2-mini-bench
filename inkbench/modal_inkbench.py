"""inkbench on Modal: prepare() of the solution on CPU (compilation ahead of time for the target arch), then the problem
on an empty GPU restored from a snapshot (imports, config and Halo patches already loaded).

From kernelbench-muse-inkling/ (bench/ provides the row image and the volumes; inside the image, /bench is already
on the PYTHONPATH):
  Deploy: PYTHONPATH=bench modal deploy -m inkbench.modal_inkbench
  Run:    python -m inkbench.ib --unit moe_swiglu_softcap --points 8192x1 --solution inkbench/solutions/glu_triton.py"""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

import modal_bench as mb  # row image (base commit + patch), volumes

GPU = os.environ.get("INKBENCH_GPU", "RTX-PRO-6000")  # an H100 is enough for isolated kernel tests
ARCH = {"RTX-PRO-6000": 120, "H100": 90, "H200": 90, "B200": 100, "B300": 103}[GPU]
GPU_SPEC = "H100!" if GPU == "H100" else GPU  # "!": Modal does not replace the H100 with an H200
APP = os.environ.get("INKBENCH_APP", "inkbench" if GPU == "RTX-PRO-6000" else f"inkbench-{GPU.lower()}")
app = modal.App(APP)
image = mb._halo_image("hopper" if ARCH == 90 else "blackwell").add_local_python_source(
    "inkbench", ignore=["results", "**/__pycache__", "*.md"]
)
SOURCE_ROOT = "/root"  # where Modal places the local Python sources
AOT_ROOT = "/vol/inkbench/aot"


def _use_cache(key: str | None) -> str | None:
    if key is None:
        return None
    path = f"{AOT_ROOT}/{key}/triton"
    os.makedirs(path, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = path
    try:
        import triton

        triton.knobs.cache.dir = path  # Triton reads the variable at import; we also set the live knob
    except Exception:  # noqa: BLE001
        pass
    return path


def _attach_cache(key: str | None, files: dict | None) -> str | None:
    """Triton cache compiled on CPU: written locally from the bytes returned by prepare_cpu (no Volume reload, which
    fails in a warm container with open files), otherwise reloaded from the Volume."""
    if key is None:
        return None
    if files:
        path = Path(f"/tmp/inkbench_aot/{key}/triton")
        for rel, data in files.items():
            dst = path / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                dst.write_bytes(data)
        os.environ["TRITON_CACHE_DIR"] = str(path)
        try:
            import triton

            triton.knobs.cache.dir = str(path)
        except Exception:  # noqa: BLE001
            pass
        return str(path)
    mb.bench_vol.reload()
    return _use_cache(key)


def _device_arch() -> int:
    """The arch of the current GPU (90, 100, 120…): read on the GPU, not from the deployment variable."""
    import torch

    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


@app.function(image=image, scaledown_window=5, timeout=1800, volumes=mb.VOLUMES)
def prepare_cpu(solution_src: str, unit: str, point: str, arch: int = ARCH) -> dict:
    """CPU, no GPU: prepare(ctx) of the solution; the Triton cache it fills goes to the Volume."""
    key = hashlib.sha256(f"{arch}\n{solution_src}".encode()).hexdigest()[:16]
    _use_cache(key)
    from inkbench import aot, harness, problems

    mod = harness.load_solution(solution_src)
    t0 = time.perf_counter()
    artifacts = mod.prepare(harness.Ctx(unit, point, arch, problems.config())) if hasattr(mod, "prepare") else {}
    took = time.perf_counter() - t0
    mb.bench_vol.commit()
    import triton

    root = Path(f"{AOT_ROOT}/{key}/triton")
    files = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    return {"key": key, "artifacts": artifacts or {}, "prepare_s": took, "cache_files": aot.cache_files(),
            "triton": triton.__version__, "files": files}


@app.cls(image=image, gpu=GPU_SPEC, scaledown_window=5, timeout=1800, volumes=mb.VOLUMES, enable_memory_snapshot=True,
         experimental_options={"enable_gpu_snapshot": True})
class InkBench:
    @modal.enter(snap=True)
    def load(self):
        """In the snapshot: only what does not change with our code (torch, transformers, Halo, config). Our
        modules (problems, harness, solutions) are imported after restore, so they are always up to date."""
        import torch
        from halo.models.families.inkling2 import apply_inkling2_patches
        from transformers import AutoConfig
        from transformers.models.inkling2_loop import modeling_inkling2_loop  # noqa: F401

        apply_inkling2_patches()
        try:
            AutoConfig.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
        except Exception:  # noqa: BLE001
            pass
        torch.zeros(1, device="cuda")
        assert not any(name.startswith("inkbench.") and name != "inkbench.modal_inkbench" for name in sys.modules)

    @modal.method()
    def run(self, unit: str, points: list[str], solution_src: str | None = None, cache_key: str | None = None,
            artifacts: dict | None = None, opts: dict | None = None, cache_files: dict | None = None) -> list[dict]:
        if cache_key:
            _attach_cache(cache_key, cache_files)
        from inkbench import harness

        out = []
        for point in points:
            res = harness.run(unit, point, solution_src, artifacts=artifacts, arch=_device_arch(), **(opts or {}))
            res["markdown"] = harness.to_markdown(res)
            out.append(res)
        return out


@app.cls(image=image, gpu=GPU_SPEC, scaledown_window=5, timeout=1800, volumes=mb.VOLUMES, enable_memory_snapshot=True,
         experimental_options={"enable_gpu_snapshot": True})
class ProblemServer:
    """One server per problem (unit, point): production modules, weights and seed inputs already on the GPU in the
    snapshot. Each call only runs the solution, the gate and the measurements."""

    unit: str = modal.parameter()
    point: str = modal.parameter()
    seeds: str = modal.parameter(default="0,1")
    opts: str = modal.parameter(default="{}")
    rev: str = modal.parameter(default="")

    @modal.enter(snap=True)
    def load(self):
        import json as _json

        import torch

        from inkbench import harness, problems

        t0 = time.perf_counter()
        device = torch.device("cuda")
        self.cases = problems.cases(self.unit, self.point, device, **_json.loads(self.opts))
        for case in self.cases:
            for seed in (int(s) for s in self.seeds.split(",")):
                case.make_inputs(seed)
        torch.cuda.synchronize()
        self.bandwidth = harness.measure_bandwidth(device)
        self.built_s = time.perf_counter() - t0
        self.resident_mib = torch.cuda.memory_allocated(device) / 2**20

    @modal.method()
    def info(self) -> dict:
        return {"unit": self.unit, "point": self.point, "cases": len(self.cases), "built_s": self.built_s,
                "resident_mib": self.resident_mib, "bandwidth_gbs": self.bandwidth, "rev": self.rev}

    @modal.method()
    def run(self, solution_src: str | None = None, cache_key: str | None = None, artifacts: dict | None = None,
            reps: int = 10, rounds: int = 3, warmup: int = 3, rtol_bf16: float = 8e-3, rtol_fp32: float = 2e-3,
            cache_files: dict | None = None) -> dict:
        if cache_key:
            _attach_cache(cache_key, cache_files)
        from inkbench import harness

        t0 = time.perf_counter()
        res = harness.run(self.unit, self.point, solution_src, artifacts=artifacts, arch=_device_arch(),
                          seeds=tuple(int(s) for s in self.seeds.split(",")), warmup=warmup, reps=reps, rounds=rounds,
                          rtol_bf16=rtol_bf16, rtol_fp32=rtol_fp32, cases=self.cases, bandwidth=self.bandwidth)
        res["server_s"] = time.perf_counter() - t0
        res["markdown"] = harness.to_markdown(res)
        return res

    @modal.method()
    def memory(self, solution_src: str | None = None, cache_key: str | None = None, artifacts: dict | None = None,
               case_ids: list | None = None, cache_files: dict | None = None) -> dict:
        """Memory profile (phases, retained tensors, live at the peak, HTML timeline) of Halo and of the solution."""
        if cache_key:
            _attach_cache(cache_key, cache_files)
        from inkbench import harness

        res = harness.memory_profile(self.unit, self.point, solution_src, cases=self.cases, case_ids=case_ids,
                                     artifacts=artifacts, arch=_device_arch())
        res["markdown"] = harness.memory_markdown(res)
        return res


@app.function(image=image, gpu=GPU_SPEC, scaledown_window=5, timeout=3600, volumes=mb.VOLUMES)
def nsight(unit: str, point: str, tool: str = "ncu", tool_args: str = "", solution_src: str | None = None,
           cache_key: str | None = None, impl: str = "solution", reps: int = 1, seeds: str = "0",
           recipe: str = "sol", profile: bool = False) -> dict:
    """ncu or nsys on a fresh process that runs only this problem; report on the Volume, summary returned.
    profile=True: one pass per phase and per case ("prof" ranges), analyzed kernel by kernel and weighted by the step.
    recipe (ncu): sol (SOL + memory), full (--set full + PmSampling, ncu-report skill recipe 1), source (recipe 2)."""
    import shlex
    import subprocess

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(f"/vol/inkbench/nsight/{stamp}_{unit}_{point}_{impl}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["python", "-m", "inkbench.cli", "--unit", unit, "--point", point, "--reps", str(reps), "--seeds", seeds,
           "--rounds", "1"]
    if solution_src:
        sol = out_dir / "solution.py"
        sol.write_text(solution_src)
        cmd += ["--solution", str(sol)]
    if cache_key:
        cmd += ["--cache-dir", _use_cache(cache_key)]
    rng = f"ink:{unit}:{impl}/"
    table_path = out_dir / "cases.json"
    if profile:
        cmd = ["python", "-m", "inkbench.cli", "--unit", unit, "--point", point, "--profile", "--impl", impl,
               "--table", str(table_path)] + (["--solution", str(out_dir / "solution.py")] if solution_src else []) + (
              ["--cache-dir", _use_cache(cache_key)] if cache_key else [])
        rng = None  # profiler started and stopped by the program (--profile-from-start off)
    recipes = {
        "sol": ["--section", "SpeedOfLight", "--section", "MemoryWorkloadAnalysis", "--section", "Occupancy",
                "--section", "LaunchStats"],
        "full": ["--set", "full", "--section", "PmSampling", "--section", "PmSampling_WarpStates", "--import-source", "yes"],
        "source": ["--set", "source", "--section", "SourceCounters", "--import-source", "yes"],
    }
    if tool == "ncu":
        # Modal does not let the clocks be locked: measurements at free frequencies
        pre = ["ncu", "--target-processes", "application-only", "--clock-control", "none", "--nvtx", "-o",
               str(out_dir / "report"), "-f"]
        pre += ["--profile-from-start", "off"] if rng is None else ["--nvtx-include", rng]
        pre += recipes[recipe] + (shlex.split(tool_args) if tool_args else ([] if profile else ["-c", "40"]))
    else:
        pre = ["nsys", "profile", "-o", str(out_dir / "report"), "-f", "true", "--trace", "cuda,nvtx,osrt"]
        pre += shlex.split(tool_args) if tool_args else []
    t0 = time.perf_counter()
    env = {**os.environ, "HOME": "/tmp", "PYTHONPATH": f"{SOURCE_ROOT}:{os.environ.get('PYTHONPATH', '')}"}
    proc = subprocess.run(pre + cmd, capture_output=True, text=True, env=env)
    took = time.perf_counter() - t0
    summary, analysis = "", None  # the analysis runs on CPU (ncu_analyze), not here
    if tool == "ncu" and profile:
        pass
    elif tool == "ncu" and (out_dir / "report.ncu-rep").exists():
        summary = subprocess.run(["ncu", "--import", str(out_dir / "report.ncu-rep"), "--page", "details", "--print-units", "base"],
                                 capture_output=True, text=True).stdout
        (out_dir / "details.txt").write_text(summary)
    elif tool == "nsys" and (out_dir / "report.nsys-rep").exists():
        summary = subprocess.run(["nsys", "stats", "--report", "cuda_gpu_kern_sum,nvtx_sum", str(out_dir / "report.nsys-rep")],
                                 capture_output=True, text=True).stdout
        (out_dir / "stats.txt").write_text(summary)
    mb.bench_vol.commit()
    return {"returncode": proc.returncode, "seconds": took, "dir": str(out_dir), "stdout_tail": proc.stdout[-3000:],
            "stderr_tail": proc.stderr[-3000:], "summary": summary[:30000], "analysis": analysis}


@app.function(image=image, scaledown_window=5, timeout=1800, volumes=mb.VOLUMES)
def ncu_analyze(report_dir: str, title: str = "") -> str:
    """CPU: re-reads an ncu report from the Volume (profile mode) and rewrites analysis.json and REPORT.md."""
    from inkbench import ncu_analysis

    mb.bench_vol.reload()
    out_dir = Path(report_dir)
    res = ncu_analysis.analyze(str(out_dir / "report.ncu-rep"), json.loads((out_dir / "cases.json").read_text()))
    (out_dir / "analysis.json").write_text(json.dumps(res, indent=1, default=str))
    md = ncu_analysis.to_markdown(res, title or out_dir.name)
    (out_dir / "REPORT.md").write_text(md)
    mb.bench_vol.commit()
    return md


@app.function(image=image, scaledown_window=5, timeout=1800)
def spills(solution_src: str, unit: str, arch: int = 90, want_sass: tuple = ()) -> list:
    """CPU, static analysis: compiles the solution's kernels (prepare) for sm_<arch> and reports, per kernel, registers,
    spilled bytes (ptxas -v), stack and the number of wgmma in the PTX."""
    import re as _re
    import subprocess as _sp
    import tempfile
    import types

    import triton

    from inkbench import aot, harness, problems  # noqa: F401

    calls = []
    real = aot.compile_kernel

    def spy(fn, signature, constexprs, **kw):
        k = real(fn, signature, constexprs, **kw)
        calls.append((fn.__name__, dict(constexprs), kw.get("num_warps"), k.asm["ptx"], k.asm.get("cubin")))
        return k

    aot.compile_kernel = spy
    mod = harness.load_solution(solution_src)
    mod.prepare(types.SimpleNamespace(config=problems.config(), arch=arch, unit=unit, point=None, case=None))
    import shutil as _sh

    bins = [Path(triton.__file__).parent / "backends" / "nvidia" / "bin", Path("/usr/local/cuda/bin")]
    ptxas = next((str(d / "ptxas") for d in bins if (d / "ptxas").exists()), _sh.which("ptxas"))
    cuobjdump = next((str(d / "cuobjdump") for d in bins if (d / "cuobjdump").exists()), _sh.which("cuobjdump"))
    out = []
    for name, const, warps, ptx, cubin in calls:
        with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as f:
            f.write(ptx)
        r = _sp.run([ptxas, "-v", f"-arch=sm_{arch}a", f.name, "-o", "/dev/null"], capture_output=True, text=True)
        sass = ""
        if cubin and cuobjdump:
            with tempfile.NamedTemporaryFile("wb", suffix=".cubin", delete=False) as cf:
                cf.write(cubin)
            sass = _sp.run([cuobjdump, "-sass", cf.name], capture_output=True, text=True).stdout
        regs = _re.search(r"Used (\d+) registers", r.stderr)
        sp = _re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", r.stderr)
        stack = _re.search(r"(\d+) bytes stack frame", r.stderr)
        out.append({"kernel": name, "WIN": const.get("WIN"), "warps": warps, "BM": const.get("BM"), "BN": const.get("BN"),
                    "regs": int(regs.group(1)) if regs else None, "spill_st": int(sp.group(1)) if sp else None,
                    "spill_ld": int(sp.group(2)) if sp else None, "stack": int(stack.group(1)) if stack else None,
                    "wgmma": ptx.count("wgmma.mma_async"), "err": r.stderr[-400:] if r.returncode else "",
                    "tma_bulk": ptx.count("cp.async.bulk"), "setmaxnreg": ptx.count("setmaxnreg"),
                    "cp_async": ptx.count("cp.async.cg") + ptx.count("cp.async.ca"),
                    "sass_STL": len(_re.findall(r"\bSTL\b", sass)), "sass_LDL": len(_re.findall(r"\bLDL\b", sass)),
                    "sass_HGMMA": len(_re.findall(r"\bHGMMA\b", sass)), "sass_HMMA": len(_re.findall(r"\bHMMA\b", sass)),
                    "sass_lines": sass.count("\n"), "sass": sass if name in want_sass else ""})
    aot.compile_kernel = real
    return out


@app.function(image=image, scaledown_window=5, timeout=600)
def shell(cmd: str) -> str:
    """CPU: one shell command in the image (package inventory, tools)."""
    return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True).stdout[-20000:]


@app.function(image=image, scaledown_window=5, timeout=3600, volumes=mb.VOLUMES)
def trace_attrib(trace_path: str, top: int = 80) -> dict:
    """CPU: attributes each GPU kernel of a torch.profiler trace (with Python stacks) to the nn.Module, to the Python
    frame (halo/transformers/peft/inkbench) and to the aten op that launched it; the backward is tied to the forward op
    (or to the recompute) by the autograd sequence number. ms per profiled step."""
    import bisect
    import gzip as _gz
    import re as _re
    from collections import defaultdict

    mb.bench_vol.reload()
    opener = _gz.open if trace_path.endswith(".gz") else open
    with opener(trace_path, "rt") as f:
        ev = json.load(f)["traceEvents"]
    steps = [e for e in ev if e.get("ph") == "X" and str(e.get("name", "")).startswith("ProfilerStep#")]
    launch = {}
    by_tid = defaultdict(list)
    seq_fwd = {}
    for e in ev:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat", "")
        if cat in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {}):
            launch[e["args"]["correlation"]] = e
        elif cat in ("cpu_op", "python_function", "user_annotation"):
            by_tid[(e["pid"], e["tid"])].append(e)
    for evs in by_tid.values():
        evs.sort(key=lambda e: (e["ts"], -e["dur"]))
    starts = {k: [e["ts"] for e in v] for k, v in by_tid.items()}

    def stack_at(key, ts):
        evs, st = by_tid.get(key, []), starts.get(key, [])
        i = bisect.bisect_right(st, ts)
        out = []
        for e in evs[max(0, i - 4000):i]:
            if e["ts"] <= ts <= e["ts"] + e["dur"]:
                out.append(e)
        return out

    def describe(stk):
        mod = next((e["name"].split(": ", 1)[1] for e in reversed(stk) if e.get("cat") == "python_function"
                    and e["name"].startswith("nn.Module: ")), "")
        mod = _re.sub(r"_\d+$", "", mod)
        frame = next((e["name"] for e in reversed(stk) if e.get("cat") == "python_function"
                      and _re.search(r"(halo|transformers|peft|inkbench|ink_solution)", e["name"])
                      and not e["name"].startswith("nn.Module")), "")
        frame = _re.sub(r"^.*/(site-packages|workspace|root)/", "", frame)
        ops = [e for e in stk if e.get("cat") == "cpu_op"]
        aten = ops[0]["name"] if ops else ""
        return mod, frame, aten, ops

    # 1) forward and recompute: stacks of the ops that carry a sequence number
    for key, evs in by_tid.items():
        for e in evs:
            a = e.get("args", {})
            if e.get("cat") == "cpu_op" and "Sequence number" in a and not e["name"].startswith("autograd::"):
                if a["Sequence number"] not in seq_fwd:
                    mod, frame, aten, _ = describe(stack_at(key, e["ts"]))
                    seq_fwd[a["Sequence number"]] = (mod, frame, e["name"])
    agg = defaultdict(float)
    by_mod = defaultdict(float)
    total = 0.0
    lo, hi = (min(s["ts"] for s in steps), max(s["ts"] + s["dur"] for s in steps)) if steps else (0, float("inf"))
    for e in ev:
        if e.get("ph") != "X" or e.get("cat") != "kernel" or not (lo <= e["ts"] <= hi):
            continue
        l = launch.get(e.get("args", {}).get("correlation"))
        mod = frame = aten = ""
        phase = "?"
        if l is not None:
            stk = stack_at((l["pid"], l["tid"]), l["ts"])
            mod, frame, aten, ops = describe(stk)
            bw = next((o for o in reversed(ops) if o["name"].startswith("autograd::engine::evaluate_function")
                       and not o["name"].endswith("CheckpointFunctionBackward")), None) or next(
                (o for o in ops if o["name"].startswith("autograd::engine::evaluate_function")), None)
            if bw is not None:
                phase = "bwd"
                seq = next((o["args"].get("Sequence number") for o in ops if "Sequence number" in o.get("args", {})
                            and not o["name"].startswith("autograd::")), None)
                node = bw["name"].split(": ", 1)[-1]
                if not mod:
                    seqn = bw.get("args", {}).get("Sequence number")
                    fwd = seq_fwd.get(seqn) or seq_fwd.get(seq)
                    if fwd:
                        mod, frame, _ = fwd
                aten = node
            else:
                phase = "fwd/recompute"
        kname = _re.sub(r"<.*", "", e["name"])[:60]
        agg[(phase, mod, frame[:90], aten[:60], kname)] += e["dur"]
        by_mod[(phase, mod)] += e["dur"]
        total += e["dur"]
    n = max(len(steps), 1)
    rows = sorted(agg.items(), key=lambda kv: -kv[1])[:top]
    return {"steps": n, "gpu_ms_per_step": total / 1e3 / n,
            "by_module": [{"phase": k[0], "module": k[1], "ms": v / 1e3 / n} for k, v in
                          sorted(by_mod.items(), key=lambda kv: -kv[1])[:60]],
            "top": [{"phase": k[0], "module": k[1], "frame": k[2], "op": k[3], "kernel": k[4], "ms": v / 1e3 / n}
                    for k, v in rows]}


@app.function(image=image, scaledown_window=5, timeout=1800, volumes=mb.VOLUMES)
def ncu_metrics(report_dir: str, kernel_regex: str, metric_regex: str) -> list:
    """CPU: for each kernel in the report whose name matches kernel_regex, every metric whose name matches
    metric_regex (pipes, MUFU/XU, stall causes, spills...), with its NVTX stack."""
    import re as _re

    from inkbench import ncu_analysis

    mb.bench_vol.reload()
    rep = ncu_analysis._ncu_report().load_report(str(Path(report_dir) / "report.ncu-rep"))
    out = []
    for r in range(rep.num_ranges()):
        rng = rep.range_by_idx(r)
        for i in range(rng.num_actions()):
            a = rng.action_by_idx(i)
            if not _re.search(kernel_regex, a.name()):
                continue
            vals = {}
            for n in a.metric_names():
                if _re.search(metric_regex, n):
                    try:
                        vals[n] = a[n].value()
                    except Exception:  # noqa: BLE001
                        pass
            out.append({"name": a.name(), "nvtx": ncu_analysis._nvtx(a)[-2:], "metrics": vals})
    return out


@app.function(image=image, gpu=GPU_SPEC, scaledown_window=5, timeout=1800, volumes=mb.VOLUMES)
def dump_compiled(unit: str, point: str, solution_src: str, cases: str = "0") -> dict:
    """Runs the solution under TORCH_COMPILE_DEBUG=1 and returns the code Inductor generated (Triton kernels included),
    one output_code.py file per compiled graph; also copied to the Volume."""
    import subprocess

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(f"/vol/inkbench/compiled/{stamp}_{unit}_{point}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "solution.py").write_text(solution_src)
    env = {**os.environ, "TORCH_COMPILE_DEBUG": "1", "TORCHINDUCTOR_FORCE_DISABLE_CACHES": "1",
           "PYTHONPATH": f"{SOURCE_ROOT}:{os.environ.get('PYTHONPATH', '')}"}
    cmd = ["python", "-m", "inkbench.cli", "--unit", unit, "--point", point, "--solution", str(out_dir / "solution.py"),
           "--cases", cases, "--reps", "1", "--rounds", "1", "--seeds", "0"]
    proc = subprocess.run(cmd, cwd=out_dir, capture_output=True, text=True, env=env)
    files = {str(p.relative_to(out_dir)): p.read_text() for p in sorted(out_dir.rglob("output_code.py"))}
    mb.bench_vol.commit()
    return {"returncode": proc.returncode, "dir": str(out_dir), "files": files, "stderr_tail": proc.stderr[-2000:],
            "stdout_tail": proc.stdout[-3000:]}


@app.function(image=image, gpu=GPU_SPEC, scaledown_window=5, timeout=2 * 3600, volumes=mb.VOLUMES)
def realstep(seq: int, batches: str = "1", units: str = "", warm: int = 3, timed: int = 5, batch_max: int = 0,
             env_extra: str = "") -> str:
    """Real step of the row (kit_run.py units --install inkbench.install:install): the base, then the solutions
    installed by inkbench on the same batch (time, peak, loss, gap of the trainable gradients), then the base again.
    units: INKBENCH_INSTALL (all units if empty); env_extra: "KEY=value,…" added to the environment.
    Full log under /vol/results/inkbench_realstep/."""
    from inkbench.install import UNITS

    cmd = ["python", "/bench/kit_run.py", "units", "--seq", str(seq), "--batches", batches, "--warm", str(warm),
           "--timed", str(timed), "--install", "inkbench.install:install", "--out", "/vol/results/inkbench_realstep"]
    cmd += ["--batch-max", str(batch_max)] if batch_max else []
    env = {**os.environ, "INKBENCH_INSTALL": units or ",".join(UNITS),
           "PYTHONPATH": f"{SOURCE_ROOT}:{os.environ.get('PYTHONPATH', '')}",
           **dict(kv.split("=", 1) for kv in env_extra.split(",") if kv)}
    out = mb._stream(cmd, env=env)
    mb.bench_vol.commit()
    return out[-20000:]


@app.function(image=image, gpu=GPU_SPEC, scaledown_window=5, timeout=3600, volumes=mb.VOLUMES)
def attngate(seq: int, batch: int, units: str = "") -> str:
    """fp64 gate of the fused attention forward (kit_run.py attngate) at the point, on the real inputs of a sliding
    layer and of a full layer; then a step with the installed solutions and the verified router
    (INKBENCH_ROUTER_VERIFY=1). JSON under /vol/results/inkbench_attngate/."""
    from inkbench.install import UNITS

    out = f"/vol/results/inkbench_attngate/{time.strftime('%Y%m%d-%H%M%S')}_{seq}x{batch}"
    env = {**os.environ, "INKBENCH_INSTALL": units or ",".join(UNITS), "INKBENCH_ROUTER_VERIFY": "1",
           "PYTHONPATH": f"{SOURCE_ROOT}:{os.environ.get('PYTHONPATH', '')}"}
    text = mb._stream(["python", "/bench/kit_run.py", "attngate", "--seq", str(seq), "--batch", str(batch), "--out", out],
                      env=env)
    mb.bench_vol.commit()
    return text[-20000:]


@app.function(image=image, gpu=GPU_SPEC, scaledown_window=5, timeout=3600, volumes=mb.VOLUMES)
def gradaudit(seq: int, batch: int) -> str:
    """Gradient gap diagnostic (kit_run.py gradaudit); JSON and gradients under /vol/results/inkbench_gradaudit/."""
    from inkbench.install import UNITS

    out = f"/vol/results/inkbench_gradaudit/{time.strftime('%Y%m%d-%H%M%S')}_{seq}x{batch}"
    env = {**os.environ, "INKBENCH_INSTALL": ",".join(UNITS), "PYTHONPATH": f"{SOURCE_ROOT}:{os.environ.get('PYTHONPATH', '')}"}
    text = mb._stream(["python", "/bench/kit_run.py", "gradaudit", "--seq", str(seq), "--batch", str(batch), "--out", out],
                      env=env)
    mb.bench_vol.commit()
    return text[-30000:]


@app.function(image=image, scaledown_window=5, timeout=1800, volumes=mb.VOLUMES)
def halo_checks(paths: str) -> str:
    """CPU: ruff and the given CPU tests (paths separated by spaces) in the image, on the patched /workspace."""
    cmd = f"cd /workspace && ruff check {paths.split('::')[0]} ; ruff format --check {paths.split('::')[0]} ; " \
          f"python -m pytest -q -x {paths.split('::')[1]} 2>&1 | tail -30"
    return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True).stdout[-20000:]


@app.function(image=image, gpu=GPU_SPEC, scaledown_window=5, timeout=12 * 3600, volumes=mb.VOLUMES)
def compare_ref(command: str, points: str = "8192x1", repeats: int = 3, out: str = "", env_extra: str = "") -> str:
    """Judging compare.py in /workspace (base commit + the branch's patch): "measure" (one measurement of the head
    at the point) or "run" (base and head alternated, repeats launches per side). env_extra: "KEY=value,…" added to
    the environment of both sides (the base ignores the flags it does not have). Results under /vol/results/compare/."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = out or f"/vol/results/compare/{stamp}_{command}_{points.replace(',', '-')}"  # same --out: launches are reused
    cmd = ["python", "scripts/benchmarks/reference/compare.py", command, mb.ROW, "--root", "/vol/reference", "--out", out]
    if command == "run":
        cmd += ["--base", mb.HALO_BASE_COMMIT, "--repeats", str(repeats), "--points", points]
    else:
        cmd += ["--point", points]
    env = {**os.environ, **dict(kv.split("=", 1) for kv in env_extra.split(",") if kv)}
    text = mb._stream(cmd, env=env)
    mb.bench_vol.commit()
    if command == "run":
        report = subprocess.run(["python", "scripts/benchmarks/reference/compare.py", "report", out], cwd="/workspace",
                                capture_output=True, text=True)
        text += "\n[report]\n" + report.stdout[-15000:] + report.stderr[-3000:]
    return f"[out] {out}\n" + text[-30000:]


@app.function(image=image, gpu=GPU_SPEC, scaledown_window=5, timeout=3600, volumes=mb.VOLUMES)
def profile_installed(seq: int, batch: int = 1, units: str = "", env_extra: str = "") -> str:
    """Torch profile (Halo callback) of a launch of the row with the inkbench solutions installed before step 1;
    returns profile.md and the key_averages table; trace under /vol/results/inkbench_profile/."""
    from inkbench.install import UNITS

    out = "/vol/results/inkbench_profile"
    env = {**os.environ, "INKBENCH_INSTALL": units or ",".join(UNITS),
           "PYTHONPATH": f"{SOURCE_ROOT}:{os.environ.get('PYTHONPATH', '')}",
           **dict(kv.split("=", 1) for kv in env_extra.split(",") if kv)}
    text = mb._stream(["python", "/bench/kit_run.py", "profile", "--seq", str(seq), "--batch", str(batch), "--out", out,
                       "--install", "inkbench.install:install"], env=env)
    tables = sorted(Path(out).glob(f"*/profile/{seq}x{batch}/key_averages_by_shape_cycle*.txt"))
    mb.bench_vol.commit()
    return text[-12000:] + "\n\n" + (tables[-1].read_text()[:20000] if tables else "(pas de key_averages)")


@app.function(image=image, gpu=GPU_SPEC, scaledown_window=5, timeout=3600, volumes=mb.VOLUMES)
def profile_halo(seq: int, batch: int = 1, env_extra: str = "", active: int = 2) -> str:
    """Torch profile (Halo callback) of a launch of the row with OUR KERNELS INTEGRATED INTO HALO (callback
    inkling2_mini_kernels, HALO_INKLING2_MINI_KERNELS by default), without inkbench.install. Triton compiles into the
    Volume cache. Returns profile.md; trace under /vol/results/halo_profile/."""
    out = "/vol/results/halo_profile"
    env = {**os.environ, "PYTHONPATH": f"{SOURCE_ROOT}:{os.environ.get('PYTHONPATH', '')}",
           "TRITON_CACHE_DIR": f"{mb.CACHE}/triton-halo",
           **dict(kv.split("=", 1) for kv in env_extra.split(",") if kv)}
    text = mb._stream(["python", "/bench/kit_run.py", "profile", "--seq", str(seq), "--batch", str(batch), "--out", out,
                       "--active", str(active)], env=env)
    mb.compile_cache.commit()
    mb.bench_vol.commit()
    return text[-25000:]


@app.function(image=image, scaledown_window=5, timeout=1800, volumes=mb.VOLUMES)
def pyvol(src: str) -> str:
    """CPU: a Python script with the Volumes mounted (trace analysis, reports)."""
    path = Path("/tmp/pyvol.py")
    path.write_text(src)
    proc = subprocess.run(["python", str(path)], cwd="/workspace", capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": f"{SOURCE_ROOT}:/bench:/workspace"})
    return (proc.stdout + "\n[stderr]\n" + proc.stderr)[-30000:]


@app.function(image=image, gpu=GPU_SPEC, scaledown_window=5, timeout=1800, volumes=mb.VOLUMES)
def gpu_py(src: str = "", cmd: str = "") -> str:
    """GPU: a Python script (src) or a shell command (cmd) in /workspace, Volumes mounted."""
    env = {**os.environ, "PYTHONPATH": f"{SOURCE_ROOT}:/bench:/workspace", "TRITON_CACHE_DIR": f"{mb.CACHE}/triton-halo"}
    if src:
        Path("/tmp/gpu_py.py").write_text(src)
        cmd = "python /tmp/gpu_py.py"
    proc = subprocess.run(["bash", "-lc", cmd], cwd="/workspace", capture_output=True, text=True, env=env)
    mb.compile_cache.commit()
    return (f"[exit {proc.returncode}]\n" + proc.stdout + "\n[stderr]\n" + proc.stderr)[-30000:]


@app.function(image=image, gpu=GPU_SPEC, scaledown_window=5, timeout=4 * 3600, volumes=mb.VOLUMES)
def losscheck(seq: int, batch: int, units: str = "", repeats: int = 3, steps: int = 25) -> str:
    """Judging loss checks (step1_loss, loss_band, loss_mean of judging.py): `repeats` launches per side,
    each of `steps` steps, base and head alternated, the head with the inkbench solutions installed before step 1
    (INKBENCH_INSTALL = units, all if empty). Returns the JSON verdict; losses under
    /vol/results/inkbench_losscheck/."""
    from inkbench.install import UNITS

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(f"/vol/results/inkbench_losscheck/{stamp}_{seq}x{batch}")
    env = {**os.environ, "INKBENCH_INSTALL": units or ",".join(UNITS),
           "PYTHONPATH": f"{SOURCE_ROOT}:{os.environ.get('PYTHONPATH', '')}"}
    files = []
    for i in range(repeats):
        for side in ("base", "head"):
            f = out_dir / f"{side}_{i}.json"
            cmd = ["python", "/bench/kit_run.py", "losscheck", "--seq", str(seq), "--batch", str(batch),
                   "--steps", str(steps), "--out", str(f)]
            cmd += ["--install", "inkbench.install:install"] if side == "head" else []
            mb._stream(cmd, env=env)
            files.append(str(f))
    verdict = subprocess.run(["python", "/bench/kit_run.py", "lossjudge", "--seq", str(seq), "--batch", str(batch),
                              *files], env=env, capture_output=True, text=True, cwd="/workspace")
    (out_dir / "verdict.json").write_text(verdict.stdout)
    mb.bench_vol.commit()
    return verdict.stdout + ("\n[stderr]\n" + verdict.stderr[-3000:] if verdict.returncode else "")


@app.function(image=image, scaledown_window=5, timeout=1800, volumes=mb.VOLUMES)
def quantdiag_cpu_tests() -> str:
    """CPU: the tests of inkbench/test_quantdiag.py (tiny Halo release), in the row's image."""
    env = {**os.environ, "PYTHONPATH": f"{SOURCE_ROOT}:/workspace:{os.environ.get('PYTHONPATH', '')}",
           "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run(["python", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-o", "addopts=",
                           f"{SOURCE_ROOT}/inkbench/test_quantdiag.py"], cwd="/tmp", capture_output=True, text=True,
                          env=env)
    return f"[exit {proc.returncode}]\n" + proc.stdout[-15000:] + proc.stderr[-5000:]


@app.function(image=image, scaledown_window=5, timeout=1800, volumes=mb.VOLUMES)
def quantdiag_preflight(seqs: str, expected: dict) -> str:
    """CPU, before any GPU job: release pinned in the cache with the reference layers in the right format, kit data
    for the points, embedded patch identical to the expected one (fingerprint and sections)."""
    import re

    sys.path.insert(0, "/bench")
    sys.path.insert(0, "/workspace")
    from inkbench import quantdiag as qd

    report = {}
    release = qd.release_dir()
    for fmt, layer in qd.FORMAT_LAYERS.items():
        report[f"layer_{layer}"] = qd.packed_format(qd.read_packed(release, layer))
        if report[f"layer_{layer}"] != fmt:
            raise RuntimeError(f"layer {layer} stored as {report[f'layer_{layer}']}, expected {fmt}")
    import kit_run

    for seq in seqs.split(","):
        report[f"data_{seq}"] = str(kit_run.ensure_data(int(seq)))
    patch = Path(qd.EMBEDDED_PATCH)
    if not patch.exists():
        raise RuntimeError(f"embedded patch missing ({patch})")
    sha = hashlib.sha256(patch.read_bytes()).hexdigest()
    sections = sorted(re.findall(r"^diff --git a/(\S+) b/", patch.read_text(), flags=re.M))
    if sha != expected["patch_sha256"] or sections != sorted(expected["files"]):
        raise RuntimeError(f"embedded patch: fingerprint {sha} / sections {sections} differ from expected")
    report["patch_embedded_ok"] = True
    for rel, sha in expected["files"].items():
        got = hashlib.sha256((Path("/workspace") / rel).read_bytes()).hexdigest()
        if got != sha:
            raise RuntimeError(f"/workspace/{rel} differs from the expected commit")
    report["workspace_files_ok"] = True
    mb.bench_vol.commit()
    return json.dumps(report, indent=1)


@app.function(image=image, gpu=GPU_SPEC, scaledown_window=5, timeout=3600, volumes=mb.VOLUMES)
def fused_tune(dirs: list[str], out_name: str, expected_gpu: str) -> str:
    """Tile search of the fused GEMM on the GEMMs captured at the given points (directories of the Volume)."""
    import torch

    device = torch.cuda.get_device_name()
    if expected_gpu not in device:
        raise RuntimeError(f"GPU {device!r}: expected {expected_gpu}")
    out = Path(f"/vol/results/quantdiag/{out_name}.json")
    env = {**os.environ, "PYTHONPATH": f"{SOURCE_ROOT}:/bench:/workspace:{os.environ.get('PYTHONPATH', '')}",
           "TRITON_CACHE_DIR": f"{mb.CACHE}/triton-fused-tune"}
    proc = subprocess.run(["python", "-m", "inkbench.fused_tune", "--out", str(out), *dirs], cwd="/workspace", env=env,
                          capture_output=True, text=True, timeout=3400)
    mb.bench_vol.commit()
    return f"[exit {proc.returncode}]\n" + proc.stdout[-6000:] + "\n[stderr]\n" + proc.stderr[-4000:] + "\n" + (
        out.read_text() if out.exists() else "(pas de rapport)")


# Margin left before the function timeout to stop a subprocess and persist the failure.
QUANTDIAG_TIMEOUT_S = 1800
QUANTDIAG_MARGIN_S = 90


@app.function(image=image, gpu=GPU_SPEC, scaledown_window=5, timeout=QUANTDIAG_TIMEOUT_S, volumes=mb.VOLUMES)
def quantdiag(seq: int, run: str, expected: dict, source_run: str = "", batch: int = 1, capture_only: bool = False,
              arms: str = "") -> str:
    """Diagnostic of the frozen banks at one point, in a job of at most 30 min: provenance, capture on the row,
    blocking parity, a fresh CUDA process per arm in the protocol's order, verdict. A stage is reused only if its
    JSON carries the same protocol; a parity failure still writes the verdict (inconclusive). Results under
    /vol/results/quantdiag/<run>/<seq>x1/."""
    from inkbench.quantdiag import DIAGNOSTIC_ARMS, FORMATS, FUSED_ARMS, PROTOCOL, valid_marker

    import shutil

    import torch

    from inkbench.quantdiag import PROTOCOL_SHA

    device = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    want = expected.get("gpu", "H200")
    if want not in device:
        raise RuntimeError(f"GPU {device!r}: this diagnostic runs on {want}")
    started = time.time()
    out = Path(f"/vol/results/quantdiag/{run}/{seq}x{batch}")
    out.mkdir(parents=True, exist_ok=True)
    if source_run and not (out / "capture.json").exists():
        # Inputs captured on another card (same row, same kernels): copied as they are; the step and the peak
        # of the row, specific to that card, are not a reference here.
        src = Path(f"/vol/results/quantdiag/{source_run}/{seq}x{batch}")
        shutil.copytree(src / "config", out / "config", dirs_exist_ok=True)
        for fmt in ("nvfp4", "mxfp8"):
            (out / fmt).mkdir(parents=True, exist_ok=True)
            for part in ("x", "out", "dy", "state"):
                shutil.copy2(src / fmt / f"{part}.pt", out / fmt / f"{part}.pt")
        capture = json.loads((src / "capture.json").read_text())
        capture.update({"reused_from": f"{source_run}/{seq}x{batch}", "source_step_ms_median": capture["step_ms_median"],
                        "source_peak_gib": capture["peak_gib"], "step_ms_median": None, "peak_gib": None,
                        "protocol_sha": PROTOCOL_SHA})
        (out / "capture.json").write_text(json.dumps(capture, indent=1))
        mb.bench_vol.commit()
    (out / "expected.json").write_text(json.dumps(expected, indent=1))
    env = {**os.environ, "PYTHONPATH": f"{SOURCE_ROOT}:/bench:/workspace:{os.environ.get('PYTHONPATH', '')}",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    log = []

    def stage(done: Path, *args: str, commit: str | None = None) -> None:
        if valid_marker(done, commit):
            log.append(f"[relu] {done.relative_to(out)}")
            return
        remaining = QUANTDIAG_TIMEOUT_S - QUANTDIAG_MARGIN_S - (time.time() - started)
        if remaining < 60:
            raise TimeoutError(f"30-minute budget exhausted before {args[0]} {' '.join(args[1:])}")
        t0 = time.time()
        proc = subprocess.run(["python", "-m", "inkbench.quantdiag", *args, "--out", str(out)], cwd="/workspace",
                              env=env, capture_output=True, text=True, timeout=remaining)
        (out / "logs").mkdir(exist_ok=True)
        (out / "logs" / f"{args[0]}_{'_'.join(args[1:]).replace('/', '_')[:60]}.log").write_text(
            proc.stdout[-200000:] + "\n[stderr]\n" + proc.stderr[-200000:])
        mb.bench_vol.commit()
        log.append(f"[{time.time() - t0:.0f} s, exit {proc.returncode}] {' '.join(args)}")
        if proc.returncode != 0 or not valid_marker(done, commit):
            raise RuntimeError(f"stage {' '.join(args)} failed:\n{(proc.stdout + proc.stderr)[-5000:]}")

    try:
        stage(out / "provenance.json", "provenance", "--expected", str(out / "expected.json"),
              commit=expected["commit"])
        stage(out / "capture.json", "capture", "--seq", str(seq), "--batch", str(batch))
        if capture_only:
            raise StopIteration("capture only")
        try:
            stage(out / "parity.json", "parity")
        except RuntimeError:
            stage(out / "verdict.json", "verdict")
            raise
        if arms:
            # Arm list as chosen (no verdict): given order for NVFP4, reversed for MXFP8, A_release_bis always last
            # for the A/A; the fused-kernel check runs before its arms, then the arms table.
            chosen = arms.split(",")
            core = [a for a in chosen if a != "A_release_bis"]
            tail = ["A_release_bis"] if "A_release_bis" in chosen else []
            if any(a in FUSED_ARMS for a in chosen):
                stage(out / "fusedcheck.json", "fusedcheck")
            for fmt in FORMATS:
                for arm in (core if fmt == "nvfp4" else core[::-1]) + tail:
                    try:
                        stage(out / fmt / "arms" / f"{arm}.json", "arm", "--fmt", fmt, "--arm", arm)
                    except RuntimeError as exc:
                        log.append(f"[bras {arm} non mesuré] {str(exc)[-1500:]}")
            stage(out / "fused_summary.json", "fusedsummary")
            raise StopIteration("arms chosen")
        for fmt in FORMATS:
            for arm in PROTOCOL["order"][fmt]:
                try:
                    stage(out / fmt / "arms" / f"{arm}.json", "arm", "--fmt", fmt, "--arm", arm)
                except RuntimeError as exc:
                    if arm not in DIAGNOSTIC_ARMS:
                        raise
                    log.append(f"[diagnostic {arm} non mesuré] {str(exc)[-500:]}")
        stage(out / "verdict.json", "verdict")
    except StopIteration as stop:
        log.append(f"[fin] {stop}")
    except Exception as exc:  # noqa: BLE001
        log.append(f"[arrêt] {type(exc).__name__}: {str(exc)[-4000:]}")
    mb.bench_vol.commit()
    verdict = out / ("fused_summary.json" if arms else "verdict.json")
    return "\n".join(log) + "\n\n" + (verdict.read_text()[-12000:] if verdict.exists() else "(pas de verdict)")
