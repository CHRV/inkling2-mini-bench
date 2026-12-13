"""Benchmark of one problem: the solution against Halo's production implementation (forward AND backward), at the
exact shapes of one point, on a GPU where nothing else is loaded.

Solution (the .py file sent):
  prepare(ctx) -> dict   optional; runs on CPU, BEFORE the GPU (Triton/CUDA compilation for ctx.arch)
  build(ref, ctx) -> fn  required; runs on the GPU, must compile nothing (the time and the Triton compilations
                         done here are measured and printed)
Phases timed as in production under a reentrant checkpoint: forward without gradient, then forward with gradient
(the recompute) and backward. The accuracy gate compares outputs and input gradients (and trainable parameter
gradients) over several seeds, and checks that the solution does not modify its inputs."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib.util
import statistics
import tempfile
import sys
import time
import types
from dataclasses import dataclass, field
from pathlib import Path

import torch

from . import aot, problems

L2_FLUSH_BYTES = 512 << 20


@dataclass
class Ctx:
    unit: str
    point: str
    arch: int | None
    config: object = None
    artifacts: dict = field(default_factory=dict)
    case: object = None


def load_solution(source: str, name: str = "solution") -> types.ModuleType:
    """Imports the source from a real file: @triton.jit reads the source through inspect, torch.compile needs an
    importable module. The name follows the source fingerprint, the same on the CPU container and the GPU."""
    mod_name = f"ink_solution_{hashlib.sha256(source.encode()).hexdigest()[:12]}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = Path(tempfile.gettempdir()) / "inkbench_solutions" / f"{mod_name}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def measure_bandwidth(device) -> float:
    """Measured memory bandwidth (GB/s): a copy of 1 GiB, read and written."""
    a = torch.empty(1 << 28, dtype=torch.float32, device=device)
    b = torch.empty_like(a)
    for _ in range(3):
        b.copy_(a)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(10):
        b.copy_(a)
    e.record()
    torch.cuda.synchronize()
    return 2 * a.numel() * 4 * 10 / (s.elapsed_time(e) / 1e3) / 1e9


def _tensors(x):
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, (list, tuple)):
        return [t for y in x for t in _tensors(y)]
    return []


def _nbytes(ts) -> int:
    return sum(t.numel() * t.element_size() for t in ts)


def _grad_targets(args, module):
    ins = [t for t in _tensors(args) if t.requires_grad]
    params = [p for p in (module.parameters() if module is not None else []) if p.requires_grad]
    return ins, params


def _clone_args(args):
    return [a.detach().clone().requires_grad_(a.requires_grad) if isinstance(a, torch.Tensor) else a for a in args]


class _Flush:
    def __init__(self, device):
        self.buf = torch.empty(L2_FLUSH_BYTES, dtype=torch.uint8, device=device)

    def __call__(self):
        self.buf.zero_()


def _timed(fn, flush, reps: int):
    """Median (CUDA events, ms) and median of the synchronized wall time (ms): the wall clock also sees the host
    cost and any work launched on another stream."""
    gpu, wall = [], []
    for _ in range(reps):
        flush()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        h0 = time.perf_counter()
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - h0) * 1e3)
        gpu.append(s.elapsed_time(e))
    return statistics.median(gpu), statistics.median(wall)


def time_impl(fn, case, device, flush, warmup: int, reps: int, seed: int = 0, memory: bool = True,
              label: str = "impl") -> dict:
    torch.cuda.nvtx.range_push(f"ink:{case.unit}:{label}")  # no "/" in the name: ncu reads it as a nesting
    try:
        return _time_impl(fn, case, device, flush, warmup, reps, seed, memory)
    finally:
        torch.cuda.nvtx.range_pop()


def _time_impl(fn, case, device, flush, warmup: int, reps: int, seed: int, memory: bool) -> dict:
    args, kwargs = case.make_inputs(seed)
    outs = fn(*args, **kwargs)
    grad_outs = [torch.randn_like(o) if o.is_floating_point() else None for o in _tensors(outs)]
    ins, params = _grad_targets(args, case.module)
    targets = ins + params

    def fwd_nograd():
        with torch.no_grad():
            fn(*args, **kwargs)

    def fwd_bwd():
        out = _tensors(fn(*args, **kwargs))
        pairs = [(o, g) for o, g in zip(out, grad_outs) if g is not None and o.requires_grad]
        torch.autograd.grad([o for o, _ in pairs], targets, [g for _, g in pairs], allow_unused=True)

    for _ in range(warmup):
        fwd_nograd()
        fwd_bwd()
    nograd_gpu, nograd_wall = _timed(fwd_nograd, flush, reps)
    # forward with gradient alone, then backward alone (fresh graph at each repetition)
    fwd_g, bwd_g, fwd_w, bwd_w = [], [], [], []
    for _ in range(reps):
        flush()
        torch.cuda.synchronize()
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        h0 = time.perf_counter()
        ev[0].record()
        out = _tensors(fn(*args, **kwargs))
        ev[1].record()
        torch.cuda.synchronize()
        h1 = time.perf_counter()
        pairs = [(o, g) for o, g in zip(out, grad_outs) if g is not None and o.requires_grad]
        torch.autograd.grad([o for o, _ in pairs], targets, [g for _, g in pairs], allow_unused=True)
        ev[2].record()
        torch.cuda.synchronize()
        h2 = time.perf_counter()
        fwd_g.append(ev[0].elapsed_time(ev[1]))
        bwd_g.append(ev[1].elapsed_time(ev[2]))
        fwd_w.append((h1 - h0) * 1e3)
        bwd_w.append((h2 - h1) * 1e3)
    times = {"fwd_nograd_ms": nograd_gpu, "fwd_nograd_wall_ms": nograd_wall,
             "fwd_grad_ms": statistics.median(fwd_g), "fwd_grad_wall_ms": statistics.median(fwd_w),
             "bwd_ms": statistics.median(bwd_g), "bwd_wall_ms": statistics.median(bwd_w)}
    if not memory:
        return times
    # memory: peak above the starting state, and tensors kept for the backward (excluding inputs and weights)
    keep = {t.untyped_storage().data_ptr() for t in _tensors(args) + list(case.module.parameters() if case.module else [])}
    saved = {}

    def pack(t):
        p = t.untyped_storage().data_ptr()
        if p not in keep:
            saved[p] = t.untyped_storage().nbytes()
        return t

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = _tensors(fn(*args, **kwargs))
    pairs = [(o, g) for o, g in zip(out, grad_outs) if g is not None and o.requires_grad]
    torch.autograd.grad([o for o, _ in pairs], targets, [g for _, g in pairs], allow_unused=True)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(device) - base
    weights = _nbytes(list(case.module.parameters())) if case.module is not None else 0  # read on every pass
    io_fwd = _nbytes(_tensors(args)) + _nbytes(out) + weights
    io_bwd = _nbytes([g for g in grad_outs if g is not None]) + _nbytes(_tensors(args)) + _nbytes(ins) + weights
    return {**times, "peak_mib": peak / 2**20, "saved_mib": sum(saved.values()) / 2**20,
            "io_fwd_bytes": io_fwd, "io_bwd_bytes": io_bwd}


def _median_merge(runs: list[dict]) -> dict:
    out = dict(runs[0])
    for k in ("fwd_nograd_ms", "fwd_nograd_wall_ms", "fwd_grad_ms", "fwd_grad_wall_ms", "bwd_ms", "bwd_wall_ms"):
        vals = [r[k] for r in runs]
        out[k] = statistics.median(vals)
        out[k.replace("_ms", "_spread")] = (max(vals) - min(vals)) / max(statistics.median(vals), 1e-9)
    return out


def _compare(a: list, b: list, rtol_bf16: float, rtol_fp32: float) -> dict:
    """max_rel: the worst relative gap; rels: the gap of each tensor (None if it is missing on both sides)."""
    worst, ok, rels = 0.0, True, []
    for x, y in zip(a, b):
        if x is None or y is None:
            ok &= x is None and y is None
            rels.append(None)
            continue
        if x.shape != y.shape or not torch.isfinite(y.float()).all():
            return {"ok": False, "max_rel": float("inf")}
        if torch.isnan(x.float()).any() != torch.isnan(y.float()).any():
            return {"ok": False, "max_rel": float("nan")}
        rel = ((x.float() - y.float()).abs().max() / x.float().abs().max().clamp_min(1e-12)).item()
        if rel != rel:  # NaN: never a success
            return {"ok": False, "max_rel": float("nan")}
        tol = rtol_bf16 if x.dtype == torch.bfloat16 else rtol_fp32
        ok &= rel <= tol
        worst = max(worst, rel)
        rels.append(rel)
    return {"ok": bool(ok) and len(a) == len(b), "max_rel": worst, "rels": rels}


def _rel_err(x, ref) -> float:
    return ((x.double() - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()


def _fp64_arbiter(case, args, kwargs, grads, out_r, out_s, gr_r, gr_s, factor: float = 2.0) -> dict | None:
    """When the Halo/solution gap exceeds the fixed threshold: both against the same computation in fp64 (a float64
    copy of the production module, inputs converted; the internal bf16 roundings disappear). The solution passes if
    its error does not exceed factor x Halo's, for outputs and gradients. None: non-modular reference, no arbiter."""
    if isinstance(case.ref, torch.nn.Module):
        m64 = copy.deepcopy(case.ref).double()
    elif callable(getattr(case.ref, "fp64", None)):  # functional reference: its dense fp64 computation
        m64 = case.ref.fp64
    else:
        return None
    a64 = [a.detach().double().requires_grad_(a.requires_grad) if isinstance(a, torch.Tensor) and a.is_floating_point()
           else a for a in args]
    with torch.enable_grad():
        o64 = _tensors(m64(*a64, **kwargs))
        ins, params = _grad_targets(a64, m64 if isinstance(m64, torch.nn.Module) else None)
        pairs = [(o, g.double()) for o, g in zip(o64, grads) if g is not None and o.requires_grad]
        g64 = torch.autograd.grad([o for o, _ in pairs], ins + params, [g for _, g in pairs], allow_unused=True) if pairs else []
    err = lambda xs, refs: max((_rel_err(x.detach(), r.detach()) for x, r in zip(xs, refs) if x is not None and r is not None),
                               default=0.0)
    each = lambda xs, refs: [None if x is None or r is None else _rel_err(x.detach(), r.detach()) for x, r in zip(xs, refs)]
    res = {"halo_out": err(out_r, o64), "sol_out": err(out_s, o64), "halo_grad": err(gr_r, g64), "sol_grad": err(gr_s, g64),
           "halo_grad_each": each(gr_r, g64), "sol_grad_each": each(gr_s, g64)}
    res["ok"] = (res["sol_out"] <= factor * res["halo_out"] + 1e-7) and (res["sol_grad"] <= factor * res["halo_grad"] + 1e-7)
    return res


def gate(ref, sol, case, seeds, rtol_bf16: float, rtol_fp32: float) -> dict:
    """Outputs, input gradients and trainable-parameter gradients, on fresh inputs for each seed; a solution that
    modifies its inputs fails."""
    res = {"ok": True, "out": 0.0, "out_nograd": 0.0, "grad": 0.0, "mutates_inputs": False}
    for seed in seeds:
        # forward without gradient: it is this one that feeds the rest of the model under a reentrant checkpoint
        a0, k0 = case.make_inputs(seed)
        with torch.no_grad():
            co0 = _compare([o.detach() for o in _tensors(ref(*a0, **k0))], [o.detach() for o in _tensors(sol(*_clone_args(a0), **k0))],
                           rtol_bf16, rtol_fp32)
        res["out_nograd"] = max(res["out_nograd"], co0["max_rel"])
        if not co0["ok"]:  # fp64 arbiter on the outputs without gradient
            with torch.no_grad():
                arb0 = _fp64_arbiter(case, a0, k0, [None], _tensors(ref(*a0, **k0)), _tensors(sol(*_clone_args(a0), **k0)), [], [])
            if arb0 is not None:
                res.setdefault("fp64", []).append(arb0)
                co0 = {"ok": arb0["ok"]}
        res["ok"] &= co0["ok"]
        args, kwargs = case.make_inputs(seed)
        args_s = _clone_args(args)
        snapshot = [a.detach().clone() for a in _tensors(args_s)]
        out_r, out_s = _tensors(ref(*args, **kwargs)), _tensors(sol(*args_s, **kwargs))
        g = torch.Generator(device=out_r[0].device).manual_seed(1000 + seed)
        grads = [torch.randn(o.shape, generator=g, device=o.device, dtype=torch.float32).to(o.dtype) if o.is_floating_point() else None for o in out_r]
        def back(outs, a):
            ins, params = _grad_targets(a, case.module)
            pairs = [(o, gr) for o, gr in zip(outs, grads) if gr is not None and o.requires_grad]
            return list(torch.autograd.grad([o for o, _ in pairs], ins + params, [gr for _, gr in pairs], allow_unused=True))
        gr_r, gr_s = back(out_r, args), back(out_s, args_s)
        if any(not torch.equal(x, y.detach()) for x, y in zip(snapshot, _tensors(args_s))):
            res["mutates_inputs"] = True
            res["ok"] = False
        co = _compare([o.detach() for o in out_r], [o.detach() for o in out_s], rtol_bf16, rtol_fp32)
        cg = _compare(gr_r, gr_s, rtol_bf16, rtol_fp32)
        res["out"], res["grad"] = max(res["out"], co["max_rel"]), max(res["grad"], cg["max_rel"])
        # gap of each gradient (inputs in argument order, then trainable parameters)
        res["grad_names"] = ([f"arg{i}" for i, a in enumerate(_tensors(args)) if a.requires_grad]
                             + [n for n, p in (case.module.named_parameters() if case.module is not None else [])
                                if p.requires_grad])
        prev = res.get("grad_each") or [None] * len(cg.get("rels", []))
        res["grad_each"] = [r if p is None else (p if r is None else max(p, r)) for p, r in zip(prev, cg.get("rels", []))]
        passed = co["ok"] and cg["ok"]
        if not passed:
            arb = _fp64_arbiter(case, args, kwargs, grads, out_r, out_s, gr_r, gr_s)
            if arb is not None:
                res.setdefault("fp64", []).append(arb)
                passed = arb["ok"]
        res["ok"] &= passed
    return res


def _param_fingerprint(module) -> list:
    if module is None:
        return []
    return [(n, p.dtype, tuple(p.shape), float(p.detach().float().sum()), p.data_ptr()) for n, p in module.named_parameters()]


def _per_step(t: dict, calls: dict) -> float:
    return (calls["fwd_nograd"] * t["fwd_nograd_ms"] + (calls["fwd_grad"] + calls["recompute"]) * t["fwd_grad_ms"]
            + calls["bwd"] * t["bwd_ms"])


def run(unit: str, point: str, solution_src: str | None = None, *, artifacts: dict | None = None, arch: int | None = None,
        seeds=(0, 1), warmup: int = 3, reps: int = 10, rtol_bf16: float = 8e-3, rtol_fp32: float = 2e-3,
        flush_l2: bool = True, rounds: int = 3, opts: dict | None = None, cases: list | None = None,
        bandwidth: float | None = None) -> dict:
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated(device)
    bw = bandwidth or measure_bandwidth(device)
    flush = _Flush(device) if flush_l2 else (lambda: None)
    sol_mod = load_solution(solution_src) if solution_src else None
    out = {"unit": unit, "point": point, "gpu": torch.cuda.get_device_name(device), "bandwidth_gbs": bw,
           "config": getattr(problems.config(), "_source", "?"), "gpu_mem_before_mib": before / 2**20, "cases": []}
    for case in (cases if cases is not None else problems.cases(unit, point, device, **(opts or {}))):
        row = {"sig": case.sig, "roles": case.roles, "calls": case.calls}
        base_runs = [time_impl(case.ref, case, device, flush, warmup, reps, label="halo")]
        fn = None
        if sol_mod is not None:
            ctx = Ctx(unit, point, arch, problems.config(), dict(artifacts or {}), case)
            n0, t0 = aot.cache_files(), time.perf_counter()
            fingerprint = _param_fingerprint(case.module)
            fn = sol_mod.build(case.ref, ctx)
            torch.cuda.synchronize()
            row["build_s"] = time.perf_counter() - t0
            row["gate"] = gate(case.ref, fn, case, seeds, rtol_bf16, rtol_fp32)
            if _param_fingerprint(case.module) != fingerprint:  # the solution touched the production weights
                row["gate"]["ok"] = False
                row["gate"]["mutates_reference"] = True
            row["triton_compiled_on_gpu"] = aot.cache_files() - n0
            sol_runs = [time_impl(fn, case, device, flush, warmup, reps, label="solution")]
            # alternating Halo / solution rounds: the first one measured does not pay the GPU's cold state alone
            for _ in range(rounds - 1):
                base_runs.append(time_impl(case.ref, case, device, flush, 1, reps, memory=False, label="halo"))
                sol_runs.append(time_impl(fn, case, device, flush, 1, reps, memory=False, label="solution"))
        base = _median_merge(base_runs)
        row["halo"] = base
        row["halo_ms_per_step"] = _per_step(base, case.calls)
        args, _ = case.make_inputs(0)
        f_fwd, f_bwd = case.flops(args)
        row["halo_gbs"] = {"fwd": base["io_fwd_bytes"] / (base["fwd_grad_ms"] / 1e3) / 1e9,
                           "bwd": base["io_bwd_bytes"] / (base["bwd_ms"] / 1e3) / 1e9}
        row["halo_pct_bw"] = {k: 100 * v / bw for k, v in row["halo_gbs"].items()}
        if f_fwd:
            row["halo_tflops"] = {"fwd": f_fwd / (base["fwd_grad_ms"] / 1e3) / 1e12, "bwd": f_bwd / (base["bwd_ms"] / 1e3) / 1e12}
        if sol_mod is not None:
            sol = _median_merge(sol_runs)
            row["solution"] = sol
            row["solution_ms_per_step"] = _per_step(sol, case.calls)
            row["speedup"] = row["halo_ms_per_step"] / row["solution_ms_per_step"]
            row["solution_pct_bw"] = {"fwd": 100 * sol["io_fwd_bytes"] / (sol["fwd_grad_ms"] / 1e3) / 1e9 / bw,
                                      "bwd": 100 * sol["io_bwd_bytes"] / (sol["bwd_ms"] / 1e3) / 1e9 / bw}
            if f_fwd:
                row["solution_tflops"] = {"fwd": f_fwd / (sol["fwd_grad_ms"] / 1e3) / 1e12, "bwd": f_bwd / (sol["bwd_ms"] / 1e3) / 1e12}
        out["cases"].append(row)
        if cases is None:
            del case
            torch.cuda.empty_cache()
    out["gate_detail"] = "sorties (avec et sans gradient), gradients d'entrée, entrées et poids non modifiés"
    out["halo_ms_per_step"] = sum(r["halo_ms_per_step"] for r in out["cases"])
    if sol_mod is not None:
        out["solution_ms_per_step"] = sum(r["solution_ms_per_step"] for r in out["cases"])
        out["speedup"] = out["halo_ms_per_step"] / out["solution_ms_per_step"]
        out["gate_ok"] = all(r["gate"]["ok"] for r in out["cases"])
    return out


def profile_pass(unit: str, point: str, solution_src: str | None = None, impl: str = "halo", *, arch: int | None = None,
                 warmup: int = 2, seed: int = 0, opts: dict | None = None) -> list[dict]:
    """One pass of each phase per case, under the NVTX ranges prof > prof:c<i>:<phase>, for ncu/nsys (include "prof/").
    Warm-up outside the range. Returns the table of cases (signature, calls per step) to weight the report."""
    device = torch.device("cuda")
    sol_mod = load_solution(solution_src) if solution_src else None
    table = []
    for idx, case in enumerate(problems.cases(unit, point, device, **(opts or {}))):
        fn = case.ref
        if impl == "solution":
            fn = sol_mod.build(case.ref, Ctx(unit, point, arch, problems.config(), {}, case))
        args, kwargs = case.make_inputs(seed)
        outs = _tensors(fn(*args, **kwargs))
        grad_outs = [torch.randn_like(o) if o.is_floating_point() else None for o in outs]
        ins, params = _grad_targets(args, case.module)

        def bwd(out):
            pairs = [(o, g) for o, g in zip(out, grad_outs) if g is not None and o.requires_grad]
            torch.autograd.grad([o for o, _ in pairs], ins + params, [g for _, g in pairs], allow_unused=True)

        for _ in range(warmup):
            with torch.no_grad():
                fn(*args, **kwargs)
            bwd(_tensors(fn(*args, **kwargs)))
        torch.cuda.synchronize()
        nvtx = torch.cuda.nvtx
        # cudaProfilerStart/Stop covers the whole process: the backward, launched by the autograd thread (outside the
        # NVTX ranges of the main thread), is captured too; the analysis attaches it by launch order.
        torch.cuda.cudart().cudaProfilerStart()
        nvtx.range_push("prof")
        nvtx.range_push(f"c{idx}:fwd")
        with torch.no_grad():
            fn(*args, **kwargs)
        torch.cuda.synchronize()
        nvtx.range_pop()
        nvtx.range_push(f"c{idx}:recompute")
        out = _tensors(fn(*args, **kwargs))
        torch.cuda.synchronize()
        nvtx.range_pop()
        nvtx.range_push(f"c{idx}:bwd")
        bwd(out)
        torch.cuda.synchronize()
        nvtx.range_pop()
        nvtx.range_pop()
        torch.cuda.cudart().cudaProfilerStop()
        table.append({"case": idx, "sig": case.sig, "roles": case.roles, "calls": case.calls})
    return table


def _frame(frames) -> str:
    """The first informative frame of an allocation: code generated by Inductor, the solution, Halo, transformers
    or inkbench."""
    keys = ("torchinductor", "solution", "/halo/", "transformers/models", "inkbench")
    for f in frames or []:
        name = f.get("filename", "")
        if any(k in name for k in keys):
            return f"{name.rsplit('/', 1)[-1]}:{f.get('line')} {f.get('name')}"
    f = (frames or [{}])[0]
    return f"{f.get('filename', '?').rsplit('/', 1)[-1]}:{f.get('line')} {f.get('name')}"


def _live_at_peak(snapshot, top: int = 12) -> dict:
    """Replays the allocation trace: the peak reached, and what was alive at that moment (size, origin)."""
    live, cur, peak, at_peak = {}, 0, 0, {}
    for trace in snapshot.get("device_traces", []):
        for ev in trace:
            act, addr, size = ev.get("action"), ev.get("addr"), ev.get("size", 0)
            if act == "alloc":
                live[addr] = (size, _frame(ev.get("frames")))
                cur += size
                if cur > peak:
                    peak, at_peak = cur, dict(live)
            elif act in ("free_requested", "free_completed") and addr in live:
                if act == "free_requested":
                    cur -= live.pop(addr)[0]
    groups: dict = {}
    for size, where in at_peak.values():
        g = groups.setdefault(where, [0, 0])
        g[0] += size
        g[1] += 1
    rows = sorted(((w, s / 2**20, n) for w, (s, n) in groups.items()), key=lambda r: -r[1])[:top]
    return {"peak_mib": peak / 2**20, "live_at_peak": [{"where": w, "mib": m, "count": n} for w, m, n in rows]}


def memory_profile(unit: str, point: str, solution_src: str | None = None, *, cases: list, case_ids=None,
                   artifacts: dict | None = None, arch: int | None = None, seed: int = 0, warmup: int = 3) -> dict:
    """Memory profile per case and per implementation (Halo, solution): memory per phase (forward without gradient,
    forward with gradient, backward), tensors kept for the backward (shape, dtype, MiB), what is alive at the peak,
    and the HTML timeline of torch.cuda._memory_viz (the allocation history of one round trip)."""
    from torch.cuda import _memory_viz

    device = torch.device("cuda")
    sol_mod = load_solution(solution_src) if solution_src else None
    out = {"unit": unit, "point": point, "gpu": torch.cuda.get_device_name(device), "cases": []}
    for i, case in enumerate(cases):
        if case_ids is not None and i not in case_ids:
            continue
        impls = [("halo", case.ref)]
        if sol_mod is not None:
            impls.append(("solution", sol_mod.build(case.ref, Ctx(unit, point, arch, problems.config(),
                                                                  dict(artifacts or {}), case))))
        row = {"case": i, "sig": case.sig, "calls": case.calls, "impls": {}}
        args, kwargs = case.make_inputs(seed)
        ins, params = _grad_targets(args, case.module)
        keep = {t.untyped_storage().data_ptr() for t in _tensors(args) + list(case.module.parameters() if case.module else [])}
        for label, fn in impls:
            grad_outs = [torch.randn_like(o) if o.is_floating_point() else None for o in _tensors(fn(*args, **kwargs))]

            def fwd_bwd(saved=None):
                ctx = torch.autograd.graph.saved_tensors_hooks(*saved) if saved else contextlib.nullcontext()
                with ctx:
                    o = _tensors(fn(*args, **kwargs))
                return o

            for _ in range(warmup):
                with torch.no_grad():
                    fn(*args, **kwargs)
                o = fwd_bwd()
                pairs = [(x, g) for x, g in zip(o, grad_outs) if g is not None and x.requires_grad]
                torch.autograd.grad([x for x, _ in pairs], ins + params, [g for _, g in pairs], allow_unused=True)
                del o, pairs
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.memory._record_memory_history(max_entries=200000, stacks="python")
            base = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad():
                o = fn(*args, **kwargs)
            out_nograd = _nbytes(_tensors(o))
            del o
            torch.cuda.synchronize()
            peak_nograd = torch.cuda.max_memory_allocated(device) - base
            saved = {}

            def pack(t):
                p = t.untyped_storage().data_ptr()
                if p not in keep and p not in saved:
                    saved[p] = (tuple(t.shape), str(t.dtype).replace("torch.", ""), t.untyped_storage().nbytes())
                return t

            torch.cuda.reset_peak_memory_stats(device)
            o = fwd_bwd((pack, lambda t: t))
            torch.cuda.synchronize()
            peak_fwd = torch.cuda.max_memory_allocated(device) - base
            held = torch.cuda.memory_allocated(device) - base
            torch.cuda.reset_peak_memory_stats(device)
            pairs = [(x, g) for x, g in zip(o, grad_outs) if g is not None and x.requires_grad]
            grads = torch.autograd.grad([x for x, _ in pairs], ins + params, [g for _, g in pairs], allow_unused=True)
            torch.cuda.synchronize()
            peak_bwd = torch.cuda.max_memory_allocated(device) - base
            snap = torch.cuda.memory._snapshot()
            torch.cuda.memory._record_memory_history(enabled=None)
            del o, pairs, grads
            row["impls"][label] = {
                "fwd_nograd_peak_mib": peak_nograd / 2**20, "fwd_nograd_out_mib": out_nograd / 2**20,
                "fwd_grad_peak_mib": peak_fwd / 2**20, "held_after_fwd_mib": held / 2**20,
                "bwd_peak_mib": peak_bwd / 2**20,
                "saved": sorted(({"shape": s, "dtype": d, "mib": n / 2**20} for s, d, n in saved.values()),
                                key=lambda r: -r["mib"]),
                "trace": _live_at_peak(snap),
                "html": _memory_viz.trace_plot(snap),
            }
            torch.cuda.empty_cache()
        out["cases"].append(row)
    return out


def memory_markdown(res: dict) -> str:
    lines = [f"## Profil mémoire — {res['unit']} @ {res['point']} — {res['gpu']}", ""]
    for row in res["cases"]:
        lines += [f"### cas {row['case']} : {row['sig']}", "",
                  "| impl | fwd sans grad : pic / sortie | fwd avec grad : pic / gardé après | bwd : pic | tenseurs gardés |",
                  "|---|---|---|---|---|"]
        for label, m in row["impls"].items():
            saved = "<br>".join(f"{s['shape']} {s['dtype']} {s['mib']:.0f} MiB" for s in m["saved"][:6]) or "—"
            lines.append(f"| {label} | {m['fwd_nograd_peak_mib']:.0f} / {m['fwd_nograd_out_mib']:.0f} MiB | "
                         f"{m['fwd_grad_peak_mib']:.0f} / {m['held_after_fwd_mib']:.0f} MiB | {m['bwd_peak_mib']:.0f} MiB | {saved} |")
        for label, m in row["impls"].items():
            lines += ["", f"**{label}** — vivant au pic de la trace ({m['trace']['peak_mib']:.0f} MiB au-dessus de l'état de départ, "
                      "entrées comprises si allouées pendant la trace) :", "", "| origine | MiB | allocations |", "|---|---|---|"]
            lines += [f"| {r['where']} | {r['mib']:.0f} | {r['count']} |" for r in m["trace"]["live_at_peak"]]
        lines.append("")
    return "\n".join(lines)


def _arb_note(g: dict) -> str:
    """fp64 errors when the arbiter ruled: Halo / solution, outputs then gradients (worst seed)."""
    if not g.get("fp64"):
        return ""
    w = {k: max(a[k] for a in g["fp64"]) for k in ("halo_out", "sol_out", "halo_grad", "sol_grad")}
    return f" ; fp64 out {w['halo_out']:.1e}/{w['sol_out']:.1e}, grad {w['halo_grad']:.1e}/{w['sol_grad']:.1e}"


def to_markdown(res: dict) -> str:
    lines = [f"## {res['unit']} @ {res['point']} — {res['gpu']} (débit mesuré {res['bandwidth_gbs']:.0f} Go/s, config {res['config']})", ""]
    sol = "speedup" in res
    head = "| sig | appels nog/g/rec/bwd | Halo fwd / fwd+grad / bwd (ms) | Halo ms/pas | Halo % débit fwd/bwd |"
    if sol:
        head += " solution fwd / fwd+grad / bwd (ms) | sol. ms/pas | sol. % débit fwd/bwd | gain | portail (out/grad max_rel) | build s | compil. GPU |"
    lines += [head, "|" + "---|" * (head.count("|") - 1)]
    for r in res["cases"]:
        h, c = r["halo"], r["calls"]
        sig = r["sig"].split("|")[0][:60]
        cells = [sig, f"{c['fwd_nograd']}/{c['fwd_grad']}/{c['recompute']}/{c['bwd']}",
                 f"{h['fwd_nograd_ms']:.3f} / {h['fwd_grad_ms']:.3f} / {h['bwd_ms']:.3f}", f"{r['halo_ms_per_step']:.1f}",
                 f"{r['halo_pct_bw']['fwd']:.0f} / {r['halo_pct_bw']['bwd']:.0f}" + (f" ({r['halo_tflops']['fwd']:.0f}/{r['halo_tflops']['bwd']:.0f} TFLOP/s)" if "halo_tflops" in r else "")]
        if sol:
            s, g = r["solution"], r["gate"]
            cells += [f"{s['fwd_nograd_ms']:.3f} / {s['fwd_grad_ms']:.3f} / {s['bwd_ms']:.3f}", f"{r['solution_ms_per_step']:.1f}",
                      f"{r['solution_pct_bw']['fwd']:.0f} / {r['solution_pct_bw']['bwd']:.0f}",
                      f"x{r['speedup']:.2f}", f"{'PASS' if g['ok'] else 'FAIL'} ({g['out']:.1e}/{g['grad']:.1e}{', MUTE' if g['mutates_inputs'] else ''})" + _arb_note(g),
                      f"{r['build_s']:.2f}", str(r["triton_compiled_on_gpu"])]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(f"Total Halo : {res['halo_ms_per_step']:.1f} ms/pas" + (
        f" ; solution : {res['solution_ms_per_step']:.1f} ms/pas (x{res['speedup']:.2f}), portail {'PASS' if res['gate_ok'] else 'FAIL'}" if sol else ""))
    return "\n".join(lines)
