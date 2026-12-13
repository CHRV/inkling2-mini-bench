"""GPU driver: the inkling2-mini-sft-lora-1gpu row run as is (scripts/training/sft.py, the row's config rendered by
the kit with REF_SEQ/REF_BATCH/REF_STEPS/REF_DATA, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True), with,
as in the kit's recording.py, a callback and a training_step wrapper added from outside. Nothing is changed in
Halo; the bench hooks change neither the numerics nor the kernels (record_function/NVTX add no kernel).

  python kit_run.py data    --seqs 1024,2048                       # the kit's canonical data (CPU)
  python kit_run.py units   --seq 1024 --batches 1,max [--unit attn_residual] [--trace] [--nvtx]
                            [--compare attn_residual=candidates:identity_copy] [--batch-max 32]
  python kit_run.py profile --seq 1024 --batch 1 [--units-json <units.json>]

units: after a few real steps (compilation and warm-up done), for each batch: timed steps (median),
capture pass (counting the calls per phase), timing of each production unit on its captured inputs,
and a "where the time goes" report. The max batch is probed in-process with the real search_max_batch
(an ESTIMATE of the batch that compare.py would find by rerunning the base; --batch-max forces the official value).
profile: one launch of the row at the point, Halo's profiler active (enable_torch_profiler), ink/* labels set by the
hooks; aggregation by profile_step.py, Chrome/Perfetto trace + TensorBoard + key_averages per shape.
"""

from __future__ import annotations

import argparse
import gzip
import importlib
import json
import os
import runpy
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE = Path("/workspace")
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(1, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import yaml  # noqa: E402
from transformers import TrainerCallback  # noqa: E402

ROW = "inkling2-mini-sft-lora-1gpu"
STATE: dict = {"trainer": None, "inputs": None, "step_ms": [], "peak": None, "losses": [], "record_losses": False}


def _row():
    from scripts.benchmarks.reference.rows import load_rows

    return load_rows()[ROW]


def _root() -> Path:
    from scripts.benchmarks.reference.rows import resolve_root

    root, _ = resolve_root(None)
    root.mkdir(parents=True, exist_ok=True)
    return root


def ensure_data(seq: int) -> Path:
    from scripts.benchmarks.reference.rows import data_dir

    d = data_dir(_root(), ROW, seq)
    if not (d / "halo").exists():
        subprocess.run([sys.executable, "scripts/benchmarks/reference/compare.py", "data", ROW, "--seq", str(seq)],
                       cwd=WORKSPACE, check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    return d


def render(seq: int, batch: int, steps: int, run_dir: Path, extra: dict | None = None) -> tuple[Path, list[str]]:
    """The row's config, rendered exactly as the kit renders it (launch_env + render_config), plus any profiling keys
    (declared by Halo: TorchProfilerArguments)."""
    from scripts.benchmarks.reference.launching import launch_env, launch_overrides, render_config
    from scripts.benchmarks.reference.rows import Point

    row = _row()
    run_dir.mkdir(parents=True, exist_ok=True)
    template = (WORKSPACE / row["config"]).read_text()
    values = launch_env(_root(), row, Point(seq, batch), steps, run_dir)
    text = render_config(template, values)
    if extra:
        text += "\n# --- banc (profilage seulement) ---\n" + yaml.safe_dump(extra, sort_keys=False)
    config = run_dir / "config.yaml"
    config.write_text(text)
    for k, v in row.get("env", {}).items():
        os.environ.setdefault(k, str(v))
    os.environ.update({k: v for k, v in values.items() if k in ("REF_OUT", "REF_CANON")})
    return config, launch_overrides(row, yaml.safe_load(template))


class StepClock(TrainerCallback):
    def on_step_begin(self, args, state, control, **kw):
        torch.cuda.synchronize()
        if state.global_step == 2:
            torch.cuda.reset_peak_memory_stats()
        self._t = time.perf_counter()

    def on_step_end(self, args, state, control, **kw):
        torch.cuda.synchronize()
        STATE["step_ms"].append((time.perf_counter() - self._t) * 1e3)
        STATE["peak"] = torch.cuda.max_memory_allocated() / 2**30


def _install_hijack(extra_callbacks: list) -> None:
    import halo.entrypoints.script as script_runner
    from halo.trainers.distributed_trainer import DistributedTrainerMixin

    original_build = script_runner.configure_balancing_and_build_callbacks

    def build(*a, **k):
        return [*original_build(*a, **k), StepClock(), *extra_callbacks]

    script_runner.configure_balancing_and_build_callbacks = build
    original_step = DistributedTrainerMixin.training_step

    def training_step(self, model, inputs, num_items_in_batch=None):
        if STATE["trainer"] is None:
            STATE["trainer"] = self
        cut = int(os.environ.get("BENCH_TRUNCATE", "0"))  # bench: batch cut to cut tokens (lengths off the grid)
        if cut:
            inputs = {k: (v[:, :cut].contiguous() if torch.is_tensor(v) and v.dim() >= 2 and v.shape[1] > cut else v)
                      for k, v in inputs.items()}
        loss = original_step(self, model, inputs, num_items_in_batch)
        if STATE.get("record_losses"):
            STATE["losses"].append(float(loss.detach().float()))
        return loss

    DistributedTrainerMixin.training_step = training_step


def run_sft(config: Path, overrides: list[str]) -> None:
    sys.argv = [str(WORKSPACE / "scripts/training/sft.py"), str(config), *overrides]
    os.chdir(WORKSPACE)
    runpy.run_path(sys.argv[0], run_name="__main__")


# ----------------------------------------------------------------------------------------------------------------------
# units
# ----------------------------------------------------------------------------------------------------------------------
class UnitsBench(TrainerCallback):
    def __init__(self, a, seq: int, out: Path):
        self.a, self.seq, self.out = a, seq, out

    def on_train_end(self, args, state, control, **kw):
        if self.a.install:
            bench_installed(self.a, self.seq, self.out)
        else:
            bench_units(self.a, self.seq, self.out)


class AttnGate(TrainerCallback):
    """After the trainer's steps: the fp64 attnblock gate at the point, then (INKBENCH_ROUTER_VERIFY=1) one step with
    the router installed, each logit served from the cache is recomputed and compared."""

    def __init__(self, a, out: Path):
        self.a, self.out = a, out

    def on_train_end(self, args, state, control, **kw):
        from inkbench import gate_attnblock, install

        trainer = STATE["trainer"]
        model = trainer.model_wrapped if trainer.model_wrapped is not None else trainer.model
        batch = _make_batch(trainer, self.a.batch)
        report = gate_attnblock.run(model, batch, self.out / f"attngate_{self.a.seq}x{self.a.batch}.json")
        undo = install.install(model)
        loss = _loss(trainer, model, batch)
        for u in undo:
            u()
        print(f"[attngate] step with installation: loss {loss:.6f}", flush=True)
        if not all(r["pass"] for r in report.values()):
            raise SystemExit("[attngate] FAILED the fp64 gate")


class GradAudit(TrainerCallback):
    def __init__(self, a, out: Path):
        self.a, self.out = a, out

    def on_train_end(self, args, state, control, **kw):
        from inkbench import grad_audit

        trainer = STATE["trainer"]
        model = trainer.model_wrapped if trainer.model_wrapped is not None else trainer.model
        grad_audit.run(trainer, model, _make_batch(trainer, self.a.batch), _loss, str(self.out))


def _make_batch(trainer, b: int):
    ds = trainer.train_dataset
    rows = [ds[i] for i in range(b)]
    return trainer._prepare_inputs(trainer.data_collator(rows))


def _step(trainer, model, batch, optimizer: bool) -> None:
    labels = batch.get("labels")
    n = (labels[..., 1:] != -100).sum() if labels is not None else None
    trainer.training_step(model, dict(batch), n)
    if optimizer:
        trainer.optimizer.step()
        trainer.optimizer.zero_grad(set_to_none=True)
    else:
        model.zero_grad(set_to_none=True)


def _fits(trainer, model, b: int) -> bool:
    try:
        _step(trainer, model, _make_batch(trainer, b), optimizer=False)
        torch.cuda.synchronize()
        return True
    except torch.OutOfMemoryError:
        return False
    finally:
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()


# Production method to replace on each instance for a unit installed in the real step.
INSTALL_TARGETS = {"moe_swiglu_softcap": "_glu_combine_packed"}


def _install_callable(model, spec: str) -> list:
    """module:function(model) -> list of functions that undo the installation (e.g. inkbench.install:install)."""
    mod, fn = spec.split(":")
    return [("undo", u) for u in getattr(importlib.import_module(mod), fn)(model)]


def _install(model, spec: str) -> list:
    """Installs the candidate unit=module:factory on each instance that carries the production method; returns
    what is needed to remove it. An instance without the method is left alone; if no instance is touched, it raises.
    Without "unit=", module:function installs itself and returns its undo functions."""
    if "=" not in spec:
        return _install_callable(model, spec)
    unit, target = spec.split("=", 1)
    mod, fn = target.split(":")
    factory = getattr(importlib.import_module(mod), fn)
    method = INSTALL_TARGETS[unit]
    done = []
    for m in model.modules():
        if hasattr(type(m), method):
            setattr(m, method, factory(getattr(m, method)))
            done.append(m)
    if not done:
        raise RuntimeError(f"--install {spec}: no instance carries {method}")
    return [(m, method) for m in done]


def _uninstall(installed) -> None:
    for m, method in reversed(installed):
        if m == "undo":
            method()
        else:
            del m.__dict__[method]


def _loss(trainer, model, batch, grads: dict | None = None) -> float:
    """Loss of one step without optimizer; grads: copies the gradients of the trainable parameters into it."""
    labels = batch.get("labels")
    n = (labels[..., 1:] != -100).sum() if labels is not None else None
    loss = trainer.training_step(model, dict(batch), n)
    if grads is not None:
        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                grads[name] = p.grad.detach().float().clone()
    model.zero_grad(set_to_none=True)
    return float(loss)


def _grad_gap(base: dict, cand: dict) -> dict:
    """Gap between the trainable gradients: worst relative norm gap per tensor, global gap and cosine; tensors
    with a zero baseline gradient, and keys present on one side only, are counted, not skipped."""
    worst, name_w, num, den, dot, cn2 = 0.0, "", 0.0, 0.0, 0.0, 0.0
    zero_base, missing = [], sorted(set(base) ^ set(cand))
    for name, g in base.items():
        c = cand.get(name)
        if c is None:
            continue
        d = (c - g).norm().item()
        b = g.norm().item()
        num, den = num + d * d, den + b * b
        dot, cn2 = dot + float((c.double() * g.double()).sum()), cn2 + c.norm().item() ** 2
        if b == 0:
            zero_base.append(name)
        elif d / b > worst:
            worst, name_w = d / b, name
    return {"max_rel_norm": worst, "worst": name_w, "global_rel_norm": (num ** 0.5) / max(den ** 0.5, 1e-30),
            "global_cos": dot / max((den * cn2) ** 0.5, 1e-300), "tensors": len(base),
            "zero_base": len(zero_base), "missing": missing}


def _timed_steps(a, trainer, model, batch) -> tuple[float, list, float]:
    for _ in range(a.warm):
        _step(trainer, model, batch, optimizer=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(a.timed):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _step(trainer, model, batch, optimizer=True)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times), times, torch.cuda.max_memory_allocated() / 2**30


def bench_installed(a, seq: int, out: Path) -> None:
    """The row's real step: production, then the installed candidate(s), on the same batch: time, peak VRAM of
    the whole step (PyTorch allocator, optimizer included) and loss on the same weights."""
    from scripts.benchmarks.reference.launching import search_max_batch

    trainer = STATE["trainer"]
    model = trainer.model_wrapped if trainer.model_wrapped is not None else trainer.model
    results = {}
    cut = int(os.environ.get("BENCH_TRUNCATE", "0"))  # batch cut in training_step: the real point is cut, not seq
    for spec in a.batches.split(","):
        if spec == "max":
            b = a.batch_max or search_max_batch(lambda x: _fits(trainer, model, x), 6, 65536 // seq, 1)
        else:
            b = int(spec)
        label = f"{cut or seq}x{b}" + ("_max" if spec == "max" else "")
        batch = _make_batch(trainer, b)
        base_ms, base_all, base_peak = _timed_steps(a, trainer, model, batch)
        torch.cuda.empty_cache()
        base_grads, cand_grads = {}, {}
        base_loss = _loss(trainer, model, batch, base_grads)
        installed = [x for s in a.install for x in _install(model, s)]
        try:
            cand_loss = _loss(trainer, model, batch, cand_grads)
            torch.cuda.empty_cache()
            cand_ms, cand_all, cand_peak = _timed_steps(a, trainer, model, batch)
        finally:
            _uninstall(installed)
        torch.cuda.empty_cache()
        gap = _grad_gap(base_grads, cand_grads)
        del base_grads, cand_grads
        base2_ms, base2_all, _ = _timed_steps(a, trainer, model, batch)  # baseline re-timed afterwards: order bias
        torch.cuda.empty_cache()
        results[label] = {
            "batch": b, "installed": a.install, "instances": len(installed),
            "base_step_ms": base_ms, "cand_step_ms": cand_ms, "speedup": base_ms / cand_ms,
            "base_peak_gib": base_peak, "cand_peak_gib": cand_peak, "saved_gib": base_peak - cand_peak,
            "base_loss": base_loss, "cand_loss": cand_loss, "loss_rel": abs(cand_loss - base_loss) / abs(base_loss),
            "base_all_ms": base_all, "cand_all_ms": cand_all, "base2_step_ms": base2_ms, "base2_all_ms": base2_all,
            "speedup_vs_base2": base2_ms / cand_ms, "grad_gap": gap,
        }
        r = results[label]
        print(f"[install] {label}: step {base_ms:.1f}->{cand_ms:.1f} ms (x{r['speedup']:.3f}); peak {base_peak:.2f}->"
              f"{cand_peak:.2f} GiB (-{r['saved_gib']:.2f}) ; loss {base_loss:.6f} / {cand_loss:.6f} ; base after "
              f"{base2_ms:.1f} ms (x{r['speedup_vs_base2']:.3f}) ; gradients {gap}", flush=True)
        del batch
    out.mkdir(parents=True, exist_ok=True)
    (out / f"installed_seq{seq}{f'_cut{cut}' if cut else ''}.json").write_text(json.dumps(results, indent=1))


def bench_units(a, seq: int, out: Path) -> None:
    import candidates as cand
    import units
    from scripts.benchmarks.reference.launching import search_max_batch

    trainer = STATE["trainer"]
    model = trainer.model_wrapped if trainer.model_wrapped is not None else trainer.model
    device = torch.device("cuda")
    loop_steps = list(STATE["step_ms"])
    results = {}
    for spec in a.batches.split(","):
        if spec == "max":
            if a.batch_max:
                b, how = a.batch_max, "imposé (--batch-max)"
            else:
                limit = 65536 // seq
                b = search_max_batch(lambda x: _fits(trainer, model, x), 6, limit, 1)
                how = f"sondé dans le processus avec search_max_batch (6 sondes, plafond {limit}) : ESTIMATION"
        else:
            b, how = int(spec), "fixe"
        label = f"{seq}x{b}" + ("_max" if spec == "max" else "")
        batch = _make_batch(trainer, b)
        for _ in range(a.warm):
            _step(trainer, model, batch, optimizer=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(a.timed):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _step(trainer, model, batch, optimizer=True)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
        step_ms = statistics.median(times)
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
        rec = units.Recorder(model, capture=True, point=label).install()
        try:
            with rec.recording():
                _step(trainer, model, batch, optimizer=False)
        finally:
            rec.remove()
        torch.cuda.empty_cache()
        missing = units.missing_units(rec, units.EXPECTED_GPU_UNITS)
        only = {a.unit} if a.unit else None
        pdir = out / label
        pdir.mkdir(parents=True, exist_ok=True)
        files = None
        if a.trace:
            files = units.profile_isolated(rec, device, str(pdir / "isolated_profile"), only=only, nvtx=a.nvtx,
                                           warmup=a.unit_warmup, reps=a.unit_reps)
        else:
            units.time_all(rec, device, only=only, nvtx=a.nvtx, warmup=a.unit_warmup, reps=a.unit_reps)
        meta = {
            "point": label, "seq": seq, "batch": b, "batch_how": how, "device": torch.cuda.get_device_name(),
            "step_ms_manual_median": step_ms, "step_ms_manual_all": times,
            "step_ms_trainer_loop": loop_steps, "peak_allocated_gib": peak_gib,
            "missing_units": missing, "trace_files": files,
            "note": "pas mesuré = training_step + optimizer.step de production sur le lot canonique, sans chargeur ; "
            "le pas officiel (compare.py) compte aussi le chargeur et les callbacks.",
        }
        summary = units.summarize(rec, step_ms, meta)
        units.write_report(summary, str(pdir / "units"))
        if a.compare:
            point_set = cand.CaptureSet(label, list(rec.entries.values()), batch_max=(spec == "max"))
            text_config = model.config.get_text_config()
            # Inkling's head truncates the logits to unpadded_vocab_size: an id beyond it falls out of the loss.
            vocab = getattr(text_config, "unpadded_vocab_size", None) or text_config.vocab_size

            def fuzz_step(fb):
                _step(trainer, model, fb, optimizer=False)

            sets = [point_set, *cand.capture_shapes(model, fuzz_step, cand.default_fuzz_shapes(8), vocab, device)]
            res = []
            for spec_c in a.compare:
                unit, target = spec_c.split("=", 1)
                mod, fn = target.split(":")
                factory = getattr(importlib.import_module(mod), fn)
                res.append(cand.gate(unit, sets, factory, device))
            (pdir / "candidates.md").write_text(cand.report(res))
            (pdir / "candidates.json").write_text(json.dumps([r.__dict__ for r in res], default=str, indent=1))
        results[label] = {"step_ms": step_ms, "peak_gib": peak_gib, "missing": missing,
                          "estimated_step_ms": summary["reconciliation"]["estimated_step_ms"]}
        print(f"[units] {label}: step {step_ms:.1f} ms, peak {peak_gib:.1f} GiB, missing units {missing}", flush=True)
        del rec, batch
        torch.cuda.empty_cache()
    (out / f"units_seq{seq}_index.json").write_text(json.dumps(results, indent=1))


class CaptureBundle(TrainerCallback):
    """End of the real training (compilation and warm-up done): capture the inputs of each unit at the point(s)
    and on the shapes off the point, then a bundle on the Volume (bundle.py) for UnitBench."""

    def __init__(self, a, out: Path):
        self.a, self.out = a, out

    def on_train_end(self, args, state, control, **kw):
        import bundle
        import candidates as cand
        import units

        trainer = STATE["trainer"]
        model = trainer.model_wrapped if trainer.model_wrapped is not None else trainer.model
        sets, batch_max, step_ms = {}, [], {}
        for spec in self.a.points.split(","):
            seq_s, b_s = spec.split("x")
            if int(seq_s) != self.a.seq:
                raise SystemExit(f"capture: one launch per length ({spec} != seq {self.a.seq})")
            b = int(b_s.rstrip("M"))
            if b_s.endswith("M"):
                batch_max.append(f"{self.a.seq}x{b}")
            label = f"{self.a.seq}x{b}"
            batch = _make_batch(trainer, b)
            for _ in range(2):
                _step(trainer, model, batch, optimizer=True)
            times = []
            for _ in range(3):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _step(trainer, model, batch, optimizer=True)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1e3)
            step_ms[label] = statistics.median(times)
            rec = units.Recorder(model, capture=True, point=label).install()
            try:
                with rec.recording():
                    _step(trainer, model, batch, optimizer=False)
            finally:
                rec.remove()
            sets[label] = list(rec.entries.values())
            keep = os.environ.get("BUNDLE_UNITS")  # e.g. "layer": a bundle reduced to these units (long shapes)
            if keep:
                sets[label] = [e for e in sets[label] if e.unit in keep.split(",")]
            print(f"[capture] {label}: {len(sets[label])} entries, missing "
                  f"{units.missing_units(rec, units.EXPECTED_GPU_UNITS)}", flush=True)
        meta = {"row": ROW, "gpu": torch.cuda.get_device_name(), "seq": self.a.seq, "batch_max_points": batch_max,
                "step_ms_manual_median": step_ms, "step_ms_trainer_loop": list(STATE["step_ms"])}
        # Points bundle first: a failure on the shapes off the point does not lose the capture.
        info = bundle.save_bundle(sets, str(self.out), meta, model)
        print("[capture] bundle (points) " + json.dumps(info), flush=True)
        if not self.a.no_fuzz:
            text = model.config.get_text_config()
            vocab = getattr(text, "unpadded_vocab_size", None) or text.vocab_size

            def fuzz_step(fb):
                _step(trainer, model, fb, optimizer=False)

            try:
                for cs in cand.capture_shapes(model, fuzz_step, cand.default_fuzz_shapes(8), vocab,
                                              torch.device("cuda")):
                    sets[cs.label] = cs.entries
            except Exception as error:  # noqa: BLE001 - reported, the points bundle stays valid
                print(f"[capture] shapes off the point failed: {type(error).__name__}: {error}", flush=True)
                return
            info = bundle.save_bundle(sets, str(self.out), meta, model)
        print("[capture] bundle " + json.dumps(info), flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# profile
# ----------------------------------------------------------------------------------------------------------------------
class Annotate(TrainerCallback):
    """ink/<unit>/<phase> labels (record_function, + NVTX optionally) on the live model for all of training."""

    def __init__(self, nvtx: bool):
        self.nvtx, self.rec = nvtx, None

    def on_train_begin(self, args, state, control, model=None, **kw):
        import units

        self.rec = units.Recorder(model, capture=False).install()
        self.rec.annotate, self.rec.nvtx = True, self.nvtx
        self.rec.active = True

    def on_train_end(self, args, state, control, **kw):
        if self.rec is not None:
            self.rec.active = False
            self.rec.remove()


def _wrap_halo_profiler(out: Path) -> None:
    """Halo's callback exports its trace; the bench adds, on its side, key_averages tables grouped by input shape
    (top 30 kernels by own CUDA time) at the moment its window closes."""
    from halo.callbacks.torch_profiler import TorchProfilerCallback

    original = TorchProfilerCallback._on_trace_ready

    def on_trace_ready(self, prof):
        out.mkdir(parents=True, exist_ok=True)
        table = prof.key_averages(group_by_input_shape=True).table(sort_by="self_cuda_time_total", row_limit=30)
        (out / f"key_averages_by_shape_cycle{self._cycle + 1}.txt").write_text(table)
        return original(self, prof)

    TorchProfilerCallback._on_trace_ready = on_trace_ready


class InstallAtBegin(TrainerCallback):
    """Installs the candidates at the start of training (before step 1), as losscheck does, to profile our stack."""

    def __init__(self, specs: list):
        self.specs, self.installed = specs, []

    def on_train_begin(self, args, state, control, model=None, **kw):
        for spec in self.specs:
            self.installed += _install(model, spec)

    def on_train_end(self, args, state, control, **kw):
        _uninstall(self.installed)


def finish_profile(out: Path, point: str, units_json: str | None) -> None:
    import profile_step

    traces = sorted(out.glob("halo_profiler/**/*.trace.json*"))
    if not traces:
        raise SystemExit(f"no trace under {out / 'halo_profiler'}")
    trace = traces[-1]
    plain = out / "trace.json"
    opener = gzip.open if trace.suffix == ".gz" else open
    with opener(trace, "rb") as src, open(plain, "wb") as dst:
        shutil.copyfileobj(src, dst)
    (out / "tb").mkdir(exist_ok=True)
    shutil.copy(plain, out / "tb" / f"{point}.pt.trace.json")
    agg = profile_step.aggregate(profile_step.load_trace(str(plain)))
    steps = STATE["step_ms"]
    wall = statistics.median(steps[1:4]) if len(steps) >= 4 else None  # steps before the profiler window
    units = json.load(open(units_json)) if units_json and os.path.exists(units_json) else None
    rec = profile_step.reconcile(agg, units, wall)
    (out / "profile.json").write_text(json.dumps({"aggregate": agg, "by_unit": profile_step.by_unit(agg),
                                                  "reconciliation": rec, "step_ms": steps}, indent=1))
    (out / "profile.md").write_text(profile_step.to_markdown(agg, rec, point))
    print((out / "profile.md").read_text(), flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# losscheck: the jury's loss checks (judging.py of the kit) on our installed units, without integration into Halo
# ----------------------------------------------------------------------------------------------------------------------
class LossRecorder(TrainerCallback):
    """Installs the candidates at the start of training (before step 1) and records the loss of each step."""

    def __init__(self, specs: list, out: Path):
        self.specs, self.out, self.losses, self.installed = specs, out, [], []
        STATE["record_losses"] = True  # loss returned by training_step, as a fallback if on_log sees nothing

    def on_train_begin(self, args, state, control, model=None, **kw):
        for spec in self.specs:
            self.installed += _install(model, spec)

    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "loss" in logs and "train_runtime" not in logs:
            self.losses.append(float(logs["loss"]))

    def on_train_end(self, args, state, control, **kw):
        steps = STATE["step_ms"][2:]
        history = [float(e["loss"]) for e in state.log_history if "loss" in e and "train_runtime" not in e]
        source = "on_log" if self.losses else "log_history" if history else "training_step"
        self.losses = self.losses or history or STATE["losses"]
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.out.write_text(json.dumps({"losses": self.losses, "loss_source": source, "step_ms": STATE["step_ms"],
                                        "log_history_keys": sorted({k for e in state.log_history for k in e}),
                                        "median_step_ms": statistics.median(steps) if steps else None,
                                        "peak_gib": STATE["peak"], "install": self.specs}))
        _uninstall(self.installed)


def judge_losses(seq: int, batch: int, files: list[str]) -> dict:
    """base_*.json and head_*.json files of one point: step1_loss, loss_band (each head run) and the kit's loss_mean,
    plus the median gain of the timed steps."""
    from scripts.benchmarks.reference import judging
    from scripts.benchmarks.reference.rows import Point

    runs = {"base": [], "head": []}
    for f in sorted(files):
        runs["base" if Path(f).name.startswith("base") else "head"].append(json.loads(Path(f).read_text()))
    base, head = [r["losses"] for r in runs["base"]], [r["losses"] for r in runs["head"]]
    floor = _row().get("loss_band_floor", {}).get(Point(seq, batch).key)
    verdict = {
        "step1_loss": judging.check_step1_loss([s[0] for s in base], [s[0] for s in head]),
        "loss_band": [judging.check_loss_band(base, h, floor) for h in head],
        "loss_mean": judging.check_loss_mean(base, head) if len(base) == len(head) >= 3 else "moins de 3 lancements par côté",
        "median_step_ms": {side: [r["median_step_ms"] for r in rs] for side, rs in runs.items()},
        "peak_gib": {side: [r["peak_gib"] for r in rs] for side, rs in runs.items()},
    }
    b, h = (statistics.median(verdict["median_step_ms"][s]) for s in ("base", "head"))
    verdict["speedup"] = b / h
    return verdict


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--seqs", default="1024,2048,4096,8192,16384,32768")
    u = sub.add_parser("units")
    u.add_argument("--seq", type=int, required=True)
    u.add_argument("--batches", default="1,max")
    u.add_argument("--batch-max", type=int)
    u.add_argument("--loop-steps", type=int, default=8, help="real steps of the trainer loop before the bench")
    u.add_argument("--warm", type=int, default=2)
    u.add_argument("--timed", type=int, default=5)
    u.add_argument("--unit", help="a single unit (catalog name), isolated at the point")
    u.add_argument("--unit-warmup", type=int, default=3)
    u.add_argument("--unit-reps", type=int, default=10)
    u.add_argument("--trace", action="store_true", help="trace.json + TensorBoard + key_averages of isolated timing")
    u.add_argument("--nvtx", action="store_true")
    u.add_argument("--compare", action="append", help="unit=module:factory (see candidates.py)")
    u.add_argument("--install", action="append", default=[],
                   help="unit=module:factory installed in the real step: time, peak VRAM, loss; prod vs candidate")
    u.add_argument("--out", default="/vol/results")
    rd = sub.add_parser("render", help="CPU check: the row's config as rendered by the kit, read back as YAML")
    rd.add_argument("--seq", type=int, default=1024)
    rd.add_argument("--batch", type=int, default=1)
    cp = sub.add_parser("capture")
    cp.add_argument("--seq", type=int, required=True)
    cp.add_argument("--points", required=True, help="e.g. 1024x1; suffix M = batch-max point (e.g. 1024x8M)")
    cp.add_argument("--loop-steps", type=int, default=8)
    cp.add_argument("--no-fuzz", action="store_true")
    cp.add_argument("--name", required=True, help="bundle name under /vol/bundles/")
    lc = sub.add_parser("losscheck", help="one 25-step launch of the row, candidates installed at step 1, losses saved")
    lc.add_argument("--seq", type=int, required=True)
    lc.add_argument("--batch", type=int, required=True)
    lc.add_argument("--steps", type=int, default=25)
    lc.add_argument("--install", action="append", default=[])
    lc.add_argument("--out", required=True, help="JSON file (base_N.json or head_N.json)")
    lj = sub.add_parser("lossjudge")
    lj.add_argument("--seq", type=int, required=True)
    lj.add_argument("--batch", type=int, required=True)
    lj.add_argument("files", nargs="+")
    ga = sub.add_parser("gradaudit", help="gradient-gap diagnostic (reference, frozen routing, dtypes)")
    ga.add_argument("--seq", type=int, required=True)
    ga.add_argument("--batch", type=int, required=True)
    ga.add_argument("--out", required=True)
    ag = sub.add_parser("attngate", help="fp64 gate of the fused attention forward, real inputs")
    ag.add_argument("--seq", type=int, required=True)
    ag.add_argument("--batch", type=int, required=True)
    ag.add_argument("--out", required=True)
    pr = sub.add_parser("profile")
    pr.add_argument("--seq", type=int, required=True)
    pr.add_argument("--batch", type=int, required=True)
    pr.add_argument("--wait", type=int, default=4)
    pr.add_argument("--active", type=int, default=2)
    pr.add_argument("--nvtx", action="store_true")
    pr.add_argument("--units-json")
    pr.add_argument("--out", default="/vol/results")
    pr.add_argument("--install", action="append", default=[], help="candidates installed before step 1; no ink/ labels")
    a = p.parse_args()
    gpu = torch.cuda.get_device_name().replace(" ", "_") if torch.cuda.is_available() else "cpu"
    if a.cmd == "data":
        for s in a.seqs.split(","):
            print("[data]", ensure_data(int(s)), flush=True)
        return 0
    if a.cmd == "units":
        ensure_data(a.seq)
        out = Path(a.out) / gpu / "units"
        config, overrides = render(a.seq, 1, a.loop_steps, out / f"launch_{a.seq}")
        _install_hijack([UnitsBench(a, a.seq, out)])
        run_sft(config, overrides)
        return 0
    if a.cmd == "render":
        config, overrides = render(a.seq, a.batch, 25, Path("/vol/results/render_check"),
                                   {"enable_torch_profiler": True, "profiler_wait": 4})
        parsed = yaml.safe_load(config.read_text())
        assert parsed["max_length"] == a.seq and parsed["per_device_train_batch_size"] == a.batch, parsed
        assert os.path.isdir(parsed["dataset"]), parsed["dataset"]
        print(json.dumps({"config": str(config), "overrides": overrides, "dataset": parsed["dataset"],
                          "env": {k: os.environ.get(k) for k in ("PYTORCH_CUDA_ALLOC_CONF", "REF_OUT", "REF_CANON")}}))
        return 0
    if a.cmd == "capture":
        ensure_data(a.seq)
        out = Path("/vol/bundles") / a.name
        config, overrides = render(a.seq, 1, a.loop_steps, Path(a.out if hasattr(a, "out") else "/vol/results") / "capture_launch")
        _install_hijack([CaptureBundle(a, out)])
        run_sft(config, overrides)
        return 0
    if a.cmd == "losscheck":
        ensure_data(a.seq)
        out = Path(a.out)
        config, overrides = render(a.seq, a.batch, a.steps, out.parent / f"launch_{out.stem}")
        _install_hijack([LossRecorder(a.install, out)])
        run_sft(config, overrides)
        return 0
    if a.cmd == "lossjudge":
        print(json.dumps(judge_losses(a.seq, a.batch, a.files), indent=1, default=str))
        return 0
    if a.cmd == "gradaudit":
        ensure_data(a.seq)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        config, overrides = render(a.seq, 1, 2, out / "launch")
        _install_hijack([GradAudit(a, out)])
        run_sft(config, overrides)
        return 0
    if a.cmd == "attngate":
        ensure_data(a.seq)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        config, overrides = render(a.seq, 1, 2, out / "launch")
        _install_hijack([AttnGate(a, out)])
        run_sft(config, overrides)
        return 0
    if a.cmd == "profile":
        ensure_data(a.seq)
        point = f"{a.seq}x{a.batch}"
        out = Path(a.out) / gpu / "profile" / point
        extra = {"enable_torch_profiler": True, "profiler_output_dir": str(out / "halo_profiler"),
                 "profiler_wait": a.wait, "profiler_warmup": 1, "profiler_active": a.active}
        config, overrides = render(a.seq, a.batch, a.wait + 1 + a.active + 1, out / "launch", extra)
        _wrap_halo_profiler(out)
        _install_hijack([InstallAtBegin(a.install)] if a.install else [Annotate(a.nvtx)])
        run_sft(config, overrides)
        finish_profile(out, point, a.units_json)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
