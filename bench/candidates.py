"""Gate of the candidate optimizations. A candidate is compared only to the PRODUCTION module of the row (the very
object the base step runs, captured by units.Recorder) on the same captured inputs: outputs, gradients of the inputs
and of the trainable parameters, time, peak memory. Off-point shapes are added (rows of fewer than 128 tokens, lengths
not multiples of 128/256, many small packed documents, batch > 1), captured by running the real model on these shapes.
A candidate whose peak exceeds the base's on a batch-max point is refused (at batch max, the base has no margin)."""
from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import torch
import torch.nn as nn

from units import Entry, Recorder, _grad_outputs, _materialize, _tensors, _unit_context, time_entry

# A candidate: factory(base_target) -> callable with the same signature as the production call.
CandidateFactory = Callable[[object], Callable]


@dataclass
class CaptureSet:
    label: str
    entries: list[Entry]
    batch_max: bool = False


@dataclass
class GateResult:
    unit: str
    rows: list[dict] = field(default_factory=list)
    verdict: str = "pass"
    reasons: list[str] = field(default_factory=list)


def select(entries: Sequence[Entry], unit: str, role: str | None = None, layer_kind: str | None = None) -> list[Entry]:
    # A "sub" entry (called inside another leaf of the same unit, e.g. _glu_combine inside
    # _glu_combine_packed) is not compared: the candidate replaces the outer call.
    out = [
        e for e in entries
        if e.unit == unit and e.capture is not None
        and not (e.nested_in_same_unit and e.nested_in_same_unit >= e.calls_nograd + e.calls_grad)
    ]
    if role:
        out = [e for e in out if role in e.role]
    if layer_kind:
        out = [e for e in out if e.layer_kind == layer_kind]
    return out


def _run(fn, entry: Entry, device, seed: int, grad: bool, grad_seed: int = 7):
    g = torch.Generator().manual_seed(seed)
    args = _materialize(entry.capture.args, device, g)
    kwargs = _materialize(entry.capture.kwargs, device, g)
    leaves = [t for t in _tensors((args, kwargs)) if t.requires_grad]
    with _unit_context(entry, device), torch.set_grad_enabled(grad):
        out = fn(*args, **kwargs)
        outs = _grad_outputs(out) if grad else []
        if outs:
            gg = torch.Generator().manual_seed(grad_seed)
            torch.autograd.backward(outs, [torch.randn(o.shape, generator=gg).to(o.device, o.dtype) for o in outs])
    outputs = [t.detach().float().cpu() for t in _tensors(out) if t.is_floating_point()]
    in_grads = [None if t.grad is None else t.grad.detach().float().cpu() for t in leaves]
    return outputs, in_grads


def _param_grads(module: nn.Module | None) -> dict[str, torch.Tensor]:
    if module is None:
        return {}
    return {n: p.grad.detach().float().cpu().clone() for n, p in module.named_parameters() if p.grad is not None}


def _zero(module: nn.Module | None):
    if module is not None:
        for p in module.parameters():
            p.grad = None


def _compare(a: list, b: list, what: str) -> dict:
    if len(a) != len(b):
        return {"what": what, "error": f"{len(a)} vs {len(b)} tenseurs"}
    max_abs, max_rel, bitwise = 0.0, 0.0, True
    for x, y in zip(a, b, strict=True):
        if x is None or y is None:
            if (x is None) != (y is None):
                return {"what": what, "error": "gradient présent d'un seul côté"}
            continue
        if x.shape != y.shape:
            return {"what": what, "error": f"forme {tuple(x.shape)} vs {tuple(y.shape)}"}
        bitwise &= bool(torch.equal(x, y))
        d = (x - y).abs()
        if d.numel():
            max_abs = max(max_abs, float(d.max()))
            scale = float(x.abs().max())
            max_rel = max(max_rel, float(d.max()) / scale if scale > 0 else (0.0 if float(d.max()) == 0 else math.inf))
    return {"what": what, "max_abs": max_abs, "max_rel": max_rel, "bitwise": bitwise}


def _owner(entry: Entry) -> nn.Module | None:
    if entry.target_type == "module":
        return entry.target
    owner = getattr(entry.target, "__self__", None)
    return owner if isinstance(owner, nn.Module) else None


def gate(
    unit: str,
    capture_sets: Sequence[CaptureSet],
    factory: CandidateFactory,
    device: torch.device,
    *,
    role: str | None = None,
    layer_kind: str | None = None,
    rtol: float = 1e-3,
    time_it: bool = True,
    warmup: int = 2,
    reps: int = 5,
    memory_slack_bytes: int = 0,
    base_cache: dict | None = None,
) -> GateResult:
    result = GateResult(unit)
    for cs in capture_sets:
        for entry in select(cs.entries, unit, role, layer_kind):
            base_fn = entry.target
            cand = factory(base_fn)
            base_mod = _owner(entry)
            cand_mod = cand if isinstance(cand, nn.Module) else None
            grad = entry.calls_grad > 0
            _zero(base_mod)
            _zero(cand_mod)
            b_out, b_in = _run(base_fn, entry, device, 11, grad)
            b_par = _param_grads(base_mod)
            _zero(base_mod)
            cand_entry = replace(entry, target=cand, target_type="module" if cand_mod is not None else "function")
            c_out, c_in = _run(cand, cand_entry, device, 11, grad)
            c_par = _param_grads(cand_mod) if cand_mod is not None else _param_grads(base_mod)
            _zero(base_mod)
            _zero(cand_mod)
            names = sorted(set(b_par) | set(c_par))
            row = {
                "capture": cs.label,
                "role": entry.role,
                "layer_kind": entry.layer_kind,
                "sig": entry.sig,
                "outputs": _compare(b_out, c_out, "outputs"),
                "input_grads": _compare(b_in, c_in, "input_grads"),
                "param_grads": _compare([b_par.get(n) for n in names], [c_par.get(n) for n in names], "param_grads"),
            }
            for part in ("outputs", "input_grads", "param_grads"):
                r = row[part]
                if "error" in r:
                    result.verdict = "fail"
                    result.reasons.append(f"{cs.label} {entry.role} {part}: {r['error']}")
                elif r["max_rel"] > rtol:
                    result.verdict = "fail"
                    result.reasons.append(f"{cs.label} {entry.role} {part}: max_rel {r['max_rel']:.3g} > {rtol}")
            if time_it:
                cache_key = (cs.label, entry.key, warmup, reps)
                if base_cache is not None and cache_key in base_cache:
                    base_t = base_cache[cache_key]
                else:
                    base_t = time_entry(entry, device, warmup=warmup, reps=reps)
                    if base_cache is not None:
                        base_cache[cache_key] = base_t
                cand_t = time_entry(cand_entry, device, warmup=warmup, reps=reps)
                row["base_timing"], row["candidate_timing"] = base_t, cand_t
                bp, cp = base_t.get("peak_extra_mib"), cand_t.get("peak_extra_mib")
                if cs.batch_max and bp is not None and cp is not None and (cp - bp) * 2**20 > memory_slack_bytes:
                    result.verdict = "refused"
                    result.reasons.append(
                        f"{cs.label} {entry.role}: pic {cp:.1f} MiB > base {bp:.1f} MiB sur un point batch-max"
                    )
                bs, cs_ = base_t.get("saved_for_bwd_mib"), cand_t.get("saved_for_bwd_mib")
                if cs.batch_max and bs is not None and cs_ is not None and cs_ > bs + memory_slack_bytes / 2**20:
                    result.verdict = "refused"
                    result.reasons.append(
                        f"{cs.label} {entry.role}: garde {cs_:.1f} MiB pour le backward > base {bs:.1f} MiB (batch-max)"
                    )
                if cs.batch_max and bp is None:
                    row["memory_note"] = "pic non mesurable hors CUDA"
            result.rows.append(row)
    if not result.rows:
        result.verdict = "fail"
        result.reasons.append(f"aucune capture de {unit} (role={role}, layer_kind={layer_kind})")
    return result


# ----------------------------------------------------------------------------------------------------------------------
# Off-point shapes: the real model runs on these shapes, the Recorder captures each unit's inputs.
# ----------------------------------------------------------------------------------------------------------------------
def default_fuzz_shapes(scale: int = 1) -> list[dict]:
    """scale=1 for the tiny CPU; scale=8 on GPU (lengths ~x8). Always: fewer than 128 tokens, not multiples of
    128/256, small packed documents on one row [1, N], and batch > 1 (rows [B, T], positions 0..T-1)."""
    # Short shapes stay short whatever the scale (Flex's padding path below 129 tokens).
    return [
        {"label": "b1_t37", "batch": 1, "docs": [37]},
        {"label": f"b1_t{129 * scale + 1}", "batch": 1, "docs": [129 * scale + 1]},
        {"label": f"b2_t{100 * scale}", "batch": 2, "docs": [100 * scale]},
        {"label": "b1_packed_tiny_docs", "batch": 1, "docs": [3, 1, 7, 50, 129, 2, 255, 5, 31]},
    ]


def synthetic_batch(shape: dict, vocab: int, device, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    docs = shape["docs"]
    n = sum(docs)
    # vocab = unpadded_vocab_size: Mini's logits have 200058 columns, not 201024.
    input_ids = torch.randint(0, vocab, (shape["batch"], n), generator=g)
    batch = {"input_ids": input_ids.to(device), "labels": input_ids.clone().to(device),
             "attention_mask": torch.ones_like(input_ids).to(device)}
    if len(docs) > 1:
        if shape["batch"] != 1:
            raise ValueError("packed documents: a single row [1, N] (the convolution patch refuses [B>1, N])")
        batch["position_ids"] = torch.cat([torch.arange(d) for d in docs]).unsqueeze(0).to(device)
    return batch


def capture_shapes(model, step: Callable[[dict], None], shapes: Sequence[dict], vocab: int, device) -> list[CaptureSet]:
    """One real fwd+bwd pass per shape, Recorder active; the gradients are zeroed afterwards."""
    sets = []
    for shape in shapes:
        rec = Recorder(model, capture=True, point=shape["label"]).install()
        try:
            with rec.recording():
                step(synthetic_batch(shape, vocab, device))
        finally:
            rec.remove()
            for p in model.parameters():
                p.grad = None
        sets.append(CaptureSet(shape["label"], list(rec.entries.values()), batch_max=False))
    return sets


def _phase(t: dict | None, key: str):
    v = (t or {}).get(key)
    return f"{v:.3f}" if isinstance(v, float) else "-"


def report(results: Sequence[GateResult]) -> str:
    """Table per capture: numerical gaps first (no gain is read off a failing candidate), then time per fwd call
    (without gradient), fwd with gradient (= recompute), bwd, and memory (peak, kept for the backward)."""
    lines = ["# Portail des candidates", ""]
    for r in results:
        lines.append(f"## {r.unit} : {r.verdict.upper()}")
        for reason in r.reasons:
            lines.append(f"- {reason}")
        lines += ["", "| capture | rôle | couche | sorties max_rel | grad entrées max_rel | grad params max_rel | bit à bit | "
                  "fwd ms base/cand | recompute ms base/cand | bwd ms base/cand | gain ms/pas | pic MiB base/cand | "
                  "gardé bwd MiB base/cand |", "|" + "---|" * 13]
        for row in r.rows:
            def m(part):
                p = row[part]
                return p.get("error") or f"{p['max_rel']:.2e}"

            b, k = row.get("base_timing"), row.get("candidate_timing")
            bit = all(row[p].get("bitwise", False) for p in ("outputs", "input_grads", "param_grads"))
            gain = (b or {}).get("ms_per_step"), (k or {}).get("ms_per_step")
            g = f"{gain[0] - gain[1]:.3f}" if r.verdict == "pass" and None not in gain else "—"
            lines.append(
                f"| {row['capture']} | {row['role']} | {row['layer_kind']} | {m('outputs')} | {m('input_grads')} | "
                f"{m('param_grads')} | {'oui' if bit else 'non'} | {_phase(b, 'fwd_nograd_ms')}/{_phase(k, 'fwd_nograd_ms')} | "
                f"{_phase(b, 'fwd_grad_ms')}/{_phase(k, 'fwd_grad_ms')} | {_phase(b, 'bwd_ms')}/{_phase(k, 'bwd_ms')} | {g} | "
                f"{_phase(b, 'peak_extra_mib')}/{_phase(k, 'peak_extra_mib')} | "
                f"{_phase(b, 'saved_for_bwd_mib')}/{_phase(k, 'saved_for_bwd_mib')} |"
            )
        lines.append("")
    return "\n".join(lines)


def compare_source(bundle, unit: str | None, source: str, points=None, *, rtol: float | None = None, warmup: int = 3,
                   reps: int = 20, base_cache: dict | None = None) -> dict:
    """The core of UnitBench.compare and of the CPU test: runs the source, passes the gate on the bundle's captures.
    Returns {verdict, reasons, table (markdown), rows, gain_ms_per_step (sum over the roles, if PASS)}."""
    from bundle import exec_candidate

    ns = exec_candidate(source)
    unit = unit or ns.get("UNIT")
    if not unit:
        raise ValueError("unit missing: pass --unit or define UNIT in the candidate")
    tol = rtol if rtol is not None else ns.get("RTOL", 1e-3)
    sets = bundle.capture_sets(points)
    bad = [f"{cs.label} {e.role}: {e.parity}" for cs in sets for e in select(cs.entries, unit)
           if getattr(e, "parity", {}).get("ok") is False]
    if bad:
        return {"unit": unit, "rtol": tol, "verdict": "base_mismatch", "gain_ms_per_step": None, "rows": [],
                "reasons": bad[:10], "table": "# base ≠ production : comparaison refusée\n\n" + "\n".join(bad[:20])}
    res = gate(unit, sets, ns["candidate"], bundle.device, role=ns.get("ROLE"), layer_kind=ns.get("LAYER_KIND"),
               rtol=tol, warmup=warmup, reps=reps, base_cache=base_cache)
    gain = None
    if res.verdict == "pass":
        gain = {}
        for row in res.rows:
            b, k = row["base_timing"].get("ms_per_step"), row["candidate_timing"].get("ms_per_step")
            if b is not None and k is not None:
                gain[row["capture"]] = gain.get(row["capture"], 0.0) + b - k
    return {"unit": unit, "rtol": tol, "verdict": res.verdict, "reasons": res.reasons, "table": report([res]),
            "rows": res.rows, "gain_ms_per_step": gain}


# ----------------------------------------------------------------------------------------------------------------------
# Example candidates (controls of the gate itself)
# ----------------------------------------------------------------------------------------------------------------------
def identity_copy(base):
    """Deep copy of the production module: must pass, bit for bit."""
    return copy.deepcopy(base)


def perturbed(base):
    """Production x (1 + 1e-2): must fail."""

    def fn(*args, **kwargs):
        out = base(*args, **kwargs)
        if isinstance(out, tuple):
            return tuple(o * 1.01 if isinstance(o, torch.Tensor) else o for o in out)
        return out * 1.01

    return fn


def memory_hog(base):
    """Same computation, plus a buffer kept until the backward: must be refused on a batch-max point (CUDA)."""

    def fn(*args, **kwargs):
        out = base(*args, **kwargs)
        first = next(t for t in _tensors(out) if t.is_floating_point())
        hog = torch.zeros(first.numel() * 4, device=first.device, dtype=torch.float32, requires_grad=True)
        if isinstance(out, tuple):
            return (out[0] + hog.sum() * 0, *out[1:])
        return out + hog.sum() * 0

    return fn
