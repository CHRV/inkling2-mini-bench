"""Capture bundle: what the real production step gave each unit (inputs, context attributes, requires_grad pattern,
call counts per phase) and the production objects to call (modules of ONE layer of each type, bound methods of the EP
layer, attention and loss functions), serialized once to a Volume. UnitBench (modal_bench.py) reloads them on the GPU
without reloading the model's 49 GiB.

Fidelity: the classes patched by Halo are class attributes, so apply_inkling2_patches() is called again and, if
production had set it, the Liger routing of the CE, before deserializing. A bound method set on an instance (Liger binds
forward on the RMSNorm modules) does not survive pickle: it is removed before saving and rebound at load. ALL objects
are serialized in ONE torch.save, so that shared submodules (a layer and its MoE) are loaded only once."""

from __future__ import annotations

import json
import os
import time
import types
from dataclasses import dataclass

import torch
import torch.nn as nn

import units
from units import Capture, Entry

FORMAT = 1


@dataclass(frozen=True)
class ModuleRef:
    mid: int


def _owner_of(entry: Entry):
    if entry.target_type == "module":
        return entry.target, None
    owner = getattr(entry.target, "__self__", None)
    if isinstance(owner, nn.Module):
        return owner, entry.target.__name__
    return None, None


def _strip_instance_methods(root: nn.Module) -> list[tuple[str, str, object]]:
    """(submodule path, attribute, function) of each bound method set on an instance, removed."""
    found = []
    for path, mod in root.named_modules():
        for attr, value in list(vars(mod).items()):
            if isinstance(value, types.MethodType) and value.__self__ is mod:
                found.append((path, attr, value.__func__))
                del mod.__dict__[attr]
    return found


def _rebind(root: nn.Module, bound: list) -> None:
    for path, attr, func in bound:
        mod = root.get_submodule(path) if path else root
        setattr(mod, attr, types.MethodType(func, mod))


_HOOK_DICTS = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
_HOOK_FLAGS = ("_forward_hooks_with_kwargs", "_forward_hooks_always_called", "_forward_pre_hooks_with_kwargs")


def _strip_unpicklable_hooks(root: nn.Module) -> tuple[list, list]:
    """Removes the hooks that cannot be serialized (local functions), returns (to restore, description)."""
    import pickle

    removed, described = [], []
    for path, mod in root.named_modules():
        for name in _HOOK_DICTS:
            hooks = getattr(mod, name, None)
            if not hooks:
                continue
            for hid, fn in list(hooks.items()):
                try:
                    pickle.dumps(fn)
                except Exception:  # noqa: BLE001
                    flags = {f: getattr(mod, f).pop(hid) for f in _HOOK_FLAGS if hid in getattr(mod, f, {})}
                    removed.append((mod, name, hid, fn, flags))
                    described.append((path, name, getattr(fn, "__qualname__", repr(fn))))
                    del hooks[hid]
    return removed, described


def _restore_hooks(removed) -> None:
    for mod, name, hid, fn, flags in removed:
        getattr(mod, name)[hid] = fn
        for f, v in flags.items():
            getattr(mod, f)[hid] = v


def _strip_checkpoint_funcs(root: nn.Module) -> list[tuple[nn.Module, str, object]]:
    """Removes the instance `_gradient_checkpointing_func` (Halo sets a local closure there, scoped_checkpoint_func,
    which pickle refuses), returns (module, path, function) to restore after the save."""
    found = []
    for path, mod in root.named_modules():
        fn = mod.__dict__.get("_gradient_checkpointing_func")
        if fn is not None:
            found.append((mod, path, fn))
            del mod.__dict__["_gradient_checkpointing_func"]
    return found


def _reinstall_checkpoint_funcs(root: nn.Module, paths: list[str]) -> None:
    """The equivalent production function: torch's reentrant checkpoint, wrapped by Halo's recompute scope (what the
    row installs with use_reentrant=True)."""
    import functools

    from torch.utils.checkpoint import checkpoint

    from halo.models.gradient_checkpointing import scoped_checkpoint_func

    for path in paths:
        mod = root.get_submodule(path) if path else root
        mod._gradient_checkpointing_func = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=True))


def _inputs_require_grads(module, inputs, output):
    output.requires_grad_(True)


# Known hooks, reinstalled identically at load (module functions, serializable by reference).
_KNOWN_HOOKS = {"make_inputs_require_grads": ("_forward_hooks", _inputs_require_grads)}


def _reinstall_hooks(root: nn.Module, described: list) -> list:
    unknown = []
    for path, name, qualname in described:
        key = qualname.rsplit(".", 1)[-1]
        if key in _KNOWN_HOOKS and _KNOWN_HOOKS[key][0] == name == "_forward_hooks":
            (root.get_submodule(path) if path else root).register_forward_hook(_KNOWN_HOOKS[key][1])
        else:
            unknown.append((path, name, qualname))
    return unknown


def _replace_modules(obj, table: dict[int, nn.Module]):
    if isinstance(obj, nn.Module):
        table.setdefault(id(obj), obj)
        return ModuleRef(id(obj))
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return type(obj)(*(_replace_modules(o, table) for o in obj))
    if isinstance(obj, (list, tuple)):
        return type(obj)(_replace_modules(o, table) for o in obj)
    if isinstance(obj, dict):
        return {k: _replace_modules(v, table) for k, v in obj.items()}
    return obj


def _restore_modules(obj, table):
    if isinstance(obj, ModuleRef):
        return table[obj.mid]
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return type(obj)(*(_restore_modules(o, table) for o in obj))
    if isinstance(obj, (list, tuple)):
        return type(obj)(_restore_modules(o, table) for o in obj)
    if isinstance(obj, dict):
        return {k: _restore_modules(v, table) for k, v in obj.items()}
    return obj


def production_flags() -> dict:
    """Process settings that production set and that an isolated load must set again."""
    flags = {"float32_matmul_precision": torch.get_float32_matmul_precision()}
    try:
        from transformers.loss import loss_utils

        from halo.model_loading.liger.cross_entropy import _LOSS_UTILS_NN

        flags["liger_loss_utils"] = loss_utils.nn is _LOSS_UTILS_NN
    except Exception:  # noqa: BLE001
        flags["liger_loss_utils"] = False
    return flags


def apply_production_flags(flags: dict) -> None:
    from halo.models.families.inkling2 import apply_inkling2_patches

    apply_inkling2_patches()
    torch.set_float32_matmul_precision(flags.get("float32_matmul_precision", "highest"))
    if flags.get("liger_loss_utils"):
        from halo.model_loading.liger.cross_entropy import patch_loss_utils_cross_entropy

        patch_loss_utils_cross_entropy()


def save_bundle(sets: dict[str, list[Entry]], out_dir: str, meta: dict, model: nn.Module | None = None) -> dict:
    """sets: {point or shape name: Recorder entries, hooks already removed}."""
    os.makedirs(out_dir, exist_ok=True)
    table: dict[int, nn.Module] = {}
    records = {}
    for label, entries in sets.items():
        recs = []
        kept_composites = set()
        for e in entries:
            if e.capture is None:
                continue
            if e.kind == units.COMPOSITE:
                # One instance per layer type for the composites (layer, attention, MoE): their signature
                # varies with the number of blocks, and each kept layer would carry ~2 GB of experts.
                ck = (e.unit, e.layer_kind)
                if ck in kept_composites:
                    continue
                kept_composites.add(ck)
            owner, method = _owner_of(e)
            if owner is not None:
                table.setdefault(id(owner), owner)
                target = {"kind": "method" if method else "module", "ref": ModuleRef(id(owner)), "method": method}
            else:
                target = {"kind": "function", "fn": e.target}
            cap = e.capture
            recs.append({
                "key": e.key, "unit": e.unit, "kind": e.kind, "effective_kind": e.effective_kind, "role": e.role,
                "layer_kind": e.layer_kind, "sig": e.sig, "inside_layer": e.inside_layer,
                "calls": [e.calls_nograd, e.calls_fwd_grad, e.calls_recompute], "nested_in_leaf": e.nested_in_leaf,
                "nested_in_same_unit": e.nested_in_same_unit,
                "target": target,
                "capture": {"args": _replace_modules(cap.args, table), "kwargs": _replace_modules(cap.kwargs, table),
                            "context": cap.context, "autocast": cap.autocast, "grad_mode": cap.grad_mode},
                "capture_out": e.capture_out,
            })
        records[label] = recs
    bound = {mid: _strip_instance_methods(mod) for mid, mod in table.items()}
    stripped = {mid: _strip_unpicklable_hooks(mod) for mid, mod in table.items()}
    hooks = {mid: s[1] for mid, s in stripped.items()}
    ckpt = {mid: _strip_checkpoint_funcs(mod) for mid, mod in table.items()}
    ckpt_paths = {mid: [path for _, path, _ in found] for mid, found in ckpt.items()}
    try:
        # A single torch.save: pickle's memoization shares the common submodules (layer and its MoE).
        torch.save({"modules": table, "bound": bound, "hooks": hooks, "checkpoint_funcs": ckpt_paths},
                   os.path.join(out_dir, "modules.pt"))
    finally:
        for mid, mod in table.items():
            for sub, _, fn in ckpt[mid]:
                sub._gradient_checkpointing_func = fn
            _restore_hooks(stripped[mid][0])
            _rebind(mod, bound[mid])
    torch.save({"format": FORMAT, "records": records}, os.path.join(out_dir, "captures.pt"))
    unique = {id(p): p for m in table.values() for p in m.parameters()}
    info = {
        **meta,
        "format": FORMAT,
        "flags": production_flags(),
        "points": {k: len(v) for k, v in records.items()},
        "unique_modules": len(table),
        "hooks_dropped_then_reinstalled": {str(k): v for k, v in hooks.items() if v},
        "saved_params": sum(p.numel() for p in unique.values()),
        "model_params": sum(p.numel() for p in model.parameters()) if model is not None else None,
        "modules_bytes": os.path.getsize(os.path.join(out_dir, "modules.pt")),
        "captures_bytes": os.path.getsize(os.path.join(out_dir, "captures.pt")),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(out_dir, "bundle.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info


class Bundle:
    """Reloaded bundle: sets {point: [Entry]} whose targets are the production objects on the given device."""

    def __init__(self, path: str, device: torch.device):
        self.path, self.device = path, device
        self.info = json.load(open(os.path.join(path, "bundle.json")))
        apply_production_flags(self.info.get("flags", {}))
        blob = torch.load(os.path.join(path, "modules.pt"), map_location="cpu", weights_only=False)
        self.modules = {}
        self.unknown_hooks = {}
        for mid, mod in blob["modules"].items():
            _rebind(mod, blob["bound"][mid])
            unknown = _reinstall_hooks(mod, blob.get("hooks", {}).get(mid, []))
            _reinstall_checkpoint_funcs(mod, blob.get("checkpoint_funcs", {}).get(mid, []))
            if unknown:  # a production hook not reinstalled: reported, never silently ignored
                self.unknown_hooks[mid] = unknown
            self.modules[mid] = mod.to(device)
        self.info["unknown_hooks_not_reinstalled"] = {str(k): v for k, v in self.unknown_hooks.items()}
        caps = torch.load(os.path.join(path, "captures.pt"), map_location="cpu", weights_only=False)
        self.sets: dict[str, list[Entry]] = {}
        for label, recs in caps["records"].items():
            entries = []
            for r in recs:
                t = r["target"]
                if t["kind"] == "module":
                    target, ttype = self.modules[t["ref"].mid], "module"
                elif t["kind"] == "method":
                    target, ttype = getattr(self.modules[t["ref"].mid], t["method"]), "method"
                else:
                    target, ttype = t["fn"], "function"
                c = r["capture"]
                cap = Capture(_restore_modules(c["args"], self.modules), _restore_modules(c["kwargs"], self.modules),
                              c["context"], c["autocast"], c["grad_mode"], label)
                e = Entry(r["key"], r["unit"], r["kind"], r["role"], r["layer_kind"], r["sig"], target, ttype,
                          calls_nograd=r["calls"][0], calls_fwd_grad=r["calls"][1], calls_recompute=r["calls"][2],
                          nested_in_leaf=r["nested_in_leaf"],
                          nested_in_same_unit=r.get("nested_in_same_unit", 0), inside_layer=r["inside_layer"], capture=cap)
                e.capture_out = r.get("capture_out")
                entries.append(e)
            self.sets[label] = entries

    def units(self) -> list[str]:
        return sorted({e.unit for es in self.sets.values() for e in es})

    def capture_sets(self, points=None):
        import candidates as cand

        labels = points or list(self.sets)
        unknown = [p for p in labels if p not in self.sets]
        if unknown:
            raise KeyError(f"points missing from the bundle: {unknown} (present: {sorted(self.sets)})")
        batch_max = set(self.info.get("batch_max_points", []))
        return [cand.CaptureSet(lab, self.sets[lab], batch_max=lab in batch_max) for lab in labels]

    def parity(self, e: Entry, rtol: float = 1e-3) -> dict:
        """Replays the captured call on the reloaded object and compares with the output production returned during the
        real step: proves that the bench's base IS production (patched class, Liger, context, dtypes)."""
        if not e.capture_out or any(s.data is None for s in e.capture_out) or any(
            s.data is None for s in units._tensors_spec(e.capture)
        ):
            return {"ok": None, "why": "entrées ou sortie synthétisées : non vérifiable"}
        g = torch.Generator().manual_seed(0)
        args = units._materialize(e.capture.args, self.device, g)
        kwargs = units._materialize(e.capture.kwargs, self.device, g)
        with units._unit_context(e, self.device), torch.set_grad_enabled(e.capture.grad_mode):
            out = units._call(e, args, kwargs)
        got = [t.detach().float().cpu() for t in units._tensors(out) if t.is_floating_point()]
        want = [s.data.float() for s in e.capture_out]
        if len(got) != len(want) or any(a.shape != b.shape for a, b in zip(got, want, strict=False)):
            return {"ok": False, "why": f"formes {[tuple(t.shape) for t in got]} vs {[tuple(t.shape) for t in want]}"}
        worst = 0.0
        for a, b in zip(got, want, strict=True):
            scale = float(b.abs().max()) if b.numel() else 0.0
            d = float((a - b).abs().max()) if b.numel() else 0.0
            worst = max(worst, d / scale if scale else d)
        return {"ok": worst <= rtol, "max_rel": worst}

    def warm(self) -> dict:
        """Parity with production, then one fwd+bwd of each entry: compiles Flex/Triton and fills the caches
        before any measurement. An entry whose parity fails is marked; compare refuses it."""
        t0 = time.perf_counter()
        errors, mismatches = {}, {}
        for label, es in self.sets.items():
            for e in es:
                try:
                    e.parity = self.parity(e)
                    if e.parity["ok"] is False:
                        mismatches[f"{label}|{e.key}"] = e.parity
                    units.time_entry(e, self.device, warmup=1, reps=1, labels=False)
                except Exception as error:  # noqa: BLE001
                    errors[e.key] = f"{type(error).__name__}: {error}"[:300]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        checked = sum(1 for es in self.sets.values() for e in es if getattr(e, "parity", {}).get("ok") is not None)
        return {"warm_s": time.perf_counter() - t0, "errors": errors, "parity_checked": checked,
                "parity_mismatches": mismatches}


def exec_candidate(source: str, name: str = "candidate") -> dict:
    """Runs the source of a candidate (a string sent by the client, never built into the image or the class) and returns
    its namespace. Protocol: the source defines candidate(base), which returns a callable with the same signature as the
    production call (module, bound method or function); optionally UNIT (unit name), RTOL (declared relative tolerance),
    ROLE and LAYER_KIND (filters)."""
    import sys

    # A real module registered in sys.modules: torch.compile (Dynamo) re-imports the module of a compiled function.
    module = types.ModuleType(f"bench_candidate_{name}")
    sys.modules[module.__name__] = module
    ns = module.__dict__
    exec(compile(source, f"<candidate {name}>", "exec"), ns)  # noqa: S102 - code supplied by the user
    if "candidate" not in ns:
        raise ValueError("the candidate source must define candidate(base)")
    return ns
