"""Unit bench: captures the real inputs of each unit of the PRODUCTION model (modules patched by Halo,
EP layer, compiled FlexAttention, Liger CE as applied), counts the calls per real training step
(no-grad pass + recompute of the reentrant checkpoint), then times each unit in isolation (forward without grad,
forward with grad, backward) on its captured inputs.

There is no rewritten "eager" reference: the timed call is the production call (module, bound method of the
EP layer, or registered attention function), with the same gradient requirements as in training.
"""

from __future__ import annotations

import contextlib
import json
import math
import re
import statistics
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

# ----------------------------------------------------------------------------------------------------------------------
# Catalog: rule -> (unit name, kind). kind: "leaf" (summed), "composite" (contains leaves; used for the
# "glue" check = composite - sum of its leaves). A leaf called inside another leaf becomes
# "sub" (reported, never summed), decided dynamically by the call stack.
# ----------------------------------------------------------------------------------------------------------------------
LEAF, COMPOSITE = "leaf", "composite"

# Units expected on the production line (GPU, EP1 grouped GEMM). On CPU, the EP path takes the per-expert loop
# (grouped_mm requires SM90+): moe_experts_loop replaces the sort/ffn/unpermute trio.
EXPECTED_GPU_UNITS = (
    "embed", "rmsnorm_weighted", "rmsnorm_unweighted", "proj_lora_q", "proj_lora_k", "proj_lora_v", "proj_lora_rel",
    "proj_lora_o", "o_gate_proj", "sink_proj", "short_conv", "dyn_kv_conv", "l2clip_logscale", "attn_core_local",
    "attn_core_full", "attn_residual", "message_read", "message_gate", "moe_router", "moe_sort_permute",
    "moe_experts_swiglu", "moe_unpermute", "lm_head", "head_softcap", "loss_ce", "layer", "self_attn", "moe_layer",
)
EXPECTED_CPU_UNITS = tuple(
    u for u in EXPECTED_GPU_UNITS if u not in ("moe_sort_permute", "moe_experts_swiglu", "moe_unpermute")
) + ("moe_experts_loop",)

_PROJ = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "relative_position_bias": "rel", "o_proj": "o"}


def _role(name: str) -> str:
    name = re.sub(r"^(base_model\.model\.)+", "", name)
    return re.sub(r"layers\.\d+(\.|$)", r"layers.*\1", name)


def classify_module(name: str, module: nn.Module) -> tuple[str, str] | None:
    """(unit, kind) of a production module, or None."""
    cls = type(module).__name__
    role = _role(name)
    last = role.rsplit(".", 1)[-1]
    if cls.endswith("DecoderLayer"):
        return "layer", COMPOSITE
    if cls.endswith(("SlidingAttention", "FullAttention")):
        return "self_attn", COMPOSITE
    if hasattr(module, "_compute_experts") and hasattr(module, "dispatcher"):
        return "moe_layer", COMPOSITE
    if cls.endswith(("QueryProjection", "KeyValueProjection", "GatedOutputProjection", "RelativePositionBias")):
        return "proj_" + _PROJ.get(role.rsplit(".", 1)[-1], "x"), COMPOSITE
    if last == "linear" and "self_attn" in role:
        parent = role.rsplit(".", 2)[-2]
        if parent in _PROJ:
            return "proj_lora_" + _PROJ[parent], LEAF
    if role.endswith("o_proj.gate_proj"):
        return "o_gate_proj", LEAF
    if last == "sink_proj":
        return "sink_proj", LEAF
    if last == "lm_head":
        return "lm_head", LEAF
    if cls.endswith("NormedEmbedding"):
        return "embed", LEAF
    if cls.endswith("DynamicShortConvolution"):
        return "dyn_kv_conv", LEAF
    if cls.endswith("ShortConvolution"):
        return "short_conv", LEAF
    if cls.endswith(("L2Clip", "LogScale")):
        return "l2clip_logscale", LEAF
    if cls.endswith("UnweightedRMSNorm"):
        return "rmsnorm_unweighted", LEAF
    if "RMSNorm" in cls:
        return "rmsnorm_weighted", LEAF
    if cls.endswith("MessageAttentionResidual"):
        return "message_read", LEAF
    if cls.endswith("BlockAttentionResidual"):
        return "attn_residual", LEAF
    if cls.endswith("MessageGate"):
        return "message_gate", LEAF
    if cls.endswith("Softcap") and last == "logit_softcap":
        return "head_softcap", LEAF
    if cls.endswith("TopKRouter"):  # non-EP path only (the EP layer does not call the router module)
        return "router_module", LEAF
    return None


# EP layer methods wrapped on the instance (no module hook sees them).
EP_METHODS = {
    "_route_hidden_states": ("moe_router", LEAF),
    "_compute_experts": ("moe_expert_compute", COMPOSITE),
    "_sort_tokens_for_grouped_mm": ("moe_sort_permute", LEAF),
    "_grouped_expert_ffn": ("moe_experts_swiglu", LEAF),
    "_compute_experts_loop": ("moe_experts_loop", LEAF),
    "_glu_combine_packed": ("moe_swiglu_softcap", LEAF),
    "_glu_combine": ("moe_swiglu_softcap", LEAF),
}

# ----------------------------------------------------------------------------------------------------------------------
# Capture
# ----------------------------------------------------------------------------------------------------------------------
# Above this size a float tensor is not copied: its shape and moments are kept, and it is regenerated when timed.
CAPTURE_MAX_BYTES = 8 << 30
# Context attributes that Halo's patches set on a module for the duration of one layer call.
CONTEXT_ATTRS = ("document_positions", "emits_compact_logits")


@dataclass
class TensorSpec:
    shape: tuple
    dtype: torch.dtype
    requires_grad: bool
    data: torch.Tensor | None  # CPU copy, or None (synthesized)
    mean: float = 0.0
    std: float = 1.0
    is_param_view: bool = False
    expanded: bool = False  # zero-stride view (expand): data keeps the compact shape, re-expanded identically


def _spec(t: torch.Tensor) -> TensorSpec:
    rg = bool(t.requires_grad)
    if t.dim() and 0 in t.stride() and t.numel() > 1:
        # E.g. Halo's get_relative_distance returns a zero-stride expand where only the shape and stride matter:
        # copying it densely would change the path (the patch tests stride() == (0, 0)) and cost q_len² integers.
        index = tuple(slice(0, 1) if s == 0 else slice(None) for s in t.stride())
        compact = t.detach()[index].to("cpu", copy=True)
        return TensorSpec(tuple(t.shape), t.dtype, rg, compact, expanded=True)
    big = t.is_floating_point() and t.numel() * t.element_size() > CAPTURE_MAX_BYTES
    if big:
        f = t.detach().float()
        return TensorSpec(tuple(t.shape), t.dtype, rg, None, float(f.mean()), float(f.std()))
    return TensorSpec(tuple(t.shape), t.dtype, rg, t.detach().to("cpu", copy=True))


def _map(obj, fn):
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return type(obj)(*(_map(o, fn) for o in obj))
    if isinstance(obj, (list, tuple)):
        return type(obj)(_map(o, fn) for o in obj)
    if isinstance(obj, dict):
        return {k: _map(v, fn) for k, v in obj.items()}
    return obj


def _tensors(obj) -> Iterator[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for o in obj:
            yield from _tensors(o)
    elif isinstance(obj, dict):
        for o in obj.values():
            yield from _tensors(o)
    elif hasattr(obj, "to_tuple"):
        yield from _tensors(obj.to_tuple())


def signature(args, kwargs) -> str:
    parts = []
    for i, a in enumerate(args):
        if isinstance(a, torch.Tensor):
            parts.append(f"{i}:{tuple(a.shape)}:{str(a.dtype).replace('torch.', '')}")
        elif a is None:
            parts.append(f"{i}:None")
    for k in sorted(kwargs):
        v = kwargs[k]
        if isinstance(v, torch.Tensor):
            parts.append(f"{k}:{tuple(v.shape)}:{str(v.dtype).replace('torch.', '')}")
        elif v is None:
            parts.append(f"{k}:None")
    return "|".join(parts)


@dataclass
class Capture:
    args: Any
    kwargs: Any
    context: dict
    autocast: tuple | None
    grad_mode: bool
    point: str = ""


@dataclass
class Entry:
    key: str
    unit: str
    kind: str  # leaf | composite
    role: str
    layer_kind: str
    sig: str
    target: Any  # module, bound method or function
    target_type: str  # module | method | function
    calls_nograd: int = 0  # 1st pass under the reentrant checkpoint (no grad)
    calls_fwd_grad: int = 0  # forward with grad outside backward (units outside the checkpoint: head, loss, messages)
    calls_recompute: int = 0  # forward with grad replayed in backward (recompute of the reentrant checkpoint)
    nested_in_leaf: int = 0
    nested_in_same_unit: int = 0  # called within a call of the same unit (e.g. _glu_combine in _glu_combine_packed)
    inside_layer: bool = False
    capture: Capture | None = None
    timing: dict = field(default_factory=dict)
    # Production output of the captured call: UnitBench checks it reproduces it before any comparison.
    capture_out: Any = None

    @property
    def calls_grad(self) -> int:
        """Calls with grad = backwards of the unit per step."""
        return self.calls_fwd_grad + self.calls_recompute

    @property
    def nested(self) -> bool:
        return self.nested_in_leaf > 0 and self.nested_in_leaf >= self.calls_nograd + self.calls_grad

    @property
    def effective_kind(self) -> str:
        return "sub" if self.kind == LEAF and self.nested else self.kind


def _layer_kind(role: str, layer_classes: dict[str, str]) -> str:
    m = re.match(r"(.*layers\.\*)", role)
    return layer_classes.get(m.group(1), "") if m else ""


class Recorder:
    """Hooks and wrappers on the live model. Modes: count (count and capture), annotate (record_function for the
    profiler), off."""

    def __init__(self, model: nn.Module, *, capture: bool = True, point: str = ""):
        self.model = model
        self.capture = capture
        self.point = point
        self.annotate = False  # record_function "ink/<unit>/<fwd|recompute>" (adds no kernel)
        self.nvtx = False  # extra NVTX ranges, for Nsight Systems
        self.entries: dict[str, Entry] = {}
        self._stack: list[tuple[str, str, Any]] = []  # (unit, kind, record_function ctx)
        self._handles: list = []
        self._restores: list[Callable[[], None]] = []
        self.active = False
        self._layer_kind_by_module: dict[str, str] = {}
        self.module_names = {m: n for n, m in model.named_modules()}

    # -- installation ---------------------------------------------------------------------------------------------
    def install(self) -> Recorder:
        for name, module in self.model.named_modules():
            cls = type(module).__name__
            if cls.endswith("DecoderLayer"):
                # Inkling2LoopSlidingLoopDecoderLayer -> SlidingLoopDecoderLayer
                self._layer_kind_by_module[name] = cls[len("Inkling2Loop"):] if cls.startswith("Inkling2Loop") else cls
        for name, module in self.model.named_modules():
            c = classify_module(name, module)
            if c is not None:
                self._hook_module(name, module, *c)
            if hasattr(module, "_compute_experts") and hasattr(module, "dispatcher"):
                for meth, (unit, kind) in EP_METHODS.items():
                    if hasattr(module, meth):
                        self._wrap_method(name, module, meth, unit, kind)
        self._wrap_unpermute()
        self._wrap_attention()
        self._wrap_loss()
        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        for restore in reversed(self._restores):
            restore()
        self._handles, self._restores = [], []

    def _layer_kind_of(self, name: str) -> str:
        m = re.match(r"(.*layers\.\d+)", name)
        if not m:
            return ""
        return self._layer_kind_by_module.get(m.group(1), "")

    # -- counting / capture ----------------------------------------------------------------------------------------
    def _enter(self, unit, kind, role, layer_kind, target, target_type, args, kwargs, module=None):
        if not self.active:
            return None
        grad = torch.is_grad_enabled()
        # A checkpointed layer: its outer hook sees one call (with grad), while the reentrant checkpoint
        # runs inside it a no-grad forward, then a recompute in backward.
        checkpointed = (
            module is not None and grad and getattr(module, "gradient_checkpointing", False) and module.training
        )
        sig = signature(args, kwargs)
        key = f"{unit}|{role}|{layer_kind}|{sig}"
        e = self.entries.get(key)
        if e is None:
            e = self.entries[key] = Entry(key, unit, kind, role, layer_kind, sig, target, target_type)
            e.inside_layer = "layers.*" in role
        # In the autograd engine (backward running): this is the recompute of the reentrant checkpoint.
        recompute = grad and torch._C._current_graph_task_id() != -1
        if checkpointed:
            e.calls_nograd += 1
            e.calls_recompute += 1
        elif recompute:
            e.calls_recompute += 1
        elif grad:
            e.calls_fwd_grad += 1
        else:
            e.calls_nograd += 1
        if any(k == LEAF for _, k, _ in self._stack):
            e.nested_in_leaf += 1
        if any(u == unit for u, _, _ in self._stack):
            e.nested_in_same_unit += 1
        if self.capture and (e.capture is None or (grad and not e.capture.grad_mode)):
            ctx = {}
            if module is not None:
                # Attributes the layer sets for the call's duration, on the module AND its submodules (e.g. the
                # document positions on k_proj.sconv when the unit is self_attn or k_proj).
                for path, sub in module.named_modules():
                    for attr in CONTEXT_ATTRS:
                        if attr in vars(sub):
                            v = getattr(sub, attr)
                            ctx[(path, attr)] = _spec(v) if isinstance(v, torch.Tensor) else v
            ac = None
            if torch.is_autocast_enabled("cuda"):
                ac = ("cuda", torch.get_autocast_dtype("cuda"))
            e.capture = Capture(_map(args, _spec), _map(kwargs, _spec), ctx, ac, grad, self.point)
            # Several layers share a key (same role, type, signature): the called object follows the captured
            # inputs, otherwise the inputs of layer N would be replayed on the weights of layer 0.
            e.target, e.target_type = target, target_type
            took = True
        else:
            took = False
        rf = None
        label = f"ink/{unit}/{'recompute' if recompute else 'fwd'}"
        if self.annotate:
            rf = torch.autograd.profiler.record_function(label)
            rf.__enter__()
        if self.nvtx and torch.cuda.is_available():
            torch.cuda.nvtx.range_push(label)
        self._stack.append((unit, kind, rf))
        return e if took else True

    def _exit(self, token, out=None) -> None:
        if token is None or not self._stack:
            return
        if isinstance(token, Entry) and out is not None:
            token.capture_out = [_spec(t) for t in _tensors(out) if t.is_floating_point()]
        _, _, rf = self._stack.pop()
        if rf is not None:
            rf.__exit__(None, None, None)
        if self.nvtx and torch.cuda.is_available():
            torch.cuda.nvtx.range_pop()

    def _hook_module(self, name, module, unit, kind):
        role = _role(name)
        lk = self._layer_kind_of(name)
        state: list = []

        def pre(mod, args, kwargs):
            state.append(self._enter(unit, kind, role, lk, mod, "module", args, kwargs, module=mod))

        def post(mod, args, kwargs, out):
            self._exit(state.pop() if state else None, out)

        self._handles.append(module.register_forward_pre_hook(pre, with_kwargs=True))
        self._handles.append(module.register_forward_hook(post, with_kwargs=True, always_call=True))

    def _wrap_method(self, name, module, meth, unit, kind):
        original = getattr(module, meth)  # bound method
        role, lk = _role(name), self._layer_kind_of(name)
        rec = self

        def wrapped(*args, **kwargs):
            token = rec._enter(unit, kind, role, lk, original, "method", args, kwargs)
            out = None
            try:
                out = original(*args, **kwargs)
                return out
            finally:
                rec._exit(token, out)

        setattr(module, meth, wrapped)
        self._restores.append(lambda: delattr(module, meth) if meth in module.__dict__ else None)

    def _wrap_unpermute(self):
        try:
            import halo.distributed.expert_parallel.moe_layer.compute as compute
        except Exception:  # noqa: BLE001
            return
        original = compute.MoEWeightedUnpermute
        rec = self

        class _Proxy:
            @staticmethod
            def apply(*args):
                token = rec._enter("moe_unpermute", LEAF, "layers.*.mlp", "", original.apply, "function", args, {})
                out = None
                try:
                    out = original.apply(*args)
                    return out
                finally:
                    rec._exit(token, out)

        compute.MoEWeightedUnpermute = _Proxy
        self._restores.append(lambda: setattr(compute, "MoEWeightedUnpermute", original))

    def _wrap_attention(self):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        import transformers.models.inkling2_loop.modeling_inkling2_loop as loop

        rec = self

        def make(fn):
            def wrapped(module, *args, **kwargs):
                local = getattr(module, "sliding_window", None) is not None
                unit = "attn_core_local" if local else "attn_core_full"
                name = rec.module_names.get(module, "")
                token = rec._enter(unit, LEAF, _role(name) + ".core", rec._layer_kind_of(name), fn, "function",
                                   (module, *args), kwargs)
                out = None
                try:
                    out = fn(module, *args, **kwargs)
                    return out
                finally:
                    rec._exit(token, out)

            return wrapped

        mapping = ALL_ATTENTION_FUNCTIONS._global_mapping
        for impl in ("inkling2_relative_flex",):
            if impl in mapping:
                original = mapping[impl]
                mapping[impl] = make(original)
                self._restores.append(lambda impl=impl, original=original: mapping.__setitem__(impl, original))
        original_eager = loop.eager_attention_forward
        loop.eager_attention_forward = make(original_eager)
        self._restores.append(lambda: setattr(loop, "eager_attention_forward", original_eager))

    def _wrap_loss(self):
        """The model loss (CE; Liger as applied by Halo via loss_utils): wrapped on the instance by the
        PreTrainedModel.loss_function setter, otherwise in LOSS_MAPPING."""
        from halo.models.introspection.unwrapping import base_transformers_model

        base = base_transformers_model(self.model)
        original = base.loss_function
        rec = self

        def wrapped(*args, **kwargs):
            token = rec._enter("loss_ce", LEAF, "loss_function", "", original, "function", args, kwargs)
            out = None
            try:
                out = original(*args, **kwargs)
                return out
            finally:
                rec._exit(token, out)

        try:
            base.loss_function = wrapped
            self._restores.append(lambda: base.__dict__.pop("_loss_function", None))
        except AttributeError:
            from transformers.loss.loss_utils import LOSS_MAPPING

            key = next(k for k, v in LOSS_MAPPING.items() if v is original)
            LOSS_MAPPING[key] = wrapped
            self._restores.append(lambda: LOSS_MAPPING.__setitem__(key, original))

    @contextlib.contextmanager
    def recording(self):
        self.active, self._stack = True, []
        try:
            yield self
        finally:
            self.active = False


# ----------------------------------------------------------------------------------------------------------------------
# Timing
# ----------------------------------------------------------------------------------------------------------------------
def _materialize(spec_tree, device, generator):
    def build(s):
        if not isinstance(s, TensorSpec):
            return s
        if s.data is not None and s.expanded:
            return s.data.to(device).expand(s.shape)
        if s.data is not None:
            t = s.data.to(device, copy=True)
        else:
            t = torch.randn(s.shape, generator=generator, device="cpu").to(device=device, dtype=s.dtype) * s.std + s.mean
        if s.requires_grad and t.is_floating_point():
            t.requires_grad_(True)
        return t

    def walk(o):
        if isinstance(o, TensorSpec):
            return build(o)
        if isinstance(o, tuple) and hasattr(o, "_fields"):
            return type(o)(*(walk(x) for x in o))
        if isinstance(o, (list, tuple)):
            return type(o)(walk(x) for x in o)
        if isinstance(o, dict):
            return {k: walk(v) for k, v in o.items()}
        return o

    return walk(spec_tree)


class _Clock:
    def __init__(self, device):
        self.cuda = device.type == "cuda"

    def mark(self):
        if self.cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            return e
        return time.perf_counter()

    def elapsed_ms(self, a, b) -> float:
        if self.cuda:
            b.synchronize()
            return a.elapsed_time(b)
        return (b - a) * 1e3

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize()


def _call(entry: Entry, args, kwargs):
    if entry.target_type == "module":
        return entry.target(*args, **kwargs)
    return entry.target(*args, **kwargs)


@contextlib.contextmanager
def _unit_context(entry: Entry, device):
    """Context of an isolated call: attributes set by the layer, original autocast, checkpointing turned off on a layer
    (the timed call is then the single pass; the reentrant cost comes from the nograd/grad counts)."""
    module = entry.target if entry.target_type == "module" else None
    saved = {}
    g = torch.Generator().manual_seed(0)
    if module is not None and entry.capture is not None:
        for key, v in entry.capture.context.items():
            path, attr = key if isinstance(key, tuple) else ("", key)
            sub = module.get_submodule(path) if path else module
            saved[(sub, attr)] = getattr(sub, attr, None)
            setattr(sub, attr, _materialize(v, device, g) if isinstance(v, TensorSpec) else v)
    gc_saved = None
    if module is not None and hasattr(module, "gradient_checkpointing"):
        gc_saved = module.gradient_checkpointing
        module.gradient_checkpointing = False
    ac = entry.capture.autocast if entry.capture else None
    cm = torch.autocast(ac[0], dtype=ac[1]) if ac else contextlib.nullcontext()
    try:
        with cm:
            yield
    finally:
        for (sub, attr), v in saved.items():
            setattr(sub, attr, v)
        if gc_saved is not None:
            module.gradient_checkpointing = gc_saved


def _params(entry: Entry) -> list[torch.nn.Parameter]:
    owner = entry.target if entry.target_type == "module" else getattr(entry.target, "__self__", None)
    if isinstance(owner, nn.Module):
        return [p for p in owner.parameters() if p.requires_grad]
    if entry.target_type == "function" and entry.capture is not None:
        mod = entry.capture.args[0] if entry.capture.args and isinstance(entry.capture.args[0], nn.Module) else None
        if mod is not None:
            return [p for p in mod.parameters() if p.requires_grad]
    return []


def _grad_outputs(out):
    outs = [t for t in _tensors(out) if t.requires_grad and t.is_floating_point()]
    return outs


def _labelled(label: str, enabled: bool, nvtx: bool):
    stack = contextlib.ExitStack()
    if enabled:
        stack.enter_context(torch.autograd.profiler.record_function(label))
    if nvtx and torch.cuda.is_available():
        stack.enter_context(torch.cuda.nvtx.range(label))
    return stack


def time_entry(entry: Entry, device: torch.device, *, warmup: int = 3, reps: int = 10, labels: bool = True,
               nvtx: bool = False) -> dict:
    """Per call, in median ms: forward without grad (1st pass under checkpoint), forward with grad (= recompute or
    forward outside checkpoint), backward (same requires_grad pattern as in training: frozen base -> dgrad only, LoRA
    A/B -> wgrad), and the extra peak memory of fwd+bwd (CUDA). Each call carries a record_function label
    "ink/<unit>/<fwd|fwd_grad|bwd>" (and NVTX optionally) for isolated-unit traces."""
    if entry.capture is None:
        return {"error": "no capture"}
    clock = _Clock(device)
    g = torch.Generator().manual_seed(1234)
    args = _materialize(entry.capture.args, device, g)
    kwargs = _materialize(entry.capture.kwargs, device, g)
    params = _params(entry)
    leaves_in = [t for t in _tensors((args, kwargs)) if t.requires_grad]
    result: dict = {
        "synthesized_inputs": any(s.data is None for s in _tensors_spec(entry.capture)),
        "trainable_params": sum(p.numel() for p in params),
        "inputs_requiring_grad": len(leaves_in),
    }
    unit = entry.unit

    def clear_grads():
        for t in leaves_in + params:
            t.grad = None

    with _unit_context(entry, device):
        if entry.calls_nograd:
            times, host = [], []
            with torch.no_grad():
                for i in range(warmup + reps):
                    a = clock.mark()
                    h0 = time.perf_counter()
                    with _labelled(f"ink/{unit}/fwd", labels, nvtx):
                        _call(entry, args, kwargs)
                    h1 = time.perf_counter()
                    b = clock.mark()
                    if i >= warmup:
                        times.append(clock.elapsed_ms(a, b))
                        host.append((h1 - h0) * 1e3)
            result["fwd_nograd_ms"] = statistics.median(times)
            result["host_nograd_ms"] = statistics.median(host)
        if entry.calls_grad:
            fwd, bwd, host = [], [], []
            grads = None
            for i in range(warmup + reps):
                a = clock.mark()
                h0 = time.perf_counter()
                with _labelled(f"ink/{unit}/fwd_grad", labels, nvtx):
                    out = _call(entry, args, kwargs)
                h1 = time.perf_counter()
                b = clock.mark()
                outs = _grad_outputs(out)
                if outs:
                    if grads is None:
                        grads = [torch.randn(o.shape, generator=g).to(o.device, o.dtype) for o in outs]
                    with _labelled(f"ink/{unit}/bwd", labels, nvtx):
                        torch.autograd.backward(outs, grads)
                c = clock.mark()
                if i >= warmup:
                    fwd.append(clock.elapsed_ms(a, b))
                    bwd.append(clock.elapsed_ms(b, c))
                    host.append((h1 - h0) * 1e3)
                del out, outs
                clear_grads()
            result["fwd_grad_ms"] = statistics.median(fwd)
            result["bwd_ms"] = statistics.median(bwd)
            result["host_grad_ms"] = statistics.median(host)
            result["has_backward"] = grads is not None
        if entry.calls_grad:
            result["saved_for_bwd_mib"] = saved_for_backward_bytes(entry, args, kwargs, params) / 2**20
            clear_grads()
        if device.type == "cuda":
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            if entry.calls_grad:
                out = _call(entry, args, kwargs)
                outs = _grad_outputs(out)
                if outs:
                    torch.autograd.backward(outs, [torch.ones_like(o) for o in outs])
                del out, outs
            else:
                with torch.no_grad():
                    _call(entry, args, kwargs)
            torch.cuda.synchronize()
            result["peak_extra_mib"] = (torch.cuda.max_memory_allocated() - base) / 2**20
            clear_grads()
    f0, fg, bw = result.get("fwd_nograd_ms", 0.0), result.get("fwd_grad_ms", 0.0), result.get("bwd_ms", 0.0)
    result["fwdbwd_ms"] = fg + bw if entry.calls_grad else None
    # Per-step totals: forward = 1st pass (nograd) + forwards with grad outside backward; recompute = forwards
    # replayed by the reentrant checkpoint; backward = one per call with grad.
    result["fwd_ms_per_step"] = entry.calls_nograd * f0 + entry.calls_fwd_grad * fg
    result["recompute_ms_per_step"] = entry.calls_recompute * fg
    result["bwd_ms_per_step"] = entry.calls_grad * bw
    result["ms_per_step"] = result["fwd_ms_per_step"] + result["recompute_ms_per_step"] + result["bwd_ms_per_step"]
    return result


def saved_for_backward_bytes(entry: Entry, args, kwargs, params) -> int:
    """Bytes of the tensors the autograd graph keeps for the backward of a call with grad (saved_tensors_hooks),
    unique storages, weights excluded: the activation memory the unit holds between its forward and its backward."""
    param_ptrs = {p.untyped_storage().data_ptr() for p in params}
    owner = entry.target if entry.target_type == "module" else getattr(entry.target, "__self__", None)
    if isinstance(owner, nn.Module):
        param_ptrs |= {p.untyped_storage().data_ptr() for p in owner.parameters()}
        param_ptrs |= {b.untyped_storage().data_ptr() for b in owner.buffers()}
    seen: dict[int, int] = {}

    def pack(t):
        try:
            storage = t.untyped_storage()
            ptr, size = storage.data_ptr(), storage.nbytes()
        except (RuntimeError, NotImplementedError):  # tensor without storage (wrapper, FakeTensor)
            return t
        if ptr not in param_ptrs:
            seen[ptr] = max(seen.get(ptr, 0), size)
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = _call(entry, args, kwargs)
    outs = _grad_outputs(out)
    if outs:
        torch.autograd.backward(outs, [torch.zeros_like(o) for o in outs])
    del out, outs
    return sum(seen.values())


def _tensors_spec(capture: Capture):
    def walk(o):
        if isinstance(o, TensorSpec):
            yield o
        elif isinstance(o, (list, tuple)):
            for x in o:
                yield from walk(x)
        elif isinstance(o, dict):
            for x in o.values():
                yield from walk(x)

    yield from walk((capture.args, capture.kwargs))


def time_all(recorder: Recorder, device, *, warmup=3, reps=10, only: set[str] | None = None, log=print,
             nvtx: bool = False) -> None:
    for e in recorder.entries.values():
        if only and e.unit not in only:
            continue
        try:
            e.timing = time_entry(e, device, warmup=warmup, reps=reps, nvtx=nvtx)
        except Exception as error:  # noqa: BLE001 - a unit that cannot be isolated is reported, not hidden
            e.timing = {"error": f"{type(error).__name__}: {error}"[:500]}
            log(f"[units] {e.unit} {e.role}: cannot be isolated outside its layer ({e.timing['error']}); "
                "its time stays in its layer's time (composite unit) and in the step profile")
        if device.type == "cuda":
            torch.cuda.empty_cache()


def profile_isolated(recorder: Recorder, device, out_dir: str, *, only: set[str] | None, warmup=3, reps=10,
                     nvtx=False) -> dict:
    """Timing of the units under torch.profiler: Chrome/Perfetto trace (trace.json), TensorBoard trace
    (tb/*.pt.trace.json) and key_averages tables grouped by input shape (top 30 kernels by self time)."""
    import os

    from torch.profiler import ProfilerActivity, profile, tensorboard_trace_handler

    os.makedirs(out_dir, exist_ok=True)
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    with profile(activities=activities, record_shapes=True, with_stack=False) as prof:
        time_all(recorder, device, warmup=warmup, reps=reps, only=only, nvtx=nvtx)
    return export_profile(prof, out_dir, device)


def export_profile(prof, out_dir: str, device) -> dict:
    import os

    os.makedirs(os.path.join(out_dir, "tb"), exist_ok=True)
    import shutil

    trace = os.path.join(out_dir, "trace.json")
    prof.export_chrome_trace(trace)  # only one export per session: the TensorBoard trace is a copy
    tb = os.path.join(out_dir, "tb", f"{os.path.basename(out_dir.rstrip('/')) or 'bench'}.pt.trace.json")
    shutil.copy(trace, tb)
    sort = "self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total"
    table = prof.key_averages(group_by_input_shape=True).table(sort_by=sort, row_limit=30)
    with open(os.path.join(out_dir, "key_averages_by_shape.txt"), "w") as f:
        f.write(table)
    return {"trace": trace, "tensorboard": tb, "key_averages": os.path.join(out_dir, "key_averages_by_shape.txt")}


# ----------------------------------------------------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------------------------------------------------
_SUM_FIELDS = ("fwd_ms_per_step", "recompute_ms_per_step", "bwd_ms_per_step", "ms_per_step")


def summarize(recorder: Recorder, measured_step_ms: float | None, meta: dict) -> dict:
    rows = []
    for e in recorder.entries.values():
        t = e.timing
        rows.append(
            {
                "unit": e.unit,
                "kind": e.effective_kind,
                "role": e.role,
                "layer_kind": e.layer_kind,
                "sig": e.sig,
                "calls_fwd_nograd": e.calls_nograd,
                "calls_fwd_grad": e.calls_fwd_grad,
                "calls_recompute": e.calls_recompute,
                "calls_bwd": e.calls_grad,
                "inside_layer": e.inside_layer,
                **{k: t.get(k) for k in ("fwd_nograd_ms", "fwd_grad_ms", "bwd_ms", "fwdbwd_ms", "host_nograd_ms",
                                          "host_grad_ms", "peak_extra_mib", "saved_for_bwd_mib", "synthesized_inputs", "error",
                                          "trainable_params", "inputs_requiring_grad", *_SUM_FIELDS)},
                "pct_of_step": (100 * t["ms_per_step"] / measured_step_ms)
                if measured_step_ms and t.get("ms_per_step") is not None
                else None,
            }
        )
    leaves = [r for r in rows if r["kind"] == LEAF and r["ms_per_step"] is not None]
    layers = [r for r in rows if r["unit"] == "layer" and r["ms_per_step"] is not None]
    leaf_in = sum(r["ms_per_step"] for r in leaves if r["inside_layer"])
    leaf_out = sum(r["ms_per_step"] for r in leaves if not r["inside_layer"])
    layer_sum = sum(r["ms_per_step"] for r in layers)
    by_unit: dict[str, dict] = {}
    for r in rows:
        u = by_unit.setdefault(r["unit"], {"unit": r["unit"], "kind": r["kind"], "calls_fwd": 0, "calls_recompute": 0,
                                           "calls_bwd": 0, "peak_extra_mib": None, "saved_for_bwd_mib": None,
                                           **dict.fromkeys(_SUM_FIELDS, 0.0)})
        u["calls_fwd"] += r["calls_fwd_nograd"] + r["calls_fwd_grad"]
        u["calls_recompute"] += r["calls_recompute"]
        u["calls_bwd"] += r["calls_bwd"]
        for k in _SUM_FIELDS:
            u[k] += r[k] or 0.0
        for k in ("peak_extra_mib", "saved_for_bwd_mib"):
            if r[k] is not None:
                u[k] = max(u[k] or 0.0, r[k])
    for u in by_unit.values():
        u["pct_of_step"] = 100 * u["ms_per_step"] / measured_step_ms if measured_step_ms else None
    estimated = (layer_sum + leaf_out) if layers else None
    return {
        "meta": meta,
        "measured_step_ms": measured_step_ms,
        "reconciliation": {
            "sum_leaf_ms": leaf_in + leaf_out,
            "sum_leaf_inside_layers_ms": leaf_in,
            "sum_leaf_outside_layers_ms": leaf_out,
            "sum_layer_composite_ms": layer_sum,
            "glue_inside_layers_ms": layer_sum - leaf_in if layers else None,
            "estimated_step_ms": estimated,
            "residual_vs_measured_ms": (measured_step_ms - estimated) if (estimated and measured_step_ms) else None,
            "note": "résidu = pas mesuré - (couches composites + feuilles hors couches) : optimiseur, chargeur, opérations "
            "hors unités (cat des états de bloc, additions résiduelles), surcoût hôte/lancement en contexte, effets de "
            "cache. profile_step.py le mesure (temps GPU des noyaux vs temps mur, attribution par label ink/*).",
        },
        "by_unit": sorted(by_unit.values(), key=lambda u: -u["ms_per_step"]),
        "rows": sorted(rows, key=lambda r: -(r["ms_per_step"] or 0.0)),
    }


def _fmt(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}" if not math.isnan(v) else "nan"
    return str(v)


def to_markdown(summary: dict) -> str:
    m = summary["meta"]
    lines = [
        f"# Où passe le temps — Inkling-2-Mini, point {m.get('point', '?')}",
        "",
        f"Appareil : {m.get('device')} ; pas mesuré (médiane) : {_fmt(summary['measured_step_ms'], 1)} ms. Comptes "
        "relevés sur un vrai pas (checkpoint réentrant : forward sans gradient, puis recompute dans le backward). "
        "Feuilles sommées ; composite = contrôle (couche, attention, MoE) ; sub = appelée dans une feuille.",
        "",
        "## Classement par unité",
        "",
        "| unité | genre | appels fwd | recompute | bwd | fwd ms/pas | recompute ms/pas | bwd ms/pas | total ms/pas | % du pas | pic MiB (max/appel) | gardé pour bwd MiB (max/appel) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for u in summary["by_unit"]:
        lines.append(
            f"| {u['unit']} | {u['kind']} | {u['calls_fwd']} | {u['calls_recompute']} | {u['calls_bwd']} | "
            f"{_fmt(u['fwd_ms_per_step'], 2)} | {_fmt(u['recompute_ms_per_step'], 2)} | {_fmt(u['bwd_ms_per_step'], 2)} | "
            f"{_fmt(u['ms_per_step'], 2)} | {_fmt(u['pct_of_step'], 1)} | {_fmt(u['peak_extra_mib'], 1)} | "
            f"{_fmt(u['saved_for_bwd_mib'], 1)} |"
        )
    r = summary["reconciliation"]
    lines += ["", "## Réconciliation", ""]
    for k, v in r.items():
        if k != "note":
            lines.append(f"- {k} : {_fmt(v, 2)}")
    lines += [f"- {r['note']}", "", "## Détail par rôle et signature (ms par appel)", "",
              "| unité | genre | rôle | couche | sig | fwd | recompute | bwd | fwd ms | fwd(grad) ms | bwd ms | fwd+bwd ms | hôte ms | total ms/pas | % | pic MiB | gardé bwd MiB | synth |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in summary["rows"]:
        sig = row["sig"] if len(row["sig"]) < 80 else row["sig"][:77] + "..."
        lines.append(
            "| " + " | ".join([
                row["unit"], row["kind"], row["role"], row["layer_kind"], sig.replace("|", " ; "),
                str(row["calls_fwd_nograd"] + row["calls_fwd_grad"]), str(row["calls_recompute"]),
                str(row["calls_bwd"]), _fmt(row["fwd_nograd_ms"]), _fmt(row["fwd_grad_ms"]), _fmt(row["bwd_ms"]),
                _fmt(row["fwdbwd_ms"]), _fmt(row["host_grad_ms"] or row["host_nograd_ms"]),
                _fmt(row["ms_per_step"], 2), _fmt(row["pct_of_step"], 1), _fmt(row["peak_extra_mib"], 1), _fmt(row["saved_for_bwd_mib"], 1),
                "oui" if row["synthesized_inputs"] else "", ]) + " |"
        )
        if row["error"]:
            lines.append(f"| ^ | erreur | {row['error'][:200].replace('|', '/')} |" + " |" * 15)
    return "\n".join(lines) + "\n"


def missing_units(recorder: Recorder, expected) -> list[str]:
    seen = {e.unit for e in recorder.entries.values() if e.calls_nograd + e.calls_grad > 0}
    return [u for u in expected if u not in seen]


def write_report(summary: dict, out_prefix: str) -> None:
    with open(out_prefix + ".json", "w") as f:
        json.dump(summary, f, indent=1, default=str)
    with open(out_prefix + ".md", "w") as f:
        f.write(to_markdown(summary))
