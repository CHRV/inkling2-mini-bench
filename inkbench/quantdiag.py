"""Diagnostic of Halo's frozen expert banks (NVFP4, MXFP8) against the bf16 weights, on the MoE block of one layer
of Inkling-2-Mini: capture on the real line (kernels of 9de336a3 active), blocking parity, a fresh CUDA process per
arm (A_release, A_iso, B_livre, B_128diag) for time, memory and numerics, then the verdict at the step level.

  python -m inkbench.quantdiag provenance --out DIR --expected FILE.json
  python -m inkbench.quantdiag capture    --out DIR --seq 8192
  python -m inkbench.quantdiag parity     --out DIR
  python -m inkbench.quantdiag arm        --out DIR --fmt nvfp4 --arm B_livre
  python -m inkbench.quantdiag verdict    --out DIR

Each step writes its JSON into DIR; the Modal driver skips a step already written (resume after an interruption)."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

WORKSPACE = Path("/workspace")
ROW_CONFIG = "scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml"
# Witness layer of each format in the release (NVFP4 on 0-19, MXFP8 on 20-23), both outside the loop.
FORMAT_LAYERS = {"nvfp4": 0, "mxfp8": 20}
FORMATS = tuple(FORMAT_LAYERS)
ARMS = ("A_release", "A_iso", "B_livre", "B_128diag", "B_128cache", "B_fast", "B_fastcache", "A_tri", "B_fused")
# Diagnostic arms: measured and reported, never in the verdict. B_fast: dequantization in wide tiles
# (inkbench/dequant_fast.py, hardware e2m1 conversion on Blackwell), bit-for-bit identical to Halo.
DIAGNOSTIC_ARMS = ("B_128diag", "B_128cache", "B_fast", "B_fastcache")
# Triton grouped GEMM with dequantization in the loop (inkbench/fused_gemm.py): B_fused reads the banks
# compressed; A_tri runs the same kernel on decoded bf16 weights (GEMM-only witness). Weights bit-identical to Halo's,
# outputs differ from A_iso through the accumulation order: judged against the fp64 reference.
FUSED_ARMS = ("A_tri", "B_fused")
# MoE block calls per phase and per step (layers 6-17 looped three times) and layers of each format.
CALLS_PER_PHASE = {"nvfp4": 44, "mxfp8": 4}
LAYERS_PER_FORMAT = {"nvfp4": 20, "mxfp8": 4}
LAYER_CALLS_PER_STEP = sum(CALLS_PER_PHASE.values())
NUM_LAYERS = sum(LAYERS_PER_FORMAT.values())
CAPTURE_STEP = 2
CAPTURE_STEPS = 5
PROTOCOL = {
    "warmup": 3,
    "reps": 20,
    "ckpt_reps": 10,
    # Process order: reversed from one format to the next; A_release_bis gives the A/A control.
    "order": {
        "nvfp4": ["A_release", "A_iso", "B_livre", "B_128diag", "B_128cache", "B_fast", "B_fastcache", "A_release_bis"],
        "mxfp8": ["B_fastcache", "B_fast", "B_128cache", "B_128diag", "B_livre", "A_iso", "A_release", "A_release_bis"],
    },
    "spread": "p10-p90 du temps mur de l'appel sous checkpoint ; un seuil compris dans [écart - dispersion, "
              "écart + dispersion] rend le verdict non concluant",
    "tolerances": {
        "weights_max_ulp": {"mxfp8": 0, "nvfp4": 1},
        "eager_vs_triton_differing_words": 0,
        "same_bank_differing_words": 0,
        "release_rel_l2": 1e-2,
        "ref_rel_l2": 2e-2,
        "aa_rel": 0.03,
        "replay_rel_l2": 1e-3,
        "routing_match_min": 0.999,
    },
    "thresholds": {"time_frac": 0.03, "mem_gib": 1.0},
}
GIB = 2**30
# Where the line's image (bench/modal_bench.py) drops the patch it applies.
EMBEDDED_PATCH = "/opt/halo-private.patch"
PROTOCOL_SHA = hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------------------------------------------------
# release, banks, layers
# ----------------------------------------------------------------------------------------------------------------------
def release_dir() -> Path:
    import yaml
    from huggingface_hub import snapshot_download

    cfg = yaml.safe_load((WORKSPACE / ROW_CONFIG).read_text())
    return Path(snapshot_download(cfg["model_name_or_path"], revision=cfg["model_revision"], local_files_only=True))


_PACKED_KEY = re.compile(
    r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight(_scale|_amax|_outer_scale_denominator)?$"
)


def _weight_map(release: Path) -> dict[str, str]:
    index = release / "model.safetensors.index.json"
    if index.exists():
        return json.loads(index.read_text())["weight_map"]
    from safetensors import safe_open

    with safe_open(str(release / "model.safetensors"), framework="pt") as handle:
        return {key: "model.safetensors" for key in handle.keys()}  # noqa: SIM118


def read_packed(release: Path, layer: int, device="cpu") -> dict[tuple[str, str], torch.Tensor]:
    """The packed tensors of the layer's expert block, as the release stores them, then in the model's layout: the w13
    rows (data and block scales) go through the same operation as transformers' loading, Interleave(dim=1), which the
    parity against the from_pretrained weights validates."""
    from safetensors import safe_open
    from transformers.core_model_loading import Interleave

    found: dict[tuple[str, str], tuple[str, str]] = {}
    for key, shard in _weight_map(release).items():
        match = _PACKED_KEY.search(key)
        if match and int(match.group(1)) == layer:
            found[(match.group(2), match.group(3) or "")] = (key, shard)
    if ("w13", "") not in found or ("w2", "") not in found:
        raise ValueError(f"the release has no packed w13_weight/w2_weight at layer {layer}: {sorted(found)}")
    tensors = {}
    for (stem, suffix), (key, shard) in found.items():
        with safe_open(str(release / shard), framework="pt") as handle:
            tensors[(stem, suffix)] = handle.get_tensor(key)
    interleave = Interleave(dim=1)
    for suffix in ("", "_scale"):
        tensor = tensors[("w13", suffix)]
        tensors[("w13", suffix)] = interleave.convert({"t": tensor}, None, ["t"])["t"]
    return {k: v.to(device) for k, v in tensors.items()}


def packed_format(packed: dict) -> str:
    dtype = packed[("w13", "")].dtype
    if dtype == torch.uint8:
        return "nvfp4"
    if dtype == torch.float8_e4m3fn:
        return "mxfp8"
    raise ValueError(f"w13_weight stored as {dtype}, neither NVFP4 nor MXFP8")


def _slots():
    from halo.models.moe.family_specs import INKLING2_LOOP

    return INKLING2_LOOP.frozen_expert_slots


def _register_packed(experts: nn.Module, packed: dict) -> None:
    """The expert container as the frozen loader fills it: data, block scales and, in NVFP4, the amax and
    the denominator, under the family's slot names."""
    stems = {"gate_up_proj": "w13", "down_proj": "w2"}
    for slot in _slots():
        stem = stems[slot.weight]
        experts._parameters.pop(slot.weight, None)
        experts.register_buffer(slot.weight, packed[(stem, "")])
        experts.register_buffer(slot.scale, packed[(stem, "_scale")])
        if (stem, "_amax") in packed:
            experts.register_buffer(slot.global_scale, packed[(stem, "_amax")])
            experts.register_buffer(slot.global_denominator, packed[(stem, "_outer_scale_denominator")])


def banks_from_packed(packed: dict, fmt: str) -> dict:
    """Halo's banks (build_frozen_banks) on a container filled as the frozen loader does."""
    from halo.kernels.lowp.frozen_bank import build_frozen_banks

    holder = nn.Module()
    _register_packed(holder, packed)
    num_experts = packed[("w13", "")].shape[0]
    banks = build_frozen_banks(holder, _slots(), 0, num_experts, already_sharded=True)
    for name, bank in banks.items():
        if bank.quant_format != fmt:
            raise ValueError(f"{name}: bank {bank.quant_format}, expected {fmt}")
    return banks


def text_config(out: Path):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(out / "config")
    return config.get_text_config() if hasattr(config, "get_text_config") else config


def _ep_config(num_experts: int, device: torch.device):
    if str(WORKSPACE) not in sys.path:
        sys.path.insert(0, str(WORKSPACE))
    from tests.common.parallelism import single_process_ep_config

    return single_process_ep_config(num_experts, use_grouped_gemm=device.type == "cuda")


def _expert_keys(state: dict, num_experts: int) -> set[str]:
    return {k for k, v in state.items() if torch.is_tensor(v) and v.dim() == 3 and v.shape[0] == num_experts}


def build_layer(arm: str, cfg, state: dict, device: torch.device, packed: dict | None = None,
                requantize: bool = False) -> nn.Module:
    """The EP layer of one arm. A_release: the captured layer state (bf16 experts from from_pretrained). Arms B and
    A_iso: the release's native banks, never a requantization of the bf16 weights."""
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSparseMoeBlock

    from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer

    if requantize:
        raise ValueError("an arm B starts from the release's native banks; requantization is reserved for the "
                         "synthetic control")
    base = arm.removesuffix("_bis")
    if base not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    num_experts = cfg.n_routed_experts
    with torch.device("meta"):
        block = Inkling2LoopSparseMoeBlock(cfg)
    if base == "A_release":
        block.to_empty(device=device)
        layer = EPInkling2LoopMoELayer(block, _ep_config(num_experts, device))
        layer.load_state_dict(state, strict=True, assign=True)
    else:
        if packed is None:
            raise ValueError(f"{arm} requires the release's native banks")
        _register_packed(block.experts, {k: v.to(device) for k, v in packed.items()})
        block.gate.to_empty(device=device)
        layer = EPInkling2LoopMoELayer(block, _ep_config(num_experts, device))
        expert_keys = _expert_keys(state, num_experts)
        result = layer.load_state_dict({k: v for k, v in state.items() if k not in expert_keys}, strict=False,
                                       assign=True)
        if result.unexpected_keys or result.missing_keys:
            raise ValueError(f"{arm}: incomplete non-expert state: missing {result.missing_keys}, "
                             f"unexpected {result.unexpected_keys}")
        if not layer.has_frozen_banks:
            raise ValueError(f"{arm}: the layer did not build any frozen banks")
    for name, tensor in [*layer.named_parameters(), *layer.named_buffers()]:
        if tensor.is_meta:
            raise ValueError(f"{arm}: {name} stayed on meta")
    for parameter in layer.parameters():
        parameter.requires_grad_(False)
    layer.to(device)
    return layer


class CachedBank:
    """A_iso: the bank decoded once, outside the timed region; Halo's frozen GEMM rereads it on every call, so
    strides and autograd saved tensors are those of B."""

    def __init__(self, bank):
        self._bank = bank
        self.weight = bank.dequantize_linear()

    def __getattr__(self, name):
        return getattr(self._bank, name)

    def dequantize_linear(self, start: int = 0, end: int | None = None):
        return _timed_dequant("cached", self._bank, lambda: self.weight[start:end])


def dequantize_block(bank, start: int, end: int | None, block: int) -> torch.Tensor:
    """Halo's fused dequantization (same Triton kernels) with a 'block' column block instead of
    FUSED_DEQUANT_BLOCK."""
    from halo.kernels.lowp.dequant_triton import _mxfp8_bank_kernel, _nvfp4_bank_kernel

    end = bank.num_experts if end is None else end
    data, scales = bank.data[start:end].contiguous(), bank.scales[start:end].contiguous()
    experts, rows = data.shape[:2]
    k = bank.in_features
    if k % block:
        raise ValueError(f"K={k} is not a multiple of block {block}")
    out = torch.empty((experts, rows, k), dtype=torch.bfloat16, device=data.device)
    grid = (experts * rows, k // block)
    if bank.quant_format == "nvfp4":
        global_scale = bank.global_scale[start:end]
        groups = global_scale.shape[1] if global_scale.dim() == 2 else 1
        _nvfp4_bank_kernel[grid](data, scales, global_scale.float().contiguous(), out, rows // groups, K=k,
                                 BLOCK_K=block)
    else:
        _mxfp8_bank_kernel[grid](data, scales, out, K=k, BLOCK_K=block)
    return out


class Block128Bank:
    """B_128diag: the down_proj bank (K = 1152) dequantized by the fused kernel at block 128."""

    BLOCK = 128

    def __init__(self, bank):
        self._bank = bank

    def __getattr__(self, name):
        return getattr(self._bank, name)

    def dequantize_linear(self, start: int = 0, end: int | None = None):
        return _timed_dequant(f"fused{self.BLOCK}", self._bank,
                              lambda: dequantize_block(self._bank, start, end, self.BLOCK))


class CachingBank:
    """B_128cache: the bank decoded in the recomputation (gradient active) is kept until its backward, which rereads
    it and then frees it; the forward pass of the checkpoint without gradient decodes without keeping. Six decodes per
    call become four, and only one layer at a time holds its bf16 bank (a layer's recomputation just precedes its
    backward)."""

    def __init__(self, bank):
        self._bank = bank
        self.slot = None

    def __getattr__(self, name):
        return getattr(self._bank, name)

    def dequantize_linear(self, start: int = 0, end: int | None = None):
        if (start, end) != (0, None):
            return self._bank.dequantize_linear(start, end)
        # The recomputation of a reentrant checkpoint also runs in the backward graph, gradient active: only the state
        # of the slot tells the backward (slot full) from the recomputation (slot empty).
        in_backward = torch._C._current_graph_task_id() != -1
        if in_backward and self.slot is not None:
            weight, self.slot = self.slot, None
            return _timed_dequant("cached", self._bank, lambda: weight)
        if in_backward or torch.is_grad_enabled():
            self.slot = self._bank.dequantize_linear()
            return self.slot
        return self._bank.dequantize_linear()


class FastBank:
    """B_fast: both banks dequantized by the wide-tile kernel (inkbench/dequant_fast.py)."""

    def __init__(self, bank):
        self._bank = bank

    def __getattr__(self, name):
        return getattr(self._bank, name)

    def dequantize_linear(self, start: int = 0, end: int | None = None):
        from inkbench.dequant_fast import dequantize_fast

        return _timed_dequant("fast", self._bank, lambda: dequantize_fast(self._bank, start, end))


def hook_banks(layer: nn.Module, arm: str) -> dict:
    """Sets on the instance the bank each arm reads; returns the banks set (A_iso: their decoded weights)."""
    base = arm.removesuffix("_bis")
    if base in ("A_release", "B_livre"):
        return {}
    original = layer.build_frozen_bank
    if base in ("A_tri", "B_fused"):
        from inkbench.fused_gemm import fused_bank_mm

        if base == "A_tri":
            banks = {name: CachedBank(original(name)) for name in layer._frozen_formats}
            operand = {name: bank.weight for name, bank in banks.items()}
        else:
            banks = {name: original(name) for name in layer._frozen_formats}
            operand = banks
        layer._expert_base_proj = lambda x, name, offs, dtype: fused_bank_mm(x.to(dtype), operand[name], offs)
        layer.build_frozen_bank = lambda name: banks[name]
        return banks
    if base == "A_iso":
        banks = {name: CachedBank(original(name)) for name in layer._frozen_formats}
    elif base in ("B_fast", "B_fastcache"):
        banks = {name: FastBank(original(name)) for name in layer._frozen_formats}
        if base == "B_fastcache":
            banks = {name: CachingBank(bank) for name, bank in banks.items()}
    else:
        banks = {name: (Block128Bank(original(name)) if name == "down_proj" else original(name))
                 for name in layer._frozen_formats}
        if base == "B_128cache":
            banks = {name: CachingBank(bank) for name, bank in banks.items()}
    layer.build_frozen_bank = lambda name: banks[name]
    return banks


def install_kernels(layer: nn.Module, cfg) -> list:
    """The MoE block's production kernels (soft-capped SwiGLU, router logits) set by Halo's installer."""
    from halo.models.families.inkling2_mini_kernels import apply_inkling2_mini_kernels

    holder = nn.Module()
    holder.layer = layer
    holder.config = cfg
    undo = apply_inkling2_mini_kernels(holder)
    missing = [n for n in ("_glu_combine_packed", "_router_logits") if n not in layer.__dict__]
    if missing:
        raise RuntimeError(f"production kernels missing from the layer: {missing}")
    return undo


# ----------------------------------------------------------------------------------------------------------------------
# dequantization counters
# ----------------------------------------------------------------------------------------------------------------------
_EVENTS: list | None = None
_PATH: list | None = None
_TIMING: list | None = None


def _record(path: str, bank, start_event=None, end_event=None) -> None:
    if _EVENTS is not None:
        _EVENTS.append({"path": path, "format": bank.quant_format, "K": bank.in_features, "N": bank.out_features})
    if _TIMING is not None and start_event is not None:
        _TIMING.append((start_event, end_event))


def _timed_dequant(path: str, bank, fn):
    """Runs the dequantization; under 'timing', brackets it with CUDA events for the dequant / GEMM breakdown."""
    if _TIMING is None:
        out = fn()
        _record(path, bank)
        return out
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    out = fn()
    end.record()
    _record(path, bank, start, end)
    return out


def install_counters() -> None:
    """Wraps FrozenExpertBank.dequantize_linear and Halo's two paths (fused, eager): each call records
    the path actually taken."""
    from halo.kernels.lowp import frozen_bank

    if getattr(frozen_bank, "_quantdiag_counted", False):
        return
    fused, eager = frozen_bank.dequantize_bank_triton, frozen_bank.dequantize
    linear = frozen_bank.FrozenExpertBank.dequantize_linear

    def fused_counted(*args, **kwargs):
        if _PATH is not None:
            _PATH.append("fused256")
        return fused(*args, **kwargs)

    def eager_counted(*args, **kwargs):
        if _PATH is not None:
            _PATH.append("eager")
        return eager(*args, **kwargs)

    def linear_counted(self, start=0, end=None):
        global _PATH
        outer, _PATH = _PATH, []
        events = None
        if _TIMING is not None:
            events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            events[0].record()
        try:
            return linear(self, start, end)
        finally:
            if events is not None:
                events[1].record()
            paths, _PATH = set(_PATH), outer
            _record("+".join(sorted(paths)) or "none", self, *(events or (None, None)))

    frozen_bank.dequantize_bank_triton = fused_counted
    frozen_bank.dequantize = eager_counted
    frozen_bank.FrozenExpertBank.dequantize_linear = linear_counted
    frozen_bank._quantdiag_counted = True


class counting:
    def __enter__(self):
        global _EVENTS
        _EVENTS = []
        return _EVENTS

    def __exit__(self, *exc):
        global _EVENTS
        _EVENTS = None


class timing:
    def __enter__(self):
        global _TIMING
        _TIMING = []
        return _TIMING

    def __exit__(self, *exc):
        global _TIMING
        _TIMING = None


def _expected_events(arm: str, cfg_k: dict) -> dict[int, list[str]]:
    """For each K, the expected paths of a checkpointed call (forward without gradient, recomputation,
    backward), sorted."""
    base = arm.removesuffix("_bis")
    gate_up, down = cfg_k["gate_up_proj"], cfg_k["down_proj"]
    three = {"A_iso": ("cached", "cached"), "B_livre": ("fused256", "eager"), "B_128diag": ("fused256", "fused128")}
    if base in ("A_release", "A_tri", "B_fused"):
        return {}
    if base == "B_128cache":
        return {gate_up: sorted(["fused256", "fused256", "cached"]), down: sorted(["fused128", "fused128", "cached"])}
    if base == "B_fast":
        return {gate_up: ["fast"] * 3, down: ["fast"] * 3}
    if base == "B_fastcache":
        return {gate_up: sorted(["fast", "fast", "cached"]), down: sorted(["fast", "fast", "cached"])}
    g, d = three[base]
    return {gate_up: [g] * 3, down: [d] * 3}


def check_events(arm: str, events: list, cfg_k: dict) -> tuple[bool, str]:
    """Path attested on a real reentrant-checkpoint call (forward without gradient, recomputation, backward): for a
    bank arm, exactly one event per projection and per phase (3 per K), on the expected path, and no other K."""
    expected = _expected_events(arm, cfg_k)
    if not expected:
        return (not events, f"{len(events)} déquantifications")
    by_k: dict[int, list] = {}
    for event in events:
        by_k.setdefault(int(event["K"]), []).append(event["path"])
    unexpected = sorted(set(by_k) - set(expected))
    if unexpected:
        return False, f"K inattendus : {unexpected}"
    for k, paths_expected in expected.items():
        paths = sorted(by_k.get(k, []))
        if paths != paths_expected:
            return False, f"K={k}: {paths} au lieu de {paths_expected}"
    return True, "ok"


# ----------------------------------------------------------------------------------------------------------------------
# measurements
# ----------------------------------------------------------------------------------------------------------------------
def _first(out):
    return out[0] if isinstance(out, (tuple, list)) else out


def _pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))]


def _stats(values: list[float]) -> dict:
    return {"median": statistics.median(values), "p10": _pct(values, 0.1), "p90": _pct(values, 0.9),
            "n": len(values)}


def _timed(fn, reps: int) -> tuple[dict, dict]:
    gpu, wall = [], []
    for _ in range(reps):
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - t0) * 1e3)
        gpu.append(start.elapsed_time(end))
    return _stats(gpu), _stats(wall)


def checkpointed_call(layer, x, dy):
    """A layer call as the step makes it: reentrant checkpoint (forward without gradient, recomputation, backward)."""
    from torch.utils.checkpoint import checkpoint

    xg = x.detach().requires_grad_(True)
    out = _first(checkpoint(layer, xg, use_reentrant=True))
    out.backward(dy)
    return xg, out.detach()


def unique_bytes(tensors) -> int:
    seen, total = set(), 0
    for tensor in tensors:
        if tensor is None or not torch.is_tensor(tensor) or tensor.device.type == "meta":
            continue
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in seen:
            seen.add(storage.data_ptr())
            total += storage.nbytes()
    return total


def expert_tensors(layer: nn.Module, banks: dict, num_experts: int) -> list:
    """The expert tensors the layer keeps resident: bf16 parameters [E, ., .] (A_release), buffers of the
    frozen banks (B), decoded weights kept by A_iso."""
    tensors = [t for _, t in [*layer.named_parameters(), *layer.named_buffers()]
               if t.dim() == 3 and t.shape[0] == num_experts]
    tensors += [t for name, t in layer.named_buffers() if "_frozen_" in name]
    tensors += [b.weight for b in banks.values() if isinstance(b, CachedBank)]
    return tensors


def assert_no_bf16_experts(num_experts: int, min_numel: int) -> None:
    """In a B process, no bf16 expert tensor [E, ., .] lives on the GPU outside a GEMM."""
    gc.collect()
    for obj in gc.get_objects():
        try:
            is_expert = (torch.is_tensor(obj) and obj.is_cuda and obj.dtype == torch.bfloat16 and obj.dim() == 3
                         and obj.shape[0] == num_experts and obj.numel() >= min_numel)
        except (ReferenceError, RuntimeError):
            continue
        if is_expert:
            raise AssertionError(f"bf16 expert tensor {tuple(obj.shape)} resides in a B process")


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def differing_words(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum())


def max_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    """Maximum gap in bf16 ulp (words ordered as integers), zero for two identical words."""

    def ordered(t):
        i = t.contiguous().view(torch.int16).to(torch.int32)
        return torch.where(i < 0, -32768 - i, i)

    return int((ordered(a) - ordered(b)).abs().max()) if a.numel() else 0


def nonfinite(t: torch.Tensor) -> int:
    return int((~torch.isfinite(t.float())).sum())


def tensor_sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


# ----------------------------------------------------------------------------------------------------------------------
# fp64 reference
# ----------------------------------------------------------------------------------------------------------------------
def reference_fp64(state: dict, weights: dict, cfg, x: torch.Tensor, dy: torch.Tensor, act) -> tuple:
    """Independent dense computation per expert, in fp64: transformers' router (sigmoid, selection bias, top-k,
    renormalization, scale), the block's soft-capped SwiGLU, the decoded bank weights. Returns (output, dx)."""
    router = next(v for k, v in state.items() if k.endswith("gate.weight"))
    bias = next(v for k, v in state.items() if k.endswith("e_score_correction_bias"))
    flat = x.reshape(-1, x.shape[-1])
    with torch.no_grad():
        scores32 = torch.sigmoid(torch.nn.functional.linear(flat.float(), router.float()))
        indices = torch.topk(scores32 + bias.float(), cfg.num_experts_per_tok, dim=-1, sorted=False).indices
    xd = flat.double().requires_grad_(True)
    scores = torch.sigmoid(xd @ router.double().t())
    weights_k = scores.gather(1, indices)
    weights_k = weights_k / (weights_k.sum(-1, keepdim=True) + 1e-20) * cfg.routed_scaling_factor
    out = torch.zeros_like(xd)
    gate_up, down = weights["gate_up_proj"].double(), weights["down_proj"].double()
    for e in range(gate_up.shape[0]):
        pos, slot = torch.where(indices == e)
        if pos.numel() == 0:
            continue
        gate, up = (xd[pos] @ gate_up[e].t()).chunk(2, dim=-1)
        y = act(gate, up) @ down[e].t()
        out = out.index_add(0, pos, y * weights_k[pos, slot, None])
    (dx,) = torch.autograd.grad(out, xd, dy.reshape(out.shape).double())
    return out.detach().reshape(x.shape), dx.reshape(x.shape)


def act_fp64(cfg):
    """Inkling-2-Mini's soft-capped SwiGLU (sigmoid of the raw gate, softcaps c*tanh(x/c) on the linear factor of the
    gate and on up) in fp64: transformers' module casts its inputs back to fp32."""
    cg, cu = float(cfg.mlp_gate_softcap), float(cfg.mlp_up_softcap)

    def act(gate, up):
        return cg * torch.tanh(gate / cg) * torch.sigmoid(gate) * cu * torch.tanh(up / cu)

    return act


def expert_weight(state: dict, which: str, num_experts: int, bank_shape) -> torch.Tensor:
    """The bf16 expert weight of the captured state for 'which' (gate_up_proj or down_proj) in the layout of the
    bank [E, N, K]: the EP layer keeps it in matmul convention [E, K, N] (_init_fused_glu_params), which is always
    transposed, since the shape alone does not decide when N = K (Mini's gate_up: 2304 x 2304)."""
    cands = [v for k, v in state.items()
             if k.split(".")[-1] == which and torch.is_tensor(v) and v.dim() == 3 and v.shape[0] == num_experts]
    if len(cands) != 1:
        raise ValueError(f"{which}: {len(cands)} candidate tensors in the captured state")
    weight = cands[0].transpose(1, 2)
    if tuple(weight.shape) != tuple(bank_shape):
        raise ValueError(f"{which}: shape [E, N, K] {tuple(weight.shape)} vs bank {tuple(bank_shape)}")
    return weight


def bank_parity(bank, a_weight: torch.Tensor, fmt: str, block128: bool = False) -> dict:
    """One bank: eager, Halo's Triton (block 256 if K allows it) and block 128 on the same bytes, against the
    from_pretrained weight; plus the negative witness, which must fail the parity rule itself."""
    from halo.kernels.lowp import frozen_bank
    from halo.kernels.lowp.frozen_bank import FrozenExpertBank

    fused_ok = frozen_bank.supports_fused_dequant(bank.data, bank.in_features)
    saved = frozen_bank.supports_fused_dequant
    frozen_bank.supports_fused_dequant = lambda *a: False
    try:
        eager = bank.dequantize_linear()
    finally:
        frozen_bank.supports_fused_dequant = saved
    on_cuda = bank.data.is_cuda
    triton = bank.dequantize_linear() if (fused_ok and on_cuda) else None
    fast, fast_error = None, None
    if on_cuda:
        try:
            from inkbench.dequant_fast import dequantize_fast

            fast = dequantize_fast(bank)
            torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001
            fast_error = f"{type(exc).__name__}: {exc}"[:2000]
    b128, b128_error = None, None
    if block128 and on_cuda:
        try:  # the block-128 diagnostic must never stop the verdict's parity
            b128 = dequantize_block(bank, 0, None, 128)
            torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001
            b128_error = f"{type(exc).__name__}: {exc}"[:2000]
    a_weight = a_weight.to(eager.dtype)
    bad_scales = bank.scales.clone()
    raw = bad_scales.view(torch.uint8).view(-1)
    raw[0] = raw[0] ^ 0x08
    bad = FrozenExpertBank(fmt, bank.data, bad_scales, bank.global_scale).dequantize_linear()
    return {
        "K": bank.in_features, "on_cuda": on_cuda, "halo_path": "fused256" if fused_ok else "eager",
        "eager_vs_triton256_words": None if triton is None else differing_words(eager, triton),
        "eager_vs_block128_words": None if b128 is None else differing_words(eager, b128),
        "block128_error": b128_error,
        "eager_vs_fast_words": None if fast is None else differing_words(eager, fast),
        "fast_nonfinite": None if fast is None else nonfinite(fast),
        "fast_error": fast_error,
        "nonfinite": {"eager": nonfinite(eager), "triton256": None if triton is None else nonfinite(triton),
                      "block128": None if b128 is None else nonfinite(b128)},
        "vs_from_pretrained_words": differing_words(eager, a_weight),
        "vs_from_pretrained_max_ulp": max_ulp(eager, a_weight),
        "negative_control_max_ulp": max_ulp(bad, a_weight),
        "_eager": eager,
    }


def parity_main_ok(check: dict, fmt: str) -> bool:
    """Verdict parity: weights against from_pretrained within tolerance, no non-finite values, the negative witness
    rejected by the same rule, and on GPU the eager / Halo Triton comparison made and exact on the fused path."""
    tol = PROTOCOL["tolerances"]
    limit = tol["weights_max_ulp"][fmt]
    if check["on_cuda"] and check["halo_path"] == "fused256":
        if check["eager_vs_triton256_words"] != tol["eager_vs_triton_differing_words"]:
            return False
        if check["nonfinite"]["triton256"]:
            return False
    return (check["nonfinite"]["eager"] == 0 and check["vs_from_pretrained_max_ulp"] <= limit
            and check["negative_control_max_ulp"] > limit)


def parity_block128_ok(check: dict) -> bool:
    """Block-128 diagnostic parity: comparison made (GPU) and exact, with no non-finite value."""
    return (check["on_cuda"] and check["eager_vs_block128_words"] == PROTOCOL["tolerances"]["eager_vs_triton_differing_words"]
            and not check["nonfinite"]["block128"])


def parity_fast_ok(check: dict) -> bool:
    """Wide-tile diagnostic parity: comparison made (GPU) and exact, with no non-finite value."""
    return check["on_cuda"] and check["eager_vs_fast_words"] == 0 and not check["fast_nonfinite"]


def routing_indices(state: dict, cfg, x: torch.Tensor) -> torch.Tensor:
    """The top-k of transformers' router, fixed in fp32 (sigmoid, selection bias), sorted per row."""
    router = next(v for k, v in state.items() if k.endswith("gate.weight"))
    bias = next(v for k, v in state.items() if k.endswith("e_score_correction_bias"))
    flat = x.reshape(-1, x.shape[-1])
    with torch.no_grad():
        scores = torch.sigmoid(torch.nn.functional.linear(flat.float(), router.float()))
        indices = torch.topk(scores + bias.float(), cfg.num_experts_per_tok, dim=-1, sorted=False).indices
    return indices.sort(dim=-1).values


# ----------------------------------------------------------------------------------------------------------------------
# steps
# ----------------------------------------------------------------------------------------------------------------------
def _write(path: Path, obj) -> None:
    """Atomic write (temporary file, then rename), with the protocol's signature."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, dict):
        obj = {**obj, "protocol_sha": PROTOCOL_SHA}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(path)


def _save(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def valid_marker(path: Path, commit: str | None = None) -> bool:
    """A step already written is reread only under the same protocol (and the same commit for provenance)."""
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return False
    return data.get("protocol_sha") == PROTOCOL_SHA and (commit is None or data.get("commit") == commit)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_provenance(out: Path, expected_file: Path) -> dict:
    """GPU, embedded patch, patch files identical to the expected commit, imported modules taken from these files.
    Exits at the first difference, before any measurement."""
    import importlib

    expected = json.loads(expected_file.read_text())
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    want = expected.get("gpu", "H200")
    if want not in gpu:
        raise SystemExit(f"provenance: GPU {gpu!r}, expected {want}")
    embedded = Path(EMBEDDED_PATCH)
    if not embedded.exists():
        raise SystemExit(f"provenance: embedded patch missing ({embedded})")
    patch_sha = _sha(embedded)
    if patch_sha != expected.get("patch_sha256"):
        raise SystemExit(f"provenance: embedded patch {patch_sha} vs {expected.get('patch_sha256')}")
    sections = sorted(re.findall(r"^diff --git a/(\S+) b/", embedded.read_text(), flags=re.M))
    if sections != sorted(expected["files"]):
        raise SystemExit(f"provenance: embedded patch sections {sections} vs {sorted(expected['files'])}")
    files = {}
    for rel, sha in expected["files"].items():
        local = WORKSPACE / rel
        got = _sha(local) if local.exists() else None
        files[rel] = {"expected": sha, "workspace": got}
        if got != sha:
            raise SystemExit(f"provenance: {rel} differs from commit {expected['commit']} ({got} vs {sha})")
    modules = {}
    for name in ("halo.kernels.lowp.frozen_bank", "halo.kernels.lowp.dequant_triton",
                 "halo.kernels.inkling2_mini.glu", "halo.models.families.inkling2_mini_kernels",
                 "halo.distributed.expert_parallel.families.inkling2"):
        path = Path(importlib.import_module(name).__file__)
        sha = _sha(path)
        rel = "halo/" + str(path).split("/halo/", 1)[-1]
        modules[name] = {"file": str(path), "sha256": sha}
        reference = expected["files"].get(rel) or (_sha(WORKSPACE / rel) if (WORKSPACE / rel).exists() else None)
        if reference != sha:
            raise SystemExit(f"provenance: imported module {name} ({path}) differs from the expected {rel} module")
    record = {"gpu": gpu, "image": expected.get("image"), "base_commit": expected.get("base_commit"),
              "commit": expected["commit"], "patch_sha256": expected.get("patch_sha256"),
              "embedded_patch_sha256": patch_sha, "patch_files": expected.get("patch_files"), "files": files,
              "modules": modules, "torch": torch.__version__}
    _write(out / "provenance.json", record)
    return record


def stage_capture(out: Path, seq: int, batch: int = 1) -> dict:
    """The real line at the point (CAPTURE_STEPS steps, Halo's kernels set by its callback): at step CAPTURE_STEP,
    input, output and output gradient of the witness MoE blocks in their pass with gradient (the checkpoint's
    recomputation), layer state and config; the line's step time and peak memory."""
    if "/bench" not in sys.path:
        sys.path.insert(0, "/bench")
    import kit_run
    from transformers import TrainerCallback

    targets = {layer: fmt for fmt, layer in FORMAT_LAYERS.items()}
    saved: dict = {}

    def target_of(name):
        match = re.search(r"layers\.(\d+)\.mlp$", name)
        return targets.get(int(match.group(1))) if match else None

    class Capture(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **kw):
            self.hooks, self.step, self.model = [], -1, model
            for name, module in model.named_modules():
                fmt = target_of(name)
                if fmt and type(module).__name__.startswith("EPInkling2Loop"):
                    self.hooks.append(module.register_forward_hook(self._hook(fmt, name, module)))
            if len(self.hooks) != len(targets):
                raise RuntimeError(f"witness MoE blocks found: {len(self.hooks)} of {len(targets)}")

        def _hook(self, fmt, name, module):
            def hook(mod, args, output):
                if self.step != CAPTURE_STEP or not torch.is_grad_enabled() or fmt in saved:
                    return
                out_t = _first(output)
                entry = {"name": name, "class": type(module).__name__,
                         "kernels_installed": "_glu_combine_packed" in module.__dict__,
                         "x": args[0].detach().to("cpu", copy=True), "out": out_t.detach().to("cpu", copy=True)}
                saved[fmt] = entry

                def grad_hook(grad):
                    entry["dy"] = grad.detach().to("cpu", copy=True)

                out_t.register_hook(grad_hook)

            return hook

        def on_step_begin(self, args, state, control, **kw):
            self.step = state.global_step

        def on_train_end(self, args, state, control, **kw):
            for hook in self.hooks:
                hook.remove()
            model = self.model
            config = getattr(model, "config", None) or model.base_model.model.config
            config.save_pretrained(out / "config")
            for name, module in model.named_modules():
                fmt = target_of(name)
                if fmt in saved and type(module).__name__.startswith("EPInkling2Loop"):
                    state_dict = {}
                    for key, value in module.state_dict().items():
                        value = value.full_tensor() if hasattr(value, "full_tensor") else value
                        state_dict[key] = value.detach().to("cpu", copy=True)
                    saved[fmt]["state"] = state_dict

    kit_run.ensure_data(seq)
    config, overrides = kit_run.render(seq, batch, CAPTURE_STEPS, out / "launch")
    kit_run._install_hijack([Capture()])
    kit_run.run_sft(config, overrides)
    meta = {"seq": seq, "batch": batch, "capture_step": CAPTURE_STEP, "step_ms": kit_run.STATE["step_ms"],
            "peak_gib": kit_run.STATE["peak"], "formats": {}}
    for fmt in FORMATS:
        entry = saved.get(fmt)
        validate_capture_entry(fmt, entry)
        directory = out / fmt
        directory.mkdir(parents=True, exist_ok=True)
        for part in ("x", "out", "dy", "state"):
            _save(directory / f"{part}.pt", entry[part])
        meta["formats"][fmt] = {"layer": FORMAT_LAYERS[fmt], "name": entry["name"], "class": entry["class"],
                                "x_shape": list(entry["x"].shape), "x_sha256": tensor_sha(entry["x"]),
                                "dy_sha256": tensor_sha(entry["dy"])}
    timed = meta["step_ms"][CAPTURE_STEP + 1:]
    meta["step_ms_median"] = statistics.median(timed) if timed else None
    _write(out / "capture.json", meta)
    return meta


def validate_capture_entry(fmt: str, entry: dict | None) -> None:
    """Refuses an incomplete capture, or one taken without the production kernels (marker set by the installer)."""
    if entry is None or "dy" not in entry or "state" not in entry:
        raise RuntimeError(f"incomplete capture for {fmt}: {sorted(entry or {})}")
    if not entry.get("kernels_installed"):
        raise RuntimeError(f"capture {fmt} taken without the production kernels (marker absent): rejected")


def load_inputs(out: Path, fmt: str, device, keep_experts: bool = True, num_experts: int | None = None) -> tuple:
    """Captured input, output gradient and state; refuses inputs whose fingerprint differs from the capture. Without
    'keep_experts', the state's bf16 expert weights are moved to CPU, before any transfer to the GPU."""
    directory = out / fmt
    meta = json.loads((out / "capture.json").read_text())["formats"][fmt]
    x, dy = torch.load(directory / "x.pt"), torch.load(directory / "dy.pt")
    if tensor_sha(x) != meta["x_sha256"] or tensor_sha(dy) != meta["dy_sha256"]:
        raise ValueError(f"{fmt}: inputs differ from the capture (fingerprints)")
    state = torch.load(directory / "state.pt", map_location="cpu")
    if not keep_experts:
        state = {k: v for k, v in state.items() if k not in _expert_keys(state, num_experts)}
    return x.to(device), dy.to(device), {k: v.to(device) for k, v in state.items()}


def _bank_widths(cfg) -> dict:
    return {"gate_up_proj": cfg.hidden_size, "down_proj": cfg.moe_intermediate_size}


def stage_parity(out: Path, release: Path | None = None, device: torch.device | None = None) -> dict:
    """Blocking parity and fp64 reference: format of the witness layers, eager against Triton (block 256 and 128) on the
    same bytes, bank against from_pretrained weight, negative witness, then the reference output and dx in fp64.
    The block-128 parity only gates the B_128diag diagnostic."""
    device = device or torch.device("cuda")
    cfg = text_config(out)
    release = release or release_dir()
    report = {"formats": {}, "tolerances": PROTOCOL["tolerances"],
              "nvfp4_product_order": "transformers : (e2m1 * échelle) * (amax / dénominateur), arrondi bf16 une fois ; "
                                     "Halo : e2m1 * (échelle * global), deux arrondis fp32 (mul_rn)",
              "routing": "top-k de la référence fixé en fp32 comme le routeur de transformers ; comparé au routage de "
                         "la couche de production dans le bras A_release"}
    main_ok, diag_ok, fast_ok = True, True, True
    for fmt in FORMATS:
        layer = FORMAT_LAYERS[fmt]
        packed = read_packed(release, layer, device)
        stored = packed_format(packed)
        entry = {"layer": layer, "stored_format": stored,
                 "amax_dtype": {stem: str(packed[(stem, "_amax")].dtype) if (stem, "_amax") in packed else None
                                for stem in ("w13", "w2")}}
        if stored != fmt:
            main_ok, entry["error"] = False, f"couche {layer} stockée en {stored}, attendu {fmt}"
            report["formats"][fmt] = entry
            continue
        x, dy, state = load_inputs(out, fmt, device)
        weights, checks = {}, {}
        for name, bank in banks_from_packed(packed, fmt).items():
            a_weight = expert_weight(state, name, cfg.n_routed_experts,
                                     (bank.num_experts, bank.out_features, bank.in_features))
            check = bank_parity(bank, a_weight, fmt, block128=name == "down_proj")
            weights[name] = check.pop("_eager")
            check["main_ok"] = parity_main_ok(check, fmt)
            check["block128_ok"] = parity_block128_ok(check)
            check["fast_ok"] = parity_fast_ok(check)
            fast_ok = fast_ok and check["fast_ok"]
            main_ok = main_ok and check["main_ok"]
            if name == "down_proj":
                diag_ok = diag_ok and check["block128_ok"]
            checks[name] = check
        entry["checks"] = checks
        ref_out, ref_dx = reference_fp64(state, weights, cfg, x, dy, act_fp64(cfg))
        captured = torch.load(out / fmt / "out.pt").to(device)
        entry["ref_vs_captured_out_rel_l2"] = rel_l2(captured, ref_out)
        _save(out / fmt / "ref.pt", {"out": ref_out.cpu(), "dx": ref_dx.cpu(),
                                     "indices": routing_indices(state, cfg, x).cpu()})
        report["formats"][fmt] = entry
    report["ok"], report["block128_ok"], report["fast_ok"] = main_ok, diag_ok, fast_ok
    _write(out / "parity.json", report)
    if not main_ok:
        raise SystemExit("parity failed: no timing run is started")
    return report


def stage_arm(out: Path, fmt: str, arm: str) -> dict:
    """One arm in a fresh CUDA process: construction, production kernels, warm-up of the exact variants, time per phase,
    full call under a reentrant checkpoint, dequantization / rest breakdown, dedicated memory pass, attested path and
    outputs on a real checkpointed call."""
    parity = json.loads((out / "parity.json").read_text())
    if not parity.get("ok"):
        raise SystemExit("parity missing or failed: no timing run")
    base = arm.removesuffix("_bis")
    if base in ("B_128diag", "B_128cache") and not parity.get("block128_ok"):
        raise SystemExit(f"block-128 parity failed: diagnostic {base} not run")
    if base in ("B_fast", "B_fastcache") and not parity.get("fast_ok"):
        raise SystemExit(f"wide-tile kernel parity failed: diagnostic {base} not run")
    if base in FUSED_ARMS:
        check = json.loads((out / "fusedcheck.json").read_text()) if (out / "fusedcheck.json").exists() else {}
        if not check.get("ok"):
            raise SystemExit(f"fused kernel control missing or failed: {base} not run")
        os.environ["QD_FUSED_BM"] = str(check["block_m"][fmt])
    device = torch.device("cuda")
    cfg = text_config(out)
    num_experts = cfg.n_routed_experts
    tol = PROTOCOL["tolerances"]
    x, dy, state = load_inputs(out, fmt, device, keep_experts=base == "A_release", num_experts=num_experts)
    router_state = {k: v for k, v in state.items() if k.endswith(("gate.weight", "e_score_correction_bias"))}
    packed = None if base == "A_release" else read_packed(release_dir(), FORMAT_LAYERS[fmt], device)
    install_counters()
    torch.cuda.reset_peak_memory_stats()
    layer = build_layer(arm, cfg, state, device, packed)
    del packed, state
    install_kernels(layer, cfg)
    banks = hook_banks(layer, arm)
    gc.collect()
    torch.cuda.synchronize()
    load_peak = torch.cuda.max_memory_allocated()
    torch.cuda.empty_cache()
    is_b = base in ("B_livre", "B_fused", *DIAGNOSTIC_ARMS)
    min_numel = num_experts * cfg.moe_intermediate_size * cfg.hidden_size // 2
    if is_b:
        assert_no_bf16_experts(num_experts, min_numel)
    cached = [b.weight for b in banks.values() if isinstance(b, CachedBank)]
    resident_experts = unique_bytes(expert_tensors(layer, banks, num_experts))
    resident_layer = unique_bytes([*layer.parameters(), *layer.buffers(), *cached])
    routing = None
    if base == "A_release":
        with torch.no_grad():
            production, _ = layer._route_hidden_states(x.reshape(-1, x.shape[-1]))
        production = production.long().sort(dim=-1).values
        recipe = routing_indices(router_state, cfg, x)
        routing = float((production == recipe).all(dim=-1).float().mean())

    def fwd_nograd():
        with torch.no_grad():
            layer(x)

    for _ in range(PROTOCOL["warmup"]):
        fwd_nograd()
        checkpointed_call(layer, x, dy)
    torch.cuda.synchronize()
    t_nograd = _timed(fwd_nograd, PROTOCOL["reps"])
    fwd_g, bwd_g, fwd_w, bwd_w = [], [], [], []
    for _ in range(PROTOCOL["reps"]):
        torch.cuda.synchronize()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        t0 = time.perf_counter()
        events[0].record()
        xg = x.detach().requires_grad_(True)
        y = _first(layer(xg))
        events[1].record()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        events[2].record()
        torch.autograd.grad(y, xg, dy)
        events[3].record()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        fwd_g.append(events[0].elapsed_time(events[1]))
        bwd_g.append(events[2].elapsed_time(events[3]))
        fwd_w.append((t1 - t0) * 1e3)
        bwd_w.append((t2 - t1) * 1e3)
        del y, xg
    t_ckpt = _timed(lambda: checkpointed_call(layer, x, dy), PROTOCOL["ckpt_reps"])
    # breakdown: time of the dequantizations inside real checkpointed calls
    dequant_in_call = []
    for _ in range(5):
        with timing() as spans:
            checkpointed_call(layer, x, dy)
        torch.cuda.synchronize()
        dequant_in_call.append(sum(s.elapsed_time(e) for s, e in spans))
    # dedicated memory pass: nothing alive outside the layer and its inputs between the peak reset and the call
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if is_b:
        assert_no_bf16_experts(num_experts, min_numel)
    # Nothing stays alive from one call to the next (no graph kept): the allocated memory returns exactly to its level
    # after a discarded call; the gap with layer + inputs (cuBLAS workspace, pre-split router weights)
    # is reported.
    idle = torch.cuda.memory_allocated()
    checkpointed_call(layer, x, dy)
    gc.collect()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    if abs(baseline - idle) > 4 * 2**20:
        raise RuntimeError(f"memory pass: allocated went from {idle} to {baseline} bytes after a discarded call "
                           "(tensors kept from one call to the next)")
    unattributed = baseline - unique_bytes([x, dy, *layer.parameters(), *layer.buffers(), *cached])
    torch.cuda.reset_peak_memory_stats()
    xg, _ = checkpointed_call(layer, x, dy)
    torch.cuda.synchronize()
    peak, peak_reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    del xg
    # attested path and outputs: a real checkpointed call, outside the timer;
    # plus the forward with gradient, for comparison
    with counting() as dequant_events:
        xg_ckpt, out_ckpt = checkpointed_call(layer, x, dy)
    xg = x.detach().requires_grad_(True)
    y = _first(layer(xg))
    (dx,) = torch.autograd.grad(y, xg, dy)
    frozen_grads = [n for n, p in layer.named_parameters() if p.grad is not None]
    if frozen_grads:
        raise AssertionError(f"gradients on frozen weights: {frozen_grads}")
    replay = None
    if base == "A_release":
        captured = torch.load(out / fmt / "out.pt").to(device)
        replay = rel_l2(out_ckpt, captured)
    arms_dir = out / fmt / "arms"
    arms_dir.mkdir(parents=True, exist_ok=True)
    _save(arms_dir / f"{arm}.pt", {"out": out_ckpt.cpu(), "dx": xg_ckpt.grad.detach().cpu()})
    record = {
        "fmt": fmt, "arm": arm, "protocol": {k: PROTOCOL[k] for k in ("warmup", "reps", "ckpt_reps")},
        "fwd_nograd": {"gpu": t_nograd[0], "wall": t_nograd[1]},
        "fwd_grad": {"gpu": _stats(fwd_g), "wall": _stats(fwd_w)},
        "bwd": {"gpu": _stats(bwd_g), "wall": _stats(bwd_w)},
        "ckpt_call": {"gpu": t_ckpt[0], "wall": t_ckpt[1]},
        "dequant_in_call_ms": _stats(dequant_in_call),
        "memory": {"resident_layer_bytes": resident_layer, "resident_expert_bytes": resident_experts,
                   "load_peak_bytes": load_peak, "allocated_before_bytes": baseline, "unattributed_bytes": unattributed, "peak_abs_bytes": peak,
                   "peak_delta_bytes": peak - baseline, "peak_reserved_bytes": peak_reserved},
        "dequant_events": dequant_events,
        "events_check": check_events(arm, dequant_events, _bank_widths(cfg)),
        "ckpt_vs_eager_words": {"out": differing_words(out_ckpt, y.detach()),
                                "dx": differing_words(xg_ckpt.grad, dx)},
        "nonfinite": {"out": nonfinite(out_ckpt), "dx": nonfinite(xg_ckpt.grad)},
        "routing_match": routing,
        "routing_ok": None if routing is None else routing >= tol["routing_match_min"],
        "replay_rel_l2": replay,
        "replay_ok": None if replay is None else replay <= tol["replay_rel_l2"],
        "frozen_formats": dict(getattr(layer, "_frozen_formats", {})),
    }
    _write(arms_dir / f"{arm}.json", record)
    return record


def _spread(record: dict) -> float:
    wall = record["ckpt_call"]["wall"]
    return wall["p90"] - wall["p10"]


def _finite(*values) -> bool:
    return all(isinstance(v, (int, float)) and v == v and abs(v) != float("inf") for v in values)


def _decide(step_delta: float, step_spread: float, budget: float, mem_gain: float, valid: bool) -> tuple[str, str]:
    th = PROTOCOL["thresholds"]
    if not valid:
        return "non concluant", "parité, numérique, rejeu, A/A ou chemin attesté en échec"
    if not _finite(step_delta, step_spread, budget, mem_gain):
        return "non concluant", "mesure manquante ou non finie"
    if budget - step_spread <= step_delta <= budget + step_spread:
        return "non concluant", "la dispersion recouvre le seuil de temps"
    if step_delta <= budget and mem_gain >= th["mem_gib"]:
        return "favorable", "temps et mémoire dans les seuils"
    reasons = (["temps"] if step_delta > budget else []) + (["mémoire"] if mem_gain < th["mem_gib"] else [])
    return "défavorable", " et ".join(reasons)


def _arm_valid(rec: dict) -> bool:
    return (rec["events_check"][0] and not any(rec["nonfinite"].values())
            and rec["ckpt_vs_eager_words"]["out"] == 0 and rec["ckpt_vs_eager_words"]["dx"] == 0)


def stage_verdict(out: Path) -> dict:
    """Step-level verdict, B_livre against A_release: per format (as if all layers were in that format) and for the
    release's mix. Requires parity, A_iso, A/A, the replay and the routing of A_release; B_128diag has its own
    status and does not enter the verdict."""
    tol, th = PROTOCOL["tolerances"], PROTOCOL["thresholds"]
    capture = json.loads((out / "capture.json").read_text()) if (out / "capture.json").exists() else {}
    parity = json.loads((out / "parity.json").read_text()) if (out / "parity.json").exists() else {}
    step_ms, peak_a = capture.get("step_ms_median"), capture.get("peak_gib")
    budget = th["time_frac"] * step_ms if _finite(step_ms) else float("nan")
    result = {"point": f"{capture.get('seq')}x{capture.get('batch', 1)}", "step_ms_A": step_ms, "peak_gib_A": peak_a, "time_budget_ms": budget,
              "parity_ok": bool(parity.get("ok")), "block128_parity_ok": bool(parity.get("block128_ok")),
              "formats": {}}
    if not result["parity_ok"]:
        result["release_mix"] = {"verdict": "non concluant", "why": "parité bloquante en échec ou absente"}
        for fmt in FORMATS:
            result["formats"][fmt] = {"verdict": "non concluant", "why": "parité bloquante en échec ou absente"}
        _write(out / "verdict.json", result)
        return result
    per_fmt = {}
    for fmt in FORMATS:
        arms_dir = out / fmt / "arms"
        recs = {p.stem: json.loads(p.read_text()) for p in arms_dir.glob("*.json")}
        tens = {p.stem: torch.load(p) for p in arms_dir.glob("*.pt")}
        ref = torch.load(out / fmt / "ref.pt") if (out / fmt / "ref.pt").exists() else None
        entry = {"arms": {}}
        for arm, rec in recs.items():
            entry["arms"][arm] = {
                "ckpt_wall_ms": rec["ckpt_call"]["wall"],
                "phases_gpu_ms": {p: rec[p]["gpu"]["median"] for p in ("fwd_nograd", "fwd_grad", "bwd")},
                "dequant_in_call_ms": rec["dequant_in_call_ms"]["median"],
                "memory_gib": {k: v / GIB for k, v in rec["memory"].items()},
                "valid": _arm_valid(rec), "events": rec["events_check"][1],
                "out_vs_ref_rel_l2": rel_l2(tens[arm]["out"], ref["out"]) if ref is not None and arm in tens else None,
                "dx_vs_ref_rel_l2": rel_l2(tens[arm]["dx"], ref["dx"]) if ref is not None and arm in tens else None,
            }
        missing = {"A_release", "A_iso", "B_livre", "A_release_bis"} - set(recs)
        if missing or ref is None:
            entry["verdict"], entry["why"] = "non concluant", f"bras ou référence manquants : {sorted(missing)}"
            result["formats"][fmt] = entry
            per_fmt[fmt] = None
            continue
        a, b = recs["A_release"], recs["B_livre"]

        def words(left, right):
            return (differing_words(tens[left]["out"], tens[right]["out"])
                    + differing_words(tens[left]["dx"], tens[right]["dx"]))

        numerics = {
            "B_livre_vs_A_iso_words": words("B_livre", "A_iso"),
            "B_livre_vs_A_release_out_rel_l2": rel_l2(tens["B_livre"]["out"], tens["A_release"]["out"]),
            "B_livre_vs_A_release_dx_rel_l2": rel_l2(tens["B_livre"]["dx"], tens["A_release"]["dx"]),
        }
        main_arms = ("A_release", "A_iso", "B_livre", "A_release_bis")
        a_med = a["ckpt_call"]["wall"]["median"]
        aa = abs(recs["A_release_bis"]["ckpt_call"]["wall"]["median"] - a_med) / a_med
        checks = {
            "numerics": (numerics["B_livre_vs_A_release_out_rel_l2"] <= tol["release_rel_l2"]
                         and numerics["B_livre_vs_A_release_dx_rel_l2"] <= tol["release_rel_l2"]
                         and numerics["B_livre_vs_A_iso_words"] == tol["same_bank_differing_words"]
                         and all(entry["arms"][k]["out_vs_ref_rel_l2"] <= tol["ref_rel_l2"]
                                 and entry["arms"][k]["dx_vs_ref_rel_l2"] <= tol["ref_rel_l2"] for k in main_arms)),
            "arms": all(entry["arms"][k]["valid"] for k in main_arms),
            "aa": aa <= tol["aa_rel"],
            "replay": bool(a.get("replay_ok")) and bool(recs["A_release_bis"].get("replay_ok")),
            "routing": bool(a.get("routing_ok")),
        }
        delta_call = b["ckpt_call"]["wall"]["median"] - a_med
        spread_call = _spread(a) + _spread(b)
        save_layer = a["memory"]["resident_expert_bytes"] - b["memory"]["resident_expert_bytes"]
        transient = max(0, b["memory"]["peak_delta_bytes"] - a["memory"]["peak_delta_bytes"])
        step_delta = LAYER_CALLS_PER_STEP * delta_call
        step_spread = LAYER_CALLS_PER_STEP * spread_call
        mem_gain = (NUM_LAYERS * save_layer - transient) / GIB
        valid = all(checks.values())
        verdict, why = _decide(step_delta, step_spread, budget, mem_gain, valid)
        entry.update({"numerics": numerics, "checks": checks, "aa_rel": aa, "delta_call_ms": delta_call,
                      "spread_call_ms": spread_call, "step_delta_ms_if_all_layers": step_delta,
                      "step_delta_frac_if_all_layers": step_delta / step_ms if _finite(step_ms) else None,
                      "mem_gain_gib_if_all_layers": mem_gain, "save_per_layer_gib": save_layer / GIB,
                      "transient_extra_gib": transient / GIB,
                      "dequant_share_of_B_call": b["dequant_in_call_ms"]["median"] / b["ckpt_call"]["gpu"]["median"],
                      "verdict": verdict, "why": why})
        for diag in DIAGNOSTIC_ARMS:
            if diag not in recs:
                entry[diag] = {"status": "non lancé"}
                continue
            d = recs[diag]["ckpt_call"]["wall"]["median"] - a_med
            parity_flag = parity.get("fast_ok") if diag.startswith("B_fast") else result["block128_parity_ok"]
            diag_valid = bool(parity_flag) and entry["arms"][diag]["valid"] and words(diag, "B_livre") == 0
            transient_d = max(0, recs[diag]["memory"]["peak_delta_bytes"] - a["memory"]["peak_delta_bytes"])
            entry[diag] = {"status": "valide" if diag_valid else "diagnostic invalide", "delta_call_ms": d,
                           "step_delta_ms_if_all_layers": LAYER_CALLS_PER_STEP * d,
                           "step_delta_frac_if_all_layers": LAYER_CALLS_PER_STEP * d / step_ms if _finite(step_ms) else None,
                           "mem_gain_gib_if_all_layers": (NUM_LAYERS * save_layer - transient_d) / GIB,
                           "transient_extra_gib": transient_d / GIB}
        per_fmt[fmt] = (delta_call, spread_call, save_layer, transient, valid)
        result["formats"][fmt] = entry
    if all(per_fmt.get(f) for f in FORMATS):
        step_delta = sum(CALLS_PER_PHASE[f] * per_fmt[f][0] for f in FORMATS)
        step_spread = sum(CALLS_PER_PHASE[f] * per_fmt[f][1] for f in FORMATS)
        gain = (sum(LAYERS_PER_FORMAT[f] * per_fmt[f][2] for f in FORMATS) - max(per_fmt[f][3] for f in FORMATS)) / GIB
        verdict, why = _decide(step_delta, step_spread, budget, gain, all(per_fmt[f][4] for f in FORMATS))
        result["release_mix"] = {"step_delta_ms": step_delta, "step_spread_ms": step_spread,
                                 "step_delta_frac": step_delta / step_ms if _finite(step_ms) else None,
                                 "mem_gain_gib": gain,
                                 "peak_gib_B_estimate": peak_a - gain if _finite(peak_a) else None,
                                 "verdict": verdict, "why": why}
    else:
        result["release_mix"] = {"verdict": "non concluant", "why": "un format est incomplet"}
    _write(out / "verdict.json", result)
    return result


# ----------------------------------------------------------------------------------------------------------------------
# Fused GEMM: blocking control and micro-timings, then the table of arms
# ----------------------------------------------------------------------------------------------------------------------
def _median_ms(fn, reps: int = 20) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def _record_base_calls(layer, x) -> list:
    """The base GEMMs (projection, input sorted by expert, offs) of a layer's forward without gradient."""
    calls, original = [], layer._expert_base_proj

    def recording(xx, name, offs, dtype):
        calls.append((name, xx.detach().to(dtype).clone(), offs.detach().clone()))
        return original(xx, name, offs, dtype)

    layer._expert_base_proj = recording
    with torch.no_grad():
        layer(x)
    del layer._expert_base_proj
    return calls


def _sub_bank(bank, count: int):
    from halo.kernels.lowp.frozen_bank import FrozenExpertBank

    g = None if bank.global_scale is None else bank.global_scale[:count]
    return FrozenExpertBank(bank.quant_format, bank.data[:count], bank.scales[:count], g)


def _identity_exact(bank, weight: torch.Tensor, fused_mm) -> dict:
    """Identity input per expert: the fused output must be the decoded weight itself, bit for bit (a single nonzero
    product per output, 1.0 * w, accumulated in fp32)."""
    count, n, k = 4, bank.out_features, bank.in_features
    sub, dev = _sub_bank(bank, count), weight.device
    eye_k = torch.eye(k, dtype=torch.bfloat16, device=dev).repeat(count, 1)
    fwd = fused_mm(eye_k, sub, torch.arange(1, count + 1, device=dev, dtype=torch.int32) * k)
    want_fwd = weight[:count].transpose(1, 2).reshape(count * k, n)
    eye_n = torch.eye(n, dtype=torch.bfloat16, device=dev).repeat(count, 1)
    bwd = fused_mm(eye_n, sub, torch.arange(1, count + 1, device=dev, dtype=torch.int32) * n, transpose=True)
    want_bwd = weight[:count].reshape(count * n, k)
    return {"fwd_words": _words_but_zero_sign(fwd, want_fwd), "dgrad_words": _words_but_zero_sign(bwd, want_bwd),
            "fwd_zero_sign_only": differing_words(fwd, want_fwd) - _words_but_zero_sign(fwd, want_fwd),
            "dgrad_zero_sign_only": differing_words(bwd, want_bwd) - _words_but_zero_sign(bwd, want_bwd)}


def _words_but_zero_sign(a: torch.Tensor, b: torch.Tensor) -> int:
    """Words that differ, ignoring -0 / +0: a GEMM returns +0 for a -0 weight (1.0 * -0 + 0 * w = +0 in fp32),
    as cuBLAS does."""
    same = (a.view(torch.int16) == b.view(torch.int16)) | ((a == 0) & (b == 0))
    return int((~same).sum())


def stage_fusedcheck(out: Path) -> dict:
    """Blocking for A_tri and B_fused: decoding in the GEMM bit-for-bit equal to dequantize_fast (identity input,
    forward and backward, BM 64 and 128), offs with empty experts against F.grouped_mm; then, on the layer's real
    GEMMs (captured routing), the time of F.grouped_mm (A), dequantization alone, bf16 and fused Triton GEMM, and the
    BM kept. Plus the card's bandwidth ceiling and the kernels F.grouped_mm launches here."""
    import torch.nn.functional as F

    from inkbench.dequant_fast import dequantize_fast
    from inkbench.fused_gemm import fused_mm

    device = torch.device("cuda")
    cfg = text_config(out)
    num_experts = cfg.n_routed_experts
    report = {"gpu": torch.cuda.get_device_name(), "formats": {}, "block_m": {}}
    big = torch.empty(2**30, dtype=torch.bfloat16, device=device)
    other = torch.empty_like(big)
    copy_ms = _median_ms(lambda: other.copy_(big), 10)
    fill_ms = _median_ms(lambda: big.fill_(1.0), 10)
    report["bandwidth"] = {"copy_2GiB_ms": copy_ms, "copy_TBps": 2 * 2**31 / copy_ms / 1e9,
                           "fill_2GiB_ms": fill_ms, "fill_TBps": 2**31 / fill_ms / 1e9}
    del big, other
    ok = True
    for fmt in FORMATS:
        packed = read_packed(release_dir(), FORMAT_LAYERS[fmt], device)
        banks = banks_from_packed(packed, fmt)
        x, _, state = load_inputs(out, fmt, device, keep_experts=False, num_experts=num_experts)
        layer = build_layer("B_livre", cfg, state, device, packed)
        install_kernels(layer, cfg)
        calls = _record_base_calls(layer, x)
        del layer, state, packed
        entry = {"calls": []}
        sums = {64: 0.0, 128: 0.0}
        # The first calls come from the layer's EP warm-up (dummy shapes); BM is chosen on the real ones.
        real_tokens = max(c[1].shape[0] for c in calls)
        for name, xx, offs in calls:
            bank = banks[name]
            weight = dequantize_fast(bank)
            counts = torch.diff(offs, prepend=offs.new_zeros(1)).float()
            rec = {"name": name, "tokens": xx.shape[0], "N": bank.out_features, "K": bank.in_features,
                   "tokens_per_expert": {"min": counts.min().item(), "median": counts.median().item(),
                                         "max": counts.max().item(), "empty": int((counts == 0).sum())}}
            dy = torch.randn(xx.shape[0], bank.out_features, dtype=torch.bfloat16, device=device)
            ref_fwd = F.grouped_mm(xx, weight.transpose(1, 2), offs=offs.to(torch.int32))
            ref_bwd = F.grouped_mm(dy, weight, offs=offs.to(torch.int32))
            rec["ms"] = {"grouped_mm_fwd": _median_ms(lambda: F.grouped_mm(xx, weight.transpose(1, 2),
                                                                          offs=offs.to(torch.int32))),
                         "grouped_mm_dgrad": _median_ms(lambda: F.grouped_mm(dy, weight, offs=offs.to(torch.int32))),
                         "dequant_fast": _median_ms(lambda: dequantize_fast(bank))}
            rec["per_bm"] = {}
            for bm in (64, 128):
                os.environ["QD_FUSED_BM"] = str(bm)
                exact = _identity_exact(bank, weight, fused_mm)
                fwd, bwd = fused_mm(xx, bank, offs), fused_mm(dy, bank, offs, transpose=True)
                tri_fwd, tri_bwd = fused_mm(xx, weight, offs), fused_mm(dy, weight, offs, transpose=True)
                timings = {"fused_fwd": _median_ms(lambda: fused_mm(xx, bank, offs)),
                           "fused_dgrad": _median_ms(lambda: fused_mm(dy, bank, offs, transpose=True)),
                           "tri_fwd": _median_ms(lambda: fused_mm(xx, weight, offs)),
                           "tri_dgrad": _median_ms(lambda: fused_mm(dy, weight, offs, transpose=True))}
                if xx.shape[0] == real_tokens:
                    sums[bm] += timings["fused_fwd"] + timings["fused_dgrad"]
                checks = {"identity": exact,
                          "fused_vs_grouped_mm_rel_l2": {"fwd": rel_l2(fwd, ref_fwd), "dgrad": rel_l2(bwd, ref_bwd)},
                          "tri_vs_grouped_mm_rel_l2": {"fwd": rel_l2(tri_fwd, ref_fwd), "dgrad": rel_l2(tri_bwd, ref_bwd)},
                          "fused_vs_tri_words": differing_words(fwd, tri_fwd) + differing_words(bwd, tri_bwd),
                          "nonfinite": nonfinite(fwd) + nonfinite(bwd)}
                good = (exact["fwd_words"] == 0 and exact["dgrad_words"] == 0 and checks["nonfinite"] == 0
                        and max(checks["fused_vs_grouped_mm_rel_l2"].values()) <= 1e-2)
                ok = ok and good
                rec["per_bm"][bm] = {"ms": timings, "checks": checks, "ok": good}
            entry["calls"].append(rec)
        # offs with empty experts and sizes that are not multiples of BM
        bank = banks["down_proj"]
        weight = dequantize_fast(bank)
        gen = torch.Generator(device="cpu").manual_seed(0)
        counts = torch.randint(0, 300, (num_experts,), generator=gen)
        counts[::7] = 0
        offs = torch.cumsum(counts, 0).to(torch.int32).to(device)
        xs = torch.randn(int(counts.sum()), bank.in_features, dtype=torch.bfloat16, device=device)
        ragged = {}
        for bm in (64, 128):
            os.environ["QD_FUSED_BM"] = str(bm)
            ragged[bm] = rel_l2(fused_mm(xs, bank, offs), F.grouped_mm(xs, weight.transpose(1, 2), offs=offs))
            ok = ok and ragged[bm] <= 1e-2
        entry["ragged_rel_l2"] = ragged
        report["block_m"][fmt] = min(sums, key=sums.get)
        entry["fused_fwd_plus_dgrad_ms_per_bm"] = sums
        report["formats"][fmt] = entry
    if calls:
        name, xx, offs = calls[0]
        weight = dequantize_fast(banks[name])
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            F.grouped_mm(xx, weight.transpose(1, 2), offs=offs.to(torch.int32))
            torch.cuda.synchronize()
        kernels = {}
        for event in prof.events():
            if event.device_type == torch.autograd.DeviceType.CUDA:
                kernels[event.name] = kernels.get(event.name, 0) + 1
        report["grouped_mm_kernels"] = sorted(kernels.items(), key=lambda kv: -kv[1])[:8]
    report["ok"] = ok
    _write(out / "fusedcheck.json", report)
    if not ok:
        raise SystemExit("fused kernel: control failed")
    return report


def stage_fusedsummary(out: Path) -> dict:
    """Table of the arms measured at this point: checkpointed call time, overhead against A_release, phases,
    memory, gap to the fp64 reference and validity; A/A through A_release_bis."""
    result = {"point": out.name, "formats": {}}
    for fmt in FORMATS:
        arms_dir = out / fmt / "arms"
        recs = {p.stem: json.loads(p.read_text()) for p in sorted(arms_dir.glob("*.json"))}
        tens = {p.stem: torch.load(p) for p in arms_dir.glob("*.pt")}
        ref = torch.load(out / fmt / "ref.pt")
        a_med = recs["A_release"]["ckpt_call"]["wall"]["median"] if "A_release" in recs else float("nan")
        rows = {}
        for arm, rec in recs.items():
            wall = rec["ckpt_call"]["wall"]
            rows[arm] = {"ckpt_wall_ms": wall["median"], "p10": wall["p10"], "p90": wall["p90"],
                         "overhead_vs_A": wall["median"] / a_med - 1,
                         "phases_gpu_ms": {p: rec[p]["gpu"]["median"] for p in ("fwd_nograd", "fwd_grad", "bwd")},
                         "dequant_in_call_ms": rec["dequant_in_call_ms"]["median"],
                         "peak_delta_gib": rec["memory"]["peak_delta_bytes"] / GIB,
                         "resident_expert_gib": rec["memory"]["resident_expert_bytes"] / GIB,
                         "out_vs_ref_rel_l2": rel_l2(tens[arm]["out"], ref["out"]),
                         "dx_vs_ref_rel_l2": rel_l2(tens[arm]["dx"], ref["dx"]),
                         "words_vs_A_iso": (differing_words(tens[arm]["out"], tens["A_iso"]["out"])
                                            + differing_words(tens[arm]["dx"], tens["A_iso"]["dx"]))
                         if "A_iso" in tens else None,
                         "valid": _arm_valid(rec), "events": rec["events_check"][1]}
        aa = (abs(recs["A_release_bis"]["ckpt_call"]["wall"]["median"] - a_med) / a_med
              if "A_release_bis" in recs else None)
        result["formats"][fmt] = {"arms": rows, "aa_rel": aa}
    _write(out / "fused_summary.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["provenance", "capture", "parity", "fusedcheck", "arm", "verdict", "fusedsummary"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--seq", type=int)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--fmt", choices=FORMATS)
    parser.add_argument("--arm")
    parser.add_argument("--expected")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "provenance":
        result = stage_provenance(out, Path(args.expected))
    elif args.stage == "capture":
        result = stage_capture(out, args.seq, args.batch)
    elif args.stage == "parity":
        result = stage_parity(out)
    elif args.stage == "arm":
        result = stage_arm(out, args.fmt, args.arm)
    elif args.stage == "fusedcheck":
        result = stage_fusedcheck(out)
    elif args.stage == "fusedsummary":
        result = stage_fusedsummary(out)
    else:
        result = stage_verdict(out)
    print(json.dumps(result, indent=1, default=str)[-6000:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
