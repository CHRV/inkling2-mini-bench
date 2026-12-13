"""Inkling-2-Mini problems in the KernelBench style: each production unit, built alone from the config (without
loading the model), with inputs at the exact shapes of a point (shapes.py) and its calls per step.

The reference is the production code: the model's classes with Halo's patches (apply_inkling2_patches), and for the
MoE, Halo's functions (expert_gemm) in the order of EPMoELayer._grouped_expert_ffn. The weights are drawn at random
(fixed seed), frozen as in the row (LoRA only on the attention), at the row's dtype (bf16)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn as nn

from . import shapes

MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32, "int64": torch.int64, "int32": torch.int32}
_cfg = None


def config():
    """The release's text config (HF cache), or the class defaults, which are Mini's values."""
    global _cfg
    if _cfg is None:
        from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

        try:
            from transformers import AutoConfig

            full = AutoConfig.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
            _cfg = getattr(full, "text_config", full)
            _cfg._source = "release"
        except Exception as exc:  # noqa: BLE001
            _cfg = Inkling2LoopTextConfig()
            _cfg._source = f"defaults ({type(exc).__name__})"
        _cfg._attn_implementation = "eager"
    return _cfg


def modeling():
    from halo.models.families.inkling2 import apply_inkling2_patches
    from transformers.models.inkling2_loop import modeling_inkling2_loop as m

    apply_inkling2_patches()
    return m


@dataclass
class Case:
    """One site (or several sites of the same shape, calls summed) of a unit at a point."""

    unit: str
    sig: str
    roles: list[str]
    calls: dict
    ref: Callable  # production callable
    module: nn.Module | None  # holder of the reference's parameters (the solution may read them)
    make_inputs: Callable[[int], tuple[list, dict]]  # seed -> (args, kwargs)
    flops: Callable[[list], tuple[float, float]] = lambda args: (0.0, 0.0)  # (fwd, bwd) in FLOP
    meta: dict = field(default_factory=dict)


def _rand(shape, dtype, device, gen, std=1.0, grad=True):
    t = torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * std
    return t.to(dtype).requires_grad_(grad and dtype.is_floating_point)


def _gen(device, seed):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return g


def _frozen(module: nn.Module, device, dtype=torch.bfloat16, seed: int = 1234) -> nn.Module:
    """Weights drawn on the GPU (the experts are 2 GB), at the row's dtype, without gradient."""
    module = module.to(device=device, dtype=dtype)
    g = _gen(device, seed)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=g, device=device, dtype=torch.float32).to(dtype) / math.sqrt(p.shape[-1]))
    module.requires_grad_(False)
    return module


BUILDERS: dict[str, Callable] = {}


def builder(unit):
    def deco(fn):
        BUILDERS[unit] = fn
        return fn

    return deco


@builder("rmsnorm_unweighted")
def _rmsnorm(site, device):
    m, cfg = modeling(), config()
    eps = cfg.rms_norm_eps if site.role.endswith("message_gate.norm") else 1e-6
    a = site.args[0]
    mod = m.Inkling2LoopUnweightedRMSNorm(eps).to(device)
    return (eps,), mod, mod, lambda seed: ([_rand(a.shape, DTYPES[a.dtype], device, _gen(device, seed))], {})


@builder("rmsnorm_weighted")
def _rmsnorm_weighted(site, device):
    """Inkling2LoopRMSNorm as Halo installs it for the row (Liger, native kernel, gemma mode: weight multiplied in
    fp32 before the return to the input dtype), frozen bf16 weight drawn around 1."""
    from halo.model_loading.liger.fused_modules import _native_rms_norm_class

    m, cfg = modeling(), config()
    a = site.args[0]
    cls = _native_rms_norm_class(m.Inkling2LoopRMSNorm, casting_mode="gemma")
    mod = _frozen(cls(a.shape[-1], cfg.rms_norm_eps), device)
    with torch.no_grad():
        mod.weight.normal_(1.0, 0.1, generator=_gen(device, 11))
    return (cfg.rms_norm_eps,), mod, mod, lambda seed: ([_rand(a.shape, DTYPES[a.dtype], device, _gen(device, seed))], {})


@builder("moe_swiglu_softcap")
def _glu(site, device):
    if len([a for a in site.args if a.shape]) != 1:
        return None  # the (gate, up) site is the inner call of the packed site: counted once
    m, cfg = modeling(), config()
    act = m.Inkling2LoopSoftcappedSwiGLU(cfg).to(device)

    def ref(gate_up):  # EPMoELayer._glu_combine_packed with Inkling's latch (act_fn.forward)
        gate, up = gate_up.chunk(2, dim=-1)
        return act(gate, up)

    a = site.args[0]
    return (), ref, act, lambda seed: ([_rand(a.shape, DTYPES[a.dtype], device, _gen(device, seed), std=2.0)], {})


class _ExpertFFN(nn.Module):
    """Inkling's EPMoELayer._grouped_expert_ffn at EP1: fused gate_up [E, H, 2I], down [E, I, H], bf16, frozen."""

    def __init__(self, cfg, act):
        super().__init__()
        e, h, i = cfg.n_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(e, h, 2 * i))
        self.down_proj = nn.Parameter(torch.empty(e, i, h))
        self.act = act

    def forward(self, sorted_tokens, offs, sorted_expert_ids):
        from halo.kernels.expert_gemm import expert_gemm

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gate_up = expert_gemm(sorted_tokens, self.gate_up_proj.to(torch.bfloat16), offs=offs, lowp=None)
            gate, up = gate_up.chunk(2, dim=-1)
            return expert_gemm(self.act(gate, up), self.down_proj.to(torch.bfloat16), offs=offs, lowp=None)


def routing_counts(tokens: int, experts: int, top_k: int, device, seed: int, skew: float = 0.0) -> torch.Tensor:
    """Tokens per expert: each token picks top_k distinct experts; skew > 0 draws Zipf(skew) scores."""
    g = _gen(device, seed)
    scores = torch.rand(tokens, experts, generator=g, device=device)
    if skew > 0:
        scores = scores * (torch.arange(1, experts + 1, device=device, dtype=torch.float32) ** -skew)[torch.randperm(experts, generator=g, device=device)]
    picks = scores.topk(top_k, dim=-1).indices
    return torch.bincount(picks.flatten(), minlength=experts)


@builder("moe_experts_swiglu")
def _experts(site, device, skew: float = 0.0):
    m, cfg = modeling(), config()
    mod = _frozen(_ExpertFFN(cfg, m.Inkling2LoopSoftcappedSwiGLU(cfg)), device)
    rows = site.args[0].shape[0]
    e, h, i, k = cfg.n_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts_per_tok

    def make(seed):
        counts = routing_counts(rows // k, e, k, device, seed, skew)
        offs = torch.cumsum(counts, 0).to(torch.int32)
        ids = torch.repeat_interleave(torch.arange(e, device=device), counts)
        return [_rand((rows, h), torch.bfloat16, device, _gen(device, seed)), offs, ids], {}

    def flops(args):
        f = 2.0 * rows * h * 2 * i + 2.0 * rows * i * h
        return f, f  # frozen experts: only the input gradient, as many FLOPs as the forward

    return (skew,), mod, mod, make, flops


@builder("message_gate")
def _message_gate(site, device):
    m, cfg = modeling(), config()
    mod = _frozen(m.Inkling2LoopMessageGate(cfg), device)
    a, b = site.args[0], site.args[1]
    return (), mod, mod, lambda seed: (
        [_rand(a.shape, DTYPES[a.dtype], device, _gen(device, seed)), _rand(b.shape, DTYPES[b.dtype], device, _gen(device, seed + 1))], {})


@builder("attn_residual")
def _attn_residual(site, device):
    m, cfg = modeling(), config()
    queries = 3 if site.layer_kind.startswith("Full") and site.role.endswith("attention_input") else 1
    mod = _frozen(m.Inkling2LoopBlockAttentionResidual(cfg, num_queries=queries), device)
    a, b = site.args[0], site.args[1]
    return (queries,), mod, mod, lambda seed: (
        [_rand(a.shape, DTYPES[a.dtype], device, _gen(device, seed)), _rand(b.shape, DTYPES[b.dtype], device, _gen(device, seed + 1))], {})


@builder("head_softcap")
def _head_softcap(site, device):
    m, cfg = modeling(), config()
    mod = m.Inkling2LoopSoftcap(cfg.final_logit_softcapping).to(device)
    a = site.args[0]
    return (), mod, mod, lambda seed: ([_rand(a.shape, DTYPES[a.dtype], device, _gen(device, seed), std=8.0)], {})


def _attn_core(site, device, window):
    """Production inkling2_relative_flex_attention (compiled FlexAttention, relative bias in score_mod, sinks through
    the lse). position_bias is drawn in the layout that the relative-logits patch emits ([B, Q, H, E] transposed):
    the compiled graph guards on the strides. All inputs carry a gradient, as under LoRA (q/k/v, bias)."""
    from halo.models.attention.inkling2_relative_flex import inkling2_relative_flex_attention

    cfg = config()
    q, k, v = (a for a in site.args if a.key in ("1", "2", "3"))
    pb = next(a for a in site.args if a.key == "position_bias")
    sk = next(a for a in site.args if a.key == "sinks")
    b, h, s, d = q.shape
    extent = pb.shape[-1]
    scaling = cfg.head_dim ** -0.5
    position_ids = torch.arange(s, device=device).unsqueeze(0)

    def ref(query, key, value, position_bias_bqhe, sinks):
        out, _ = inkling2_relative_flex_attention(
            None, query, key, value, None, scaling, sliding_window=window,
            position_bias=position_bias_bqhe.transpose(1, 2), sinks=sinks, position_ids=position_ids)
        return out

    ref.window, ref.scaling, ref.position_ids = window, scaling, position_ids  # for the solutions that rewrite the call

    def dense64(query, key, value, position_bias_bqhe, sinks):
        """Gate referee: the same attention in fp64, dense, head by head (checkpoint: one head alive at a time)."""
        from torch.utils.checkpoint import checkpoint

        bb, hh, tt, _ = query.shape
        g = hh // key.shape[1]
        pos = torch.arange(tt, device=query.device)
        dist = pos[:, None] - pos[None, :]
        valid = (dist >= 0) & ((dist < window) if window else torch.ones_like(dist, dtype=torch.bool))
        in_band = (dist >= 0) & (dist < extent)
        idx = dist.clamp(0, extent - 1).unsqueeze(0).expand(bb, tt, tt)

        def one(qh, kh, vh, pbh, sk):
            s = qh @ kh.transpose(-1, -2) * scaling
            s = s + torch.where(in_band, torch.gather(pbh, -1, idx), torch.zeros((), dtype=s.dtype, device=s.device))
            s = torch.where(valid, s, torch.full((), float("-inf"), dtype=s.dtype, device=s.device))
            lse = torch.logsumexp(s, -1)
            return (torch.softmax(s, -1) @ vh) * torch.sigmoid(lse - sk)[..., None]

        heads = [checkpoint(one, query[:, x], key[:, x // g], value[:, x // g], position_bias_bqhe[:, :, x],
                            sinks[:, x, :, 0], use_reentrant=False) for x in range(hh)]
        return torch.stack(heads, 1).transpose(1, 2)

    ref.fp64 = dense64

    def make(seed):
        g = _gen(device, seed)
        return [_rand(q.shape, torch.bfloat16, device, g), _rand(k.shape, torch.bfloat16, device, g),
                _rand(v.shape, torch.bfloat16, device, g), _rand((b, s, h, extent), torch.bfloat16, device, g),
                _rand(sk.shape, torch.bfloat16, device, g)], {}

    def flops(args):
        reach = min(window or s, s) if window else s / 2
        f = 4.0 * b * h * s * reach * d
        return f, 2.5 * f

    return (window,), ref, None, make, flops


@builder("attn_core_local")
def _attn_core_local(site, device):
    return _attn_core(site, device, config().sliding_window_size)


@builder("attn_core_full")
def _attn_core_full(site, device):
    return _attn_core(site, device, None)



@builder("l2clip_logscale")
def _l2clip(site, device):
    """ScaledL2Clip (windowed layers; q, k and relative bias) or LogScaledL2Clip (full layers; q and relative
    bias). scale at 1 (its initialization) and inputs of std 2: a head's norm falls near the threshold, about
    half the heads are clipped. The nested .l2_clip and .log_scale sites are counted in their parent."""
    m, cfg = modeling(), config()
    x = site.args[0]
    heads, dim = x.shape[-2], x.shape[-1]
    thr = cfg.rel_l2_clip_threshold if "relative_position_bias" in site.role else cfg.qk_l2_clip_threshold
    logscaled = site.layer_kind.startswith("Full") and "k_proj" not in site.role
    mod = (m.Inkling2LoopLogScaledL2Clip(cfg, heads, dim, thr) if logscaled else m.Inkling2LoopScaledL2Clip(heads, dim, thr))
    mod = mod.to(device=device, dtype=torch.bfloat16).requires_grad_(False)
    with_pos = any(a.key == "1" for a in site.args)
    seq = x.shape[1]

    def make(seed):
        args = [_rand(x.shape, torch.bfloat16, device, _gen(device, seed), std=2.0)]
        if with_pos:
            args.append(torch.arange(seq, device=device).unsqueeze(0))
        return args, {}

    return (logscaled, with_pos), mod, mod, make



@builder("short_conv")
def _short_conv(site, device):
    """ShortConvolution (causal size-K kernel per channel, residual, / sqrt(K + 1)): after attention and after the MLP
    (2304 channels), or on k and v of the windowed layers (1024 channels, dynamic input ignored but passed)."""
    m, cfg = modeling(), config()
    x = site.args[0]
    channels = x.shape[-1]
    mod = _frozen(m.Inkling2LoopShortConvolution(channels, cfg.conv_kernel_size, layer_idx=0, conv_idx=0), device)
    dyn = next((a for a in site.args if a.key == "1"), None)

    def make(seed):
        args = [_rand(x.shape, torch.bfloat16, device, _gen(device, seed))]
        if dyn is not None:
            args.append(_rand(dyn.shape, torch.bfloat16, device, _gen(device, seed + 1), grad=False))
        return args, {}

    return (channels, dyn is not None), mod, mod, make


@builder("dyn_kv_conv")
def _dyn_kv_conv(site, device):
    """DynamicShortConvolution of the full layers (k and v): static taps per channel + per-token taps projected from
    the dynamic input, shared within each kv head."""
    m, cfg = modeling(), config()
    x, dyn = site.args[0], site.args[1]
    mod = _frozen(m.Inkling2LoopDynamicShortConvolution(x.shape[-1], dyn.shape[-1], cfg.num_key_value_heads,
                                                       cfg.conv_kernel_size, layer_idx=0, conv_idx=0), device)
    return (), mod, mod, lambda seed: ([_rand(x.shape, torch.bfloat16, device, _gen(device, seed)),
                                        _rand(dyn.shape, torch.bfloat16, device, _gen(device, seed + 1))], {})



class _LoraHost(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)


def _lora_linear(site, device, rank: int = 16):
    """The row's PEFT lora.Linear layer (r 16, alpha 32, dropout 0) around a .linear projection frozen in bf16,
    built by get_peft_model as in Halo. The lora_A and lora_B adapters in bf16 as in the real step (read off the
    installed model: base, A and B all bf16); get_peft_model alone would cast them back up to fp32, hence the conversion
    afterwards. lora_B drawn at random N(0, 0.02) in fp32 then converted (PEFT sets it to zero) so that the LoRA path
    counts in the output and the gradients. Rank via --rank (alpha = 2 r, scaling 2)."""
    from peft import LoraConfig, get_peft_model

    cfg = config()
    x = site.args[0]
    in_f = x.shape[-1]
    out_f = {"q_proj": cfg.num_attention_heads * cfg.head_dim, "k_proj": cfg.num_key_value_heads * cfg.head_dim,
             "v_proj": cfg.num_key_value_heads * cfg.head_dim, "relative_position_bias": cfg.num_attention_heads * cfg.d_rel,
             "o_proj": cfg.hidden_size}[site.role.split(".")[-2]]
    host = _frozen(_LoraHost(in_f, out_f), device)
    peft_model = get_peft_model(host, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, target_modules=["linear"]))
    lin = peft_model.base_model.model.linear
    with torch.no_grad():
        lin.lora_B["default"].weight.normal_(0.0, 0.02, generator=_gen(device, 7))
    lin.lora_A["default"].to(torch.bfloat16)
    lin.lora_B["default"].to(torch.bfloat16)
    return (out_f, rank), lin, lin, lambda seed: ([_rand(x.shape, torch.bfloat16, device, _gen(device, seed))], {})


for _unit in ("proj_lora_q", "proj_lora_k", "proj_lora_v", "proj_lora_rel", "proj_lora_o"):
    BUILDERS[_unit] = _lora_linear



@builder("message_read")
def _message_read(site, device):
    """MessageAttentionResidual (Halo's _message_attention_residual_forward patch): 4 queries per looped layer over the
    block states of the previous pass; looped layer index 0 (the cost does not depend on the index)."""
    m, cfg = modeling(), config()
    mod = _frozen(m.Inkling2LoopMessageAttentionResidual(cfg), device)
    a, b = site.args[0], site.args[1]
    return (), mod, mod, lambda seed: (
        [_rand(a.shape, DTYPES[a.dtype], device, _gen(device, seed)), _rand(b.shape, DTYPES[b.dtype], device, _gen(device, seed + 1)), 0], {})


def _memo(make):
    """GPU cache of the inputs: a seed is drawn once, then served again (the server and snapshot keep them too)."""
    cache: dict = {}

    def get(seed: int):
        if seed not in cache:
            cache[seed] = make(seed)
        return cache[seed]

    get.cache = cache
    return get


def _site_key(unit: str, site, opts: dict):
    """What distinguishes two sites of the same shape at construction; None: site to skip."""
    if unit == "rmsnorm_unweighted":
        return (config().rms_norm_eps if site.role.endswith("message_gate.norm") else 1e-6,)
    if unit == "moe_swiglu_softcap":
        return () if len([a for a in site.args if a.shape]) == 1 else None
    if unit == "moe_experts_swiglu":
        return (opts.get("skew", 0.0),)
    if unit == "attn_residual":
        return (3 if site.layer_kind.startswith("Full") and site.role.endswith("attention_input") else 1,)
    if unit.startswith("proj_lora"):
        return (opts.get("rank", 16),)
    if unit == "short_conv":
        return (site.args[0].shape[-1], any(a.key == "1" for a in site.args))
    if unit == "l2clip_logscale":
        if site.role.endswith((".l2_clip", ".log_scale")):
            return None  # inner call of LogScaledL2Clip, counted in its parent
        return (site.layer_kind.startswith("Full") and "k_proj" not in site.role, any(a.key == "1" for a in site.args))
    return ()


def cases(unit: str, point: str, device, **opts) -> list[Case]:
    """The cases of a unit at a point; sites of the same shape and construction are merged (calls summed)."""
    if unit not in BUILDERS:
        raise KeyError(f"no problem for {unit!r}; available: {sorted(BUILDERS)}")
    merged: dict[tuple, Case] = {}
    for site in shapes.sites(point, unit):
        extra = _site_key(unit, site, opts)
        if extra is None:
            continue
        key = (site.sig, extra)
        if key not in merged:
            built = BUILDERS[unit](site, device, **{k: v for k, v in opts.items() if v is not None})
            _, ref, module, make = built[:4]
            flops = built[4] if len(built) > 4 else (lambda args: (0.0, 0.0))
        if key in merged:
            c = merged[key]
            c.roles.append(f"{site.role} [{site.layer_kind}]")
            for k, v in site.calls.items():
                c.calls[k] += v
            continue
        merged[key] = Case(unit, site.sig, [f"{site.role} [{site.layer_kind}]"], dict(site.calls), ref, module, _memo(make), flops)
    return list(merged.values())
