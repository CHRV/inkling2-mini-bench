"""Installs the inkbench solutions into the real step of the row (kit_run.py units --install inkbench.install:install).

Only on leaf sub-modules of production (never on a checkpointed layer: a replaced forward on the layer would cut its
checkpoint without an error); attention through its transformers registry entry. Every call outside the measured case
(cache, mask, packed documents, unexpected dtype) falls back to the original method. INKBENCH_INSTALL selects the units
(all of UNITS by default; "glu_compiled" is a control to request by name). install(model) returns the list of functions
that undo the installation."""

import functools
import inspect
import os
import types
from collections import Counter

import torch
import torch.nn.functional as F

from inkbench import aot

UNITS = ("glu", "attnres", "msgread", "msggate", "l2clip", "shortconv", "dynconv", "lora", "attention", "optim", "head",
         "rmsnorm", "attnblock", "router")
# Flex backward tiles measured on SM90 (inkbench, H100); Halo keeps its own elsewhere.
FLEX_BWD_SM90 = {"BLOCK_M1": 32, "BLOCK_N1": 128, "BLOCK_M2": 128, "BLOCK_N2": 32}

_compile = aot.compile_kernel


@functools.cache
def _compile_memo(fn, sig, const, arch, num_warps, num_stages, divisible):
    return _compile(fn, dict(sig), dict(const), arch=arch, num_warps=num_warps, num_stages=num_stages,
                    divisible=divisible)


def _compile_cached(fn, signature, constexprs, *, arch=None, num_warps=4, num_stages=2, divisible=()):
    """One compilation (or disk-cache read) per set of constants, shared by all instances."""
    return _compile_memo(fn, tuple(signature.items()), tuple(constexprs.items()), arch, num_warps, num_stages,
                         tuple(divisible))


aot.compile_kernel = _compile_cached


def _text_config(model):
    for m in model.modules():
        cfg = getattr(m, "config", None)
        if cfg is not None and type(cfg).__name__.endswith("TextConfig"):
            return cfg
    raise RuntimeError("no Inkling 2 text config in the model")


def _ctx(module, cfg):
    return types.SimpleNamespace(case=types.SimpleNamespace(module=module), config=cfg, point=None, arch=None,
                                 artifacts={}, unit=None)


def _describe(m):
    params = ", ".join(f"{n}:{str(p.dtype).replace('torch.', '')}{'*' if p.requires_grad else ''}"
                       for n, p in m.named_parameters(recurse=False))
    return f"{type(m).__name__}({params})"


def _set_forward(m, name, fn, undo):
    """Sets fn on the instance; the undo restores what was there (Halo sometimes binds its own forward to the
    instance)."""
    had, prev = name in m.__dict__, m.__dict__.get(name)
    m.__dict__[name] = fn
    undo.append(lambda m=m, name=name, had=had, prev=prev: m.__dict__.__setitem__(name, prev) if had
                else m.__dict__.pop(name, None))


def install(model):
    """Installs the units of INKBENCH_INSTALL; prints the targets (class, dtypes, * = trainable) per unit."""
    from inkbench.solutions import (attnres_triton, dynconv_triton, glu_triton, l2clip_triton, lora_bf16_cublas,
                                    lora_triton, msggate_hybrid, msgread_triton, rmsnorm_triton, shortconv_triton)

    wanted = [u for u in os.environ.get("INKBENCH_INSTALL", ",".join(UNITS)).split(",") if u]  # "none": base vs base
    cfg = _text_config(model)
    undo, seen, skipped = [], Counter(), Counter()
    kinds = {}
    names = {m: n for n, m in model.named_modules()}

    def note(unit, m):
        seen[unit] += 1
        kinds.setdefault(unit, Counter())[_describe(m)] += 1

    for m in model.modules():
        cls = type(m).__name__
        name = names.get(m, "")
        try:
            if "glu" in wanted and hasattr(type(m), "_glu_combine_packed"):
                fn, orig = glu_triton.build(None, _ctx(m, cfg)), m._glu_combine_packed

                def glu(gate_up, fn=fn, orig=orig):
                    return fn(gate_up) if gate_up.dtype == torch.bfloat16 and gate_up.dim() == 2 else orig(gate_up)

                _set_forward(m, "_glu_combine_packed", glu, undo)
                note("glu", m)
            elif "glu_compiled" in wanted and hasattr(type(m), "_glu_combine_packed"):
                # A control, not a solution: Halo's GLU through Inductor (other rounding, same computation), to see
                # what gradient gap a legitimate variant gives in the real step.
                _set_forward(m, "_glu_combine_packed", torch.compile(m._glu_combine_packed, dynamic=True), undo)
                note("glu_compiled", m)
            elif "rmsnorm" in wanted and cls == "Inkling2LoopRMSNorm" and getattr(m, "native_rms_casting_mode", None) == "gemma":
                orig = m.forward
                fn = rmsnorm_triton.build(orig, _ctx(m, cfg))

                def rmsnorm(hidden_states, fn=fn):
                    return fn(hidden_states)

                _set_forward(m, "forward", rmsnorm, undo)
                note("rmsnorm", m)
            elif "attnres" in wanted and cls == "Inkling2LoopBlockAttentionResidual":
                fn, orig = attnres_triton.build(None, _ctx(m, cfg)), m.forward

                def attnres(block_states, partial_block_states, fn=fn, orig=orig):
                    if block_states.dtype != torch.bfloat16 or partial_block_states.dtype not in (torch.bfloat16, torch.float32):
                        return orig(block_states, partial_block_states)
                    return fn(block_states, partial_block_states)

                _set_forward(m, "forward", attnres, undo)
                note("attnres", m)
            elif "msgread" in wanted and cls == "Inkling2LoopMessageAttentionResidual":
                fn, orig = msgread_triton.build(None, _ctx(m, cfg)), m.forward

                def msgread(block_states, partial_block_states, loop_layer_idx, fn=fn, orig=orig):
                    if block_states.dtype != torch.bfloat16 or partial_block_states.dtype not in (torch.bfloat16, torch.float32):
                        return orig(block_states, partial_block_states, loop_layer_idx)
                    return fn(block_states, partial_block_states, loop_layer_idx)

                _set_forward(m, "forward", msgread, undo)
                note("msgread", m)
            elif "msggate" in wanted and cls == "Inkling2LoopMessageGate":
                fn, orig = msggate_hybrid.build(None, _ctx(m, cfg)), m.forward

                def msggate(hidden_states, message, fn=fn, orig=orig):
                    if hidden_states.dtype != torch.float32 or message.dtype != torch.float32:
                        return orig(hidden_states, message)
                    return fn(hidden_states, message)

                _set_forward(m, "forward", msggate, undo)
                note("msggate", m)
            elif "l2clip" in wanted and cls in ("Inkling2LoopScaledL2Clip", "Inkling2LoopLogScaledL2Clip",
                                                "Inkling2LoopL2Clip") and not name.endswith(".l2_clip"):
                fn, orig = l2clip_triton.build(None, _ctx(m, cfg)), m.forward

                def l2clip(hidden_states, position_ids=None, fn=fn, orig=orig, logscaled=cls.startswith("Inkling2LoopLog")):
                    if hidden_states.dtype != torch.bfloat16 or hidden_states.dim() != 4 or (logscaled and position_ids is None):
                        return orig(hidden_states, position_ids) if position_ids is not None else orig(hidden_states)
                    return fn(hidden_states, position_ids)

                _set_forward(m, "forward", l2clip, undo)
                note("l2clip", m)
            elif cls in ("Inkling2LoopShortConvolution", "Inkling2LoopDynamicShortConvolution") and (
                    ("shortconv" in wanted and cls.endswith("LoopShortConvolution"))
                    or ("dynconv" in wanted and "Dynamic" in cls)):
                from halo.models.families.inkling2 import layer_crossing_taps

                dynamic = "Dynamic" in cls
                fn = (dynconv_triton if dynamic else shortconv_triton).build(None, _ctx(m, cfg))
                orig = m.forward

                def conv(hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, fn=fn, orig=orig,
                         m=m, dynamic=dynamic, **kwargs):
                    if (cache is not None or conv_mask is not None or kwargs.get("seq_idx") is not None
                            or hidden_states.dtype != torch.bfloat16 or layer_crossing_taps(m, hidden_states)):
                        return orig(hidden_states, dynamic_input, cache=cache, conv_mask=conv_mask,
                                    cache_offset=cache_offset, **kwargs)
                    return fn(hidden_states, dynamic_input)

                _set_forward(m, "forward", conv, undo)
                note("dynconv" if dynamic else "shortconv", m)
        except ValueError as exc:  # cases the solution refuses (dtype, trained weights): production keeps the original
            skipped[f"{cls}: {exc}"] += 1

    if "lora" in wanted:
        from peft.tuners.lora.layer import Linear as LoraLinear

        for m in model.modules():
            if not isinstance(m, LoraLinear):
                continue
            try:  # bf16 adapters (the row): cuBLAS plan; fp32 adapters: bf16x3 Triton kernels
                try:
                    fn = lora_bf16_cublas.build(None, _ctx(m, cfg))
                except ValueError:
                    fn = lora_triton.build(None, _ctx(m, cfg))
            except ValueError as exc:
                a_w, b_w = m.lora_A["default"].weight, m.lora_B["default"].weight
                skipped[f"lora (A {a_w.dtype}, B {b_w.dtype}, base {m.base_layer.weight.dtype}): {exc}"] += 1
                continue
            orig = m.forward

            def lora(x, *args, fn=fn, orig=orig, m=m, **kwargs):
                if (args or kwargs or m.disable_adapters or m.merged or list(m.active_adapters) != ["default"]
                        or x.dtype != torch.bfloat16 or not isinstance(m.lora_dropout["default"], torch.nn.Identity)):
                    return orig(x, *args, **kwargs)
                return fn(x)

            _set_forward(m, "forward", lora, undo)
            note("lora", m)

    if "attention" in wanted:
        undo += _install_attention(seen, cfg)
    if "attnblock" in wanted:
        undo += _install_attention_block(model, seen)
    if "router" in wanted:
        undo += _install_router(model, seen)
    if "optim" in wanted:
        undo += _install_optim(seen)
    if "head" in wanted:
        undo += _install_head(model, seen)

    for unit in wanted:
        print(f"[inkbench.install] {unit}: {seen[unit]} instance(s)", flush=True)
        for kind, n in (kinds.get(unit) or {}).items():
            print(f"    {n} x {kind}", flush=True)
    for why, n in skipped.items():
        print(f"[inkbench.install] left to production: {n} x {why}", flush=True)
    return undo


class _PaddedHead(torch.autograd.Function):
    """y = x W^T with W stored in a buffer [Vp, H], Vp a multiple of 8 (zero rows beyond V): the bf16 GEMM takes the
    sm90 kernels instead of the path off a multiple of 8; the output is the view [.., :V]. Frozen weight (no dW)."""

    @staticmethod
    def forward(c, x, weight_padded, vocab):
        x2 = x.reshape(-1, x.shape[-1])
        out = torch.mm(x2, weight_padded.t())
        c.save_for_backward(weight_padded)
        c.vocab, c.shape = vocab, x.shape
        return out[:, :vocab].view(*x.shape[:-1], vocab)

    @staticmethod
    def backward(c, dy):
        (weight_padded,) = c.saved_tensors
        dy2 = dy.reshape(-1, c.vocab)
        dyp = torch.empty(dy2.shape[0], weight_padded.shape[0], dtype=dy.dtype, device=dy.device)
        dyp[:, : c.vocab].copy_(dy2)
        dyp[:, c.vocab:].zero_()
        return torch.mm(dyp, weight_padded).view(c.shape), None, None


def _install_head(model, seen):
    """lm_head with a vocabulary that is not a multiple of 8, frozen, without bias: the weight is copied into a buffer
    padded to a multiple of 8 (the Parameter becomes the view [:V] of the buffer, no extra memory), forward by
    _PaddedHead."""
    undo = []
    for name, m in model.named_modules():
        w = getattr(m, "weight", None)
        if (not name.endswith("lm_head") or not isinstance(m, torch.nn.Linear) or m.bias is not None or w is None
                or w.requires_grad or w.dtype != torch.bfloat16 or w.shape[0] % 8 == 0):
            continue
        vocab, hidden = w.shape
        padded = torch.zeros((vocab + 7) // 8 * 8, hidden, dtype=w.dtype, device=w.device)
        padded[:vocab].copy_(w.data)
        w.data = padded[:vocab]  # same values, contiguous; the old storage is freed

        def fwd(x, m=m, padded=padded, vocab=vocab):
            if x.dtype != torch.bfloat16:
                return torch.nn.functional.linear(x, m.weight)
            return _PaddedHead.apply(x, padded, vocab)

        _set_forward(m, "forward", fwd, undo)  # the [:V] view stays in place: same values for the base
        seen["head"] += 1
    return undo


def _install_optim(seen):
    """AdamWBF16: multi-tensor launch (up to 256 tensors per kernel) also on SM90, which Halo reserves for
    SM100/103; same kernel, same seed per tensor, hence the same updates as a per-tensor launch."""
    import halo.optimizers.adamw_bf16 as adamw

    saved = adamw._MULTI_TENSOR_LAUNCH_CAPABILITIES
    if torch.cuda.get_device_capability() == (9, 0):
        adamw._MULTI_TENSOR_LAUNCH_CAPABILITIES = saved | {(9, 0)}
        adamw._tensors_per_launch.cache_clear()
        seen["optim"] += 1

    def restore():
        adamw._MULTI_TENSOR_LAUNCH_CAPABILITIES = saved
        adamw._tensors_per_launch.cache_clear()

    return [restore]


def _split_bf16(x):
    """x fp32 -> (hi, lo) bf16, x ≈ hi + lo to within 2^-16."""
    hi = x.to(torch.bfloat16)
    return hi, (x - hi.float()).to(torch.bfloat16)


def _split3_bf16(x):
    """x fp32 -> (hi, mid, lo) bf16, x ≈ hi + mid + lo to within 2^-24 (the 24 mantissa bits of fp32)."""
    hi = x.to(torch.bfloat16)
    rest = x - hi.float()
    mid = rest.to(torch.bfloat16)
    return hi, mid, (rest - mid.float()).to(torch.bfloat16)


def _router_pairs(n_w):
    """Pairs (piece of dl, piece of W) of the backward: dl in three pieces, W in n_w; products below 2^-24 omitted."""
    return [(i, j) for j in range(n_w) for i in range(3) if i + j <= 2]


class _RouterLogits(torch.autograd.Function):
    """logits = x Wᵀ in fp32, on tensor cores: W in bf16 pieces (W_hi, plus W_lo if W is not already bf16); x bf16
    taken as is, x fp32 split (bf16x3: the lo·lo product is omitted). The backward computes dx = dl W in a single GEMM,
    the pieces of dl and of W concatenated along K. cached: logits of the first forward (recompute). Frozen weight."""

    @staticmethod
    def forward(c, x, w_parts, w_cat, cached):
        c.w_cat, c.n_w, c.x_dtype = w_cat, len(w_parts), x.dtype
        if cached is not None:
            return cached.clone()  # a fresh output: returning the input as is would make it a view for autograd
        x2 = x.reshape(-1, x.shape[-1])
        x_parts = (x2,) if x2.dtype == torch.bfloat16 else _split_bf16(x2.float())
        out = None
        for i, xp in enumerate(x_parts):
            for j, wp in enumerate(w_parts):
                if i and j:
                    continue
                term = torch.mm(xp, wp.t(), out_dtype=torch.float32)
                out = term if out is None else out.add_(term)
        return out.view(*x.shape[:-1], w_parts[0].shape[0])

    @staticmethod
    def backward(c, dl):
        d_parts = _split3_bf16(dl.reshape(-1, dl.shape[-1]).float())
        d_cat = torch.cat([d_parts[i] for i, _ in _router_pairs(c.n_w)], dim=-1)  # matches w_cat, same pairs
        out_dtype = torch.bfloat16 if c.x_dtype == torch.bfloat16 else torch.float32
        dx = torch.mm(d_cat, c.w_cat, out_dtype=out_dtype)
        return dx.view(*dl.shape[:-1], dx.shape[-1]).to(c.x_dtype), None, None, None


def _install_router(model, seen):
    """fp32 router of Inkling's MoE layers (EPInkling2*MoELayer._router_logits: F.linear in fp32, SIMT kernel) turned
    into bf16x3 on tensor cores; logits of the first forward (no gradient, reentrant checkpoint) kept on a stack per
    layer and served again to the recompute, which visits the calls in reverse order. Stacks emptied at the start of
    each model forward. Frozen router weight, otherwise the original method."""
    undo, stacks, diffs = [], [], []
    verify = os.environ.get("INKBENCH_ROUTER_VERIFY") == "1"  # check: each served logit recomputed and compared
    for m in model.modules():
        if not hasattr(type(m), "_router_logits") or not type(m).__name__.startswith("EPInkling2"):
            continue
        w = m.gate.weight
        if w.requires_grad:
            continue
        w_hi, w_lo = _split_bf16(w.detach().float())
        w_parts = (w_hi, w_lo) if bool(w_lo.any()) else (w_hi,)
        seen[f"router_weight_{str(w.dtype).removeprefix('torch.')}_{'bf16x2' if len(w_parts) == 2 else 'exact_bf16'}"] += 1
        w_cat = torch.cat([w_parts[j] for _, j in _router_pairs(len(w_parts))], dim=0).contiguous()
        stack = []
        stacks.append(stack)
        orig = m._router_logits

        def router_logits(flat, m=m, w_parts=w_parts, w_cat=w_cat, stack=stack, orig=orig):
            x = m._router_input(flat)
            if not x.is_cuda:
                return orig(flat)
            with torch.amp.autocast("cuda", enabled=False):
                if not torch.is_grad_enabled():  # first forward of a checkpointed layer
                    logits = _RouterLogits.apply(x, w_parts, w_cat, None)
                    stack.append((tuple(x.shape), logits))
                    seen["router"] += 1
                    return logits
                cached = None
                if stack and stack[-1][0] == tuple(x.shape):
                    cached = stack.pop()[1]
                    seen["router_cached"] += 1
                    if verify:
                        fresh = _RouterLogits.apply(x.detach(), w_parts, w_cat, None)
                        diffs.append((fresh - cached).abs().max().item())
                return _RouterLogits.apply(x, w_parts, w_cat, cached)

        _set_forward(m, "_router_logits", router_logits, undo)

    def clear(module, args):
        for s in stacks:
            s.clear()

    handle = model.register_forward_pre_hook(clear)

    def report():
        handle.remove()
        kinds = {k: v for k, v in seen.items() if k.startswith("router_weight_")}
        print(f"[inkbench.install] router: weights {kinds}", flush=True)
        print(f"[inkbench.install] router: {len(stacks)} layer(s), {seen['router']} bf16x3 computation(s), "
              f"{seen['router_cached']} recompute(s) served from the cache", flush=True)
        if verify:
            print(f"[inkbench.install] router verify: {len(diffs)} served logits recomputed, "
                  f"{sum(d != 0 for d in diffs)} differing, max gap {max(diffs, default=0.0):.3e}", flush=True)

    return [report, *undo]


def _install_attention_block(model, seen):
    """Forward of the attention modules of Inkling-2-Mini (Sliding/Full): same sub-modules (projections, convolutions,
    l2clip, sink_proj, gate_proj, o_proj.linear); the sheared bias built from r and proj (shear_bias), the output gate
    in the kernel epilogue (attn_triton_v13). Outside the covered case (cache, mask, packed positions, dtype, trained
    proj, uncovered shape): the original forward. T not a multiple of 128: q, k, v, gate, sinks and r padded with zeros
    at the end of the row up to the next multiple (causal attention: no effect on the real rows; zero gradients on the
    added rows)."""
    from inkbench.solutions import attn_triton_v13 as a13
    from inkbench.solutions import shear_bias as sb

    undo, attn_kernels, shear_kernels = [], {}, {}
    for m in model.modules():
        if type(m).__name__ not in ("Inkling2LoopSlidingAttention", "Inkling2LoopFullAttention"):
            continue
        rb = m.relative_position_bias
        window, extent = m.sliding_window or 0, m.rel_extent
        heads, kv_heads, dim, d_rel = m.num_heads, m.num_key_value_heads, m.head_dim, rb.proj.shape[0]
        if (rb.proj.requires_grad or rb.proj.dtype != torch.bfloat16 or not a13.supports(extent, window, dim)
                or not sb.supports(extent, d_rel)):
            continue
        akey, skey = (heads, kv_heads, dim, extent, window), (heads, d_rel, extent)
        if akey not in attn_kernels:
            attn_kernels[akey] = a13._kernels(heads, kv_heads, dim, extent, window)
        if skey not in shear_kernels:
            shear_kernels[skey] = sb._kernels(heads, d_rel, extent)
        orig = m.forward
        forward = _fused_attention_forward(m, orig, attn_kernels[akey], shear_kernels[skey], seen)
        _set_forward(m, "forward", forward, undo)
        seen["attnblock_modules"] += 1

    def report():
        print(f"[inkbench.install] attnblock: {seen['attnblock_modules']} module(s), {seen['attnblock']} call(s) "
              f"through the fused forward (sheared bias from r, gate in the epilogue), of which "
              f"{seen['attnblock_padded']} padded to a multiple of 128, {seen['attnblock_fallback_dtype']} fallback(s) "
              f"for dtype", flush=True)

    return [report, *undo]


def _fused_attention_forward(m, orig, ak, sk, seen):
    """Fused forward of a Sliding/Full module; the arguments are read through the signature of the original forward
    (the full one puts key_hidden_states second, the sliding one sixth); any fallback calls it with the
    same arguments."""
    from inkbench.solutions import attn_triton_v13 as a13
    from inkbench.solutions import shear_bias as sb

    signature = inspect.signature(orig)
    heads, dim = m.num_heads, m.head_dim

    def forward(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        a = bound.arguments
        hidden_states = a["hidden_states"]
        extra = a.get("kwargs", {})
        pos = extra.get("position_ids")
        length = hidden_states.shape[1]
        if (a.get("cache") is not None or "past_key_values" in extra or a.get("attention_mask") is not None or pos is None
                or pos.shape[0] not in (1, hidden_states.shape[0]) or hidden_states.dtype != torch.bfloat16
                or (m.training and getattr(m, "attention_dropout", 0.0)) or not _plain_positions(pos, length)):
            return orig(*args, **kwargs)
        conv_mask, cache_offset = a.get("conv_mask"), a.get("cache_offset", 0)
        k_in = a.get("key_hidden_states")
        v_in = a.get("value_hidden_states")
        k_in = hidden_states if k_in is None else k_in
        v_in = hidden_states if v_in is None else v_in
        query = m.q_proj(hidden_states, pos)
        key = m.k_proj(k_in, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **extra)
        value = m.v_proj(v_in, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **extra)
        rb = m.relative_position_bias
        relative = rb.norm(rb.linear(hidden_states).view(*hidden_states.shape[:-1], rb.num_heads, -1), pos)
        sinks = m.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
        b = hidden_states.shape[0]
        gate = m.o_proj.gate_proj(hidden_states).view(b, length, heads, dim).transpose(1, 2)
        if any(x.dtype != torch.bfloat16 for x in (query, key, value, gate)):  # the kernels read raw bf16
            seen["attnblock_fallback_dtype"] += 1
            return orig(*args, **kwargs)
        seen["attnblock"] += 1
        pad = -length % 128
        if pad:  # zero tokens at the end of the row: causal, no real query sees them; outputs discarded
            query, key, value, gate, sinks = (F.pad(x, (0, 0, 0, pad)) for x in (query, key, value, gate, sinks))
            relative = F.pad(relative, (0, 0, 0, 0, 0, pad))
        with torch.autocast(hidden_states.device.type, enabled=False):
            sheared = sb.sheared_bias(sk, relative.to(torch.bfloat16), rb.proj)
            y = a13.attention(ak, query, key, value, sheared, sinks, gate, m.scaling)
        if pad:
            y = y[:, :, :length]
            seen["attnblock_padded"] += 1
        return m.o_proj.linear(y.transpose(1, 2).reshape(b, length, heads * dim)), None

    return forward


def _plain_positions(position_ids, length):
    """position_ids [1 or B, T] equals 0..T-1 on each row (no packed documents); one sync per tensor, memoized on it
    (the same tensor serves all the layers of a step)."""
    cached = getattr(position_ids, "_inkbench_plain", None)
    if cached is None:
        ref = torch.arange(length, device=position_ids.device, dtype=position_ids.dtype)
        cached = bool(torch.equal(position_ids, ref.expand_as(position_ids)))
        position_ids._inkbench_plain = cached
    return cached


def _install_attention(seen, cfg):
    """transformers registry: our Triton kernel (attn_triton_v12: TMA, sheared bias, q/k/v read through their strides,
    sinks in the epilogue) when the batch is a series of rows 0..T-1 without mask, T a multiple of 128, window from the
    config or full; otherwise a single flex call for the whole batch when the rows share position_ids and have no
    padding mask (FLEX_BWD_SM90 tiles on SM90); otherwise Halo's function."""
    from inkbench.solutions import attn_triton_v12 as attn_k

    import halo.models.attention.inkling2_relative_flex as flexmod
    from torch.nn.attention.flex_attention import AuxRequest, flex_attention
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    mapping = ALL_ATTENTION_FUNCTIONS._global_mapping
    orig = mapping[flexmod.INKLING2_RELATIVE_FLEX]
    sm90 = torch.cuda.get_device_capability()[0] == 9
    options = FLEX_BWD_SM90 if sm90 else flexmod._KERNEL_OPTIONS
    saved_options = flexmod._KERNEL_OPTIONS
    flexmod._KERNEL_OPTIONS = options

    def _flex(*args, **kwargs):
        return flex_attention(*args, **kwargs)

    compiled = torch.compile(_flex, dynamic=True)
    heads, kv_heads, dim, extent = attn_k._shape(cfg)
    triton_kernels = {w: attn_k._kernels(heads, kv_heads, dim, extent, w) for w in (cfg.sliding_window_size, 0)
                      if attn_k.supports(extent, w, dim)}

    def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, sliding_window=None,
                  position_bias=None, sinks=None, position_ids=None, **kwargs):
        length = query.shape[2]
        if (position_bias is None or sinks is None or key.shape[2] != length or attention_mask is not None or dropout
                or query.dtype == torch.float32 or length < flexmod._MIN_ROW_LENGTH
                or (position_ids is not None and position_ids.shape[0] != 1)
                or position_bias.shape != (query.shape[0], query.shape[1], length, position_bias.shape[-1])):
            return orig(module, query, key, value, attention_mask, scaling, dropout=dropout,
                        sliding_window=sliding_window, position_bias=position_bias, sinks=sinks,
                        position_ids=position_ids, **kwargs)
        if position_ids is None:
            position_ids = torch.arange(length, device=query.device).unsqueeze(0)
        window = sliding_window or 0
        if (window in triton_kernels and length % attn_k.SHEAR == 0 and query.dtype == torch.bfloat16
                and query.shape[1] == heads and key.shape[1] == kv_heads and query.shape[-1] == dim
                and position_bias.shape[-1] == extent and _plain_positions(position_ids, length)):
            seen["attention_triton"] += 1
            with torch.autocast(query.device.type, enabled=False):
                out = attn_k.attention(triton_kernels[window], query, key, value, position_bias.transpose(1, 2),
                                       sinks, scaling)
            return out.transpose(1, 2).contiguous(), None
        seen["attention"] += 1
        block_mask = flexmod._row_block_masks(position_ids, None, sliding_window, 1, length)[0]
        q, k, v = query.contiguous(), key.contiguous(), value.contiguous()
        records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, position_bias))
        if records_grad:
            q, k, v, position_bias = (t if t.requires_grad else t.detach().requires_grad_() for t in (q, k, v, position_bias))
        with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
            out, aux = compiled(q, k, v, score_mod=flexmod._relative_score_mod(position_bias), block_mask=block_mask,
                                scale=scaling, enable_gqa=k.shape[1] != q.shape[1], return_aux=AuxRequest(lse=True),
                                kernel_options=options)
        sink_share = torch.sigmoid(aux.lse - sinks.squeeze(-1).float())
        out = (out.float() * sink_share.unsqueeze(-1)).to(query.dtype)
        return out.transpose(1, 2).contiguous(), None

    mapping[flexmod.INKLING2_RELATIVE_FLEX] = attention

    def restore():
        mapping[flexmod.INKLING2_RELATIVE_FLEX] = orig
        flexmod._KERNEL_OPTIONS = saved_options
        print(f"[inkbench.install] attention: {seen['attention_triton']} call(s) through the Triton kernel, "
              f"{seen['attention']} through the single flex call path (backward tiles {options})", flush=True)

    return [restore]
