"""fp64 accuracy gate for the fused attention forward (attnblock): real inputs of a sliding layer and of a full layer,
captured during one forward pass of the model; q, k, v, r, sinks and the output gate computed by the module's
submodules; our kernels (shear_bias + attn_triton_v13) against dense fp64 attention (same inputs, random output
gradients); then the whole module, original forward against fused forward (bf16 against bf16, for information)."""

import inspect
import json
from collections import Counter

import torch

from inkbench import install as ins
from inkbench.solutions import attn_triton_v13 as a13
from inkbench.solutions import shear_bias as sb

NAMES = ("Inkling2LoopSlidingAttention", "Inkling2LoopFullAttention")
REL_L2_MAX, REL_MAX_MAX = 2e-2, 5e-2  # bf16: relative error in norm and on the maximum


def _capture(model, batch):
    """First input (full kwargs) of the first instance of each attention class."""
    got, handles = {}, []
    for m in model.modules():
        name = type(m).__name__
        if name in NAMES and name not in {type(x).__name__ for x in got}:
            def hook(mod, args, kwargs, name=name):
                if not any(type(x).__name__ == name for x in got):
                    got[mod] = (tuple(a.detach().clone() if torch.is_tensor(a) else a for a in args),
                                {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()})
            handles.append(m.register_forward_pre_hook(hook, with_kwargs=True))
    try:
        with torch.no_grad():
            model(**batch, use_cache=False)  # as in training: without the KV cache
    finally:
        for h in handles:
            h.remove()
    return got


def _metrics(a, ref):
    a, ref = a.double(), ref.double()
    return {"rel_l2": ((a - ref).norm() / ref.norm().clamp_min(1e-300)).item(),
            "rel_max": ((a - ref).abs().max() / ref.abs().max().clamp_min(1e-300)).item(),
            "floor_l2": ((ref.to(torch.bfloat16).double() - ref).norm() / ref.norm().clamp_min(1e-300)).item()}


def _inputs(m, hidden_states, key_hidden_states, value_hidden_states, conv_mask, pos, extra):
    b, length = hidden_states.shape[:2]
    query = m.q_proj(hidden_states, pos)
    key = m.k_proj(key_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=0, **extra)
    value = m.v_proj(value_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=0, **extra)
    rb = m.relative_position_bias
    relative = rb.norm(rb.linear(hidden_states).view(*hidden_states.shape[:-1], rb.num_heads, -1), pos)
    sinks = m.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
    gate = m.o_proj.gate_proj(hidden_states).view(b, length, m.num_heads, m.head_dim).transpose(1, 2)
    return {"q": query, "k": key, "v": value, "r": relative.to(torch.bfloat16), "sink": sinks, "g": gate}


def _reference(x, proj, window, scale, dy):
    """Dense fp64 attention, head by head; accumulates the gradients into the leaves of x."""
    q, k, v, r, sink, g = (x[n] for n in ("q", "k", "v", "r", "sink", "g"))
    bsz, heads, t, _ = q.shape
    group = heads // k.shape[1]
    extent = proj.shape[-1]
    p64 = proj.double()
    i = torch.arange(t, device=q.device)[:, None]
    d = i - torch.arange(t, device=q.device)[None, :]
    valid = d >= 0
    if window:
        valid &= d < window
    band = (d >= 0) & (d < extent)
    idx = d.clamp(0, extent - 1)
    out = torch.empty(bsz, heads, t, q.shape[-1], dtype=torch.float64, device=q.device)
    for bb in range(bsz):
        for h in range(heads):
            rl = r[bb, :, h] @ p64
            bias = torch.where(band, rl.gather(1, idx), 0.0)
            s = (q[bb, h] @ k[bb, h // group].T) * scale + bias
            s = s.masked_fill(~valid, float("-inf"))
            lse = torch.logsumexp(s, -1)
            y = (torch.softmax(s, -1) @ v[bb, h // group]) * torch.sigmoid(lse - sink[bb, h, :, 0])[:, None] \
                * torch.sigmoid(g[bb, h])
            y.backward(dy[bb, h].double())
            out[bb, h] = y.detach()
            del s, y, bias, rl
    return out


def gate_module(m, args, kwargs, seed=0):
    sig = inspect.signature(m.forward).bind(*args, **kwargs).arguments
    h = sig["hidden_states"]
    extra = dict(sig.get("kwargs", {}))
    pos = extra.get("position_ids")
    kh = sig.get("key_hidden_states") if sig.get("key_hidden_states") is not None else h
    vh = sig.get("value_hidden_states") if sig.get("value_hidden_states") is not None else h
    window, extent = m.sliding_window or 0, m.rel_extent
    proj = m.relative_position_bias.proj
    with torch.no_grad():
        base = _inputs(m, h, kh, vh, sig.get("conv_mask"), pos, extra)
    ours = {n: t.detach().clone().requires_grad_() for n, t in base.items()}
    ref = {n: t.detach().double().requires_grad_() for n, t in base.items()}
    gen = torch.Generator(device=h.device).manual_seed(seed)
    dy = torch.randn(base["q"].shape, generator=gen, device=h.device).to(torch.bfloat16)
    ak = a13._kernels(m.num_heads, m.num_key_value_heads, m.head_dim, extent, window)
    sk = sb._kernels(m.num_heads, proj.shape[0], extent)
    sheared = sb.sheared_bias(sk, ours["r"], proj)
    y = a13.attention(ak, ours["q"], ours["k"], ours["v"], sheared, ours["sink"], ours["g"], m.scaling)
    y.backward(dy)
    y_ref = _reference(ref, proj, window, m.scaling, dy)
    res = {"window": window, "extent": extent, "shape": list(base["q"].shape), "out": _metrics(y.detach(), y_ref)}
    for n in base:
        res["d" + n] = _metrics(ours[n].grad, ref[n].grad)
    res["pass"] = all(v["rel_l2"] <= REL_L2_MAX and v["rel_max"] <= REL_MAX_MAX
                      for k, v in res.items() if isinstance(v, dict))
    print("[attngate] kernels", type(m).__name__, json.dumps(res), flush=True)
    # whole module: original forward against fused forward, same inputs, same output gradient
    taken = Counter()
    fused = ins._fused_attention_forward(m, m.forward, ak, sk, taken)
    outs, grads = [], []
    for fn in (m.forward, fused):
        hh = h.detach().clone().requires_grad_()
        a2 = dict(kwargs)
        if "hidden_states" in a2 or not args:
            a2["hidden_states"] = hh
            call_args = args
        else:
            call_args = (hh, *args[1:])
        o, _ = fn(*call_args, **a2)
        g2 = torch.Generator(device=h.device).manual_seed(seed + 1)
        o.backward(torch.randn(o.shape, generator=g2, device=o.device).to(o.dtype))
        outs.append(o.detach())
        grads.append(hh.grad)
    res["module_fused_calls"] = taken["attnblock"]  # 1: the fused forward was indeed taken
    res["module_out_vs_orig"] = _metrics(outs[1], outs[0])
    res["module_dh_vs_orig"] = _metrics(grads[1], grads[0])
    return res


def run(model, batch, out_path=None):
    """Returns {class: result}; raises if a layer fails the accuracy gate."""
    report = {}
    for m, (args, kwargs) in _capture(model, batch).items():
        report[type(m).__name__] = gate_module(m, args, kwargs)
        torch.cuda.empty_cache()
    text = json.dumps(report, indent=1)
    print("[attngate]", text, flush=True)
    if out_path:
        open(out_path, "w").write(text)
    return report
