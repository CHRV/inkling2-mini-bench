"""Inkling-2-Mini's DynamicShortConvolution (k and v of the full layers): taps = static per channel + dynamic per
token (projected from the dynamic input, shared within each kv head). The projection R = heads x K stays on cuBLAS;
the convolution, the combination and their backward are one Triton kernel per direction, a tile = BT tokens x one head.

Halo: y = bf16((sum_lag (static[lag, c] + dyn[t, head(c), lag]) * x[t - lag, c] + x[t, c]) / sqrt(2K + 1)), all in
fp32. Backward: g = dy / sqrt(2K + 1); dx[t] = g[t] + sum_lag W[t + lag, c, lag] g[t + lag];
ddyn[t, h, lag] = sum_{c in h} g[t, c] x[t - lag, c], then d(dynamic input) = bf16(ddyn) @ weight_proj (cuBLAS)."""

import math

import torch
import triton
import triton.language as tl

from inkbench import aot

BT = 8  # tokens per program; one head (D channels) per program
WARPS = 4


@triton.jit
def _dc_fwd(x, st, dyn, y, n_rows, T, C: tl.constexpr, D: tl.constexpr, NH: tl.constexpr, K: tl.constexpr,
            INV: tl.constexpr, BT: tl.constexpr):
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    h = tl.program_id(1)
    c = h * D + tl.arange(0, D)
    rm = rows < n_rows
    t = rows % T
    acc = tl.zeros([BT, D], dtype=tl.float32)
    for lag in tl.static_range(K):
        ok = rm & (t >= lag)
        xl = tl.load(x + (rows - lag).to(tl.int64)[:, None] * C + c[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
        wl = tl.load(st + lag * C + c).to(tl.float32)
        dl = tl.load(dyn + rows.to(tl.int64) * (NH * K) + h * K + lag, mask=rm, other=0.0)
        acc += xl * (wl[None, :] + dl[:, None])
    x0 = tl.load(x + rows.to(tl.int64)[:, None] * C + c[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    tl.store(y + rows.to(tl.int64)[:, None] * C + c[None, :], ((acc + x0) * INV).to(tl.bfloat16), mask=rm[:, None])


@triton.jit
def _dc_bwd(x, st, dyn, dy, dx, ddyn, n_rows, T, C: tl.constexpr, D: tl.constexpr, NH: tl.constexpr,
            K: tl.constexpr, INV: tl.constexpr, BT: tl.constexpr):
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    h = tl.program_id(1)
    c = h * D + tl.arange(0, D)
    rm = rows < n_rows
    t = rows % T
    g0 = tl.load(dy + rows.to(tl.int64)[:, None] * C + c[None, :], mask=rm[:, None], other=0.0).to(tl.float32) * INV
    acc = g0
    for lag in tl.static_range(K):
        # dx: token t + lag reads x[t] with its lag tap
        ok = rm & (t + lag < T) & (rows + lag < n_rows)
        gl = tl.load(dy + (rows + lag).to(tl.int64)[:, None] * C + c[None, :], mask=ok[:, None], other=0.0).to(tl.float32) * INV
        wl = tl.load(st + lag * C + c).to(tl.float32)
        dl = tl.load(dyn + (rows + lag).to(tl.int64) * (NH * K) + h * K + lag, mask=ok, other=0.0)
        acc += gl * (wl[None, :] + dl[:, None])
        # ddyn: the lag tap of token t reads x[t - lag]
        okx = rm & (t >= lag)
        xl = tl.load(x + (rows - lag).to(tl.int64)[:, None] * C + c[None, :], mask=okx[:, None], other=0.0).to(tl.float32)
        tl.store(ddyn + rows.to(tl.int64) * (NH * K) + h * K + lag, tl.sum(g0 * xl, axis=1), mask=rm)
    tl.store(dx + rows.to(tl.int64)[:, None] * C + c[None, :], acc.to(tl.bfloat16), mask=rm[:, None])


def _kernels(channels, heads, k, arch=None):
    const = {"C": channels, "D": channels // heads, "NH": heads, "K": k, "INV": 1.0 / math.sqrt(2 * k + 1), "BT": BT}
    cn = {n: "constexpr" for n in const}
    sig_f = {"x": "*bf16", "st": "*fp32", "dyn": "*fp32", "y": "*bf16", "n_rows": "i32", "T": "i32", **cn}
    sig_b = {"x": "*bf16", "st": "*fp32", "dyn": "*fp32", "dy": "*bf16", "dx": "*bf16", "ddyn": "*fp32",
             "n_rows": "i32", "T": "i32", **cn}
    return (aot.compile_kernel(_dc_fwd, sig_f, const, arch=arch, num_warps=WARPS),
            aot.compile_kernel(_dc_bwd, sig_b, const, arch=arch, num_warps=WARPS))


def prepare(ctx):
    cfg = ctx.config
    _kernels(cfg.num_key_value_heads * cfg.head_dim, cfg.num_key_value_heads, cfg.conv_kernel_size, arch=ctx.arch)
    return {"bt": BT}


def build(ref, ctx):
    module = ctx.case.module
    if module.static_weight.requires_grad or module.weight_proj.weight.requires_grad:
        raise ValueError("kernel written for frozen taps")
    st = module.static_weight.detach().float().contiguous()  # [K, C], exact from bf16; Halo reads static_weight.float()
    wp = module.weight_proj.weight.detach()  # [NH * K, input]
    k, channels = st.shape
    heads = module.num_heads
    fwd, bwd = _kernels(channels, heads, k)

    class _DynConv(torch.autograd.Function):
        @staticmethod
        def forward(c, x, dyn):
            x = x.contiguous()
            rows, seq = x.numel() // channels, x.shape[1]
            y = torch.empty_like(x)
            fwd[(triton.cdiv(rows, BT), heads, 1)](x, st, dyn, y, rows, seq)
            c.save_for_backward(x, dyn)
            c.seq = seq
            return y

        @staticmethod
        def backward(c, dy):
            x, dyn = c.saved_tensors
            rows = x.numel() // channels
            dx = torch.empty_like(x)
            ddyn = torch.empty_like(dyn)
            bwd[(triton.cdiv(rows, BT), heads, 1)](x, st, dyn, dy.contiguous(), dx, ddyn, rows, c.seq)
            return dx, ddyn

    def fn(x, dynamic_input):
        if x.dtype != torch.bfloat16:
            raise ValueError("kernel written for bf16 states")
        dyn = torch.nn.functional.linear(dynamic_input, wp).float().contiguous()  # [B, T, NH * K], as Halo
        return _DynConv.apply(x, dyn)

    return fn
