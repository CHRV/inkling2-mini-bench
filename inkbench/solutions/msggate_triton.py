"""Message gate of Inkling-2-Mini ((1 - forget) * h + message_gate * m, Halo's _message_gate_forward patch)
in Triton kernels.

Down_proj (2H -> R, R = 64) is a reduction over H: one kernel cuts it into S column slices (partial sums of the
squares and of the products, z = rstd_h * Wd_h.h + rstd_m * Wd_m.m, without writing the normalized h and m). The
rest is parallel over rows x columns: forward, tanh gates and combination; backward, dz (partial sums per column
block), then dh and dm (the scalar n.dn of the norm is dz.(Wd n), already known). tl.dot bf16 with fp32
accumulation; bf16 roundings at the same places as Halo's linear layers. Frozen weights: no weight gradient.
Nothing is kept beyond the inputs."""

import torch
import triton
import triton.language as tl

from inkbench import aot

BT = 32  # tokens per program
BK = 64  # columns per iteration of the down_proj reduction
S = 4  # column slices of down_proj (H / S = 576 = 9 x 64)
BN = 128  # columns per program (gates, output, dx)
CN = 256  # columns per program of the dz kernel (2 x BN): H / CN = 9 partial sums
WARPS = 4


@triton.jit
def _tanh(x):
    """fp32 tanh with a relative error of a few ulp everywhere (like torch.tanh): odd series near 0, where
    2 / (1 + exp(-2x)) - 1 cancels; the exponential formula on the larger |x|, sign restored afterwards."""
    a = tl.abs(x)
    x2 = x * x
    small = x * (1.0 + x2 * (-1.0 / 3.0 + x2 * (2.0 / 15.0 + x2 * (-17.0 / 315.0))))
    e = tl.exp(-2.0 * a)
    big = (1.0 - e) / (1.0 + e)
    return tl.where(a < 0.125, small, tl.where(x < 0, -big, big))


@triton.jit
def _mg_partial(h, m, wd, ws, n_rows, H: tl.constexpr, R: tl.constexpr, S: tl.constexpr, BT: tl.constexpr,
                BK: tl.constexpr):
    """ws [S, rows, 2R + 2] fp32: products with the two halves of down_proj and sums of the squares, slice s."""
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    s = tl.program_id(1)
    rmask = (rows < n_rows)[:, None]
    base = rows.to(tl.int64)[:, None] * H
    r = tl.arange(0, R)
    ss_h = tl.zeros([BT], dtype=tl.float32)
    ss_m = tl.zeros([BT], dtype=tl.float32)
    acc_h = tl.zeros([BT, R], dtype=tl.float32)
    acc_m = tl.zeros([BT, R], dtype=tl.float32)
    for k0 in tl.range(0, H // S, BK):
        k = s * (H // S) + k0 + tl.arange(0, BK)
        x = tl.load(h + base + k[None, :], mask=rmask, other=0.0)
        y = tl.load(m + base + k[None, :], mask=rmask, other=0.0)
        ss_h += tl.sum(x * x, axis=1)
        ss_m += tl.sum(y * y, axis=1)
        wdh = tl.load(wd + r[:, None] * (2 * H) + k[None, :])
        wdm = tl.load(wd + r[:, None] * (2 * H) + H + k[None, :])
        acc_h = tl.dot(x.to(tl.bfloat16), tl.trans(wdh), acc_h)
        acc_m = tl.dot(y.to(tl.bfloat16), tl.trans(wdm), acc_m)
    row_ws = ((s * n_rows).to(tl.int64) + rows.to(tl.int64)) * (2 * R + 2)
    tl.store(ws + row_ws[:, None] + r[None, :], acc_h, mask=rmask)
    tl.store(ws + row_ws[:, None] + R + r[None, :], acc_m, mask=rmask)
    tl.store(ws + row_ws + 2 * R, ss_h, mask=rows < n_rows)
    tl.store(ws + row_ws + 2 * R + 1, ss_m, mask=rows < n_rows)


@triton.jit
def _down(ws, rows, n_rows, H: tl.constexpr, R: tl.constexpr, S: tl.constexpr, EPS: tl.constexpr, BT: tl.constexpr):
    """Reduces the S slices: rstd of h and m, normalized halves zh and zm of down_proj (fp32)."""
    r = tl.arange(0, R)
    rm = rows < n_rows
    ss_h = tl.zeros([BT], dtype=tl.float32)
    ss_m = tl.zeros([BT], dtype=tl.float32)
    acc_h = tl.zeros([BT, R], dtype=tl.float32)
    acc_m = tl.zeros([BT, R], dtype=tl.float32)
    for s in tl.static_range(S):
        row_ws = ((s * n_rows).to(tl.int64) + rows.to(tl.int64)) * (2 * R + 2)
        acc_h += tl.load(ws + row_ws[:, None] + r[None, :], mask=rm[:, None], other=0.0)
        acc_m += tl.load(ws + row_ws[:, None] + R + r[None, :], mask=rm[:, None], other=0.0)
        ss_h += tl.load(ws + row_ws + 2 * R, mask=rm, other=0.0)
        ss_m += tl.load(ws + row_ws + 2 * R + 1, mask=rm, other=0.0)
    rs_h = 1.0 / tl.sqrt(ss_h / H + EPS)
    rs_m = 1.0 / tl.sqrt(ss_m / H + EPS)
    return rs_h, rs_m, acc_h * rs_h[:, None], acc_m * rs_m[:, None]


@triton.jit
def _gates(z, wf, wg, n, R: tl.constexpr):
    """Forget and message gates of the columns n: tanh of the projections R -> H (outputs rounded to bf16)."""
    r = tl.arange(0, R)
    wfc = tl.load(wf + n[:, None] * R + r[None, :])
    wgc = tl.load(wg + n[:, None] * R + r[None, :])
    f = _tanh(tl.dot(z, tl.trans(wfc)).to(tl.bfloat16).to(tl.float32))
    g = _tanh(tl.dot(z, tl.trans(wgc)).to(tl.bfloat16).to(tl.float32))
    return f, g, wfc, wgc


@triton.jit
def _mg_out(h, m, wf, wg, ws, out, n_rows, H: tl.constexpr, R: tl.constexpr, S: tl.constexpr, EPS: tl.constexpr,
            BT: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    rmask = (rows < n_rows)[:, None]
    base = rows.to(tl.int64)[:, None] * H
    _, _, zh, zm = _down(ws, rows, n_rows, H, R, S, EPS, BT)
    f, g, _, _ = _gates((zh + zm).to(tl.bfloat16), wf, wg, n, R)
    x = tl.load(h + base + n[None, :], mask=rmask, other=0.0)
    y = tl.load(m + base + n[None, :], mask=rmask, other=0.0)
    tl.store(out + base + n[None, :], (1.0 - f) * x + g * y, mask=rmask)


@triton.jit
def _mg_dz(h, m, wf, wg, ws, dout, wsdz, n_rows, H: tl.constexpr, R: tl.constexpr, S: tl.constexpr,
           EPS: tl.constexpr, BT: tl.constexpr, BN: tl.constexpr, CN: tl.constexpr):
    """wsdz [H / CN, rows, R] fp32: contribution of the columns of block c to the gradient of z."""
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    c = tl.program_id(1)
    rmask = (rows < n_rows)[:, None]
    base = rows.to(tl.int64)[:, None] * H
    r = tl.arange(0, R)
    _, _, zh, zm = _down(ws, rows, n_rows, H, R, S, EPS, BT)
    z = (zh + zm).to(tl.bfloat16)
    dz = tl.zeros([BT, R], dtype=tl.float32)
    for j in tl.static_range(CN // BN):
        n = c * CN + j * BN + tl.arange(0, BN)
        f, g, wfc, wgc = _gates(z, wf, wg, n, R)
        d = tl.load(dout + base + n[None, :], mask=rmask, other=0.0)
        x = tl.load(h + base + n[None, :], mask=rmask, other=0.0)
        y = tl.load(m + base + n[None, :], mask=rmask, other=0.0)
        dz = tl.dot((-d * x * (1.0 - f * f)).to(tl.bfloat16), wfc, dz)
        dz = tl.dot((d * y * (1.0 - g * g)).to(tl.bfloat16), wgc, dz)
    row_dz = (c * n_rows).to(tl.int64) + rows.to(tl.int64)
    tl.store(wsdz + row_dz[:, None] * R + r[None, :], dz, mask=rmask)


@triton.jit
def _mg_dx(h, m, wd, wf, wg, ws, wsdz, dout, dh, dm, n_rows, H: tl.constexpr, R: tl.constexpr, S: tl.constexpr,
           EPS: tl.constexpr, BT: tl.constexpr, BN: tl.constexpr, CN: tl.constexpr):
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    rmask = (rows < n_rows)[:, None]
    base = rows.to(tl.int64)[:, None] * H
    r = tl.arange(0, R)
    rs_h, rs_m, zh, zm = _down(ws, rows, n_rows, H, R, S, EPS, BT)
    dz = tl.zeros([BT, R], dtype=tl.float32)
    for c in tl.static_range(H // CN):
        row_dz = (c * n_rows).to(tl.int64) + rows.to(tl.int64)
        dz += tl.load(wsdz + row_dz[:, None] * R + r[None, :], mask=rmask, other=0.0)
    dzb = dz.to(tl.bfloat16)
    c_h = tl.sum(dzb.to(tl.float32) * zh, axis=1) / H  # (n_h . dn_h) / H
    c_m = tl.sum(dzb.to(tl.float32) * zm, axis=1) / H
    f, g, _, _ = _gates((zh + zm).to(tl.bfloat16), wf, wg, n, R)
    wdh = tl.load(wd + r[:, None] * (2 * H) + n[None, :])
    wdm = tl.load(wd + r[:, None] * (2 * H) + H + n[None, :])
    dn_h = tl.dot(dzb, wdh).to(tl.bfloat16).to(tl.float32)
    dn_m = tl.dot(dzb, wdm).to(tl.bfloat16).to(tl.float32)
    d = tl.load(dout + base + n[None, :], mask=rmask, other=0.0)
    x = tl.load(h + base + n[None, :], mask=rmask, other=0.0)
    y = tl.load(m + base + n[None, :], mask=rmask, other=0.0)
    gh = d * (1.0 - f) + rs_h[:, None] * (dn_h - x * (rs_h * c_h)[:, None])
    gm = d * g + rs_m[:, None] * (dn_m - y * (rs_m * c_m)[:, None])
    tl.store(dh + base + n[None, :], gh, mask=rmask)
    tl.store(dm + base + n[None, :], gm, mask=rmask)


def _kernels(cfg, arch=None):
    base = {"H": cfg.hidden_size, "R": cfg.loop_gate_rank, "S": S, "BT": BT}
    eps = {"EPS": float(cfg.rms_norm_eps)}
    w = {"wf": "*bf16", "wg": "*bf16"}

    def compile_(fn, sig, const):
        return aot.compile_kernel(fn, {**sig, **{k: "constexpr" for k in const}}, const, arch=arch, num_warps=WARPS)

    return (
        compile_(_mg_partial, {"h": "*fp32", "m": "*fp32", "wd": "*bf16", "ws": "*fp32", "n_rows": "i32"},
                 {**base, "BK": BK}),
        compile_(_mg_out, {"h": "*fp32", "m": "*fp32", **w, "ws": "*fp32", "out": "*fp32", "n_rows": "i32"},
                 {**base, **eps, "BN": BN}),
        compile_(_mg_dz, {"h": "*fp32", "m": "*fp32", **w, "ws": "*fp32", "dout": "*fp32", "wsdz": "*fp32",
                          "n_rows": "i32"}, {**base, **eps, "BN": BN, "CN": CN}),
        compile_(_mg_dx, {"h": "*fp32", "m": "*fp32", "wd": "*bf16", **w, "ws": "*fp32", "wsdz": "*fp32",
                          "dout": "*fp32", "dh": "*fp32", "dm": "*fp32", "n_rows": "i32"},
                 {**base, **eps, "BN": BN, "CN": CN}),
    )


def prepare(ctx):
    """CPU: compiles the four kernels for ctx.arch."""
    _kernels(ctx.config, arch=ctx.arch)
    return {"tile": [BT, BK, S, BN, CN]}


def build(ref, ctx):
    module, cfg = ctx.case.module, ctx.config
    weights = [module.down_proj.weight, module.forget_gate_proj.weight, module.message_gate_proj.weight]
    if any(w.requires_grad or w.dtype != torch.bfloat16 for w in weights):
        raise ValueError("kernels written for frozen bf16 projections")
    hidden, rank = cfg.hidden_size, cfg.loop_gate_rank
    if hidden % CN or (hidden // S) % BK:
        raise ValueError(f"hidden_size {hidden} incompatible with the tiles {CN=} {S=} {BK=}")
    wd, wf, wg = (w.detach().contiguous() for w in weights)
    k_partial, k_out, k_dz, k_dx = _kernels(cfg)

    def partials(h, m, rows):
        ws = torch.empty(S, rows, 2 * rank + 2, dtype=torch.float32, device=h.device)
        k_partial[(triton.cdiv(rows, BT), S, 1)](h, m, wd, ws, rows)
        return ws

    class _MessageGate(torch.autograd.Function):
        @staticmethod
        def forward(c, h, m):
            if h.dtype != torch.float32 or m.dtype != torch.float32:
                raise ValueError("kernels written for fp32 states")
            h, m = h.contiguous(), m.contiguous()
            rows = h.numel() // hidden
            ws = partials(h, m, rows)
            out = torch.empty_like(h)
            k_out[(triton.cdiv(rows, BT), hidden // BN, 1)](h, m, wf, wg, ws, out, rows)
            c.save_for_backward(h, m)
            return out

        @staticmethod
        def backward(c, dout):
            h, m = c.saved_tensors
            dout = dout.contiguous()
            rows = h.numel() // hidden
            ws = partials(h, m, rows)
            wsdz = torch.empty(hidden // CN, rows, rank, dtype=torch.float32, device=h.device)
            k_dz[(triton.cdiv(rows, BT), hidden // CN, 1)](h, m, wf, wg, ws, dout, wsdz, rows)
            dh, dm = torch.empty_like(h), torch.empty_like(m)
            k_dx[(triton.cdiv(rows, BT), hidden // BN, 1)](h, m, wd, wf, wg, ws, wsdz, dout, dh, dm, rows)
            return dh, dm

    return _MessageGate.apply
