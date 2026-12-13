"""Grouped GEMM of the frozen experts with the dequantization inside the GEMM loop: the NVFP4 / MXFP8 weight is read
compressed, decoded tile by tile in registers (the same bf16 values as Halo, bit for bit) and passed to tl.dot; no bf16
weight is written to memory. The forward (x @ W^T) and the backward (dY @ W, no weight gradient) each have their own
kernel. The split by expert happens on the GPU (no synchronization on offs): an upper-bounded grid, early exit."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from torch.autograd import Function

from halo.kernels.lowp.dequant_triton import _E8M0_BIAS, _E8M0_NAN, _e2m1
from halo.kernels.lowp.fake_quant_triton import mul_rn, pow2
from inkbench.dequant_fast import _e2m1_hw, hardware_e2m1

FMT_CODE = {"nvfp4": 0, "mxfp8": 1, "bf16": 2}
# (format, backward) -> (BM, BN, BK, warps, stages): best tiles from inkbench/fused_tune.py on RTX PRO 6000, the same
# at 1024x4 and 8192x1 for both projections. Frozen so that every process launches the same kernel (a per-process
# autotune picked different tiles from one arm to the next); QD_FUSED_AUTOTUNE=1 turns the autotune on.
TUNED = {
    ("nvfp4", False): (64, 128, 64, 4, 2), ("nvfp4", True): (64, 64, 128, 4, 3),
    ("mxfp8", False): (64, 128, 64, 4, 2), ("mxfp8", True): (128, 64, 64, 4, 2),
    ("bf16", False): (128, 256, 64, 8, 3), ("bf16", True): (128, 32, 128, 4, 3),
}
# Binary search for a tile's expert: 2^LOG_E >= number of experts.
LOG_E = 8


def _configs():
    out = []
    for bn, bk, warps, stages in ((128, 64, 8, 3), (128, 64, 4, 3), (64, 128, 4, 3), (128, 128, 8, 2),
                                  (256, 64, 8, 2), (64, 64, 4, 4)):
        out.append(triton.Config({"BN": bn, "BK": bk}, num_warps=warps, num_stages=stages))
    return out


@triton.jit
def _decode(data_ptr, scales_ptr, global_ptr, row, live, k0, rows_per_scale, K: tl.constexpr, FMT: tl.constexpr,
            HW: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """bf16 tile [BN, BK] of the weight, flat rows 'row' (expert * N + n), columns [k0, k0 + BK)."""
    if FMT == 0:
        packed = tl.load(data_ptr + row[:, None] * (K // 2) + k0 // 2 + tl.arange(0, BK // 2)[None, :],
                         mask=live[:, None], other=0)
        if HW:
            lo, hi = _e2m1_hw(packed)
            lo, hi = lo.to(tl.float32), hi.to(tl.float32)
        else:
            lo, hi = _e2m1(packed.to(tl.int32) & 0x0F), _e2m1(packed.to(tl.int32) >> 4)
        elements = tl.reshape(tl.join(lo, hi), [BN, BK // 16, 16])
        g = tl.load(global_ptr + row // rows_per_scale, mask=live, other=0.0)
        scales = tl.load(scales_ptr + row[:, None] * (K // 16) + k0 // 16 + tl.arange(0, BK // 16)[None, :],
                         mask=live[:, None], other=0.0).to(tl.float32)
        scales = mul_rn(scales, g[:, None])
        w = tl.reshape(mul_rn(elements, scales[:, :, None]), [BN, BK]).to(tl.bfloat16)
    elif FMT == 1:
        elements = tl.load(data_ptr + row[:, None] * K + k0 + tl.arange(0, BK)[None, :], mask=live[:, None],
                           other=0.0).to(tl.float32)
        codes = tl.load(scales_ptr + row[:, None] * (K // 32) + k0 // 32 + tl.arange(0, BK // 32)[None, :],
                        mask=live[:, None], other=0).to(tl.int32)
        scales = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
        w = tl.reshape(mul_rn(tl.reshape(elements, [BN, BK // 32, 32]), scales[:, :, None]), [BN, BK])
        w = w.to(tl.bfloat16)
    else:
        w = tl.load(data_ptr + row[:, None] * K + k0 + tl.arange(0, BK)[None, :], mask=live[:, None], other=0.0)
    return w


@triton.jit
def _tile_rows(offs_ptr, tile_cum_ptr, pid_m, E, BM: tl.constexpr, LOG_E: tl.constexpr):
    """Expert of tile pid_m and its token rows; valid = False beyond the real tiles."""
    total = tl.load(tile_cum_ptr + E)
    lo = pid_m * 0
    hi = lo + E
    for _ in tl.static_range(LOG_E):
        mid = (lo + hi) // 2
        go = tl.load(tile_cum_ptr + mid) <= pid_m
        lo = tl.where(go, mid, lo)
        hi = tl.where(go, hi, mid)
    e = lo
    start = tl.where(e == 0, 0, tl.load(offs_ptr + e - 1, mask=e > 0, other=0))
    end = tl.load(offs_ptr + e)
    m0 = start + (pid_m - tl.load(tile_cum_ptr + e)) * BM
    rows = m0 + tl.arange(0, BM)
    return e, rows, (rows < end) & (pid_m < total), pid_m < total


@triton.autotune(configs=_configs(), key=["N", "K", "FMT", "BM"])
@triton.jit
def _fused_fwd(x_ptr, out_ptr, offs_ptr, tile_cum_ptr, data_ptr, scales_ptr, global_ptr, N, E, rows_per_scale,
               K: tl.constexpr, FMT: tl.constexpr, HW: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
               BK: tl.constexpr, LOG_E: tl.constexpr):
    pid_n, pid_m = tl.program_id(0), tl.program_id(1)
    e, rows, m_live, valid = _tile_rows(offs_ptr, tile_cum_ptr, pid_m, E, BM, LOG_E)
    if valid:
        n_idx = pid_n * BN + tl.arange(0, BN)
        n_live = n_idx < N
        wrow = e.to(tl.int64) * N + n_idx
        rows64 = rows.to(tl.int64)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            a = tl.load(x_ptr + rows64[:, None] * K + k0 + tl.arange(0, BK)[None, :], mask=m_live[:, None], other=0.0)
            w = _decode(data_ptr, scales_ptr, global_ptr, wrow, n_live, k0, rows_per_scale, K, FMT, HW, BN, BK)
            acc = tl.dot(a, tl.trans(w), acc)
        tl.store(out_ptr + rows64[:, None] * N + n_idx[None, :], acc.to(tl.bfloat16),
                 mask=m_live[:, None] & n_live[None, :])


@triton.autotune(configs=_configs(), key=["N", "K", "FMT", "BM"])
@triton.jit
def _fused_dgrad(dy_ptr, dx_ptr, offs_ptr, tile_cum_ptr, data_ptr, scales_ptr, global_ptr, N, E, rows_per_scale,
                 K: tl.constexpr, FMT: tl.constexpr, HW: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                 BK: tl.constexpr, LOG_E: tl.constexpr):
    # Here BK splits the output (columns K of dX) and BN the reduction (rows N of the weight).
    pid_k, pid_m = tl.program_id(0), tl.program_id(1)
    e, rows, m_live, valid = _tile_rows(offs_ptr, tile_cum_ptr, pid_m, E, BM, LOG_E)
    if valid:
        k0 = pid_k * BK
        rows64 = rows.to(tl.int64)
        acc = tl.zeros((BM, BK), dtype=tl.float32)
        for n0 in range(0, N, BN):
            n_idx = n0 + tl.arange(0, BN)
            n_live = n_idx < N
            g = tl.load(dy_ptr + rows64[:, None] * N + n_idx[None, :], mask=m_live[:, None] & n_live[None, :],
                        other=0.0)
            w = _decode(data_ptr, scales_ptr, global_ptr, e.to(tl.int64) * N + n_idx, n_live, k0, rows_per_scale,
                        K, FMT, HW, BN, BK)
            acc = tl.dot(g, w, acc)
        tl.store(dx_ptr + rows64[:, None] * K + k0 + tl.arange(0, BK)[None, :], acc.to(tl.bfloat16),
                 mask=m_live[:, None])


def _block_m(tokens: int, experts: int) -> int:
    forced = os.environ.get("QD_FUSED_BM")
    if forced:
        return int(forced)
    return 128 if tokens >= 192 * experts else 64


def _operands(bank):
    """(format, data, scales, global, rows_per_scale, N, K); a bf16 bank [E, N, K] goes through FMT bf16."""
    if isinstance(bank, torch.Tensor):
        e, n, k = bank.shape
        dummy = bank.new_zeros(1, dtype=torch.float32)
        return "bf16", bank, dummy, dummy, 1, n, k
    n, k = bank.out_features, bank.in_features
    if bank.quant_format == "nvfp4":
        g = bank.global_scale.float().contiguous()
        groups = g.shape[1] if g.dim() == 2 else 1
        return "nvfp4", bank.data, bank.scales, g, n // groups, n, k
    dummy = bank.data.new_zeros(1, dtype=torch.float32)
    return "mxfp8", bank.data, bank.scales, dummy, 1, n, k


def _tiles(offs: torch.Tensor, block_m: int, experts: int) -> tuple[torch.Tensor, int]:
    counts = torch.diff(offs, prepend=offs.new_zeros(1))
    tile_cum = torch.zeros(experts + 1, dtype=torch.int32, device=offs.device)
    tile_cum[1:] = torch.cumsum((counts + block_m - 1) // block_m, 0)
    return tile_cum, 0


def fused_mm(x: torch.Tensor, bank, offs: torch.Tensor, transpose: bool = False) -> torch.Tensor:
    """transpose=False: [T, K] -> [T, N] (x @ W_e^T); True: [T, N] -> [T, K] (dY @ W_e). offs: cumulative ends."""
    fmt, data, scales, g, rows_per_scale, n, k = _operands(bank)
    experts = data.shape[0]
    if experts > 2**LOG_E:
        raise ValueError(f"{experts} experts > 2^{LOG_E}")
    x = x.contiguous()
    offs = offs.to(torch.int32).contiguous()
    tokens = x.shape[0]
    tuned = None if os.environ.get("QD_FUSED_AUTOTUNE") == "1" else TUNED[(fmt, transpose)]
    bm = _block_m(tokens, experts) if tuned is None else tuned[0]
    tile_cum, _ = _tiles(offs, bm, experts)
    max_tiles = triton.cdiv(tokens, bm) + experts
    hw = fmt == "nvfp4" and hardware_e2m1()
    common = dict(K=k, FMT=FMT_CODE[fmt], HW=hw, BM=bm, LOG_E=LOG_E)
    if tuned is not None:
        _, bn, bk, warps, stages = tuned
        out = torch.empty((tokens, k if transpose else n), dtype=torch.bfloat16, device=x.device)
        kernel = (_fused_dgrad if transpose else _fused_fwd).fn
        grid = (triton.cdiv(k, bk) if transpose else triton.cdiv(n, bn), max_tiles)
        kernel[grid](x, out, offs, tile_cum, data, scales, g, n, experts, rows_per_scale, **common, BN=bn, BK=bk,
                     num_warps=warps, num_stages=stages)
        return out
    if not transpose:
        out = torch.empty((tokens, n), dtype=torch.bfloat16, device=x.device)
        grid = lambda meta: (triton.cdiv(n, meta["BN"]), max_tiles)  # noqa: E731
        _fused_fwd[grid](x, out, offs, tile_cum, data, scales, g, n, experts, rows_per_scale, **common)
    else:
        out = torch.empty((tokens, k), dtype=torch.bfloat16, device=x.device)
        grid = lambda meta: (triton.cdiv(k, meta["BK"]), max_tiles)  # noqa: E731
        _fused_dgrad[grid](x, out, offs, tile_cum, data, scales, g, n, experts, rows_per_scale, **common)
    return out


class FusedBankMM(Function):
    """Forward and backward without a bf16 weight: only offs is kept for the backward; the bank is reread compressed."""

    @staticmethod
    def forward(ctx, x, offs, bank):
        ctx.bank = bank
        ctx.save_for_backward(offs)
        return fused_mm(x, bank, offs)

    @staticmethod
    def backward(ctx, grad):
        (offs,) = ctx.saved_tensors
        grad_x = fused_mm(grad.to(torch.bfloat16), ctx.bank, offs, transpose=True) if ctx.needs_input_grad[0] else None
        return grad_x, None, None


def fused_bank_mm(x: torch.Tensor, bank, offs: torch.Tensor) -> torch.Tensor:
    return FusedBankMM.apply(x, offs, bank)
