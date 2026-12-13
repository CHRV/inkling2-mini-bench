"""Dequantization of frozen banks (NVFP4, MXFP8) to bf16, bit-for-bit identical to Halo (dequantize_bank_triton) but in
wide tiles: one program handles ROWS rows across the full K width, in chunks of CHUNK columns. On Blackwell (sm_100,
sm_120) the e2m1 codes go through the hardware conversion cvt.rn.f16x2.e2m1x2 (exact); elsewhere, through Halo's
arithmetic. The scales are multiplied as Halo multiplies them (fp32 mul_rn, then bf16 rounding)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.dequant_triton import _E8M0_BIAS, _E8M0_NAN, _e2m1
from halo.kernels.lowp.fake_quant_triton import mul_rn, pow2

ROWS = 32
CHUNK = 128  # elements per chunk: divides 1152 and 2304, and is a multiple of the NVFP4 (16) and MXFP8 (32) blocks


@triton.jit
def _e2m1_hw(packed):
    """e2m1 codes of uint8 bytes -> (low, high) in fp16, through Blackwell's hardware conversion."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b8 a0, a1, a2, a3;
        .reg .b32 c0, c1, c2, c3;
        mov.b32 {a0, a1, a2, a3}, $4;
        cvt.rn.f16x2.e2m1x2 c0, a0;
        cvt.rn.f16x2.e2m1x2 c1, a1;
        cvt.rn.f16x2.e2m1x2 c2, a2;
        cvt.rn.f16x2.e2m1x2 c3, a3;
        prmt.b32 $0, c0, c1, 0x5410;
        prmt.b32 $1, c2, c3, 0x5410;
        prmt.b32 $2, c0, c1, 0x7632;
        prmt.b32 $3, c2, c3, 0x7632;
        }
        """,
        constraints="=r,=r,=r,=r,r",
        args=[packed],
        dtype=(tl.float16, tl.float16),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _nvfp4_rows(data_ptr, scales_ptr, global_ptr, out_ptr, n_rows, rows_per_scale, K: tl.constexpr,
                ROWS: tl.constexpr, CHUNK: tl.constexpr, HW: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS).to(tl.int64)
    live = row < n_rows
    g = tl.load(global_ptr + row // rows_per_scale, mask=live, other=0.0)
    for c0 in tl.static_range(0, K, CHUNK):
        packed = tl.load(data_ptr + row[:, None] * (K // 2) + c0 // 2 + tl.arange(0, CHUNK // 2)[None, :],
                         mask=live[:, None], other=0)
        if HW:
            lo, hi = _e2m1_hw(packed)
            lo, hi = lo.to(tl.float32), hi.to(tl.float32)
        else:
            lo, hi = _e2m1(packed.to(tl.int32) & 0x0F), _e2m1(packed.to(tl.int32) >> 4)
        elements = tl.reshape(tl.join(lo, hi), [ROWS, CHUNK // 16, 16])
        scales = tl.load(scales_ptr + row[:, None] * (K // 16) + c0 // 16 + tl.arange(0, CHUNK // 16)[None, :],
                         mask=live[:, None], other=0.0).to(tl.float32)
        scales = mul_rn(scales, g[:, None])
        out = tl.reshape(mul_rn(elements, scales[:, :, None]), [ROWS, CHUNK])
        tl.store(out_ptr + row[:, None] * K + c0 + tl.arange(0, CHUNK)[None, :], out.to(tl.bfloat16),
                 mask=live[:, None])


@triton.jit
def _mxfp8_rows(data_ptr, scales_ptr, out_ptr, n_rows, K: tl.constexpr, ROWS: tl.constexpr, CHUNK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS).to(tl.int64)
    live = row < n_rows
    for c0 in tl.static_range(0, K, CHUNK):
        elements = tl.load(data_ptr + row[:, None] * K + c0 + tl.arange(0, CHUNK)[None, :], mask=live[:, None],
                           other=0.0).to(tl.float32)
        codes = tl.load(scales_ptr + row[:, None] * (K // 32) + c0 // 32 + tl.arange(0, CHUNK // 32)[None, :],
                        mask=live[:, None], other=0).to(tl.int32)
        scales = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
        out = tl.reshape(mul_rn(tl.reshape(elements, [ROWS, CHUNK // 32, 32]), scales[:, :, None]), [ROWS, CHUNK])
        tl.store(out_ptr + row[:, None] * K + c0 + tl.arange(0, CHUNK)[None, :], out.to(tl.bfloat16),
                 mask=live[:, None])


def hardware_e2m1() -> bool:
    """Hardware e2m1 conversion: Blackwell (compute capability 10.x and 12.x)."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (10, 12)


def dequantize_fast(bank, start: int = 0, end: int | None = None, hw: bool | None = None) -> torch.Tensor:
    """bf16 [E, N, K] of the experts [start, end) of the bank, in wide tiles."""
    end = bank.num_experts if end is None else end
    data, scales = bank.data[start:end].contiguous(), bank.scales[start:end].contiguous()
    experts, rows = data.shape[:2]
    k = bank.in_features
    if k % CHUNK:
        raise ValueError(f"K={k} is not a multiple of {CHUNK}")
    out = torch.empty((experts, rows, k), dtype=torch.bfloat16, device=data.device)
    n_rows = experts * rows
    grid = (triton.cdiv(n_rows, ROWS),)
    if bank.quant_format == "nvfp4":
        global_scale = bank.global_scale[start:end]
        groups = global_scale.shape[1] if global_scale.dim() == 2 else 1
        _nvfp4_rows[grid](data, scales, global_scale.float().contiguous(), out, n_rows, rows // groups, K=k,
                          ROWS=ROWS, CHUNK=CHUNK, HW=hardware_e2m1() if hw is None else hw, num_warps=8)
    else:
        _mxfp8_rows[grid](data, scales, out, n_rows, K=k, ROWS=ROWS, CHUNK=CHUNK, num_warps=8)
    return out
