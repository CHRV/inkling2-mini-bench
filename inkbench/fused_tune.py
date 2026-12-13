"""Tile search for the fused grouped GEMM (inkbench/fused_gemm.py) on the real GEMMs captured from one
layer: per point, format (nvfp4, mxfp8, bf16 = A_tri reference), projection and direction (forward, backward),
a wide pass at num_stages=3, then the best ones at num_stages 2 and 4. Objective per layer call: 2 x forward + backward
(forward without gradient, recompute, backward). Compared against the current autotune choice (BM 64).

  python -m inkbench.fused_tune --out FILE.json DIR_POINT [DIR_POINT ...]"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import triton

from inkbench import fused_gemm as fg
from inkbench import quantdiag as qd
from inkbench.dequant_fast import dequantize_fast, hardware_e2m1

BM_CHOICES = (32, 64, 128)
TILES = ((64, 64), (128, 64), (64, 128), (128, 128), (256, 64), (128, 32), (32, 128))
WARPS = (4, 8)
BUDGET_S = 3000


def _median_ms(fn, reps=10):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times)


def _launcher(x, operand, offs, transpose, bm, bn, bk, warps, stages):
    fmt, data, scales, g, rps, n, k = fg._operands(operand)
    experts = data.shape[0]
    tile_cum, _ = fg._tiles(offs, bm, experts)
    max_tiles = triton.cdiv(x.shape[0], bm) + experts
    out = torch.empty((x.shape[0], k if transpose else n), dtype=torch.bfloat16, device=x.device)
    jit = (fg._fused_dgrad if transpose else fg._fused_fwd).fn
    grid = (triton.cdiv(k, bk) if transpose else triton.cdiv(n, bn), max_tiles)
    hw = fmt == "nvfp4" and hardware_e2m1()

    def run():
        jit[grid](x, out, offs, tile_cum, data, scales, g, n, experts, rps, K=k, FMT=fg.FMT_CODE[fmt], HW=hw, BM=bm,
                  BN=bn, BK=bk, LOG_E=fg.LOG_E, num_warps=warps, num_stages=stages)
        return out

    return run


def _try(x, operand, offs, transpose, cfg):
    try:
        run = _launcher(x, operand, offs, transpose, *cfg)
        run()
        torch.cuda.synchronize()
        return _median_ms(run), run
    except Exception as exc:  # noqa: BLE001  (OutOfResources, tile refused)
        return None, str(exc)[:200]


def tune_call(x, dy, operand, offs, ref_fwd, ref_bwd, deadline):
    result = {}
    for transpose, inp, ref in ((False, x, ref_fwd), (True, dy, ref_bwd)):
        tried = []
        for bm in BM_CHOICES:
            for bn, bk in TILES:
                for warps in WARPS:
                    if time.time() > deadline:
                        break
                    cfg = (bm, bn, bk, warps, 3)
                    ms, _ = _try(inp, operand, offs, transpose, cfg)
                    if ms is not None:
                        tried.append((ms, cfg))
        tried.sort()
        for _, cfg in tried[:4]:
            for stages in (2, 4):
                if time.time() > deadline:
                    break
                cfg2 = (*cfg[:4], stages)
                ms, _ = _try(inp, operand, offs, transpose, cfg2)
                if ms is not None:
                    tried.append((ms, cfg2))
        tried.sort()
        best_ms, best_cfg = tried[0]
        out = _launcher(inp, operand, offs, transpose, *best_cfg)()
        os.environ["QD_FUSED_BM"] = "64"
        os.environ["QD_FUSED_AUTOTUNE"] = "1"
        auto_out = fg.fused_mm(inp, operand, offs, transpose=transpose)
        auto_ms = _median_ms(lambda: fg.fused_mm(inp, operand, offs, transpose=transpose))
        kernel = fg._fused_dgrad if transpose else fg._fused_fwd
        best_auto = kernel.best_config
        result["dgrad" if transpose else "fwd"] = {
            "best_ms": best_ms, "best": dict(zip(("BM", "BN", "BK", "warps", "stages"), best_cfg)),
            "auto_ms": auto_ms, "auto": {"BM": 64, **best_auto.kwargs, "warps": best_auto.num_warps,
                                         "stages": best_auto.num_stages},
            "best_rel_l2": qd.rel_l2(out, ref), "auto_rel_l2": qd.rel_l2(auto_out, ref),
            "top5": [(ms, cfg) for ms, cfg in tried[:5]], "n_configs": len(tried)}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dirs", nargs="+")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    deadline_total = time.time() + BUDGET_S
    device = torch.device("cuda")
    report = {"gpu": torch.cuda.get_device_name(), "points": {}}
    for d in args.dirs:
        out = Path(d)
        cfg = qd.text_config(out)
        point = {}
        for fmt in qd.FORMATS:
            packed = qd.read_packed(qd.release_dir(), qd.FORMAT_LAYERS[fmt], device)
            banks = qd.banks_from_packed(packed, fmt)
            x, _, state = qd.load_inputs(out, fmt, device, keep_experts=False, num_experts=cfg.n_routed_experts)
            layer = qd.build_layer("B_livre", cfg, state, device, packed)
            qd.install_kernels(layer, cfg)
            calls = qd._record_base_calls(layer, x)
            del layer, state, packed
            real = max(c[1].shape[0] for c in calls)
            for name, xx, offs in (c for c in calls if c[1].shape[0] == real):
                bank = banks[name]
                weight = dequantize_fast(bank)
                offs = offs.to(torch.int32)
                dy = torch.randn(xx.shape[0], bank.out_features, dtype=torch.bfloat16, device=device)
                ref_fwd = F.grouped_mm(xx, weight.transpose(1, 2), offs=offs)
                ref_bwd = F.grouped_mm(dy, weight, offs=offs)
                variants = [(fmt, bank)] + ([("bf16", weight)] if fmt == "nvfp4" else [])
                for label, operand in variants:
                    remaining = deadline_total - time.time()
                    res = tune_call(xx, dy, operand, offs, ref_fwd, ref_bwd, time.time() + max(60, remaining / 6))
                    per_call = {k: 2 * res["fwd"][k] + res["dgrad"][k] for k in ("best_ms", "auto_ms")}
                    point[f"{label}/{name}"] = {**res, "per_layer_call_ms": per_call, "tokens": xx.shape[0]}
                    print(label, name, out.name, json.dumps(per_call), flush=True)
                    Path(args.out).write_text(json.dumps({**report, "points": {**report["points"], out.name: point}},
                                                         indent=1, default=str))
        report["points"][out.name] = point
    Path(args.out).write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
