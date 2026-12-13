"""Unit example: the softcapped SwiGLU of the Inkling-2-Mini experts (unit moe_swiglu_softcap).

Production (what we beat): EPInkling2MoELayer._glu_combine_packed(gate_up) -> chunk -> act_fn.forward(gate, up),
i.e. Inkling2LoopSoftcappedSwiGLU.forward (sources/modeling_inkling2_loop.py:768-771):
    gate, up = gate.float(), up.float()
    out = (tanh(gate/4)*4 * sigmoid(gate) * tanh(up/25)*25).to(bf16)
About ten elementary kernels in eager, and the autograd keeps several fp32 tensors [8T, 1152] for the backward.
It runs 3 times per layer call (forward without gradient, recompute, backward), 16 layers x 3 passes.

Two candidates, same signature:
  recompute_eager    : same operations in the same order (forward bit for bit), but keeps ONLY gate_up in bf16 and
                       recomputes in the backward -> memory gain only.
  recompute_compiled : forward and backward fused by torch.compile (one kernel each) -> memory and speed gain,
                       at the price of a rounding gap (libdevice tanh vs aten), checked by the tolerance.

Two ways to use it:
  1. In the bench (inputs captured on a real step): candidates.gate("moe_swiglu_softcap", sets, FACTORIES[...]).
  2. Standalone (python glu_unit.py --tokens 1024 2048 4096 8192): synthetic inputs at the captured shape and scale,
     a few seconds on GPU."""

from __future__ import annotations

import argparse
import statistics

import torch

GATE_SOFTCAP, UP_SOFTCAP = 4.0, 25.0  # Mini's config.json: mlp_gate_softcap, mlp_up_softcap
INTERMEDIATE, TOP_K = 1152, 8


# ---------------------------------------------------------------------------------------------------------------------
# Production, copied as is (reference for the standalone check; in the bench, the captured object is the one used).
# ---------------------------------------------------------------------------------------------------------------------
def production(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    input_dtype = gate.dtype
    gate, up = gate.float(), up.float()
    return ((torch.tanh(gate / GATE_SOFTCAP) * GATE_SOFTCAP) * torch.sigmoid(gate)
            * (torch.tanh(up / UP_SOFTCAP) * UP_SOFTCAP)).to(input_dtype)


def production_packed(gate_up: torch.Tensor) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    return production(gate, up)


# ---------------------------------------------------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------------------------------------------------
def _fwd(gate_up: torch.Tensor) -> torch.Tensor:
    g, u = gate_up.float().chunk(2, dim=-1)
    return ((torch.tanh(g / GATE_SOFTCAP) * GATE_SOFTCAP) * torch.sigmoid(g)
            * (torch.tanh(u / UP_SOFTCAP) * UP_SOFTCAP)).to(gate_up.dtype)


def _bwd(gate_up: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    # out = A(g) s(g) U(u) ; A = 4 tanh(g/4), s = sigmoid(g), U = 25 tanh(u/25)
    # d/dg = U s (A' + A (1 - s)), A' = 1 - tanh(g/4)^2 ; d/du = A s U', U' = 1 - tanh(u/25)^2
    g, u = gate_up.float().chunk(2, dim=-1)
    dy = dy.float()
    tg, tu, s = torch.tanh(g / GATE_SOFTCAP), torch.tanh(u / UP_SOFTCAP), torch.sigmoid(g)
    a, cap_u = tg * GATE_SOFTCAP, tu * UP_SOFTCAP
    dg = dy * cap_u * s * ((1 - tg * tg) + a * (1 - s))
    du = dy * a * s * (1 - tu * tu)
    return torch.cat((dg, du), dim=-1).to(gate_up.dtype)


def _make(fwd, bwd):
    class SoftcappedSwiGLURecompute(torch.autograd.Function):
        @staticmethod
        def forward(ctx, gate_up):
            ctx.save_for_backward(gate_up)  # only tensor kept: the bf16 input, already alive
            return fwd(gate_up)

        @staticmethod
        def backward(ctx, dy):
            (gate_up,) = ctx.saved_tensors
            return bwd(gate_up, dy)

    return SoftcappedSwiGLURecompute.apply


recompute_eager = _make(_fwd, _bwd)
recompute_compiled = _make(torch.compile(_fwd, dynamic=True), torch.compile(_bwd, dynamic=True))


def _factory(packed_fn):
    """Factory for candidates.gate: receives the captured production method (_glu_combine_packed(gate_up) or
    _glu_combine(gate, up)) and returns a callable with the same signature."""

    def factory(base):
        if getattr(base, "__name__", "") == "_glu_combine_packed":
            return packed_fn
        return lambda gate, up: packed_fn(torch.cat((gate, up), dim=-1))

    return factory


FACTORIES = {"recompute_eager": _factory(recompute_eager), "recompute_compiled": _factory(recompute_compiled)}


# ---------------------------------------------------------------------------------------------------------------------
# Standalone check: accuracy, time (CUDA events), memory kept for the backward, peak.
# ---------------------------------------------------------------------------------------------------------------------
def _saved_bytes(fn, x) -> int:
    """Bytes the autograd keeps for the backward (distinct tensors, the input itself counted)."""
    seen: dict[int, int] = {}

    def pack(t):
        seen[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn(x)
    del out
    return sum(seen.values())


def _time(fn, x, dy, warmup=3, reps=20) -> tuple[float, float, float]:
    f, b = [], []
    for i in range(warmup + reps):
        e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        e0.record()
        out = fn(x)
        e1.record()
        out.backward(dy)
        e2.record()
        torch.cuda.synchronize()
        if i >= warmup:
            f.append(e0.elapsed_time(e1))
            b.append(e1.elapsed_time(e2))
        x.grad = None
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn(x)
    out.backward(dy)
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    x.grad = None
    return statistics.median(f), statistics.median(b), peak


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-30))


def run(tokens: int, std: float, rtol: float) -> list[dict]:
    n = tokens * TOP_K  # one slot per (token, chosen expert)
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = (torch.randn(n, 2 * INTERMEDIATE, device="cuda", generator=gen) * std).to(torch.bfloat16)
    dy = torch.randn(n, INTERMEDIATE, device="cuda", generator=gen).to(torch.bfloat16)
    x.requires_grad_(True)

    ref_out = production_packed(x)
    ref_out.backward(dy)
    ref_grad, x.grad = x.grad.clone(), None

    rows = []
    for name, fn in (("production", production_packed), ("recompute_eager", recompute_eager),
                     ("recompute_compiled", recompute_compiled)):
        out = fn(x)
        out.backward(dy)
        out_rel, grad_rel = _rel(out, ref_out), _rel(x.grad, ref_grad)
        bitwise = bool(torch.equal(out, ref_out) and torch.equal(x.grad, ref_grad))
        x.grad = None
        fwd_ms, bwd_ms, peak = _time(fn, x, dy)
        rows.append({
            "tokens": tokens, "candidate": name, "out_rel": out_rel, "grad_rel": grad_rel, "bitwise": bitwise,
            "ok": out_rel <= rtol and grad_rel <= rtol, "fwd_ms": fwd_ms, "bwd_ms": bwd_ms,
            "saved_mib": _saved_bytes(fn, x) / 2**20, "peak_mib": peak,
        })
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    p.add_argument("--std", type=float, default=1.0, help="gate_up std deviation (read it from the bench capture)")
    p.add_argument("--rtol", type=float, default=1e-2)
    a = p.parse_args()
    print("| tokens | candidate | ok | bitwise | out max_rel | grad max_rel | fwd ms | bwd ms | saved MiB | peak MiB |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for t in a.tokens:
        for r in run(t, a.std, a.rtol):
            print(f"| {r['tokens']} | {r['candidate']} | {'yes' if r['ok'] else 'NO'} | {'yes' if r['bitwise'] else 'no'} "
                  f"| {r['out_rel']:.1e} | {r['grad_rel']:.1e} | {r['fwd_ms']:.3f} | {r['bwd_ms']:.3f} "
                  f"| {r['saved_mib']:.0f} | {r['peak_mib']:.0f} |")


if __name__ == "__main__":
    main()
