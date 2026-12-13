"""Example candidate for the moe_swiglu_softcap unit: Inkling's soft-capped SwiGLU as an autograd.Function that
keeps ONLY the gate_up input (bf16) and recomputes the rest in the backward, instead of the ~6 fp32 tensors the
production path keeps. Same formula, fp32 computation, output at the input dtype.

Production call replaced: EPInkling2LoopMoELayer._glu_combine_packed(gate_up) (bound method of the EP layer), with
gate_up [N, 2*I] = [gate | up]. This file is sent as a string to UnitBench (never built into the image).

Production: act(g, u) = c_g * tanh(g / c_g) * sigmoid(g) * c_u * tanh(u / c_u)."""

import torch

UNIT = "moe_swiglu_softcap"
RTOL = 4e-3  # one bf16 ulp (2^-8): output and gradients in bf16, with a different fp32 operation order


class _SoftcappedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up, c_g, c_u):
        ctx.save_for_backward(gate_up)
        ctx.c_g, ctx.c_u = c_g, c_u
        g, u = gate_up.float().chunk(2, dim=-1)
        out = c_g * torch.tanh(g / c_g) * torch.sigmoid(g) * (c_u * torch.tanh(u / c_u))
        return out.to(gate_up.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        (gate_up,) = ctx.saved_tensors
        c_g, c_u = ctx.c_g, ctx.c_u
        g, u = gate_up.float().chunk(2, dim=-1)
        tg, tu, sg = torch.tanh(g / c_g), torch.tanh(u / c_u), torch.sigmoid(g)
        a = c_g * tg * sg  # gate factor
        up = c_u * tu
        go = grad_out.float()
        d_g = go * up * ((1 - tg * tg) * sg + c_g * tg * sg * (1 - sg))
        d_u = go * a * (1 - tu * tu)
        return torch.cat([d_g, d_u], dim=-1).to(gate_up.dtype), None, None


def candidate(base):
    """base: the bound method _glu_combine_packed of the production EP layer."""
    layer = base.__self__
    act = layer.act_fn
    c_g, c_u = float(act.gate_softcap.softcap), float(act.up_softcap.softcap)

    def fused(gate_up):
        return _SoftcappedSwiGLU.apply(gate_up, c_g, c_u)

    return fused
