"""Production message gate (Halo patch _message_gate_forward) passed to torch.compile: Inductor fuses norms, cat,
conversions, tanh and the combination; the three projections (down 2H->64, forget/message 64->H) stay as cuBLAS
mm calls."""

import torch

torch._dynamo.config.recompile_limit = 64


def build(ref, ctx):
    module = ctx.case.module
    forward = type(module).forward

    def fn(hidden_states, message):
        return forward(module, hidden_states, message)

    compiled = torch.compile(fn, dynamic=False, fullgraph=True)
    args, _ = ctx.case.make_inputs(0)
    warm = [a.detach().clone().requires_grad_(a.requires_grad) for a in args]
    compiled(*warm).sum().backward()
    with torch.no_grad():
        compiled(*warm)
    return compiled
