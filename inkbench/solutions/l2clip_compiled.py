"""Production ScaledL2Clip / LogScaledL2Clip passed to torch.compile: Inductor fuses float, scale, the per-head norm,
clamp, (log-scale) and conversion into one kernel per direction."""

import torch

torch._dynamo.config.recompile_limit = 64


def build(ref, ctx):
    module = ctx.case.module
    forward = type(module).forward

    def fn(*args):
        return forward(module, *args)

    compiled = torch.compile(fn, dynamic=False, fullgraph=True)
    args, _ = ctx.case.make_inputs(0)
    warm = [a.detach().clone().requires_grad_(a.requires_grad) if a.is_floating_point() else a for a in args]
    compiled(*warm).float().sum().backward()
    with torch.no_grad():
        compiled(*warm)
    return compiled
