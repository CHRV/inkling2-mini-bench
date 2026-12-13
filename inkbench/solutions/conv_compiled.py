"""Production short convolutions (ShortConvolution, DynamicShortConvolution) passed to torch.compile."""

import torch

torch._dynamo.config.recompile_limit = 64


def build(ref, ctx):
    module = ctx.case.module
    forward = type(module).forward

    def fn(*args):
        return forward(module, *args)

    compiled = torch.compile(fn, dynamic=False, fullgraph=True)
    args, _ = ctx.case.make_inputs(0)
    warm = [a.detach().clone().requires_grad_(a.requires_grad) for a in args]
    compiled(*warm).float().sum().backward()
    with torch.no_grad():
        compiled(*warm)
    return compiled
