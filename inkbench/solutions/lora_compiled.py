"""The production PEFT lora.Linear layer passed to torch.compile (full graph: fp32 copy of x, two fp32 GEMMs, scale,
sum and cast fused around the GEMMs)."""

import torch

torch._dynamo.config.recompile_limit = 64


def build(ref, ctx):
    compiled = torch.compile(ref, dynamic=False)
    args, _ = ctx.case.make_inputs(0)
    warm = [a.detach().clone().requires_grad_(a.requires_grad) for a in args]
    compiled(*warm).float().sum().backward()
    with torch.no_grad():
        compiled(*warm)
    return compiled
