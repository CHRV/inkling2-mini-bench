"""Production AttnRes (Halo patch _block_attention_residual_forward) passed to torch.compile: Inductor fuses cat,
fp32 conversion, norm, scores, softmax over the blocks and weighted sum, forward and backward. Compiled on the GPU in
build() (Inductor does not compile without a GPU): the build time shows it."""

import torch


torch._dynamo.config.recompile_limit = 256  # 12 shapes x (with / without gradient): one variant each
torch._dynamo.config.accumulated_recompile_limit = 4096


def build(ref, ctx):
    module = ctx.case.module
    forward = type(module).forward  # the forward patched by Halo

    def fn(block_states, partial_block_states):
        return forward(module, block_states, partial_block_states)

    compiled = torch.compile(fn, dynamic=False, fullgraph=True)
    args, _ = ctx.case.make_inputs(0)
    warm = [a.detach().clone().requires_grad_(a.requires_grad) for a in args]
    outs = compiled(*warm)
    torch.autograd.backward(list(outs), [torch.ones_like(o) for o in outs])  # also compiles the backward
    with torch.no_grad():
        compiled(*warm)  # and the variant without gradient (the checkpoint's forward)
    return compiled
