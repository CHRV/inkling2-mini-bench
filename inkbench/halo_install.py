"""Installers for kit_run.py units --install (A/B in the same process): the kernels built into Halo, with or without
the adaptive checkpointing of their callback. Run with HALO_INKLING2_MINI_KERNELS=0 so the base is bare Halo."""

import os

from halo.callbacks.inkling2_mini_kernels import Inkling2MiniKernelsCallback
from halo.models.families.inkling2_mini_kernels import apply_inkling2_mini_kernels


def kernels(model):
    return apply_inkling2_mini_kernels(model)


def kernels_unchecked_graphed(model):
    """Probe: kernels + plan, then the layers that are not looped and not checkpointed, captured as CUDA graphs
    (forward and backward) by torch.cuda.make_graphed_callables, on the real arguments of their first call."""
    import torch

    undo = kernels_unchecked(model)
    callback_layers = [m for m in model.modules() if type(m).__name__.endswith("DecoderLayer")]
    start, end = 6, 18
    targets = [(i, layer) for i, layer in enumerate(callback_layers)
               if not layer.gradient_checkpointing and not start <= i < end]
    state = {"done": False}

    def capture(module, args, kwargs):
        if state["done"] or not torch.is_grad_enabled():
            return None
        state["done"] = True
        report = []
        for index, layer in targets:
            report.append((index, _graph_layer(layer, args, kwargs)))
        print("[graph] captured layers:", report, flush=True)
        return None

    handle = callback_layers[0].register_forward_pre_hook(capture, with_kwargs=True)
    return [*undo, handle.remove]


def _graph_layer(layer, args, kwargs):
    import torch

    tensors = [a for a in args if isinstance(a, torch.Tensor)]
    try:
        names = [k for k, v in kwargs.items() if isinstance(v, torch.Tensor)]
        sample = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in tensors) + tuple(
            kwargs[k].detach().clone() for k in names)
        static = {k: v for k, v in kwargs.items() if k not in names}

        class _Call(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = layer

            def forward(self, *xs):
                pos, kw = xs[: len(tensors)], dict(zip(names, xs[len(tensors):]))
                out = self.layer(*pos, **kw, **static)
                return tuple(o for o in (out if isinstance(out, tuple) else (out,)) if isinstance(o, torch.Tensor))

        torch.cuda.make_graphed_callables(_Call(), (sample,), num_warmup_iters=3)
        return "ok"
    except Exception as exc:  # noqa: BLE001  (probe: we want the cause)
        return f"{type(exc).__name__}: {str(exc)[:300]}"


def kernels_unchecked(model):
    """Kernels + plan of the callback; the peak read is that of the base steps preceding the installation."""
    callback = Inkling2MiniKernelsCallback()
    callback.on_train_begin(None, None, None, model=model)
    if callback._hook is not None:
        callback._tokens = int(os.environ["INK_TOKENS"])
        callback.on_step_end(None, None, None)
    return [lambda: callback.on_train_end(None, None, None)]


def kernels_graphed_trunk(model):
    """Probe: kernels, no checkpointed layer, and the whole text model (forward and backward) captured into a CUDA graph
    by torch.cuda.make_graphed_callables at its shape, replayed afterwards; another shape or a refused capture
    takes the eager path."""
    import torch
    from transformers.models.inkling2_loop.modeling_inkling2_loop import MoeModelOutputWithPast

    undo = list(apply_inkling2_mini_kernels(model))
    layers = [m for m in model.modules() if type(m).__name__.endswith("DecoderLayer")]
    for layer in layers:
        layer.gradient_checkpointing = False
    text = next(m for m in model.modules() if type(m).__name__ == "Inkling2LoopTextModel")
    original = text.forward
    state = {"key": None, "graphed": None, "failed": None, "static": None}

    class _Trunk(torch.nn.Module):
        def __init__(self, names, static):
            super().__init__()
            self.text, self.names, self.static = text, names, static

        def forward(self, *tensors):
            out = original(**dict(zip(self.names, tensors)), **self.static)
            return out.last_hidden_state

    def forward(**kwargs):
        tensors = {k: v for k, v in kwargs.items() if isinstance(v, torch.Tensor)}
        static = {k: v for k, v in kwargs.items() if not isinstance(v, torch.Tensor)}
        eligible = (state["failed"] is None and "inputs_embeds" in tensors and kwargs.get("cache") is None
                    and torch.is_grad_enabled() and text.training)
        if not eligible:
            return original(**kwargs)
        names = sorted(tensors)
        key = (tuple(names), tuple(tuple(tensors[n].shape) for n in names), tuple(sorted(static.items(), key=str)))
        if state["key"] != key:
            try:
                sample = tuple(tensors[n].detach().clone().requires_grad_(tensors[n].requires_grad) for n in names)
                state["graphed"] = torch.cuda.make_graphed_callables(_Trunk(names, static), sample,
                                                                     num_warmup_iters=3, allow_unused_input=True)
                state["key"] = key
                for p in model.parameters():
                    p.grad = None
                print(f"[graph] trunk captured, inputs {names}, static {sorted(static)}", flush=True)
            except Exception as exc:  # noqa: BLE001  (probe: we want the cause)
                state["failed"] = f"{type(exc).__name__}: {str(exc)[:800]}"
                print(f"[graph] capture refused: {state['failed']}", flush=True)
                return original(**kwargs)
        return MoeModelOutputWithPast(last_hidden_state=state["graphed"](*(tensors[n] for n in names)))

    text.forward = forward

    def restore():
        text.__dict__.pop("forward", None)
        for layer in layers:
            layer.gradient_checkpointing = True

    return [*undo, restore]


def callback_steps(model):
    """The row's callback as is (kernels, two-phase checkpointing plan, the trunk's CUDA graph), its
    on_step_begin/on_step_end called at each call of the whole model, since the bench does not run callbacks."""
    callback = Inkling2MiniKernelsCallback()
    callback.on_train_begin(None, None, None, model=model)
    calls = {"n": 0}

    def step(module, args, kwargs):
        if calls["n"]:
            callback.on_step_end(None, None, None)
        calls["n"] += 1
        callback.on_step_begin(None, None, None)

    handle = model.register_forward_pre_hook(step, with_kwargs=True)

    def report():
        layers = callback._layers or []
        print(f"[callback] {calls['n']} steps, "
              f"{sum(not l.gradient_checkpointing for l in layers)}/{len(layers)} layers "
              f"without checkpoint, graph {'set' if callback._graph is not None else 'absent'}"
              + (f", captured={callback._graph._key is not None}, failed={callback._graph._failed}"
                 if callback._graph else ""),
              flush=True)

    # _uninstall undoes in reverse: the report first, before on_train_end restores the checkpoints.
    return [lambda: callback.on_train_end(None, None, None), handle.remove, report]


def mem_probe(model):
    """Memory probe: kernels, all layers checkpointed (the state of the first plan); at the 3rd model call, the
    allocated memory and the peak at each layer call (forward, recompute in the backward), around the text model and
    the head; the report, including the peak of the whole step, is printed at the 4th call."""
    import torch

    undo = list(apply_inkling2_mini_kernels(model))
    gib = 2**30
    text = next(m for m in model.modules() if type(m).__name__ == "Inkling2LoopTextModel")
    layers = [m for m in model.modules() if type(m).__name__.endswith("DecoderLayer")]
    head = next((m for n, m in model.named_modules() if n.endswith("lm_head")), None)
    state = {"n": 0, "log": []}

    def mark(name):
        if state["n"] == 3:
            state["log"].append((name, round(torch.cuda.memory_allocated() / gib, 2),
                                 round(torch.cuda.max_memory_allocated() / gib, 2), torch.is_grad_enabled()))

    def top(module, args, kwargs):
        state["n"] += 1
        if state["n"] == 3:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            mark("début du pas")
        if state["n"] == 4:
            print("[mem] name | allocated GiB | peak so far GiB | grad", flush=True)
            for row in state["log"]:
                print("[mem]", *row, flush=True)

    def step_end(*_):
        mark("fin du pas (avant l'appel suivant)")

    handles = [model.register_forward_pre_hook(top, with_kwargs=True)]
    handles.append(text.register_forward_pre_hook(lambda m, a: mark("texte : entrée")))
    handles.append(text.register_forward_hook(lambda m, a, o: mark("texte : sortie")))
    for i, layer in enumerate(layers):
        handles.append(layer.register_forward_pre_hook(lambda m, a, i=i: mark(f"couche {i} : entrée")))
        handles.append(layer.register_forward_hook(lambda m, a, o, i=i: mark(f"couche {i} : sortie")))
    if head is not None:
        handles.append(head.register_forward_pre_hook(lambda m, a: mark("tête : entrée")))
        handles.append(head.register_forward_hook(lambda m, a, o: mark("tête : sortie")))
    handles.append(model.register_forward_hook(lambda m, a, o: mark("modèle : sortie (perte calculée)")))

    def remove():
        for h in handles:
            h.remove()

    return [*undo, remove]

