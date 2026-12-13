"""Diagnostic of the LoRA gradient gap (base vs installed), same weights and batch, no optimizer step
between variants: per-tensor metrics (norms, gap, cosine), a control without our kernels (Halo's GLU output
nudged by one bf16 ulp on 1/dose of the elements, Halo's backward), top-8 routing frozen to the base's, and dtypes
of the input/output of each replaced module (base vs installed)."""

import json
import os

import torch

from inkbench import install as ins

DRAWS, DRAWS_FROZEN = 6, 3  # control draws (dose 1/256, offsets 0..n-1), free and under frozen routing


def _grads(model):
    return {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}


def _per_tensor(base, cand):
    rows = []
    for n, g in base.items():
        c = cand.get(n)
        if c is None:
            rows.append({"name": n, "missing": True})
            continue
        gb, gc, d = g.norm().item(), c.norm().item(), (c - g).norm().item()
        cos = float((c.double() * g.double()).sum()) / max(gb * gc, 1e-300)
        rows.append({"name": n, "base": gb, "cand": gc, "diff": d, "rel": d / gb if gb else None, "cos": cos})
    return rows


def _summary(base, cand):
    rows = _per_tensor(base, cand)
    total = sum(r["base"] ** 2 for r in rows if "base" in r) ** 0.5
    diff = sum(r["diff"] ** 2 for r in rows if "diff" in r) ** 0.5
    candn = sum(r["cand"] ** 2 for r in rows if "cand" in r) ** 0.5
    dot = sum(r["cos"] * r["base"] * r["cand"] for r in rows if "cos" in r)
    live = [r for r in rows if r.get("base")]
    suspects = [r for r in live if r["cos"] < 0.9 or not 0.5 <= r["cand"] / r["base"] <= 2.0 or r["cand"] == 0]
    for r in suspects:
        r["share"] = r["base"] / total
    worst = sorted(live, key=lambda r: -r["rel"])[:5]
    return {"global_rel": diff / max(total, 1e-300), "global_cos": dot / max(total * candn, 1e-300),
            "min_cos": min((r["cos"] for r in live), default=None), "zero_base": len(rows) - len(live),
            "suspects": [{k: r[k] for k in ("name", "base", "cand", "cos", "share")} for r in suspects],
            "worst_rel": [{k: round(r[k], 6) if isinstance(r[k], float) else r[k] for k in ("name", "rel", "cos", "base", "cand")}
                          for r in worst]}


class _Routing:
    """Records the top-k indices of each call (per MoE layer, in call order), then replays them."""

    def __init__(self, model):
        self.layers = [m for m in model.modules() if hasattr(type(m), "_apply_routing_replay")
                       and type(m).__name__.startswith("EPInkling2")]
        self.mode, self.rec, self.cur, self.flips, self.total = None, {}, {}, 0, 0
        for m in self.layers:
            orig = m._apply_routing_replay

            def hook(idx, m=m, orig=orig):
                idx = orig(idx)
                if self.mode == "record":
                    self.rec.setdefault(m, []).append(idx.detach().clone())
                elif self.mode == "replay":
                    n = self.cur.get(m, 0)
                    forced = self.rec[m][n]
                    self.cur[m] = n + 1
                    if forced.shape != idx.shape:
                        raise RuntimeError(f"frozen routing: shape {tuple(idx.shape)} vs {tuple(forced.shape)}")
                    self.flips += int((idx.sort(-1)[0] != forced.sort(-1)[0]).any(-1).sum())
                    self.total += idx.shape[0]
                    return forced
                return idx

            m.__dict__["_apply_routing_replay"] = hook

    def start(self, mode):
        self.mode, self.cur, self.flips, self.total = mode, {}, 0, 0
        if mode == "record":
            self.rec = {}

    def check(self):
        """Every recorded call has been replayed."""
        bad = {type(m).__name__: (len(self.rec[m]), self.cur.get(m, 0)) for m in self.rec if len(self.rec[m]) != self.cur.get(m, 0)}
        if bad:
            raise RuntimeError(f"frozen routing: number of calls differs {bad}")
        return {"rows_flipped": self.flips, "rows": self.total, "rate": self.flips / max(self.total, 1)}


class _GluNudge:
    """Output of Halo's _glu_combine_packed nudged by one bf16 ulp (towards larger magnitude) on the elements
    whose index is a multiple of dose; a function of the index only, so the recompute repeats the same nudge;
    Halo's gradient unchanged (identity in backward)."""

    def __init__(self, model):
        self.dose, self.offset = 0, 0
        self.layers = [m for m in model.modules() if hasattr(type(m), "_glu_combine_packed")]
        for m in self.layers:
            orig = m._glu_combine_packed

            def glu(gate_up, orig=orig):
                out = orig(gate_up)
                if not self.dose or out.dtype != torch.bfloat16:
                    return out
                flat = out.reshape(-1)
                mask = (torch.arange(flat.numel(), device=out.device) + self.offset) % self.dose == 0
                bumped = torch.where(mask, (flat.view(torch.int16) + 1).view(torch.bfloat16), flat).view_as(out)
                return out + (bumped - out).detach()

            m.__dict__["_glu_combine_packed"] = glu


def _sig(x):
    if torch.is_tensor(x):
        return [str(x.dtype).removeprefix("torch."), list(x.shape)]
    if isinstance(x, (tuple, list)):
        return [_sig(v) for v in x]
    if isinstance(x, dict):
        return {k: _sig(v) for k, v in x.items()}
    return None


def _recording_install(model, passthrough, calls):
    """install(), where each replacement that _set_forward sets records (inputs, output). passthrough: the
    original method in place of ours (Halo's dtypes, same call points)."""
    names = {m: n for n, m in model.named_modules()}
    real = ins._set_forward

    def patched(m, name, fn, undo):
        target = getattr(m, name) if passthrough else fn
        key = f"{type(m).__name__}.{name}"

        def wrapped(*a, _t=target, _k=key, **k):
            out = _t(*a, **k)
            calls.setdefault(_k, set()).add(json.dumps([_sig(a), _sig(out)]))
            return out

        real(m, name, wrapped, undo)

    ins._set_forward = patched
    try:
        return ins.install(model)
    finally:
        ins._set_forward = real


def run(trainer, model, batch, loss_fn, out_dir):
    """loss_fn(trainer, model, batch, grads): loss of one step without optimizer, gradients copied into grads."""
    report = {}
    routing, nudge = _Routing(model), _GluNudge(model)

    def grads_of(tag, install=False, route=None, dose=0, offset=0, units=None):
        saved_units = os.environ.get("INKBENCH_INSTALL")
        if units is not None:
            os.environ["INKBENCH_INSTALL"] = units
        try:
            undo = ins.install(model) if install else []
        finally:
            if units is not None:
                if saved_units is None:
                    os.environ.pop("INKBENCH_INSTALL", None)
                else:
                    os.environ["INKBENCH_INSTALL"] = saved_units
        routing.start(route)
        nudge.dose, nudge.offset = dose, offset
        g = {}
        try:
            loss = loss_fn(trainer, model, batch, g)
        finally:
            nudge.dose, nudge.offset = 0, 0
            for u in undo:
                u()
        info = {"loss": loss}
        if route == "replay":
            info["routing"] = routing.check()
        routing.start(None)
        report.setdefault("losses", {})[tag] = info
        print(f"[gradaudit] {tag}: {json.dumps(info)}", flush=True)
        return g

    for state in ("trained", "B0"):
        saved = {}
        if state == "B0":  # as at step 1 of the jury: B zero (A stays as after the trainer's steps)
            for n, p in model.named_parameters():
                if p.requires_grad and "lora_B" in n:
                    saved[n] = p.detach().clone()
                    p.data.zero_()
        try:
            base = grads_of(f"{state}/base", route="record")
            res = {"A/A": _summary(base, grads_of(f"{state}/base2"))}
            ours = grads_of(f"{state}/ours", install=True)
            res["ours"] = _summary(base, ours)
            res["ours_glu_only"] = _summary(base, grads_of(f"{state}/ours_glu", install=True, units="glu"))
            res["nudge_1/1"] = _summary(base, grads_of(f"{state}/nudge_1", dose=1))
            for off in range(DRAWS):  # control draws: same dose, shifted elements
                res[f"nudge_1/256@{off}"] = _summary(base, grads_of(f"{state}/nudge_256@{off}", dose=256, offset=off))
            res["frozen/base"] = _summary(base, grads_of(f"{state}/base_frozen", route="replay"))
            res["frozen/ours"] = _summary(base, grads_of(f"{state}/ours_frozen", install=True, route="replay"))
            res["frozen/ours_glu_only"] = _summary(base, grads_of(f"{state}/ours_glu_frozen", install=True, route="replay",
                                                                  units="glu"))
            res["frozen/nudge_1/1"] = _summary(base, grads_of(f"{state}/nudge_1_frozen", route="replay", dose=1))
            for off in range(DRAWS_FROZEN):
                res[f"frozen/nudge_1/256@{off}"] = _summary(base, grads_of(f"{state}/nudge_256_frozen@{off}", route="replay",
                                                                         dose=256, offset=off))
            draws = [v["global_rel"] for k, v in res.items() if k.startswith("nudge_1/256@")]
            frozen_draws = [v["global_rel"] for k, v in res.items() if k.startswith("frozen/nudge_1/256@")]
            res["control_spread"] = {"free": [min(draws), sum(draws) / len(draws), max(draws)],
                                     "frozen": [min(frozen_draws), sum(frozen_draws) / len(frozen_draws), max(frozen_draws)]}
            if state == "trained":
                torch.save({"base": base, "ours": ours}, os.path.join(out_dir, "grads_trained.pt"))
        finally:
            for n, p in model.named_parameters():
                if n in saved:
                    p.data.copy_(saved[n])
        report[state] = res
        for k, v in res.items():
            if k == "control_spread":
                print(f"[gradaudit] {state} control 1/256 (min, mean, max): {v}", flush=True)
                continue
            print(f"[gradaudit] {state} {k}: rel {v['global_rel']:.4f} cos {v['global_cos']:.6f} min_cos {v['min_cos']} "
                  f"suspects {len(v['suspects'])} zero_base {v['zero_base']}", flush=True)

    # dtypes at the boundaries of the replaced modules: original vs ours, same calls
    sides = {}
    for side, passthrough in (("halo", True), ("ours", False)):
        calls = {}
        undo = _recording_install(model, passthrough, calls)
        try:
            loss_fn(trainer, model, batch, None)
        finally:
            for u in undo:
                u()
        sides[side] = {k: sorted(v) for k, v in calls.items()}
    diff = {k: {"halo": sides["halo"].get(k), "ours": sides["ours"].get(k)}
            for k in set(sides["halo"]) | set(sides["ours"]) if sides["halo"].get(k) != sides["ours"].get(k)}
    report["dtypes"] = {"modules": sorted(sides["ours"]), "different": diff}
    print(f"[gradaudit] dtypes: {len(sides['ours'])} methods replaced, {len(diff)} different", flush=True)
    for k, v in diff.items():
        print(f"[gradaudit]   {k}: halo {v['halo']} / ours {v['ours']}", flush=True)
    with open(os.path.join(out_dir, "gradaudit.json"), "w") as f:
        json.dump(report, f, indent=1, default=str)
    return report
