"""Ground truth: the row's own step (scripts/training/sft.py with the row's config, REF_SEQ/REF_BATCH
of the point), profiled by Halo's TorchProfilerCallback (enable_torch_profiler), with the record_function labels
"ink/<unit>/<fwd|recompute>" set by the bench hooks (units.Recorder in annotate mode: no kernel added, no
numerics changed). This module aggregates the Chrome trace:

- each GPU kernel is attached, through the correlation of its launch, to the innermost ink/* label that contains this
  launch (fwd or recompute phase), otherwise to the backward op that launches it, linked to its forward by the
  autograd sequence number ("Sequence number" / "Fwd thread id") and then to the forward's label (bwd phase);
- per profiled step: sum of the kernels, busy GPU time (union of the intervals), wall time of the step (span
  ProfilerStep#N); the wall - busy gap is the time the GPU waits for the host (launches, Python, synchronizations):
  measured, not assumed.

Launch: modal_bench.py::profile_gpu (via kit_run.py profile). Aggregation only:
    python profile_step.py <trace.json[.gz]> --out <prefix> [--units <units.json>] [--wall-ms <unprofiled step>]
"""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
import re
from collections import defaultdict

KERNEL_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}
LAUNCH_CATS = {"cuda_runtime", "cuda_driver"}
BWD_OP = re.compile(r"(Backward\d*$|^autograd::engine::evaluate_function)")


def load_trace(path: str) -> list[dict]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        data = json.load(f)
    events = data["traceEvents"] if isinstance(data, dict) else data
    return [e for e in events if e.get("ph") == "X" and "dur" in e]


class _Intervals:
    """Nested intervals of one thread; innermost(ts) = the one containing ts with the latest start."""

    def __init__(self, items: list[tuple[float, float, object]]):
        items.sort(key=lambda x: (x[0], -x[1]))
        self.starts = [s for s, _, _ in items]
        self.items = items

    def innermost(self, ts: float, scan: int = 20000):
        i = bisect.bisect_right(self.starts, ts) - 1
        n = 0
        while i >= 0 and n < scan:
            s, end, val = self.items[i]
            if end >= ts:
                return val
            i -= 1
            n += 1
        return None


def _union(intervals: list[tuple[float, float]]) -> float:
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def aggregate(events: list[dict], label_prefix: str = "ink/") -> dict:
    by_tid_ann, by_tid_bwd = defaultdict(list), defaultdict(list)
    steps, ops, kernels, launches = [], [], [], {}
    for e in events:
        cat, name = e.get("cat", ""), e.get("name", "")
        end = e["ts"] + e["dur"]
        if name.startswith("ProfilerStep#"):
            if cat != "gpu_user_annotation":  # the GPU-side copy of a step is not counted a second time
                steps.append((e["ts"], end, name))
        elif cat == "user_annotation" and name.startswith(label_prefix):
            by_tid_ann[(e["pid"], e["tid"])].append((e["ts"], end, name))
        elif cat == "cpu_op":
            ops.append(e)
        elif cat in KERNEL_CATS:
            kernels.append(e)
        elif cat in LAUNCH_CATS and "correlation" in e.get("args", {}):
            launches[e["args"]["correlation"]] = e
    ann = {tid: _Intervals(v) for tid, v in by_tid_ann.items()}

    def label_at(tid, ts):
        iv = ann.get(tid)
        return iv.innermost(ts) if iv else None

    # forward: autograd sequence number -> [(ts, unit of the innermost ink label, or None)]. The "Fwd thread id" of the
    # backward ops is an internal torch counter, not the trace's tid: take the forward with the same number that is the
    # most recent before the backward op (numbers are per thread; the most recent one settles it in practice).
    fwd_by_seq = defaultdict(list)
    for e in ops:
        seq = e.get("args", {}).get("Sequence number")
        if seq is None or BWD_OP.search(e["name"]):
            continue
        lab = label_at((e["pid"], e["tid"]), e["ts"])
        fwd_by_seq[seq].append((e["ts"], lab.split("/")[1] if lab else None))
    for lst in fwd_by_seq.values():
        lst.sort(key=lambda x: x[0])
    for e in ops:
        args = e.get("args", {})
        seq = args.get("Sequence number")
        if not BWD_OP.search(e["name"]) or seq is None or seq not in fwd_by_seq:
            continue
        cands = fwd_by_seq[seq]
        i = bisect.bisect_right([t for t, _ in cands], e["ts"]) - 1
        unit = cands[i][1] if i >= 0 else None
        if unit is not None:
            by_tid_bwd[(e["pid"], e["tid"])].append((e["ts"], e["ts"] + e["dur"], unit))
    bwd = {tid: _Intervals(v) for tid, v in by_tid_bwd.items()}

    cpu_mode = not kernels
    if cpu_mode:
        # CPU smoke test: the CPU leaf operations stand in for kernels and launches.
        per_tid = defaultdict(list)
        for e in ops:
            per_tid[(e["pid"], e["tid"])].append(e)
        work = []
        for lst in per_tid.values():
            lst.sort(key=lambda x: x["ts"])
            for i, e in enumerate(lst):
                if i + 1 < len(lst) and lst[i + 1]["ts"] < e["ts"] + e["dur"]:
                    continue
                work.append((e, (e["pid"], e["tid"]), e["ts"]))
    else:
        work = []
        for k in kernels:
            launch = launches.get(k.get("args", {}).get("correlation"))
            if launch is None:
                work.append((k, None, None))
            else:
                work.append((k, (launch["pid"], launch["tid"]), launch["ts"]))

    if not steps and (ops or kernels):
        # Trace without a ProfilerStep window (session without step()): the whole trace counts as one step.
        first = min(e["ts"] for e in ops + kernels)
        last = max(e["ts"] + e["dur"] for e in ops + kernels)
        steps.append((first, last, "whole_trace"))
    steps.sort()
    step_starts = [s for s, _, _ in steps]
    per_step = defaultdict(lambda: {"kernel_us": 0.0, "intervals": [], "labels": defaultdict(float)})
    totals = defaultdict(float)
    for item, tid, ts in work:
        dur = item["dur"]
        if tid is None:
            label = "unattributed/no_launch"
            ref_ts = item["ts"]
        else:
            ref_ts = ts
            lab = label_at(tid, ts)
            if lab is not None:
                label = lab[len(label_prefix):]
            else:
                b = bwd[tid].innermost(ts) if tid in bwd else None
                label = f"{b}/bwd" if b is not None else "other"
        i = bisect.bisect_right(step_starts, ref_ts) - 1
        step = steps[i][2] if i >= 0 and ref_ts <= steps[i][1] else "outside_steps"
        s = per_step[step]
        s["kernel_us"] += dur
        s["intervals"].append((item["ts"], item["ts"] + dur))
        s["labels"][label] += dur
        totals[label] += dur

    step_rows = []
    for s0, s1, name in steps:
        s = per_step.get(name)
        if s is None:
            continue
        busy = _union(s["intervals"])
        step_rows.append({
            "step": name,
            "wall_ms": (s1 - s0) / 1e3,
            "kernel_sum_ms": s["kernel_us"] / 1e3,
            "gpu_busy_ms": busy / 1e3,
            "gpu_idle_ms": (s1 - s0 - busy) / 1e3,
        })
    n = max(len(step_rows), 1)
    labels = defaultdict(float)
    for row in step_rows:
        for k, v in per_step[row["step"]]["labels"].items():
            labels[k] += v / 1e3 / n
    return {
        "mode": "cpu_ops" if cpu_mode else "cuda_kernels",
        "steps": step_rows,
        "mean_per_step_ms": {k: v for k, v in sorted(labels.items(), key=lambda kv: -kv[1])},
        "mean_wall_ms": sum(r["wall_ms"] for r in step_rows) / n if step_rows else None,
        "mean_gpu_busy_ms": sum(r["gpu_busy_ms"] for r in step_rows) / n if step_rows else None,
        "mean_kernel_sum_ms": sum(r["kernel_sum_ms"] for r in step_rows) / n if step_rows else None,
        "outside_steps_ms": per_step["outside_steps"]["kernel_us"] / 1e3 if "outside_steps" in per_step else 0.0,
    }


def by_unit(agg: dict) -> dict:
    """{unit: {fwd, recompute, bwd, total}} in ms/step; 'other' = kernels outside a label (optimizer, cat, adds...)."""
    out = defaultdict(lambda: defaultdict(float))
    for label, ms in agg["mean_per_step_ms"].items():
        parts = label.split("/")
        unit, phase = (parts[0], parts[1]) if len(parts) >= 2 else (label, "total")
        out[unit][phase] += ms
        out[unit]["total"] += ms if phase != "total" else 0.0
    return {u: dict(v) for u, v in sorted(out.items(), key=lambda kv: -kv[1].get("total", 0))}


def reconcile(agg: dict, units: dict | None, wall_unprofiled_ms: float | None) -> dict:
    r = {
        "wall_step_unprofiled_ms": wall_unprofiled_ms,
        "wall_step_profiled_ms": agg["mean_wall_ms"],
        "gpu_kernel_sum_ms": agg["mean_kernel_sum_ms"],
        "gpu_busy_ms": agg["mean_gpu_busy_ms"],
        "gpu_idle_in_step_ms": (agg["mean_wall_ms"] - agg["mean_gpu_busy_ms"]) if agg["mean_wall_ms"] else None,
    }
    if units:
        rec = units["reconciliation"]
        r["units_sum_leaf_ms"] = rec["sum_leaf_ms"]
        r["units_estimated_step_ms"] = rec["estimated_step_ms"]
        if agg["mean_gpu_busy_ms"] and rec["estimated_step_ms"]:
            r["units_vs_gpu_busy_ms"] = rec["estimated_step_ms"] - agg["mean_gpu_busy_ms"]
    r["how"] = (
        "pas mur (sans profileur) = temps GPU occupé + attente de l'hôte. gpu_idle_in_step = surcoût hôte/lancement "
        "mesuré dans le pas profilé (le profileur l'augmente : on lit aussi le pas non profilé). La somme des unités "
        "isolées (units.py, × appels/pas) se compare à gpu_busy : l'écart vient des noyaux hors unités ('other' : "
        "optimiseur, cat des états de bloc, additions résiduelles) et des effets de contexte (cache, file pleine)."
    )
    return r


def to_markdown(agg: dict, rec: dict, point: str) -> str:
    lines = [f"# Profil du pas de la ligne — point {point} ({agg['mode']})", "", "## Réconciliation", ""]
    for k, v in rec.items():
        if k != "how":
            lines.append(f"- {k} : {v:.2f}" if isinstance(v, float) else f"- {k} : {v}")
    lines += [f"- {rec['how']}", "", "## Pas profilés", "", "| pas | mur ms | somme noyaux ms | GPU occupé ms | GPU inactif ms |",
              "|---|---|---|---|---|"]
    for s in agg["steps"]:
        lines.append(f"| {s['step']} | {s['wall_ms']:.2f} | {s['kernel_sum_ms']:.2f} | {s['gpu_busy_ms']:.2f} | "
                     f"{s['gpu_idle_ms']:.2f} |")
    wall = agg["mean_wall_ms"] or 0
    lines += ["", "## Où passe le temps GPU, par unité (ms/pas, moyenne des pas profilés)", "",
              "| unité | fwd | recompute | bwd | total | % du pas mur |", "|---|---|---|---|---|---|"]
    for unit, ph in by_unit(agg).items():
        tot = ph.get("total", 0.0)
        lines.append(f"| {unit} | {ph.get('fwd', 0):.2f} | {ph.get('recompute', 0):.2f} | {ph.get('bwd', 0):.2f} | "
                     f"{tot:.2f} | {100 * tot / wall if wall else 0:.1f} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--out", required=True)
    p.add_argument("--units")
    p.add_argument("--wall-ms", type=float)
    p.add_argument("--point", default="?")
    a = p.parse_args(argv)
    agg = aggregate(load_trace(a.trace))
    units = json.load(open(a.units)) if a.units else None
    rec = reconcile(agg, units, a.wall_ms)
    json.dump({"aggregate": agg, "by_unit": by_unit(agg), "reconciliation": rec}, open(a.out + ".json", "w"), indent=1)
    open(a.out + ".md", "w").write(to_markdown(agg, rec, a.point))
    print(open(a.out + ".md").read())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
