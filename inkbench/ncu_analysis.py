"""Reads an inkbench ncu report (--profile mode): each kernel attached to its case and phase by its NVTX stack
(prof > c<i>:<phase>), weighted by the calls per step, with the six dimensions of the ncu-report skill (SM/DRAM
throughput, tensor cores, occupancy, geometry, "Est. Speedup" rules). Runs on CPU: ncu_report comes from the image."""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path


def _ncu_report():
    try:
        import ncu_report

        return ncu_report
    except ImportError:
        import shutil

        ncu = shutil.which("ncu")
        roots = [Path(ncu).resolve().parent] if ncu else []
        roots += sorted(Path("/usr/local").glob("cuda*/nsight-compute*")) + sorted(Path("/opt/nvidia").glob("nsight-compute/*"))
        for root in roots:
            sub = root / "extras" / "python"
            if (sub / "ncu_report.py").exists():
                sys.path.insert(0, str(sub))  # module shipped with ncu, outside our package
                import ncu_report

                return ncu_report
        raise


METRICS = {
    "dur_ns": ["gpu__time_duration.sum"],
    "sm_pct": ["sm__throughput.avg.pct_of_peak_sustained_elapsed"],
    "mem_pct": ["gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"],
    "dram_pct": ["gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed", "dram__throughput.avg.pct_of_peak_sustained_elapsed"],
    "tensor_pct": ["sm__pipe_tensor_op_gmma_cycles_active.avg.pct_of_peak_sustained_active",
                   "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
                   "sm__inst_executed_pipe_tensor_op_hmma.avg.pct_of_peak_sustained_active"],
    "occ_achieved": ["sm__warps_active.avg.pct_of_peak_sustained_active"],
    "occ_theory": ["sm__maximum_warps_per_active_cycle_pct"],
    "regs": ["launch__registers_per_thread"],
    "grid": ["launch__grid_size"],
    "block": ["launch__block_size"],
    "waves": ["launch__waves_per_multiprocessor"],
}


def _metric(action, names):
    for n in names:
        try:
            v = action[n].value()
            if v is not None:
                return float(v)
        except Exception:  # noqa: BLE001
            continue
    return None


def _nvtx(action) -> list[str]:
    try:
        state = action.nvtx_state()
        out = []
        for d in state.domains():
            out += list(state.domain_by_id(d).push_pop_ranges())
        return out
    except Exception:  # noqa: BLE001
        return []


def _rules(action, top: int = 2):
    try:
        rr = list(action.rule_results_as_dicts())
    except Exception:  # noqa: BLE001
        return []
    out = []
    for r in rr:
        est = r.get("estimated_speedup_pct") or 0.0
        try:
            est = float(est)
        except Exception:  # noqa: BLE001
            est = 0.0
        if est > 0:
            out.append((est, r.get("rule_name", "?")))
    return sorted(out, reverse=True)[:top]


PHASE_CALLS = {"fwd": ("fwd_nograd",), "recompute": ("fwd_grad", "recompute"), "bwd": ("bwd",)}


def analyze(report_path: str, table: list[dict]) -> dict:
    ncu = _ncu_report()
    rep = ncu.load_report(report_path)
    kernels, cur_case = [], None
    for r in range(rep.num_ranges()):
        rng = rep.range_by_idx(r)
        for i in range(rng.num_actions()):
            a = rng.action_by_idx(i)
            stack = _nvtx(a)
            tag = next((s for s in reversed(stack) if re.match(r"c\d+:", s)), None)
            if tag:
                case, phase = int(tag.split(":")[0][1:]), tag.split(":")[1]
                cur_case = case
            else:  # autograd thread: no NVTX stack; comes after the recompute of the current case
                case, phase = cur_case, "bwd"
            k = {"name": a.name(), "case": case, "phase": phase, **{k: _metric(a, v) for k, v in METRICS.items()},
                 "rules": _rules(a)}
            calls = table[case]["calls"] if case is not None and case < len(table) else {}
            k["calls"] = sum(calls.get(c, 0) for c in PHASE_CALLS.get(phase, ()))
            k["ms_per_step"] = (k["dur_ns"] or 0) / 1e6 * k["calls"]
            kernels.append(k)
    total = sum(k["ms_per_step"] for k in kernels)
    by_phase = defaultdict(float)
    for k in kernels:
        by_phase[k["phase"]] += k["ms_per_step"]
    return {"kernels": kernels, "total_ms_per_step": total, "by_phase": dict(by_phase), "table": table}


def _f(v, fmt="{:.0f}"):
    return "—" if v is None else fmt.format(v)


def to_markdown(res: dict, title: str, top: int = 25) -> str:
    ks = sorted(res["kernels"], key=lambda k: -k["ms_per_step"])
    total = res["total_ms_per_step"] or 1.0
    lines = [f"## {title}", "",
             f"Temps noyau pondéré par les appels du pas : {res['total_ms_per_step']:.1f} ms/pas ; par phase : "
             + ", ".join(f"{p} {v:.1f}" for p, v in res["by_phase"].items()), "",
             "| noyau | cas:phase | µs/appel | appels/pas | ms/pas | % | SM % | DRAM % | tensor % | occ. obtenue / théorique | grille×bloc, vagues | regs | règles ncu (Est. Speedup) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in ks[:top]:
        rules = "; ".join(f"{n} {e:.0f} %" for e, n in k["rules"]) or "—"
        lines.append(
            f"| {k['name'][:48]} | c{k['case']}:{k['phase']} | {_f((k['dur_ns'] or 0) / 1e3, '{:.1f}')} | {k['calls']} | "
            f"{k['ms_per_step']:.2f} | {100 * k['ms_per_step'] / total:.1f} | {_f(k['sm_pct'])} | {_f(k['dram_pct'])} | "
            f"{_f(k['tensor_pct'])} | {_f(k['occ_achieved'])} / {_f(k['occ_theory'])} | "
            f"{_f(k['grid'])}×{_f(k['block'])}, {_f(k['waves'], '{:.1f}')} | {_f(k['regs'])} | {rules} |")
    lines += ["", "Cas : " + "; ".join(f"c{t['case']} = {t['sig'].split('|')[0]} ({len(t['roles'])} sites)" for t in res["table"])]
    return "\n".join(lines)


if __name__ == "__main__":
    rep, table = sys.argv[1], json.loads(Path(sys.argv[2]).read_text())
    print(to_markdown(analyze(rep, table), Path(rep).stem))
