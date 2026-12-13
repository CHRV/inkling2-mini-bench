"""Production profile of Inkling-2-Mini on RTX PRO 6000 with Halo's profiler (enable_torch_profiler).

The inkling2-mini-sft-lora-1gpu row as the kit launches it (config rendered by the kit, recording.py, sft.py), at
the public base commit WITHOUT the private patch (this is production), plus only Halo's profiler keys. One point per
GPU container, in parallel. Preparation (model + data) and the TraceLens report run on CPU, so no GPU time is paid.

    modal run bench/modal_profile.py::main                         # RTX PRO 6000: 1k, 4k, 8k at batch 1
    PROFILE_GPU=H200 modal run bench/modal_profile.py::main --seqs 1024
    modal run bench/modal_profile.py::summary --tag <tag>          # TraceLens summary + attribution, on CPU
"""

# ruff: noqa: T201

import json
import os
import subprocess
import time
from pathlib import Path

import modal

PUBLIC_REPO = "https://github.com/whitecircle/halo"
HALO_BASE_COMMIT = "bbf5821241d16218737b36fe9dba915892a99ee0"
HALO_VERSION = "1.3.0"
ROW = "inkling2-mini-sft-lora-1gpu"
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
MODEL_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
# PROFILE_GPU picks the card, and the image that goes with it (hopper for H100/H200, blackwell otherwise).
GPU = os.environ.get("PROFILE_GPU", "RTX-PRO-6000")
FLAVOR = "hopper" if GPU.upper().startswith(("H100", "H200")) else "blackwell"
HF, VOL = "/hf", "/vol"
# 3 normal steps, 1 profiler warm-up step, 2 recorded, 2 normal steps after.
STEPS = 8
PROFILER = {
    "enable_torch_profiler": True,
    "profiler_wait": 3,
    "profiler_warmup": 1,
    "profiler_active": 2,
    "profiler_ranks": "0",
    "profiler_record_memory_snapshot": True,
}

app = modal.App(f"inkling-mini-profile-{GPU.lower()}")
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vol = modal.Volume.from_name("inkling-mini-bench", create_if_missing=True)
source = f"{PUBLIC_REPO}@{HALO_BASE_COMMIT}"
image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{FLAVOR}-{HALO_VERSION}")
    .entrypoint([])
    .uv_pip_install(f"halo @ git+{source}", extra_options="--no-deps")
    .run_commands(
        "rm -rf /workspace && git init --quiet /workspace",
        f"git -C /workspace fetch --quiet --depth 1 {PUBLIC_REPO}.git {HALO_BASE_COMMIT}",
        "git -C /workspace checkout --quiet FETCH_HEAD",
    )
    .env({
        "PYTHONUNBUFFERED": "1",
        "HF_HOME": HF,
        "HF_DATASETS_CACHE": f"{HF}/datasets",
        "HALO_DATA_ROOT": VOL,
        "REF_ROOT": f"{VOL}/reference",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
)
VOLUMES = {HF: hf_cache, VOL: vol}


def _run(cmd: list[str], log: Path | None = None, env: dict | None = None) -> int:
    print("$", " ".join(cmd), flush=True)
    with open(log, "w") if log else open(os.devnull, "w") as sink:
        proc = subprocess.Popen(cmd, cwd="/workspace", env={**os.environ, **(env or {})}, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            sink.write(line)
            print(line, end="", flush=True)
        return proc.wait()


@app.function(image=image, scaledown_window=5, volumes=VOLUMES, timeout=3600)
def prepare(seqs: list[int]) -> None:
    """Model (revision of the row) in the shared HF cache, the kit's canonical data for each length."""
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_ID, revision=MODEL_REVISION)
    hf_cache.commit()
    args = ["python", "scripts/benchmarks/reference/compare.py", "data", ROW]
    for s in seqs:
        args += ["--seq", str(s)]
    if _run(args, env={"CUDA_VISIBLE_DEVICES": ""}):
        raise RuntimeError("compare.py data failed")
    vol.commit()


@app.function(image=image, scaledown_window=5, gpu=GPU, volumes=VOLUMES, timeout=2400)
def profile(seq: int, batch: int = 1, tag: str = "") -> dict:
    import sys

    import yaml

    sys.path.insert(0, "/workspace")
    from scripts.benchmarks.reference.launching import launch_env, launch_overrides, render_config
    from scripts.benchmarks.reference.rows import Point, load_rows, resolve_root

    hf_cache.reload()
    vol.reload()
    row = load_rows()[ROW]
    root, _ = resolve_root(None)
    run_dir = Path(VOL) / "profiles" / (tag or time.strftime("%Y%m%d-%H%M%S")) / f"{seq}x{batch}"
    run_dir.mkdir(parents=True, exist_ok=True)
    template = (Path("/workspace") / row["config"]).read_text()
    values = launch_env(root, row, Point(seq, batch), STEPS, run_dir)
    extra = dict(PROFILER, profiler_output_dir=str(run_dir / "torch"))
    config = run_dir / "config.yaml"
    config.write_text(render_config(template, values) + "\n# --- profilage ---\n" + yaml.safe_dump(extra, sort_keys=False))
    env = {k: str(v) for k, v in row.get("env", {}).items()}
    env.update({k: v for k, v in values.items() if k in ("REF_OUT", "REF_CANON")})
    env["HF_HUB_OFFLINE"] = "1"
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    cmd = ["python", "scripts/benchmarks/reference/recording.py", row["script"], str(config),
           *launch_overrides(row, yaml.safe_load(template))]
    t0 = time.time()
    code = _run(cmd, log=run_dir / "train.log", env=env)
    wall = time.time() - t0
    vol.commit()
    record = None
    rec_path = Path(values["REF_OUT"])
    if rec_path.exists():
        record = json.loads(rec_path.read_text())
    top_ops = sorted((run_dir / "torch").glob("*top_ops.txt"))
    return {
        "seq": seq, "batch": batch, "exit": code, "wall_s": round(wall, 1), "gpu": smi, "run_dir": str(run_dir),
        "record": record, "top_ops": top_ops[0].read_text()[:6000] if top_ops else None,
        "log_tail": (run_dir / "train.log").read_text()[-4000:],
    }


@app.function(image=image, scaledown_window=5, volumes=VOLUMES, timeout=3600)
def report(run_dirs: list[str]) -> dict:
    """TraceLens workbooks (CPU) next to the traces."""
    vol.reload()
    out = {}
    for d in run_dirs:
        torch_dir = Path(d) / "torch"
        if not torch_dir.exists():
            out[d] = "pas de trace"
            continue
        code = _run(["python", "scripts/profiling/trace_report.py", str(torch_dir), "--keep_going"],
                    log=Path(d) / "trace_report.log")
        out[d] = {"exit": code, "files": sorted(p.name for p in torch_dir.iterdir())}
    vol.commit()
    return out


@app.function(image=image, scaledown_window=5, volumes=VOLUMES, timeout=1800)
def probe_report(run_dir: str) -> str:
    """Artifact sizes, TraceLens workbook sheets, and what the trace holds to attribute the kernels."""
    import collections
    import gzip

    import pandas as pd

    vol.reload()
    torch_dir = Path(run_dir) / "torch"
    lines = [f"{p.name}: {p.stat().st_size / 2**20:.1f} MiB" for p in sorted(torch_dir.iterdir())]
    xlsx = next(torch_dir.glob("*.tracelens.xlsx"))
    for name, df in pd.read_excel(xlsx, sheet_name=None).items():
        lines.append(f"\n## {name} {df.shape}\n{list(df.columns)}\n{df.head(8).to_string(max_colwidth=60)[:3000]}")
    trace = json.load(gzip.open(next(torch_dir.glob("*.trace.json.gz"))))
    events = trace.get("traceEvents", [])
    cats = collections.Counter(e.get("cat") for e in events)
    mods = collections.Counter(e["name"].split(":", 1)[1].strip().rsplit("_", 1)[0] for e in events
                               if e.get("name", "").startswith("nn.Module:"))
    pyf = collections.Counter(e["name"] for e in events if e.get("cat") == "python_function")
    lines.append(f"\n## trace : {len(events)} événements\ncatégories : {dict(cats)}")
    lines.append(f"nn.Module : {mods.most_common(40)}")
    lines.append(f"python_function (top 40) : {pyf.most_common(40)}")
    return "\n".join(lines)



def _attribute_kernels(trace_path: Path) -> tuple[dict, dict, float]:
    """GPU kernel time per (Inkling module, phase) and per (module, op). Phase: forward (1st pass, without
    gradient), recompute (forward replayed in the checkpoint's backward), backward (autograd op, module found by the
    sequence number of its forward op), outside any module (optimizer, loss, glue)."""
    import collections
    import gzip

    events = json.load(gzip.open(trace_path))["traceEvents"]
    modules, evals, ops, launches = collections.defaultdict(list), collections.defaultdict(list), [], {}
    kernels = []
    for e in events:
        cat, name = e.get("cat"), e.get("name", "")
        if cat == "python_function" and name.startswith("nn.Module:"):
            cls = name.split(":", 1)[1].strip().rsplit("_", 1)[0]
            modules[e["tid"]].append((e["ts"], e["ts"] + e.get("dur", 0), cls))
        elif cat == "cpu_op":
            if name.startswith("autograd::engine::evaluate_function"):
                evals[e["tid"]].append((e["ts"], e["ts"] + e.get("dur", 0), name.split(":", 4)[-1].strip(),
                                        e.get("args", {}).get("Sequence number")))
            ops.append(e)
        elif cat in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {}):
            launches[e["args"]["correlation"]] = (e["tid"], e["ts"])
        elif cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            kernels.append(e)

    def sweep(intervals, queries):
        """For each query (tid, ts, key), the innermost interval containing it (one thread's intervals are
        nested). Returns {key: interval}."""
        found = {}
        per_tid = collections.defaultdict(list)
        for tid, ts, key in queries:
            per_tid[tid].append((ts, key))
        for tid, qs in per_tid.items():
            lst = sorted(intervals.get(tid, []), key=lambda x: (x[0], -x[1]))
            qs.sort(key=lambda x: x[0])
            i, stack = 0, []
            for ts, key in qs:
                while i < len(lst) and lst[i][0] <= ts:
                    while stack and stack[-1][1] < lst[i][0]:
                        stack.pop()
                    stack.append(lst[i])
                    i += 1
                while stack and stack[-1][1] < ts:
                    stack.pop()
                if stack:
                    found[key] = stack[-1]
        return found

    # forward op sequence number -> module that launched it (last occurrence in time: the recompute)
    fwd_ops = [e for e in ops if e.get("args", {}).get("Sequence number") is not None
               and not e["name"].startswith("autograd::")]
    op_mod = sweep(modules, [(e["tid"], e["ts"], idx) for idx, e in enumerate(fwd_ops)])
    seq_by_number = {}
    for idx in sorted(op_mod, key=lambda j: fwd_ops[j]["ts"]):
        seq_by_number[fwd_ops[idx]["args"]["Sequence number"]] = op_mod[idx][2]

    queries = []
    for j, k in enumerate(kernels):
        launch = launches.get(k.get("args", {}).get("correlation"))
        if launch:
            queries.append((launch[0], launch[1], j))
    k_mod = sweep(modules, queries)
    k_eval = sweep(evals, queries)

    by_phase = collections.Counter()
    by_op = collections.Counter()
    total = 0.0
    for j, k in enumerate(kernels):
        dur = k.get("dur", 0) / 1e3
        total += dur
        cls, phase = "(hors module)", "autre"
        m, ev = k_mod.get(j), k_eval.get(j)
        if True:
            if m and ev:
                cls, phase = m[2], "recompute"
            elif m:
                cls, phase = m[2], "forward"
            elif ev:
                phase = "backward"
                cls = seq_by_number.get(ev[3], "(backward, module inconnu)")
        by_phase[(cls, phase)] += dur
        by_op[(cls, k.get("name", "")[:70])] += dur
    return by_phase, by_op, total


def _memory_at_peak(pickle_path: Path, top: int = 15) -> tuple[float, list]:
    """Peak of the recorded allocations (active window) and what is alive at the peak, grouped by the first
    Inkling/Halo frame of the stack."""
    import collections
    import pickle

    snap = pickle.load(open(pickle_path, "rb"))
    trace = snap["device_traces"][0]

    def label(frames):
        for f in frames or []:
            fn = f.get("filename", "")
            if any(k in fn for k in ("modeling_inkling2", "/halo/", "peft/", "liger")) and "profiling" not in fn:
                return f"{fn.split('/')[-1]}:{f.get('line')} {f.get('name')}"
        for f in frames or []:
            fn = f.get("filename", "")
            if "torch/" not in fn and fn and not fn.startswith("??"):
                return f"{fn.split('/')[-1]}:{f.get('line')} {f.get('name')}"
        return "(sans pile)"

    live, cur, peak, peak_i = {}, 0, 0, -1
    for i, ev in enumerate(trace):
        a = ev.get("action")
        if a == "alloc":
            live[ev["addr"]] = ev["size"]
            cur += ev["size"]
            if cur > peak:
                peak, peak_i = cur, i
        elif a in ("free_completed",) and ev["addr"] in live:
            cur -= live.pop(ev["addr"])
    live = {}
    for ev in trace[: peak_i + 1]:
        a = ev.get("action")
        if a == "alloc":
            live[ev["addr"]] = (ev["size"], label(ev.get("frames")))
        elif a == "free_completed":
            live.pop(ev["addr"], None)
    groups = collections.Counter()
    for size, lab in live.values():
        groups[lab] += size
    return peak / 2**30, [(lab, b / 2**30) for lab, b in groups.most_common(top)]


@app.function(image=image, scaledown_window=5, volumes=VOLUMES, timeout=3600)
def summarize_run(run_dir: str, steps: int = 2) -> str:
    """Markdown summary of one profiled point: TraceLens workbook (timeline, categories, top ops), kernel attribution
    per module and phase, memory at the peak. All in ms per step (active window of 'steps' steps)."""
    import collections

    import pandas as pd

    vol.reload()
    d = Path(run_dir)
    torch_dir = d / "torch"
    out = [f"## {d.name}  ({d.parent.name})", ""]
    xlsx = next(torch_dir.glob("*.tracelens.xlsx"), None)
    if xlsx:
        sheets = pd.read_excel(xlsx, sheet_name=["gpu_timeline", "ops_summary_by_category", "ops_summary"])
        tl = sheets["gpu_timeline"].set_index("type")
        out.append("GPU : " + ", ".join(f"{t} {tl.loc[t, 'time ms'] / steps:.0f} ms/pas ({tl.loc[t, 'percent']:.1f} %)"
                                        for t in ("busy_time", "idle_time", "exposed_memcpy_time") if t in tl.index))
        out += ["", "| catégorie | appels/pas | ms/pas | % |", "|---|---|---|---|"]
        for _, r in sheets["ops_summary_by_category"].iterrows():
            out.append(f"| {r['op category']} | {r['Count'] / steps:.0f} | {r['total_direct_kernel_time_ms'] / steps:.1f} | {r['Percentage (%)']:.1f} |")
        out += ["", "| op | appels/pas | ms/pas | % |", "|---|---|---|---|"]
        for _, r in sheets["ops_summary"].head(12).iterrows():
            out.append(f"| {r['name'][:60]} | {r['Count'] / steps:.0f} | {r['total_direct_kernel_time_ms'] / steps:.1f} | {r['Percentage (%)']:.1f} |")
    trace = next(torch_dir.glob("*.trace.json.gz"), None)
    if trace:
        by_phase, by_op, total = _attribute_kernels(trace)
        per_mod = collections.Counter()
        for (cls, _), ms in by_phase.items():
            per_mod[cls] += ms
        out += ["", f"Temps de noyaux attribué : {total / steps:.0f} ms/pas", "",
                "| module | forward | recompute | backward | autre | total ms/pas | % |", "|---|---|---|---|---|---|---|"]
        for cls, ms in per_mod.most_common(18):
            ph = [by_phase.get((cls, p), 0) / steps for p in ("forward", "recompute", "backward", "autre")]
            out.append(f"| {cls} | " + " | ".join(f"{v:.1f}" for v in ph) + f" | {ms / steps:.1f} | {100 * ms / total:.1f} |")
        out += ["", "Noyaux principaux des 6 premiers modules (ms/pas) :"]
        for cls, _ in per_mod.most_common(6):
            items = sorted(((op, ms) for (c, op), ms in by_op.items() if c == cls), key=lambda x: -x[1])[:5]
            out.append(f"- **{cls}** : " + " ; ".join(f"{op} {ms / steps:.1f}" for op, ms in items))
    pick = next(torch_dir.glob("mem-*.pickle"), None)
    if pick:
        peak, groups = _memory_at_peak(pick)
        out += ["", f"Mémoire : pic des allocations enregistrées pendant la fenêtre {peak:.2f} Gio (hors poids et états "
                "alloués avant l'enregistrement). Vivant au pic :", "", "| origine | Gio |", "|---|---|"]
        out += [f"| {lab} | {g:.2f} |" for lab, g in groups]
    return "\n".join(out)


@app.local_entrypoint()
def summary(tag: str):
    vol_dirs = [f"/vol/profiles/{tag}/{p}" for p in ("1024x1", "4096x1", "8192x1")]
    texts = list(summarize_run.map(vol_dirs, return_exceptions=True))
    local = Path(__file__).resolve().parent / "results" / "profile" / tag
    local.mkdir(parents=True, exist_ok=True)
    body = "\n\n".join(t if isinstance(t, str) else f"ERREUR {t!r}" for t in texts)
    (local / "SUMMARY.md").write_text(f"# Profil {tag}\n\n{body}\n")
    print(body)


@app.local_entrypoint()
def probe(run_dir: str = "/vol/profiles/20261208-040943/8192x1"):
    print(probe_report.remote(run_dir))


@app.local_entrypoint()
def main(seqs: str = "1024,4096,8192", batch: int = 1):
    points = [int(s) for s in seqs.split(",")]
    tag = f"{time.strftime('%Y%m%d-%H%M%S')}-{GPU.lower()}"
    prepare.remote(points)
    results = list(profile.starmap([(s, batch, tag) for s in points], return_exceptions=True))
    local = Path(__file__).resolve().parent / "results" / "profile" / tag
    local.mkdir(parents=True, exist_ok=True)
    ok_dirs = []
    for r in results:
        if isinstance(r, Exception):
            print("ERROR", repr(r))
            continue
        name = f"{r['seq']}x{r['batch']}"
        (local / f"{name}.json").write_text(json.dumps(r, indent=1, default=str))
        if r.get("top_ops"):
            (local / f"{name}.top_ops.txt").write_text(r["top_ops"])
        print(f"== {name}: exit {r['exit']}, {r['wall_s']} s, {r['gpu']}")
        if r["exit"] == 0:
            ok_dirs.append(r["run_dir"])
    if ok_dirs:
        print(json.dumps(report.remote(ok_dirs), indent=1))
    print(f"local results: {local}; traces on the volume inkling-mini-bench")
