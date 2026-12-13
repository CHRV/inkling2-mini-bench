"""Unit bench for Inkling-2-Mini on Modal: published Halo image + halo installed from the public base commit + the
private changes applied as a patch (same recipe as competition/harness/modal_agentic.py, copied here without touching
the halo-private repository).

CPU smoke test (tiny Inkling2Loop, no GPU):     modal run bench/modal_bench.py::smoke
GPU commands and costs (nothing is launched):   modal run bench/modal_bench.py::plan
Stop every container of the app:                modal app stop inkling-mini-unit-bench
No function sets cpu= or memory= (Modal defaults); only gpu, image, timeout and volumes are set.
"""

# ruff: noqa: T201

import json
import os
import subprocess
import time
from pathlib import Path

import modal

BENCH = Path(__file__).resolve().parent if modal.is_local() else Path("/bench")
HALO_REPO = Path(os.environ.get("HALO_PRIVATE_REPO", "../halo"))  # your Halo checkout
PUBLIC_REPO = os.environ.get("HALO_PUBLIC_REPO", "https://github.com/whitecircle/halo")  # other fork, for comparisons
HALO_BASE_COMMIT = os.environ.get("HALO_BASE_COMMIT", "bbf5821241d16218737b36fe9dba915892a99ee0")
HALO_VERSION = "1.3.0"
PATCH = BENCH / "halo-private.patch"
ROW = "inkling2-mini-sft-lora-1gpu"
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
MODEL_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"

app = modal.App(os.environ.get("BENCH_APP", "inkling-mini-unit-bench"))  # one app per deployed GPU
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
bench_vol = modal.Volume.from_name("inkling-mini-bench", create_if_missing=True)
compile_cache = modal.Volume.from_name("inkling-mini-compile-cache", create_if_missing=True)
HF = "/hf"
VOL = "/vol"
CACHE = "/compile-cache"
GPU = os.environ.get("BENCH_GPU", "RTX-PRO-6000")  # SM120, 96 GB; H200 with BENCH_IMAGE=hopper and its own BENCH_APP
# The bundle UnitBench loads into its snapshot: set at deploy time (environment variable of the function),
# so a new bundle means a new deployment and a new snapshot (a modified Volume does not invalidate it).
BUNDLE = os.environ.get("BENCH_BUNDLE", "smoke-tiny")
VOLUMES = {HF: hf_cache, VOL: bench_vol, CACHE: compile_cache}


def _git(*args: str, **kw) -> subprocess.CompletedProcess:
    # GIT_OPTIONAL_LOCKS=0: git diff does not refresh the index; nothing is written in halo-private.
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    return subprocess.run(["git", *args], cwd=HALO_REPO, env=env, capture_output=True, **kw)


def _write_patch() -> None:
    """The patch of the private changes against the base commit (outside competition/), without writing to the repo: the
    files tracked by git diff <base> (working tree), the untracked ones by git diff --no-index against /dev/null.
    Unlike modal_agentic.py, no git add (which would write objects into .git)."""
    paths = ["--", ".", ":!competition"]
    tracked = _git("diff", "--binary", HALO_BASE_COMMIT, *paths, check=True).stdout
    untracked = _git("ls-files", "-o", "--exclude-standard", *paths, check=True, text=True).stdout.split()
    parts = [tracked]
    for name in sorted(untracked):
        proc = _git("diff", "--no-index", "--binary", "/dev/null", name)
        if proc.returncode not in (0, 1):
            raise RuntimeError(proc.stderr.decode())
        parts.append(proc.stdout)
    PATCH.write_bytes(b"".join(parts))


def _code_rev() -> str:
    import hashlib

    digest = hashlib.sha256()
    for name in ("units.py", "bundle.py", "candidates.py", "kit_run.py", "profile_step.py", "modal_bench.py"):
        path = BENCH / name
        if path.exists():
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _halo_image(flavor: str) -> modal.Image:
    """flavor: hopper (H100/H200) or blackwell (B200/B300)."""
    if modal.is_local() and not PATCH.exists():
        _write_patch()
    source = f"{PUBLIC_REPO}@{HALO_BASE_COMMIT}"
    site = "$(python -I -c 'import halo, pathlib; print(pathlib.Path(halo.__file__).parents[1])')"
    return (
        modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{flavor}-{HALO_VERSION}")
        .entrypoint([])
        .uv_pip_install("whitecircle>=0.2,<0.3", f"whitehalo @ git+{source}#subdirectory=packages/whitehalo")
        .uv_pip_install(f"halo @ git+{source}", extra_options="--no-deps")
        .run_commands(
            "rm -rf /workspace && git init --quiet /workspace",
            f"git -C /workspace fetch --quiet --depth 1 {PUBLIC_REPO}.git {HALO_BASE_COMMIT}",
            "git -C /workspace checkout --quiet FETCH_HEAD",
        )
        .add_local_file(PATCH, "/opt/halo-private.patch", copy=True)
        .run_commands(
            "git -C /workspace apply /opt/halo-private.patch",
            f"cd {site} && git apply --include='halo/*' /opt/halo-private.patch",
        )
        .env(
            {
                "PYTHONUNBUFFERED": "1",
                "HALO_BASE_COMMIT": HALO_BASE_COMMIT,
                "PYTHONPATH": "/workspace:/bench",
                "HF_HOME": HF,
                "HF_DATASETS_CACHE": f"{HF}/datasets",
                "HALO_DATA_ROOT": VOL,
                "REF_ROOT": f"{VOL}/reference",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                # Persisted compilation caches: Flex/Triton/Inductor do not recompile in every container.
                "TRITON_CACHE_DIR": f"{CACHE}/triton",
                "TORCHINDUCTOR_CACHE_DIR": f"{CACHE}/inductor",
                "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
                "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
                # Modal docs: a multi-threaded compiler can make creating a GPU snapshot fail.
                "TORCHINDUCTOR_COMPILE_THREADS": "1",
                "BENCH_BUNDLE": BUNDLE,
                # Fingerprint of the bench code: the GPU snapshot keeps the imported modules in memory, and Modal does
                # not invalidate it when only a mounted file changes. The image (so the snapshot) follows the code.
                "BENCH_CODE_REV": _code_rev(),
                # 1: warm up (compile Flex/Triton) inside the snapshot; 0: after restore (fallback).
                "BENCH_WARM_IN_SNAPSHOT": os.environ.get("BENCH_WARM_IN_SNAPSHOT", "1"),
            }
        )
        .add_local_dir(BENCH, "/bench", ignore=["*.patch", "**/__pycache__", "results", "cand", "examples", "*.md", "modal_profile.py"])
    )


# blackwell: RTX PRO 6000 (SM120) and B200/B300; hopper (BENCH_IMAGE=hopper) only for H100/H200.
halo_image = _halo_image(os.environ.get("BENCH_IMAGE", "blackwell"))


def _sh(cmd: list[str], **kw) -> str:
    proc = subprocess.run(cmd, cwd="/workspace", capture_output=True, text=True, **kw)
    out = proc.stdout[-30000:] + ("\n[stderr]\n" + proc.stderr[-20000:] if proc.stderr else "")
    if proc.returncode:
        raise RuntimeError(f"$ {' '.join(cmd)} -> exit {proc.returncode}\n{out}")
    return out


def _stream(cmd: list[str], env: dict | None = None) -> str:
    """Like _sh, but the output streams into the Modal logs (a Flex compilation stall stays visible)."""
    proc = subprocess.Popen(cmd, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            env=env)
    tail: list[str] = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        tail = (tail + [line])[-400:]
    if proc.wait():
        raise RuntimeError(f"$ {' '.join(cmd)} -> exit {proc.returncode}\n{''.join(tail)[-20000:]}")
    return "".join(tail)


# ======================================================================================================================
# CPU (allowed): probe, smoke test, preloading of the weights and data
# ======================================================================================================================
@app.function(image=halo_image, scaledown_window=5, timeout=1800)
def probe() -> str:
    """Versions and facts about the collation path, without a model (CPU)."""
    return _sh(["python", "/bench/probe_env.py"])


@app.local_entrypoint()
def probe_env():
    print(probe.remote())


@app.function(image=halo_image, scaledown_window=5, timeout=3600, volumes=VOLUMES)
def smoke_cpu(glu_src: str) -> dict:
    """End-to-end CPU smoke test (tiny); also writes the tiny bundle /vol/bundles/smoke-tiny for UnitBenchCPU."""
    out = f"{VOL}/smoke/{time.strftime('%Y%m%d-%H%M%S')}"
    bundle_dir = f"{VOL}/bundles/smoke-tiny"
    # The candidate arrives as an argument (never in the image), as for UnitBench.
    Path("/tmp/glu_fused.py").write_text(glu_src)
    env = {**os.environ, "BENCH_GLU_SRC": "/tmp/glu_fused.py"}
    proc = subprocess.run(["python", "/bench/smoke.py", out, bundle_dir], cwd="/bench", capture_output=True, text=True,
                          env=env)
    files = {}
    if os.path.isdir(out):
        for root, _, names in os.walk(out):
            for n in names:
                if n.endswith(".md"):
                    p = os.path.join(root, n)
                    files[os.path.relpath(p, out)] = open(p).read()
    bench_vol.commit()
    return {"returncode": proc.returncode, "stdout": proc.stdout[-30000:], "stderr": proc.stderr[-15000:],
            "files": files, "out": out}


@app.local_entrypoint()
def smoke():
    result = smoke_cpu.remote((BENCH / "cand" / "glu_fused.py").read_text())
    local = BENCH / "results" / "smoke"
    local.mkdir(parents=True, exist_ok=True)
    for name, text in result["files"].items():
        target = local / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    (local / "stdout.txt").write_text(result["stdout"] + "\n[stderr]\n" + result["stderr"])
    print(result["stdout"][-12000:])
    if result["returncode"]:
        print(result["stderr"][-8000:])
        raise SystemExit(f"smoke test failed (exit {result['returncode']})")


@app.function(image=halo_image, scaledown_window=5, timeout=3 * 3600, volumes=VOLUMES)
def prefetch(seqs: str = "1024,2048,4096,8192") -> str:
    """CPU: download Inkling-2-Mini at the row's revision into the HF cache of the Volume and build the kit's
    canonical data, so that no GPU minute goes to downloading or tokenizing."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(MODEL_ID, revision=MODEL_REVISION)
    hf_cache.commit()
    out = _sh(["python", "/bench/kit_run.py", "data", "--seqs", seqs])
    out += _sh(["python", "/bench/kit_run.py", "render", "--seq", seqs.split(",")[0]])
    bench_vol.commit()
    return f"modèle : {path}\n{out[-3000:]}"


# ======================================================================================================================
# GPU without snapshot (each launch is a fresh process, as for the row) — DO NOT launch without approval
# ======================================================================================================================
@app.function(image=halo_image, scaledown_window=5, gpu=GPU, timeout=45 * 60, volumes=VOLUMES)
def capture_gpu(seq: int, points: str, name: str, fuzz: bool = True) -> str:
    """Once per bundle: the real row (sft.py, the kit's config) for a few steps, then capture each unit's inputs
    at the points and at the off-point shapes, and the bundle /vol/bundles/<name> (one layer per type, not 49 GiB)."""
    cmd = ["python", "/bench/kit_run.py", "capture", "--seq", str(seq), "--points", points, "--name", name]
    out = _stream(cmd + ([] if fuzz else ["--no-fuzz"]))
    bench_vol.commit()
    compile_cache.commit()
    return out[-8000:]


@app.function(image=halo_image, scaledown_window=5, gpu=GPU, timeout=2 * 3600, volumes=VOLUMES)
def units_gpu(seq: int, batches: str = "1,max", unit: str = "", trace: bool = False, nvtx: bool = False,
              batch_max: int = 0, compare: str = "", sources: dict | None = None, install: str = "") -> str:
    """Where the time goes at one point, in the row's process (whole model): counts per phase, isolated units on their
    captured inputs, ranked report. Results under /vol/results/<gpu>/units/.
    sources: {module: code} of the candidates (never in the image), written to a folder added to PYTHONPATH."""
    cmd = ["python", "/bench/kit_run.py", "units", "--seq", str(seq), "--batches", batches]
    cmd += (["--unit", unit] if unit else []) + (["--trace"] if trace else []) + (["--nvtx"] if nvtx else [])
    cmd += ["--batch-max", str(batch_max)] if batch_max else []
    for spec in filter(None, compare.split(",")):  # unit=module:factory
        cmd += ["--compare", spec]
    for spec in filter(None, install.split(",")):
        cmd += ["--install", spec]
    cand_dir = Path("/tmp/bench_cand")
    cand_dir.mkdir(parents=True, exist_ok=True)
    for name, src in (sources or {}).items():
        (cand_dir / f"{name}.py").write_text(src)
    env = {**os.environ, "PYTHONPATH": f"{cand_dir}:{os.environ.get('PYTHONPATH', '')}"}
    out = _stream(cmd, env=env)
    bench_vol.commit()
    compile_cache.commit()
    return out[-12000:]


@app.function(image=halo_image, scaledown_window=5, gpu=GPU, timeout=2 * 3600, volumes=VOLUMES)
def profile_gpu(seq: int, batch: int, units_json: str = "", nvtx: bool = False) -> str:
    """Ground truth: the row's own launch at the point, Halo's profiler active + ink/* labels."""
    cmd = ["python", "/bench/kit_run.py", "profile", "--seq", str(seq), "--batch", str(batch)]
    cmd += (["--units-json", units_json] if units_json else []) + (["--nvtx"] if nvtx else [])
    out = _stream(cmd)
    bench_vol.commit()
    compile_cache.commit()
    return out[-12000:]


# ======================================================================================================================
# UnitBench: comparisons in a few seconds, from a memory snapshot (GPU) of the loaded and warmed-up bundle
# ======================================================================================================================
class _BenchCore:
    """Shared by UnitBench (GPU, GPU snapshot) and UnitBenchCPU (CPU, CPU snapshot, to test cmp.py)."""

    device_type = "cuda"

    def _load(self):
        import torch

        import bundle

        t0 = time.perf_counter()
        self.device = torch.device(self.device_type)
        self.bundle = bundle.Bundle(f"{VOL}/bundles/{self.bundle_name}", self.device)
        self.load_s = time.perf_counter() - t0
        self.warm_info = None
        self.base_cache = {}
        if os.environ.get("BENCH_WARM_IN_SNAPSHOT", "1") == "1":
            self.warm_info = self.bundle.warm()
        self.snapshot_ready = time.time()

    def _after_restore(self):
        import torch  # noqa: F401 - Modal advises a re-import after restore

        self.restored_at = time.time()
        if self.warm_info is None:  # fallback: warm up after restore if the snapshot does not contain it
            self.warm_info = self.bundle.warm()

    def _info(self) -> dict:
        return {"bundle": self.bundle_name, "info": self.bundle.info, "units": self.bundle.units(),
                "points": sorted(self.bundle.sets), "load_s": self.load_s, "warm": self.warm_info,
                "restored_after_snapshot_s": self.restored_at - self.snapshot_ready}

    def _compare(self, unit, candidate_src, points, rtol, warmup, reps) -> dict:
        import candidates as cand

        t0 = time.perf_counter()
        res = cand.compare_source(self.bundle, unit, candidate_src, points, rtol=rtol, warmup=warmup, reps=reps,
                                  base_cache=self.base_cache)
        res["server_s"] = time.perf_counter() - t0
        res.pop("rows", None) if len(json.dumps(res, default=str)) > 2_000_000 else None
        return json.loads(json.dumps(res, default=str))

    def _time_units(self, units_filter, points, warmup, reps) -> dict:
        import units as U

        out = {}
        for label in points or sorted(self.bundle.sets):
            entries = self.bundle.sets[label]
            rec = U.Recorder.__new__(U.Recorder)
            rec.entries = {e.key: e for e in entries}
            U.time_all(rec, self.device, warmup=warmup, reps=reps, only=set(units_filter) if units_filter else None)
            step = (self.bundle.info.get("step_ms_manual_median") or {}).get(label)
            summary = U.summarize(rec, step, {"point": label, "device": str(self.device), "bundle": self.bundle_name})
            out[label] = {"markdown": U.to_markdown(summary), "by_unit": summary["by_unit"],
                          "reconciliation": summary["reconciliation"]}
        return json.loads(json.dumps(out, default=str))


@app.cls(image=halo_image, gpu=GPU, timeout=1800, volumes=VOLUMES, scaledown_window=5,
         enable_memory_snapshot=True, experimental_options={"enable_gpu_snapshot": True})
class UnitBench(_BenchCore):
    bundle_name = BUNDLE

    @modal.enter(snap=True)
    def load(self):
        self._load()

    @modal.enter(snap=False)
    def restore(self):
        self._after_restore()

    @modal.method()
    def info(self) -> dict:
        return self._info()

    @modal.method()
    def compare(self, unit: str | None, candidate_src: str, points: list[str] | None = None, rtol: float | None = None,
                warmup: int = 3, reps: int = 20) -> dict:
        return self._compare(unit, candidate_src, points, rtol, warmup, reps)

    @modal.method()
    def time_units(self, units: list[str] | None = None, points: list[str] | None = None, warmup: int = 3,
                   reps: int = 20) -> dict:
        return self._time_units(units, points, warmup, reps)


@app.cls(image=halo_image, timeout=1800, volumes=VOLUMES, scaledown_window=5, enable_memory_snapshot=True)
class UnitBenchCPU(_BenchCore):
    """Same code on CPU (tiny bundle of the smoke test): used to test cmp.py and the snapshot latency without a GPU."""

    device_type = "cpu"
    bundle_name = "smoke-tiny"

    @modal.enter(snap=True)
    def load(self):
        self._load()

    @modal.enter(snap=False)
    def restore(self):
        self._after_restore()

    @modal.method()
    def info(self) -> dict:
        return self._info()

    @modal.method()
    def compare(self, unit: str | None, candidate_src: str, points: list[str] | None = None, rtol: float | None = None,
                warmup: int = 1, reps: int = 3) -> dict:
        return self._compare(unit, candidate_src, points, rtol, warmup, reps)

    @modal.method()
    def time_units(self, units: list[str] | None = None, points: list[str] | None = None, warmup: int = 1,
                   reps: int = 3) -> dict:
        return self._time_units(units, points, warmup, reps)


# ======================================================================================================================
# Plan: exact GPU commands and estimated cost (runs nothing)
# ======================================================================================================================
PRICE_PER_S = {"RTX-PRO-6000": 0.000942, "H200": 0.001386, "B200": 0.002081, "B300": 0.002497}


@app.local_entrypoint()
def plan():
    p = PRICE_PER_S[GPU]
    print(f"GPU {GPU}: {p * 3600:.2f} $/h (Modal public list price, per second). Nothing is launched here.\n")
    steps = [
        ("0. CPU : poids + données canoniques (aucun GPU)",
         "modal run bench/modal_bench.py::prefetch_cli --seqs 1024,2048,4096,8192", 0),
        ("1. GO/NO-GO : capture au point 1024x1 (sft.py réel, 3 pas, puis capture + formes hors point)",
         "modal run bench/modal_bench.py::capture_cli --seq 1024 --points 1024x1 --name rtx6000-1024x1", 25 * 60),
        ("2. Déployer UnitBench sur ce paquet (nouvel instantané)",
         "BENCH_BUNDLE=rtx6000-1024x1 modal deploy bench/modal_bench.py", 0),
        ("3. Premier appel (crée l'instantané : charge ~11 Go de couches + échauffe Flex) puis comparaisons",
         "python bench/cmp.py --unit moe_swiglu_softcap --candidate bench/cand/glu_fused.py --points 1024x1", 8 * 60),
        ("4. Où passe le temps, unités isolées depuis l'instantané",
         "python bench/cmp.py --time-units --points 1024x1", 2 * 60),
        ("5. Vérité terrain : la ligne elle-même profilée (processus neuf, pas d'instantané)",
         "modal run bench/modal_bench.py::profile_cli --seq 1024 --batch 1", 20 * 60),
        ("6. Rapport complet dans le processus de la ligne (batch 1 et batch max sondé)",
         "modal run bench/modal_bench.py::units_cli --seq 1024 --batches 1,max", 30 * 60),
    ]
    total = 0.0
    for title, cmd, seconds in steps:
        cost = seconds * p
        total += cost
        print(f"{title}\n    {cmd}\n    ~{seconds / 60:.0f} min GPU, ~{cost:.2f} $\n")
    print(f"Estimated total (steps 1-6, one point): ~{total:.2f} $; one hour of comparisons on a warm container: "
          f"~{3600 * p:.2f} $ (the container stops by itself after 120 s without a call).")
    print("Stop now: modal app stop inkling-mini-unit-bench  (or modal container list / modal container stop <id>)")


@app.local_entrypoint()
def prefetch_cli(seqs: str = "1024,2048,4096,8192"):
    print(prefetch.remote(seqs))


@app.local_entrypoint()
def capture_cli(seq: int, points: str, name: str, fuzz: bool = True):
    print(capture_gpu.remote(seq, points, name, fuzz))


@app.local_entrypoint()
def units_cli(seq: int, batches: str = "1,max", unit: str = "", trace: bool = False, nvtx: bool = False,
              batch_max: int = 0, compare: str = "", extra: str = "", install: str = ""):
    """--compare unit=path/local.py:factory[,...]: the file goes as a source, imported under its base name;
    --extra a.py,b.py: modules the candidate depends on, shipped the same way."""
    specs, sources = [], {}
    for path in filter(None, extra.split(",")):
        local = Path(path) if Path(path).is_absolute() else BENCH / path
        sources[local.stem] = local.read_text()
    def ship(spec_list: str) -> list[str]:
        shipped = []
        for spec in filter(None, spec_list.split(",")):
            unit_name, target = spec.split("=", 1)
            path, fn = target.rsplit(":", 1)
            local = Path(path) if Path(path).is_absolute() else BENCH / path
            sources[local.stem] = local.read_text()
            shipped.append(f"{unit_name}={local.stem}:{fn}")
        return shipped

    specs, installs = ship(compare), ship(install)
    print(units_gpu.remote(seq, batches, unit, trace, nvtx, batch_max, ",".join(specs), sources, ",".join(installs)))


@app.local_entrypoint()
def profile_cli(seq: int, batch: int, units_json: str = "", nvtx: bool = False):
    print(profile_gpu.remote(seq, batch, units_json, nvtx))
