# Inkling-2-Mini kernel bench on Modal

The tools we used to find and speed up the hot path of Inkling-2-Mini's LoRA SFT step in
[Halo](https://github.com/whitecircle/halo), for the Halo Competition row `inkling2-mini-sft-lora-1gpu` (one Hopper
GPU). Every measurement runs on [Modal](https://modal.com), against Halo's own production modules, never against an
eager rewrite.

The kernels that came out of it live in our Halo branch (`halo/kernels/inkling2_mini/`); the writeup explains the
method and the results.

## Layout

| path | role |
|---|---|
| `bench/units.py` | hooks on the live model: capture each unit's real inputs, count its calls per step (forward without gradients, recompute, backward), time it alone, peak memory, memory kept for the backward |
| `bench/bundle.py` | the capture bundle: one layer of each type and its inputs, saved once to a Volume and reloaded on the GPU without the 49 GB model |
| `bench/candidates.py` | the gate: a candidate is compared only to the production module, on the captured inputs (outputs, input and parameter gradients, time, peak memory, off-point shapes) |
| `bench/kit_run.py` | runs the row as the reference kit does (`scripts/training/sft.py` and the row config) with capture, unit report or profile hooks added from outside |
| `bench/profile_step.py` | attributes every GPU kernel of a profiled step to its unit and phase; wall time minus GPU-busy time is the time the GPU waits for the host |
| `bench/modal_bench.py`, `bench/modal_profile.py` | Modal apps: CPU smoke test and prefetch, GPU capture, `UnitBench` with a GPU memory snapshot, profiles |
| `bench/cmp.py`, `bench/recombine.py`, `bench/fit_table.py` | local clients: compare a candidate, sum per-unit gains against the end-to-end gain, which points fit a card |
| `inkbench/problems.py`, `inkbench/shapes.py` | each unit as a KernelBench-style problem built from the model's classes with Halo's patches, at the exact shapes of any point (216 call sites checked on CPU) |
| `inkbench/harness.py` | alternates Halo and the solution, flushes L2, takes medians; gates outputs, gradients, untouched inputs, NaN and memory |
| `inkbench/aot.py` | ahead-of-time Triton compilation for a target architecture, on CPU |
| `inkbench/modal_inkbench.py` | Modal app: CPU preparation, one snapshotted problem server per unit and point, Nsight (`ncu`/`nsys`) with NVTX ranges, the reference kit's `compare.py`, step profiles, GPU and CPU shells |
| `inkbench/ib.py`, `inkbench/cli.py` | the client |
| `inkbench/install.py`, `inkbench/halo_install.py` | install candidate kernels into the real training step |
| `inkbench/grad_audit.py`, `inkbench/ncu_analysis.py` | gradient audit against the base, Nsight Compute report summaries |
| `inkbench/quantdiag.py` | diagnostics of the NVFP4/MXFP8 frozen experts |
| `inkbench/solutions/` | the final candidate per unit, `torch.compile` baselines, and `halo.py` (Halo itself, an A/A control) |

## Requirements

- A Modal account and the `modal` CLI. Nothing else is installed locally: the clients run with the Python of the
  `modal` tool.
- The images start from Halo's public image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`), install Halo at the
  public base commit of the competition branch, and apply your changes as a patch read from a local Halo checkout:
  set `HALO_PRIVATE_REPO=<path to your Halo checkout>`. The patch is written to `bench/halo-private.patch` and is
  never committed.

## Commands

Run from the repository root.

```bash
modal run bench/modal_bench.py::smoke                       # CPU smoke test, no GPU
modal run bench/modal_bench.py::profile_cli --seq 1024 --batch 1 --nvtx
modal run bench/modal_bench.py::units_cli --seq 1024 --batches 1,max

INKBENCH_GPU=H100 PYTHONPATH=bench modal deploy -m inkbench.modal_inkbench
python -m inkbench.ib --unit moe_swiglu_softcap --points 8192x1 --solution inkbench/solutions/glu_triton.py
python -m inkbench.ib --unit moe_swiglu_softcap --points 8192x1 --solution inkbench/solutions/glu_triton.py --nsight ncu
python -m inkbench.test_shapes <directory of captured units>  # CPU: shapes at every point
```

## Cost discipline

`scaledown_window=5` on every function, GPU memory snapshots for the servers, CPU containers for compilation and
tests, Volumes for the Hugging Face cache, the Triton compile cache and the captured units. The whole development,
December 1 to 13, 2026, cost $92.97 of Modal (H200 $47.60, H100 $30.17, RTX PRO 6000 $12.55, CPU and memory $2.35).

## License

MIT (see `LICENSE`). The repository holds no Halo code: Halo is installed inside the images and keeps its own license.
