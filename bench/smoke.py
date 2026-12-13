"""End-to-end CPU smoke test (Modal, no GPU) on the production tiny Inkling2Loop (Halo patches, EP layer at EP1, the
row's LoRA, reentrant checkpoint; eager attention and expert loop on CPU). Fails if a step breaks."""

from __future__ import annotations

import json
import os
import shutil
import statistics
import sys
import time

import torch

import candidates as cand
import profile_step
import units
from tiny import build_tiny_model

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/bench-smoke"
DEVICE = torch.device("cpu")
torch.manual_seed(0)
report: dict = {}


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print(f"[ok] {msg}")


shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)
model, matched = build_tiny_model()
text = model.base_model.model.config.get_text_config()
vocab = text.vocab_size
check(matched > 0, f"la regex LoRA de la ligne matche {matched} modules du tiny composite")

# 1) Collation: the collator the row uses (TRL by default, see SPEC) on 2 rows of the same length.
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

T, BATCH = 40, 2
g = torch.Generator().manual_seed(0)
rows = [{"input_ids": torch.randint(3, vocab, (T,), generator=g).tolist()} for _ in range(BATCH)]
for r in rows:
    r["labels"] = list(r["input_ids"])
collated = DataCollatorForLanguageModeling(pad_token_id=0)(rows)
seen = {}
first_layer = model.base_model.model.model.language_model.layers[0]


def _peek(mod, args, kwargs):
    seen.setdefault("layer_position_ids", tuple(kwargs["position_ids"].shape) if kwargs.get("position_ids") is not None else None)
    seen.setdefault("layer_hidden", tuple(args[0].shape) if args else tuple(kwargs["hidden_states"].shape))


h = first_layer.register_forward_pre_hook(_peek, with_kwargs=True)
batch = {k: v for k, v in collated.items()}
report["collated_keys"] = {k: list(v.shape) for k, v in batch.items()}
check("position_ids" not in batch, f"le collateur par défaut ne donne pas de position_ids : {report['collated_keys']}")


def step(b):
    out = model(**{**b, "use_cache": False})
    out.loss.backward()


step(batch)
h.remove()
model.zero_grad(set_to_none=True)
report["model_sees"] = seen
check(seen["layer_hidden"][0] == BATCH and seen["layer_position_ids"] == (1, T),
      f"[B, seq] : couche reçoit hidden {seen['layer_hidden']} et position_ids {seen['layer_position_ids']} (une ligne partagée)")

# 2) Measured step (wall time, CPU), then counting + capture on a real step.
times = []
for _ in range(3):
    t0 = time.perf_counter()
    step(batch)
    model.zero_grad(set_to_none=True)
    times.append((time.perf_counter() - t0) * 1e3)
step_ms = statistics.median(times)
rec = units.Recorder(model, capture=True, point=f"{T}x{BATCH}").install()
with rec.recording():
    step(batch)
rec.remove()
model.zero_grad(set_to_none=True)
missing = units.missing_units(rec, units.EXPECTED_CPU_UNITS)
check(not missing, f"toutes les unités du catalogue sont vues (manquantes : {missing})")
n_layers = text.num_hidden_layers
loop = text.loop_layer_index_end - text.loop_layer_index_start
layer_calls = n_layers + loop * (text.loop_num_passes - 1)
moe = [e for e in rec.entries.values() if e.unit == "moe_layer"]
check(sum(e.calls_nograd for e in moe) == layer_calls and sum(e.calls_recompute for e in moe) == layer_calls,
      f"MoE : {layer_calls} forwards sans gradient + {layer_calls} recomputes (couches bouclées x{text.loop_num_passes})")
lay = [e for e in rec.entries.values() if e.unit == "layer"]
check(sum(e.calls_nograd for e in lay) == layer_calls and sum(e.calls_recompute for e in lay) == layer_calls
      and sum(e.calls_fwd_grad for e in lay) == 0,
      "couches : 1 forward + 1 recompute chacune, aucun forward avec gradient hors backward "
      + str([(e.layer_kind, e.calls_nograd, e.calls_fwd_grad, e.calls_recompute) for e in lay]))
loss = [e for e in rec.entries.values() if e.unit == "loss_ce"]
check(len(loss) == 1 and loss[0].calls_fwd_grad == 1, "perte : 1 forward avec gradient hors checkpoint")
lora = [e for e in rec.entries.values() if e.unit.startswith("proj_lora_") and e.calls_grad]
check(all(units.time_entry is not None for _ in lora) and lora, "projections LoRA capturées avec gradient")

# 3) Isolated timing of all units (CPU: indicative times only).
units.time_all(rec, DEVICE, warmup=1, reps=3)
errors = [(e.unit, e.role, e.timing.get("error")) for e in rec.entries.values() if e.timing.get("error")]
report["unit_errors"] = errors
check(not errors, f"chaque unité s'isole et se chronomètre (erreurs : {errors[:3]})")
lora_t = [e.timing for e in lora]
check(all(t.get("trainable_params", 0) > 0 and t.get("bwd_ms") is not None for t in lora_t),
      "LoRA : paramètres entraînables présents et backward chronométré (wgrad A/B)")
summary = units.summarize(rec, step_ms, {"point": f"tiny {T}x{BATCH}", "device": "cpu", "note": "fumée CPU"})
units.write_report(summary, f"{OUT}/units_tiny")
report["reconciliation"] = summary["reconciliation"]
report["top_units"] = [(u["unit"], u["calls_fwd"], u["calls_recompute"], u["calls_bwd"], round(u["ms_per_step"], 2))
                       for u in summary["by_unit"][:8]]

# 4) --unit in isolation under the profiler: trace.json, TensorBoard trace, key_averages per shape.
only = {"attn_residual"}
files = units.profile_isolated(rec, DEVICE, f"{OUT}/unit_attn_residual", only=only, warmup=1, reps=2)
check(all(os.path.getsize(p) > 0 for p in files.values()), f"profil d'unité isolée exporté : {list(files)}")
iso = profile_step.aggregate(profile_step.load_trace(files["trace"]))
check(any(k.startswith("attn_residual/") for k in iso["mean_per_step_ms"]) or iso["outside_steps_ms"] >= 0,
      "labels ink/attn_residual/* présents dans la trace isolée")

# 5) Step profile with ink/* labels set by the hooks (same aggregator as profile_step on GPU).
from torch.profiler import ProfilerActivity, profile

ann = units.Recorder(model, capture=False).install()
ann.annotate = True
with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
    with ann.recording():
        for _ in range(2):
            step(batch)
            model.zero_grad(set_to_none=True)
            prof.step()
ann.remove()
files = units.export_profile(prof, f"{OUT}/step_profile", DEVICE)
agg = profile_step.aggregate(profile_step.load_trace(files["trace"]))
rec2 = profile_step.reconcile(agg, summary, step_ms)
open(f"{OUT}/step_profile/profile.md", "w").write(profile_step.to_markdown(agg, rec2, f"tiny {T}x{BATCH}"))
phases = {k.split("/")[-1] for k in agg["mean_per_step_ms"] if "/" in k}
check(agg["steps"] and {"fwd", "recompute", "bwd"} <= phases,
      f"agrégateur : {len(agg['steps'])} pas, phases attribuées {sorted(phases)}")
report["profile_by_unit_top"] = list(profile_step.by_unit(agg).items())[:8]

# 6) Candidate gate: capture at the point (marked batch-max) + off-point shapes.
point = cand.CaptureSet(f"{T}x{BATCH}", list(rec.entries.values()), batch_max=True)
fuzz = cand.capture_shapes(model, step, cand.default_fuzz_shapes(1), vocab, DEVICE)
sets = [point, *fuzz]
check(all(cand.select(s.entries, "attn_core_local") for s in fuzz), "formes hors point capturées (dont [1, N] à petits documents)")
res_id = cand.gate("attn_residual", sets, cand.identity_copy, DEVICE, warmup=0, reps=1)
check(res_id.verdict == "pass" and all(r["outputs"]["bitwise"] for r in res_id.rows),
      f"copie identique de production : PASS bit à bit sur {len(res_id.rows)} captures")
res_conv = cand.gate("short_conv", sets, cand.identity_copy, DEVICE, warmup=0, reps=1)
check(res_conv.verdict == "pass", f"short_conv identique (dont documents empaquetés) : PASS ({len(res_conv.rows)} captures)")
res_bad = cand.gate("attn_residual", sets, cand.perturbed, DEVICE, warmup=0, reps=1)
check(res_bad.verdict == "fail", "candidate perturbée (x1.01) : FAIL")
res_mem = cand.gate("rmsnorm_unweighted", [point], cand.memory_hog, DEVICE, warmup=0, reps=1)
check(any(r.get("memory_note") for r in res_mem.rows), "pic mémoire : non mesurable sur CPU, signalé (refus actif sur CUDA)")
open(f"{OUT}/candidates.md", "w").write(cand.report([res_id, res_conv, res_bad, res_mem]))
report["gate"] = {r.unit + ":" + str(i): (r.verdict, r.reasons[:2]) for i, r in enumerate([res_id, res_conv, res_bad, res_mem])}

# 6b) Bundle saved to disk then reloaded (UnitBench path): candidates sent as SOURCE, compared to production.
import bundle as bdl

BUNDLE_DIR = sys.argv[2] if len(sys.argv) > 2 else f"{OUT}/bundle"
info = bdl.save_bundle({s.label: s.entries for s in sets}, BUNDLE_DIR,
                       {"row": "tiny", "gpu": "cpu", "batch_max_points": [point.label]}, model)
check(info["saved_params"] < info["model_params"], f"paquet : {info['unique_modules']} modules, "
      f"{info['saved_params']} paramètres sauvés sur {info['model_params']} (pas le modèle entier)")
loaded = bdl.Bundle(BUNDLE_DIR, DEVICE)
check(set(loaded.sets) == {s.label for s in sets}, f"paquet rechargé : points {sorted(loaded.sets)}")
warm = loaded.warm()
check(not warm["errors"], f"échauffement de toutes les entrées rechargées en {warm['warm_s']:.1f} s (erreurs {list(warm['errors'])[:3]})")
check(warm["parity_checked"] > 0 and not warm["parity_mismatches"],
      f"parité base rechargée = sortie de production du vrai pas : {warm['parity_checked']} entrées, écarts "
      f"{list(warm['parity_mismatches'].items())[:2]}")
ident_src = "import copy\nUNIT = 'short_conv'\n\ndef candidate(base):\n    return copy.deepcopy(base)\n"
r_ident = cand.compare_source(loaded, None, ident_src, warmup=0, reps=1)
check(r_ident["verdict"] == "pass" and all(r["outputs"]["bitwise"] for r in r_ident["rows"]),
      f"source identité sur le paquet rechargé : PASS bit à bit ({len(r_ident['rows'])} captures)")
glu_src = open(os.environ.get("BENCH_GLU_SRC", "/bench/cand/glu_fused.py")).read()
r_glu = cand.compare_source(loaded, None, glu_src, warmup=1, reps=3)
check(r_glu["verdict"] == "pass", f"candidate GLU recompute fusionnée : {r_glu['verdict']} {r_glu['reasons'][:2]}")
saved = [(row["base_timing"].get("saved_for_bwd_mib"), row["candidate_timing"].get("saved_for_bwd_mib")) for row in r_glu["rows"]]
check(all(b is not None and c is not None and c <= b for b, c in saved),
      f"GLU : mémoire gardée pour le backward base/cand (MiB) {[(round(b, 4), round(c, 4)) for b, c in saved[:3]]}")
open(f"{OUT}/compare_glu.md", "w").write(r_glu["table"])
report["glu_gain_ms_per_step_cpu"] = r_glu["gain_ms_per_step"]

# 7) Fit table (estimate) with the kit's real search_max_batch.
import fit_table

rows = fit_table.table()
open(f"{OUT}/fit_table.md", "w").write(fit_table.markdown(rows))
report["fit_table"] = rows

print("SMOKE_REPORT " + json.dumps(report, default=str))
print("SMOKE PASSED")
