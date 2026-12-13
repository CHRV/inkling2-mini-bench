"""Recombination (interface; to use once no unit wins in isolation any more). Inputs: the JSON results of
cmp.py for the ACCEPTED candidates (verdict pass) and, once the head is built with all these variants enabled,
the end-to-end measurement of the real inkling2-mini-sft-lora-1gpu row (compare.py run/measure, or profile_step.py)
for the base and the head at the same point. Output: predicted gain (sum of the per-unit gains, in ms/step, at the
captured point) against the measured gain; the residual = interactions between units + glue + context effects
(cache, launch queue).

  python bench/recombine.py --accepted bench/results/cmp/*_moe_swiglu_softcap.json ... \
      --point 1024x1 --base-step-ms 770 --head-step-ms 700

Enabling the variants in the head is a Halo code change (often in sensitive paths, see SPEC.md `6): this script
only does the bookkeeping."""

# ruff: noqa: T201

import argparse
import json


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--accepted", nargs="+", required=True)
    p.add_argument("--point", required=True)
    p.add_argument("--base-step-ms", type=float, required=True)
    p.add_argument("--head-step-ms", type=float)
    a = p.parse_args()
    rows, predicted = [], 0.0
    for path in a.accepted:
        res = json.load(open(path))["result"]
        if res["verdict"] != "pass":
            raise SystemExit(f"{path}: verdict {res['verdict']} — only the accepted candidates recombine")
        g = (res.get("gain_ms_per_step") or {}).get(a.point)
        if g is None:
            raise SystemExit(f"{path}: no gain at point {a.point} (points: {list(res.get('gain_ms_per_step') or {})})")
        rows.append((res["unit"], g))
        predicted += g
    print("| unit | predicted gain ms/step |\n|---|---|")
    for unit, g in rows:
        print(f"| {unit} | {g:.2f} |")
    print(f"\npredicted: {predicted:.2f} ms/step, i.e. "
          f"x{a.base_step_ms / (a.base_step_ms - predicted):.3f} on {a.base_step_ms} ms")
    if a.head_step_ms is not None:
        measured = a.base_step_ms - a.head_step_ms
        print(f"measured end to end: {measured:.2f} ms/step (x{a.base_step_ms / a.head_step_ms:.3f})")
        print(f"residual (measured - predicted): {measured - predicted:+.2f} ms/step = interactions + glue + context")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
