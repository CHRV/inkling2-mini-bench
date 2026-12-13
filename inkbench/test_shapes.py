"""Checks shapes.py against the records of the real step (CPU, no torch).

python -m inkbench.test_shapes bench/results/units_real/vol/units"""

import json
import sys
from pathlib import Path

from inkbench import shapes


def main(root: Path) -> int:
    bad = 0
    for d in sorted(root.iterdir()):
        f = d / "units.json"
        if not f.exists():
            continue
        point = d.name.replace("_max", "")
        meas = {(r["unit"], r["role"].replace("model.language_model.", ""), r["layer_kind"], r["sig"],
                 (r["calls_fwd_nograd"], r["calls_fwd_grad"], r["calls_recompute"], r["calls_bwd"]))
                for r in json.loads(f.read_text())["rows"]}
        der = {(s.unit, s.role, s.layer_kind, s.sig, (s.calls["fwd_nograd"], s.calls["fwd_grad"], s.calls["recompute"], s.calls["bwd"]))
               for s in shapes.sites(point)}
        miss, extra = der - meas, meas - der
        bad += len(miss) + len(extra)
        print(f"{point}: {len(der)} derived sites, {len(meas)} recorded, {len(miss)} missing, {len(extra)} extra")
        for x in list(miss)[:2] + list(extra)[:2]:
            print("   ", x)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
