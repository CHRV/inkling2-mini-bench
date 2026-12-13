"""Which points of the row fit on which card: an ESTIMATE from the documented memory model (49 GiB of
weights + ~4.4 GiB per 1,000 tokens, measured as allocated memory on packed [1, N] rows of an H200 capped at
94 GiB; agent-docs/models/inkling2.md), applied to B x seq tokens, and the REAL search_max_batch function of the kit
(doubling then bisection, max_batch_probe = 6 launches, cap max_batch_tokens // seq = 65536 // seq)."""

from __future__ import annotations

import json
import sys

from scripts.benchmarks.reference.launching import search_max_batch

WEIGHTS_GIB = 49.0
GIB_PER_1K = 4.4
SEQS = (1024, 2048, 4096, 8192, 16384, 32768)
MAX_BATCH_TOKENS = 65536
MAX_PROBES = 6
# Usable capacity (GiB): assumptions, see SPEC.md.
GPUS = {
    # 96 GB GDDR7 = 97,887 MiB (95.6 GiB) reported by nvidia-smi; ~1.5 GiB of CUDA context removed (estimate).
    "RTX PRO 6000 (~94 GiB utiles)": 94.0,
    "H200 bridé 94 GiB (doc)": 94.0,
    "H200 141 GB (~140 GiB)": 140.0,
    "B200 (~178 GiB)": 178.0,
    "B300 (267.7 GiB, doc)": 267.7,
}


def estimate_gib(tokens: int) -> float:
    return WEIGHTS_GIB + GIB_PER_1K * tokens / 1000


def table(margin: float = 0.0) -> list[dict]:
    rows = []
    for gpu, cap in GPUS.items():
        for seq in SEQS:
            def fits(b, seq=seq, cap=cap):
                return estimate_gib(b * seq) <= cap - margin

            limit = MAX_BATCH_TOKENS // seq
            found = search_max_batch(fits, MAX_PROBES, limit, 1)
            true_max = max([b for b in range(1, limit + 1) if fits(b)], default=0)
            rows.append({
                "gpu": gpu, "seq": seq, "batch1_gib": round(estimate_gib(seq), 1), "batch1_fits": fits(1),
                "search_max_batch": found, "true_max_under_cap": true_max, "cap_tokens": limit,
                "batch_max_tokens": found * seq, "batch_max_gib": round(estimate_gib(found * seq), 1) if found else None,
            })
    return rows


def markdown(rows) -> str:
    lines = ["| GPU | seq | batch 1 (GiB est.) | batch 1 tient | batch max trouvé (6 sondes) | vrai max sous le plafond | tokens à batch max |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['gpu']} | {r['seq']} | {r['batch1_gib']} | {'oui' if r['batch1_fits'] else 'non'} | "
                     f"{r['search_max_batch'] or '—'} | {r['true_max_under_cap'] or '—'} | {r['batch_max_tokens'] or '—'} |")
    return "\n".join(lines)


if __name__ == "__main__":
    margin = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    rows = table(margin)
    print(markdown(rows))
    print(json.dumps(rows))
