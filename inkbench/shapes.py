"""Static shapes of the inputs of each call site of Inkling-2-Mini at any point (seq x batch).

The template (shape_template.json) is the record of the real step at 8192x1. The rule below transposes it to
it reproduces the 216 sites recorded at 1024x8, 2048x1, 2048x5, 4096x1 and 4096x2 (checked on 2026-12-08). The shapes
depend only on the config, seq and batch; only the VALUES of the MoE routing (size of each expert group) depend on the
data."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

TEMPLATE = Path(__file__).with_name("shape_template.json")
_T_SEQ = 8192
_TUPLE = re.compile(r"^\(([^)]*)\):(.*)$")


@dataclass(frozen=True)
class Arg:
    key: str  # "0", "1", ... for positionals, otherwise the keyword name
    shape: tuple[int, ...] | None  # None: non-tensor argument (None in the record)
    dtype: str | None


@dataclass(frozen=True)
class Site:
    unit: str
    role: str
    layer_kind: str
    sig: str
    calls: dict  # fwd_nograd, fwd_grad, recompute, bwd: calls per training step

    @property
    def args(self) -> list[Arg]:
        return parse_sig(self.sig)


def _derive_tuple(key: str, unit: str, dims: list[int], b: int, s: int) -> list[int]:
    t = b * s
    if dims == [1, _T_SEQ] and key != "labels" and unit != "embed":
        return [1, s]  # position ids: broadcast over the batch
    if dims == [_T_SEQ, _T_SEQ]:
        return [s, s]
    if len(dims) == 2 and dims[0] == _T_SEQ:
        return [t, dims[1]]  # flat rows (MoE): all the tokens of the batch
    if dims and dims[0] == 8 * _T_SEQ:
        return [8 * t, *dims[1:]]  # routed rows: tokens x top-8
    return [b if (i == 0 and d == 1) else (s if d == _T_SEQ else d) for i, d in enumerate(dims)]


def derive_sig(sig: str, unit: str, b: int, s: int) -> str:
    out = []
    for part in sig.split("|"):
        key, _, value = part.partition(":")
        m = _TUPLE.match(value)
        if not m:
            out.append(part)
            continue
        dims = [int(x) for x in m.group(1).split(",") if x.strip()]
        new = _derive_tuple(key, unit, dims, b, s)
        inner = ", ".join(map(str, new)) + ("," if len(new) == 1 else "")
        out.append(f"{key}:({inner}):{m.group(2)}")
    return "|".join(out)


def parse_sig(sig: str) -> list[Arg]:
    args = []
    for part in sig.split("|"):
        key, _, value = part.partition(":")
        m = _TUPLE.match(value)
        if m:
            args.append(Arg(key, tuple(int(x) for x in m.group(1).split(",") if x.strip()), m.group(2)))
        else:
            args.append(Arg(key, None, None))
    return args


def parse_point(point: str) -> tuple[int, int]:
    """'8192x1' -> (seq, batch)."""
    seq, batch = point.lower().split("x")[:2]
    return int(seq), int(re.sub(r"\D.*$", "", batch))


def sites(point: str, unit: str | None = None) -> list[Site]:
    s, b = parse_point(point)
    raw = json.loads(TEMPLATE.read_text())["sites"]
    return [
        Site(r["unit"], r["role"], r["lk"], derive_sig(r["sig"], r["unit"], b, s), dict(r["calls"]))
        for r in raw
        if unit is None or r["unit"] == unit
    ]
