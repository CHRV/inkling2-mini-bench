"""CPU tests of quantdiag on Halo's tiny Inkling-2-Mini release (tests.common.inkling2): reading the native banks,
parity against from_pretrained, arms, fp64 reference, refusals and counters."""

import json
import sys

import pytest
import torch

sys.path.insert(0, "/workspace")

from tests.common.inkling2 import TINY_INKLING2_LOOP_MXFP8_LAYERS, write_tiny_inkling2_release  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import (  # noqa: E402
    Inkling2LoopForConditionalGeneration,
)

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer  # noqa: E402
from inkbench import quantdiag as qd  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny")
    release, reference = root / "release", root / "reference"
    write_tiny_inkling2_release(str(release), str(reference), loop=True)
    model = Inkling2LoopForConditionalGeneration.from_pretrained(str(reference), torch_dtype=torch.bfloat16)
    cfg = model.config.get_text_config()
    layers = model.model.language_model.layers
    num_layers = len(layers)
    picks = {"nvfp4": next(i for i in range(num_layers) if i not in TINY_INKLING2_LOOP_MXFP8_LAYERS),
             "mxfp8": next(i for i in range(num_layers) if i in TINY_INKLING2_LOOP_MXFP8_LAYERS)}
    states, blocks = {}, {}
    for fmt, index in picks.items():
        block = layers[index].mlp
        blocks[fmt] = block
        layer = EPInkling2LoopMoELayer(block, qd._ep_config(cfg.n_routed_experts, CPU))
        states[fmt] = {k: v.detach().clone() for k, v in layer.state_dict().items()}
    return {"release": release, "cfg": cfg, "picks": picks, "states": states, "blocks": blocks}


def _x(cfg, tokens=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn((1, tokens, cfg.hidden_size), generator=g).to(torch.bfloat16)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_native_banks_match_from_pretrained(tiny, fmt):
    packed = qd.read_packed(tiny["release"], tiny["picks"][fmt])
    assert qd.packed_format(packed) == fmt
    cfg = tiny["cfg"]
    for name, bank in qd.banks_from_packed(packed, fmt).items():
        a_weight = qd.expert_weight(tiny["states"][fmt], name, cfg.n_routed_experts,
                                    (bank.num_experts, bank.out_features, bank.in_features))
        check = qd.bank_parity(bank, a_weight, fmt)
        check.pop("_eager")
        assert qd.parity_main_ok(check, fmt), check
        assert check["negative_control_max_ulp"] > qd.PROTOCOL["tolerances"]["weights_max_ulp"][fmt]
        assert not qd.parity_block128_ok(check)  # on CPU the 128-block comparison is not done: diagnostic excluded


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_row_interleave_is_load_bearing(tiny, fmt):
    """Without the Interleave(dim=1) of the loader, the gate_up bank does not recover from_pretrained's weights."""
    from transformers.core_model_loading import Interleave

    packed = qd.read_packed(tiny["release"], tiny["picks"][fmt])
    undo = Interleave(dim=1, inverse=True)
    for suffix in ("", "_scale"):
        packed[("w13", suffix)] = undo.convert({"t": packed[("w13", suffix)]}, None, ["t"])["t"]
    bank = qd.banks_from_packed(packed, fmt)["gate_up_proj"]
    cfg = tiny["cfg"]
    a_weight = qd.expert_weight(tiny["states"][fmt], "gate_up_proj", cfg.n_routed_experts,
                                (bank.num_experts, bank.out_features, bank.in_features))
    assert qd.bank_parity(bank, a_weight, fmt)["vs_from_pretrained_words"] > 0


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_arms_agree_and_a_iso_is_b_bitwise(tiny, fmt):
    cfg, state = tiny["cfg"], tiny["states"][fmt]
    packed = qd.read_packed(tiny["release"], tiny["picks"][fmt])
    x = _x(cfg)
    dy = torch.randn(x.shape, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    outs = {}
    for arm in ("A_release", "A_iso", "B_livre"):
        layer = qd.build_layer(arm, cfg, state, CPU, None if arm == "A_release" else packed)
        qd.hook_banks(layer, arm)
        xg = x.detach().requires_grad_(True)
        y = qd._first(layer(xg))
        (dx,) = torch.autograd.grad(y, xg, dy)
        outs[arm] = (y.detach(), dx)
        assert not [n for n, p in layer.named_parameters() if p.requires_grad]
    assert qd.differing_words(outs["A_iso"][0], outs["B_livre"][0]) == 0
    assert qd.differing_words(outs["A_iso"][1], outs["B_livre"][1]) == 0
    assert qd.rel_l2(outs["B_livre"][0], outs["A_release"][0]) <= qd.PROTOCOL["tolerances"]["release_rel_l2"]
    assert qd.rel_l2(outs["B_livre"][1], outs["A_release"][1]) <= qd.PROTOCOL["tolerances"]["release_rel_l2"]


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_reference_fp64_matches_the_upstream_block(tiny, fmt):
    cfg, state = tiny["cfg"], tiny["states"][fmt]
    packed = qd.read_packed(tiny["release"], tiny["picks"][fmt])
    weights = {name: bank.dequantize_linear() for name, bank in qd.banks_from_packed(packed, fmt).items()}
    x = _x(cfg, seed=2)
    dy = torch.randn(x.shape, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    ref_out, ref_dx = qd.reference_fp64(state, weights, cfg, x, dy, qd.act_fp64(cfg))
    assert ref_out.dtype == torch.float64 and ref_dx.dtype == torch.float64
    block = tiny["blocks"][fmt].float()
    xg = x.float().requires_grad_(True)
    up_out = block(xg)
    (up_dx,) = torch.autograd.grad(up_out, xg, dy.float())
    tiny["blocks"][fmt].to(torch.bfloat16)
    assert qd.rel_l2(up_out, ref_out) < 1e-4
    assert qd.rel_l2(up_dx, ref_dx) < 1e-4


def test_requantization_and_missing_banks_are_refused(tiny):
    cfg, state = tiny["cfg"], tiny["states"]["nvfp4"]
    with pytest.raises(ValueError, match="requantification"):
        qd.build_layer("B_livre", cfg, state, CPU, requantize=True)
    with pytest.raises(ValueError, match="banques natives"):
        qd.build_layer("B_livre", cfg, state, CPU, None)
    with pytest.raises(ValueError, match="bras inconnu"):
        qd.build_layer("C", cfg, state, CPU, None)


def test_counters_see_every_dequant_and_flag_the_wrong_path(tiny):
    cfg, state = tiny["cfg"], tiny["states"]["nvfp4"]
    packed = qd.read_packed(tiny["release"], tiny["picks"]["nvfp4"])
    qd.install_counters()
    layer = qd.build_layer("B_livre", cfg, state, CPU, packed)
    x = _x(cfg, seed=4)
    with qd.counting() as events:
        with torch.no_grad():
            layer(x)
        xg = x.detach().requires_grad_(True)
        y = qd._first(layer(xg))
        torch.autograd.grad(y, xg, torch.ones_like(y))
    # On CPU the layer loops over experts (no grouped GEMM): one dequantization per expert; the grouped GEMM on the GPU
    # makes 6 per call, which check_events requires.
    assert {e["K"] for e in events} == {cfg.hidden_size, cfg.moe_intermediate_size}
    assert {e["path"] for e in events} == {"eager"}  # no Triton on CPU
    ok, why = qd.check_events("B_livre", events, qd._bank_widths(cfg))
    assert not ok and "au lieu de" in why


WIDTHS = {"gate_up_proj": 2304, "down_proj": 1152}


def _events(paths):
    return [{"path": p, "K": k, "format": "nvfp4", "N": 1} for k, p in paths]


def test_check_events_accepts_exactly_one_per_projection_and_phase():
    good = _events([(2304, "fused256"), (1152, "eager")] * 3)
    assert qd.check_events("B_livre", good, WIDTHS) == (True, "ok")
    assert not qd.check_events("B_livre", good[:4], WIDTHS)[0]
    lopsided = _events([(2304, "fused256")] * 5 + [(1152, "eager")])
    assert not qd.check_events("B_livre", lopsided, WIDTHS)[0]
    stray = good + _events([(64, "eager")])
    assert "inattendus" in qd.check_events("B_livre", stray, WIDTHS)[1]
    diag = _events([(2304, "fused256"), (1152, "fused128")] * 3)
    assert qd.check_events("B_128diag", diag, WIDTHS)[0]
    assert not qd.check_events("B_livre", diag, WIDTHS)[0]
    assert qd.check_events("A_release", [], WIDTHS)[0]
    assert not qd.check_events("A_release", good, WIDTHS)[0]
    cache = _events([(2304, "fused256"), (1152, "fused128")] * 2 + [(2304, "cached"), (1152, "cached")])
    assert qd.check_events("B_128cache", cache, WIDTHS)[0]
    assert not qd.check_events("B_128cache", diag, WIDTHS)[0]


def test_capture_without_kernels_or_incomplete_is_rejected():
    entry = {"x": 1, "dy": 1, "state": {}, "kernels_installed": False}
    with pytest.raises(RuntimeError, match="sans les noyaux"):
        qd.validate_capture_entry("nvfp4", entry)
    with pytest.raises(RuntimeError, match="incomplète"):
        qd.validate_capture_entry("nvfp4", {"x": 1})
    qd.validate_capture_entry("nvfp4", {**entry, "kernels_installed": True})


def test_tampered_inputs_are_refused(tmp_path):
    x, dy = torch.randn(2, 3).to(torch.bfloat16), torch.randn(2, 3).to(torch.bfloat16)
    (tmp_path / "nvfp4").mkdir()
    torch.save(x, tmp_path / "nvfp4" / "x.pt")
    torch.save(dy, tmp_path / "nvfp4" / "dy.pt")
    torch.save({}, tmp_path / "nvfp4" / "state.pt")
    meta = {"formats": {"nvfp4": {"x_sha256": qd.tensor_sha(x), "dy_sha256": qd.tensor_sha(dy)}}}
    (tmp_path / "capture.json").write_text(json.dumps(meta))
    qd.load_inputs(tmp_path, "nvfp4", CPU)
    torch.save(x + 1, tmp_path / "nvfp4" / "x.pt")
    with pytest.raises(ValueError, match="empreintes"):
        qd.load_inputs(tmp_path, "nvfp4", CPU)


def test_verdict_rule():
    assert qd._decide(10.0, 1.0, 30.0, 5.0, True)[0] == "favorable"
    assert qd._decide(60.0, 1.0, 30.0, 5.0, True) == ("défavorable", "temps")
    assert qd._decide(10.0, 1.0, 30.0, 0.5, True) == ("défavorable", "mémoire")
    assert qd._decide(29.0, 2.0, 30.0, 5.0, True)[0] == "non concluant"
    assert qd._decide(10.0, 1.0, 30.0, 5.0, False)[0] == "non concluant"
    assert qd._decide(10.0, float("nan"), 30.0, 5.0, True)[0] == "non concluant"
    assert qd._decide(float("nan"), 1.0, 30.0, 5.0, True)[0] == "non concluant"


def test_block_dequant_refuses_an_off_multiple_width(tiny):
    packed = qd.read_packed(tiny["release"], tiny["picks"]["nvfp4"])
    bank = qd.banks_from_packed(packed, "nvfp4")["down_proj"]
    width = bank.in_features
    block = next(b for b in (64, 128, 256, 512, 1024) if width % b)
    with pytest.raises(ValueError, match="multiple du bloc"):
        qd.dequantize_block(bank, 0, None, block)


# ----------------------------------------------------------------------------------------------------------------------
# end-to-end verdict on synthetic records
# ----------------------------------------------------------------------------------------------------------------------
def _record(arm, wall, resident, delta, events_ok=True):
    stats = {"median": wall, "p10": wall - 0.05, "p90": wall + 0.05, "n": 10}
    return {"arm": arm, "ckpt_call": {"wall": stats, "gpu": stats},
            **{p: {"gpu": stats, "wall": stats} for p in ("fwd_nograd", "fwd_grad", "bwd")},
            "dequant_in_call_ms": {"median": 0.1 if arm != "A_release" else 0.0},
            "memory": {"resident_expert_bytes": resident, "peak_delta_bytes": delta},
            "events_check": [events_ok, "ok"], "nonfinite": {"out": 0, "dx": 0},
            "ckpt_vs_eager_words": {"out": 0, "dx": 0},
            "routing_ok": True if arm.startswith("A_release") else None,
            "replay_ok": True if arm.startswith("A_release") else None}


def _synthetic(tmp_path, *, aa_wall=20.0, drop=(), diag_events_ok=True, b_wall=20.1, b_resident=int(0.5 * 2**30)):
    gib = 2**30
    (tmp_path / "capture.json").write_text(json.dumps({"seq": 8192, "step_ms_median": 1000.0, "peak_gib": 78.0}))
    (tmp_path / "parity.json").write_text(json.dumps({"ok": True, "block128_ok": True}))
    g = torch.Generator().manual_seed(0)
    out, dx = torch.randn(4, 8, generator=g).to(torch.bfloat16), torch.randn(4, 8, generator=g).to(torch.bfloat16)
    for fmt in qd.FORMATS:
        arms = tmp_path / fmt / "arms"
        arms.mkdir(parents=True)
        torch.save({"out": out.double(), "dx": dx.double()}, tmp_path / fmt / "ref.pt")
        recs = {"A_release": _record("A_release", 20.0, 2 * gib, gib),
                "A_release_bis": _record("A_release_bis", aa_wall, 2 * gib, gib),
                "A_iso": _record("A_iso", 20.0, 2 * gib, gib),
                "B_livre": _record("B_livre", b_wall, b_resident, gib + int(0.2 * gib)),
                "B_128diag": _record("B_128diag", 20.05, b_resident, gib, events_ok=diag_events_ok)}
        for arm, rec in recs.items():
            if arm in drop:
                continue
            (arms / f"{arm}.json").write_text(json.dumps(rec))
            torch.save({"out": out, "dx": dx}, arms / f"{arm}.pt")
    return qd.stage_verdict(tmp_path)


def test_verdict_end_to_end_favorable(tmp_path):
    result = _synthetic(tmp_path)
    assert result["release_mix"]["verdict"] == "favorable", result
    assert all(result["formats"][f]["verdict"] == "favorable" for f in qd.FORMATS)


def test_verdict_failed_aa_is_not_conclusive(tmp_path):
    result = _synthetic(tmp_path, aa_wall=22.0)
    assert result["release_mix"]["verdict"] == "non concluant"
    assert result["formats"]["nvfp4"]["checks"]["aa"] is False


def test_verdict_missing_a_iso_is_not_conclusive(tmp_path):
    result = _synthetic(tmp_path, drop=("A_iso",))
    assert result["formats"]["nvfp4"]["verdict"] == "non concluant"
    assert result["release_mix"]["verdict"] == "non concluant"


def test_invalid_block128_diagnostic_leaves_the_main_verdict(tmp_path):
    result = _synthetic(tmp_path, diag_events_ok=False)
    assert result["release_mix"]["verdict"] == "favorable"
    assert result["formats"]["nvfp4"]["B_128diag"]["status"] == "diagnostic invalide"


def test_verdict_slow_b_is_unfavorable(tmp_path):
    result = _synthetic(tmp_path, b_wall=22.0)
    assert result["release_mix"]["verdict"] == "défavorable"


def test_verdict_without_parity_is_not_conclusive(tmp_path):
    _synthetic(tmp_path)
    (tmp_path / "parity.json").write_text(json.dumps({"ok": False}))
    result = qd.stage_verdict(tmp_path)
    assert result["release_mix"]["verdict"] == "non concluant"


def test_caching_bank_decodes_four_times_per_checkpointed_call():
    """Under a real reentrant checkpoint: the forward without gradient decodes without keeping, the recompute decodes
    and keeps, and the backward rereads the kept bank and frees it: 2 decodes over 3 passes, 4 per call for
    two projections."""
    from torch.utils.checkpoint import checkpoint

    class Inner:
        quant_format, in_features, out_features, num_experts = "nvfp4", 4, 4, 1

        def __init__(self):
            self.calls = 0
            self.w = torch.randn(1, 4, 4)

        def dequantize_linear(self, start=0, end=None):
            self.calls += 1
            return self.w.clone()

    class Use(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, bank):
            ctx.bank = bank
            return x @ bank.dequantize_linear()[0].t()

        @staticmethod
        def backward(ctx, g):
            return g @ ctx.bank.dequantize_linear()[0], None

    inner = Inner()
    bank = qd.CachingBank(inner)
    x = torch.randn(3, 4, requires_grad=True)
    out = checkpoint(lambda t: Use.apply(t, bank), x, use_reentrant=True)
    out.sum().backward()
    assert inner.calls == 2 and bank.slot is None
    torch.testing.assert_close(x.grad, torch.ones(3, 4) @ inner.w[0])
    with torch.no_grad():
        bank.dequantize_linear(0, 1)  # a slice always goes through the bank
    assert inner.calls == 3
