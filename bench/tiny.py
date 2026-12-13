"""Tiny model for the CPU smoke test: the Inkling2Loop layout of Halo's CPU tests (tests/common/inkling2.py), as a
composite (so the row's LoRA regex matches unchanged), with Halo's family patches, the EP layer at EP1 (as in the
production row), LoRA r16/alpha 32 on the same targets, and the reentrant checkpoint. Only the size, the eager attention
(CPU) and the per-expert loop differ (grouped_mm requires SM90+). The smoke test validates the bench mechanics, not the
timings."""

from __future__ import annotations

import re

import torch
import yaml
from peft import LoraConfig, get_peft_model

from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import excite_messages
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model

ROW_CONFIG = "/workspace/scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml"


def row_lora() -> dict:
    cfg = yaml.safe_load(open(ROW_CONFIG).read().replace("${", "{"))
    return {k: cfg[k] for k in ("lora_r", "lora_alpha", "lora_dropout", "lora_target_modules")}


def build_tiny_model(dtype=torch.bfloat16, attn="eager"):
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["inkling2_loop"])
    excite_messages(model)
    model.config._attn_implementation = attn
    model.config.get_text_config()._attn_implementation = attn
    model = apply_ep_layers(model, single_process_ep_config())
    model = model.to(dtype)
    lora = row_lora()
    targets = lora["lora_target_modules"]
    matched = [n for n, _ in model.named_modules() if re.fullmatch(targets, n)]
    if not matched:
        raise AssertionError(f"the row's LoRA regex matches no module of the tiny model: {targets}")
    model = get_peft_model(
        model,
        LoraConfig(r=lora["lora_r"], lora_alpha=lora["lora_alpha"], lora_dropout=lora["lora_dropout"],
                   target_modules=targets),
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    return model, len(matched)
