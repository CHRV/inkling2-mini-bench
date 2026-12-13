"""Image probe: versions, presence of the Inkling2Loop classes, and what TRL's default collator (the one that
Halo keeps for the row, see SPEC.md) does to two canonical rows of the same length."""

import inspect
import json

import peft
import torch
import transformers
import trl

info = {"torch": torch.__version__, "transformers": transformers.__version__, "trl": trl.__version__, "peft": peft.__version__}
try:
    from importlib.metadata import version

    info["liger_kernel"] = version("liger-kernel")
except Exception as error:  # noqa: BLE001
    info["liger_kernel"] = repr(error)
import halo

info["halo_file"] = halo.__file__
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop

info["inkling2_loop_classes"] = sorted(n for n in dir(loop) if n.startswith("Inkling2Loop"))

from trl.trainer import sft_trainer

src = inspect.getsource(sft_trainer.SFTTrainer.__init__)
info["sft_default_collator_lines"] = [
    line.strip() for line in src.splitlines() if "DataCollatorForLanguageModeling(" in line or "padding_free" in line
][:12]
collator = sft_trainer.DataCollatorForLanguageModeling(pad_token_id=0)
rows = [
    {"input_ids": list(range(1, 11)), "labels": list(range(1, 11))},
    {"input_ids": list(range(11, 21)), "labels": list(range(11, 21))},
]
batch = collator(rows)
info["trl_default_collator_keys"] = {k: list(v.shape) for k, v in batch.items()}
if "position_ids" in batch:
    info["position_ids"] = batch["position_ids"].tolist()
from halo.models.attention.selection import is_flash_attn_implementation
from halo.models.segment_markers import positions_restart

info["is_flash(inkling2_relative_flex)"] = is_flash_attn_implementation("inkling2_relative_flex")
if "position_ids" in batch:
    info["positions_restart"] = positions_restart(batch["position_ids"])
print(json.dumps(info, indent=1))
