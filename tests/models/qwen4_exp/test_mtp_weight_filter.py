# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from safetensors.torch import save_file

from vllm.model_executor.model_loader.weight_utils import (
    filter_safetensors_files_by_weight_name,
)
from vllm.models.qwen4_exp.nvidia.mtp import Qwen4ExpMTP


def test_drafter_skips_shards_without_mtp_weights(tmp_path):
    """The drafter must not read target-only shards or the shared embeddings."""
    shards = {
        "target": ["model.language_model.layers.0.mlp.experts.0.down_proj.weight"],
        "shared": ["model.language_model.embed_tokens.weight", "lm_head.weight"],
        "draft": ["mtp.fc.weight", "model.language_model.layers.1.mlp.gate.weight"],
    }
    files = []
    for shard, names in shards.items():
        path = str(tmp_path / f"{shard}.safetensors")
        save_file({name: torch.zeros(1) for name in names}, path)
        files.append(path)

    kept = filter_safetensors_files_by_weight_name(
        files, Qwen4ExpMTP.is_unused_checkpoint_weight
    )
    assert kept == [str(tmp_path / "draft.safetensors")]
