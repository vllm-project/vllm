# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generated tiny Mistral Large 4 checkpoints for the XPU model tests.

They extend the shared checkpoint of tests/models/mistral/ml4_checkpoint_utils.py
with a vision encoder section, a BF16 variant with all-zero logits and a variant
whose last two layers share the indexer and the KV cache of the first two.
"""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tests.models.mistral.ml4_checkpoint_utils import (
    _FP8_BLOCK,
    SHARED_LAYERS,
    _checkpoint_tensors,
    _params,
)

# A small Pixtral encoder section: the real checkpoints are multimodal, so they
# resolve to PixtralForConditionalGeneration and pass the image guard. No vision
# weights are written; a test that builds the vision tower fails at config time
# or does not build it (`language_model_only`).
_VISION_ENCODER = {
    "image_token_id": 10,
    "image_break_token_id": 12,
    "image_end_token_id": 13,
    "intermediate_size": 256,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "mm_projector_id": "patch_merge",
    "spatial_merge_size": 2,
    "hidden_size": 128,
    "num_channels": 3,
    "image_size": 224,
    "max_image_size": 224,
    "patch_size": 14,
    "rope_theta": 10000.0,
    "add_pre_mm_projector_layer_norm": True,
    "adapter_bias": False,
}


def _bf16_greedy_zero_tensors() -> dict[str, torch.Tensor]:
    """The checkpoint without quantization and with all-zero logits.

    The block-FP8 weights are dequantized to BF16 (a BF16 DSpark draft, which
    Mistral Large 4 builds on main). The target's final norm, the draft's final
    norm and the Markov head output are zero, so the target and the draft both
    produce all-zero logits and greedy decoding picks token 0 in both: every
    drafted token must be accepted, whatever the random weights compute.
    """
    tensors = _checkpoint_tensors()
    for name in [name for name in tensors if name.endswith(".weight_scale")]:
        scale = tensors.pop(name)
        weight_name = name.removesuffix("_scale")
        weight = tensors[weight_name].float()
        scale = scale.float().repeat_interleave(_FP8_BLOCK, 0)
        scale = scale.repeat_interleave(_FP8_BLOCK, 1)
        tensors[weight_name] = (
            weight * scale[: weight.shape[0], : weight.shape[1]]
        ).bfloat16()
    for name in (
        "norm.weight",
        "mtp_dspark.backbone.final_norm.weight",
        "mtp_dspark.autoregressive_head.output.weight",
    ):
        tensors[name] = torch.zeros_like(tensors[name])
    return tensors


def _write_checkpoint(path: Path, params: dict, tensors: dict) -> Path:
    (path / "params.json").write_text(json.dumps(params))
    save_file(tensors, path / "consolidated.safetensors")
    return path


@pytest.fixture(scope="module")
def ml4_multimodal_compressed_tensors_checkpoint(tmp_path_factory) -> Path:
    """The shared compressed-tensors checkpoint as a multimodal checkpoint."""
    params = {**_params(), "vision_encoder": _VISION_ENCODER}
    return _write_checkpoint(
        tmp_path_factory.mktemp("ml4_mm_compressed_tensors"),
        params,
        _checkpoint_tensors(),
    )


@pytest.fixture(scope="module")
def ml4_bf16_greedy_zero_checkpoint(tmp_path_factory) -> Path:
    """Text-only BF16 checkpoint with a BF16 DSpark draft and zero logits."""
    params = _params()
    del params["quantization"]
    return _write_checkpoint(
        tmp_path_factory.mktemp("ml4_bf16_greedy_zero"),
        params,
        _bf16_greedy_zero_tensors(),
    )


@pytest.fixture(scope="module")
def ml4_shared_layers_checkpoint(tmp_path_factory) -> Path:
    """Text-only compressed-tensors checkpoint with index groups and KV
    sharing (`SHARED_LAYERS`)."""
    return _write_checkpoint(
        tmp_path_factory.mktemp("ml4_shared_layers"),
        _params(SHARED_LAYERS),
        _checkpoint_tensors(SHARED_LAYERS),
    )
