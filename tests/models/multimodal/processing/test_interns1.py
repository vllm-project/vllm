# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""InternS1 token IDs sent to `/inference/v1/generate` are checked."""

import numpy as np
import pytest
import torch
from PIL import Image

from vllm.multimodal import MULTIMODAL_REGISTRY

from ...utils import build_model_context


@pytest.mark.parametrize(
    ("modality", "key"),
    [
        ("image", "image_token_id"),
        ("video", "video_token_id"),
    ],
)
def test_wrong_token_id_is_rejected(modality: str, key: str):
    ctx = build_model_context("internlm/Intern-S1", limit_mm_per_prompt={modality: 1})
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    data = (
        Image.new("RGB", (64, 64))
        if modality == "image"
        else np.zeros((4, 64, 64, 3), dtype=np.uint8)
    )
    (item,) = processor(
        processor.dummy_inputs.get_dummy_text({modality: 1}),
        mm_items=processor.info.parse_mm_data({modality: [data]}),
        hf_processor_mm_kwargs={},
    )["mm_kwargs"][modality]
    assert item is not None

    def validate():
        processor.validate_preprocessed_item(
            modality,
            item,
            placeholder_length=1,
            metadata_only=False,
            allow_metadata_only=False,
        )

    validate()

    valid = torch.as_tensor(item[key].data)
    for invalid in (valid.float(), valid + 1, valid.reshape(1).repeat(2)):
        item[key].data = invalid
        with pytest.raises(ValueError, match=f"{key} must be"):
            validate()
