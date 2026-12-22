# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from PIL import Image

from vllm.config import ModelConfig
from vllm.multimodal import MULTIMODAL_REGISTRY


@pytest.mark.parametrize(
    ("mm_kwargs", "expected_tokens"),
    [
        ({}, 1024),
        ({"max_num_patches": 9216}, 2304),
        ({"max_num_patches": 9216, "images_kwargs": {"max_num_patches": 1600}}, 400),
    ],
)
def test_isaac_patch_limit_matches_budget_and_profile(mm_kwargs, expected_tokens):
    config = ModelConfig(
        "PerceptronAI/Isaac-0.2-2B-Preview",
        hf_overrides={"vision_max_num_patches": 4096},
        mm_processor_kwargs=mm_kwargs,
        limit_mm_per_prompt={"image": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    counts = {"image": 1}
    budget = processor.info.get_mm_max_tokens_per_item(config.max_model_len, counts)
    dummy = processor.get_dummy_mm_inputs(counts)
    items = processor.info.parse_mm_data({"image": Image.new("RGB", (1536, 1536))})
    actual = processor("<image>", items)

    # These limits yield square grids that fill the budget after pixel shuffle.
    assert budget == {"image": expected_tokens}
    for inputs in (dummy, actual):
        (image,) = inputs["mm_placeholders"]["image"]
        assert image.get_num_embeds() == expected_tokens
