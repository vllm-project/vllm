# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from PIL import Image

from vllm.multimodal import MULTIMODAL_REGISTRY

from ...utils import build_model_context


@pytest.mark.parametrize(
    ("options", "expected_tokens"),
    [
        ({}, 1536),
        ({"width": 64}, 1536),
        ({"height": 64}, 1536),
        ({"width": 1023, "height": 1536}, 1536),
        ({"width": 1248, "height": 1248}, 1521),
    ],
)
def test_dummy_image_fills_available_budget(
    options: dict[str, int], expected_tokens: int
):
    ctx = build_model_context(
        "PerceptronAI/Isaac-0.2-2B-Preview",
        limit_mm_per_prompt={"image": {"count": 1, **options}},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    mm_counts = {"image": 1}
    seq_len = ctx.model_config.max_model_len
    budget = processor.info.get_mm_max_tokens_per_item(seq_len, mm_counts)
    images = processor.dummy_inputs.get_dummy_mm_data(
        seq_len, mm_counts, ctx.model_config.get_multimodal_config().limit_per_prompt
    )["image"]
    assert isinstance(images, list)
    assert isinstance(images[0], Image.Image)
    width, height = images[0].size
    assert width <= options.get("width", width)
    assert height <= options.get("height", height)

    dummy = processor.get_dummy_mm_inputs(mm_counts)
    (image,) = dummy["mm_placeholders"]["image"]
    assert budget == {"image": 1536}
    assert image.get_num_embeds() == expected_tokens
