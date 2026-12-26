# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Ovis's multimodal preprocessing."""

import pytest
from PIL import Image

from vllm.model_executor.models.ovis import OvisMultiModalProcessor
from vllm.multimodal import MULTIMODAL_REGISTRY

from ...utils import build_model_context


@pytest.mark.parametrize("model_id", ["ATH-MaaS/Ovis2-1B"])
def test_images_with_different_grids(model_id: str):
    """Images split into different grids can be processed in one request."""
    ctx = build_model_context(model_id, limit_mm_per_prompt={"image": 2})
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    assert isinstance(processor, OvisMultiModalProcessor)
    images = [Image.new("RGB", (1920, 1080)), Image.new("RGB", (400, 400))]

    processed_inputs = processor(
        "<image>\n<image>\n",
        mm_items=processor.info.parse_mm_data({"image": images}),
        hf_processor_mm_kwargs={},
    )

    items = processed_inputs["mm_kwargs"].require_data()["image"]
    grids = [item["grids"].data.tolist() for item in items]
    assert grids[0] != grids[1]

    hf_processor = processor.info.get_hf_processor()
    for item, grid in zip(items, grids):
        expected = processor.image_indicators_to_visual_tokens(
            hf_processor.construct_image_indicators(grid)
        )
        assert item["indicator_tokens"].data.tolist() == expected
