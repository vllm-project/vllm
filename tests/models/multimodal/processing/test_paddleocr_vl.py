# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.config import ModelConfig
from vllm.multimodal import MULTIMODAL_REGISTRY


@pytest.mark.parametrize(
    ("limits", "cap", "expected"),
    [({}, None, 1280), ({"width": 1008}, None, 1280), ({}, 251, 251)],
)
def test_paddleocr_image_token_budget(limits, cap, expected):
    kwargs = {}
    if cap:
        kwargs["size"] = {"shortest_edge": 144 * 28**2, "longest_edge": cap * 28**2}
    config = ModelConfig(
        "PaddlePaddle/PaddleOCR-VL-1.8",
        limit_mm_per_prompt={"image": {"count": 1, **limits}},
        mm_processor_kwargs=kwargs,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    dummy = processor.get_dummy_mm_inputs({"image": 1})
    assert dummy["mm_placeholders"]["image"][0].get_num_embeds() == expected
