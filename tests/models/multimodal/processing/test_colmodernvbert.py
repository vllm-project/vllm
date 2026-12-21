# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ColModernVBERT's multimodal preprocessing."""

import numpy as np
import pytest
import torch
from PIL import Image

from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform

from ...utils import build_model_context

_MODEL_ID = "ModernVBERT/colmodernvbert-merged"


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize(
    "mm_processor_kwargs",
    [
        {},
        {"images_kwargs": {"do_rescale": False, "do_normalize": False}},
        {"images_kwargs": {"do_rescale": True, "do_normalize": True}},
    ],
)
def test_mm_device_do_normalize(mm_processor_kwargs):
    """Pixels normalized on device must match the HF processor's, also when a
    request sets the normalization flags in `images_kwargs`."""
    device = current_platform.device_type
    ctx = build_model_context(_MODEL_ID, limit_mm_per_prompt={"image": 1})
    mm_config = ctx.model_config.multimodal_config
    assert mm_config.mm_device_do_normalize

    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 256, (470, 310, 3), dtype=np.uint8))
    mm_items = processor.info.parse_mm_data({"image": [image]})

    def pixel_values(**kwargs) -> torch.Tensor:
        return processor("", mm_items=mm_items, **kwargs)["mm_kwargs"].get_data()[
            "pixel_values"
        ]

    raw = pixel_values(hf_processor_mm_kwargs=mm_processor_kwargs)
    mm_config.mm_device_do_normalize = False
    normalized = pixel_values()
    mm_config.mm_device_do_normalize = True

    assert raw.dtype == torch.uint8
    input_norm = build_mm_input_norm(ctx.model_config, layout="bchw").to(device)
    torch.testing.assert_close(
        input_norm(raw.flatten(0, 1).to(device), normalized.dtype),
        normalized.flatten(0, 1).to(device),
        rtol=1e-5,
        atol=1e-6,
    )
