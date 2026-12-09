# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import pytest
import torch
from PIL import Image

from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform

from ...utils import build_model_context

_MODEL_ID = "OpenGVLab/InternVL3-1B-hf"


@pytest.mark.usefixtures("default_vllm_config")
def test_mm_device_do_normalize_image():
    ctx = build_model_context(
        _MODEL_ID,
        limit_mm_per_prompt={"image": 2},
    )
    assert ctx.model_config.multimodal_config.mm_device_do_normalize

    images = [
        Image.new("RGB", (500, 400), color=(17, 89, 231)),
        Image.new("RGB", (300, 300), color=(201, 13, 127)),
    ]

    ctx.model_config.multimodal_config.mm_device_do_normalize = False
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    prompt = processor.dummy_inputs.get_dummy_text({"image": len(images)})
    mm_items = processor.info.parse_mm_data({"image": images})

    normalized_inputs = processor(prompt, mm_items=mm_items)
    normalized_values = normalized_inputs["mm_kwargs"].get_data()["pixel_values"]
    assert isinstance(normalized_values, torch.Tensor)
    assert normalized_values.is_floating_point()

    ctx.model_config.multimodal_config.mm_device_do_normalize = True
    raw_inputs = processor(prompt, mm_items=mm_items)
    raw_values = raw_inputs["mm_kwargs"].get_data()["pixel_values"]
    assert isinstance(raw_values, torch.Tensor)
    assert raw_values.dtype == torch.uint8
    assert raw_values.shape == normalized_values.shape

    device = torch.device(current_platform.device_type)
    input_norm = build_mm_input_norm(ctx.model_config, layout="bchw").to(device)
    output = input_norm(raw_values.to(device), normalized_values.dtype)
    torch.testing.assert_close(
        output, normalized_values.to(device), rtol=1e-5, atol=1e-6
    )


@pytest.mark.usefixtures("default_vllm_config")
def test_mm_device_do_normalize_video():
    ctx = build_model_context(
        _MODEL_ID,
        limit_mm_per_prompt={"video": 1},
    )
    assert ctx.model_config.multimodal_config.mm_device_do_normalize

    video = np.full((2, 400, 500, 3), (45, 130, 210), dtype=np.uint8)

    ctx.model_config.multimodal_config.mm_device_do_normalize = False
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    prompt = processor.dummy_inputs.get_dummy_text({"video": 1})
    mm_items = processor.info.parse_mm_data({"video": video})

    normalized_inputs = processor(prompt, mm_items=mm_items)
    normalized_values = normalized_inputs["mm_kwargs"].get_data()["pixel_values_videos"]
    assert isinstance(normalized_values, torch.Tensor)
    assert normalized_values.is_floating_point()

    ctx.model_config.multimodal_config.mm_device_do_normalize = True
    raw_inputs = processor(prompt, mm_items=mm_items)
    raw_values = raw_inputs["mm_kwargs"].get_data()["pixel_values_videos"]
    assert isinstance(raw_values, torch.Tensor)
    assert raw_values.dtype == torch.uint8
    assert raw_values.shape == normalized_values.shape

    device = torch.device(current_platform.device_type)
    input_norm = build_mm_input_norm(ctx.model_config, layout="bchw").to(device)
    output = input_norm(raw_values.to(device), normalized_values.dtype)
    torch.testing.assert_close(
        output, normalized_values.to(device), rtol=1e-5, atol=1e-6
    )
