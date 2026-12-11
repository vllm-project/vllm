# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import pytest
import torch
from PIL import Image

from vllm.model_executor.layers.fusion.mm_input_norm import (
    FusedMMInputNorm,
    build_mm_input_norm,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform

from ...utils import build_model_context


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("model_id", ["OpenGVLab/InternVL3-1B-hf"])
def test_mm_device_do_normalize(model_id: str):
    """Raw pixels normalised on device must match the CPU processor output."""
    device = current_platform.device_type
    ctx = build_model_context(model_id, limit_mm_per_prompt={"image": 1, "video": 1})
    assert ctx.model_config.multimodal_config.mm_device_do_normalize
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    rng = np.random.RandomState(0)
    mm_data = {
        "image": [Image.fromarray(rng.randint(0, 256, (470, 310, 3), dtype=np.uint8))],
        "video": [rng.randint(0, 256, (4, 112, 168, 3), dtype=np.uint8)],
    }
    prompt = processor.dummy_inputs.get_dummy_text({"image": 1, "video": 1})

    def run(device_normalize: bool) -> dict[str, torch.Tensor]:
        ctx.model_config.multimodal_config.mm_device_do_normalize = device_normalize
        out = processor(prompt, mm_items=processor.info.parse_mm_data(mm_data))
        return out["mm_kwargs"].get_data()

    normalized = run(False)
    raw = run(True)
    input_norm = build_mm_input_norm(ctx.model_config, layout="bchw").to(device)
    assert isinstance(input_norm, FusedMMInputNorm)

    for key in ("pixel_values", "pixel_values_videos"):
        assert isinstance(raw[key], torch.Tensor)
        assert isinstance(normalized[key], torch.Tensor)
        assert raw[key].dtype == torch.uint8
        assert raw[key].shape == normalized[key].shape
        torch.testing.assert_close(
            input_norm(raw[key].to(device), normalized[key].dtype),
            normalized[key].to(device),
            rtol=1e-5,
            atol=1e-6,
        )
