# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
import torch
from PIL import Image

from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.multimodal import MULTIMODAL_REGISTRY

from ...utils import build_model_context


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize(
    "model_id", ["ATH-MaaS/Ovis2-1B", "ATH-MaaS/Ovis1.6-Llama3.2-3B"]
)
def test_mm_device_do_normalize(model_id: str):
    """Raw pixels normalised on device must match the CPU processor output,
    including the padding that squares each crop."""
    ctx = build_model_context(model_id, limit_mm_per_prompt={"image": 1})
    assert ctx.model_config.multimodal_config.mm_device_do_normalize
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    std = processor.info.get_hf_processor().image_processor.image_std
    input_norm = build_mm_input_norm(ctx.model_config, layout="bchw")

    # Non-square, so every crop is padded to a square.
    rng = np.random.RandomState(0)
    image = Image.fromarray(rng.randint(0, 256, (310, 470, 3), dtype=np.uint8))

    def run(device_normalize: bool) -> torch.Tensor:
        ctx.model_config.multimodal_config.mm_device_do_normalize = device_normalize
        out = processor(
            "<image>",
            mm_items=processor.info.parse_mm_data({"image": [image]}),
        )
        return out["mm_kwargs"].get_data()["pixel_values"].flatten(0, 1)

    raw = run(True)
    normalized = run(False)

    assert raw.dtype == torch.uint8
    torch.testing.assert_close(
        input_norm.forward_native(raw, normalized.dtype),
        normalized,
        rtol=0,
        # uint8 padding holds round(mean * 255) instead of the exact mean.
        atol=0.5 / 255 / min(std),
    )


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize(
    "model_id",
    ["ATH-MaaS/Ovis2.5-2B", "ATH-MaaS/OvisOCR", "ATH-MaaS/Ovis2.6-30B-A3B"],
)
def test_mm_device_do_normalize_ovis2_5(model_id: str):
    """Raw pixels normalised on device must match the CPU processor output."""
    ctx = build_model_context(model_id, limit_mm_per_prompt={"image": 1, "video": 1})
    assert ctx.model_config.multimodal_config.mm_device_do_normalize
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    input_norm = build_mm_input_norm(ctx.model_config)

    rng = np.random.RandomState(0)
    mm_data = {
        "image": [Image.fromarray(rng.randint(0, 256, (310, 470, 3), dtype=np.uint8))],
        "video": [rng.randint(0, 256, (4, 112, 168, 3), dtype=np.uint8)],
    }

    def run(device_normalize: bool) -> dict[str, torch.Tensor]:
        ctx.model_config.multimodal_config.mm_device_do_normalize = device_normalize
        out = processor(
            "<image><video>", mm_items=processor.info.parse_mm_data(mm_data)
        )
        return out["mm_kwargs"].get_data()

    raw = run(True)
    normalized = run(False)

    for key in ("pixel_values", "video_pixel_values"):
        assert raw[key].dtype == torch.uint8
        torch.testing.assert_close(
            input_norm.forward_native(raw[key].flatten(0, 1), normalized[key].dtype),
            normalized[key].flatten(0, 1),
        )
