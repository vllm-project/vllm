# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from PIL import Image

from vllm.config import ModelConfig
from vllm.multimodal import MULTIMODAL_REGISTRY

_REVISION = "7ce6ff8e4aac449e61f6086641912161b09216ae"


def _pixel_limits(low: int, high: int):
    return {"size": {"shortest_edge": low * 28**2, "longest_edge": high * 28**2}}


@pytest.mark.parametrize(
    ("trust_remote_code", "limits", "kwargs", "expected"),
    [
        (False, {}, {}, 1280),
        (False, {"width": 1008}, {}, 1280),
        (False, {"width": 50}, {"do_resize": False}, 200),
        (False, {"width": 56}, {}, 800),
        # A 28x2048 input needs 206 tokens and 28x4004 needs 288.
        (False, {"width": 28}, {}, 288),
        (False, {}, _pixel_limits(100, 251), 251),
        (False, {}, _pixel_limits(144, 251), 288),
        (False, {}, {"images_kwargs": _pixel_limits(200, 320)}, 400),
        # The Hub processor uses its own pixel limits and resize setting.
        (True, {}, _pixel_limits(200, 320), 1280),
        (True, {}, {"images_kwargs": _pixel_limits(200, 320)}, 1280),
        (True, {"width": 28}, {"images_kwargs": {"do_resize": False}}, 288),
        (True, {}, {"min_pixels": 200 * 28**2, "max_pixels": 320 * 28**2}, 400),
    ],
)
def test_paddleocr_image_token_budget(trust_remote_code, limits, kwargs, expected):
    """The profiled grid and placeholders must agree, including after upscaling."""
    config = ModelConfig(
        "PaddlePaddle/PaddleOCR-VL-1.8",
        revision=_REVISION,
        trust_remote_code=trust_remote_code,
        limit_mm_per_prompt={"image": {"count": 1, **limits}},
        mm_processor_kwargs=kwargs,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    dummy = processor.get_dummy_mm_inputs({"image": 1})
    grid = dummy["mm_kwargs"].require_data()["image"][0]["image_grid_thw"].data
    assert grid.prod().item() == expected * 2**2
    assert dummy["mm_placeholders"]["image"][0].get_num_embeds() == expected


@pytest.mark.parametrize(
    ("trust_remote_code", "kwargs", "expected"),
    [
        (True, {"max_pixels": 256 * 28**2}, [144, 256]),
        (
            False,
            {"images_kwargs": {"do_resize": False, **_pixel_limits(200, 320)}},
            [144, 400],
        ),
    ],
)
def test_paddleocr_image_placeholders(trust_remote_code, kwargs, expected):
    """Each image needs one placeholder per merged patch in its processed grid."""
    config = ModelConfig(
        "PaddlePaddle/PaddleOCR-VL-1.8",
        revision=_REVISION,
        trust_remote_code=trust_remote_code,
        limit_mm_per_prompt={"image": 2},
        mm_processor_kwargs=kwargs,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    images = [Image.new("RGB", (side, side)) for side in (336, 560)]
    inputs = processor(
        "<|IMAGE_PLACEHOLDER|>" * 2,
        mm_items=processor.info.parse_mm_data({"image": images}),
    )
    placeholders = inputs["mm_placeholders"]["image"]
    assert [p.get_num_embeds() for p in placeholders] == expected


@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_paddleocr_dummy_text_only_for_hub_processor(trust_remote_code):
    """The native processor should produce image features without tokenizing text."""
    config = ModelConfig(
        "PaddlePaddle/PaddleOCR-VL-1.8",
        revision=_REVISION,
        trust_remote_code=trust_remote_code,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    image = Image.new("RGB", (336, 336))
    mm_items = processor.info.parse_mm_data({"image": [image]})

    inputs = processor._apply_hf_processor_main(mm_items, {})
    assert inputs["image_grid_thw"].tolist() == [[1, 24, 24]]
    assert ("input_ids" in inputs) == trust_remote_code
