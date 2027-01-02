# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression test for DeepSeek-OCR TensorSchema validation with empty images_crop.

When using the Gundam preset (BASE_SIZE=1024, IMAGE_SIZE=640, CROP_MODE=True),
images that are small enough to not require cropping produce an empty
images_crop tensor with shape (0, 3, 640, 640). The _parse_and_validate_image_input
method must correctly read image_size from this tensor's shape rather than
falling back to base_size, which would cause a TensorSchema mismatch.

Run with:
  pytest tests/models/multimodal/processing/test_deepseek_ocr.py -v
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import AutoTokenizer

from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm
from vllm.model_executor.models.deepencoder import (
    ImageEncoderViT,
    window_unpartition,
)
from vllm.model_executor.models.deepseek_ocr import (
    DeepseekOCRForCausalLM,
    DeepseekOCRImagePixelInputs,
)
from vllm.model_executor.models.deepseek_ocr2 import DeepseekOCR2ForCausalLM
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import get_mm_max_toks_per_item
from vllm.transformers_utils.processors.deepseek_ocr import (
    MIN_CROPS,
    DeepseekOCRProcessor,
    ImageTransform,
    calculate_aspect_ratios,
)

from ...utils import build_model_context

MODEL_ID = "deepseek-ai/DeepSeek-OCR"


@pytest.fixture(scope="module")
def processor():
    """Load the DeepseekOCRProcessor with tokenizer from HuggingFace."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    return DeepseekOCRProcessor(tokenizer=tokenizer)


class TestDeepseekOCREmptyImagesCrop:
    """Verify TensorSchema validation handles empty images_crop correctly."""

    def test_empty_images_crop_small_image(self, processor):
        """A small image (<=640px) produces empty images_crop and should
        not crash the TensorSchema validation.

        Previously, the code used `numel() > 0` to decide whether to read
        image_size from the tensor shape. When numel()==0, it fell back to
        base_size=1024, mismatching the actual tensor dim of 640.
        """
        # Small image: both dims <= IMAGE_SIZE (640) → no crops
        small_image = Image.new("RGB", (100, 100), color="red")

        result = processor(
            prompt="<image>\nDescribe this image.",
            images=[small_image],
        )

        pixel_values = result["pixel_values"]
        images_crop = result["images_crop"]
        images_spatial_crop = result["images_spatial_crop"]

        # Processor must produce an empty crop tensor for a small image
        assert images_crop.shape[0] == 0

        base_size = pixel_values.shape[-1]
        image_size = images_crop.shape[-1] if images_crop is not None else base_size

        # This should NOT raise ValueError
        schema = DeepseekOCRImagePixelInputs(
            type="pixel_values",
            data=pixel_values,
            images_crop=images_crop,
            images_spatial_crop=images_spatial_crop,
            resolve_bindings={
                "base_size": base_size,
                "image_size": image_size,
            },
        )

        assert schema.data.shape == (1, 3, 1024, 1024)
        assert schema.images_crop.shape == (0, 3, 640, 640)

    def test_populated_images_crop_large_image(self, processor):
        """A large image (>640px) produces populated images_crop."""
        # Large image: exceeds IMAGE_SIZE (640) → dynamic crop tiles
        large_image = Image.new("RGB", (1200, 800), color="blue")

        result = processor(
            prompt="<image>\nDescribe this image.",
            images=[large_image],
        )

        pixel_values = result["pixel_values"]
        images_crop = result["images_crop"]
        images_spatial_crop = result["images_spatial_crop"]

        assert images_crop.shape[0] > 0

        base_size = pixel_values.shape[-1]
        image_size = images_crop.shape[-1]

        schema = DeepseekOCRImagePixelInputs(
            type="pixel_values",
            data=pixel_values,
            images_crop=images_crop,
            images_spatial_crop=images_spatial_crop,
            resolve_bindings={
                "base_size": base_size,
                "image_size": image_size,
            },
        )

        assert schema.data.shape == (1, 3, 1024, 1024)
        assert schema.images_crop.shape[-1] == 640

    def test_mismatched_image_size_raises(self, processor):
        """Deliberately wrong image_size binding should still be caught
        by TensorSchema validation."""
        small_image = Image.new("RGB", (100, 100), color="green")

        result = processor(
            prompt="<image>\nDescribe this image.",
            images=[small_image],
        )

        pixel_values = result["pixel_values"]
        images_crop = result["images_crop"]
        images_spatial_crop = result["images_spatial_crop"]

        with pytest.raises(ValueError, match="images_crop"):
            DeepseekOCRImagePixelInputs(
                type="pixel_values",
                data=pixel_values,
                images_crop=images_crop,
                images_spatial_crop=images_spatial_crop,
                resolve_bindings={
                    "base_size": 1024,
                    "image_size": 1024,  # Wrong! Tensor has 640
                },
            )


class TestDeepseekOCRInputValidation:
    """Bare `assert` used to validate user input here returned HTTP 500
    (AssertionError) instead of HTTP 400 (ValueError) and disappeared under
    `python -O`, silently corrupting the tokenized sequence. See #53850.
    """

    def test_mismatched_image_count_raises_value_error(self, processor):
        """Two `<image>` tokens with one image must raise ValueError, not
        AssertionError (which would yield HTTP 500 and, under `-O`, silently
        drop the middle text segment)."""
        image = Image.new("RGB", (100, 100), color="red")
        with pytest.raises(ValueError, match="does not match number of images"):
            processor(prompt="<image> and <image>", images=[image])

    def test_missing_prompt_raises_value_error(self, processor):
        image = Image.new("RGB", (100, 100), color="red")
        with pytest.raises(ValueError, match="prompt and images"):
            processor(prompt=None, images=[image])

    def test_missing_images_raises_value_error(self, processor):
        with pytest.raises(ValueError, match="prompt and images"):
            processor(prompt="<image>\nDescribe this image.", images=None)

    @pytest.mark.parametrize(
        ("base_size", "image_size"),
        [
            (7, 640),
            (1024, 0),
            (-16, 640),
            (1024, 15),
            (500, 640),
            (1024, 650),
            (True, 640),
            (1024, 640.0),
        ],
    )
    def test_invalid_processor_view_sizes_raise_value_error(
        self, processor, base_size, image_size
    ):
        with pytest.raises(ValueError):
            DeepseekOCRProcessor(
                tokenizer=processor.tokenizer,
                base_size=base_size,
                image_size=image_size,
            )

    @pytest.mark.usefixtures("default_vllm_config")
    @pytest.mark.parametrize(
        "model_id",
        [MODEL_ID, "deepseek-ai/DeepSeek-OCR-2", "baidu/Unlimited-OCR"],
    )
    @pytest.mark.parametrize(
        "invalid_kwargs",
        [{"base_size": 7}, {"base_size": 528}, {"image_size": 528}],
    )
    def test_processing_info_rejects_unsupported_view_size_tiers(
        self, model_id, invalid_kwargs
    ):
        ctx = build_model_context(model_id, limit_mm_per_prompt={"image": 1})
        mm_processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
        with pytest.raises(ValueError):
            mm_processor.info.get_hf_processor(**invalid_kwargs)

    @pytest.mark.usefixtures("default_vllm_config")
    def test_deepencoder_subpatch_inputs_raise_value_error(self):
        encoder = ImageEncoderViT(
            img_size=64,
            patch_size=16,
            embed_dim=32,
            depth=1,
            num_heads=4,
            out_chans=32,
            window_size=14,
            last_conv_output=32,
        )
        with pytest.raises(ValueError):
            encoder(torch.zeros(1, 3, 7, 7))
        with pytest.raises(ValueError):
            assert encoder.pos_embed is not None
            encoder.get_abs_pos(encoder.pos_embed, 0)
        with pytest.raises(ValueError):
            window_unpartition(
                torch.empty((0, 14, 14, 8)),
                window_size=14,
                pad_hw=(0, 0),
                hw=(0, 0),
            )


def _balanced_normalized_pixels(
    batch: int = 1, channels: int = 3, height: int = 64, width: int = 64
) -> torch.Tensor:
    """Build a pixel tensor whose values cancel to an exact sum of 0.

    Matches the normalized half-black / half-white case from the DeepSeek-OCR
    processor (Normalize(0.5, 0.5) maps 0→-1 and 255→+1).
    """
    assert width % 2 == 0
    pixel_values = torch.ones(batch, channels, height, width)
    pixel_values[..., : width // 2] = -1.0
    assert pixel_values.sum().item() == 0.0
    return pixel_values


class TestDeepseekOCRZeroSumPixelsAccepted:
    """Zero-sum normalized pixels must still produce validated image inputs.

    Returning None from `_parse_and_validate_image_input` makes
    `embed_multimodal` return None and trips the worker encoder-output
    sanity check, killing EngineCore. The zero-sum shortcut is therefore
    removed; balanced images must parse like any other valid tensor.
    """

    def test_ocr_accepts_balanced_normalized_pixels(self):
        pixel_values = _balanced_normalized_pixels()
        images_crop = torch.zeros(0, 3, 40, 40)
        images_spatial_crop = torch.tensor([[1, 1]])

        image_input = DeepseekOCRForCausalLM._parse_and_validate_image_input(
            None,
            pixel_values=pixel_values,
            images_crop=images_crop,
            images_spatial_crop=images_spatial_crop,
        )

        assert image_input is not None
        assert image_input.data is pixel_values

    def test_ocr2_accepts_balanced_normalized_pixels(self):
        pixel_values = _balanced_normalized_pixels()
        images_crop = torch.zeros(0, 3, 40, 40)
        images_spatial_crop = torch.tensor([[1, 1]])
        model = SimpleNamespace(vision_config=SimpleNamespace(image_size=64))

        image_input = DeepseekOCR2ForCausalLM._parse_and_validate_image_input(
            model,
            pixel_values=pixel_values,
            images_crop=images_crop,
            images_spatial_crop=images_spatial_crop,
        )

        assert image_input is not None
        assert image_input.data is pixel_values

    def test_image_transform_half_black_half_white_sums_to_zero(self):
        """A 1024×1024 half-black/half-white PNG through ImageTransform
        (ToTensor + Normalize(0.5, 0.5)) yields an exact zero sum, and parse
        must still accept it.
        """
        image = Image.new("RGB", (1024, 1024), (0, 0, 0))
        image.paste(Image.new("RGB", (512, 1024), (255, 255, 255)), (512, 0))
        pixel_values = ImageTransform()(image).unsqueeze(0)
        assert pixel_values.sum().item() == 0.0

        images_crop = torch.zeros(0, 3, 640, 640)
        images_spatial_crop = torch.tensor([[1, 1]])
        image_input = DeepseekOCRForCausalLM._parse_and_validate_image_input(
            None,
            pixel_values=pixel_values,
            images_crop=images_crop,
            images_spatial_crop=images_spatial_crop,
        )
        assert image_input is not None
        assert torch.equal(image_input.data, pixel_values)


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("model_id", [MODEL_ID, "deepseek-ai/DeepSeek-OCR-2"])
@pytest.mark.parametrize("kwargs", [{}, {"crop_mode": False}, {"max_crops": 1}])
@pytest.mark.parametrize("prompt_as_tokens", [False, True])
def test_crop_kwargs_match_processed_image_tokens(model_id, kwargs, prompt_as_tokens):
    """Crop overrides must reserve the tokens actually emitted by the processor."""
    images = [Image.new("RGB", (1600, 1200)), Image.new("RGB", (400, 300))]
    results = []
    for on_engine in (False, True):
        ctx = build_model_context(
            model_id,
            mm_processor_kwargs=kwargs if on_engine else None,
            limit_mm_per_prompt={"image": 2},
            mm_processor_cache_gb=0.01,
        )
        processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
        hf = processor.info.get_hf_processor(**kwargs)
        prompt = "<image>\n<image>\nRead the text."
        expected = hf(prompt=prompt, images=images, **kwargs)[
            "num_image_tokens"
        ].tolist()
        if prompt_as_tokens:
            prompt = ctx.get_tokenizer().encode(prompt)
        for _ in range(2):
            result = processor(
                prompt,
                mm_items=processor.info.parse_mm_data({"image": images}),
                hf_processor_mm_kwargs={} if on_engine else kwargs,
            )
            assert [p.length for p in result["mm_placeholders"]["image"]] == expected
        results.append(result["prompt_token_ids"])
    assert results[0] == results[1]


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("model_id", [MODEL_ID, "deepseek-ai/DeepSeek-OCR-2"])
@pytest.mark.parametrize("kwargs", [None, {"max_crops": 9}])
def test_image_budget_covers_every_tile_layout(model_id, kwargs):
    ctx = build_model_context(
        model_id, mm_processor_kwargs=kwargs, limit_mm_per_prompt={"image": 32}
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    hf = processor.info.get_hf_processor()
    tile = hf.image_size
    images = [
        Image.new("RGB", (tile * width, tile * height))
        for width, height in calculate_aspect_ratios(MIN_CROPS, hf.max_crops)
    ]
    lengths = [
        processor(
            "<image>",
            mm_items=processor.info.parse_mm_data({"image": [image]}),
            hf_processor_mm_kwargs={},
        )["mm_placeholders"]["image"][0].length
        for image in images
    ]
    budget = get_mm_max_toks_per_item(processor, {"image": 1}, None)["image"]
    assert budget == max(lengths)


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize(
    "model_id", [MODEL_ID, "baidu/Unlimited-OCR", "baidu/Unlimited-OCR-2"]
)
def test_mm_device_do_normalize(model_id: str):
    ctx = build_model_context(model_id, limit_mm_per_prompt={"image": 1})
    assert ctx.model_config.multimodal_config.mm_device_do_normalize
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    input_norm = FusedMMInputNorm([0.5] * 3, [0.5] * 3, 1 / 255, layout="bchw")

    rng = np.random.RandomState(0)
    image = Image.fromarray(rng.randint(0, 256, (800, 1200, 3), dtype=np.uint8))

    def run(device_normalize: bool) -> dict[str, torch.Tensor]:
        ctx.model_config.multimodal_config.mm_device_do_normalize = device_normalize
        out = processor(
            "<image>",
            mm_items=processor.info.parse_mm_data({"image": [image]}),
            hf_processor_mm_kwargs={},
        )
        return out["mm_kwargs"].get_data()

    raw = run(True)
    normalized = run(False)

    for key in ("pixel_values", "images_crop"):
        assert raw[key].dtype == torch.uint8
        assert raw[key].shape[0] > 0
        torch.testing.assert_close(
            input_norm.forward_native(raw[key], normalized[key].dtype),
            normalized[key],
        )
