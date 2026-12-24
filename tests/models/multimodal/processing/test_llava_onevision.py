# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
from functools import partial

import numpy as np
import pytest
import torch
from PIL import Image
from pqdm.threads import pqdm

from vllm import envs
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.models.vision import normalize_patch_pixels
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.parse import ImageSize
from vllm.multimodal.processing import BaseMultiModalProcessor
from vllm.platforms import current_platform
from vllm.tokenizers.hf import maybe_make_thread_pool

from ...utils import build_model_context


def _validate_image_max_tokens_one(
    processor: BaseMultiModalProcessor,
    max_tokens: int,
    failed_size_excs: list[tuple[ImageSize, Exception]],
    image_size: ImageSize,
) -> None:
    info = processor.info
    feature_size = info.get_num_image_tokens(
        image_width=image_size.width, image_height=image_size.height
    )

    try:
        assert feature_size <= max_tokens, f"{feature_size} <= {max_tokens}"
    except Exception as exc:
        failed_size_excs.append((image_size, exc))


@pytest.mark.skip(
    "This test takes around 5 minutes to run. Comment this out to run it manually."
)
@pytest.mark.parametrize("model_id", ["llava-hf/llava-onevision-qwen2-0.5b-ov-hf"])
def test_processor_max_tokens(model_id):
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs=None,
        limit_mm_per_prompt={"image": 1},
    )

    # Avoid tokenizer already borrowed error
    maybe_make_thread_pool(ctx.tokenizer)

    processor = MULTIMODAL_REGISTRY.create_processor(
        ctx.model_config,
        tokenizer=ctx.tokenizer,
    )

    info = processor.info

    seen_aspect_ratios = set[float]()
    image_sizes = list[ImageSize]()

    # The aspect ratio of the grid layout is between 1 and 6
    # NOTE: Assumes that feature size calculation is the same if we
    # swap the width and height of the image
    for w, h in itertools.product(range(32, 4096), repeat=2):
        aspect_ratio = w / h
        if 1 <= aspect_ratio <= 6 and aspect_ratio not in seen_aspect_ratios:
            image_sizes.append(ImageSize(w, h))
            seen_aspect_ratios.add(aspect_ratio)

    failed_size_excs = list[tuple[ImageSize, Exception]]()

    validate_one = partial(
        _validate_image_max_tokens_one,
        processor,
        info.get_max_image_tokens(),
        failed_size_excs,
    )
    pqdm(image_sizes, validate_one, n_jobs=8, desc="Validating image sizes")

    if failed_size_excs:
        msg = "Found failing image sizes:" + "\n========\n".join(
            f"[{size}]\n{exc}" for size, exc in failed_size_excs
        )
        raise AssertionError(msg)


def _validate_image_prompt_replacements_one(
    processor: BaseMultiModalProcessor,
    num_imgs: int,
    failed_size_excs: list[tuple[ImageSize, Exception]],
    image_size: ImageSize,
) -> None:
    prompt = "<image>" * num_imgs
    image = Image.new("RGB", size=image_size)
    mm_data = {"image": [image] * num_imgs}

    try:
        # The processor will throw an error if there is a mismatch
        # in the prompt replacements
        processed_inputs = processor(
            prompt,
            mm_items=processor.info.parse_mm_data(mm_data),
            hf_processor_mm_kwargs={},
        )

        image_placeholders = processed_inputs["mm_placeholders"]["image"]
        assert len(image_placeholders) == num_imgs

        first_placeholder = image_placeholders[0]

        assert first_placeholder.offset == 0
        assert (
            first_placeholder.length
            == len(processed_inputs["prompt_token_ids"]) // num_imgs
        )
    except Exception as exc:
        failed_size_excs.append((image_size, exc))


def _test_image_prompt_replacements(
    processor,
    *,
    num_imgs: int,
    image_sizes: list[ImageSize],
) -> None:
    """Ensure LlavaOnevisionMultiModalProcessor
    handles prompt replacement properly for input images.
    """
    failed_size_excs = list[tuple[ImageSize, Exception]]()

    validate_one = partial(
        _validate_image_prompt_replacements_one,
        processor,
        num_imgs,
        failed_size_excs,
    )
    pqdm(image_sizes, validate_one, n_jobs=8, desc="Validating image sizes")

    if failed_size_excs:
        msg = "Found failing image sizes:" + "\n========\n".join(
            f"[{size}]\n{exc}" for size, exc in failed_size_excs
        )
        raise AssertionError(msg)


@pytest.mark.parametrize("model_id", ["llava-hf/llava-onevision-qwen2-0.5b-ov-hf"])
@pytest.mark.parametrize("num_imgs", [1, 2])
def test_processor_prompt_replacements_regression(model_id, num_imgs):
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs=None,
        limit_mm_per_prompt={"image": num_imgs},
    )

    # Avoid tokenizer already borrowed error
    maybe_make_thread_pool(ctx.tokenizer)

    processor = MULTIMODAL_REGISTRY.create_processor(
        ctx.model_config,
        tokenizer=ctx.tokenizer,
    )

    image_ratios = [
        (171, 152),
        (184, 161),
        (198, 176),
        (333, 296),
        (369, 328),
        (488, 183),
        (2560, 1669),
    ]
    image_sizes = [
        size for w, h in image_ratios for size in [ImageSize(w, h), ImageSize(h, w)]
    ]

    _test_image_prompt_replacements(
        processor,
        num_imgs=num_imgs,
        image_sizes=image_sizes,
    )


@pytest.mark.skip(
    "This test takes around 2 hours to run. Comment this out to run it manually."
)
@pytest.mark.parametrize("model_id", ["llava-hf/llava-onevision-qwen2-0.5b-ov-hf"])
@pytest.mark.parametrize("num_imgs", [1])
def test_processor_prompt_replacements_all(model_id, num_imgs):
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs=None,
        limit_mm_per_prompt={"image": num_imgs},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    seen_aspect_ratios = set[float]()
    image_sizes = list[ImageSize]()

    # The aspect ratio of the grid layout is between 1 and 6
    # NOTE: Assumes that feature size calculation is the same if we
    # swap the width and height of the image
    for w, h in itertools.product(range(64, 1024), repeat=2):
        aspect_ratio = w / h
        if 1 <= aspect_ratio <= 6 and aspect_ratio not in seen_aspect_ratios:
            image_sizes.append(ImageSize(w, h))
            seen_aspect_ratios.add(aspect_ratio)

    _test_image_prompt_replacements(
        processor,
        num_imgs=num_imgs,
        image_sizes=image_sizes,
    )


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("model_id", ["llava-hf/llava-onevision-qwen2-0.5b-ov-hf"])
def test_mm_device_do_normalize(model_id):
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

    def run(device_normalize: bool) -> dict[str, torch.Tensor]:
        ctx.model_config.multimodal_config.mm_device_do_normalize = device_normalize
        out = processor(
            "<image><video>", mm_items=processor.info.parse_mm_data(mm_data)
        )
        return out["mm_kwargs"].get_data()

    normalized = run(False)
    raw = run(True)
    input_norm = build_mm_input_norm(ctx.model_config).to(device)

    # Direct model calls may still supply BCHW pixels.
    bchw = build_mm_input_norm(ctx.model_config, layout="bchw").to(device)
    images = torch.arange(96, dtype=torch.uint8).reshape(2, 3, 4, 4).to(device)
    torch.testing.assert_close(
        normalize_patch_pixels(input_norm, images, torch.float32),
        bchw(images, torch.float32),
    )

    for key in ("pixel_values", "pixel_values_videos"):
        assert raw[key].dtype == torch.uint8
        pixels = raw[key].flatten(0, 1).to(device)
        expected = normalized[key].flatten(0, 1).to(device)
        torch.testing.assert_close(
            normalize_patch_pixels(input_norm, pixels, expected.dtype),
            expected,
            rtol=1e-5,
            atol=1e-6,
        )


def test_mixed_video_sizes_match_on_partial_cache_hit():
    ctx = build_model_context(
        "llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
        limit_mm_per_prompt={"video": 2},
        mm_processor_cache_gb=1,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    standard = np.zeros((2, 384, 384, 3), dtype=np.uint8)
    small = np.ones((2, 32, 48, 3), dtype=np.uint8)

    def process(videos, cache=None):
        return processor(
            "<video>" * len(videos),
            mm_items=processor.info.parse_mm_data({"video": videos}),
            hf_processor_mm_kwargs={"videos_kwargs": {"do_resize": False}},
            cache=cache,
        )

    expected = process([small, standard])
    cache = MultiModalProcessorOnlyCache(ctx.model_config)
    process([standard], cache)
    actual = process([small, standard], cache)
    assert cache.make_stats().hits == 1
    assert actual["prompt_token_ids"] == expected["prompt_token_ids"]
    pixels = actual["mm_kwargs"].get_data()["pixel_values_videos"]
    assert pixels[0].shape == (2, 3, 32, 48)
    assert pixels[1].shape == (2, 729, 3 * 14**2)
    torch.testing.assert_close(
        pixels, expected["mm_kwargs"].get_data()["pixel_values_videos"], rtol=0, atol=0
    )


@pytest.mark.parametrize("model_id", ["llava-hf/llava-onevision-qwen2-0.5b-ov-hf"])
def test_video_budget_rejects_frames_before_sampling(
    monkeypatch: pytest.MonkeyPatch, model_id: str
) -> None:
    """The budget counts the frames the sampler returns, before sampling."""
    ctx = build_model_context(model_id, limit_mm_per_prompt={"video": 1})
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    hf_processor = processor.info.get_hf_processor()
    video = np.zeros((15, 64, 64, 3), dtype=np.uint8)

    def process(num_frames: int) -> torch.Tensor:
        out = processor(
            hf_processor.video_token,
            mm_items=processor.info.parse_mm_data({"video": [video]}),
            hf_processor_mm_kwargs={"do_sample_frames": True, "num_frames": num_frames},
        )
        pixels = out["mm_kwargs"].get_data()["pixel_values_videos"][0]
        assert isinstance(pixels, torch.Tensor)
        return pixels

    # The budget applies before patch extraction drops incomplete edge patches.
    config = ctx.model_config.hf_config.vision_config
    frame_elements = config.image_size**2 * config.num_channels
    frame_bytes = frame_elements * process(12).element_size()
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_PREPROCESSING_BYTES", 12 * frame_bytes)
    assert process(12).shape[0] == 12

    def fail_sampling(*args: object, **kwargs: object):
        raise AssertionError("Frames were sampled before the budget check.")

    monkeypatch.setattr(
        type(hf_processor.video_processor), "sample_frames", fail_sampling
    )
    with pytest.raises(VLLMValidationError, match="VLLM_MAX_MEDIA_PREPROCESSING_BYTES"):
        process(13)
