# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Mapping
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image as PILImage
from transformers import Gemma3nConfig
from transformers.models.gemma3n import modeling_gemma3n as hf_gemma3n
from transformers.models.gemma4 import Gemma4AudioFeatureExtractor

from vllm.config import ModelConfig, get_current_vllm_config
from vllm.config.multimodal import MultiModalConfig
from vllm.config.offload import OffloadConfig, UVAOffloadConfig
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.layers.fusion.mm_input_norm import (
    FusedMMInputNorm,
    build_mm_input_norm,
)
from vllm.model_executor.model_loader import get_model_cls
from vllm.model_executor.model_loader.reload import record_metadata_for_reloading
from vllm.model_executor.model_loader.reload.inplace import (
    reload_weights_from_iterator,
)
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.models.gemma3n_mm import (
    Gemma3nForConditionalGeneration,
    Gemma3nMultimodalEmbedder,
    batch_audio_features,
)
from vllm.model_executor.models.gemma4_mm import (
    _VIDEO_MAX_FRAMES,
    _VIDEO_MAX_SOFT_TOKENS,
    Gemma4ForConditionalGeneration,
    Gemma4ImagePixelInputs,
    Gemma4ProcessingInfo,
)
from vllm.model_executor.models.interfaces import supports_multimodal
from vllm.model_executor.offloader import create_offloader
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.platforms import current_platform
from vllm.utils.mem_constants import GiB_bytes
from vllm.v1.worker.encoder_cudagraph_defs import ENCODER_CUDAGRAPH_AXIS_KEYS_KWARG

from ....conftest import ImageTestAssets
from ...utils import build_model_context

# TODO: to be updated to "google/gemma-4-e2b-it" once the models are available
GEMMA4_MODEL_ID = "google/gemma-4-E2B-it"
EMBEDDING_GEMMA2_MODEL_ID = "google/embeddinggemma-2"
GEMMA4_UNIFIED_MODEL_ID = "google/gemma-4-12B-it"
DIFFUSION_GEMMA_MODEL_ID = "google/diffusiongemma-26B-A4B-it"


@pytest.mark.parametrize(
    "sample_counts", [(161,), (320,), (321,), (161, 320), (161, 321)]
)
def test_audio_batching_preserves_single_frame(sample_counts):
    """Single-frame clips retain the batch and time axes consumed by the tower."""
    extractor = Gemma4AudioFeatureExtractor()
    extracted = extractor(
        [np.zeros(n, dtype=np.float32) for n in sample_counts],
        sampling_rate=16000,
        return_tensors="pt",
    )
    masks = extracted["input_features_mask"].bool()
    features = [f[m] for f, m in zip(extracted["input_features"], masks)]
    masks = [m[m] for m in masks]
    field = MultiModalFieldConfig.batched("audio").field
    batched_features, batched_masks = batch_audio_features(
        field.reduce_data(list(field.build_elems("audio", "input_features", features))),
        field.reduce_data(
            list(field.build_elems("audio", "input_features_mask", masks))
        ),
    )

    max_frames = max(f.shape[0] for f in features)
    assert batched_features.shape == (len(sample_counts), max_frames, 128)
    assert batched_masks.shape == (len(sample_counts), max_frames)
    for i, (feature, mask) in enumerate(zip(features, masks)):
        torch.testing.assert_close(batched_features[i, : len(feature)], feature)
        assert torch.equal(batched_masks[i, : len(mask)], mask)
        assert not batched_masks[i, len(mask) :].any()


def test_gemma4_image_schema_accepts_variable_patch_counts():
    Gemma4ImagePixelInputs(
        pixel_values=[
            torch.randn(10080, 768),
            torch.randn(2520, 768),
        ],
        pixel_position_ids=[
            torch.zeros(10080, 2, dtype=torch.long),
            torch.zeros(2520, 2, dtype=torch.long),
        ],
    )


def test_gemma4_image_batching_keeps_variable_patch_counts_unstacked():
    field = MultiModalFieldConfig.batched("image").field
    elems = field.build_elems(
        "image",
        "pixel_values",
        [torch.randn(10080, 768), torch.randn(2520, 768)],
    )

    reduced = field.reduce_data(list(elems))

    assert isinstance(reduced, list)
    assert [tensor.shape for tensor in reduced] == [
        torch.Size([10080, 768]),
        torch.Size([2520, 768]),
    ]


@pytest.mark.parametrize(
    "image_width,image_height,max_soft_tokens",
    [
        # Production repro: a 3x900 image (extreme aspect ratio) made the
        # prompt-side estimator return 289 while the HF Gemma 4 image
        # processor's vision tower output capped at 280, producing the
        # "Attempted to assign 280 multimodal tokens to 289 placeholders"
        # mismatch that crashed EngineCore.
        (900, 3, 280),
        (3, 900, 280),
        # Same pathology should hold for the video-frame budget (70 tokens).
        (900, 3, 70),
        # And for any other supported budget.
        (4000, 2, 1120),
    ],
)
@pytest.mark.parametrize("model_id", [GEMMA4_MODEL_ID])
def test_compute_num_soft_tokens_does_not_exceed_max_soft_tokens(
    model_id: str,
    image_width: int,
    image_height: int,
    max_soft_tokens: int,
):
    """Regression for the Gemma 3/4 multimodal crash.

    `_compute_num_soft_tokens` must never return a value larger than
    `max_soft_tokens`. The HF Gemma 4 image processor clamps its vision
    tower output to that value; if the prompt-side estimator returns more,
    the prompt has more `image` placeholder tokens than the encoder will
    fill, and `_merge_multimodal_embeddings` raises `ValueError` deep in
    the model forward.
    """
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs={"do_pan_and_scan": True},
        limit_mm_per_prompt={"image": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    assert isinstance(processor.info, Gemma4ProcessingInfo)

    num_soft_tokens = processor.info._compute_num_soft_tokens(
        image_width=image_width,
        image_height=image_height,
        max_soft_tokens=max_soft_tokens,
    )

    assert num_soft_tokens <= max_soft_tokens, (
        f"_compute_num_soft_tokens returned {num_soft_tokens} for "
        f"image_width={image_width}, image_height={image_height}, "
        f"max_soft_tokens={max_soft_tokens} — exceeds the cap that the HF "
        f"image processor enforces on its vision tower output. This is "
        f"the placeholder/encoder count mismatch that crashes EngineCore."
    )


@pytest.mark.parametrize(
    ("mm_processor_kwargs", "expected_image_tokens"),
    [
        ({}, 280),
        ({"max_soft_tokens": 70}, 70),
        ({"max_soft_tokens": 280}, 280),
        ({"max_soft_tokens": 1120}, 1120),
        ({"images_kwargs": {"max_soft_tokens": 560}}, 560),
        ({"images_kwargs": None}, 280),
        ({"images_kwargs": "not-a-dict"}, 280),
    ],
)
@pytest.mark.parametrize("model_id", [GEMMA4_MODEL_ID])
def test_get_mm_max_tokens_per_item_respects_configured_max_soft_tokens(
    model_id: str,
    mm_processor_kwargs: dict[str, object],
    expected_image_tokens: int,
):
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs=mm_processor_kwargs,
        limit_mm_per_prompt={"image": 1, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=ctx.model_config.max_model_len,
        mm_counts={"image": 1, "video": 1},
    )

    assert tokens is not None
    assert tokens["image"] == expected_image_tokens
    assert tokens["video"] == 32 * (70 + 2 + 6)


@pytest.mark.parametrize(
    ("limit_mm_per_prompt", "expected_video_tokens"),
    [
        ({"video": 1}, 32 * (70 + 2 + 6)),
        ({"video": {"count": 1}}, 32 * (70 + 2 + 6)),
        ({"video": {"count": 1, "num_frames": 1}}, 1 * (70 + 2 + 6)),
        ({"video": {"count": 1, "num_frames": 8}}, 8 * (70 + 2 + 6)),
        ({"video": {"count": 1, "num_frames": 32}}, 32 * (70 + 2 + 6)),
        ({"video": {"count": 1, "num_frames": 40}}, 32 * (70 + 2 + 6)),
    ],
)
@pytest.mark.parametrize("model_id", [GEMMA4_MODEL_ID])
def test_get_mm_max_tokens_per_item_respects_configured_video_num_frames(
    model_id: str,
    limit_mm_per_prompt: Mapping[str, int | Mapping[str, int]],
    expected_video_tokens: int,
):
    ctx = build_model_context(
        model_id,
        limit_mm_per_prompt=limit_mm_per_prompt,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=ctx.model_config.max_model_len,
        mm_counts={"video": 1},
    )

    assert tokens is not None
    assert tokens["image"] == 280
    assert tokens["video"] == expected_video_tokens


@pytest.mark.parametrize(
    ("mm_processor_kwargs", "max_soft_tokens"),
    [(None, 280), ({"max_soft_tokens": 70}, 70), ({"max_soft_tokens": 1120}, 1120)],
)
@pytest.mark.parametrize(
    "model_id",
    [
        GEMMA4_MODEL_ID,
        EMBEDDING_GEMMA2_MODEL_ID,
        GEMMA4_UNIFIED_MODEL_ID,
        DIFFUSION_GEMMA_MODEL_ID,
    ],
)
def test_dummy_image_reaches_max_soft_tokens(
    model_id: str,
    mm_processor_kwargs: dict[str, object] | None,
    max_soft_tokens: int,
):
    model_config = ModelConfig(
        model_id,
        mm_processor_kwargs=mm_processor_kwargs,
        limit_mm_per_prompt={"image": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(model_config)

    tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=model_config.max_model_len,
        mm_counts={"image": 1},
    )
    dummy = processor.get_dummy_mm_inputs({"image": 1})
    num_embeds = sum(p.get_num_embeds() for p in dummy["mm_placeholders"]["image"])

    assert tokens is not None
    assert num_embeds == max_soft_tokens
    assert num_embeds <= tokens["image"]


@pytest.mark.parametrize(
    "model_id", [GEMMA4_MODEL_ID, GEMMA4_UNIFIED_MODEL_ID, DIFFUSION_GEMMA_MODEL_ID]
)
def test_dummy_video_frames_reach_frame_budget(model_id: str):
    ctx = build_model_context(model_id, limit_mm_per_prompt={"video": 1})
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    dummy = processor.get_dummy_mm_inputs({"video": 1})
    num_embeds = sum(p.get_num_embeds() for p in dummy["mm_placeholders"]["video"])

    assert num_embeds == _VIDEO_MAX_FRAMES * _VIDEO_MAX_SOFT_TOKENS


@pytest.mark.parametrize("model_id", [GEMMA4_MODEL_ID, GEMMA4_UNIFIED_MODEL_ID])
def test_dummy_audio_reaches_audio_budget(model_id: str):
    ctx = build_model_context(model_id, limit_mm_per_prompt={"audio": 1})
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=ctx.model_config.max_model_len,
        mm_counts={"audio": 1},
    )
    dummy = processor.get_dummy_mm_inputs({"audio": 1})
    num_embeds = sum(p.get_num_embeds() for p in dummy["mm_placeholders"]["audio"])

    assert tokens is not None
    assert num_embeds == tokens["audio"]


@pytest.mark.parametrize(
    ("mm_processor_kwargs", "modality", "options", "expected_embeds"),
    [
        (None, "image", {"width": 224}, 280),
        (None, "image", {"height": 80}, 280),
        (None, "image", {"width": 1280, "height": 80}, 280),
        ({"max_soft_tokens": 1120}, "image", {"width": 32, "height": 560}, 1120),
        ({"max_soft_tokens": 1120}, "image", {"width": 28, "height": 40}, 1120),
        ({"do_resize": False}, "image", {"width": 500}, 280),
        (None, "video", {"num_frames": 2, "width": 32, "height": 560}, 140),
        (None, "video", {"num_frames": 2, "width": 8, "height": 8}, 132),
        ({"do_resize": False}, "video", {"num_frames": 2, "width": 200}, 140),
    ],
)
def test_dummy_reaches_budget_within_size_hints(
    mm_processor_kwargs: dict[str, object] | None,
    modality: str,
    options: dict[str, int],
    expected_embeds: int,
    caplog_vllm,
):
    model_config = ModelConfig(
        GEMMA4_MODEL_ID,
        mm_processor_kwargs=mm_processor_kwargs,
        limit_mm_per_prompt={modality: {"count": 1, **options}},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(model_config)

    items = processor.dummy_inputs.get_dummy_mm_data(
        model_config.max_model_len,
        {modality: 1},
        model_config.get_multimodal_config().limit_per_prompt,
    )[modality]
    assert isinstance(items, list)
    if modality == "image":
        assert isinstance(items[0], PILImage.Image)
        width, height = items[0].size
    else:
        assert isinstance(items[0], tuple)
        frames = items[0][0]
        assert isinstance(frames, np.ndarray)
        assert frames.shape[0] == options["num_frames"]
        height, width = frames.shape[1:3]
    dummy = processor.get_dummy_mm_inputs({modality: 1})
    num_embeds = sum(p.get_num_embeds() for p in dummy["mm_placeholders"][modality])

    assert width <= options.get("width", width)
    assert height <= options.get("height", height)
    assert num_embeds == expected_embeds
    assert "exceeds model's maximum" not in caplog_vllm.text


@pytest.mark.parametrize(
    ("modality", "expected_embeds"), [("image", 280), ("video", 2240)]
)
def test_unresized_dummy_without_hints(modality: str, expected_embeds: int):
    model_config = ModelConfig(
        GEMMA4_MODEL_ID,
        mm_processor_kwargs={"do_resize": False},
        limit_mm_per_prompt={modality: 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(model_config)

    dummy = processor.get_dummy_mm_inputs({modality: 1})
    num_embeds = sum(p.get_num_embeds() for p in dummy["mm_placeholders"][modality])

    assert num_embeds == expected_embeds


@pytest.mark.parametrize("modality", ["image", "video"])
def test_unresized_dummy_rejects_hint_below_one_cell(modality: str):
    model_config = ModelConfig(
        GEMMA4_MODEL_ID,
        mm_processor_kwargs={"do_resize": False},
        limit_mm_per_prompt={modality: {"count": 1, "width": 32}},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(model_config)

    with pytest.raises(ValueError, match="divisible by 48"):
        processor.get_dummy_mm_inputs({modality: 1})


@pytest.mark.parametrize(
    "options",
    [{"num_frames": 2, "width": 32, "height": 560}, {"num_frames": 2, "height": 96}],
)
def test_embedding_gemma2_dummy_video_respects_size_hints(options: dict[str, int]):
    model_config = ModelConfig(
        EMBEDDING_GEMMA2_MODEL_ID,
        limit_mm_per_prompt={"video": {"count": 1, **options}},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(model_config)

    videos = processor.dummy_inputs.get_dummy_mm_data(
        model_config.max_model_len,
        {"video": 1},
        model_config.get_multimodal_config().limit_per_prompt,
    )["video"]
    assert isinstance(videos, list) and isinstance(videos[0], tuple)
    frames = videos[0][0]
    assert isinstance(frames, np.ndarray)
    height, width = frames.shape[1:3]

    assert width <= options.get("width", width)
    assert height <= options.get("height", height)


@pytest.mark.parametrize("model_id", [GEMMA4_MODEL_ID])
def test_get_prompt_updates_respects_nested_max_soft_tokens(model_id: str):
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs={"images_kwargs": {"max_soft_tokens": 560}},
        limit_mm_per_prompt={"image": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    assert isinstance(processor.info, Gemma4ProcessingInfo)
    image = PILImage.new("RGB", (1000, 1000), color="white")
    image_size = image.size
    mm_items = processor.info.parse_mm_data({"image": image})

    prompt_update = processor._get_prompt_updates(mm_items, {}, {})[0]
    replacement = prompt_update.resolve(0).content.full
    expected = processor.info.get_image_repl(
        image_width=image_size[0],
        image_height=image_size[1],
        processor=processor.info.get_hf_processor(),
        max_soft_tokens=560,
    ).full

    assert replacement == expected


@pytest.mark.parametrize(
    ("model_id", "modality"),
    [
        (GEMMA4_MODEL_ID, "image"),
        (GEMMA4_MODEL_ID, "audio"),
        (GEMMA4_MODEL_ID, "video"),
        (DIFFUSION_GEMMA_MODEL_ID, "image"),
        (DIFFUSION_GEMMA_MODEL_ID, "video"),
    ],
)
def test_placeholder_str_is_replaced(model_id: str, modality: str):
    """With `--chat-template-content-format string`, the chat frontend writes
    `get_placeholder_str` into the prompt text, so the prompt replacement must
    find it there.
    """
    ctx = build_model_context(model_id, limit_mm_per_prompt={modality: 1})
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    model_cls = get_model_cls(ctx.model_config)
    assert supports_multimodal(model_cls)
    image = PILImage.new("RGB", (64, 64))
    mm_data = {
        "image": image,
        "audio": (np.zeros(16000, dtype=np.float32), 16000),
        "video": [
            (
                np.stack([np.asarray(image)] * 2),
                {"fps": 2.0, "frames_indices": [0, 1]},
            )
        ],
    }
    placeholder = model_cls.get_placeholder_str(modality, 1)

    processed = processor(
        f"{placeholder}\nDescribe this.",
        mm_items=processor.info.parse_mm_data({modality: mm_data[modality]}),
        hf_processor_mm_kwargs={},
    )

    assert len(processed["mm_placeholders"][modality]) == 1


@pytest.mark.parametrize("model_id", [GEMMA4_MODEL_ID])
@pytest.mark.parametrize(
    "image_kwargs",
    [{"rescale_factor": 1 / 127.5}, {"max_soft_tokens": 560}, {"do_resize": False}],
)
@pytest.mark.parametrize("video_uuid", [None, "same-video"])
def test_video_cache_is_independent_of_image_kwargs(
    model_id: str,
    image_kwargs: dict[str, object],
    video_uuid: str | None,
):
    """Request image overrides must not change video frames or make results
    depend on cache warmth.
    """
    request_kwargs = {"images_kwargs": image_kwargs}
    # A rescale_factor override only changes pixels when the processor
    # rescales, so test it with device-side normalization off.
    model_config_kwargs = (
        {"mm_device_do_normalize": False} if "rescale_factor" in image_kwargs else None
    )
    ctx = build_model_context(
        model_id,
        model_config_kwargs=model_config_kwargs,
        limit_mm_per_prompt={"image": 1, "video": 1},
        mm_processor_cache_gb=1,
    )
    cache = MultiModalProcessorOnlyCache(ctx.model_config)
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    hf_processor = processor.info.get_hf_processor()
    image = PILImage.new("RGB", (48, 48), color=(128, 128, 128))
    frames = np.stack([np.asarray(image)] * 2)
    metadata = {"fps": 2.0, "frames_indices": [0, 1]}
    mm_items = processor.info.parse_mm_data(
        {"image": image, "video": [(frames, metadata)]}
    )

    def process(mm_kwargs, cache):
        return processor(
            hf_processor.image_token + hf_processor.video_token,
            mm_items,
            mm_uuid_items={"video": [video_uuid]},
            hf_processor_mm_kwargs=mm_kwargs,
            cache=cache,
        )

    # Populate the video cache without image overrides, then change only
    # images_kwargs on the next request. Since images_kwargs are excluded from
    # the video hash, and must not affect the processed video, the cached result
    # must match a fresh recomputation.
    baseline = process({}, cache=cache)
    cached = process(request_kwargs, cache=cache)
    cache.clear_cache()
    fresh = process(request_kwargs, cache=cache)

    def pixels(result, modality, field):
        return result["mm_kwargs"][modality][0][field].data

    video_pixels = pixels(fresh, "video", "pixel_values_videos")
    assert torch.equal(pixels(cached, "video", "pixel_values_videos"), video_pixels)
    assert torch.equal(pixels(baseline, "video", "pixel_values_videos"), video_pixels)
    assert baseline["mm_hashes"]["video"] == fresh["mm_hashes"]["video"]
    assert not torch.equal(
        pixels(baseline, "image", "pixel_values"),
        pixels(fresh, "image", "pixel_values"),
    )


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("model_id", [GEMMA4_MODEL_ID, DIFFUSION_GEMMA_MODEL_ID])
def test_mm_device_do_normalize(model_id: str):
    device = current_platform.device_type
    ctx = build_model_context(model_id, limit_mm_per_prompt={"image": 2, "video": 1})
    assert ctx.model_config.multimodal_config.mm_device_do_normalize

    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    hf_processor = processor.info.get_hf_processor()
    rng = np.random.default_rng(0)
    images = [
        PILImage.fromarray(rng.integers(0, 256, (470, 310, 3), dtype=np.uint8)),
        PILImage.fromarray(rng.integers(0, 256, (320, 480, 3), dtype=np.uint8)),
    ]
    frames = rng.integers(0, 256, (2, 240, 320, 3), dtype=np.uint8)
    mm_items = processor.info.parse_mm_data(
        {"image": images, "video": [(frames, {"fps": 2.0, "frames_indices": [0, 1]})]}
    )
    prompt = hf_processor.image_token * len(images) + hf_processor.video_token

    def pixels(mm_device_do_normalize: bool) -> list[torch.Tensor]:
        ctx.model_config.multimodal_config.mm_device_do_normalize = (
            mm_device_do_normalize
        )
        data = processor(prompt, mm_items=mm_items)["mm_kwargs"].get_data()
        return [*data["pixel_values"], *data["pixel_values_videos"]]

    normalized = pixels(False)
    raw = pixels(True)

    input_norm = build_mm_input_norm(ctx.model_config).to(device)
    for raw_values, normalized_values in zip(raw, normalized, strict=True):
        assert raw_values.dtype == torch.uint8
        output = input_norm(raw_values.to(device), normalized_values.dtype)
        torch.testing.assert_close(output, normalized_values.to(device))


@pytest.mark.usefixtures("default_vllm_config")
def test_embed_patches_normalizes_channel_last_patches():
    """Gemma 4 patches are (patch, patch, channel); per-channel parameters must
    reach the right pixels even when they differ across channels."""
    mean, std = [0.1, 0.4, 0.7], [0.5, 0.25, 0.125]
    model = object.__new__(Gemma4ForConditionalGeneration)  # type: ignore[type-abstract]
    torch.nn.Module.__init__(model)
    model.vision_input_norm = FusedMMInputNorm(
        image_mean=mean, image_std=std, rescale_factor=1 / 255
    )
    model.config = SimpleNamespace(vision_config=SimpleNamespace(num_channels=3))
    model.vision_tower = SimpleNamespace(
        patch_embedder=SimpleNamespace(
            input_proj=lambda pixel_values: pixel_values,
            _position_embeddings=lambda *_: 0.0,
        ),
    )
    model.model_dtype = torch.float32

    pixel_values = torch.randint(0, 256, (2, 6, 16 * 16 * 3), dtype=torch.uint8)
    output = model._embed_patches(pixel_values, None, None)

    # `_embed_patches` also applies the embedder's [0, 1] -> [-1, 1] rescale.
    expected = (
        pixel_values.view(2, 6, -1, 3) / 255 - torch.tensor(mean)
    ) / torch.tensor(std)
    expected = 2 * (expected - 0.5)
    torch.testing.assert_close(output, expected.view(pixel_values.shape))


@pytest.mark.parametrize("model_id", [GEMMA4_MODEL_ID])
def test_limit_mm_per_prompt(
    image_assets: ImageTestAssets,
    model_id: str,
):
    """Test that limit_mm_per_prompt accurately restricts multiple images."""
    # We only allow 1 image
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs={},
        limit_mm_per_prompt={"image": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    # Provide 2 images in the prompt
    prompt = "<image><image>"
    # image_assets usually has multiple images
    images = [asset.pil_image for asset in image_assets][:2]
    if len(images) < 2:
        images = [images[0], images[0]]

    mm_data = {"image": images}

    # Expect ValueError when exceeding limit
    with pytest.raises(VLLMValidationError, match="At most 1 image"):
        processor(
            prompt,
            mm_items=processor.info.parse_mm_data(mm_data),
            hf_processor_mm_kwargs={},
        )


@pytest.mark.parametrize(
    ("architectures", "error"),
    [
        (None, "Gemma4ForCausalLM"),
        (["Gemma4ForCausalLM"], None),
    ],
)
def test_checkpoint_without_vision_config(architectures, error):
    """A text-only checkpoint (`vision_config: null`) fails at config time with
    a pointer to the text-only architecture, and loads once overridden to it."""
    hf_overrides = {"vision_config": None}
    if architectures is not None:
        hf_overrides["architectures"] = architectures

    if error is not None:
        with pytest.raises(ValueError, match=error):
            ModelConfig(GEMMA4_MODEL_ID, hf_overrides=hf_overrides)
    else:
        model_config = ModelConfig(GEMMA4_MODEL_ID, hf_overrides=hf_overrides)
        assert model_config.architecture == "Gemma4ForCausalLM"


# Regression guard for PR #43169 follow-up: the batched Gemma4 vision encoder
# admitted ``chunk ~= 53`` on a 22 GiB L4 with a 26B AWQ model loaded,
# allocating 2.43 GiB int64 inside
# ``F.one_hot(num_classes=position_embedding_size)`` and OOMing because only
# 2.41 GiB was actually free.  The fix sizes ``chunk`` from currently-free GPU
# memory and counts the ``F.one_hot`` transient as the dominant cost.

_encoder_chunk = Gemma4ForConditionalGeneration._encoder_chunk

# Gemma4 vision config default (HF: configuration_gemma4.py).
_POSITION_EMBEDDING_SIZE = 10240
# Video frame: max_soft_tokens=70, pooling_kernel_size=2 -> 70 * 4 patches.
_VIDEO_PATCHES_PER_FRAME = 280


def test_encoder_chunk_tight_budget_fits_in_free():
    free = 3 * GiB_bytes  # L4 22 GiB after 26B AWQ load.
    total = 22 * GiB_bytes
    chunk = _encoder_chunk(
        _VIDEO_PATCHES_PER_FRAME, free, total, _POSITION_EMBEDDING_SIZE
    )
    one_hot_bytes = chunk * _VIDEO_PATCHES_PER_FRAME * 2 * _POSITION_EMBEDDING_SIZE * 8
    assert one_hot_bytes <= free // 2


def test_encoder_chunk_roomy_gpu_keeps_batching():
    chunk = _encoder_chunk(
        _VIDEO_PATCHES_PER_FRAME,
        60 * GiB_bytes,
        80 * GiB_bytes,
        _POSITION_EMBEDDING_SIZE,
    )
    assert chunk > 8


def test_encoder_chunk_zero_patches_is_safe():
    assert (
        _encoder_chunk(0, 60 * GiB_bytes, 80 * GiB_bytes, _POSITION_EMBEDDING_SIZE) == 1
    )


def test_encoder_chunk_zero_position_embedding_size_is_safe():
    # Degenerate config: must not raise ZeroDivisionError.
    assert (
        _encoder_chunk(_VIDEO_PATCHES_PER_FRAME, 60 * GiB_bytes, 80 * GiB_bytes, 0) == 1
    )


def test_encoder_chunk_no_free_memory_falls_back_to_one():
    assert (
        _encoder_chunk(
            _VIDEO_PATCHES_PER_FRAME, 0, 22 * GiB_bytes, _POSITION_EMBEDDING_SIZE
        )
        == 1
    )


def _gemma4_for_encoder_cudagraph() -> Gemma4ForConditionalGeneration:
    model = object.__new__(Gemma4ForConditionalGeneration)  # type: ignore[type-abstract]
    vision_config = SimpleNamespace(
        patch_size=16, pooling_kernel_size=3, default_output_length=280
    )
    model.vision_tower = SimpleNamespace(config=vision_config)
    model.vision_input_norm = SimpleNamespace(input_dtype=None)
    model.config = SimpleNamespace(vision_config=vision_config)
    return model


@pytest.mark.parametrize(
    ("token_budget", "row_tokens"), [(4096, 70), (4096, 280), (70, 280)]
)
def test_encoder_cudagraph_capture_rows_fit_token_budget(
    token_budget: int, row_tokens: int
):
    # Regression for #61045: rows were max_frames_per_batch (58 * 32) at
    # 280 tokens each, so the 4096-token buffer alone was 6.69 GiB.
    model = _gemma4_for_encoder_cudagraph()
    inputs = model.prepare_encoder_cudagraph_capture_inputs(
        token_budget=token_budget,
        max_batch_size=58,
        max_frames_per_batch=58 * 32,
        device="meta",
        dtype=torch.bfloat16,
        axis_keys=(row_tokens,),
    )

    num_rows, row_patches, _ = inputs.values["pixel_values"].shape
    assert row_patches == row_tokens * 9
    assert num_rows == max(1, token_budget // row_tokens)


def test_encoder_cudagraph_mixed_width_images_pack_by_padded_width():
    model = _gemma4_for_encoder_cudagraph()
    mm_kwargs = {
        "pixel_values": [torch.zeros(2520, 768), torch.zeros(630, 768)],
        "pixel_position_ids": [
            torch.zeros(2520, 2, dtype=torch.long),
            torch.zeros(630, 2, dtype=torch.long),
        ],
    }

    specs = model.get_encoder_cudagraph_item_specs(mm_kwargs)
    assert [spec.output_tokens for spec in specs] == [280, 70]
    assert [spec.get_path_output_tokens("default") for spec in specs] == [280, 280]

    selected = model.select_encoder_cudagraph_items(mm_kwargs, [1])
    assert selected[ENCODER_CUDAGRAPH_AXIS_KEYS_KWARG] == (70,)
    selected = model.select_encoder_cudagraph_items(mm_kwargs, [0, 1])
    assert selected[ENCODER_CUDAGRAPH_AXIS_KEYS_KWARG] == (280,)


@pytest.mark.parametrize(
    "mm_processor_kwargs",
    [{"max_soft_tokens": 560}, {"images_kwargs": {"max_soft_tokens": 560}}],
)
def test_encoder_cudagraph_config_respects_max_soft_tokens(mm_processor_kwargs):
    model = _gemma4_for_encoder_cudagraph()
    model.config.text_config = SimpleNamespace(hidden_size=8)
    model.multimodal_config = SimpleNamespace(mm_processor_kwargs=mm_processor_kwargs)

    config = model.get_encoder_cudagraph_config()
    assert config.capture_axes == ((70, 140, 280, 560),)


_no_direct_reload_on_cpu = pytest.mark.skipif(
    current_platform.is_cpu(),
    reason="oneDNN linear layers replace their weight parameter after "
    "loading, which direct reload refuses",
)


@pytest.mark.parametrize(
    ("reload_mode", "image_limit", "offload"),
    [
        pytest.param("direct", 1, False, marks=_no_direct_reload_on_cpu),
        pytest.param("direct", 0, False, marks=_no_direct_reload_on_cpu),
        ("layerwise", 1, False),
        ("layerwise", 0, False),
        # Direct reload does not support offloaded weights.
        pytest.param(
            "layerwise",
            1,
            True,
            marks=pytest.mark.skipif(
                current_platform.is_cpu(), reason="CPU weights are not offloaded"
            ),
        ),
    ],
)
def test_gemma3n_embeds_hard_tokens_with_their_embedder(
    dist_init, monkeypatch, reload_mode, image_limit, offload
):
    """Tokens in the vision and audio vocabularies, such as <end_of_image>, are
    embedded by embed_vision / embed_audio as in Transformers; other tokens
    keep their text embedding. The embeddings follow a weight update, in place
    because captured CUDA graphs keep their address. With an image limit of 0,
    embed_vision is not loaded and builds no embeddings. Without UVA, offloaded
    weights stay on the CPU while the embedders run on the device."""
    monkeypatch.setenv("VLLM_RELOAD_MODE", reload_mode)
    if offload:
        monkeypatch.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", "1")
        offload_config = OffloadConfig(uva=UVAOffloadConfig(cpu_offload_gb=1))
        monkeypatch.setattr(
            "vllm.model_executor.offloader.base._instance",
            create_offloader(offload_config),
        )
    device = torch.device(current_platform.device_type)
    config = Gemma3nConfig()
    hidden_size = config.text_config.hidden_size
    mm_configs = {
        "embed_vision": config.vision_config,
        "embed_audio": config.audio_config,
    }
    # The last text token, then the first and last token of each modality.
    input_ids = [config.vision_config.vocab_offset - 1]
    for mm_config in mm_configs.values():
        first = mm_config.vocab_offset
        input_ids += [first, first + mm_config.vocab_size - 1]

    def random_checkpoint() -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Random embedder weights and the embeddings Transformers gives them."""
        weights = {}
        expected = [torch.zeros(1, hidden_size)]
        for i, (name, mm_config) in enumerate(mm_configs.items()):
            embedder = hf_gemma3n.Gemma3nMultimodalEmbedder(
                mm_config, config.text_config
            )
            for param in embedder.parameters():
                torch.nn.init.normal_(param)
            for key, value in embedder.state_dict().items():
                weights[f"model.{name}.{key}"] = value
            hard_ids = torch.tensor(input_ids[1 + 2 * i : 3 + 2 * i])
            with torch.no_grad():
                expected.append(embedder(input_ids=hard_ids))
        return weights, torch.cat(expected)

    def check_embeddings(expected: torch.Tensor) -> None:
        assert hasattr(model.embed_vision, "hard_embeds") == (image_limit > 0)
        if image_limit == 0:
            expected[1:3] = 0  # the vision tokens keep their text embedding
        output = model._embed_text_input_ids(
            torch.tensor(input_ids, device=device),
            lambda ids: torch.zeros(len(ids), hidden_size, device=device),
            is_multimodal=None,
        )
        torch.testing.assert_close(output.cpu(), expected, rtol=1e-4, atol=1e-4)

    limits = MultiModalConfig(limit_per_prompt={"image": image_limit})
    model_config = SimpleNamespace(
        quantization=None,
        word_embeddings_untied_by_checkpoint=False,
        get_multimodal_config=lambda: limits,
    )
    vllm_config = SimpleNamespace(model_config=model_config)
    model = object.__new__(Gemma3nForConditionalGeneration)
    torch.nn.Module.__init__(model)
    with device:
        for modality, (name, mm_config) in zip(("image", "audio"), mm_configs.items()):
            with model._mark_tower_model(vllm_config, modality):
                embedder = Gemma3nMultimodalEmbedder(mm_config, config.text_config)
                setattr(model, name, embedder)
        record_metadata_for_reloading(model)  # as the loader does at cold start

    weights, expected = random_checkpoint()
    model.load_weights(weights.items())
    process_weights_after_loading(model, model_config, device)
    check_embeddings(expected)
    if offload:
        assert model.embed_audio.embedding.weight.device.type == "cpu"

    held = model.embed_audio.hard_embeds
    weights, expected = random_checkpoint()
    reload_weights_from_iterator(
        get_current_vllm_config(),
        model,
        weights.items(),
        is_checkpoint_format=True,
        model_config=model_config,
    )
    check_embeddings(expected)
    assert model.embed_audio.hard_embeds is held


@pytest.mark.parametrize(
    "model_cls", [Gemma4ForConditionalGeneration, Gemma3nForConditionalGeneration]
)
def test_ple_cache_follows_inputs_device(model_cls):
    """A model built on meta (or moved after init) gets one zeroed cache on the
    inputs' device, which later steps reuse."""
    model = object.__new__(model_cls)
    torch.nn.Module.__init__(model)
    model.per_layer_embeddings = torch.zeros(8, 2, 4, device="meta")
    seen = []

    def backbone(*args, per_layer_inputs, **kwargs):
        seen.append(per_layer_inputs)

    model.language_model = SimpleNamespace(model=backbone)
    inputs_embeds = torch.zeros(3, 1)
    model(None, None, inputs_embeds=inputs_embeds)
    first = seen[0]
    assert first.device.type == "cpu"
    assert first.shape == (3, 2, 4)
    assert not first.any()

    model.per_layer_embeddings[:3] = 1.0
    model(None, None, inputs_embeds=inputs_embeds)
    assert seen[1].data_ptr() == first.data_ptr()
    assert bool((seen[1] == 1).all())


@pytest.mark.parametrize("model_id", [GEMMA4_MODEL_ID, "google/gemma-4-12B-it"])
@pytest.mark.parametrize(
    "size,kwargs,expected",
    [
        ((528, 1104), {"do_resize": False}, 253),
        ((17, 4760), {}, 280),
        (
            (960, 960),
            {"images_kwargs": {"do_resize": False, "max_soft_tokens": 560}},
            400,
        ),
    ],
)
def test_image_placeholder_count(model_id, size, kwargs, expected):
    ctx = build_model_context(model_id, limit_mm_per_prompt={"image": 1})
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    result = processor(
        processor.info.get_hf_processor().image_token,
        mm_items=processor.info.parse_mm_data({"image": PILImage.new("RGB", size)}),
        hf_processor_mm_kwargs=kwargs,
    )
    assert result["mm_placeholders"]["image"][0].get_num_embeds() == expected


@pytest.mark.parametrize(
    "size,error",
    [
        ((47, 48), "divisible by 48"),
        ((48, 13488), "max_soft_tokens=280"),
    ],
)
def test_invalid_unresized_image(size, error):
    ctx = build_model_context(GEMMA4_MODEL_ID, limit_mm_per_prompt={"image": 1})
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    with pytest.raises(ValueError, match=error):
        processor(
            processor.info.get_hf_processor().image_token,
            mm_items=processor.info.parse_mm_data({"image": PILImage.new("RGB", size)}),
            hf_processor_mm_kwargs={"do_resize": False},
        )


@pytest.mark.parametrize("width,valid", [(480, True), (528, False)])
def test_unresized_video_frame_budget(width, valid):
    ctx = build_model_context(GEMMA4_MODEL_ID, limit_mm_per_prompt={"video": 1})
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    frames = np.zeros((2, 336, width, 3), dtype=np.uint8)
    items = processor.info.parse_mm_data(
        {"video": [(frames, {"fps": 2.0, "frames_indices": [0, 1]})]}
    )

    def process():
        return processor(
            processor.info.get_hf_processor().video_token,
            mm_items=items,
            hf_processor_mm_kwargs={"do_resize": False, "max_soft_tokens": 1120},
        )

    if valid:
        assert process()["mm_placeholders"]["video"][0].get_num_embeds() == 140
    else:
        with pytest.raises(ValueError, match="fixed video frame limit: 70"):
            process()
