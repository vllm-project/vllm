# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for GLM-5.4 (`glm_loop`) Python frontend multimodal support."""

import base64
import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import Glm5NextProcessor, PreTrainedTokenizerFast
from transformers.models.glm5_next.image_processing_glm5_next import (
    Glm5NextImageProcessor,
)
from transformers.models.glm5_next.video_processing_glm5_next import (
    Glm5NextVideoProcessor,
)

from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.distributed.ec_transfer.ec_connector.utils import (
    PlaceholderMetadataResolver,
    collect_ec_item_metadata,
)
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.entrypoints.launchers.frontend_selection import resolve_frontend
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.models.glm_loop.common.multimodal import (
    GlmLoopForConditionalGeneration,
    GlmLoopMultiModalProcessor,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.renderers.chat_utils.item_tracker import _get_embeds_data
from vllm.renderers.params import ChatParams
from vllm.renderers.registry import renderer_from_config
from vllm.transformers_utils.configs.glm_loop import (
    GlmLoopConfig,
    GlmLoopTextConfig,
    GlmLoopVisionConfig,
)
from vllm.utils.argparse_utils import FlexibleArgumentParser

pytestmark = pytest.mark.cpu_test

_CHAT_TEMPLATE_PATH = (
    Path(__file__).resolve().parents[4]
    / "rust/src/chat/src/renderer/glm5_next/fixtures/glm_5_3_flash.jinja"
)


def _build_synthetic_glm_loop_dir(tmp_path: Path) -> Path:
    """Create a self-contained synthetic GLM-5.4 checkpoint directory on disk."""
    special_tokens = [
        "[PAD]",
        "[gMASK]",
        "<sop>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|observation|>",
        "<think>",
        "</think>",
        "<|begin_of_image|>",
        "<|end_of_image|>",
        "<|begin_of_video|>",
        "<|end_of_video|>",
        "<|image|>",
        "<|video|>",
    ]
    plain_tokens = [
        "Reasoning",
        "Effort:",
        "Max",
        "High",
        "Low",
        "seconds",
        "Describe",
        "this",
        "image",
        "video",
        "and",
        *[f"{i}.0" for i in range(64)],
    ]
    vocab = {tok: idx for idx, tok in enumerate([*special_tokens, *plain_tokens])}
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[PAD]"))
    tok_backend.pre_tokenizer = Whitespace()
    chat_template = _CHAT_TEMPLATE_PATH.read_text(encoding="utf-8")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        pad_token="[PAD]",
        additional_special_tokens=special_tokens[1:],
        chat_template=chat_template,
    )

    image_processor = Glm5NextImageProcessor(
        min_image_tokens=4,
        max_image_tokens=100,
    )
    video_processor = Glm5NextVideoProcessor(
        min_image_tokens=4,
        max_image_tokens=200,
        max_frames=64,
    )
    processor = Glm5NextProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=video_processor,
        chat_template=chat_template,
    )
    processor.save_pretrained(tmp_path)

    text_config = GlmLoopTextConfig(
        vocab_size=len(vocab),
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        kv_lora_rank=32,
        q_lora_rank=64,
        qk_nope_head_dim=16,
        qk_rope_head_dim=64,
        v_head_dim=32,
        index_n_heads=4,
        index_head_dim=32,
        first_k_dense_replace=1,
        mlp_layer_types=["dense"] + ["sparse"] * 5,
        indexer_types=["full"] * 6,
        loop_prelude_layers=2,
        loop_layers=2,
        loop_cycles=2,
        loop_coda_layers=2,
        loop_swa_window=16,
        max_position_embeddings=4096,
    )
    vision_config = GlmLoopVisionConfig(
        depth=2,
        hidden_size=64,
        num_heads=4,
        out_hidden_size=128,
        intermediate_size=128,
        projection_intermediate_size=128,
    )
    config = GlmLoopConfig(
        text_config=text_config,
        vision_config=vision_config,
        architectures=["GlmLoopForConditionalGeneration"],
        image_token_id=vocab["<|image|>"],
        video_token_id=vocab["<|video|>"],
        image_start_token_id=vocab["<|begin_of_image|>"],
        image_end_token_id=vocab["<|end_of_image|>"],
        video_start_token_id=vocab["<|begin_of_video|>"],
        video_end_token_id=vocab["<|end_of_video|>"],
    )
    config.save_pretrained(tmp_path)
    return tmp_path


@pytest.fixture(scope="module")
def glm_loop_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _build_synthetic_glm_loop_dir(tmp_path_factory.mktemp("glm_loop_mm"))


def _make_model_config(
    model_dir: Path,
    *,
    max_model_len: int = 1024,
    limit_mm_per_prompt: dict[str, int] | None = None,
    mm_processor_kwargs: dict[str, object] | None = None,
    mm_device_do_normalize: bool | None = None,
    language_model_only: bool = False,
    enable_mm_embeds: bool = False,
) -> ModelConfig:
    return ModelConfig(
        model=str(model_dir),
        dtype="float32",
        max_model_len=max_model_len,
        limit_mm_per_prompt=limit_mm_per_prompt or {},
        mm_processor_kwargs=mm_processor_kwargs,
        mm_device_do_normalize=mm_device_do_normalize,
        language_model_only=language_model_only,
        enable_mm_embeds=enable_mm_embeds,
    )


def _image_to_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _video_to_data_url(
    tmp_path: Path, *, num_frames: int = 8, fps: float = 4.0, size: int = 56
) -> str:
    video_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (size, size),
    )
    assert writer.isOpened()
    for i in range(num_frames):
        frame = np.full((size, size, 3), (i * 25) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    encoded = base64.b64encode(video_path.read_bytes()).decode("ascii")
    return f"data:video/mp4;base64,{encoded}"


def test_python_frontend_does_not_require_rust(monkeypatch, glm_loop_model_dir):
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    model_config = _make_model_config(glm_loop_model_dir)

    assert not MULTIMODAL_REGISTRY.requires_rust_frontend(model_config)
    assert model_config.supports_multimodal_inputs
    processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    assert isinstance(processor, GlmLoopMultiModalProcessor)

    # Under auto, serve chooses the Python frontend for multimodal serving.
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "auto")
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["--model", str(glm_loop_model_dir), "--dtype", "float32"]
    )
    decision = resolve_frontend(args)
    assert decision.frontend == "python"
    assert decision.mode == "auto"
    assert decision.reason == "multimodal"


def test_language_model_only_and_zero_limits_disable_mm(
    monkeypatch, glm_loop_model_dir
):
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    lm_only = _make_model_config(glm_loop_model_dir, language_model_only=True)
    zero_limits = _make_model_config(
        glm_loop_model_dir, limit_mm_per_prompt={"image": 0, "video": 0}
    )

    assert not lm_only.supports_multimodal_inputs
    assert not zero_limits.supports_multimodal_inputs


def test_process_single_and_multiple_images(monkeypatch, glm_loop_model_dir):
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    model_config = _make_model_config(
        glm_loop_model_dir,
        limit_mm_per_prompt={"image": 2, "video": 0},
        mm_device_do_normalize=False,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    hf_config = model_config.hf_config
    vision_config = hf_config.vision_config
    merge_length = vision_config.spatial_merge_size**2
    patch_dim = (
        vision_config.in_channels
        * vision_config.temporal_patch_size
        * vision_config.patch_size**2
    )

    images = [
        Image.new("RGB", (56, 84), color=(17, 89, 231)),
        Image.new("RGB", (112, 56), color=(201, 13, 127)),
    ]
    prompt = "Describe " + "<|begin_of_image|><|image|><|end_of_image|>" * 2
    out = processor(
        prompt,
        mm_items=processor.info.parse_mm_data({"image": images}),
        hf_processor_mm_kwargs={},
    )

    items = out["mm_kwargs"]["image"]
    placeholders = out["mm_placeholders"]["image"]
    assert len(items) == 2
    assert len(placeholders) == 2
    for item, placeholder in zip(items, placeholders):
        assert item is not None
        data = item.get_data()
        grid = data["image_grid_thw"]
        pixels = data["pixel_values"]
        assert isinstance(grid, torch.Tensor)
        assert isinstance(pixels, torch.Tensor)
        num_patches = int(grid.prod())
        assert pixels.shape == (num_patches, patch_dim)
        assert pixels.dtype == torch.float32
        expected_tokens = num_patches // merge_length
        assert placeholder.length == expected_tokens
        span = out["prompt_token_ids"][
            placeholder.offset : placeholder.offset + placeholder.length
        ]
        assert span == [hf_config.image_token_id] * expected_tokens
        assert (
            out["prompt_token_ids"][placeholder.offset - 1]
            == hf_config.image_start_token_id
        )
        assert (
            out["prompt_token_ids"][placeholder.offset + placeholder.length]
            == hf_config.image_end_token_id
        )


def test_process_video_sampled_and_presampled_timestamps(
    monkeypatch, glm_loop_model_dir
):
    """Sampled and pre-sampled video timestamps match `video_grid_thw[0]`."""
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    model_config = _make_model_config(
        glm_loop_model_dir,
        limit_mm_per_prompt={"image": 0, "video": 1},
        mm_device_do_normalize=False,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    hf_config = model_config.hf_config
    merge_length = hf_config.vision_config.spatial_merge_size**2

    # 32 frames at 8 fps (4 s): Glm5NextVideoProcessor samples 8 frames (grid_t=4),
    # whereas GLM-4.6V's dynamic sampler would emit 12 timestamps.
    rng = np.random.RandomState(0)
    frames = rng.randint(0, 255, size=(32, 56, 56, 3), dtype=np.uint8)
    metadata = {
        "total_num_frames": 32,
        "fps": 8.0,
        "duration": 4.0,
        "frames_indices": list(range(32)),
        "do_sample_frames": True,
    }
    prompt = "<|begin_of_video|><|video|><|end_of_video|>"
    out = processor(
        prompt,
        mm_items=processor.info.parse_mm_data({"video": (frames, metadata)}),
        hf_processor_mm_kwargs={},
    )
    video_item = out["mm_kwargs"]["video"][0]
    assert video_item is not None
    data = video_item.get_data()
    grid = data["video_grid_thw"]
    timestamps = data["timestamps"]
    grid_t, grid_h, grid_w = grid.tolist()
    assert grid_t == 4
    assert len(timestamps) == grid_t

    placeholder = out["mm_placeholders"]["video"][0]
    embed_ranges = placeholder.extract_embeds_range()
    assert len(embed_ranges) == grid_t
    tokens_per_frame = (grid_h * grid_w) // merge_length
    for start, end in embed_ranges:
        assert end - start + 1 == tokens_per_frame
        assert (
            out["prompt_token_ids"][start : end + 1]
            == [hf_config.image_token_id] * tokens_per_frame
        )

    # Pre-sampled clip with duplicate indices must keep exact grid_t timestamps.
    presampled_frames = rng.randint(0, 255, size=(4, 56, 56, 3), dtype=np.uint8)
    presampled_meta = {
        "total_num_frames": 4,
        "fps": 2.0,
        "duration": 2.0,
        "frames_indices": [0, 0, 1, 1],
        "do_sample_frames": False,
    }
    out_pre = processor(
        prompt,
        mm_items=processor.info.parse_mm_data(
            {"video": (presampled_frames, presampled_meta)}
        ),
        hf_processor_mm_kwargs={},
    )
    pre_data = out_pre["mm_kwargs"]["video"][0].get_data()
    assert int(pre_data["video_grid_thw"][0]) == 2
    assert pre_data["timestamps"] == [0, 0]

    # A clip shorter than one sampling interval is rejected clearly.
    with pytest.raises(ValueError, match="selected no frames"):
        processor.info._get_video_second_idx_glm46v(
            {
                "total_num_frames": 2,
                "fps": 8.0,
                "duration": 0.25,
                "do_sample_frames": True,
            },
            2,
        )


def test_combined_image_video_and_mrope_positions(monkeypatch, glm_loop_model_dir):
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    model_config = _make_model_config(
        glm_loop_model_dir,
        limit_mm_per_prompt={"image": 1, "video": 1},
        mm_device_do_normalize=False,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    img = Image.new("RGB", (56, 56), color=(10, 20, 30))
    vid = np.zeros((4, 56, 56, 3), dtype=np.uint8)
    vid_meta = {
        "total_num_frames": 4,
        "fps": 2.0,
        "duration": 2.0,
        "frames_indices": [0, 1, 2, 3],
        "do_sample_frames": False,
    }
    prompt = (
        "Describe <|begin_of_image|><|image|><|end_of_image|> and "
        "<|begin_of_video|><|video|><|end_of_video|>"
    )
    out = processor(
        prompt,
        mm_items=processor.info.parse_mm_data({"image": img, "video": (vid, vid_meta)}),
        hf_processor_mm_kwargs={},
    )
    mm_features = [
        MultiModalFeatureSpec(
            data=item,
            modality=modality,
            identifier=f"{modality}-{idx}",
            mm_position=pos,
        )
        for modality in ("image", "video")
        for idx, (item, pos) in enumerate(
            zip(out["mm_kwargs"][modality], out["mm_placeholders"][modality])
        )
    ]

    model = GlmLoopForConditionalGeneration.__new__(GlmLoopForConditionalGeneration)
    model.config = model_config.hf_config
    positions, delta = model.get_mrope_input_positions(
        out["prompt_token_ids"], mm_features
    )
    assert positions.shape == (3, len(out["prompt_token_ids"]))
    assert isinstance(delta, int)


@pytest.mark.parametrize(
    "mm_processor_kwargs,expected_image_cap,expected_video_cap",
    [
        ({"max_pixels": 1568 * 16}, 16, 16),
        (
            {
                "images_kwargs": {"max_pixels": 1568 * 12, "max_image_tokens": 100},
                "videos_kwargs": {"max_pixels": 1568 * 24, "max_image_tokens": 200},
            },
            12,
            24,
        ),
        (
            {
                "max_pixels": 1568 * 16,
                "videos_kwargs": {"max_pixels": 1568 * 32},
            },
            16,
            32,
        ),
    ],
)
def test_max_pixels_override_translates_to_token_budget(
    monkeypatch,
    glm_loop_model_dir,
    mm_processor_kwargs,
    expected_image_cap,
    expected_video_cap,
):
    """`max_pixels` overrides constrain `Glm5NextProcessor` consistently with budget."""
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    model_config = _make_model_config(
        glm_loop_model_dir,
        limit_mm_per_prompt={"image": 1, "video": 1},
        mm_processor_kwargs=mm_processor_kwargs,
        mm_device_do_normalize=False,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    merge_length = model_config.hf_config.vision_config.spatial_merge_size**2

    big_img = Image.new("RGB", (448, 448), color=(50, 100, 150))
    big_vid = np.zeros((4, 448, 448, 3), dtype=np.uint8)
    vid_meta = {
        "total_num_frames": 4,
        "fps": 2.0,
        "duration": 2.0,
        "frames_indices": [0, 1, 2, 3],
        "do_sample_frames": False,
    }
    out = processor(
        "<|begin_of_image|><|image|><|end_of_image|>"
        "<|begin_of_video|><|video|><|end_of_video|>",
        mm_items=processor.info.parse_mm_data(
            {"image": big_img, "video": (big_vid, vid_meta)}
        ),
        hf_processor_mm_kwargs={},
    )
    img_tokens = (
        int(out["mm_kwargs"]["image"][0].get_data()["image_grid_thw"].prod())
        // merge_length
    )
    vid_tokens = (
        int(out["mm_kwargs"]["video"][0].get_data()["video_grid_thw"].prod())
        // merge_length
    )
    assert img_tokens <= expected_image_cap
    assert vid_tokens <= expected_video_cap
    assert processor.info.get_max_image_tokens() == expected_image_cap


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("modality", ["image", "video"])
def test_mm_device_do_normalize_matches_cpu_norm(
    monkeypatch, glm_loop_model_dir, modality
):
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    model_config = _make_model_config(
        glm_loop_model_dir,
        limit_mm_per_prompt={modality: 1},
    )
    assert model_config.multimodal_config.mm_device_do_normalize is True

    if modality == "image":
        prompt = "<|begin_of_image|><|image|><|end_of_image|>"
        mm_data = {"image": Image.new("RGB", (84, 56), color=(17, 89, 231))}
        pixel_key = "pixel_values"
    else:
        rng = np.random.RandomState(42)
        frames = rng.randint(0, 255, size=(4, 56, 84, 3), dtype=np.uint8)
        prompt = "<|begin_of_video|><|video|><|end_of_video|>"
        mm_data = {
            "video": (
                frames,
                {
                    "total_num_frames": 4,
                    "fps": 2.0,
                    "duration": 2.0,
                    "frames_indices": [0, 1, 2, 3],
                    "do_sample_frames": False,
                },
            )
        }
        pixel_key = "pixel_values_videos"

    raw_processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    raw_out = raw_processor(
        prompt,
        mm_items=raw_processor.info.parse_mm_data(mm_data),
        hf_processor_mm_kwargs={},
    )
    raw_pixels = raw_out["mm_kwargs"][modality][0].get_data()[pixel_key]
    assert raw_pixels.dtype == torch.uint8

    cpu_config = _make_model_config(
        glm_loop_model_dir,
        limit_mm_per_prompt={modality: 1},
        mm_device_do_normalize=False,
    )
    cpu_processor = MULTIMODAL_REGISTRY.create_processor(cpu_config)
    cpu_out = cpu_processor(
        prompt,
        mm_items=cpu_processor.info.parse_mm_data(mm_data),
        hf_processor_mm_kwargs={},
    )
    cpu_pixels = cpu_out["mm_kwargs"][modality][0].get_data()[pixel_key]
    assert cpu_pixels.dtype == torch.float32

    input_norm = build_mm_input_norm(model_config)
    normalized = input_norm.forward_native(raw_pixels, cpu_pixels.dtype)
    torch.testing.assert_close(normalized, cpu_pixels, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("modality", ["image", "video"])
def test_ec_metadata_and_embeds_roundtrip(monkeypatch, glm_loop_model_dir, modality):
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    model_config = _make_model_config(
        glm_loop_model_dir,
        limit_mm_per_prompt={modality: 1},
        mm_device_do_normalize=False,
        enable_mm_embeds=True,
    )
    model_config.multimodal_config.allow_missing_mm_embeddings = True
    processor = MULTIMODAL_REGISTRY.create_processor(model_config)

    if modality == "image":
        mm_data = {"image": Image.new("RGB", (56, 56), color=(12, 34, 56))}
        grid_key = "image_grid_thw"
    else:
        frames = np.zeros((4, 56, 56, 3), dtype=np.uint8)
        mm_data = {
            "video": (
                frames,
                {
                    "total_num_frames": 4,
                    "fps": 2.0,
                    "duration": 2.0,
                    "frames_indices": [0, 1, 2, 3],
                    "do_sample_frames": False,
                },
            )
        }
        grid_key = "video_grid_thw"

    prompt = processor.dummy_inputs.get_dummy_text({modality: 1})
    raw = processor(
        prompt,
        mm_items=processor.info.parse_mm_data(mm_data),
        hf_processor_mm_kwargs={},
    )
    features = [
        MultiModalFeatureSpec(
            data=item,
            modality=modality,
            identifier=str(idx),
            mm_position=pos,
        )
        for idx, (item, pos) in enumerate(
            zip(raw["mm_kwargs"][modality], raw["mm_placeholders"][modality])
        )
    ]
    published = collect_ec_item_metadata(
        features, PlaceholderMetadataResolver(model_config)
    )
    metadata = json.loads(
        json.dumps([entry["metadata"] for entry in published.values()])
    )
    assert len(metadata) == 1
    assert grid_key in metadata[0]
    if modality == "video":
        assert metadata[0]["timestamps"]

    mm_data_remote = _get_embeds_data(modality, metadata, processor)
    remote = processor(
        prompt,
        mm_items=processor.info.parse_mm_data({modality: mm_data_remote}),
        hf_processor_mm_kwargs={},
    )
    assert remote["prompt_token_ids"] == raw["prompt_token_ids"]
    assert remote["mm_placeholders"] == raw["mm_placeholders"]


def _make_vllm_config(
    model_config: ModelConfig,
    *,
    scheduler_config: SchedulerConfig | None = None,
    cache_config: CacheConfig | None = None,
) -> VllmConfig:
    """Attach `model_config` to a real `VllmConfig` for CPU-only frontend tests.

    `GlmLoopForCausalLMConfig.verify_and_update_config` guards model execution
    to CUDA devices, which is unrelated to frontend processing/budget tests.
    """
    kwargs: dict[str, object] = {}
    if scheduler_config is not None:
        kwargs["scheduler_config"] = scheduler_config
    if cache_config is not None:
        kwargs["cache_config"] = cache_config
    vllm_config = VllmConfig(**kwargs)
    vllm_config.model_config = model_config
    return vllm_config


@pytest.mark.parametrize("use_rust_frontend", ["0", "1"])
@pytest.mark.parametrize("modality", ["image", "video"])
def test_encoder_budget_profiles_dummies_both_frontends(
    monkeypatch, glm_loop_model_dir, use_rust_frontend, modality
):
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", use_rust_frontend)
    model_config = _make_model_config(
        glm_loop_model_dir,
        max_model_len=1024,
        limit_mm_per_prompt={modality: 1},
    )
    if use_rust_frontend == "1":
        assert model_config.multimodal_config.mm_device_do_normalize is False
    scheduler_config = SchedulerConfig(
        max_model_len=1024,
        max_num_batched_tokens=512,
        enable_chunked_prefill=True,
        is_encoder_decoder=False,
    )
    budget = MultiModalBudget(
        _make_vllm_config(
            model_config,
            scheduler_config=scheduler_config,
            cache_config=CacheConfig(enable_prefix_caching=False),
        ),
        MULTIMODAL_REGISTRY,
        enable_cache=False,
    )
    items = budget.get_dummy_encoder_profile_inputs(modality)
    assert len(items) >= 1
    assert all(item_modality == modality for item_modality, _ in items)


@pytest.mark.anyio
async def test_hf_renderer_renders_chat_with_image(monkeypatch, glm_loop_model_dir):
    """End-to-end Python frontend chat rendering with GLM-5.4's chat template."""
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    model_config = _make_model_config(
        glm_loop_model_dir,
        max_model_len=1024,
        limit_mm_per_prompt={"image": 1, "video": 1},
        mm_device_do_normalize=False,
    )
    vllm_config = _make_vllm_config(model_config)
    renderer = renderer_from_config(vllm_config)

    img = Image.new("RGB", (56, 56), color=(100, 150, 200))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": _image_to_data_url(img)}},
                {"type": "text", "text": "Describe this image"},
            ],
        }
    ]
    _, engine_prompts = await renderer.render_chat_async(
        [messages],
        ChatParams(chat_template_kwargs={"add_generation_prompt": True}),
    )
    assert len(engine_prompts) == 1
    prompt_out = engine_prompts[0]
    assert "image" in prompt_out["mm_placeholders"]
    placeholders = prompt_out["mm_placeholders"]["image"]
    assert len(placeholders) == 1
    assert placeholders[0].length == 4
    span = prompt_out["prompt_token_ids"][
        placeholders[0].offset : placeholders[0].offset + placeholders[0].length
    ]
    assert span == [model_config.hf_config.image_token_id] * 4


@pytest.mark.anyio
async def test_hf_renderer_renders_chat_with_video(
    monkeypatch, glm_loop_model_dir, tmp_path
):
    """End-to-end Python frontend chat rendering for video via glm5next loader."""
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    model_config = _make_model_config(
        glm_loop_model_dir,
        max_model_len=1024,
        limit_mm_per_prompt={"image": 1, "video": 1},
        mm_device_do_normalize=False,
    )
    vllm_config = _make_vllm_config(model_config)
    renderer = renderer_from_config(vllm_config)

    video_url = _video_to_data_url(tmp_path, num_frames=8, fps=4.0, size=56)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": video_url}},
                {"type": "text", "text": "Describe this video"},
            ],
        }
    ]
    _, engine_prompts = await renderer.render_chat_async(
        [messages],
        ChatParams(chat_template_kwargs={"add_generation_prompt": True}),
    )
    assert len(engine_prompts) == 1
    prompt_out = engine_prompts[0]
    assert "video" in prompt_out["mm_placeholders"]
    video_item = prompt_out["mm_kwargs"]["video"][0]
    assert video_item is not None
    data = video_item.get_data()
    grid_t, grid_h, grid_w = data["video_grid_thw"].tolist()
    assert grid_t >= 1
    assert len(data["timestamps"]) == grid_t
    embed_ranges = prompt_out["mm_placeholders"]["video"][0].extract_embeds_range()
    assert len(embed_ranges) == grid_t
    merge_length = model_config.hf_config.vision_config.spatial_merge_size**2
    expected_per_frame = (grid_h * grid_w) // merge_length
    assert all(end - start + 1 == expected_per_frame for start, end in embed_ranges)


def test_processor_cache_reproduces_uncached_outputs(monkeypatch, glm_loop_model_dir):
    """Repeated image and odd-length video calls match across processor cache hits."""
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    model_config = _make_model_config(
        glm_loop_model_dir,
        limit_mm_per_prompt={"image": 1, "video": 1},
        mm_device_do_normalize=False,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    cache = MultiModalProcessorOnlyCache(model_config)

    rng = np.random.RandomState(7)
    img = Image.new("RGB", (56, 56), color=(11, 22, 33))
    odd_frames = rng.randint(0, 255, size=(5, 56, 56, 3), dtype=np.uint8)
    mm_data = {
        "image": img,
        "video": (
            odd_frames,
            {
                "total_num_frames": 5,
                "fps": 2.0,
                "duration": 2.5,
                "frames_indices": list(range(5)),
                "do_sample_frames": True,
            },
        ),
    }
    prompt = (
        "<|begin_of_image|><|image|><|end_of_image|>"
        "<|begin_of_video|><|video|><|end_of_video|>"
    )

    uncached = processor(
        prompt,
        mm_items=processor.info.parse_mm_data(mm_data),
        hf_processor_mm_kwargs={},
    )
    first_cached = processor(
        prompt,
        mm_items=processor.info.parse_mm_data(mm_data),
        hf_processor_mm_kwargs={},
        cache=cache,
    )
    second_cached = processor(
        prompt,
        mm_items=processor.info.parse_mm_data(mm_data),
        hf_processor_mm_kwargs={},
        cache=cache,
    )

    assert first_cached["prompt_token_ids"] == uncached["prompt_token_ids"]
    assert second_cached["prompt_token_ids"] == uncached["prompt_token_ids"]
    assert second_cached["mm_placeholders"] == uncached["mm_placeholders"]
