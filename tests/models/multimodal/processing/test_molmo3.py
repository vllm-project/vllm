# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import deepcopy
from typing import Any, cast

import numpy as np
import pytest
import torch
from PIL import Image

from vllm import envs
from vllm.config import CacheConfig, LoadConfig, ModelConfig, VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions, VideoDummyOptions
from vllm.config.vllm import set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.models.molmo2 import VitConfig
from vllm.model_executor.models.molmo3 import (
    _GROUNDING_WEIGHT_PREFIXES,
    Molmo3ForConditionalGeneration,
    Molmo3SubpatchPosEmbed,
    Molmo3VideoBackend,
    Molmo3VisionBackbone,
    _build_flat_image_tokens,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.video import VideoSourceMetadata, VideoTargetMetadata
from vllm.transformers_utils.configs.molmo3 import (
    Molmo3AdapterConfig,
    Molmo3Config,
)

from ...utils import build_model_context

MODEL_NAME = "allenai/Molmo3-4B"

pytestmark = pytest.mark.skip_global_cleanup


@pytest.fixture(scope="module")
def single_rank_parallel():
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(1, 0, "tcp://127.0.0.1:29595", 0, backend="gloo")
        initialize_model_parallel(1, 1)
    try:
        yield
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


def _init_module_params(module: torch.nn.Module, seed: int = 0) -> None:
    """Deterministically initialize vLLM layers allocated with torch.empty."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in module.parameters():
            vals = torch.empty(param.shape, dtype=torch.float32).normal_(
                0.0, 0.02, generator=gen
            )
            param.copy_(vals.to(device=param.device, dtype=param.dtype))


@pytest.mark.usefixtures("default_vllm_config", "single_rank_parallel")
def test_subpatch_pos_embed_matches_interleaved_3d_sinusoid():
    """Molmo3SubpatchPosEmbed computes exact interleaved 3D (t, h, w) sinusoids."""
    sinusoid_dim = 8
    out_dim = 12
    embed = Molmo3SubpatchPosEmbed(out_dim=out_dim, sinusoid_dim=sinusoid_dim)
    _init_module_params(embed, seed=0)
    pos = torch.tensor([[[0, 0, 0], [1, 3, 5], [4, 26, 26]]], dtype=torch.long)

    actual = embed(pos, dtype=torch.float32)

    half = torch.arange(0, sinusoid_dim, 2, dtype=torch.float32)
    div = torch.exp(half * (-np.log(10000.0) / sinusoid_dim))
    expected_axes = []
    for axis in range(3):
        angles = pos[..., axis : axis + 1].float() * div
        pe = torch.zeros(*pos.shape[:-1], sinusoid_dim, dtype=torch.float32)
        pe[..., 0::2] = torch.sin(angles)
        pe[..., 1::2] = torch.cos(angles)
        expected_axes.append(pe)
    combined = torch.cat(expected_axes, dim=-1)
    expected = torch.nn.functional.linear(combined, embed.proj.weight, embed.proj.bias)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.usefixtures("default_vllm_config", "single_rank_parallel")
def test_vision_backbone_pooling_bias_no_out_proj_and_mm_encoder_attn():
    """Verify Molmo3 connector has no pooling o_proj and uses MMEncoderAttention."""
    vit_cfg = VitConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        image_default_input_size=(28, 28),
        image_patch_size=14,
        image_num_pos=4,
    )
    adapter_cfg = Molmo3AdapterConfig(
        vision_feature_layer=[1, 0],
        hidden_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=32,
        num_pooling_positions=9,
        text_hidden_size=24,
        pooling_attention_mask=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = Molmo3VisionBackbone(
        vit_config=vit_cfg,
        adapter_config=adapter_cfg,
        patch_pos_embed_size=8,
    ).to(device)
    _init_module_params(backbone, seed=1)
    assert not hasattr(backbone.image_pooling_2d, "o_proj")
    assert backbone.image_pooling_2d.attn is None
    assert backbone.positional_embeddings.bias.shape == (9, 32)
    assert backbone.subpatch_pos_embed.proj.weight.shape == (32, 24)

    pixels = torch.randn((1, 1, 4, 14 * 14 * 3), dtype=torch.float32, device=device)
    token_pooling = torch.tensor(
        [[[0, 1, 2, -1], [3, -1, -1, -1]]], dtype=torch.long, device=device
    )
    patch_pos_ids = torch.tensor(
        [[[[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]]]],
        dtype=torch.long,
        device=device,
    )

    with torch.no_grad():
        out = backbone(pixels, token_pooling, patch_pos_ids)
    assert out.shape == (2, 24)

    unmasked_cfg = Molmo3AdapterConfig(
        vision_feature_layer=[1, 0],
        hidden_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=32,
        num_pooling_positions=9,
        text_hidden_size=24,
        pooling_attention_mask=False,
    )
    unmasked_backbone = Molmo3VisionBackbone(
        vit_config=vit_cfg,
        adapter_config=unmasked_cfg,
        patch_pos_embed_size=8,
    ).to(device)
    assert unmasked_backbone.image_pooling_2d.attn is not None


def test_build_flat_image_tokens_uses_low_res_and_patch_tokens():
    """Image tokens use <im_low> for global crop and <im_patch>/<im_col> high-res."""
    cfg = Molmo3Config()
    grids = torch.tensor([[14, 14, 14, 23]], dtype=torch.long)
    tokens, lengths = _build_flat_image_tokens(grids, cfg)

    expected_len = (1 + 196 + 1) + (1 + 14 * (23 + 1) + 1)
    assert lengths.tolist() == [expected_len]
    assert tokens[0].item() == cfg.low_res_image_start_token_id
    assert (tokens == cfg.image_low_res_id).sum().item() == 196
    assert (tokens == cfg.image_patch_id).sum().item() == 14 * 23
    assert (tokens == cfg.image_col_id).sum().item() == 14
    assert (tokens == cfg.image_start_token_id).sum().item() == 1
    assert (tokens == cfg.image_end_token_id).sum().item() == 2


def test_molmo3_video_backend_sampling():
    """Molmo3VideoBackend samples at max_fps for short videos and evenly for long."""
    short_src = VideoSourceMetadata(
        total_frames_num=300, original_fps=30.0, duration=10.0
    )
    default_target = VideoTargetMetadata(num_frames=-1, fps=-1, max_duration=-1)
    short_indices = Molmo3VideoBackend.compute_frames_index_to_sample(
        short_src, default_target
    )
    # 10s @ 2.0 fps -> 20 frames spaced by 0.5s (every 15 source frames)
    assert len(short_indices) == 20
    assert short_indices[0] == 0
    assert short_indices[1] == 15
    assert short_indices[-1] == 285

    long_src = VideoSourceMetadata(
        total_frames_num=3000, original_fps=30.0, duration=100.0
    )
    long_indices = Molmo3VideoBackend.compute_frames_index_to_sample(
        long_src, default_target
    )
    # 100s > 128 / 2.0 = 64s -> capped at 128 evenly spaced frames
    assert len(long_indices) == 128
    assert long_indices[0] == 0
    assert long_indices[-1] < 3000


def test_weight_mapper_maps_vlm_and_drops_grounding_weights():
    """Top-level WeightsMapper renames all VLM prefixes and drops grounding heads."""
    mapper = Molmo3ForConditionalGeneration.hf_to_vllm_mapper
    expected_renames = {
        "model.vit.patch_embedding.weight": (
            "vision_backbone.image_vit.patch_embedding.weight"
        ),
        "model.subpatch_pos_embed.proj.weight": (
            "vision_backbone.subpatch_pos_embed.proj.weight"
        ),
        "model.connector.positional_embeddings.bias": (
            "vision_backbone.positional_embeddings.bias"
        ),
        "model.connector.image_pooling_2d.wq.weight": (
            "vision_backbone.image_pooling_2d.q_proj.weight"
        ),
        "model.connector.image_projector.w1.weight": (
            "vision_backbone.image_projector.gate_proj.weight"
        ),
        "model.transformer.blocks.0.att_proj.weight": (
            "model.layers.0.self_attn.qkv_proj.weight"
        ),
        "model.transformer.blocks.0.ff_proj.weight": (
            "model.layers.0.mlp.up_gate_proj.weight"
        ),
        "model.transformer.blocks.0.q_norm.weight": (
            "model.layers.0.self_attn.q_norm.weight"
        ),
        "model.transformer.blocks.0.attn_norm.weight": (
            "model.layers.0.input_layernorm.weight"
        ),
        "model.transformer.ln_f.weight": "model.norm.weight",
        "lm_head.weight": "lm_head.weight",
    }
    for src, dst in expected_renames.items():
        assert mapper._map_name(src) == dst

    for prefix in _GROUNDING_WEIGHT_PREFIXES:
        assert mapper._map_name(f"{prefix}weight") is None


@pytest.mark.usefixtures("default_vllm_config", "single_rank_parallel")
def test_embed_visual_tokens_replaces_patch_and_low_res():
    """Molmo3 replaces <im_patch>/<im_low> embeds and maps <im_low> to <im_patch>."""
    tiny_cfg = Molmo3Config(
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "image_size": [28, 28],
            "patch_size": 14,
            "num_position_embeddings": 4,
        },
        adapter_config={
            "vision_feature_layer": [1, 0],
            "hidden_size": 16,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 32,
            "num_pooling_positions": 9,
            "text_hidden_size": 16,
        },
        text_config={
            "hidden_size": 16,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 32,
            "additional_vocab_size": 8,
            "num_hidden_layers": 1,
            "intermediate_size": 32,
            "max_position_embeddings": 64,
            "pad_token_id": 0,
            "eos_token_id": 1,
        },
        architectures=["Molmo3ForConditionalGeneration"],
        image_start_token_id=24,
        image_end_token_id=25,
        image_patch_id=26,
        image_col_id=27,
        low_res_image_start_token_id=28,
        image_low_res_id=29,
        frame_start_token_id=30,
        frame_end_token_id=31,
        patch_position_embedding_size=8,
    )
    mc = ModelConfig(
        model=MODEL_NAME,
        hf_overrides=tiny_cfg.to_dict(),
        dtype="float32",
        enforce_eager=True,
    )
    vc = VllmConfig(
        model_config=mc,
        cache_config=CacheConfig(),
        load_config=LoadConfig(load_format="dummy"),
    )
    with set_current_vllm_config(vc):
        model: Molmo3ForConditionalGeneration = cast(
            Any, Molmo3ForConditionalGeneration
        )(vllm_config=vc)
    _init_module_params(model, seed=2)

    embed = model.model.embed_tokens
    tokens = torch.tensor(
        [
            tiny_cfg.low_res_image_start_token_id,
            tiny_cfg.image_low_res_id,
            tiny_cfg.image_end_token_id,
            tiny_cfg.image_start_token_id,
            tiny_cfg.image_patch_id,
            tiny_cfg.image_col_id,
            tiny_cfg.image_end_token_id,
        ],
        dtype=torch.long,
    )
    features = torch.tensor(
        [[10.0] * 16, [20.0] * 16],
        dtype=embed.weight.dtype,
    )
    (out,) = model._embed_visual_tokens(
        features,
        torch.tensor([2], dtype=torch.long),
        tokens,
        torch.tensor([len(tokens)], dtype=torch.long),
    )

    # Replaced (exact equality with features, NOT added to token embedding).
    torch.testing.assert_close(out[1], features[0])
    torch.testing.assert_close(out[4], features[1])
    # Structural tokens keep their text embeddings.
    for idx in (0, 2, 3, 5, 6):
        torch.testing.assert_close(out[idx], embed(tokens[idx : idx + 1])[0])

    # Outside multimodal scatter, <im_low> shares <im_patch>'s embedding row.
    low_emb = model.embed_input_ids(
        torch.tensor([tiny_cfg.image_low_res_id], dtype=torch.long)
    )
    patch_emb = model.embed_input_ids(
        torch.tensor([tiny_cfg.image_patch_id], dtype=torch.long)
    )
    torch.testing.assert_close(low_emb, patch_emb)


@pytest.mark.usefixtures("default_vllm_config")
def test_multi_image_t_continuity_and_partial_cache_hit():
    """Multi-image prompts advance patch `t` by +2 per image across cache states."""
    ctx = build_model_context(
        MODEL_NAME,
        limit_mm_per_prompt={"image": 3},
        mm_processor_cache_gb=0.05,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    img0 = Image.new("RGB", (512, 384), color="red")
    img1 = Image.new("RGB", (384, 512), color="blue")
    prompt2 = processor.dummy_inputs.get_dummy_text({"image": 2})

    # Reference without cache.
    uncached = processor(
        prompt2,
        mm_items=processor.info.parse_mm_data({"image": [img0, img1]}),
        cache=None,
    )
    img_item0 = uncached["mm_kwargs"]["image"][0]
    img_item1 = uncached["mm_kwargs"]["image"][1]
    assert img_item0 is not None and img_item1 is not None
    pos0 = img_item0["image_patch_pos_ids"].data
    pos1 = img_item1["image_patch_pos_ids"].data
    assert isinstance(pos0, torch.Tensor) and isinstance(pos1, torch.Tensor)
    assert pos0[0, :, 0].unique().tolist() == [0]
    assert set(pos0[1:, :, 0].unique().tolist()) <= {0, 1}
    assert 1 in pos0[1:, :, 0].unique().tolist()
    assert pos1[0, :, 0].unique().tolist() == [2]
    assert 3 in pos1[1:, :, 0].unique().tolist()

    # Every image placeholder forms a single contiguous bidirectional span.
    for ph in uncached["mm_placeholders"]["image"]:
        ranges = ph.extract_embeds_range()
        assert len(ranges) == 1
        assert ranges[0] == (ph.offset, ph.offset + ph.length - 1)

    # Pre-warm cache with img0 alone, then process [img0, img1] (partial cache hit).
    cache = MultiModalProcessorOnlyCache(ctx.model_config)
    processor(
        processor.dummy_inputs.get_dummy_text({"image": 1}),
        mm_items=processor.info.parse_mm_data({"image": [img0]}),
        cache=cache,
    )
    partial_hit = processor(
        prompt2,
        mm_items=processor.info.parse_mm_data({"image": [img0, img1]}),
        cache=cache,
    )
    assert partial_hit["prompt_token_ids"] == uncached["prompt_token_ids"]
    for idx in (0, 1):
        hit_item = partial_hit["mm_kwargs"]["image"][idx]
        ref_item = uncached["mm_kwargs"]["image"][idx]
        assert hit_item is not None and ref_item is not None
        torch.testing.assert_close(
            hit_item["image_patch_pos_ids"].data,
            ref_item["image_patch_pos_ids"].data,
        )

    # Repeated identical image must get distinct hashes so `t` stays distinct.
    repeated = processor(
        prompt2,
        mm_items=processor.info.parse_mm_data({"image": [img0, img0]}),
        cache=cache,
    )
    assert repeated["mm_hashes"]["image"][0] != repeated["mm_hashes"]["image"][1]
    rep_item0 = repeated["mm_kwargs"]["image"][0]
    rep_item1 = repeated["mm_kwargs"]["image"][1]
    assert rep_item0 is not None and rep_item1 is not None
    rep_pos0 = rep_item0["image_patch_pos_ids"].data
    rep_pos1 = rep_item1["image_patch_pos_ids"].data
    assert isinstance(rep_pos0, torch.Tensor) and isinstance(rep_pos1, torch.Tensor)
    assert rep_pos0[0, :, 0].unique().tolist() == [0]
    assert rep_pos1[0, :, 0].unique().tolist() == [2]


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("max_crops", [1, 2])
def test_crop_kwargs_match_processed_image_tokens(max_crops: int):
    """`max_crops` overrides work both on engine init and per request."""
    images = [Image.new("RGB", (1200, 900)), Image.new("RGB", (400, 300))]
    kwargs = {"max_crops": max_crops}
    results = []
    for on_engine in (False, True):
        ctx = build_model_context(
            MODEL_NAME,
            mm_processor_kwargs=kwargs if on_engine else None,
            limit_mm_per_prompt={"image": 2},
            mm_processor_cache_gb=0.01,
        )
        processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
        prompt = processor.dummy_inputs.get_dummy_text({"image": 2})
        result = processor(
            prompt,
            mm_items=processor.info.parse_mm_data({"image": images}),
            hf_processor_mm_kwargs={} if on_engine else kwargs,
        )
        for placeholder, item in zip(
            result["mm_placeholders"]["image"], result["mm_kwargs"]["image"]
        ):
            assert item is not None
            image_tokens = item["image_tokens"].data
            pixels = item["pixel_values"].data
            assert isinstance(image_tokens, torch.Tensor)
            assert isinstance(pixels, torch.Tensor)
            expected = image_tokens.tolist()
            assert placeholder.length == len(expected)
            start = placeholder.offset
            assert result["prompt_token_ids"][start : start + len(expected)] == expected
            assert pixels.shape[0] <= max_crops + 1
        results.append(result["prompt_token_ids"])
    assert results[0] == results[1]


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize(
    "kwargs", [{}, {"num_frames": 4}, {"max_fps": 1.0}, {"do_sample_frames": False}]
)
def test_video_placeholders_and_prefix_ranges_match_hf_processor(kwargs: dict):
    """Video prompt tokens, timestamps, and per-frame prefix ranges match HF."""
    ctx = build_model_context(
        MODEL_NAME,
        limit_mm_per_prompt={"video": 1},
        mm_processor_cache_gb=0.05,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    frames = np.zeros((12, 224, 320, 3), dtype=np.uint8)
    metadata = {
        "fps": 4.0,
        "duration": 3.0,
        "total_num_frames": 12,
        "frames_indices": list(range(12)),
        "video_backend": "opencv",
        "do_sample_frames": True,
    }
    hf_processor = processor.info.get_hf_processor()
    reference = hf_processor(
        text="<|video|>",
        videos=[frames],
        video_metadata=[{k: v for k, v in metadata.items() if k != "do_sample_frames"}],
        return_tensors="pt",
        **({"do_sample_frames": True} | kwargs),
    )
    expected_ids = reference["input_ids"][0].tolist()

    cache = MultiModalProcessorOnlyCache(ctx.model_config)
    for _ in range(2):
        processed = processor(
            "<|video|>",
            mm_items=processor.info.parse_mm_data(
                {"video": [(frames, deepcopy(metadata))]}
            ),
            hf_processor_mm_kwargs=kwargs,
            cache=cache,
        )
        assert processed["prompt_token_ids"] == expected_ids
        data = processed["mm_kwargs"].get_data()
        num_video_tokens = data["num_video_tokens"]
        num_frames = int(data["video_num_crops"].sum())
        assert isinstance(num_video_tokens, torch.Tensor)
        ph = processed["mm_placeholders"]["video"][0]
        assert ph.get_num_embeds() == int(num_video_tokens.sum())
        # <frame_start> + one span per frame (last frame includes <frame_end>).
        ranges = ph.extract_embeds_range()
        assert len(ranges) == num_frames + 1
        pos_ids = data["video_patch_pos_ids"]
        assert pos_ids[:, 0, 0].tolist() == list(range(num_frames))


@pytest.mark.usefixtures("default_vllm_config")
def test_molmo3_rejects_cumulative_image_crops_before_processing(monkeypatch):
    ctx = build_model_context(
        MODEL_NAME,
        limit_mm_per_prompt={"image": 2},
        mm_processor_cache_gb=0,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    images = [Image.new("RGB", (400, 400), color) for color in ("red", "blue")]
    kwargs = {"max_crops": 4}

    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_PREPROCESSING_BYTES", 25_000_000)
    prompt = processor.dummy_inputs.get_dummy_text({"image": 2})
    with pytest.raises(VLLMValidationError, match="Image preprocessing exceeds"):
        processor(
            prompt,
            mm_items=processor.info.parse_mm_data({"image": images}),
            hf_processor_mm_kwargs=kwargs,
        )


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize(
    ("num_frames_override", "expected_frames"),
    [(1, 2), (2, 2), (3, 3)],
)
def test_dummy_video_num_frames_override_honors_min_of_two(
    num_frames_override: int, expected_frames: int
):
    ctx = build_model_context(
        MODEL_NAME,
        limit_mm_per_prompt={"video": 1},
        mm_processor_cache_gb=0,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    data = processor.dummy_inputs.get_dummy_mm_data(
        seq_len=4096,
        mm_counts={"image": 0, "video": 1},
        mm_options=MultiModalDummyOptions(
            video=VideoDummyOptions(num_frames=num_frames_override)
        ),
    )
    videos = data["video"]
    assert isinstance(videos, list) and len(videos) == 1
    first_video = videos[0]
    assert isinstance(first_video, tuple)
    video, _metadata = first_video
    assert video.shape[0] == expected_frames
