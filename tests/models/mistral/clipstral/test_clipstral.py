# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Mistral Contrastive (Clipstral) multimodal embedding support."""

import json
from pathlib import Path
from typing import Any, get_type_hints

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
from vllm.model_executor.layers.fusion.mm_input_norm import IdentityInputNorm
from vllm.model_executor.models.interfaces import supports_encoder_cudagraph
from vllm.model_executor.models.pixtral import (
    _make_merge_indices,
    _patch_grid_positions,
    pack_image_patches,
)
from vllm.model_executor.models.registry import ModelRegistry
from vllm.models.mistral.clipstral import (
    MistralContrastiveConfig,
    MistralContrastiveEmbeddingModel,
    MistralContrastiveImageProcessor,
    MistralContrastiveProcessor,
    MistralContrastiveProcessorKwargs,
    MistralContrastiveVideoBackend,
    MistralContrastiveVideoProcessor,
)
from vllm.models.mistral.clipstral.model import (
    MistralContrastiveMultiModalDataParser,
    MistralContrastiveMultiModalProcessor,
    MistralContrastivePatchMerger,
    MistralContrastiveTemporalEncoder,
    MistralContrastiveTextModel,
    MistralContrastiveVisionModel,
    _apply_3d_rope,
    _build_3d_rope_cos_sin,
    _make_pool_item_ids,
)
from vllm.models.mistral.clipstral.processing import (
    DEVICE_NORM_SCALE,
    IMAGE_MEAN,
    IMAGE_STD,
    MistralContrastiveImageProcessorKwargs,
    MistralContrastiveVideoProcessorKwargs,
    compute_keep_ratio_size,
    transform_image,
)
from vllm.multimodal.parse import MultiModalDataItems
from vllm.multimodal.video import (
    VIDEO_LOADER_REGISTRY,
    VideoSourceMetadata,
    VideoTargetMetadata,
)
from vllm.transformers_utils.config import get_config
from vllm.transformers_utils.processor import (
    get_processor_kwargs_keys,
    get_video_processor_cls_name_from_config,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def test_mistral_contrastive_config_and_registry(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "mistral_contrastive",
                "auto_map": {
                    "AutoConfig": (
                        "configuration_mistral_contrastive.MistralContrastiveConfig"
                    ),
                    "AutoModel": (
                        "modeling_mistral_contrastive.MistralContrastiveModel"
                    ),
                },
            }
        )
    )
    (tmp_path / "processor_config.json").write_text(
        json.dumps(
            {
                "processor_class": "MistralContrastiveProcessor",
                "video_processor": {
                    "video_processor_type": "MistralContrastiveVideoProcessor",
                    "num_frames": 16,
                    "size": {"longest_edge": 224},
                },
            }
        )
    )
    cfg = get_config(str(tmp_path), trust_remote_code=False)
    assert isinstance(cfg, MistralContrastiveConfig)
    assert cfg.architectures == ["MistralContrastiveModel"]
    assert cfg.get_text_config().hidden_size == 1792

    model_cls = ModelRegistry.models["MistralContrastiveModel"].load_model_cls()
    assert model_cls is MistralContrastiveEmbeddingModel

    vp_name = get_video_processor_cls_name_from_config(str(tmp_path))
    assert (
        VIDEO_LOADER_REGISTRY.get_backend_for_video_processor(vp_name)
        == "mistral_contrastive"
    )


def test_mistral_contrastive_image_and_video_preprocessing() -> None:
    assert compute_keep_ratio_size(200, 900, 672) == (168, 672)
    img_proc = MistralContrastiveImageProcessor(
        transform="keep_ratio", size=448, use_cv2_resize=True
    )
    imgs = [
        Image.fromarray(np.full((200, 600, 3), 100, dtype=np.uint8)),
        Image.fromarray(np.full((600, 200, 3), 200, dtype=np.uint8)),
    ]
    pvs = img_proc(imgs)["pixel_values"]
    assert [t.shape for t in pvs] == [(3, 168, 448), (3, 448, 168)]

    vp = MistralContrastiveVideoProcessor(num_frames=16)
    assert vp.max_frames == 16
    assert vp.min_frames == 1
    expected = np.linspace(0, 99, 16).round().astype(int).tolist()
    assert vp.sample_frame_indices(100).tolist() == expected
    assert (
        MistralContrastiveVideoBackend.compute_frames_index_to_sample(
            VideoSourceMetadata(total_frames_num=100, original_fps=25.0, duration=4.0),
            VideoTargetMetadata(num_frames=-1, fps=-1, max_duration=300),
            max_frames=vp.max_frames,
            min_frames=vp.min_frames,
        )
        == expected
    )


def test_mistral_contrastive_device_normalize_preserves_fractional_resize() -> None:
    plane = np.arange(16, dtype=np.uint8).reshape(4, 4)
    image = np.stack([plane] * 3, axis=-1)

    actual = transform_image(
        image,
        transform="squash",
        size=2,
        use_cv2_resize=True,
        do_rescale=False,
        do_normalize=False,
    )

    expected = torch.tensor([2.5, 4.5, 10.5, 12.5]).view(1, 2, 2).repeat(3, 1, 1)
    expected = (expected * DEVICE_NORM_SCALE).to(torch.int16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_dtype=False)
    assert actual.dtype == torch.int16

    # Bicubic upsampling overshoots [0, 255]; int16 transport must preserve it.
    checker = (((np.arange(8)[:, None] + np.arange(8)[None, :]) % 2) * 255).astype(
        np.uint8
    )
    checker_rgb = np.stack([checker] * 3, axis=-1)
    bicubic_q = transform_image(
        checker_rgb,
        transform="squash",
        size=28,
        use_cv2_resize=False,
        do_rescale=False,
        do_normalize=False,
    )
    assert bicubic_q.dtype == torch.int16
    assert bicubic_q.min().item() < 0
    assert bicubic_q.max().item() > 255 * DEVICE_NORM_SCALE

    mean = torch.tensor(IMAGE_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGE_STD).view(3, 1, 1)
    device_normed = (bicubic_q.float() / (255 * DEVICE_NORM_SCALE) - mean) / std
    cpu_normed = transform_image(
        checker_rgb,
        transform="squash",
        size=28,
        use_cv2_resize=False,
        do_rescale=True,
        do_normalize=True,
    )
    torch.testing.assert_close(device_normed, cpu_normed, atol=2e-4, rtol=0)


@pytest.mark.parametrize("total_frames", [1, 10, 16, 25])
def test_mistral_contrastive_short_video_sampling(total_frames: int) -> None:
    # Fewer frames than requested yields duplicate indices, as in HF.
    expected = np.linspace(0, total_frames - 1, 16).round().astype(int).tolist()
    assert (
        MistralContrastiveVideoProcessor(num_frames=16)
        .sample_frame_indices(total_frames)
        .tolist()
        == expected
    )
    assert (
        MistralContrastiveVideoBackend.compute_frames_index_to_sample(
            VideoSourceMetadata(
                total_frames_num=total_frames,
                original_fps=30.0,
                duration=total_frames / 30,
            ),
            VideoTargetMetadata(num_frames=-1, fps=-1, max_duration=300),
        )
        == expected
    )


def test_mistral_contrastive_3d_rope_and_patch_merger() -> None:
    cos, sin = _build_3d_rope_cos_sin(2, 3, 4, 128, 10000.0, torch.device("cpu"))
    assert cos.shape == (24, 64)
    # HF reference: head_dim / 2 frequencies split across (t, h, w).
    n_h = n_w = 64 // 3
    inv_freqs = [
        10000.0 ** (-torch.arange(n, dtype=torch.float32) / n)
        for n in (64 - n_h - n_w, n_h, n_w)
    ]
    grid = torch.meshgrid(
        *(torch.arange(n, dtype=torch.float32) for n in (2, 3, 4)), indexing="ij"
    )
    angles = torch.cat(
        [torch.outer(g.flatten(), f) for g, f in zip(grid, inv_freqs)], dim=-1
    )
    assert torch.allclose(cos, angles.cos(), atol=1e-6)
    assert torch.allclose(sin, angles.sin(), atol=1e-6)
    q = torch.randn(1, 24, 8, 128)
    k = torch.randn(1, 24, 8, 128)
    q_rot, k_rot = _apply_3d_rope(q, k, cos, sin)
    assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    assert torch.allclose(k_rot.norm(dim=-1), k.norm(dim=-1), atol=1e-5)

    merger = MistralContrastivePatchMerger(vision_dim=16, spatial_merge_size=2)
    out = merger(torch.randn(4 * 4 + 2 * 6, 16), [(4, 4), (2, 6)])
    assert out.shape == (4 + 3, 16)


def test_mistral_contrastive_mm_processor_video_metadata() -> None:
    parser = MistralContrastiveMultiModalDataParser()
    mm_proc: Any = MistralContrastiveMultiModalProcessor.__new__(
        MistralContrastiveMultiModalProcessor
    )
    hf_proc: Any = MistralContrastiveProcessor(
        image_processor=MistralContrastiveImageProcessor(size=56),
        tokenizer=object(),
        video_processor=MistralContrastiveVideoProcessor(size=56, num_frames=16),
    )

    presampled = np.zeros((10, 56, 56, 3), dtype=np.uint8)
    meta = {
        "total_num_frames": 30,
        "fps": 30.0,
        "duration": 1.0,
        "video_backend": "mistral_contrastive",
        "frames_indices": list(range(0, 30, 3)),
        "do_sample_frames": False,
    }
    parsed = parser.parse_mm_data({"video": (presampled, meta)})
    assert isinstance(parsed, MultiModalDataItems)
    reparsed = parser.parse_mm_data({"video": [parsed["video"][0]]})

    hf_inputs = mm_proc._get_hf_mm_inputs(reparsed, {"fps": 2.0})
    assert hf_inputs.hf_data["video_metadata"] == [meta]
    out_presampled = hf_proc(**hf_inputs.hf_data, **hf_inputs.hf_kwargs)
    assert out_presampled["videos"][0].shape == (10, 3, 56, 56)

    raw_video = np.zeros((24, 56, 56, 3), dtype=np.uint8)
    parsed_raw = parser.parse_mm_data({"video": raw_video})
    reparsed_raw = parser.parse_mm_data({"video": [parsed_raw["video"][0]]})
    hf_inputs_raw = mm_proc._get_hf_mm_inputs(reparsed_raw, {})
    assert "video_metadata" not in hf_inputs_raw.hf_data
    out_raw = hf_proc(**hf_inputs_raw.hf_data, **hf_inputs_raw.hf_kwargs)
    assert out_raw["videos"][0].shape == (16, 3, 56, 56)


def test_mistral_contrastive_processor_kwargs_keys_resolvable() -> None:
    assert "images_kwargs" in get_type_hints(MistralContrastiveProcessorKwargs)
    assert "transform" in get_type_hints(MistralContrastiveImageProcessorKwargs)
    assert "num_frames" in get_type_hints(MistralContrastiveVideoProcessorKwargs)

    keys = get_processor_kwargs_keys(MistralContrastiveProcessor.valid_kwargs)
    assert {"transform", "num_frames", "fps", "size"}.issubset(keys)


def test_mistral_contrastive_microbatch_chunking() -> None:
    vision: Any = MistralContrastiveVisionModel.__new__(MistralContrastiveVisionModel)
    nn.Module.__init__(vision)
    vision.patch_size = 14
    vision.spatial_merge_size = 2
    vision.vision_dim = 4
    vision._MAX_VISION_TOKENS_PER_CHUNK = 20

    vision_chunk_sizes: list[int] = []

    def _fake_vision_chunk(
        imgs: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        vision_chunk_sizes.append(len(imgs))
        parts: list[torch.Tensor] = []
        grids: list[tuple[int, int]] = []
        for img in imgs:
            gh = img.shape[-2] // 28
            gw = img.shape[-1] // 28
            grids.append((gh, gw))
            parts.append(torch.full((gh * gw, 4), float(img[0, 0, 0])))
        return torch.cat(parts, dim=0), grids

    vision._encode_patches_chunk = _fake_vision_chunk
    images = [
        torch.full((3, 56, 56), 1.0),
        torch.full((3, 28, 56), 2.0),
        torch.full((3, 28, 56), 3.0),
        torch.full((3, 84, 84), 4.0),
    ]
    merged, grids = vision.encode_patches(images)
    assert vision_chunk_sizes == [1, 2, 1]
    expected_merged, expected_grids = _fake_vision_chunk(images)
    assert grids == expected_grids
    assert torch.equal(merged, expected_merged)

    temporal: Any = MistralContrastiveTemporalEncoder.__new__(
        MistralContrastiveTemporalEncoder
    )
    nn.Module.__init__(temporal)
    temporal.dim = 4
    temporal._MAX_TEMPORAL_TOKENS_PER_CHUNK = 12

    temporal_chunk_clips: list[int] = []

    def _fake_temporal_chunk(
        x_chunk: torch.Tensor,
        thw_chunk: list[tuple[int, int, int]],
    ) -> torch.Tensor:
        temporal_chunk_clips.append(len(thw_chunk))
        return x_chunk * 2.0 + 1.0

    temporal._forward_chunk = _fake_temporal_chunk
    thw = [(2, 2, 2), (1, 2, 2), (3, 1, 2), (5, 2, 2)]
    total_tokens = sum(t * h * w for t, h, w in thw)
    x_in = torch.arange(total_tokens * 4, dtype=torch.float32).reshape(total_tokens, 4)
    out = temporal.forward(x_in, thw)
    assert temporal_chunk_clips == [2, 1, 1]
    assert torch.equal(out, x_in * 2.0 + 1.0)


def test_clipstral_compile_and_encoder_cudagraph_interfaces() -> None:
    assert issubclass(MistralContrastiveTextModel, TorchCompileWithNoGuardsWrapper)
    assert supports_encoder_cudagraph(MistralContrastiveEmbeddingModel)


def test_clipstral_patch_merger_and_packed_max_pool_parity() -> None:
    torch.manual_seed(0)
    vision_dim = 8
    proj_dim = 6
    k = 2
    grid_sizes = [(4, 4), (2, 6)]
    total_patches = sum(h * w for h, w in grid_sizes)

    merger = MistralContrastivePatchMerger(vision_dim, k)
    x = torch.randn(total_patches, vision_dim)

    # Compare vectorized forward against reference F.unfold per image.
    ref_chunks = []
    for tokens, (h, w) in zip(x.split([h * w for h, w in grid_sizes]), grid_sizes):
        grid = tokens.view(h, w, vision_dim).permute(2, 0, 1).unsqueeze(0)
        ref_chunks.append(
            F.unfold(grid, kernel_size=k, stride=k).squeeze(0).transpose(0, 1)
        )
    expected_merged = merger.merging_layer(torch.cat(ref_chunks, dim=0))
    actual_merged = merger(x, grid_sizes)
    assert torch.allclose(actual_merged, expected_merged, atol=1e-6)

    # Verify packed encoder max-pooling with sentinel bucket 0 and all-negative values
    # matches eager split + amax even when padded with large positive dummy patches.
    vision: Any = MistralContrastiveVisionModel.__new__(MistralContrastiveVisionModel)
    nn.Module.__init__(vision)
    vision.patch_size = 14
    vision.spatial_merge_size = k
    vision.vision_dim = vision_dim
    vision.head_dim = 4
    vision.rope_theta = 10000.0
    vision.config = MistralContrastiveConfig(
        image_size=84, patch_size=14, spatial_merge_size=k, vision_dim=vision_dim
    )
    vision.patch_conv = nn.Conv2d(3, vision_dim, kernel_size=14, stride=14, bias=False)
    vision.input_norm = IdentityInputNorm()
    vision.ln_pre = None
    vision.layers = nn.ModuleList()
    vision.pre_mm_projector_norm = nn.Identity()
    vision.patch_merger = merger
    vision.contrastive_pre_norm = nn.Identity()
    vision.visual_projection = nn.Linear(vision_dim, proj_dim, bias=False)
    vision._rope_cache = None
    vision.ensure_rope_cache(8, 8, torch.device("cpu"))

    # Craft negative patch outputs so sentinel bucket 0 cannot contaminate real amax.
    with torch.no_grad():
        vision.patch_conv.weight.fill_(-0.01)
    images = [torch.rand(3, 56, 56) + 1.0, torch.rand(3, 28, 84) + 1.0]
    eager_out = vision(images)

    # Simulate padded CUDA graph replay buffers (token_budget > actual merged tokens).
    token_budget = 16
    max_batch_size = 4
    num_patches = token_budget * k * k
    patches_src, grids = pack_image_patches(images, (14, 14))
    patches_buf = torch.full((num_patches, patches_src.shape[1]), 100.0)
    patches_buf[: patches_src.shape[0]] = patches_src
    pos_buf = torch.zeros((num_patches, 2), dtype=torch.long)
    pos_src = _patch_grid_positions(grids, torch.device("cpu"))
    pos_buf[: pos_src.shape[0]] = pos_src
    merge_buf = torch.zeros((token_budget, k * k), dtype=torch.long)
    merge_src = _make_merge_indices(grids, k, torch.device("cpu"))
    merge_buf[: merge_src.shape[0]] = merge_src
    pool_buf = torch.zeros(token_budget, dtype=torch.long)
    pool_src = _make_pool_item_ids(
        [(h // k, w // k) for h, w in grids], torch.device("cpu")
    )
    pool_buf[: pool_src.shape[0]] = pool_src
    cu_seqlens = torch.tensor([0, 16, 28, 28, 28], dtype=torch.int32)
    max_seqlen = torch.tensor(num_patches, dtype=torch.int32)

    packed_out = vision.forward_packed(
        patches=patches_buf,
        positions=pos_buf,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        sequence_lengths=None,
        merge_indices=merge_buf,
        pool_item_ids=pool_buf,
    )
    assert packed_out.shape == (max_batch_size, proj_dim)
    assert torch.allclose(packed_out[:2], eager_out, atol=1e-5)
    assert torch.isfinite(packed_out).all()


def test_clipstral_mixed_batch_cudagraph_padding() -> None:
    """Mixed text+vision batch works when CUDA graph pads inputs_embeds."""
    model_cls: Any = MistralContrastiveEmbeddingModel
    model: Any = object.__new__(model_cls)
    nn.Module.__init__(model)
    model.projection_dim = 4
    model.text_embed_dim = 6
    model.inputs_embeds_size = 6
    model._has_text_tokens = True
    # 3 unpadded tokens (text, image, text), padded by CG to 8 tokens.
    model._mm_token_mask = torch.tensor([False, True, False], dtype=torch.bool)
    model.get_text_features = lambda ids, pos, embeds: embeds[:, :4] * 10.0

    inputs_embeds = torch.arange(8 * 6, dtype=torch.float32).reshape(8, 6)
    out = model.forward(
        input_ids=None,
        positions=torch.arange(8),
        inputs_embeds=inputs_embeds,
    )
    assert out.shape == (8, 4)
    assert torch.equal(out[0], inputs_embeds[0, :4] * 10.0)
    assert torch.equal(out[1], inputs_embeds[1, :4])
    assert torch.equal(out[2], inputs_embeds[2, :4] * 10.0)


def test_mistral_contrastive_hf_weight_mapping() -> None:
    mapper = MistralContrastiveEmbeddingModel.hf_to_vllm_mapper
    cases = {
        "text_model.layers.0.self_attn.k_proj.weight": (
            "text_model.layers.0.self_attn.qkv_proj.weight",
            "k",
        ),
        "text_model.layers.0.mlp.up_proj.weight": (
            "text_model.layers.0.mlp.gate_up_proj.weight",
            1,
        ),
        "vision_model.layers.3.self_attn.q_proj.weight": (
            "vision_model.layers.3.self_attn.qkv_proj.weight",
            "q",
        ),
        "vision_model.layers.3.mlp.gate_proj.weight": (
            "vision_model.layers.3.mlp.gate_up_proj.weight",
            0,
        ),
        "temporal_encoder.blocks.1.v_proj.bias": (
            "temporal_encoder.blocks.1.qkv_proj.bias",
            "v",
        ),
        "vision_model.visual_projection.weight": (
            "vision_model.visual_projection.weight",
            None,
        ),
    }
    for hf_name, expected in cases.items():
        assert mapper._map_name_with_shard(hf_name) == expected
