# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded-chunk eager forward tests for MiniMaxVLVisionModel.

Multi-video batches (including startup encoder profiling with multiple dummy
videos) and high-resolution inputs can exceed MiniMaxVLVisionModel's per-chunk
patch cap. Because `_apply_max_frames_limit` segments have independent
attention and 3D RoPE, and the projector + patch merger act independently per
`spatial_merge_size**2` patch group, eager chunking must preserve outputs while
bounding transient activation memory.
"""

from __future__ import annotations

import pytest
import torch
from transformers import MiniMaxM3VLConfig

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.models.minimax_m3.common.vision_tower import MiniMaxVLVisionModel
from vllm.utils.torch_utils import set_default_torch_dtype

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA/ROCm GPU not available"
)

_PATCH_DIM = 3 * 2 * 4 * 4  # num_channels * temporal_patch_size * patch_size**2


def _make_vision_model(
    *,
    text_hidden_size: int = 128,
    projector_hidden_size: int = 128,
) -> MiniMaxVLVisionModel:
    vision_config = MiniMaxM3VLConfig(
        vision_config={
            "hidden_size": 128,
            "intermediate_size": 128,
            "num_attention_heads": 2,
            "num_hidden_layers": 1,
            "patch_size": 4,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_channels": 3,
            "vision_segment_max_frames": 4,
            "rope_parameters": {"rope_theta": 10000.0},
            "layer_norm_eps": 1e-5,
        }
    ).vision_config
    with (
        set_current_vllm_config(VllmConfig()),
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
    ):
        model = MiniMaxVLVisionModel(
            config=vision_config,
            text_hidden_size=text_hidden_size,
            projector_hidden_size=projector_hidden_size,
        )
    for name, param in model.named_parameters():
        if "norm" in name and name.endswith("weight"):
            param.data.fill_(1.0)
        elif name.endswith("bias"):
            param.data.zero_()
        else:
            param.data.normal_(std=0.02)
    return model.eval()


def _unchunked_forward(
    model: MiniMaxVLVisionModel,
    pixel_values: torch.Tensor,
    grid_thw: list[list[int]],
) -> torch.Tensor:
    metadata = model.vision_model.prepare_encoder_metadata(
        grid_thw, device=pixel_values.device
    )
    return model(pixel_values, grid_thw=None, encoder_metadata=metadata)


@pytest.mark.parametrize(
    "grid_thw",
    [
        # Fast path below _MAX_PATCHES_PER_CHUNK (512 patches).
        [[2, 16, 16]],
        # Multi-video batch exceeding _MAX_PATCHES_PER_CHUNK (48,000 patches;
        # each video splits into 4+4+2 frame segments across multiple ViT chunks).
        [[10, 40, 40]] * 3,
        # Multi-segment input with an oversized 4-frame segment (36,864 + 18,432
        # patches), exercising both ViT chunking and projector sub-chunking.
        [[6, 96, 96]],
        # Single oversized image segment (33,856 patches > 32,768), exercising
        # projector + patch-merger sub-chunking when len(limited) == 1.
        [[1, 184, 184]],
    ],
    ids=["small_fast_path", "multi_video", "oversized_multi_seg", "single_oversized"],
)
def test_chunked_forward_matches_unchunked(dist_init, grid_thw: list[list[int]]):
    torch.manual_seed(0)
    model = _make_vision_model()
    total_patches = sum(t * h * w for t, h, w in grid_thw)
    pixel_values = torch.randn(
        total_patches, _PATCH_DIM, device="cuda", dtype=torch.bfloat16
    )

    with torch.inference_mode():
        expected = _unchunked_forward(model, pixel_values, grid_thw)
        actual = model(pixel_values, grid_thw)

    assert actual.shape == (total_patches // 4, 128)
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


def test_chunked_multi_video_bounds_peak_memory(dist_init):
    """Startup profiling geometry (10 videos x [10, 48, 48] = 230,400 patches)
    must use substantially less transient peak GPU memory when chunked."""
    torch.manual_seed(1)
    model = _make_vision_model(text_hidden_size=1024, projector_hidden_size=1024)
    grid_thw = [[10, 48, 48]] * 10
    total_patches = sum(t * h * w for t, h, w in grid_thw)
    pixel_values = torch.randn(
        total_patches, _PATCH_DIM, device="cuda", dtype=torch.bfloat16
    )

    with torch.inference_mode():
        # Warm up kernels/allocators before measuring peak tensor allocations.
        _ = model(pixel_values[:1024], [[4, 16, 16]])
        torch.accelerator.synchronize()

        base_mem = torch.accelerator.memory_allocated()
        torch.accelerator.reset_peak_memory_stats()
        out_unchunked = _unchunked_forward(model, pixel_values, grid_thw)
        torch.accelerator.synchronize()
        unchunked_peak = torch.accelerator.max_memory_allocated() - base_mem
        del out_unchunked
        torch.accelerator.synchronize()

        base_mem = torch.accelerator.memory_allocated()
        torch.accelerator.reset_peak_memory_stats()
        out_chunked = model(pixel_values, grid_thw)
        torch.accelerator.synchronize()
        chunked_peak = torch.accelerator.max_memory_allocated() - base_mem
        del out_chunked

    assert chunked_peak < unchunked_peak * 0.5, (
        f"Expected chunked peak ({chunked_peak / 1e6:.1f} MB) < 50% of "
        f"unchunked peak ({unchunked_peak / 1e6:.1f} MB)"
    )
