# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MiniMax-M3 vision tower encodes large batches a group of segments at a
time; the result must match encoding everything in one pass, with less memory."""

import pytest
import torch
from transformers import MiniMaxM3VLConfig

from vllm.models.minimax_m3.common import vision_tower
from vllm.utils.torch_utils import set_default_torch_dtype

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA/ROCm GPU required"
)


@pytest.fixture
def model(default_vllm_config, dist_init):
    # Checkpoint widths; depth only repeats blocks.
    config = MiniMaxM3VLConfig(
        vision_config={
            "hidden_size": 1280,
            "intermediate_size": 5120,
            "num_attention_heads": 16,
            "num_hidden_layers": 1,
            "patch_size": 14,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_channels": 3,
            "vision_segment_max_frames": 4,
            "rope_parameters": {"rope_theta": 10000.0},
            "layer_norm_eps": 1e-5,
        }
    ).vision_config
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        model = vision_tower.MiniMaxVLVisionModel(
            config, text_hidden_size=6144, projector_hidden_size=6144
        )
    gen = torch.Generator(device="cuda").manual_seed(0)
    for param in model.parameters():
        param.data.normal_(0, 0.02, generator=gen)
    return model


def _random_pixels(grid: list[list[int]]) -> torch.Tensor:
    return torch.randn(
        sum(t * h * w for t, h, w in grid),
        3 * 2 * 14 * 14,
        generator=torch.Generator(device="cuda").manual_seed(1),
        device="cuda",
        dtype=torch.bfloat16,
    )


def _one_pass(model, pixels: torch.Tensor, grid: list[list[int]]) -> torch.Tensor:
    metadata = model.vision_model.prepare_encoder_metadata(grid, device=pixels.device)
    return model(pixels, encoder_metadata=metadata)


@torch.inference_mode()
def test_chunked_forward_matches_one_pass(monkeypatch, model):
    # A video split into an oversized and a short segment, an image sharing a
    # pass with the short one, and an image that needs a new pass.
    grid = [[6, 8, 8], [1, 8, 8], [1, 10, 12]]
    pixels = _random_pixels(grid)
    expected = _one_pass(model, pixels, grid)

    monkeypatch.setattr(vision_tower, "VIT_CHUNK_PATCHES", 200)
    vit_passes: list[int] = []
    projector_passes: list[int] = []
    model.vision_model.register_forward_hook(
        lambda m, args, out: vit_passes.append(len(out))
    )
    model.multi_modal_projector.register_forward_hook(
        lambda m, args, out: projector_passes.append(len(out))
    )
    actual = model(pixels, grid)

    assert vit_passes == [256, 192, 120]
    assert projector_passes == [200, 56, 192, 120]
    assert actual.shape == (len(pixels) // 4, 6144)
    # GEMMs over different row counts may round differently.
    scale = expected.abs().max().item()
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2 * scale)


@pytest.mark.parametrize(
    ("grid", "max_ratio"),
    [
        # The startup profiling batch: 10 default-detail videos.
        pytest.param([[10, 48, 48]] * 10, 0.5, id="profiling_batch"),
        # A segment above the cap can't be split, but must not cost more.
        pytest.param([[4, 130, 130]], 1.01, id="segment_just_over_cap"),
        pytest.param([[4, 156, 156]], 1.01, id="high_detail_segment"),
    ],
)
@torch.inference_mode()
def test_chunked_forward_peak_memory(model, grid, max_ratio):
    pixels = _random_pixels(grid)
    model(pixels, grid)  # Warm up, so one-time allocations aren't measured.

    def peak(forward) -> int:
        base = torch.accelerator.memory_allocated()
        torch.accelerator.reset_peak_memory_stats()
        forward()
        return torch.accelerator.max_memory_allocated() - base

    one_pass = peak(lambda: _one_pass(model, pixels, grid))
    assert peak(lambda: model(pixels, grid)) <= max_ratio * one_pass
