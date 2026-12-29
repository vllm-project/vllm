# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for PaddleOCR-VL InterpolatedPosEmbed integration."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.interp_pos_embed import InterpolatedPosEmbed
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    finalize_model_weights,
)
from vllm.model_executor.models.paddleocr_vl import SiglipVisionEmbeddings
from vllm.platforms import current_platform


def _make_embeddings(
    *,
    hidden_size: int = 32,
    image_size: int = 56,
    patch_size: int = 14,
    dtype: torch.dtype = torch.float32,
    device: str = "cpu",
) -> SiglipVisionEmbeddings:
    cfg = SimpleNamespace(
        hidden_size=hidden_size,
        image_size=image_size,
        patch_size=patch_size,
        num_channels=3,
    )
    with set_current_vllm_config(VllmConfig()):
        emb = SiglipVisionEmbeddings(cfg).eval().to(device=device, dtype=dtype)
    torch.manual_seed(0)
    with torch.no_grad():
        emb.position_embedding.weight.copy_(
            torch.randn_like(emb.position_embedding.weight) * 0.1
        )
    return emb


def _original_paddleocr_interpolate(
    weight: torch.Tensor, height: int, width: int
) -> torch.Tensor:
    """Original PaddleOCR-VL uncached bilinear interpolation (no FP32/contiguous)."""
    num_positions, dim = weight.shape
    sqrt_num = int(num_positions**0.5)
    grid = weight.reshape(1, sqrt_num, sqrt_num, dim).permute(0, 3, 1, 2)
    out = F.interpolate(
        grid, size=(height, width), mode="bilinear", align_corners=False
    )
    return out.permute(0, 2, 3, 1).reshape(1, -1, dim)


def test_cross_forward_cache_reuse_and_non_persistent_buffer():
    emb = _make_embeddings()
    assert "_abs_pos_embed._buffer" not in emb.state_dict()

    with (
        torch.inference_mode(),
        patch.object(F, "interpolate", wraps=F.interpolate) as spy,
    ):
        out1 = emb.interpolate_pos_encoding(6, 8, True)
        out2 = emb.interpolate_pos_encoding(6, 8, True)

    assert spy.call_count == 1
    assert out1 is out2
    assert torch.equal(
        out1, _original_paddleocr_interpolate(emb.position_embedding.weight, 6, 8)
    )


def test_rectangular_and_same_area_different_aspect_no_collision():
    emb = _make_embeddings()
    with (
        torch.inference_mode(),
        patch.object(F, "interpolate", wraps=F.interpolate) as spy,
    ):
        out_hw = emb.interpolate_pos_encoding(6, 8, True)
        out_wh = emb.interpolate_pos_encoding(8, 6, True)
        out_hw_again = emb.interpolate_pos_encoding(6, 8, True)

    assert spy.call_count == 2
    assert out_hw_again is out_hw
    assert not torch.equal(out_hw, out_wh)
    assert torch.equal(
        out_hw, _original_paddleocr_interpolate(emb.position_embedding.weight, 6, 8)
    )
    assert torch.equal(
        out_wh, _original_paddleocr_interpolate(emb.position_embedding.weight, 8, 6)
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
def test_numerical_regression_vs_original_paddleocr(dtype: torch.dtype, device: str):
    emb = _make_embeddings(hidden_size=64, dtype=dtype, device=device)
    grids = [(1, 4, 4), (1, 6, 6), (1, 6, 10), (2, 10, 6)]
    with torch.inference_mode():
        for t, h, w in grids:
            actual = emb.interpolate_pos_encoding(h, w, True).squeeze(0).repeat(t, 1)
            expected = (
                _original_paddleocr_interpolate(emb.position_embedding.weight, h, w)
                .squeeze(0)
                .repeat(t, 1)
            )
            assert actual.dtype == dtype
            assert torch.equal(actual, expected)


def test_weight_reload_refreshes_cache_in_place():
    emb = _make_embeddings()
    with torch.inference_mode():
        first = emb.interpolate_pos_encoding(6, 8, True)
    first_ptr = first.data_ptr()

    new_w = torch.randn_like(emb.position_embedding.weight) + 2.0
    default_weight_loader(emb.position_embedding.weight, new_w)
    finalize_model_weights(emb)

    with torch.inference_mode():
        second = emb.interpolate_pos_encoding(6, 8, True)
    assert second.data_ptr() == first_ptr
    assert torch.equal(
        second, _original_paddleocr_interpolate(emb.position_embedding.weight, 6, 8)
    )


def test_capacity_exhaustion_preserves_pinned_slots_and_accuracy():
    emb = _make_embeddings(hidden_size=16)
    # 6*8*16*4 = 3072 bytes; cap at 4096 bytes so only one (6, 8) entry fits.
    emb._abs_pos_embed = InterpolatedPosEmbed(
        mode="bilinear",
        antialias=False,
        align_corners=False,
        num_prefix_tokens=0,
        max_bytes=4096,
    )
    with (
        torch.inference_mode(),
        patch.object(F, "interpolate", wraps=F.interpolate) as spy,
    ):
        pinned = emb.interpolate_pos_encoding(6, 8, True)
        overflow1 = emb.interpolate_pos_encoding(8, 6, True)
        overflow2 = emb.interpolate_pos_encoding(8, 6, True)
        again = emb.interpolate_pos_encoding(6, 8, True)

    assert spy.call_count == 3  # 1 pinned + 2 uncached overflow calls, 0 for hit
    assert again is pinned
    assert overflow1 is not overflow2
    assert torch.equal(
        overflow1, _original_paddleocr_interpolate(emb.position_embedding.weight, 8, 6)
    )


def test_cold_capture_and_uncached_flag_do_not_populate_cache(monkeypatch):
    emb = _make_embeddings()
    assert emb.position_embedding.weight.requires_grad
    out = emb.interpolate_pos_encoding(2, 16, True, use_cache=False)
    assert not out.requires_grad
    assert not emb._abs_pos_embed._entries

    with (
        torch.inference_mode(),
        patch.object(F, "interpolate", wraps=F.interpolate) as spy,
    ):
        # 1. Explicit use_cache=False (synthetic Encoder CUDA Graph capture strips)
        out_uncached1 = emb.interpolate_pos_encoding(2, 16, True, use_cache=False)
        out_uncached2 = emb.interpolate_pos_encoding(2, 16, True, use_cache=False)
        assert spy.call_count == 2
        assert out_uncached1 is not out_uncached2

        # 2. Cold CUDA Graph stream capture must not insert entries
        monkeypatch.setattr(
            current_platform, "is_current_stream_capturing", lambda: True
        )
        out_cap1 = emb.interpolate_pos_encoding(6, 8, True)
        out_cap2 = emb.interpolate_pos_encoding(6, 8, True)
        assert spy.call_count == 4
        assert out_cap1 is not out_cap2

    with torch.inference_mode():
        assert torch.equal(
            out_uncached1,
            _original_paddleocr_interpolate(emb.position_embedding.weight, 2, 16),
        )
        assert torch.equal(
            out_cap1,
            _original_paddleocr_interpolate(emb.position_embedding.weight, 6, 8),
        )
