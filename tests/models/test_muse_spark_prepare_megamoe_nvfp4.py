# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for int64 token offsets in Muse Spark MegaMoE NVFP4 staging."""

import pytest
import torch

from vllm.models.muse_spark.nvidia.ops.prepare_megamoe_nvfp4 import (
    prepare_megamoe_nvfp4_inputs,
    prepare_megamoe_nvfp4_with_norm,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="needs an NVIDIA CUDA GPU"
)


def _skip_if_low_memory(need_bytes: int) -> None:
    free, _ = torch.accelerator.get_memory_info()
    if free < need_bytes + (1 << 30):
        pytest.skip("not enough free device memory")


@torch.inference_mode()
def test_prepare_megamoe_nvfp4_inputs_int64_offsets() -> None:
    """Verify `_prepare_megamoe_nvfp4_kernel` handles token offsets past 2^31."""
    num_tokens = 524_300  # 524_288 * 4096 == 2**31
    hidden_size = 4096
    top_k = 8
    tail_start = 524_280

    # hidden_states (bf16), x_packed (uint8), x_sf (uint8), routing buffers.
    need_bytes = (
        num_tokens * hidden_size * 2
        + num_tokens * (hidden_size // 2)
        + num_tokens * (hidden_size // 16)
        + num_tokens * top_k * (8 + 4 + 8 + 4)
        + num_tokens
    )
    _skip_if_low_memory(need_bytes)

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(0)

    hidden_states = torch.zeros(
        (num_tokens, hidden_size), dtype=torch.bfloat16, device=device
    )
    hidden_states[tail_start:] = torch.randn(
        (num_tokens - tail_start, hidden_size),
        dtype=torch.bfloat16,
        device=device,
        generator=gen,
    )
    topk_ids = torch.zeros((num_tokens, top_k), dtype=torch.int32, device=device)
    topk_ids[tail_start:] = torch.randint(
        0,
        128,
        (num_tokens - tail_start, top_k),
        dtype=torch.int32,
        device=device,
        generator=gen,
    )
    topk_weights = torch.zeros((num_tokens, top_k), dtype=torch.float32, device=device)
    topk_weights[tail_start:] = torch.rand(
        (num_tokens - tail_start, top_k),
        dtype=torch.float32,
        device=device,
        generator=gen,
    )
    is_padding = torch.zeros(num_tokens, dtype=torch.bool, device=device)
    is_padding[-2:] = True

    x_packed = torch.empty(
        (num_tokens, hidden_size // 2), dtype=torch.uint8, device=device
    )
    x_sf = torch.empty(
        (num_tokens, hidden_size // 16), dtype=torch.uint8, device=device
    )
    topk_idx_out = torch.empty((num_tokens, top_k), dtype=torch.int64, device=device)
    topk_weights_out = torch.empty(
        (num_tokens, top_k), dtype=torch.float32, device=device
    )

    prepare_megamoe_nvfp4_inputs(
        hidden_states,
        topk_weights,
        topk_ids,
        x_packed,
        x_sf,
        topk_idx_out,
        topk_weights_out,
        is_padding=is_padding,
    )

    # Reference: run only the tail slice so all offsets stay well within int32.
    tail_len = num_tokens - tail_start
    ref_packed = torch.empty(
        (tail_len, hidden_size // 2), dtype=torch.uint8, device=device
    )
    ref_sf = torch.empty(
        (tail_len, hidden_size // 16), dtype=torch.uint8, device=device
    )
    ref_idx = torch.empty((tail_len, top_k), dtype=torch.int64, device=device)
    ref_weights = torch.empty((tail_len, top_k), dtype=torch.float32, device=device)

    prepare_megamoe_nvfp4_inputs(
        hidden_states[tail_start:].contiguous(),
        topk_weights[tail_start:].contiguous(),
        topk_ids[tail_start:].contiguous(),
        ref_packed,
        ref_sf,
        ref_idx,
        ref_weights,
        is_padding=is_padding[tail_start:].contiguous(),
    )

    torch.testing.assert_close(x_packed[tail_start:], ref_packed, atol=0, rtol=0)
    torch.testing.assert_close(x_sf[tail_start:], ref_sf, atol=0, rtol=0)
    torch.testing.assert_close(topk_idx_out[tail_start:], ref_idx, atol=0, rtol=0)
    torch.testing.assert_close(
        topk_weights_out[tail_start:], ref_weights, atol=0, rtol=0
    )


@torch.inference_mode()
def test_prepare_megamoe_nvfp4_with_norm_int64_offsets() -> None:
    """Verify `_norm_quant_megamoe_nvfp4_kernel` handles token offsets past 2^31."""
    num_tokens = 524_300  # 524_288 * 4096 == 2**31
    hidden_size = 4096
    tail_start = 524_280

    need_bytes = (
        num_tokens * hidden_size * 2
        + num_tokens * (hidden_size // 2)
        + num_tokens * (hidden_size // 16)
    )
    _skip_if_low_memory(need_bytes)

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(1)

    hidden_states = torch.zeros(
        (num_tokens, hidden_size), dtype=torch.bfloat16, device=device
    )
    hidden_states[tail_start:] = torch.randn(
        (num_tokens - tail_start, hidden_size),
        dtype=torch.bfloat16,
        device=device,
        generator=gen,
    )
    norm_weight = torch.randn(
        hidden_size, dtype=torch.bfloat16, device=device, generator=gen
    )
    x_packed = torch.empty(
        (num_tokens, hidden_size // 2), dtype=torch.uint8, device=device
    )
    x_sf = torch.empty(
        (num_tokens, hidden_size // 16), dtype=torch.uint8, device=device
    )

    prepare_megamoe_nvfp4_with_norm(
        hidden_states,
        norm_weight,
        1e-5,
        1.0,
        x_packed,
        x_sf,
    )

    tail_len = num_tokens - tail_start
    ref_packed = torch.empty(
        (tail_len, hidden_size // 2), dtype=torch.uint8, device=device
    )
    ref_sf = torch.empty(
        (tail_len, hidden_size // 16), dtype=torch.uint8, device=device
    )

    prepare_megamoe_nvfp4_with_norm(
        hidden_states[tail_start:].contiguous(),
        norm_weight,
        1e-5,
        1.0,
        ref_packed,
        ref_sf,
    )

    torch.testing.assert_close(x_packed[tail_start:], ref_packed, atol=0, rtol=0)
    torch.testing.assert_close(x_sf[tail_start:], ref_sf, atol=0, rtol=0)
