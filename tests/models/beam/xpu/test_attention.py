# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused K/V insert of Beam's QK-norm + RoPE kernel on XPU writes the
FLASH_ATTN KV cache exactly as the backend's own insert
(`FlashAttentionImpl.do_kv_cache_update`: `reshape_and_cache_flash`) does."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_xpu(), reason="Beam XPU")

DEVICE = "xpu"
HEAD_DIM = 128
# XPU FLASH_ATTN kernel block size (a multiple of 64).
BLOCK_SIZE = 64


def _flash_attn_kv_cache(num_blocks, kv_heads, physical_nhd):
    """A FLASH_ATTN layer cache as the runner builds it: logical
    `[blocks, kv_heads, block_size, 2 * head_dim]` over memory ordered
    `[blocks, block_size, kv_heads, 2 * head_dim]` (NHD) or as the logical
    order (HND)."""
    if physical_nhd:
        phys = torch.zeros(
            num_blocks, BLOCK_SIZE, kv_heads, 2 * HEAD_DIM, device=DEVICE
        ).bfloat16()
        return phys.permute(0, 2, 1, 3)
    return torch.zeros(
        num_blocks, kv_heads, BLOCK_SIZE, 2 * HEAD_DIM, device=DEVICE
    ).bfloat16()


@pytest.mark.parametrize("physical_nhd", [True, False], ids=["NHD", "HND"])
@pytest.mark.parametrize("rotary_dim", [HEAD_DIM, 0], ids=["rope", "nope-ssmax"])
@pytest.mark.parametrize("kv_heads", [8, 4], ids=["tp1", "tp2"])
@pytest.mark.parametrize("rows", [1, 17, 600])
@torch.inference_mode()
def test_fused_kv_insert_matches_reshape_and_cache_flash(
    rows, kv_heads, rotary_dim, physical_nhd
):
    """Beam's attention geometry (6 Q heads per KV head, head 128): the fused
    insert and `reshape_and_cache_flash` of the kernel's K and the raw V give
    the same cache bits, padded slots (-1) included."""
    from vllm import _custom_ops as ops
    from vllm.models.beam import beam_qk_norm_rope

    torch.manual_seed(0)
    sizes = (6 * kv_heads * HEAD_DIM, kv_heads * HEAD_DIM, kv_heads * HEAD_DIM)
    qkv = torch.randn(rows, sum(sizes), device=DEVICE).bfloat16()
    q, k, v = qkv.split(sizes, -1)
    q_weight = torch.randn(HEAD_DIM, device=DEVICE).bfloat16()
    k_weight = torch.randn(HEAD_DIM, device=DEVICE).bfloat16()
    positions = torch.arange(rows, device=DEVICE) * 3 + 5
    cos_sin = (
        torch.randn(3 * rows + 8, rotary_dim, device=DEVICE) if rotary_dim else None
    )
    args = (q, k, q_weight, k_weight, 1e-6, positions, cos_sin, HEAD_DIM, rotary_dim)
    num_blocks = rows // BLOCK_SIZE + 3
    slots = torch.randperm(num_blocks * BLOCK_SIZE, device=DEVICE)[:rows].clone()
    if rows > 1:
        slots[rows // 2] = -1

    fused = _flash_attn_kv_cache(num_blocks, kv_heads, physical_nhd)
    q_fused, k_fused = beam_qk_norm_rope(
        *args, ssmax=not rotary_dim, value=v, kv_cache=fused, slot_mapping=slots
    )

    q_ref, k_ref = beam_qk_norm_rope(*args, ssmax=not rotary_dim)
    reference = _flash_attn_kv_cache(num_blocks, kv_heads, physical_nhd)
    key_cache, value_cache = reference.transpose(1, 2).split(HEAD_DIM, dim=-1)
    scale = torch.ones((), device=DEVICE)
    ops.reshape_and_cache_flash(
        k_ref.view(rows, kv_heads, HEAD_DIM),
        v.reshape(rows, kv_heads, HEAD_DIM),
        key_cache,
        value_cache,
        slots,
        "auto",
        scale,
        scale,
    )
    torch.accelerator.synchronize()
    assert torch.equal(q_fused, q_ref) and torch.equal(k_fused, k_ref)
    assert torch.equal(fused.view(torch.int16), reference.view(torch.int16))
    # The insert wrote every live slot (no all-zero cache by accident).
    assert fused.flatten(1).abs().amax(1).count_nonzero() > 0
