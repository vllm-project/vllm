# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused MiMo-V2 RoPE + value scale + KV-cache update matches the unfused
path it replaces: ``RotaryEmbedding``, ``v * scale``, ``reshape_and_cache_flash``.
"""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="MiMo-V2 RoPE + KV fusion is ROCm only"
)

HEAD_SIZE, HEAD_SIZE_V, VALUE_SCALE = 192, 128, 0.707


def _new_cache(num_blocks, block_size, num_kv_heads):
    # Unified-attention layout: K and V are strided views of one buffer.
    cache = torch.zeros(
        num_blocks,
        num_kv_heads,
        block_size,
        HEAD_SIZE + HEAD_SIZE_V,
        dtype=torch.uint8,
        device="cuda",
    )
    views = cache.transpose(1, 2)
    return views[..., :HEAD_SIZE], views[..., HEAD_SIZE:]


@pytest.mark.parametrize("num_heads,num_kv_heads", [(16, 1), (16, 2), (32, 4)])
@pytest.mark.parametrize("num_tokens", [1, 17, 300])
@pytest.mark.parametrize("rope_theta", [1e4, 1e7])
@pytest.mark.parametrize("block_size", [16, 64])
@torch.inference_mode()
def test_matches_unfused_path(
    default_vllm_config, num_heads, num_kv_heads, num_tokens, rope_theta, block_size
):
    from vllm.models.mimo_v2.amd.rope_kv import rope_and_kv_cache_update

    torch.manual_seed(0)
    torch.set_default_device("cuda")
    num_blocks = 32
    rope = get_rope(
        head_size=HEAD_SIZE,
        max_position=16384,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": rope_theta,
            "partial_rotary_factor": 0.334,
        },
        dtype=torch.bfloat16,
    )
    q = torch.randn(num_tokens, num_heads, HEAD_SIZE, dtype=torch.bfloat16) * 2
    k = torch.randn(num_tokens, num_kv_heads, HEAD_SIZE, dtype=torch.bfloat16) * 2
    v = torch.randn(num_tokens, num_kv_heads, HEAD_SIZE_V, dtype=torch.bfloat16) * 2
    positions = torch.randint(0, 8000, (num_tokens,), dtype=torch.int64)
    slots = torch.randperm(num_blocks * block_size)[:num_tokens].to(torch.int64)
    slots[::7] = -1  # padding rows must not write
    k_scale = torch.tensor([0.9], dtype=torch.float32)
    v_scale = torch.tensor([0.6], dtype=torch.float32)
    fp8 = current_platform.fp8_dtype()

    ref_k_cache, ref_v_cache = _new_cache(num_blocks, block_size, num_kv_heads)
    q_ref, k_ref = rope(positions, q.flatten(1).clone(), k.flatten(1).clone())
    ops.reshape_and_cache_flash(
        k_ref.view_as(k),
        v * VALUE_SCALE,
        ref_k_cache,
        ref_v_cache,
        slots,
        "fp8_e4m3",
        k_scale,
        v_scale,
    )

    k_cache, v_cache = _new_cache(num_blocks, block_size, num_kv_heads)
    q_out = rope_and_kv_cache_update(
        q,
        k,
        v,
        positions,
        rope.cos_sin_cache,
        k_cache.view(fp8),
        v_cache.view(fp8),
        slots,
        k_scale,
        v_scale,
        VALUE_SCALE,
    )

    # The fused kernel rotates in fp32 and rounds once; the unfused path rounds
    # both products to bf16 before the subtraction, which costs up to ~0.05 on
    # inputs of this magnitude where the rotation cancels. After fp8
    # quantization a K element can therefore land one step away (an e4m3 step
    # is at most 12.5%).
    torch.testing.assert_close(q_out, q_ref.view_as(q_out), rtol=2**-7, atol=0.05)
    torch.testing.assert_close(
        k_cache.view(fp8).float() * k_scale,
        ref_k_cache.view(fp8).float() * k_scale,
        rtol=0.125,
        atol=0.05,
    )
    # V has no rotation: the cache bytes are identical.
    assert torch.equal(v_cache, ref_v_cache)
