# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for fused MLA KV-cache write and RoPE fused kernel."""

import random

import pytest
import torch

from tests.kernels.allclose_default import get_default_atol, get_default_rtol
from tests.kernels.utils import DEFAULT_OPCHECK_TEST_UTILS, assert_rope_close, opcheck
from vllm import _custom_ops as ops
from vllm import ir
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed


@pytest.fixture
def default_vllm_config(monkeypatch):
    """Enable the AITER triton rope on ROCm for fp16-consistent numerics.

    The fused CUDA kernel runs native fp16 while forward_native upcasts to
    fp32, so on ROCm we route through the AITER triton rope (+rotary_embedding)
    to match. Its env gates are cached at import, hence refresh_env_variables().
    """
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config

    is_rocm = current_platform.is_rocm()
    if is_rocm:
        config = VllmConfig(
            compilation_config=CompilationConfig(custom_ops=["+rotary_embedding"])
        )
    else:
        config = VllmConfig()
    try:
        with monkeypatch.context() as m, set_current_vllm_config(config):
            if is_rocm:
                m.setenv("VLLM_ROCM_USE_AITER", "1")
                m.setenv("VLLM_ROCM_USE_AITER_TRITON_ROPE", "1")
                rocm_aiter_ops.refresh_env_variables()
            yield config
    finally:
        if is_rocm:
            rocm_aiter_ops.refresh_env_variables()


@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16, torch.float])
@pytest.mark.parametrize("is_neox_style", [False, True])
@pytest.mark.parametrize("seq_len", [11, 42])
@pytest.mark.parametrize("qk_rope_head_dim", [64, 128])
@pytest.mark.parametrize("num_q_heads", [128])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@pytest.mark.parametrize("kv_lora_rank", [512])
@pytest.mark.parametrize("num_blocks", [64])
@pytest.mark.parametrize("block_size", [16, 64, 256])
@pytest.mark.parametrize("seed", [0])
@pytest.mark.parametrize(
    "device",
    [f"cuda:{i}" for i in range(1 if torch.accelerator.device_count() == 1 else 2)],
)
@torch.inference_mode()
def test_concat_and_cache_mla_rope_fused(
    default_vllm_config,
    dtype: torch.dtype,
    is_neox_style: bool,
    seq_len: int,
    qk_rope_head_dim: int,
    num_q_heads: int,
    kv_cache_dtype: str,
    kv_lora_rank: int,
    num_blocks: int,
    block_size: int,
    seed: int,
    device: str,
    max_position: int = 8192,
    base: float = 10000,
) -> None:
    set_random_seed(seed)
    torch.set_default_device(device)

    rope = RotaryEmbedding(
        qk_rope_head_dim,
        qk_rope_head_dim,
        max_position,
        base,
        is_neox_style,
        torch.float32,
    )

    rope = rope.to(dtype=dtype, device=torch.get_default_device())

    positions = torch.randint(0, max_position, (seq_len,))

    query = torch.randn(seq_len, num_q_heads, qk_rope_head_dim, dtype=dtype)
    key = torch.randn(seq_len, 1, qk_rope_head_dim + kv_lora_rank, dtype=dtype)

    k_pe = torch.flatten(key[..., :qk_rope_head_dim], start_dim=1).to(device=device)
    kv_c = torch.flatten(key[..., qk_rope_head_dim:], start_dim=1).to(device=device)
    k_pe_orig = k_pe.clone()
    query_orig = query.clone()

    if current_platform.is_rocm():
        # We use forward_hip for the same numerics as the fused custom kernel on ROCm
        # when dtype is FP16. The torch-native implementation implicitly upcasts
        # FP16 x FP16 multiplications to FP32 before downcasting them, which leads
        # to notable output divergences.
        # Clone the tensors because the implementation modifies them in-place.
        # RoPE dispatches through vLLM IR, so pin the reference to AITER.
        with ir.ops.rotary_embedding.set_priority(["aiter", "vllm_c", "native"]):
            ref_q_pe, ref_k_pe = rope.forward_hip(
                positions, query.clone(), k_pe.clone()
            )
    else:
        # NOTE(woosuk): The reference implementation should be executed first
        # because the custom kernel is in-place.
        ref_q_pe, ref_k_pe = rope.forward_native(positions, query, k_pe)
    assert ref_k_pe is not None

    ref_k_pe = torch.flatten(ref_k_pe, start_dim=1).to(device=device)
    ref_k_rope = ref_k_pe[..., :qk_rope_head_dim]

    total_available_slots = num_blocks * block_size
    total_needed_slots = seq_len
    assert total_available_slots >= total_needed_slots, "Not enough kv slots!"

    slot_mapping_lst = random.sample(range(total_available_slots), total_needed_slots)
    slot_mapping = torch.tensor(slot_mapping_lst, dtype=torch.long, device=device)

    entry_size = kv_lora_rank + qk_rope_head_dim

    kv_cache_scale = torch.tensor([0.1], dtype=torch.float32, device=device)

    kv_cache = torch.zeros(
        num_blocks,
        block_size,
        entry_size,
        dtype=torch.uint8 if kv_cache_dtype == "fp8" else dtype,
        device=device,
    )

    ref_temp = torch.zeros(*kv_cache.shape, dtype=dtype, device=device)

    for i in range(seq_len):
        slot = slot_mapping[i].item()
        block_idx = slot // block_size
        block_offset = slot % block_size
        ref_temp[block_idx, block_offset] = torch.cat((kv_c[i], ref_k_rope[i]), -1)

    if kv_cache_dtype == "fp8":
        ref_kv_cache = torch.empty_like(ref_temp, dtype=kv_cache.dtype)
        ops.convert_fp8(
            ref_kv_cache, ref_temp, kv_cache_scale.item(), kv_dtype=kv_cache_dtype
        )
    else:
        ref_kv_cache = ref_temp

    opcheck(
        torch.ops._C_cache_ops.concat_and_cache_mla_rope_fused,
        (
            positions,
            query,
            k_pe,
            kv_c,
            rope.cos_sin_cache,
            is_neox_style,
            slot_mapping,
            kv_cache,
            kv_cache_dtype,
            kv_cache_scale,
        ),
        test_utils=DEFAULT_OPCHECK_TEST_UTILS,
    )

    ops.concat_and_cache_mla_rope_fused(
        positions,
        query,
        k_pe,
        kv_c,
        rope.cos_sin_cache,
        is_neox_style,
        slot_mapping,
        kv_cache,
        kv_cache_dtype,
        kv_cache_scale,
    )

    # On ROCm the AITER Triton rope diverges by up to 2 product-ULPs from the
    # fused kernel, which the default tolerance misses at the rare
    # catastrophic-cancellation elements. In the fp8 cache that can round to
    # the neighboring e4m3 value, up to 12.5% apart.
    rocm_bf16 = current_platform.is_rocm() and dtype == torch.bfloat16
    if kv_cache_dtype == "fp8":
        result_temp = torch.empty_like(kv_cache, dtype=torch.float16)
        ops.convert_fp8(
            result_temp,
            kv_cache.contiguous(),
            kv_cache_scale.item(),
            kv_dtype=kv_cache_dtype,
        )
        expected_temp = torch.empty_like(ref_kv_cache, dtype=torch.float16)
        ops.convert_fp8(
            expected_temp, ref_kv_cache, kv_cache_scale.item(), kv_dtype=kv_cache_dtype
        )
        torch.testing.assert_close(
            result_temp,
            expected_temp,
            atol=0.004 if rocm_bf16 else 0.001,
            rtol=0.15 if current_platform.is_rocm() else 0.1,
        )
    elif current_platform.is_rocm() and dtype in (torch.half, torch.bfloat16):
        # gather the rope region of the cache back to token order
        block_idx = slot_mapping // block_size
        block_offset = slot_mapping % block_size
        fused_k_rope = kv_cache[block_idx, block_offset, kv_lora_rank:]
        assert_rope_close(
            fused_k_rope,
            k_pe_orig,
            positions,
            rope.cos_sin_cache,
            qk_rope_head_dim,
            is_neox_style,
            torch.finfo(dtype).eps,
        )
        # the nope region is a byte-exact copy
        torch.testing.assert_close(
            kv_cache[..., :kv_lora_rank], ref_kv_cache[..., :kv_lora_rank]
        )
    else:
        torch.testing.assert_close(kv_cache, ref_kv_cache)

    if current_platform.is_rocm() and dtype in (torch.half, torch.bfloat16):
        assert_rope_close(
            query,
            query_orig,
            positions,
            rope.cos_sin_cache,
            qk_rope_head_dim,
            is_neox_style,
            torch.finfo(dtype).eps,
        )
    else:
        torch.testing.assert_close(
            query,
            ref_q_pe,
            atol=get_default_atol(query),
            rtol=get_default_rtol(query),
        )


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm AITER")
def test_aiter_rotary_embedding_fp32_cache_with_bf16_query(default_vllm_config):
    """AITER Triton RoPE accepts FP32 tables with BF16 query and key."""
    set_random_seed(0)
    rope = RotaryEmbedding(64, 64, 128, 10000.0, False, torch.float32)
    table = torch.randn(128, 64, dtype=torch.float32, device="cuda")
    rope.cos_sin_cache = table
    saved_table = table.clone()
    positions = torch.arange(17, device="cuda")
    query = torch.randn(17, 128, dtype=torch.bfloat16, device="cuda")
    key = torch.randn(17, 64, dtype=torch.bfloat16, device="cuda")

    with ir.ops.rotary_embedding.set_priority(["aiter", "vllm_c", "native"]):
        impl = ir.ops.rotary_embedding.dispatch(positions, query, key, 64, table, False)
        assert impl.provider == "aiter"
        out_query, out_key = rope.forward_hip(positions, query.clone(), key.clone())
    assert out_key is not None
    eps = torch.finfo(torch.bfloat16).eps
    assert_rope_close(out_query, query, positions, saved_table, 64, False, eps)
    assert_rope_close(out_key, key, positions, saved_table, 64, False, eps)
    assert out_query.dtype == torch.bfloat16
    assert out_key.dtype == torch.bfloat16
    assert rope.cos_sin_cache is table
    assert rope.cos_sin_cache.dtype == torch.float32
    assert torch.equal(table, saved_table)


@pytest.mark.parametrize("is_neox_style", [False, True])
@torch.inference_mode()
def test_concat_and_cache_mla_rope_fused_skips_only_store_for_slot_minus_one(
    default_vllm_config, is_neox_style: bool
) -> None:
    """Tokens with slot -1 still get RoPE on q_pe and k_pe.

    Under DCP, a rank's slot mapping is -1 for tokens whose KV is on another
    rank. The rank still computes attention for those tokens' queries, so only
    the cache store may be skipped.
    """
    set_random_seed(0)
    torch.set_default_device("cuda:0")
    num_tokens, num_heads, rope_dim, kv_lora_rank = 8, 16, 64, 512

    rope = RotaryEmbedding(rope_dim, rope_dim, 8192, 10000, is_neox_style, torch.float)
    positions = torch.randint(0, 8192, (num_tokens,))
    q_pe = torch.randn(num_tokens, num_heads, rope_dim)
    k_pe = torch.randn(num_tokens, rope_dim)
    kv_c = torch.randn(num_tokens, kv_lora_rank)
    # Even tokens own slot i of block 0; odd tokens are stored on another rank.
    slot_mapping = torch.tensor([i if i % 2 == 0 else -1 for i in range(num_tokens)])

    ref_rope = rope.forward_hip if current_platform.is_rocm() else rope.forward_native
    ref_q_pe, ref_k_pe = ref_rope(positions, q_pe.clone(), k_pe.clone())
    assert ref_k_pe is not None
    ref_k_pe = ref_k_pe.flatten(start_dim=1)

    kv_cache = torch.zeros(1, 16, kv_lora_rank + rope_dim)
    ref_kv_cache = torch.zeros_like(kv_cache)
    for i in range(0, num_tokens, 2):
        ref_kv_cache[0, i] = torch.cat((kv_c[i], ref_k_pe[i]))

    ops.concat_and_cache_mla_rope_fused(
        positions,
        q_pe,
        k_pe,
        kv_c,
        rope.cos_sin_cache,
        is_neox_style,
        slot_mapping,
        kv_cache,
        "auto",
        torch.tensor([1.0]),
    )

    torch.testing.assert_close(q_pe, ref_q_pe)
    torch.testing.assert_close(k_pe, ref_k_pe)
    torch.testing.assert_close(kv_cache, ref_kv_cache)
