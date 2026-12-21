# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

HEAD_SIZE = 64
NUM_KV_HEADS = 2
BLOCK_SIZE = 16
SCALE_BYTES = 4  # float32 scale stored inline after each head's data
CONTENT_SIZE = 2 * (HEAD_SIZE + SCALE_BYTES)
K_SCALE_OFFSET_F32 = HEAD_SIZE // SCALE_BYTES
V_SCALE_OFFSET_F32 = (HEAD_SIZE + SCALE_BYTES + HEAD_SIZE) // SCALE_BYTES


def _make_impl() -> TritonAttentionImpl:
    return TritonAttentionImpl(
        num_heads=4,
        head_size=HEAD_SIZE,
        scale=1.0 / 8.0,
        num_kv_heads=NUM_KV_HEADS,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="int8_per_token_head",
    )


def _alloc_kv(num_blocks: int) -> torch.Tensor:
    return torch.zeros(
        (num_blocks, NUM_KV_HEADS, BLOCK_SIZE, CONTENT_SIZE), dtype=torch.int8
    )


def test_scale_caches_follow_kv_cache_rebind():
    impl = _make_impl()
    kv_old = _alloc_kv(4)
    kv_new = _alloc_kv(8)

    impl._ensure_scale_caches(kv_old)
    impl._ensure_scale_caches(kv_new)

    assert impl._k_scale_cache is not None
    assert impl._v_scale_cache is not None
    assert impl._k_scale_cache.shape == (8, BLOCK_SIZE, NUM_KV_HEADS)
    assert impl._v_scale_cache.shape == (8, BLOCK_SIZE, NUM_KV_HEADS)
    assert (
        impl._k_scale_cache.untyped_storage().data_ptr()
        == kv_new.untyped_storage().data_ptr()
    )
    assert (
        impl._v_scale_cache.untyped_storage().data_ptr()
        == kv_new.untyped_storage().data_ptr()
    )

    impl._k_scale_cache[0, 0, 0] = 3.5
    impl._v_scale_cache[0, 0, 0] = -2.25
    kv_new_f32 = kv_new.view(torch.float32)
    assert kv_new_f32[0, 0, 0, K_SCALE_OFFSET_F32].item() == 3.5
    assert kv_new_f32[0, 0, 0, V_SCALE_OFFSET_F32].item() == -2.25


def test_scale_caches_follow_kv_cache_layout_change():
    impl = _make_impl()
    backing = _alloc_kv(16)
    kv_small = backing[:8]

    impl._ensure_scale_caches(kv_small)
    assert impl._k_scale_cache.shape == (8, BLOCK_SIZE, NUM_KV_HEADS)

    impl._ensure_scale_caches(backing)
    assert impl._k_scale_cache.shape == (16, BLOCK_SIZE, NUM_KV_HEADS)
    assert (
        impl._k_scale_cache.untyped_storage().data_ptr()
        == backing.untyped_storage().data_ptr()
    )
    assert impl._k_scale_cache.stride() == (4352 // 4, 136 // 4, 2176 // 4)

    # Same storage, shape and offset as `backing`, but NHD physical strides.
    kv_nhd = torch.as_strided(backing, backing.shape, (4352, 136, 272, 1))
    impl._ensure_scale_caches(kv_nhd)
    assert impl._k_scale_cache.stride() == (4352 // 4, 272 // 4, 136 // 4)
    assert impl._v_scale_cache.stride() == (4352 // 4, 272 // 4, 136 // 4)


def test_scale_caches_reused_for_same_kv_cache():
    impl = _make_impl()
    kv_cache = _alloc_kv(4)

    impl._ensure_scale_caches(kv_cache)
    k_scale = impl._k_scale_cache
    v_scale = impl._v_scale_cache

    impl._ensure_scale_caches(kv_cache)
    assert impl._k_scale_cache is k_scale
    assert impl._v_scale_cache is v_scale
