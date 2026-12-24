# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for TritonAttentionImpl per-token-head KV scale view caching."""

import weakref
from typing import Any

import pytest
import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
)
from vllm.v1.kv_cache_interface import KVCacheLayerConfig
from vllm.v1.worker.utils import clear_layer_kv_caches

NUM_HEADS = 4
NUM_KV_HEADS = 2
HEAD_SIZE = 64
BLOCK_SIZE = 16
SCALE_PAD = 4  # sizeof(float32) // sizeof(int8)
PADDED_HEAD_SIZE = HEAD_SIZE + SCALE_PAD
CONTENT_SIZE = 2 * PADDED_HEAD_SIZE


class _DummyTritonLayer(AttentionLayerBase):
    def __init__(self, impl: TritonAttentionImpl) -> None:
        self.impl = impl
        self.kv_cache: torch.Tensor | list[torch.Tensor] = []

    def get_attn_backend(self) -> type[AttentionBackend]:
        return TritonAttentionBackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig | None:
        return None


def _make_impl(*, set_kv_ptr_range: bool = False) -> TritonAttentionImpl:
    impl = TritonAttentionImpl(
        num_heads=NUM_HEADS,
        head_size=HEAD_SIZE,
        scale=HEAD_SIZE**-0.5,
        num_kv_heads=NUM_KV_HEADS,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="int8_per_token_head",
    )
    if set_kv_ptr_range:
        impl._set_kv_ptr_range = True
    return impl


def _make_kv_cache(num_blocks: int = 4, layout: str = "HND") -> torch.Tensor:
    if layout == "HND":
        return torch.zeros(
            (num_blocks, NUM_KV_HEADS, BLOCK_SIZE, CONTENT_SIZE),
            dtype=torch.int8,
        )
    assert layout == "NHD"
    physical = torch.zeros(
        (num_blocks, BLOCK_SIZE, NUM_KV_HEADS, CONTENT_SIZE),
        dtype=torch.int8,
    )
    return physical.transpose(1, 2)


def _read_inline_scale(
    kv_cache: torch.Tensor,
    block: int,
    head: int,
    slot: int,
    *,
    is_value: bool,
) -> float:
    start = (PADDED_HEAD_SIZE + HEAD_SIZE) if is_value else HEAD_SIZE
    scale_bytes = kv_cache[block, head, slot, start : start + SCALE_PAD].contiguous()
    return float(scale_bytes.view(torch.float32).item())


def _ptr_range(view: Any) -> int:
    return int(view.ptr_range())


@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_scale_caches_alias_inline_scales_and_are_reused(layout: str) -> None:
    impl = _make_impl()
    kv_cache = _make_kv_cache(num_blocks=4, layout=layout)

    impl._pth_key_value_caches(kv_cache)
    k_scales = impl._k_scale_cache
    v_scales = impl._v_scale_cache
    assert k_scales is not None and v_scales is not None
    assert k_scales.shape == (4, BLOCK_SIZE, NUM_KV_HEADS)
    assert v_scales.shape == (4, BLOCK_SIZE, NUM_KV_HEADS)

    k_scales[2, 5, 1] = 3.5
    v_scales[2, 5, 1] = -2.25
    assert _read_inline_scale(kv_cache, 2, 1, 5, is_value=False) == 3.5
    assert _read_inline_scale(kv_cache, 2, 1, 5, is_value=True) == -2.25

    impl._pth_key_value_caches(kv_cache)
    assert impl._k_scale_cache is k_scales
    assert impl._v_scale_cache is v_scales


def test_scale_caches_refresh_on_kv_cache_rebind_and_resize() -> None:
    impl = _make_impl(set_kv_ptr_range=True)
    layer = _DummyTritonLayer(impl)

    first = _make_kv_cache(num_blocks=4)
    layer.bind_kv_cache(first)
    impl._pth_key_value_caches(layer.kv_cache)
    k_first = impl._k_scale_cache
    assert k_first is not None

    # Rebind to a newly allocated tensor (e.g. defragmented extend_kv_cache).
    second = _make_kv_cache(num_blocks=8)
    layer.bind_kv_cache(second)
    impl._pth_key_value_caches(layer.kv_cache)
    assert impl._k_scale_cache is not k_first
    assert impl._k_scale_cache is not None and impl._v_scale_cache is not None
    assert impl._k_scale_cache.shape == (8, BLOCK_SIZE, NUM_KV_HEADS)
    impl._k_scale_cache[7, 3, 1] = 4.75
    impl._v_scale_cache[7, 3, 1] = -1.5
    assert _read_inline_scale(second, 7, 1, 3, is_value=False) == 4.75
    assert _read_inline_scale(second, 7, 1, 3, is_value=True) == -1.5
    assert int(first.abs().max().item()) == 0
    full_ptr_range = _ptr_range(impl._k_scale_cache)

    # Rebind to a same-address prefix view (e.g. in-place extend_kv_cache shrink).
    shrunk = second[:6]
    assert shrunk.data_ptr() == second.data_ptr()
    layer.bind_kv_cache(shrunk)
    impl._pth_key_value_caches(layer.kv_cache)
    assert impl._k_scale_cache.shape == (6, BLOCK_SIZE, NUM_KV_HEADS)
    assert _ptr_range(impl._k_scale_cache) < full_ptr_range

    # In-place storage replacement via Tensor.set_().
    replacement = _make_kv_cache(num_blocks=6)
    shrunk.set_(
        replacement.untyped_storage(),
        0,
        replacement.shape,
        replacement.stride(),
    )
    impl._pth_key_value_caches(layer.kv_cache)
    impl._k_scale_cache[5, 0, 0] = 6.25
    assert _read_inline_scale(replacement, 5, 0, 0, is_value=False) == 6.25


def test_clear_layer_kv_caches_drops_scale_views() -> None:
    impl = _make_impl()
    layer = _DummyTritonLayer(impl)
    kv_cache = _make_kv_cache(num_blocks=4)
    layer.bind_kv_cache(kv_cache)
    impl._pth_key_value_caches(layer.kv_cache)
    kv_cache_ref = weakref.ref(kv_cache)
    del kv_cache

    clear_layer_kv_caches([layer])

    assert impl._k_scale_cache is None
    assert impl._v_scale_cache is None
    assert impl._scale_cache_key is None
    assert kv_cache_ref() is None
