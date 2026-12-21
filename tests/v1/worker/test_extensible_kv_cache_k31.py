# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K3.1 dev adaptations of the extensible KV cache (CPU only): slot-packed tensors
(``KVCacheTensor.num_blocks`` = S x pool blocks) and the capture block bound."""

from types import SimpleNamespace

from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker import extensible_kv_cache as ekv
from vllm.v1.worker.extensible_kv_cache import ExtensibleKVCache

CAP = 64
POOL_STRIDE = 4096


def _cache(size: int) -> ExtensibleKVCache:
    kv = object.__new__(ExtensibleKVCache)
    kv.capacity_blocks = CAP
    kv.size = size
    return kv


def _tensors() -> list[KVCacheTensor]:
    size = CAP * POOL_STRIDE
    return [
        # unpacked attention tensor: one block per pool block
        KVCacheTensor(size=size, layers=["a.0", "a.1"], layer_stride=1024,
                      block_stride=POOL_STRIDE, offset=0),
        # packed state group: 4 slots per pool block
        KVCacheTensor(size=size, layers=["s.0"], layer_stride=256,
                      block_stride=POOL_STRIDE // 4, offset=2048, num_blocks=CAP * 4),
    ]


def test_packed_tensor_pool_stride_matches_the_pool():
    kv = _cache(CAP * POOL_STRIDE)
    offsets, strides = kv._segments(_tensors(), KVCacheLayout.BLHNC)
    assert offsets == [0] and strides == [POOL_STRIDE]
    assert [kv._pool_slots(t) for t in _tensors()] == [1, 4]


def test_committed_tensors_scale_packed_block_counts():
    kv = _cache(CAP * POOL_STRIDE)
    kv.bytes_per_block = POOL_STRIDE
    cfg = KVCacheConfig(num_blocks=CAP, kv_cache_tensors=_tensors(), kv_cache_groups=[])
    out = kv.committed_kv_cache_tensors(cfg, KVCacheLayout.BLHNC, 10)
    assert [t.num_blocks for t in out] == [None, 40]
    assert all(t.size == 10 * POOL_STRIDE for t in out)


def test_shrink_scales_packed_block_counts(monkeypatch):
    import vllm.v1.core.kv_cache_config_builder as b
    from vllm.v1.core.kv_cache_planning import shrink_kv_cache_configs

    monkeypatch.setattr(b, "get_kv_cache_config_builder", lambda cfg: None)

    cfg = KVCacheConfig(num_blocks=CAP, kv_cache_tensors=_tensors(), kv_cache_groups=[])
    shrink_kv_cache_configs(SimpleNamespace(), [cfg], 16)
    assert cfg.num_blocks == 16
    assert [t.num_blocks for t in cfg.kv_cache_tensors] == [None, 64]
    assert all(t.size == 16 * POOL_STRIDE for t in cfg.kv_cache_tensors)


def test_addressable_blocks_bounds_only_while_extensible():
    assert ekv.addressable_kv_blocks(500) == 500
    kv = SimpleNamespace(num_committed_blocks=7)
    old, ekv._ACTIVE_KV_CACHE = ekv._ACTIVE_KV_CACHE, kv
    try:
        assert ekv.addressable_kv_blocks(500) == 7
        kv.num_committed_blocks = 0
        assert ekv.addressable_kv_blocks(500) == 1
    finally:
        ekv._ACTIVE_KV_CACHE = old
