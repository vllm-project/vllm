# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Extensible KV cache with slot-packed tensors (CPU only): a tensor whose group
packs S blocks into each pool block (`KVCacheTensor.blocks_per_pool_block`)
keeps addressing S x the committed (or shrunk) pool blocks."""

from types import SimpleNamespace

import vllm.v1.core.kv_cache_planning as planning
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor
from vllm.v1.kv_cache_layout import KVCacheLayout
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
        KVCacheTensor(
            size=size,
            layers=["a.0", "a.1"],
            layer_stride=1024,
            block_stride=POOL_STRIDE,
            offset=0,
        ),
        # packed state group: 4 slots per pool block
        KVCacheTensor(
            size=size,
            layers=["s.0"],
            layer_stride=256,
            block_stride=POOL_STRIDE // 4,
            offset=2048,
            blocks_per_pool_block=4,
        ),
    ]


def test_packed_tensor_pool_stride_matches_the_pool():
    kv = _cache(CAP * POOL_STRIDE)
    offsets, strides = kv._segments(_tensors(), KVCacheLayout.BLHNC)
    assert offsets == [0] and strides == [POOL_STRIDE]


def test_committed_tensors_address_slots_of_committed_blocks():
    kv = _cache(CAP * POOL_STRIDE)
    kv.bytes_per_block = POOL_STRIDE
    cfg = KVCacheConfig(num_blocks=CAP, kv_cache_tensors=_tensors(), kv_cache_groups=[])
    out = kv.committed_kv_cache_tensors(cfg, KVCacheLayout.BLHNC, 10)
    assert all(t.size == 10 * POOL_STRIDE for t in out)
    committed = KVCacheConfig(num_blocks=10, kv_cache_tensors=out, kv_cache_groups=[])
    assert [committed.num_blocks_of(t) for t in out] == [10, 40]


def test_shrink_keeps_packed_slots(monkeypatch):
    monkeypatch.setattr(planning, "get_kv_cache_config_builder", lambda cfg: None)
    cfg = KVCacheConfig(num_blocks=CAP, kv_cache_tensors=_tensors(), kv_cache_groups=[])
    planning.shrink_kv_cache_configs(SimpleNamespace(), [cfg], 16)
    assert cfg.num_blocks == 16
    assert [cfg.num_blocks_of(t) for t in cfg.kv_cache_tensors] == [16, 64]
    assert all(t.size == 16 * POOL_STRIDE for t in cfg.kv_cache_tensors)


def test_shrink_skips_fit_check_when_groups_cannot_be_replanned(monkeypatch):
    """Final slot-packed groups the builder refuses (ValueError) must not fail
    the post-warmup shrink; the fit check runs when the builder accepts."""
    monkeypatch.setattr(planning, "get_kv_cache_config_builder", lambda cfg: None)
    checks = []
    monkeypatch.setattr(
        planning,
        "_check_enough_kv_cache_memory",
        lambda *args, **kwargs: checks.append(args[3]),
    )

    def refuse(*args):
        raise ValueError("cannot re-plan final slot-packed groups")

    monkeypatch.setattr(planning, "_pool_bytes_per_block_from_builder", refuse)
    # (KVCacheConfig.__post_init__ reads each group's specs and host residency)
    groups = [SimpleNamespace(kv_cache_specs={}, host_resident=False)]
    cfg = KVCacheConfig(
        num_blocks=CAP, kv_cache_tensors=_tensors(), kv_cache_groups=groups
    )
    planning.shrink_kv_cache_configs(SimpleNamespace(), [cfg], 16)
    assert cfg.num_blocks == 16 and checks == []

    monkeypatch.setattr(
        planning, "_pool_bytes_per_block_from_builder", lambda *a: POOL_STRIDE
    )
    cfg = KVCacheConfig(
        num_blocks=CAP, kv_cache_tensors=_tensors(), kv_cache_groups=groups
    )
    planning.shrink_kv_cache_configs(SimpleNamespace(), [cfg], 16)
    assert checks == [15 * POOL_STRIDE]


def test_bounded_copy_addresses_slot_packed_group_by_slot():
    """A slot-packed group's copy moves slot src to slot dst: its view holds
    S blocks per pool block, so it is not read as split pool blocks."""
    import numpy as np
    import torch

    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
    from vllm.v1.worker.utils import _bounded_copy_views, build_kv_block_copy_groups

    num_pool_blocks, slots, block_size = 4, 2, 16
    view = torch.arange(num_pool_blocks * slots * block_size, dtype=torch.float32)
    view = view.view(num_pool_blocks * slots, block_size)
    groups = build_kv_block_copy_groups(
        [
            SimpleNamespace(
                layer_names=["d.0"],
                block_size=block_size,
                dcp_sharded=False,
                blocks_per_pool_block=slots,
            )
        ],
        {"d.0": view},
        view.device,
    )
    assert list(groups.blocks_per_pool_block) == [slots]
    copy = KVCacheBlockCopy(5, 2, group_id=0, num_tokens=block_size)
    pairs = _bounded_copy_views(groups, num_pool_blocks, [copy])
    assert len(pairs) == 1
    blocks, ids = pairs[0]
    assert blocks.shape[0] == num_pool_blocks * slots
    np.testing.assert_array_equal(ids, [[5], [2]])
    expected = view[5].clone()
    blocks[ids[1]] = blocks[ids[0]]
    assert torch.equal(view[2], expected)
