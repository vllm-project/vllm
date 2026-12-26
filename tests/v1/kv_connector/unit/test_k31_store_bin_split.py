# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K31 opt-in VLLM_K31_STORE_BIN_SPLIT: Store values split into bin-exact parts
must cover exactly the unsplit value's bytes, in order, and be addressed by
distinct part keys that lookups require together."""

import ctypes

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import layout as L
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_cache_interface import AttentionSpec


def _bin_exact(size: int) -> bool:
    units = size // 64
    if size % 64:
        return False
    if units < 8:
        return True
    step = 1 << (units.bit_length() - 1 - 3)
    return units % step == 0


@pytest.mark.parametrize(
    "size", [15_826_944, 171_835_392, 20_971_520, 7_471_104, 98_304, 1_000_000]
)
def test_split_sizes_are_bins(size):
    parts = L.k31_bin_split_sizes(size)
    assert sum(parts) == size
    assert _bin_exact(parts[0]) or len(parts) == 1
    if len(parts) == 2:
        assert parts[1] < parts[0] / 7


def test_cut_regions_covers_in_order():
    regions = [(1000, 7, 300), (5000, 7, 100), (9000, 7, 50)]
    parts = L.k31_cut_regions(regions, [320, 130])
    flat = [(b, n) for bases, _, sizes in parts for b, n in zip(bases, sizes)]
    assert flat == [(1000, 300), (5000, 20), (5020, 80), (9000, 50)]
    assert all(st == 7 for _, strides, _ in parts for st in strides)


def _layout(monkeypatch, split: str, cls=L.HeadMajorStoreLayout):
    monkeypatch.setattr(L, "_K31_BIN_SPLIT", split)
    num_blocks, block, heads, head_size, layers = 3, 64, 4, 7, 3
    spec = AttentionSpec(
        block_size=block, num_kv_heads=heads, head_size=head_size, dtype=torch.float16
    )
    md = L.KeyMetadata("m", 0, 0, 0, (0, 1), store_namespace="@ns")
    lay = cls(
        md,
        block,
        block,
        local_tp_size=1,
        store_tp_size=2,
        tp_rank=0,
        store_chunk_size=block,
        layer_specs=(spec,) * layers,
    )
    content = spec.state_content_size_bytes
    if cls is L.TokenMajorStoreLayout:
        caches = [
            torch.randint(
                0, 255, (num_blocks, block, heads, content), dtype=torch.uint8
            ).permute(0, 2, 1, 3)
            for _ in range(layers)
        ]
    else:
        caches = [
            torch.randint(
                0, 255, (num_blocks, heads, block, content), dtype=torch.uint8
            )
            for _ in range(layers)
        ]
    lay.register_kv_caches(caches, num_blocks)
    return lay, caches


def _bytes(addrs, sizes):
    return b"".join(ctypes.string_at(a, n) for a, n in zip(addrs, sizes))


@pytest.mark.parametrize(
    "cls", [L.HeadMajorStoreLayout, L.TokenMajorStoreLayout], ids=lambda c: c.__name__
)
def test_parts_cover_unsplit_value(monkeypatch, cls):
    base, caches = _layout(monkeypatch, "", cls)
    split, caches2 = _layout(monkeypatch, "attention", cls)
    assert base._k31_parts == 1 and split._k31_parts == 2
    for c_old, c_new in zip(caches, caches2):
        c_new.copy_(c_old)
    hb = BlockHash(b"\x01" * 4)
    for shard in base.local_shard_ids:
        a0, s0, _ = base.prepare_values([(0, 64)], [2], [shard])
        want = _bytes(a0[0], s0[0])
        vids = [v for v in split.local_shard_ids if v // 2 == shard]
        assert len(vids) == 2
        a1, s1, _ = split.prepare_values([(0, 64)] * 2, [2], vids)
        got = b"".join(_bytes(a, s) for a, s in zip(a1, s1))
        # Same bytes, same order, from the twin caches.
        assert got == want
        assert _bin_exact(sum(s1[0]))
        keys = {split.key_for(v, hb) for v in vids}
        assert len(keys) == 2 and all("@part:" in k for k in keys)
        assert all(k.rsplit("@", 1)[-1] == hb.hex() for k in keys)
    # Lookups need every part of every shard.
    assert len(split.lookup_key_prefixes([(0, 0, 0)])) == 2 * len(
        base.lookup_key_prefixes([(0, 0, 0)])
    )


def test_split_off_is_byte_identical(monkeypatch):
    lay, _ = _layout(monkeypatch, "0")
    assert lay._k31_parts == 1
    assert lay.local_shard_ids == lay.store_shard_ids
    assert "@part:" not in lay.key_for(lay.local_shard_ids[0], BlockHash(b"\x02" * 4))
    assert L.k31_bin_split_tag("attention") == ""
