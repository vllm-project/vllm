# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Mooncake Store payload layouts."""

import ctypes
import os
import random
from collections.abc import Iterable, Sequence
from dataclasses import replace

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (  # noqa: E501
    AttentionStoreLayout,
    HeadMajorStoreLayout,
    KeyMetadata,
    LayerRangeObjects,
    MambaStoreLayout,
    RankLocalStoreLayout,
    TokenMajorStoreLayout,
)
from vllm.model_executor.layers.mamba.mamba_utils import get_conv_state_layout
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_cache_layout import KVCacheLayout

BLOCK_SIZE = 128


@pytest.fixture(autouse=True)
def _reset_conv_state_layout_cache():
    get_conv_state_layout.cache_clear()
    yield
    get_conv_state_layout.cache_clear()


def _attention_specs(
    num_layers: int, block_size: int, local_heads: int, content_size: int = 4
):
    from vllm.v1.kv_cache_interface import AttentionSpec

    return tuple(
        AttentionSpec(
            block_size=block_size,
            num_kv_heads=local_heads,
            head_size=content_size // 2,
            dtype=torch.float16,
        )
        for _ in range(num_layers)
    )


def _make_state_store_layout(
    spec, *, local_tp_size: int, tp_rank: int
) -> tuple[MambaStoreLayout, torch.Tensor]:
    tensor = torch.empty((2, 1, 1, spec.state_content_size_bytes), dtype=torch.uint8)
    metadata = KeyMetadata(
        "test-model",
        tp_rank,
        0,
        0,
        (0, 1),
        group_id=1,
        store_namespace="@store_tp:4@store_format:mamba_state@store_schema:test",
    )
    layout = MambaStoreLayout(
        metadata,
        block_size=16,
        hash_block_size=16,
        local_tp_size=local_tp_size,
        store_tp_size=4,
        tp_rank=tp_rank,
        layer_specs=(spec,),
    )
    layout.register_kv_caches([tensor], 2)
    return layout, tensor


def _make_gdn_store_layout(
    *, local_tp_size: int, tp_rank: int
) -> tuple[MambaStoreLayout, torch.Tensor]:
    from tests.v1.kv_connector.unit.utils import gdn_spec
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

    local_factor = 4 // local_tp_size
    conv_shape = (6 * local_factor, 3)
    if os.environ.get("VLLM_SSM_CONV_STATE_LAYOUT") == "SD":
        conv_shape = conv_shape[::-1]
    spec = gdn_spec(
        block_size=16,
        shapes=(conv_shape, (local_factor, 2, 2)),
        conv_dim=int(conv_shape[0] == 3),
        dtypes=(torch.uint8, torch.uint8),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    return _make_state_store_layout(spec, local_tp_size=local_tp_size, tp_rank=tp_rank)


def _make_mamba2_store_layout(
    *, local_tp_size: int, tp_rank: int
) -> tuple[MambaStoreLayout, torch.Tensor]:
    from tests.v1.kv_connector.unit.utils import mamba2_spec
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

    local_heads = 4 // local_tp_size
    effective_groups = local_tp_size
    conv_shape = ((8 + 2 * effective_groups * 2) // local_tp_size, 3)
    if os.environ.get("VLLM_SSM_CONV_STATE_LAYOUT") == "SD":
        conv_shape = conv_shape[::-1]
    spec = mamba2_spec(
        block_size=16,
        shapes=(
            conv_shape,
            (local_heads, 2, 2),
        ),
        conv_dim=int(conv_shape[0] == 3),
        dtypes=(torch.uint8, torch.uint8),
        mamba_type=MambaAttentionBackendEnum.MAMBA2,
    )
    return _make_state_store_layout(spec, local_tp_size=local_tp_size, tp_rank=tp_rank)


def _descriptors_for_block(
    layout: MambaStoreLayout, shard_id: int
) -> tuple[list[int], list[int]]:
    addrs, sizes, _ = layout.prepare_values([(0, layout.block_size)], [0], [shard_id])
    return addrs[0], sizes[0]


def _read_segments(addrs: list[int], sizes: list[int]) -> bytes:
    return b"".join(
        ctypes.string_at(addr, size) for addr, size in zip(addrs, sizes, strict=True)
    )


def test_tp_shared_layout_loads_partial_prefix_from_physical_block():
    metadata = KeyMetadata("test-model", 0, 0, 0, (0, 1))
    layout = HeadMajorStoreLayout(
        metadata,
        16,
        16,
        local_tp_size=2,
        store_tp_size=4,
        tp_rank=0,
        layer_specs=_attention_specs(1, 16, 4),
    )
    tensor = torch.empty((2, 4, 16, 4), dtype=torch.float16)
    layout.register_kv_caches([tensor], 2)
    shard_ids = layout.local_shard_ids

    addrs, sizes, block_ids = layout.prepare_values(
        [(0, 8)] * len(shard_ids), [1], shard_ids
    )

    assert len(addrs) == len(sizes) == len(shard_ids)
    assert block_ids == [1] * len(shard_ids)


def _assert_state_store_round_trip(layout_factory):
    block_hash = BlockHash(b"h")
    for producer_tp, consumer_tp in ((4, 2), (2, 4)):
        stored: dict[int, bytes] = {}
        keys: dict[int, str] = {}
        schemas: set[str] = set()
        for tp_rank in range(producer_tp):
            layout, cache = layout_factory(local_tp_size=producer_tp, tp_rank=tp_rank)
            schemas.add(
                MambaStoreLayout.schema_fingerprint(layout.layer_specs, producer_tp, 4)
            )
            cache.zero_()
            for shard_id in layout.local_shard_ids:
                addrs, sizes = _descriptors_for_block(layout, shard_id)
                for segment_index, (addr, size) in enumerate(
                    zip(addrs, sizes, strict=True)
                ):
                    value = 32 + segment_index * 16
                    if segment_index in (0, 3):
                        value += shard_id
                    ctypes.memset(addr, value, size)
                stored[shard_id] = _read_segments(addrs, sizes)
                keys[shard_id] = layout.key_for(shard_id, block_hash)

        for tp_rank in range(consumer_tp):
            layout, cache = layout_factory(local_tp_size=consumer_tp, tp_rank=tp_rank)
            schemas.add(
                MambaStoreLayout.schema_fingerprint(layout.layer_specs, consumer_tp, 4)
            )
            cache.zero_()
            for shard_id in layout.local_shard_ids:
                assert layout.key_for(shard_id, block_hash) == keys[shard_id]
                addrs, sizes = _descriptors_for_block(layout, shard_id)
                offset = 0
                for addr, size in zip(addrs, sizes, strict=True):
                    ctypes.memmove(addr, stored[shard_id][offset : offset + size], size)
                    offset += size
                assert _read_segments(addrs, sizes) == stored[shard_id]
        assert set(stored) == set(range(4))
        assert len(schemas) == 1


@pytest.mark.parametrize("conv_layout", ["DS", "SD"])
def test_gdn_store_shards_round_trip_in_both_tp_directions(monkeypatch, conv_layout):
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", conv_layout)
    _assert_state_store_round_trip(_make_gdn_store_layout)


@pytest.mark.parametrize("conv_layout", ["DS", "SD"])
def test_mamba2_replicated_groups_round_trip_in_both_tp_directions(
    monkeypatch, conv_layout
):
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", conv_layout)
    _assert_state_store_round_trip(_make_mamba2_store_layout)


@pytest.mark.parametrize(
    ("conv_layout", "sizes", "shard0_offsets", "shard1_offsets"),
    [
        ("DS", [6, 6, 6, 4], [0, 12, 24, 36], [6, 18, 30, 40]),
        (
            "SD",
            [2] * 9 + [4],
            [0, 4, 8, 12, 16, 20, 24, 28, 32, 36],
            [2, 6, 10, 14, 18, 22, 26, 30, 34, 40],
        ),
    ],
)
def test_gdn_store_shard_segments_preserve_projection_boundaries(
    monkeypatch, conv_layout, sizes, shard0_offsets, shard1_offsets
):
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", conv_layout)
    layout, cache = _make_gdn_store_layout(local_tp_size=2, tp_rank=0)

    shard0_addrs, shard0_sizes = _descriptors_for_block(layout, 0)
    shard1_addrs, shard1_sizes = _descriptors_for_block(layout, 1)

    assert shard0_sizes == shard1_sizes == sizes
    assert [addr - cache.data_ptr() for addr in shard0_addrs] == shard0_offsets
    assert [addr - cache.data_ptr() for addr in shard1_addrs] == shard1_offsets


def _layer_names(layers: Iterable[int]) -> list[str]:
    return [f"model.layers.{layer}.self_attn.attn" for layer in layers]


def _range_objects(
    metadata: KeyMetadata,
    layer_ranges: tuple[tuple[int, int], ...],
    layer_range_of: dict[str, int],
) -> LayerRangeObjects:
    """Objects keyed by `layer_ranges`, holding their layers in the order of
    `layer_range_of`."""
    return LayerRangeObjects(
        tuple(replace(metadata, layer_range=r) for r in layer_ranges),
        {
            name: (range_index, position)
            for position, (name, range_index) in enumerate(layer_range_of.items())
        },
    )


def _rank_local_layout(
    caches: Sequence[torch.Tensor],
    num_blocks: int,
    *,
    metadata: KeyMetadata | None = None,
    block_size: int = BLOCK_SIZE,
    hash_block_size: int | None = None,
    layer_ranges: tuple[tuple[int, int], ...] | None = None,
) -> RankLocalStoreLayout:
    """A rank-local layout with `caches[i]` registered as layer `i`: one object
    per range of `layer_ranges`, by default one object keyed by `metadata`."""
    metadata = metadata or KeyMetadata("test-model", 0, 0, 0, (0, len(caches)))
    ranges = layer_ranges or (metadata.layer_range,)
    names = _layer_names(range(len(caches)))
    range_of = {
        name: next(r for r, (start, end) in enumerate(ranges) if start <= layer < end)
        for layer, name in enumerate(names)
    }
    layout = RankLocalStoreLayout(
        block_size,
        hash_block_size or block_size,
        _range_objects(metadata, ranges, range_of),
    )
    layout.register_kv_caches(caches, num_blocks, layer_names=names)
    return layout


def test_rank_local_descriptors_match_reference():
    num_blocks, layer_ranges = 64, ((0, 2), (2, 3), (3, 6))
    caches = [
        torch.zeros(num_blocks, 1, BLOCK_SIZE, 8 + layer, dtype=torch.uint8)
        for layer in range(6)
    ]
    layout = _rank_local_layout(caches, num_blocks, layer_ranges=layer_ranges)
    rng = random.Random(0)
    block_ids = [rng.randrange(num_blocks) for _ in range(300)]
    chunks = [(i * BLOCK_SIZE, (i + 1) * BLOCK_SIZE) for i in range(len(block_ids))]
    shard_ids = [rng.randrange(len(layer_ranges)) for _ in chunks]

    addrs, sizes, selected_blocks = layout.prepare_values(chunks, block_ids, shard_ids)

    for row, (shard_id, block_id) in enumerate(zip(shard_ids, block_ids)):
        layers = caches[slice(*layer_ranges[shard_id])]
        assert addrs[row] == [cache[block_id].data_ptr() for cache in layers]
        assert sizes[row] == [cache[block_id].nbytes for cache in layers]
        assert all(type(addr) is int for addr in addrs[row])
    assert selected_blocks == block_ids


def test_rank_local_descriptors_handle_empty_and_invalid_chunks():
    cache = torch.zeros(4, 1, BLOCK_SIZE, 8, dtype=torch.uint8)
    layout = _rank_local_layout([cache], 4)
    assert layout.prepare_values([], [1, 2, 3], []) == ([], [], [])
    with pytest.raises(AssertionError):
        layout.prepare_values([(0, BLOCK_SIZE + 1)], [0, 1], [0])


def test_rank_local_registers_padded_kernel_blocks_as_one_segment():
    # Merged DSA cache (Kimi K3.1): 64-token kernel blocks of 64 x 788 B, each
    # padded to 50512 B, 17 per manager block, grouped to manager blocks.
    num_blocks, ratio, unit, padded = 4, 17, 64 * 788, 50_512
    raw = torch.zeros(num_blocks * ratio * padded, dtype=torch.uint8)
    cache = raw.as_strided((num_blocks * ratio, 1, 64, 788), (padded, unit, 788, 1))
    layout = _rank_local_layout([cache], num_blocks, block_size=1088)

    # One segment of whole manager blocks, stored up to the last kernel
    # block's data, so a block's put never spills into the next block.
    addrs, sizes, _ = layout.prepare_values([(0, 1088)], [num_blocks - 1], [0])
    assert addrs == [[raw.data_ptr() + (num_blocks - 1) * ratio * padded]]
    assert sizes == [[(ratio - 1) * padded + unit]]


def test_rank_local_splits_interleaved_blocks_per_head():
    # K and V of all blocks in separate planes: a block is not stride-compact.
    num_blocks = 4
    kv = torch.zeros(2, num_blocks, BLOCK_SIZE, 64, dtype=torch.uint8)
    layout = _rank_local_layout([kv.permute(1, 0, 2, 3)], num_blocks)

    addrs, sizes, _ = layout.prepare_values([(0, BLOCK_SIZE)], [1], [0])
    assert addrs == [[kv[0, 1].data_ptr(), kv[1, 1].data_ptr()]]
    assert sizes == [[BLOCK_SIZE * 64] * 2]


def test_rank_local_layout_skips_block_padding():
    """A state padded up to a larger page, like a Mamba state padded to the
    attention page size, is stored without the padding."""
    num_layers, num_blocks, page, state = 2, 3, 64, 40
    # Layer-outermost buffer; each layer views its state at the start of
    # every page.
    raw = torch.zeros(num_layers * num_blocks * page, dtype=torch.int8)
    views = [
        torch.as_strided(
            raw,
            (num_blocks, 1, 1, state),
            (page, state, state, 1),
            layer * num_blocks * page,
        )
        for layer in range(num_layers)
    ]
    layout = _rank_local_layout(views, num_blocks)

    addrs, sizes, _ = layout.prepare_values(
        [(0, BLOCK_SIZE), (BLOCK_SIZE, 2 * BLOCK_SIZE)], [2, 0], [0, 0]
    )
    assert addrs == [
        [view.data_ptr() + 2 * page for view in views],
        [view.data_ptr() for view in views],
    ]
    assert sizes == [[state] * num_layers] * 2


@pytest.mark.parametrize(
    ("slot_bytes", "slots", "segments"),
    [
        (40, (0, 1, 2, 3), 1),  # adjacent layers share one segment
        (64, (0, 1, 2, 3), 2),  # padding between layers is not stored
        (40, (0, 2, 1, 3), 2),  # layers out of order in the buffer
    ],
)
def test_rank_local_layer_ranges_split_a_block_outermost_buffer(
    slot_bytes: int, slots: tuple[int, ...], segments: int
):
    """A block-outermost buffer holds every layer in each block. Each layer
    range stores its layers' bytes in layer order, merging only adjacent
    layers, so its object has the bytes a layer-first buffer stores."""
    num_blocks, num_layers, state_bytes = 3, len(slots), 40
    block_outermost = torch.full(
        (num_blocks * num_layers * slot_bytes,), 255, dtype=torch.uint8
    )
    layer_first = torch.empty(num_layers * num_blocks * state_bytes, dtype=torch.uint8)
    views = []
    for layer, slot in enumerate(slots):
        state = (
            ((torch.arange(num_blocks * state_bytes) + 61 * layer) % 251)
            .to(torch.uint8)
            .view(num_blocks, 1, 1, state_bytes)
        )
        outer = block_outermost.as_strided(
            state.shape,
            (num_layers * slot_bytes, state_bytes, state_bytes, 1),
            slot * slot_bytes,
        )
        inner = layer_first.as_strided(
            state.shape,
            (state_bytes, state_bytes, state_bytes, 1),
            layer * num_blocks * state_bytes,
        )
        outer.copy_(state)
        inner.copy_(state)
        views.append((outer, inner))

    def objects(caches: list[torch.Tensor]) -> list[list[bytes]]:
        layout = _rank_local_layout(
            caches, num_blocks, block_size=16, layer_ranges=((0, 2), (2, 4))
        )
        addrs, sizes, _ = layout.prepare_values([(0, 16), (0, 16)], [1], [0, 1])
        return [
            [ctypes.string_at(a, s) for a, s in zip(row_addrs, row_sizes)]
            for row_addrs, row_sizes in zip(addrs, sizes)
        ]

    split = objects([outer for outer, _ in views])
    expected = objects([inner for _, inner in views])

    assert [len(segs) for segs in split] == [segments, segments]
    assert [b"".join(segs) for segs in split] == [b"".join(s) for s in expected]


_SHARED_LAYOUTS = [
    (KVCacheLayout.LBHNC, HeadMajorStoreLayout),
    (KVCacheLayout.LBNHC, TokenMajorStoreLayout),
    (KVCacheLayout.BLHNC, HeadMajorStoreLayout),
    (KVCacheLayout.BLNHC, TokenMajorStoreLayout),
    (KVCacheLayout.LHBNC, HeadMajorStoreLayout),
    (KVCacheLayout.BHLNC, HeadMajorStoreLayout),
]


def _physical_layer_views(
    layout: KVCacheLayout,
    num_layers: int,
    num_blocks: int,
    num_heads: int,
    block_size: int,
    content_size: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    logical_shape = (num_layers, num_blocks, num_heads, block_size, content_size)
    axis_order = layout.value
    physical = torch.empty(
        tuple(logical_shape[axis] for axis in axis_order), dtype=torch.float16
    )
    logical = physical.permute(tuple(axis_order.index(axis) for axis in range(5)))
    return physical, list(logical.unbind(0))


@pytest.mark.parametrize(
    ("producer_layout", "producer_cls", "consumer_layout", "consumer_cls"),
    [(layout, layout_cls, layout, layout_cls) for layout, layout_cls in _SHARED_LAYOUTS]
    + [
        (
            KVCacheLayout.LBHNC,
            HeadMajorStoreLayout,
            KVCacheLayout.BLHNC,
            HeadMajorStoreLayout,
        ),
        (
            KVCacheLayout.LHBNC,
            HeadMajorStoreLayout,
            KVCacheLayout.BHLNC,
            HeadMajorStoreLayout,
        ),
        (
            KVCacheLayout.LBNHC,
            TokenMajorStoreLayout,
            KVCacheLayout.BLNHC,
            TokenMajorStoreLayout,
        ),
    ],
)
def test_tp_shared_layout_round_trip_across_tp_sizes(
    producer_layout: KVCacheLayout,
    producer_cls,
    consumer_layout: KVCacheLayout,
    consumer_cls,
):
    block_size = 16
    num_layers = 2
    stored: dict[int, bytes] = {}
    producer_layers = []

    for tp_rank in range(4):
        physical, layers = _physical_layer_views(
            producer_layout, num_layers, 1, 2, block_size, 4
        )
        for layer_index, layer in enumerate(layers):
            layer.copy_(
                torch.arange(layer.numel(), dtype=torch.float16).view_as(layer)
                + tp_rank * 1000
                + layer_index * 100
            )
        producer_layers.append(layers)
        metadata = KeyMetadata("test-model", tp_rank, 0, 0, (0, 1))
        layout = producer_cls(
            metadata,
            block_size,
            block_size,
            local_tp_size=4,
            store_tp_size=4,
            tp_rank=tp_rank,
            layer_specs=_attention_specs(num_layers, block_size, 2),
        )
        layout.register_kv_caches(layers, 1)
        addrs, sizes, _ = layout.prepare_values([(0, block_size)], [0], [tp_rank])
        stored[tp_rank] = b"".join(
            ctypes.string_at(addr, size)
            for addr, size in zip(addrs[0], sizes[0], strict=True)
        )

    for tp_rank in range(2):
        physical, layers = _physical_layer_views(
            consumer_layout, num_layers, 1, 4, block_size, 4
        )
        physical.zero_()
        metadata = KeyMetadata("test-model", tp_rank, 0, 0, (0, 1))
        layout = consumer_cls(
            metadata,
            block_size,
            block_size,
            local_tp_size=2,
            store_tp_size=4,
            tp_rank=tp_rank,
            layer_specs=_attention_specs(num_layers, block_size, 4),
        )
        layout.register_kv_caches(layers, 1)
        shard_ids = layout.local_shard_ids
        addrs, sizes, _ = layout.prepare_values(
            [(0, block_size)] * len(shard_ids), [0], shard_ids
        )
        for shard_id, shard_addrs, shard_sizes in zip(
            shard_ids, addrs, sizes, strict=True
        ):
            offset = 0
            for addr, size in zip(shard_addrs, shard_sizes, strict=True):
                ctypes.memmove(addr, stored[shard_id][offset : offset + size], size)
                offset += size

        for layer_index, layer in enumerate(layers):
            expected = torch.cat(
                [
                    rank_layers[layer_index]
                    for rank_layers in producer_layers[tp_rank * 2 : tp_rank * 2 + 2]
                ],
                dim=1,
            )
            torch.testing.assert_close(layer, expected)


@pytest.mark.parametrize("batches", [1, 9], ids=["small_batch", "vectorized"])
def test_tp_shared_layer_ranges_round_trip_across_pp_and_tp_sizes(batches: int):
    """PP=2 x TP=1 stages store one object per layer range and head shard, and
    a PP=1 x TP=2 instance with the same ranges loads them into its layers.
    The ranges hold one and two layers, so its slots differ in length. Batches
    above 16 chunks take the vectorized path."""
    block_size = 16
    layer_ranges = ((0, 1), (1, 3))
    block_hash = BlockHash(b"h")
    stored: dict[str, bytes] = {}
    written: dict[int, torch.Tensor] = {}

    for layer_range in layer_ranges:
        num_layers = layer_range[1] - layer_range[0]
        _, layers = _physical_layer_views(
            KVCacheLayout.LBHNC, num_layers, 1, 4, block_size, 4
        )
        for layer_index, layer in enumerate(layers, start=layer_range[0]):
            layer.copy_(
                torch.arange(layer.numel(), dtype=torch.float16).view_as(layer)
                + layer_index * 300
            )
            written[layer_index] = layer
        metadata = KeyMetadata("test-model", 0, 0, 0, layer_range)
        names = _layer_names(range(*layer_range))
        layout = HeadMajorStoreLayout(
            metadata,
            block_size,
            block_size,
            local_tp_size=1,
            store_tp_size=2,
            tp_rank=0,
            layer_specs=_attention_specs(num_layers, block_size, 4),
            range_objects=_range_objects(
                metadata, (layer_range,), dict.fromkeys(names, 0)
            ),
        )
        layout.register_kv_caches(layers, 1, layer_names=names)
        shard_ids = layout.local_shard_ids
        addrs, sizes, _ = layout.prepare_values(
            [(0, block_size)] * len(shard_ids), [0], shard_ids
        )
        for shard_id, shard_addrs, shard_sizes in zip(
            shard_ids, addrs, sizes, strict=True
        ):
            stored[layout.key_for(shard_id, block_hash)] = _read_segments(
                shard_addrs, shard_sizes
            )

    for tp_rank in range(2):
        physical, layers = _physical_layer_views(
            KVCacheLayout.LBHNC, 3, 1, 2, block_size, 4
        )
        physical.zero_()
        metadata = KeyMetadata("test-model", tp_rank, 0, 0, (0, 1))
        names = _layer_names(range(3))
        layout = HeadMajorStoreLayout(
            metadata,
            block_size,
            block_size,
            local_tp_size=2,
            store_tp_size=2,
            tp_rank=tp_rank,
            layer_specs=_attention_specs(3, block_size, 2),
            range_objects=_range_objects(
                metadata, layer_ranges, dict(zip(names, [0, 1, 1]))
            ),
        )
        layout.register_kv_caches(layers, 1, layer_names=names)
        shard_ids = layout.local_shard_ids * batches
        addrs, sizes, _ = layout.prepare_values(
            [(0, block_size)] * len(shard_ids), [0], shard_ids
        )
        for shard_id, shard_addrs, shard_sizes in zip(
            shard_ids, addrs, sizes, strict=True
        ):
            payload = stored[layout.key_for(shard_id, block_hash)]
            offset = 0
            for addr, size in zip(shard_addrs, shard_sizes, strict=True):
                ctypes.memmove(addr, payload[offset : offset + size], size)
                offset += size
            assert offset == len(payload)

        for layer_index, layer in enumerate(layers):
            heads = slice(tp_rank * 2, tp_rank * 2 + 2)
            torch.testing.assert_close(layer, written[layer_index][:, heads])


@pytest.mark.parametrize(
    ("cache_layout", "layout_cls"),
    [
        (KVCacheLayout.LBHNC, HeadMajorStoreLayout),
        (KVCacheLayout.LBNHC, TokenMajorStoreLayout),
    ],
)
def test_attention_store_layout_round_trip_across_local_block_sizes(
    cache_layout, layout_cls
):
    metadata = KeyMetadata("test-model", 0, 0, 0, (0, 1))
    chunks = [(0, 400), (400, 800)]

    _, (small_cache,) = _physical_layer_views(cache_layout, 1, 2, 2, 400, 4)
    small_cache.copy_(
        torch.arange(small_cache.numel(), dtype=torch.float16).view_as(small_cache)
    )
    small_layout = layout_cls(
        metadata,
        block_size=400,
        hash_block_size=16,
        local_tp_size=1,
        store_tp_size=1,
        tp_rank=0,
        layer_specs=_attention_specs(1, 400, 2),
        store_chunk_size=400,
    )
    small_layout.register_kv_caches([small_cache], num_blocks=2)
    addrs, sizes, _ = small_layout.prepare_values(chunks, [0, 1], [0, 0])
    stored = [_read_segments(a, s) for a, s in zip(addrs, sizes, strict=True)]

    _, (large_cache,) = _physical_layer_views(cache_layout, 1, 1, 2, 800, 4)
    large_cache.zero_()
    large_layout = layout_cls(
        metadata,
        block_size=800,
        hash_block_size=16,
        local_tp_size=1,
        store_tp_size=1,
        tp_rank=0,
        layer_specs=_attention_specs(1, 800, 2),
        store_chunk_size=400,
    )
    large_layout.register_kv_caches([large_cache], num_blocks=1)
    addrs, sizes, _ = large_layout.prepare_values(chunks, [0], [0, 0])
    for value, value_addrs, value_sizes in zip(stored, addrs, sizes, strict=True):
        offset = 0
        for addr, size in zip(value_addrs, value_sizes, strict=True):
            ctypes.memmove(addr, value[offset : offset + size], size)
            offset += size
    expected = torch.cat((small_cache[0], small_cache[1]), dim=1)
    torch.testing.assert_close(large_cache[0], expected)

    large_values = [_read_segments(a, s) for a, s in zip(addrs, sizes, strict=True)]
    _, (restored_small,) = _physical_layer_views(cache_layout, 1, 2, 2, 400, 4)
    restored_small.zero_()
    restored_layout = layout_cls(
        metadata,
        block_size=400,
        hash_block_size=16,
        local_tp_size=1,
        store_tp_size=1,
        tp_rank=0,
        layer_specs=_attention_specs(1, 400, 2),
        store_chunk_size=400,
    )
    restored_layout.register_kv_caches([restored_small], num_blocks=2)
    addrs, sizes, _ = restored_layout.prepare_values(chunks, [0, 1], [0, 0])
    for value, value_addrs, value_sizes in zip(large_values, addrs, sizes, strict=True):
        offset = 0
        for addr, size in zip(value_addrs, value_sizes, strict=True):
            ctypes.memmove(addr, value[offset : offset + size], size)
            offset += size
    torch.testing.assert_close(restored_small, small_cache)


def test_attention_store_chunk_is_independent_of_k3_local_pages():
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    fingerprints = set()
    for block_size in (1536, 11776):
        spec = MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
        )
        chunk_size = AttentionStoreLayout.resolve_store_chunk_size(
            (spec,),
            requested_store_chunk_size=512,
        )
        assert chunk_size == 512
        fingerprints.add(
            AttentionStoreLayout.schema_fingerprint((spec,), 1, 1, chunk_size)
        )

    assert len(fingerprints) == 1


@pytest.mark.parametrize("layout_cls", [HeadMajorStoreLayout, TokenMajorStoreLayout])
@pytest.mark.parametrize("chunk_size", [3, 4])
def test_chunk_descriptors_preserve_order_across_kernel_blocks(layout_cls, chunk_size):
    cache = torch.empty((3, 3, 4, 4, 4), dtype=torch.float16)
    if layout_cls is TokenMajorStoreLayout:
        cache = cache.transpose(2, 3)
    cache.copy_(torch.arange(cache.numel(), dtype=cache.dtype).reshape(cache.shape))
    layout = layout_cls(
        KeyMetadata("test-model", 1, 0, 0, (0, 1)),
        block_size=12,
        hash_block_size=1,
        local_tp_size=2,
        store_tp_size=4,
        tp_rank=1,
        layer_specs=_attention_specs(1, 12, 4),
        store_chunk_size=chunk_size,
    )
    layout.register_kv_caches([cache], 3)
    starts = [12 + chunk_size, 0, 24 + 2 * chunk_size, 12 + chunk_size] * 8
    shards = [3, 2, 3, 3] * 8
    chunks = [(start, start + chunk_size) for start in starts]
    addrs, sizes, blocks = layout.prepare_values(chunks, [2, 0, 1], shards)

    assert blocks == [0, 2, 1, 0] * 8
    assert layout.prepare_values(chunks[:4], [2, 0, 1], shards[:4]) == (
        addrs[:4],
        sizes[:4],
        blocks[:4],
    )
    for start, shard, block, addresses, lengths in zip(
        starts, shards, blocks, addrs, sizes, strict=True
    ):
        logical = cache[block].permute(1, 0, 2, 3).reshape(4, 12, 4)
        head_start = (shard - 2) * 2
        offset = start % 12
        expected = logical[head_start : head_start + 2, offset : offset + chunk_size]
        if layout_cls is TokenMajorStoreLayout:
            expected = expected.transpose(0, 1)
        expected_bytes = expected.contiguous().numpy().tobytes()
        assert _read_segments(addresses, lengths) == expected_bytes


def test_tp_shared_layout_handles_kernel_blocked_compressed_states():
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    spec = MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.uint8,
        tokens_per_state=4,
        model_version="deepseek_v4",
    )
    cache = torch.arange(2 * 4 * 8, dtype=torch.uint8).view(8, 1, 1, 8)
    metadata = KeyMetadata("test-model", 0, 0, 0, (0, 1))
    layout = HeadMajorStoreLayout(
        metadata,
        block_size=16,
        hash_block_size=4,
        local_tp_size=1,
        store_tp_size=1,
        tp_rank=0,
        layer_specs=(spec,),
    )

    layout.register_kv_caches([cache], num_blocks=2)
    addrs, sizes, _ = layout.prepare_values([(0, 16)], [0], [0])

    assert sizes == [[32]]
    assert _read_segments(addrs[0], sizes[0]) == bytes(range(32))


def _make_attn_layout(
    layout_cls, num_layers, block_size, num_heads, tp_size=1, range_objects=None
):
    kwargs = {"range_objects": range_objects} if range_objects is not None else {}
    return layout_cls(
        KeyMetadata("test-model", 0, 0, 0, (0, num_layers)),
        block_size=block_size,
        hash_block_size=block_size,
        local_tp_size=tp_size,
        store_tp_size=tp_size,
        tp_rank=0,
        layer_specs=_attention_specs(num_layers, block_size, num_heads, 4),
        **kwargs,
    )


@pytest.mark.parametrize("layout_cls", [HeadMajorStoreLayout, TokenMajorStoreLayout])
@pytest.mark.parametrize("padded", [False, True], ids=["dense", "padded"])
def test_attention_store_layout_coalesces_dense_but_not_padded_kernel_blocks(
    layout_cls, padded: bool
):
    num_blocks, kblocks, states, content = 2, 4, 4, 4
    block_size = kblocks * states
    head_major = layout_cls is HeadMajorStoreLayout
    heads = 1 if head_major else 2
    unit = heads * states * content
    stride = unit + ((4 if head_major else 8) if padded else 0)
    raw = torch.arange(num_blocks * kblocks * stride, dtype=torch.float16)
    inner = (unit, content) if head_major else (content, heads * content)
    cache = raw.as_strided(
        (num_blocks * kblocks, heads, states, content), (stride, *inner, 1)
    )
    expected = cache[kblocks:] if head_major else cache[kblocks:].transpose(1, 2)
    unit_bytes = unit * cache.element_size()

    layout = _make_attn_layout(layout_cls, 1, block_size, heads)
    layout.register_kv_caches([cache], num_blocks=num_blocks)
    addrs, sizes, _ = layout.prepare_values([(0, block_size)], [1], [0])
    assert sizes == [[unit_bytes] * kblocks if padded else [unit_bytes * kblocks]]
    assert _read_segments(addrs[0], sizes[0]) == expected.contiguous().numpy().tobytes()


@pytest.mark.parametrize("num_blocks", [1, 3])
@pytest.mark.parametrize(
    ("cache_layout", "layout_cls", "expected_segments"),
    [
        (KVCacheLayout.LBNHC, TokenMajorStoreLayout, 2),
        (KVCacheLayout.LBHNC, HeadMajorStoreLayout, 2),
        (KVCacheLayout.BLNHC, TokenMajorStoreLayout, 1),
        (KVCacheLayout.BLHNC, HeadMajorStoreLayout, 1),
    ],
)
def test_attention_store_layout_block_stride_guardrail(
    num_blocks: int, cache_layout: KVCacheLayout, layout_cls, expected_segments: int
):
    num_layers, num_heads, block_size, content = 2, 2, 16, 4
    _, layers = _physical_layer_views(
        cache_layout, num_layers, num_blocks, num_heads, block_size, content
    )
    for idx, layer in enumerate(layers):
        layer.copy_(
            torch.arange(layer.numel(), dtype=torch.float16).view_as(layer) + idx * 512
        )

    layout = _make_attn_layout(layout_cls, num_layers, block_size, num_heads)
    layout.register_kv_caches(layers, num_blocks=num_blocks)
    block_id = num_blocks - 1
    addrs, sizes, _ = layout.prepare_values([(0, block_size)], [block_id], [0])

    total_bytes = num_layers * num_heads * block_size * content * 2
    assert sizes == [[total_bytes // expected_segments] * expected_segments]
    expected_payload = b"".join(
        (
            layer[block_id].transpose(0, 1)
            if layout_cls is TokenMajorStoreLayout
            else layer[block_id]
        )
        .contiguous()
        .numpy()
        .tobytes()
        for layer in layers
    )
    assert _read_segments(addrs[0], sizes[0]) == expected_payload


def test_attention_store_layout_does_not_coalesce_separate_storages():
    from types import SimpleNamespace

    _, layers = _physical_layer_views(KVCacheLayout.BLNHC, 2, 2, 2, 16, 4)
    layer_bytes = 2 * 16 * 4 * layers[0].element_size()

    same = _make_attn_layout(TokenMajorStoreLayout, 2, 16, 2)
    same.register_kv_caches(layers, num_blocks=2)
    assert same.prepare_values([(0, 16)], [1], [0])[1] == [[2 * layer_bytes]]

    t1 = layers[1].unsqueeze(1)
    fake_storage = SimpleNamespace(
        data_ptr=lambda: layers[1].untyped_storage().data_ptr() + 1
    )
    wrapped = SimpleNamespace(
        ndim=t1.ndim,
        shape=t1.shape,
        element_size=t1.element_size,
        stride=t1.stride,
        data_ptr=t1.data_ptr,
        untyped_storage=lambda: fake_storage,
    )
    distinct = _make_attn_layout(TokenMajorStoreLayout, 2, 16, 2)
    distinct.register_kv_caches([layers[0], wrapped], num_blocks=2)  # type: ignore[list-item]
    addrs, sizes, _ = distinct.prepare_values([(0, 16)], [1], [0])
    assert sizes == [[layer_bytes, layer_bytes]]
    assert addrs == [[layers[0][1].data_ptr(), layers[1][1].data_ptr()]]


@pytest.mark.parametrize("num_entries", [4, 24], ids=["small_batch", "vectorized"])
def test_tp_shared_prepare_values_isolates_returned_size_lists(num_entries: int):
    _, layers = _physical_layer_views(KVCacheLayout.LBHNC, 3, 2, 2, 16, 4)
    names = _layer_names(range(3))
    layout = _make_attn_layout(
        HeadMajorStoreLayout,
        3,
        16,
        2,
        tp_size=2,
        range_objects=_range_objects(
            KeyMetadata("test-model", 0, 0, 0, (0, 3)),
            ((0, 1), (1, 3)),
            dict(zip(names, [0, 1, 1])),
        ),
    )
    layout.register_kv_caches(layers, 2, layer_names=names)

    shards = [
        layout.local_shard_ids[i % len(layout.local_shard_ids)]
        for i in range(num_entries)
    ]
    addrs1, sizes1, blocks1 = layout.prepare_values(
        [(0, 16)] * num_entries, [1], shards
    )
    expected = [list(s) for s in sizes1]
    assert sizes1[0] is not sizes1[2]

    sizes1[0][0] = -1
    sizes1[0].append(9999)
    sizes1[-1].clear()
    assert layout.prepare_values([(0, 16)] * num_entries, [1], shards) == (
        addrs1,
        expected,
        blocks1,
    )
