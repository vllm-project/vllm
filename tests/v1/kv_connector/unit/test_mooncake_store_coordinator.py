# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from math import lcm

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (  # noqa: E501
    ExternalCachedBlockPool,
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    chunk_hashes_for_block_size,
)
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroup,
    KVCacheLayerConfig,
    MambaSpec,
)


def _group(layer_names, layer: KVCacheLayerConfig, **kwargs) -> KVCacheGroup:
    return KVCacheGroup.from_layers(dict.fromkeys(layer_names, layer), **kwargs)


def _mamba_align(block_size=32):
    return MambaManager.layer_config(
        MambaSpec(block_size=block_size, shapes=((1, 1),), dtypes=(torch.float32,)),
        enable_prefix_caching=True,
    )


def _make_coord(
    groups,
    hash_block_size,
    retention_interval=None,
    enable_partial_hash_hits=False,
    num_hash_lookahead_tokens=0,
):
    """Construct a coordinator using the natural LCM of group block sizes as
    the scheduler block size — mirrors `resolve_kv_cache_block_sizes` for
    the test fixtures."""
    block_sizes = [g.block_size for g in groups]
    scheduler_block_size = lcm(*block_sizes)
    return MooncakeStoreCoordinator(
        groups,
        scheduler_block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
        retention_interval=retention_interval,
        enable_partial_hash_hits=enable_partial_hash_hits,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
    )


# ----- ExternalCachedBlockPool -----


def test_external_cached_block_pool_tautological_returns_present_for_any_hash():
    cmap = ExternalCachedBlockPool(16)
    h = BlockHash(b"\xaa" * 4)
    res = cmap.get_cached_block(h, [0, 1])
    assert res is not None
    assert len(res) == 2
    assert res[0] is not cmap.null_block
    assert res[1] is not cmap.null_block


def test_external_cached_block_pool_hit_all_groups():
    h = BlockHash(b"\x11\x22\x33\x44")
    cmap = ExternalCachedBlockPool(16, {(0, bytes(h)), (1, bytes(h))})
    res = cmap.get_cached_block(h, [0, 1])
    assert res is not None
    assert len(res) == 2
    assert res[0] is not cmap.null_block
    assert res[1] is not cmap.null_block


def test_external_cached_block_pool_miss_one_group():
    h = BlockHash(b"\x11\x22\x33\x44")
    cmap = ExternalCachedBlockPool(16, {(0, bytes(h))})
    assert cmap.get_cached_block(h, [0, 1]) is None


def test_external_cached_block_pool_unknown_hash():
    h_known = BlockHash(b"\x01" * 4)
    h_unknown = BlockHash(b"\x02" * 4)
    cmap = ExternalCachedBlockPool(16, {(0, bytes(h_known))})
    assert cmap.get_cached_block(h_unknown, [0]) is None


# ----- Helpers -----


def _attn_spec(block_size):
    return AttentionSpec(
        block_size=block_size, num_kv_heads=8, head_size=64, dtype=None
    )


def _full(block_size=16):
    return FullAttentionManager.layer_config(_attn_spec(block_size))


def _swa(block_size=16, sliding_window=32):
    return SlidingWindowManager.layer_config(
        _attn_spec(block_size), sliding_window=sliding_window
    )


def _dflash(block_size=16, sliding_window=32):
    return DFlashSlidingWindowManager.layer_config(
        _attn_spec(block_size), sliding_window=sliding_window
    )


def _hashes(n: int) -> list[BlockHash]:
    return [BlockHash(bytes([i + 1]) * 4) for i in range(n)]


# ----- Single-group coordinator -----


def test_coordinator_single_full_attention_all_hits():
    groups = [_group(["L0"], _full(16))]
    coord = _make_coord(groups, hash_block_size=16)
    hs = _hashes(4)
    cmap = ExternalCachedBlockPool(16, {(0, bytes(h)) for h in hs})
    masks, hit = coord.find_longest_cache_hit(hs, max_length=64, cached_block_pool=cmap)
    assert hit == 64
    assert masks[0] == [True, True, True, True]
    # The receive mask covers every block returned by lookup.
    assert coord.load_mask(hs, token_len=hit) == masks


def test_coordinator_single_full_attention_partial_prefix():
    groups = [_group(["L0"], _full(16))]
    coord = _make_coord(groups, hash_block_size=16)
    hs = _hashes(4)
    cmap = ExternalCachedBlockPool(16, {(0, bytes(hs[0])), (0, bytes(hs[1]))})
    masks, hit = coord.find_longest_cache_hit(hs, max_length=64, cached_block_pool=cmap)
    assert hit == 32
    assert masks[0] == [True, True]


def test_coordinator_single_full_attention_no_hits():
    groups = [_group(["L0"], _full(16))]
    coord = _make_coord(groups, hash_block_size=16)
    hs = _hashes(4)
    cmap = ExternalCachedBlockPool(16, set())
    masks, hit = coord.find_longest_cache_hit(hs, max_length=64, cached_block_pool=cmap)
    assert hit == 0
    assert masks[0] == []


def test_coordinator_single_swa_tautological_pool_masks_pre_window():
    """SWA tautological-pool: hit_length spans full prefix, mask is
    tail-window only."""
    groups = [_group(["L0"], _swa(block_size=16, sliding_window=32))]
    coord = _make_coord(groups, hash_block_size=16)
    hs = _hashes(4)  # 4 chunks * 16 tokens
    cmap = ExternalCachedBlockPool(16)
    masks, hit = coord.find_longest_cache_hit(hs, max_length=64, cached_block_pool=cmap)
    assert hit == 64
    # ceil((sw-1)/block_size) = ceil(31/16) = 2 tail blocks.
    assert masks[0][-2:] == [True, True]
    assert all(not m for m in masks[0][:-2])


# ----- Hybrid coordinator (single-group worker, multi-group coordinator) -----


def test_coordinator_hybrid_full_plus_swa_all_hit():
    groups = [
        _group(["L0"], _full(16)),
        _group(["L1"], _swa(16, 32)),
    ]
    coord = _make_coord(groups, hash_block_size=16)
    hs = _hashes(4)
    cmap = ExternalCachedBlockPool(16, {(g, bytes(h)) for g in (0, 1) for h in hs})
    _masks, hit = coord.find_longest_cache_hit(
        hs, max_length=64, cached_block_pool=cmap
    )
    assert hit == 64

    masks = coord.load_mask(hs, token_len=hit)
    # Full attention covers the whole hit; SWA restores only its window
    # (ceil((32-1)/16) = 2 trailing blocks).
    assert masks[0] == [True, True, True, True]
    assert masks[1][-2:] == [True, True]


def test_coordinator_hybrid_hole_in_full_clips_both():
    groups = [
        _group(["L0"], _full(16)),
        _group(["L1"], _swa(16, 32)),
    ]
    coord = _make_coord(groups, hash_block_size=16)
    hs = _hashes(4)
    exists = {(0, bytes(hs[0])), (0, bytes(hs[2])), (0, bytes(hs[3]))}
    exists |= {(1, bytes(h)) for h in hs}
    cmap = ExternalCachedBlockPool(16, exists)
    _masks, hit = coord.find_longest_cache_hit(
        hs, max_length=64, cached_block_pool=cmap
    )
    assert hit == 16


def test_coordinator_group_block_size_double_hash():
    """Group block_size=32 over hash_block_size=16 hashes: adjacent
    hashes merge before pool lookup."""
    groups = [
        _group(["L0"], _full(16)),
        _group(["L1"], _full(32)),
    ]
    coord = _make_coord(groups, hash_block_size=16)
    hs = _hashes(4)
    big_hashes = list(chunk_hashes_for_block_size(hs, 16, 32))
    exists = {(0, bytes(h)) for h in hs}
    exists |= {(1, bytes(bh)) for bh in big_hashes}
    cmap = ExternalCachedBlockPool(16, exists)
    _masks, hit = coord.find_longest_cache_hit(
        hs, max_length=64, cached_block_pool=cmap
    )
    assert hit == 64
    assert hit % 32 == 0


# ----- Fine-grained partial hits (full attention + mamba "align") -----


def test_coordinator_fine_grained_partial_tail_hit():
    """K3 shape: FA + mamba-align, block_size=32 over hash_block_size=16. When
    both groups have the sub-block boundary hash, the reconciled hit lands on
    the hash boundary (48), not the block boundary (32)."""
    groups = [
        _group(["L0"], _full(32)),
        _group(["L1"], _mamba_align(32)),
    ]
    coord = _make_coord(groups, hash_block_size=16, enable_partial_hash_hits=True)
    hs = _hashes(4)  # 4 hash units of 16 = 64 tokens; block 0 = [0,32), etc.
    # Both groups: full block 0 (key = last sub-hash hs[1]) + partial boundary
    # at token 48 (key = hs[2]). No hs[3] -> block 1 is not full.
    exists = {(g, bytes(h)) for g in (0, 1) for h in (hs[1], hs[2])}
    cmap = ExternalCachedBlockPool(16, exists)
    _masks, hit = coord.find_longest_cache_hit(
        hs, max_length=64, cached_block_pool=cmap
    )
    assert hit == 48


def test_coordinator_fine_grained_clips_when_one_group_missing_tail():
    """If only one group has the sub-block boundary, min-convergence clips the
    reconciled hit back to the block boundary (32)."""
    groups = [
        _group(["L0"], _full(32)),
        _group(["L1"], _mamba_align(32)),
    ]
    coord = _make_coord(groups, hash_block_size=16)
    hs = _hashes(4)
    # Full block 0 for both; partial boundary hs[2] only for FA (group 0).
    exists = {(g, bytes(hs[1])) for g in (0, 1)}
    exists |= {(0, bytes(hs[2]))}
    cmap = ExternalCachedBlockPool(16, exists)
    _masks, hit = coord.find_longest_cache_hit(
        hs, max_length=64, cached_block_pool=cmap
    )
    assert hit == 32


# ----- store_mask -----


def test_store_mask_full_attention_all_true():
    groups = [_group(["L0"], _full(16))]
    coord = _make_coord(groups, hash_block_size=16)
    masks = coord.store_mask(64)
    assert masks == (None,)


def test_store_mask_zero_aligned_returns_empty_per_group():
    groups = [
        _group(["L0"], _full(16)),
        _group(["L1"], _swa(16, 32)),
    ]
    coord = _make_coord(groups, hash_block_size=16)
    masks = coord.store_mask(0)
    assert masks == (None, None)


def test_store_mask_swa_only_window_around_each_lcm_boundary():
    """Hybrid full-attn(block=32) + SWA(block=8, sw=8). lcm=32. With
    aligned=64 the SWA group should mark exactly the blocks ending at 32
    and 64 (i.e. blocks 3 and 7 at block_size=8); the rest can never
    participate in any future hit."""
    full = _full(32)
    swa = _swa(block_size=8, sliding_window=8)
    groups = [_group(["L0"], full), _group(["L1"], swa)]
    coord = _make_coord(groups, hash_block_size=8)
    masks = coord.store_mask(64)
    # Full-attn: 2 chunks * 32 tokens.
    assert masks[0] is None
    # SWA: 8 chunks * 8 tokens. Only chunks ending at 32 and 64 are stored.
    assert masks[1] == [False, False, False, True, False, False, False, True]


def test_store_mask_swa_wider_window_covers_more_blocks_per_lcm():
    """Same hybrid layout but sliding_window=16 (= 2 SWA blocks). Each lcm
    boundary should now span two SWA tail blocks."""
    full = _full(32)
    swa = _swa(block_size=8, sliding_window=16)
    groups = [_group(["L0"], full), _group(["L1"], swa)]
    coord = _make_coord(groups, hash_block_size=8)
    masks = coord.store_mask(64)
    assert masks[0] is None
    # Boundary at 32: blocks ending in [16, 32) — chunks 2 and 3.
    # Boundary at 64: chunks 6 and 7. Others stay False.
    assert masks[1] == [False, False, True, True, False, False, True, True]


def test_store_mask_swa_prefix_stable_as_aligned_length_grows():
    full = _full(32)
    swa = _swa(block_size=8, sliding_window=8)
    groups = [_group(["L0"], full), _group(["L1"], swa)]
    coord = _make_coord(groups, hash_block_size=8)

    shorter = coord.store_mask(64)[1]
    longer = coord.store_mask(128)[1]

    assert shorter is not None
    assert longer is not None
    assert longer[: len(shorter)] == shorter


def test_store_mask_dsv4_5_groups_full_mla_plus_4_swa():
    """DSV4-shaped: full-MLA(B=256) + 4 SWA groups with B in {64, 64, 4, 8}
    and varied sliding windows. lcm=256, hash_block_size=4. Two lcm segments
    (aligned_len=512). Validates that the tile-once strategy produces the
    expected per-segment tail-window pattern, repeated."""
    full_mla = _full(block_size=256)
    swa_64_sw128 = _swa(block_size=64, sliding_window=128)
    swa_64_sw512 = _swa(block_size=64, sliding_window=512)
    swa_4_sw16 = _swa(block_size=4, sliding_window=16)
    swa_8_sw64 = _swa(block_size=8, sliding_window=64)
    groups = [
        _group(["L0"], full_mla),
        _group(["L1"], swa_64_sw128),
        _group(["L2"], swa_64_sw512),
        _group(["L3"], swa_4_sw16),
        _group(["L4"], swa_8_sw64),
    ]
    coord = _make_coord(groups, hash_block_size=4)
    assert coord.lcm_block_size == 256
    masks = coord.store_mask(512)

    # Full-MLA: 2 chunks of 256, both stored.
    assert masks[0] is None
    # SWA(64, sw=128): tail = ceil(127/64) = 2; C = 256/64 = 4.
    # Per-segment template = [F,F,T,T]; tiled twice.
    assert masks[1] == [False, False, True, True] * 2
    # SWA(64, sw=512): tail = 8 >= C = 4 → entire segment True.
    assert masks[2] is None
    # SWA(4, sw=16): tail = ceil(15/4) = 4; C = 256/4 = 64.
    # Last 4 of each 64-chunk segment True.
    assert masks[3] == ([False] * 60 + [True] * 4) * 2
    # SWA(8, sw=64): tail = ceil(63/8) = 8; C = 256/8 = 32.
    # Last 8 of each 32-chunk segment True.
    assert masks[4] == ([False] * 24 + [True] * 8) * 2


def test_store_mask_fast_path_all_block_sizes_equal_lcm():
    """When every non-full-attn group already aligns to lcm_block_size, the
    fast path returns all-True without invoking find_longest_cache_hit."""
    full = _full(block_size=64)
    swa = _swa(block_size=64, sliding_window=128)
    groups = [_group(["L0"], full), _group(["L1"], swa)]
    coord = _make_coord(groups, hash_block_size=64)
    assert coord.lcm_block_size == 64
    masks = coord.store_mask(256)
    # Every block in every group is True — no sub-lcm filtering possible.
    assert masks == (None, None)


def test_store_mask_fast_path_single_attention_group():
    """Two groups sharing the same SWA spec collapse to one attention group;
    no lcm filter applies, every chunk is True."""
    swa = _swa(block_size=16, sliding_window=32)
    groups = [_group(["L0"], swa), _group(["L1"], swa)]
    coord = _make_coord(groups, hash_block_size=16)
    assert len(coord.attention_groups) == 1
    masks = coord.store_mask(64)
    assert masks == (None, None)


# ----- store_mask with retention_interval (DSV4 sparse SWA checkpointing) -----


def _retention_groups():
    """Hybrid full-attn(block=32) + SWA(block=8, sw=8); lcm=32. The SWA group
    densely keeps one tail block per 32-token boundary."""
    full = _full(32)
    swa = _swa(block_size=8, sliding_window=8)
    return [_group(["L0"], full), _group(["L1"], swa)]


def test_store_mask_dense_default_matches_every_lcm_boundary():
    """retention_interval=None (default) keeps the SWA tail at every lcm
    boundary: tokens 32/64/96/128 -> chunks 3/7/11/15."""
    coord = _make_coord(_retention_groups(), hash_block_size=8)
    masks = coord.store_mask(128)
    assert masks[0] is None
    assert masks[1] == [i % 4 == 3 for i in range(16)]


def test_store_mask_retention_interval_sparsifies_swa_tails():
    """retention_interval=64 keeps an SWA tail once per 64-token segment
    (chunks 7 and 15) instead of every 32 tokens, dropping the mid-segment
    boundaries at 32 and 96."""
    coord = _make_coord(_retention_groups(), hash_block_size=8, retention_interval=64)
    masks = coord.store_mask(128)
    assert masks[0] is None  # full attn unaffected
    assert masks[1] == [i in (7, 15) for i in range(16)]


def test_store_mask_retention_interval_zero_keeps_only_replay_boundaries():
    """retention_interval=0 drops all segment tails; only the replay
    boundaries are retained: a resend's (capped at num_prompt-1) and an
    extension's (num_prompt), each aligned down to lcm."""
    coord = _make_coord(_retention_groups(), hash_block_size=8, retention_interval=0)
    # No replay info -> nothing reachable for the SWA group.
    assert coord.store_mask(128)[1] == [False] * 16
    # num_prompt=100 -> latest hit boundary = (100-1)//32*32 = 96 -> chunk 11.
    masks = coord.store_mask(128, num_prompt_tokens=100)
    assert masks[1] == [i == 11 for i in range(16)]
    # An aligned prompt splits them: resend (96-1)//32*32 = 64 -> chunk 7,
    # extension 96 -> chunk 11.
    masks = coord.store_mask(96, num_prompt_tokens=96)
    assert masks[1] == [i in (7, 11) for i in range(12)]


def test_store_mask_retention_interval_zero_round_trip():
    """An unaligned prompt's stored SWA tails let a lookup reach 96. The
    aligned prompt is covered by `test_load_mask_restores_mtp_replay_tail`."""
    groups = _retention_groups()
    coord = _make_coord(groups, hash_block_size=8, retention_interval=0)
    hashes = _hashes(96 // coord.hash_block_size)
    exists: set[tuple[int, bytes]] = set()
    store_masks = coord.store_mask(96, num_prompt_tokens=100)
    for gid, (group, mask) in enumerate(zip(groups, store_masks, strict=True)):
        group_hashes = chunk_hashes_for_block_size(
            hashes, coord.hash_block_size, group.block_size
        )
        for chunk_id, block_hash in enumerate(group_hashes):
            if mask is None or mask[chunk_id]:
                exists.add((gid, bytes(block_hash)))

    _masks, hit = coord.find_longest_cache_hit(
        hashes,
        max_length=96,
        cached_block_pool=ExternalCachedBlockPool(coord.hash_block_size, exists),
    )
    assert hit == 96


@pytest.mark.parametrize("extra_retained_tokens", [0, 3])
def test_load_mask_restores_mtp_replay_tail(extra_retained_tokens):
    """An external SWA hit allocates the MTP re-prefill tail below the window,
    so the store must keep it and the load must restore it; otherwise those
    blocks hold stale KV under valid prefix hashes."""
    sliding_window = 8
    swa = SlidingWindowManager.layer_config(
        _attn_spec(8),
        sliding_window=sliding_window,
        extra_retained_tokens=extra_retained_tokens,
    )
    groups = [_group(["L0"], _full(32)), _group(["L1"], swa)]
    coord = _make_coord(groups, hash_block_size=8, retention_interval=0)
    hashes = _hashes(96 // coord.hash_block_size)
    exists: set[tuple[int, bytes]] = set()
    store_masks = coord.store_mask(96, num_prompt_tokens=96)
    for gid, (group, mask) in enumerate(zip(groups, store_masks, strict=True)):
        group_hashes = chunk_hashes_for_block_size(
            hashes, coord.hash_block_size, group.block_size
        )
        for chunk_id, block_hash in enumerate(group_hashes):
            if mask is None or mask[chunk_id]:
                exists.add((gid, bytes(block_hash)))

    _masks, hit = coord.find_longest_cache_hit(
        hashes,
        max_length=96,
        cached_block_pool=ExternalCachedBlockPool(coord.hash_block_size, exists),
    )
    assert hit == 96
    loaded = [i for i, v in enumerate(coord.load_mask(hashes, hit)[1]) if v]
    # add_local_computed_blocks pads only the blocks below the retained window.
    first_allocated = (hit - sliding_window - extra_retained_tokens + 1) // 8
    assert loaded == list(range(first_allocated, hit // 8))


def test_store_mask_retention_interval_keeps_segment_and_replay_tails():
    """Sparse segment tails (interval=64 -> chunks 7,15) plus the replay
    boundary tail (num_prompt=100 -> chunk 11) coexist."""
    coord = _make_coord(_retention_groups(), hash_block_size=8, retention_interval=64)
    masks = coord.store_mask(128, num_prompt_tokens=100)
    assert masks[1] == [i in (7, 11, 15) for i in range(16)]


def test_store_mask_suffix_matches_full_mask_tail():
    coord = _make_coord(_retention_groups(), hash_block_size=8, retention_interval=64)
    full = coord.store_mask(128, num_prompt_tokens=100)
    suffix = coord.store_mask(128, start_token=64, num_prompt_tokens=100)

    for g_idx, cache_group in enumerate(coord.kv_cache_groups):
        block_size = cache_group.block_size
        start_chunk = 64 // block_size
        end_chunk = 128 // block_size
        full_mask = full[g_idx]
        if full_mask is None:
            assert suffix[g_idx] is None
        else:
            assert suffix[g_idx] == full_mask[start_chunk:end_chunk]


def test_store_mask_retention_prefix_stable_as_aligned_length_grows():
    coord = _make_coord(_retention_groups(), hash_block_size=8, retention_interval=0)

    shorter = coord.store_mask(64, num_prompt_tokens=100)[1]
    longer = coord.store_mask(128, num_prompt_tokens=100)[1]

    assert shorter is not None
    assert longer is not None
    assert longer[: len(shorter)] == shorter


def test_store_mask_excludes_mamba_groups_lookup_unaffected():
    """Align-mode mamba block tables are not append-only (interior states are
    nulled/freed; speculative blocks relocate), so the positional normal save
    must never cover mamba chunks — regardless of retention. Lookups still
    probe mamba boundaries: their keys come from the pinned snapshot/CoW
    hand-off path instead."""
    groups = [
        _group(["L0"], _full(16)),
        _group(["L1"], _mamba_align(16)),
    ]
    coord = _make_coord(groups, hash_block_size=16)
    masks = coord.store_mask(64)
    assert masks[0] is None  # full attn stays dense
    assert masks[1] == [False] * 4

    coord = _make_coord(groups, hash_block_size=16, retention_interval=32)
    assert coord.store_mask(64)[1] == [False] * 4

    assert coord.lookup_mask(64)[1] is None


# ----- Hybrid lookup and mask agreement -----


def _mamba(block_size=16):
    return _mamba_align(block_size)


def test_lookup_hybrid_full_plus_mamba_no_overrun():
    """A later Mamba state cannot overrun the shorter attention prefix."""
    groups = [
        _group(["L0"], _full(16)),
        _group(["L1"], _mamba(16)),
    ]
    coord = _make_coord(groups, hash_block_size=16)
    hs = _hashes(4)
    exists = {(0, bytes(h)) for h in hs[:3]} | {(1, bytes(h)) for h in hs}
    cmap = ExternalCachedBlockPool(16, exists)
    masks, hit = coord.find_longest_cache_hit(hs, max_length=64, cached_block_pool=cmap)
    assert hit == 48
    assert masks == coord.load_mask(hs, token_len=hit)


@pytest.mark.cpu_test
def test_lookup_and_store_masks_match():
    groups = [
        _group(["full"], _full(64)),
        _group(["swa"], _swa(block_size=16, sliding_window=32)),
    ]
    coord = _make_coord(groups, hash_block_size=16)

    store_masks = coord.store_mask(128)
    lookup_masks = coord.lookup_mask(128)

    assert lookup_masks == store_masks == (None, [False, False, True, True] * 2)


def test_dsv4_five_group_store_lookup_round_trip():
    """Cover the five KV groups observed with DeepSeek-V4-Flash + MTP.

    The two 64-token SWA groups have identical specs and must share one store
    mask; saving each group through its store mask must leave a prefix that
    the merged SWA lookup can consume in full.
    """
    swa_64_sw128 = _swa(block_size=64, sliding_window=128)
    groups = [
        _group(["full_mla"], _full(block_size=256)),
        _group(["swa"], swa_64_sw128),
        _group(["mtp"], swa_64_sw128),
        _group(["c4_state"], _swa(block_size=4, sliding_window=8)),
        _group(["c128_state"], _swa(block_size=8, sliding_window=128)),
    ]
    coord = _make_coord(groups, hash_block_size=4)
    token_len = 768
    hashes = _hashes(token_len // coord.hash_block_size)

    # Mirror MooncakeStoreWorker's aligned save: only keys selected by each
    # group's store mask are visible to the external lookup.
    exists: set[tuple[int, bytes]] = set()
    store_masks = coord.store_mask(token_len)
    assert store_masks[1] == store_masks[2]
    for gid, (group, mask) in enumerate(zip(groups, store_masks, strict=True)):
        group_hashes = chunk_hashes_for_block_size(
            hashes, coord.hash_block_size, group.block_size
        )
        for chunk_id, block_hash in enumerate(group_hashes):
            if mask is None or mask[chunk_id]:
                exists.add((gid, bytes(block_hash)))

    _masks, hit = coord.find_longest_cache_hit(
        hashes,
        max_length=token_len,
        cached_block_pool=ExternalCachedBlockPool(coord.hash_block_size, exists),
    )
    assert hit == token_len


# ----- DFlash/DSpark drafter window -----


@pytest.mark.parametrize(
    ("num_request_tokens", "hit_length"),
    [
        # The first draft of a 200-token request reads from token 169 on,
        # past the 128 stored tokens: no drafter block is needed.
        (200, 128),
        # Without the request length the hit asks for the window before it.
        (None, 96),
    ],
)
def test_dflash_hit_needs_only_the_window_before_request_end(
    num_request_tokens, hit_length
):
    groups = [_group(["full"], _full(16)), _group(["drafter"], _dflash(16))]
    coord = _make_coord(groups, hash_block_size=16)
    hs = _hashes(8)
    cmap = ExternalCachedBlockPool(16, {(0, bytes(h)) for h in hs})

    masks, hit = coord.find_longest_cache_hit(
        hs,
        max_length=128,
        cached_block_pool=cmap,
        num_request_tokens=num_request_tokens,
    )

    assert hit == hit_length
    assert not any(masks[1])


def test_dflash_load_mask_uses_the_lookup_request_length():
    groups = [_group(["full"], _full(16)), _group(["drafter"], _dflash(16))]
    coord = _make_coord(groups, hash_block_size=16)
    hs = _hashes(8)

    # (130 - 31) // 16 = 6: blocks 6 and 7 hold what the first draft reads.
    assert coord.lookup_start_blocks(130) == (0, 6)
    masks = coord.load_mask(hs, 128, num_request_tokens=130)
    assert masks[0] == [True] * 8
    assert masks[1] == [False] * 6 + [True, True]


@pytest.mark.parametrize(
    ("num_request_tokens", "hit_length"),
    [
        # The first draft reads from token 150 - 31 = 119 on: the hit stops at
        # 116, inside drafter block 7, and needs no drafter key.
        (150, 116),
        # Without the request length the window before the hit is needed.
        (None, 92),
    ],
)
def test_dflash_sub_block_store_hit_uses_the_request_length(
    num_request_tokens, hit_length
):
    groups = [_group(["full"], _full(16)), _group(["drafter"], _dflash(16))]
    coord = _make_coord(groups, hash_block_size=4, enable_partial_hash_hits=True)
    hs = _hashes(32)
    # Full attention has every hash-unit entry; the drafter has none.
    cmap = ExternalCachedBlockPool(4, {(0, bytes(h)) for h in hs})

    masks, hit = coord.find_longest_cache_hit(
        hs,
        max_length=124,
        cached_block_pool=cmap,
        num_request_tokens=num_request_tokens,
    )

    assert hit == hit_length
    assert not any(masks[1])


@pytest.mark.parametrize(
    ("num_request_tokens", "hit_length", "drafter_mask"),
    [
        # The first draft reads from token 99: the hit takes the drafter's
        # prompt tail at 116, inside block 7, after the cached block 6.
        (130, 116, [False] * 6 + [True, True]),
        # The first draft reads from token 169, past the stored tokens: no
        # drafter key is needed, so the load asks for none.
        (200, 128, [False] * 8),
    ],
)
def test_dflash_hybrid_load_mask_matches_a_sub_block_lookup(
    num_request_tokens, hit_length, drafter_mask
):
    """With full attention, Mamba and a DFlash/DSpark drafter, a load of a
    sub-block hit masks the blocks the lookup found, up to the hit, in every
    group. The load passes the lookup's request length: from the hit length
    alone, the drafter would reject its prompt tail and cut the hit short."""
    groups = [
        _group(["full"], _full(16)),
        _group(["mamba"], _mamba(16)),
        _group(["drafter"], _dflash(16)),
    ]
    coord = _make_coord(groups, hash_block_size=4, enable_partial_hash_hits=True)
    hs = _hashes(32)
    exists = {(0, bytes(h)) for h in hs} | {(1, bytes(h)) for h in hs}
    # The drafter's block 6 (ending at unit 27) and its prompt tail at 116.
    exists |= {(2, bytes(hs[27])), (2, bytes(hs[28]))}
    cmap = ExternalCachedBlockPool(4, exists)

    masks, hit = coord.find_longest_cache_hit(
        hs,
        max_length=128,
        cached_block_pool=cmap,
        num_request_tokens=num_request_tokens,
    )

    assert hit == hit_length
    assert masks[0] == [True] * -(-hit_length // 16)
    assert masks[2] == drafter_mask
    assert masks == coord.load_mask(hs, hit, num_request_tokens=num_request_tokens)
