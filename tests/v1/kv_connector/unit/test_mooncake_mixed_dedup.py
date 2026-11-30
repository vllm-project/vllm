# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for MixedRankLocalStoreLayout (TP-replicated MLA/indexer dedup
inside mixed and DCP>1 KVCacheGroups)."""

import ctypes
from unittest.mock import MagicMock

import pytest
import torch

from vllm.distributed.kv_events import BlockStored
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector import (
    MooncakeStoreKVEvents,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    LoadSpec,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
    KeyMetadata,
    MixedRankLocalStoreLayout,
    RankLocalStoreLayout,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (
    KVCacheStoreRecvingThread,
    KVCacheStoreSendingThread,
    MooncakeStoreWorker,
)
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroup,
    MLAAttentionSpec,
)


class _InMemoryStoreService:
    """Minimal byte-copying in-memory MooncakeStoreService for round-trip tests."""

    def __init__(self) -> None:
        import queue

        self.store = MagicMock()
        self.save_queue: queue.Queue = queue.Queue()
        self.load_queue: queue.Queue = queue.Queue()
        self.blobs: dict[str, bytes] = {}
        self.fail_keys: set[str] = set()

    def check_save_exists(self, keys: list[str]) -> list[int]:
        return [1 if k in self.blobs else 0 for k in keys]

    def put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        replicate_config,
    ) -> list[int]:
        res: list[int] = []
        for k, key_addrs, key_sizes in zip(keys, addrs, sizes, strict=True):
            if k in self.fail_keys:
                res.append(-1)
                continue
            buf = bytearray()
            for addr, size in zip(key_addrs, key_sizes, strict=True):
                buf.extend((ctypes.c_ubyte * size).from_address(addr))
            self.blobs[k] = bytes(buf)
            res.append(0)
        return res

    def get(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
    ) -> list[int]:
        res: list[int] = []
        for k, key_addrs, key_sizes in zip(keys, addrs, sizes, strict=True):
            blob = self.blobs.get(k)
            if blob is None:
                res.append(-707)
                continue
            off = 0
            for addr, size in zip(key_addrs, key_sizes, strict=True):
                chunk = blob[off : off + size]
                assert len(chunk) == size, f"size mismatch for {k}"
                ctypes.memmove(addr, chunk, size)
                off += size
            assert off == len(blob), f"trailing bytes for {k}"
            res.append(len(blob))
        return res

    def lookup_exists(self, keys: list[str], exists_fn) -> list[int]:
        return [1 if k in self.blobs else 0 for k in keys]


def _make_mixed_group(block_size: int = 64) -> KVCacheGroup:
    mla_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        max_tp_shards=1,
    )
    idx_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        max_tp_shards=1,
    )
    draft_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=16,
        head_size=64,
        dtype=torch.bfloat16,
    )
    specs = {
        "mla_0": mla_spec,
        "mla_1": mla_spec,
        "idx_0": idx_spec,
        "draft_0": draft_spec,
    }
    return KVCacheGroup(
        kv_cache_specs=specs,
        manager_config=FullAttentionManager.layer_config(mla_spec).manager_config,
        block_size=block_size,
        dcp_sharded=False,
    )


def _make_worker_for_rank(
    tp_rank: int,
    tp_size: int,
    num_kv_head: int,
    group: KVCacheGroup,
    store_service: _InMemoryStoreService,
    num_blocks: int = 8,
    dcp_size: int = 1,
    pcp_size: int = 1,
    pp_rank: int = 0,
    pp_size: int = 1,
    enable_kv_events: bool = False,
) -> MooncakeStoreWorker:
    w = object.__new__(MooncakeStoreWorker)
    w.tp_rank = tp_rank
    w.tp_size = tp_size
    w.pcp_rank = 0
    w.pcp_size = pcp_size
    w.dcp_rank = tp_rank % dcp_size
    w.dcp_size = dcp_size
    w.pp_rank = pp_rank
    w.pp_size = pp_size
    w.num_kv_head = num_kv_head
    w.block_size = group.block_size
    w.hash_block_size = group.block_size
    w.store_tp_size = None
    w.num_blocks = num_blocks
    w.enable_kv_events = enable_kv_events
    w._capacity_only = False
    w._kv_cache_config = MagicMock(hisparse_host_num_blocks=None, num_blocks=num_blocks)
    w._kv_cache_groups = [group]
    w.coord = MooncakeStoreCoordinator(
        [group],
        scheduler_block_size=group.block_size,
        hash_block_size=group.block_size,
    )
    w._group_tp_replication_factors = w._compute_group_tp_replication_factors()
    meta = KeyMetadata(
        model_name="test-mla-hybrid",
        tp_rank=tp_rank,
        pcp_rank=0,
        dcp_rank=w.dcp_rank,
        pp_rank=pp_rank,
        cache_prefix="gen1",
    )
    w.token_dbs = w._build_token_databases(meta, None)
    if pp_size == 1:
        w._init_lookup_key_prefixes()
    else:
        w._lookup_key_prefixes = ()
    w.store = MagicMock()
    w.store.register_buffer.return_value = 0
    w.store.batch_is_exist.side_effect = lambda keys: [
        1 if k in store_service.blobs else 0 for k in keys
    ]
    w.store_service = store_service
    w._selective_lease = None
    w._device_regions = {}
    w._reuse_pd_transfer_engine = True
    w._record_kv_connector_operation = lambda *a, **kw: None  # type: ignore[method-assign]
    return w


def test_mixed_rank_local_layout_mla_plus_mha_draft_keys_and_lookup():
    group = _make_mixed_group(block_size=64)
    svc = _InMemoryStoreService()
    workers = [
        _make_worker_for_rank(
            r, tp_size=4, num_kv_head=64, group=group, store_service=svc
        )
        for r in range(4)
    ]

    h = BlockHash(b"\xab" * 32)
    mla_keys = set()
    draft_keys = set()
    for w in workers:
        layout = w.token_dbs[0].store_layout
        assert isinstance(layout, MixedRankLocalStoreLayout)
        assert layout.shard_factors == (4, 1)
        assert layout.local_shard_ids == (0, 1)
        mla_keys.add(layout.key_for(0, h))
        draft_keys.add(layout.key_for(1, h))
        assert w._group_tp_replication_factors == (1,)
        assert w._lookup_key_prefixes[0] == (
            "gen1@test-mla-hybrid@sub:0@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0",
            "gen1@test-mla-hybrid@sub:1@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0",
            "gen1@test-mla-hybrid@sub:1@tp_rank:1@pcp0@dcp0@pp_rank:0@group:0",
            "gen1@test-mla-hybrid@sub:1@tp_rank:2@pcp0@dcp0@pp_rank:0@group:0",
            "gen1@test-mla-hybrid@sub:1@tp_rank:3@pcp0@dcp0@pp_rank:0@group:0",
        )

    assert len(mla_keys) == 1
    assert len(draft_keys) == 4


def test_mixed_rank_local_layout_put_dedup_and_e2e_roundtrip():
    block_size = 64
    num_blocks = 8
    group = _make_mixed_group(block_size=block_size)
    svc = _InMemoryStoreService()

    # Replicated MLA + Indexer source tensors (identical across all 4 ranks).
    torch.manual_seed(42)
    src_mla_0 = torch.randint(0, 255, (num_blocks, block_size, 16), dtype=torch.uint8)
    src_mla_1 = torch.randint(0, 255, (num_blocks, block_size, 16), dtype=torch.uint8)
    src_idx_0 = torch.randint(0, 255, (num_blocks, block_size, 8), dtype=torch.uint8)
    # Sharded MHA draft tensors (unique per TP rank).
    src_draft = [
        torch.randint(0, 255, (num_blocks, block_size, 12), dtype=torch.uint8)
        for _ in range(4)
    ]

    workers = [
        _make_worker_for_rank(
            r,
            tp_size=4,
            num_kv_head=64,
            group=group,
            store_service=svc,
            num_blocks=num_blocks,
        )
        for r in range(4)
    ]
    for r, w in enumerate(workers):
        layout = w.token_dbs[0].store_layout
        assert isinstance(layout, MixedRankLocalStoreLayout)
        layout.register_kv_caches_by_layer(
            {
                "mla_0": [src_mla_0],
                "mla_1": [src_mla_1],
                "idx_0": [src_idx_0],
                "draft_0": [src_draft[r]],
            },
            num_blocks,
        )

    hashes = [BlockHash(bytes([i + 1]) * 32) for i in range(4)]
    block_ids = [2, 5, 1, 7]

    put_keys_by_rank: list[list[str]] = []
    orig_put = svc.put

    for r, w in enumerate(workers):
        rank_keys: list[str] = []

        def _spy_put(keys, addrs, sizes, rc, _rk=rank_keys):
            _rk.extend(keys)
            return orig_put(keys, addrs, sizes, rc)

        svc.put = _spy_put  # type: ignore[method-assign]
        sender = KVCacheStoreSendingThread(
            svc,
            w.coord,
            w.token_dbs,
            block_size,
            tp_rank=r,
            group_put_steps=w._group_tp_replication_factors,
            kv_role="kv_both",
            ready_event=MagicMock(),
            enable_kv_event=True,
            replicate_config=MagicMock(),
            group_participates=[True],
        )
        req = ReqMeta(
            req_id="req-1",
            token_len_chunk=4 * block_size,
            block_ids=(block_ids,),
            block_hashes=hashes,
            can_save=True,
            store_job_id=1,
        )
        sender.request_queue = MagicMock()
        sender.stored_requests["req-1"] = {1}
        sender._handle_request(req)
        put_keys_by_rank.append(rank_keys)
    svc.put = orig_put  # type: ignore[method-assign]

    # Verify exact deduplication:
    # - 4 blocks * 1 shared MLA/indexer shard = 4 keys (1 written by each rank!)
    # - 4 blocks * 4 per-rank MHA draft shards = 16 keys (4 per rank)
    # - Total = 20 unique keys, 0 duplicate puts!
    all_puts = [k for rk in put_keys_by_rank for k in rk]
    assert len(all_puts) == 20
    assert len(set(all_puts)) == 20
    assert len(svc.blobs) == 20
    for r in range(4):
        sub0 = [k for k in put_keys_by_rank[r] if "@sub:0@" in k]
        sub1 = [k for k in put_keys_by_rank[r] if "@sub:1@" in k]
        assert len(sub0) == 1, f"rank {r} should write exactly 1 of 4 MLA chunks"
        assert len(sub1) == 4, f"rank {r} should write all 4 draft chunks"

    # Verify total stored bytes == 1x MLA+Idx + 4x draft.
    mla_idx_block_bytes = (
        src_mla_0[0].nbytes + src_mla_1[0].nbytes + src_idx_0[0].nbytes
    )
    draft_block_bytes = src_draft[0][0].nbytes
    expected_total_bytes = 4 * (mla_idx_block_bytes + 4 * draft_block_bytes)
    assert sum(len(v) for v in svc.blobs.values()) == expected_total_bytes

    # Verify lookup finds all 4 blocks (256 tokens).
    hit = workers[0].lookup(4 * block_size + 1, hashes)
    assert hit is not None and hit.hit_length == 4 * block_size

    # Verify all 4 ranks load bit-exact MLA + Indexer + rank-specific MHA draft!
    dst_block_ids = [0, 3, 4, 6]
    for r in range(4):
        dst_w = _make_worker_for_rank(
            r,
            tp_size=4,
            num_kv_head=64,
            group=group,
            store_service=svc,
            num_blocks=num_blocks,
        )
        dst_mla_0 = torch.zeros_like(src_mla_0)
        dst_mla_1 = torch.zeros_like(src_mla_1)
        dst_idx_0 = torch.zeros_like(src_idx_0)
        dst_draft = torch.zeros_like(src_draft[r])
        dst_layout = dst_w.token_dbs[0].store_layout
        assert isinstance(dst_layout, MixedRankLocalStoreLayout)
        dst_layout.register_kv_caches_by_layer(
            {
                "mla_0": [dst_mla_0],
                "mla_1": [dst_mla_1],
                "idx_0": [dst_idx_0],
                "draft_0": [dst_draft],
            },
            num_blocks,
        )
        recver = KVCacheStoreRecvingThread(
            svc,
            dst_w.coord,
            dst_w.token_dbs,
            block_size,
            tp_rank=r,
            ready_event=MagicMock(),
            group_participates=[True],
        )
        load_req = ReqMeta(
            req_id="req-load",
            token_len_chunk=4 * block_size,
            block_ids=(dst_block_ids,),
            block_hashes=hashes,
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=4 * block_size,
                can_load=True,
                token_len=4 * block_size,
            ),
        )
        recver._load_request(load_req)

        for src_bid, dst_bid in zip(block_ids, dst_block_ids, strict=True):
            assert torch.equal(dst_mla_0[dst_bid], src_mla_0[src_bid])
            assert torch.equal(dst_mla_1[dst_bid], src_mla_1[src_bid])
            assert torch.equal(dst_idx_0[dst_bid], src_idx_0[src_bid])
            assert torch.equal(dst_draft[dst_bid], src_draft[r][src_bid])

    # Evicting 1 shared MLA key (block 2) truncates lookup hit to 2 blocks.
    del svc.blobs[workers[0].token_dbs[0].store_layout.key_for(0, hashes[2])]
    hit2 = workers[0].lookup(4 * block_size + 1, hashes)
    assert hit2 is not None and hit2.hit_length == 2 * block_size

    # Evicting 1 rank's draft key (block 1, rank 3) truncates lookup hit to 1 block.
    del svc.blobs[workers[3].token_dbs[0].store_layout.key_for(1, hashes[1])]
    hit3 = workers[0].lookup(4 * block_size + 1, hashes)
    assert hit3 is not None and hit3.hit_length == 1 * block_size


def test_mixed_rank_local_layout_shared_block_outermost_storage():
    """Verify no cross-shard overwrite when MLA and draft share one backing storage."""
    block_size = 64
    num_blocks = 4
    group = _make_mixed_group(block_size=block_size)
    svc = _InMemoryStoreService()
    w = _make_worker_for_rank(
        0,
        tp_size=4,
        num_kv_head=64,
        group=group,
        store_service=svc,
        num_blocks=num_blocks,
    )
    layout = w.token_dbs[0].store_layout
    assert isinstance(layout, MixedRankLocalStoreLayout)

    # Single block-outermost buffer: [num_blocks, 4_layers, block_size, 8]
    raw = torch.arange(num_blocks * 4 * block_size * 8, dtype=torch.uint8).reshape(
        num_blocks, 4, block_size, 8
    )
    layout.register_kv_caches_by_layer(
        {
            "mla_0": [raw[:, 0]],
            "mla_1": [raw[:, 1]],
            "idx_0": [raw[:, 2]],
            "draft_0": [raw[:, 3]],
        },
        num_blocks,
    )
    addrs, sizes, _ = layout.prepare_values([(0, 64), (0, 64)], [1], [0, 1])
    # Shard 0 has 3 layers * 512 bytes; shard 1 has 1 layer * 512 bytes.
    assert sum(sizes[0]) == 3 * block_size * 8
    assert sum(sizes[1]) == 1 * block_size * 8
    # Disjoint byte ranges!
    s0_ranges = {(a, a + s) for a, s in zip(addrs[0], sizes[0], strict=True)}
    s1_ranges = {(a, a + s) for a, s in zip(addrs[1], sizes[1], strict=True)}
    for a0, b0 in s0_ranges:
        for a1, b1 in s1_ranges:
            assert b0 <= a1 or b1 <= a0


def test_mixed_rank_local_layout_factors_4_and_2():
    """Verify TP=4 with factors (4, 2) and group_put_step=2 writes every key once
    through KVCacheStoreSendingThread, round-trips via KVCacheStoreRecvingThread,
    and reaches KV-event quorum of 2."""
    block_size = 64
    num_blocks = 6
    mla_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        max_tp_shards=1,
    )
    # Explicit GQA-2 layer on TP=4: max_tp_shards=2 -> replicated 2x.
    gqa2_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
        max_tp_shards=2,
    )
    group = KVCacheGroup(
        kv_cache_specs={"mla_0": mla_spec, "gqa_0": gqa2_spec},
        manager_config=FullAttentionManager.layer_config(mla_spec).manager_config,
        block_size=block_size,
        dcp_sharded=False,
    )
    svc = _InMemoryStoreService()
    workers = [
        _make_worker_for_rank(
            r,
            tp_size=4,
            num_kv_head=2,
            group=group,
            store_service=svc,
            num_blocks=num_blocks,
            enable_kv_events=True,
        )
        for r in range(4)
    ]
    assert workers[0]._group_tp_replication_factors == (2,)
    assert workers[0].group_tp_replication_factors == (2,)
    assert workers[0]._lookup_key_prefixes[0] == (
        "gen1@test-mla-hybrid@sub:0@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0",
        "gen1@test-mla-hybrid@sub:1@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0",
        "gen1@test-mla-hybrid@sub:1@tp_rank:1@pcp0@dcp0@pp_rank:0@group:0",
    )

    gen = torch.Generator().manual_seed(42)
    src_mla = torch.randint(
        0, 256, (num_blocks, block_size, 576), dtype=torch.uint8, generator=gen
    )
    src_gqa = [
        torch.randn(
            num_blocks, 2, block_size, 1, 64, dtype=torch.bfloat16, generator=gen
        )
        for _ in range(2)
    ]
    hashes = [BlockHash(bytes([i + 1]) * 32) for i in range(4)]
    src_bids = [1, 2, 3, 4]

    agg = MooncakeStoreKVEvents(
        num_workers=4,
        group_tp_replication_factors=workers[0].group_tp_replication_factors,
    )
    for r, w in enumerate(workers):
        layout = w.token_dbs[0].store_layout
        assert isinstance(layout, MixedRankLocalStoreLayout)
        layout.register_kv_caches_by_layer(
            {"mla_0": [src_mla], "gqa_0": [src_gqa[r // 2]]}, num_blocks
        )
        sender = KVCacheStoreSendingThread(
            svc,
            w.coord,
            w.token_dbs,
            block_size,
            tp_rank=r,
            group_put_steps=w._group_tp_replication_factors,
            kv_role="kv_both",
            ready_event=MagicMock(),
            enable_kv_event=True,
            replicate_config=MagicMock(),
            group_participates=[True],
        )
        req = ReqMeta(
            req_id="req-f42",
            token_len_chunk=4 * block_size,
            block_ids=(src_bids,),
            block_hashes=hashes,
            can_save=True,
            store_job_id=1,
        )
        sender.request_queue = MagicMock()
        sender.stored_requests["req-f42"] = {1}
        sender._handle_request(req)
        agg.add_events(sender.get_kv_events())

    # 4 chunks * (1 shard0 + 2 shard1) = 12 unique keys, 0 duplicates!
    assert len(svc.blobs) == 12
    events = agg.pop_common_events()
    assert len(events) == 4 and all(isinstance(e, BlockStored) for e in events)
    assert not agg.has_events()

    # Round-trip GET on all 4 ranks reconstructs exact MLA + GQA replica tensors.
    for r in range(4):
        dst_w = _make_worker_for_rank(
            r,
            tp_size=4,
            num_kv_head=2,
            group=group,
            store_service=svc,
            num_blocks=num_blocks,
        )
        dst_mla = torch.zeros_like(src_mla)
        dst_gqa = torch.zeros_like(src_gqa[0])
        dst_layout = dst_w.token_dbs[0].store_layout
        assert isinstance(dst_layout, MixedRankLocalStoreLayout)
        dst_layout.register_kv_caches_by_layer(
            {"mla_0": [dst_mla], "gqa_0": [dst_gqa]}, num_blocks
        )
        recver = KVCacheStoreRecvingThread(
            svc,  # type: ignore[arg-type]
            dst_w.coord,
            dst_w.token_dbs,
            block_size,
            tp_rank=r,
            ready_event=MagicMock(),
            group_participates=[True],
        )
        recver._load_request(
            ReqMeta(
                req_id="req-f42-load",
                token_len_chunk=0,
                block_ids=([0, 2, 3, 5],),
                block_hashes=hashes,
                load_spec=LoadSpec(
                    vllm_cached_tokens=0,
                    kvpool_cached_tokens=4 * block_size,
                    can_load=True,
                    token_len=4 * block_size,
                ),
            )
        )
        assert recver.get_and_clear_failed_requests() == set()
        torch.testing.assert_close(dst_mla[[0, 2, 3, 5]], src_mla[src_bids])
        torch.testing.assert_close(dst_gqa[[0, 2, 3, 5]], src_gqa[r // 2][src_bids])


def test_mixed_rank_local_kv_events_require_all_shards():
    """BlockStored is only published when both MLA and all draft shards succeed."""
    block_size = 64
    num_blocks = 4
    group = _make_mixed_group(block_size=block_size)
    svc = _InMemoryStoreService()
    workers = [
        _make_worker_for_rank(
            r,
            tp_size=4,
            num_kv_head=64,
            group=group,
            store_service=svc,
            num_blocks=num_blocks,
        )
        for r in range(4)
    ]
    t = torch.zeros((num_blocks, block_size, 8), dtype=torch.uint8)
    for w in workers:
        layout = w.token_dbs[0].store_layout
        assert isinstance(layout, MixedRankLocalStoreLayout)
        layout.register_kv_caches_by_layer(
            {"mla_0": [t], "mla_1": [t], "idx_0": [t], "draft_0": [t]},
            num_blocks,
        )

    h0 = BlockHash(b"\x11" * 32)
    # Fail shard 0 on rank 0 (owner of chunk 0).
    svc.fail_keys.add(workers[0].token_dbs[0].store_layout.key_for(0, h0))

    aggregator = MooncakeStoreKVEvents(num_workers=4, group_tp_replication_factors=(1,))
    for r, w in enumerate(workers):
        sender = KVCacheStoreSendingThread(
            svc,
            w.coord,
            w.token_dbs,
            block_size,
            tp_rank=r,
            group_put_steps=w._group_tp_replication_factors,
            kv_role="kv_both",
            ready_event=MagicMock(),
            enable_kv_event=True,
            replicate_config=MagicMock(),
            group_participates=[True],
        )
        req = ReqMeta(
            req_id="req-ev",
            token_len_chunk=block_size,
            block_ids=([1],),
            block_hashes=[h0],
            can_save=True,
            store_job_id=1,
        )
        sender.request_queue = MagicMock()
        sender.stored_requests["req-ev"] = {1}
        sender._handle_request(req)
        aggregator.add_events(sender.get_kv_events())

    # Rank 0 failed shard 0 -> only 3 ranks emitted -> NOT common!
    assert len(aggregator.get_all_events()) == 3
    assert aggregator.pop_common_events() == []

    # Now retry with no failures on a fresh hash: all 4 ranks succeed -> 1 common event.
    svc.fail_keys.clear()
    h1 = BlockHash(b"\x22" * 32)
    agg_ok = MooncakeStoreKVEvents(num_workers=4, group_tp_replication_factors=(1,))
    for r, w in enumerate(workers):
        sender = KVCacheStoreSendingThread(
            svc,
            w.coord,
            w.token_dbs,
            block_size,
            tp_rank=r,
            group_put_steps=w._group_tp_replication_factors,
            kv_role="kv_both",
            ready_event=MagicMock(),
            enable_kv_event=True,
            replicate_config=MagicMock(),
            group_participates=[True],
        )
        req = ReqMeta(
            req_id="req-ev-ok",
            token_len_chunk=block_size,
            block_ids=([1],),
            block_hashes=[h1],
            can_save=True,
            store_job_id=2,
        )
        sender.request_queue = MagicMock()
        sender.stored_requests["req-ev-ok"] = {2}
        sender._handle_request(req)
        agg_ok.add_events(sender.get_kv_events())
    assert len(agg_ok.pop_common_events()) == 1


def _register_mixed_caches_for_worker(
    worker: MooncakeStoreWorker,
    num_blocks: int,
    block_size: int,
    *,
    mla_tensors: dict[str, torch.Tensor],
    draft_tensor: torch.Tensor,
) -> dict[str, torch.Tensor]:
    kv_caches = {
        "mla_0": mla_tensors["mla_0"].clone(),
        "mla_1": mla_tensors["mla_1"].clone(),
        "idx_0": mla_tensors["idx_0"].clone(),
        "draft_0": draft_tensor.clone(),
    }
    db = worker.token_dbs[0]
    assert isinstance(db.store_layout, MixedRankLocalStoreLayout)
    db.store_layout.register_kv_caches_by_layer(
        {name: (t,) for name, t in kv_caches.items()},
        num_blocks,
    )
    return kv_caches


def test_mixed_layout_dcp2_tp4_keys_puts_and_roundtrip():
    """TP=4, DCP=2: MLA replicates 2x across (0,2)/(1,3); draft stays 4-way."""
    block_size = 64
    num_blocks = 6
    base_group = _make_mixed_group(block_size=block_size)
    group = KVCacheGroup(
        kv_cache_specs=base_group.kv_cache_specs,
        manager_config=base_group.manager_config,
        block_size=block_size,
        dcp_sharded=True,
    )
    svc = _InMemoryStoreService()

    workers = [
        _make_worker_for_rank(
            tp_rank=r,
            tp_size=4,
            num_kv_head=64,
            group=group,
            store_service=svc,
            num_blocks=num_blocks,
            dcp_size=2,
        )
        for r in range(4)
    ]

    h0 = BlockHash(b"\xa0" * 32)
    h1 = BlockHash(b"\xa1" * 32)
    layouts = [w.token_dbs[0].store_layout for w in workers]
    for layout in layouts:
        assert isinstance(layout, MixedRankLocalStoreLayout)
        assert layout.shard_factors == (2, 1)
        assert layout.local_shard_ids == (0, 1)

    # Shard 0 keys match within each DCP replica pair (0,2) and (1,3), differ across DCP
    assert layouts[0].key_for(0, h0) == layouts[2].key_for(0, h0)
    assert layouts[1].key_for(0, h0) == layouts[3].key_for(0, h0)
    assert layouts[0].key_for(0, h0) != layouts[1].key_for(0, h0)
    # Shard 1 keys are unique across all 4 TP ranks
    assert len({lay.key_for(1, h0) for lay in layouts}) == 4

    # Lookup prefixes: 2 for Shard 0 (dcp0, dcp1) + 4 for Shard 1 = 6 total
    assert len(workers[0]._lookup_key_prefixes[0]) == 6
    assert set(workers[0]._lookup_key_prefixes[0]) == {
        lay.key_for(sid, h0).rsplit("@", 1)[0] for lay in layouts for sid in (0, 1)
    }

    # should_put_shard: each DCP pair writes each chunk exactly once for Shard 0
    for chunk_id in range(4):
        dcp0_writers = [
            r for r in (0, 2) if layouts[r].should_put_shard(0, chunk_id, r, 0)
        ]
        dcp1_writers = [
            r for r in (1, 3) if layouts[r].should_put_shard(0, chunk_id, r, 0)
        ]
        assert len(dcp0_writers) == 1
        assert len(dcp1_writers) == 1
        assert all(layouts[r].should_put_shard(1, chunk_id, r, 0) for r in range(4))

    # Full save round-trip: DCP0 and DCP1 hold distinct MLA bytes;
    # each TP rank holds distinct draft bytes.
    gen = torch.Generator().manual_seed(77)
    dcp_mla = [
        {
            "mla_0": torch.randint(
                0, 256, (num_blocks, block_size, 576), dtype=torch.uint8, generator=gen
            ),
            "mla_1": torch.randint(
                0, 256, (num_blocks, block_size, 576), dtype=torch.uint8, generator=gen
            ),
            "idx_0": torch.randint(
                0, 256, (num_blocks, block_size, 132), dtype=torch.uint8, generator=gen
            ),
        }
        for _ in range(2)
    ]
    rank_draft = [
        torch.randn(
            (num_blocks, 2, block_size, 16, 64), dtype=torch.bfloat16, generator=gen
        )
        for _ in range(4)
    ]
    for r, w in enumerate(workers):
        # Keep cloned tensors alive until sender._handle_request() finishes
        # reading their raw data_ptr() addresses.
        src_caches = _register_mixed_caches_for_worker(
            w,
            num_blocks,
            block_size,
            mla_tensors=dcp_mla[r % 2],
            draft_tensor=rank_draft[r],
        )
        sender = KVCacheStoreSendingThread(
            svc,
            w.coord,
            w.token_dbs,
            block_size,
            tp_rank=r,
            group_put_steps=w._group_tp_replication_factors,
            kv_role="kv_both",
            ready_event=MagicMock(),
            enable_kv_event=False,
            replicate_config=MagicMock(),
            group_participates=[True],
        )
        req = ReqMeta(
            req_id="req-dcp2",
            token_len_chunk=2 * block_size,
            block_ids=([1, 2],),
            block_hashes=[h0, h1],
            can_save=True,
            store_job_id=1,
        )
        sender.request_queue = MagicMock()
        sender.stored_requests["req-dcp2"] = {1}
        sender._handle_request(req)
        del src_caches

    # 2 blocks * (2 Shard 0 keys + 4 Shard 1 keys) = 12 blobs total (not 16)
    assert len(svc.blobs) == 12

    # Verify lookup finds both blocks (128 tokens) across all 6 prefixes.
    hit = workers[0].lookup(2 * block_size + 1, [h0, h1])
    assert hit is not None and hit.hit_length == 2 * block_size

    # Verify all 4 ranks load exact DCP-pair MLA+indexer and rank-local draft!
    dst_block_ids = [0, 3]
    for r in range(4):
        dst_w = _make_worker_for_rank(
            tp_rank=r,
            tp_size=4,
            num_kv_head=64,
            group=group,
            store_service=svc,
            num_blocks=num_blocks,
            dcp_size=2,
        )
        dst_caches = _register_mixed_caches_for_worker(
            dst_w,
            num_blocks,
            block_size,
            mla_tensors={k: torch.zeros_like(v) for k, v in dcp_mla[0].items()},
            draft_tensor=torch.zeros_like(rank_draft[0]),
        )
        recver = KVCacheStoreRecvingThread(
            svc,
            dst_w.coord,
            dst_w.token_dbs,
            block_size,
            tp_rank=r,
            ready_event=MagicMock(),
            group_participates=[True],
        )
        load_req = ReqMeta(
            req_id="req-dcp2-load",
            token_len_chunk=2 * block_size,
            block_ids=(dst_block_ids,),
            block_hashes=[h0, h1],
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=2 * block_size,
                can_load=True,
                token_len=2 * block_size,
            ),
        )
        recver.request_queue = MagicMock()
        recver._handle_request(load_req)
        assert recver.get_and_clear_failed_requests() == set()
        for layer_name in ("mla_0", "mla_1", "idx_0"):
            torch.testing.assert_close(
                dst_caches[layer_name][dst_block_ids],
                dcp_mla[r % 2][layer_name][[1, 2]],
            )
        torch.testing.assert_close(
            dst_caches["draft_0"][dst_block_ids],
            rank_draft[r][[1, 2]],
        )


def test_dcp2_single_factor_pure_mla_group_dedup():
    """TP=4, DCP=2 pure-MLA group activates single-shard dedup (2x),
    round-trips cleanly, and emits BlockStored KV events with quorum=2."""
    block_size = 64
    num_blocks = 4
    mla_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        max_tp_shards=1,
    )
    mla_group = KVCacheGroup(
        kv_cache_specs={"mla_0": mla_spec, "mla_1": mla_spec},
        manager_config=FullAttentionManager.layer_config(mla_spec).manager_config,
        block_size=block_size,
        dcp_sharded=True,
    )
    svc = _InMemoryStoreService()
    workers = [
        _make_worker_for_rank(
            tp_rank=r,
            tp_size=4,
            num_kv_head=64,
            group=mla_group,
            store_service=svc,
            num_blocks=num_blocks,
            dcp_size=2,
            enable_kv_events=True,
        )
        for r in range(4)
    ]

    h0 = BlockHash(b"\xc0" * 32)
    h1 = BlockHash(b"\xc1" * 32)
    layouts = [w.token_dbs[0].store_layout for w in workers]
    for w, layout in zip(workers, layouts, strict=True):
        assert isinstance(layout, MixedRankLocalStoreLayout)
        assert layout.shard_factors == (2,)
        assert layout.local_shard_ids == (0,)
        # Event quorum reflects the deduplicated single shard factor (2),
        # while internal group_put_steps stays 1 so should_put_shard controls DCP.
        assert w._group_tp_replication_factors == (1,)
        assert w.group_tp_replication_factors == (2,)

    assert layouts[0].key_for(0, h0) == layouts[2].key_for(0, h0)
    assert layouts[1].key_for(0, h0) == layouts[3].key_for(0, h0)
    assert layouts[0].key_for(0, h0) != layouts[1].key_for(0, h0)
    assert len(workers[0]._lookup_key_prefixes[0]) == 2

    # Save 2 blocks with KV events enabled and verify exact dedup + event quorum.
    gen = torch.Generator().manual_seed(314)
    dcp_mla = [
        {
            "mla_0": torch.randint(
                0, 256, (num_blocks, block_size, 576), dtype=torch.uint8, generator=gen
            ),
            "mla_1": torch.randint(
                0, 256, (num_blocks, block_size, 576), dtype=torch.uint8, generator=gen
            ),
        }
        for _ in range(2)
    ]
    aggregator = MooncakeStoreKVEvents(
        num_workers=4,
        group_tp_replication_factors=workers[0].group_tp_replication_factors,
    )
    for r, w in enumerate(workers):
        layout = w.token_dbs[0].store_layout
        assert isinstance(layout, MixedRankLocalStoreLayout)
        layout.register_kv_caches_by_layer(
            {k: [v] for k, v in dcp_mla[r % 2].items()}, num_blocks
        )
        sender = KVCacheStoreSendingThread(
            svc,
            w.coord,
            w.token_dbs,
            block_size,
            tp_rank=r,
            group_put_steps=w._group_tp_replication_factors,
            kv_role="kv_both",
            ready_event=MagicMock(),
            enable_kv_event=True,
            replicate_config=MagicMock(),
            group_participates=[True],
        )
        req = ReqMeta(
            req_id="req-dcp2-mla-events",
            token_len_chunk=2 * block_size,
            block_ids=([1, 2],),
            block_hashes=[h0, h1],
            can_save=True,
            store_job_id=1,
        )
        sender.request_queue = MagicMock()
        sender.stored_requests["req-dcp2-mla-events"] = {1}
        sender._handle_request(req)
        aggregator.add_events(sender.get_kv_events())

    # 2 blocks * 2 canonical DCP shards = 4 blobs (2x dedup vs 8).
    assert len(svc.blobs) == 4
    # Both blocks reach quorum (2 emitters * factor 2 >= 4 workers) with zero leak.
    emitted = aggregator.pop_common_events()
    assert len(emitted) == 2
    assert not aggregator.has_events()

    # Lookup + GET round-trip across all 4 ranks.
    hit = workers[0].lookup(2 * block_size + 1, [h0, h1])
    assert hit is not None and hit.hit_length == 2 * block_size
    for r in range(4):
        dst_w = _make_worker_for_rank(
            tp_rank=r,
            tp_size=4,
            num_kv_head=64,
            group=mla_group,
            store_service=svc,
            num_blocks=num_blocks,
            dcp_size=2,
        )
        dst_tensors = {k: torch.zeros_like(v) for k, v in dcp_mla[0].items()}
        dst_layout = dst_w.token_dbs[0].store_layout
        assert isinstance(dst_layout, MixedRankLocalStoreLayout)
        dst_layout.register_kv_caches_by_layer(
            {k: [v] for k, v in dst_tensors.items()}, num_blocks
        )
        recver = KVCacheStoreRecvingThread(
            svc,
            dst_w.coord,
            dst_w.token_dbs,
            block_size,
            tp_rank=r,
            ready_event=MagicMock(),
            group_participates=[True],
        )
        load_req = ReqMeta(
            req_id="req-dcp2-mla-load",
            token_len_chunk=2 * block_size,
            block_ids=([0, 3],),
            block_hashes=[h0, h1],
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=2 * block_size,
                can_load=True,
                token_len=2 * block_size,
            ),
        )
        recver.request_queue = MagicMock()
        recver._handle_request(load_req)
        assert recver.get_and_clear_failed_requests() == set()
        for layer_name in ("mla_0", "mla_1"):
            torch.testing.assert_close(
                dst_tensors[layer_name][[0, 3]],
                dcp_mla[r % 2][layer_name][[1, 2]],
            )


def test_layer_tp_replication_factor_honors_max_tp_shards_and_pcp_dcp_guard():
    """Verify:
    1) Non-MLA AttentionSpec.max_tp_shards overrides model-wide self.num_kv_head
       so replicated non-MLA layers deduplicate and TP-sharded draft layers
       under small num_kv_head are not misclassified as replicated.
    2) PCP > 1 combined with DCP > 1 does not activate MixedRankLocalStoreLayout
       with an invalid tp_rank % dcp_size mapping.
    """
    block_size = 64
    # Target model has num_kv_head=1 (MQA), draft explicitly declares max_tp_shards=4,
    # an auxiliary non-MLA layer explicitly declares max_tp_shards=1, and a second
    # draft layer has max_tp_shards=None with per-GPU num_kv_heads=2 (proving it is
    # TP-sharded and NOT replicated).
    aux_replicated = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
        max_tp_shards=1,
    )
    draft_sharded = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
        max_tp_shards=4,
    )
    draft_multi_head = AttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
    )
    group = KVCacheGroup(
        kv_cache_specs={
            "aux_0": aux_replicated,
            "draft_0": draft_sharded,
            "draft_1": draft_multi_head,
        },
        manager_config=FullAttentionManager.layer_config(aux_replicated).manager_config,
        block_size=block_size,
        dcp_sharded=False,
    )
    svc = _InMemoryStoreService()
    w = _make_worker_for_rank(
        tp_rank=0, tp_size=4, num_kv_head=1, group=group, store_service=svc
    )
    layout = w.token_dbs[0].store_layout
    assert isinstance(layout, MixedRankLocalStoreLayout)
    assert layout.shard_factors == (4, 1)
    assert layout._layer_to_shard == {
        "aux_0": 0,
        "draft_0": 1,
        "draft_1": 1,
    }
    # Non-AttentionSpec KVCacheSpec subclass must also return factor=1 even
    # when num_kv_head < tp_size.
    assert w._layer_tp_replication_factor(MagicMock()) == 1

    # When speculative draft_model_config has more KV heads than the target
    # model (e.g., target num_kv_head=2, draft num_kv_head=4 on TP=4 ->
    # _resolve_num_kv_head returns lcm(2, 4) = 4), a draft
    # AttentionSpec(num_kv_heads=1, max_tp_shards=None) gets factor=1 instead
    # of inheriting target's factor=2.
    fake_vllm_cfg = MagicMock()
    fake_vllm_cfg.model_config.get_total_num_kv_heads.return_value = 2
    draft_cfg = fake_vllm_cfg.speculative_config.draft_model_config
    draft_cfg.get_total_num_kv_heads.return_value = 4
    resolved_kv_head = MooncakeStoreWorker._resolve_num_kv_head(fake_vllm_cfg)
    assert resolved_kv_head == 4

    draft_single_head = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
    )
    group_spec_draft = KVCacheGroup(
        kv_cache_specs={"aux_0": aux_replicated, "draft_0": draft_single_head},
        manager_config=FullAttentionManager.layer_config(aux_replicated).manager_config,
        block_size=block_size,
        dcp_sharded=False,
    )
    w_spec_draft = _make_worker_for_rank(
        tp_rank=0,
        tp_size=4,
        num_kv_head=resolved_kv_head,
        group=group_spec_draft,
        store_service=svc,
    )
    assert isinstance(w_spec_draft.token_dbs[0].store_layout, MixedRankLocalStoreLayout)
    assert w_spec_draft.token_dbs[0].store_layout.shard_factors == (4, 1)

    # Asymmetric PP stages with coprime global factors {3, 2} on TP=6 with
    # enable_kv_events=True: Stage B holding only {2} MUST ALSO stay
    # RankLocalStoreLayout so both stages emit 6 events/block (quorum=1).
    spec_f3_pp = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
        max_tp_shards=2,
    )
    spec_f2_pp = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
        max_tp_shards=3,
    )
    coprime_stage_b = KVCacheGroup(
        kv_cache_specs={"b": spec_f2_pp},
        unprojected_specs=(spec_f3_pp, spec_f2_pp),
        manager_config=FullAttentionManager.layer_config(spec_f2_pp).manager_config,
        block_size=block_size,
        dcp_sharded=False,
    )
    w_coprime_stage_b = _make_worker_for_rank(
        tp_rank=0,
        tp_size=6,
        num_kv_head=6,
        group=coprime_stage_b,
        store_service=svc,
        enable_kv_events=True,
    )
    assert isinstance(w_coprime_stage_b.token_dbs[0].store_layout, RankLocalStoreLayout)
    assert w_coprime_stage_b.group_tp_replication_factors == (1,)

    # PCP > 1 with DCP == 1 allows MixedRankLocalStoreLayout and expands lookup
    # prefixes across all PCP ranks.
    mixed_group_pcp = _make_mixed_group(block_size=block_size)
    w_pcp_only = _make_worker_for_rank(
        tp_rank=0,
        tp_size=4,
        num_kv_head=64,
        group=mixed_group_pcp,
        store_service=svc,
        dcp_size=1,
        pcp_size=2,
    )
    assert isinstance(w_pcp_only.token_dbs[0].store_layout, MixedRankLocalStoreLayout)
    # 2 PCP ranks * (1 shard0 + 4 shard1) = 10 lookup prefixes.
    assert len(w_pcp_only._lookup_key_prefixes[0]) == 10

    # Multi-group HMA (group_id=1) write-ownership rotation aligns with
    # put_step_rank = (tp_rank + group_id) % group_put_step.
    meta_g1 = KeyMetadata("test", 0, 0, 0, 0, group_id=1)
    g1_layouts = [
        MixedRankLocalStoreLayout(
            meta_g1,
            block_size,
            block_size,
            tp_rank=r,
            group_put_step=2,
            layer_replication_factors={"mla_0": 4, "gqa_0": 2},
        )
        for r in range(4)
    ]
    for chunk_id in range(4):
        s0_writers = [
            r
            for r in range(4)
            if (r + 1) % 2 == chunk_id % 2
            and g1_layouts[r].should_put_shard(0, chunk_id, r, group_id=1)
        ]
        s1_writers = [
            r
            for r in range(4)
            if (r + 1) % 2 == chunk_id % 2
            and g1_layouts[r].should_put_shard(1, chunk_id, r, group_id=1)
        ]
        assert len(s0_writers) == 1
        assert len(s1_writers) == 2

    # Coprime factors (3, 2) on TP=6: gcd(3, 2) == 1 (never min(3, 2) == 2).
    # With enable_kv_events=False, MixedRankLocalStoreLayout deduplicates (3, 2);
    # with enable_kv_events=True, it falls back to RankLocalStoreLayout(factor=1).
    spec_f3 = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
        max_tp_shards=2,
    )
    spec_f2 = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
        max_tp_shards=3,
    )
    coprime_group = KVCacheGroup(
        kv_cache_specs={"a": spec_f3, "b": spec_f2},
        manager_config=FullAttentionManager.layer_config(spec_f3).manager_config,
        block_size=block_size,
        dcp_sharded=False,
    )
    w_coprime = _make_worker_for_rank(
        tp_rank=0, tp_size=6, num_kv_head=6, group=coprime_group, store_service=svc
    )
    assert w_coprime._group_tp_replication_factors == (1,)
    assert isinstance(w_coprime.token_dbs[0].store_layout, MixedRankLocalStoreLayout)
    assert w_coprime.token_dbs[0].store_layout.shard_factors == (3, 2)

    w_coprime_ev = _make_worker_for_rank(
        tp_rank=0,
        tp_size=6,
        num_kv_head=6,
        group=coprime_group,
        store_service=svc,
        enable_kv_events=True,
    )
    assert w_coprime_ev._group_tp_replication_factors == (1,)
    assert isinstance(w_coprime_ev.token_dbs[0].store_layout, RankLocalStoreLayout)

    # Non-divisible tp_size % max_tp_shards != 0 (TP=5, max_tp_shards=2) -> factor=1.
    w_nondiv = _make_worker_for_rank(
        tp_rank=0, tp_size=5, num_kv_head=5, group=coprime_group, store_service=svc
    )
    assert w_nondiv._layer_tp_replication_factor(spec_f3) == 1
    assert isinstance(w_nondiv.token_dbs[0].store_layout, RankLocalStoreLayout)

    # Asymmetric multi-factor PP stage ({8, 2} local vs {8, 2, 1} unprojected):
    # With enable_kv_events=True, must stay RankLocalStoreLayout for uniform quorum.
    spec_f8 = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        max_tp_shards=1,
    )
    spec_f2_tp8 = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
        max_tp_shards=4,
    )
    spec_f1_tp8 = AttentionSpec(
        block_size=block_size,
        num_kv_heads=4,
        head_size=64,
        dtype=torch.bfloat16,
    )
    asym_pp_group = KVCacheGroup(
        kv_cache_specs={"mla_0": spec_f8, "aux_0": spec_f2_tp8},
        unprojected_specs=(spec_f8, spec_f2_tp8, spec_f1_tp8),
        manager_config=FullAttentionManager.layer_config(spec_f8).manager_config,
        block_size=block_size,
        dcp_sharded=False,
    )
    w_asym_ev = _make_worker_for_rank(
        tp_rank=0,
        tp_size=8,
        num_kv_head=64,
        group=asym_pp_group,
        store_service=svc,
        enable_kv_events=True,
    )
    assert isinstance(w_asym_ev.token_dbs[0].store_layout, RankLocalStoreLayout)
    assert w_asym_ev.group_tp_replication_factors == (1,)

    w_asym_no_ev = _make_worker_for_rank(
        tp_rank=0,
        tp_size=8,
        num_kv_head=64,
        group=asym_pp_group,
        store_service=svc,
        enable_kv_events=False,
    )
    assert isinstance(w_asym_no_ev.token_dbs[0].store_layout, MixedRankLocalStoreLayout)
    assert w_asym_no_ev.token_dbs[0].store_layout.shard_factors == (8, 2)

    # MixedRankLocalStoreLayout validation guards (non-positive factors, empty views).
    meta = KeyMetadata("m", 0, 0, 0, 0)
    with pytest.raises(ValueError, match="non-empty positive"):
        MixedRankLocalStoreLayout(meta, 64, 64, 0, 1, {"a": 0, "b": 4})
    with pytest.raises(ValueError, match="non-empty positive"):
        MixedRankLocalStoreLayout(meta, 64, 64, 0, 1, {})
    with pytest.raises(ValueError, match="at most one replicated factor"):
        MixedRankLocalStoreLayout(meta, 64, 64, 0, 1, {"a": 4, "b": 2}, dcp_size=2)
    valid_layout = MixedRankLocalStoreLayout(meta, 64, 64, 0, 1, {"a": 4, "b": 1})
    with pytest.raises(NotImplementedError):
        valid_layout.register_kv_caches([], 4)
    with pytest.raises(ValueError, match="Missing KV cache tensor"):
        valid_layout.register_kv_caches_by_layer(
            {"a": [], "b": [torch.zeros((4, 64), dtype=torch.uint8)]}, 4
        )

    # PCP=2 + TP=4 + DCP=2: DCP spans PCP, not tp_rank % dcp_size; must stay rank-local.
    mixed_group = _make_mixed_group(block_size=block_size)
    w_pcp_dcp = _make_worker_for_rank(
        tp_rank=0,
        tp_size=4,
        num_kv_head=64,
        group=mixed_group,
        store_service=svc,
        dcp_size=2,
        pcp_size=2,
    )
    assert isinstance(w_pcp_dcp.token_dbs[0].store_layout, RankLocalStoreLayout)
    assert not isinstance(
        w_pcp_dcp.token_dbs[0].store_layout, MixedRankLocalStoreLayout
    )


def test_asymmetric_pp_stage_single_factor_dedup_and_kv_events_guard():
    """On a PP stage that holds only MLA layers while another PP stage holds
    a TP-sharded draft layer (unprojected_specs includes draft, group_factor=1):
    - With enable_kv_events=False, the pure-MLA stage still deduplicates (4x).
    - With enable_kv_events=True, it stays RankLocalStoreLayout so per-stage
      event emission matches the global group quorum of 1.
    """
    block_size = 64
    mla_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        max_tp_shards=1,
    )
    draft_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=4,
        head_size=64,
        dtype=torch.bfloat16,
    )
    stage0_group = KVCacheGroup(
        kv_cache_specs={"mla_0": mla_spec, "mla_1": mla_spec},
        unprojected_specs=(mla_spec, draft_spec),
        manager_config=FullAttentionManager.layer_config(mla_spec).manager_config,
        block_size=block_size,
        dcp_sharded=False,
    )
    svc = _InMemoryStoreService()

    w_no_events = _make_worker_for_rank(
        tp_rank=0,
        tp_size=4,
        num_kv_head=64,
        group=stage0_group,
        store_service=svc,
        enable_kv_events=False,
    )
    assert isinstance(w_no_events.token_dbs[0].store_layout, MixedRankLocalStoreLayout)
    assert w_no_events.token_dbs[0].store_layout.shard_factors == (4,)
    assert len(w_no_events._lookup_key_prefixes[0]) == 1

    w_with_events = _make_worker_for_rank(
        tp_rank=0,
        tp_size=4,
        num_kv_head=64,
        group=stage0_group,
        store_service=svc,
        enable_kv_events=True,
    )
    assert isinstance(w_with_events.token_dbs[0].store_layout, RankLocalStoreLayout)
    assert w_with_events.group_tp_replication_factors == (1,)


def test_worker_register_kv_caches_and_boundary_puts_mixed_layout():
    """Verify MooncakeStoreWorker.register_kv_caches dispatches to
    MixedRankLocalStoreLayout.register_kv_caches_by_layer (and errors on
    missing layers), and _boundary_puts filters replicated shards per rank."""
    block_size = 64
    num_blocks = 4
    group = _make_mixed_group(block_size=block_size)
    svc = _InMemoryStoreService()

    w = _make_worker_for_rank(
        tp_rank=0,
        tp_size=4,
        num_kv_head=64,
        group=group,
        store_service=svc,
        num_blocks=num_blocks,
    )
    w.can_put = False
    w.num_recv_threads = 0
    w.kv_recv_threads = []
    w.kv_send_thread = None
    w._is_hma_required = False
    w._device_regions = {}

    kv_caches = {
        "mla_0": torch.zeros((num_blocks, block_size, 576), dtype=torch.uint8),
        "mla_1": torch.zeros((num_blocks, block_size, 576), dtype=torch.uint8),
        "idx_0": torch.zeros((num_blocks, block_size, 132), dtype=torch.uint8),
        "draft_0": torch.zeros(
            (num_blocks, 2, block_size, 16, 64), dtype=torch.bfloat16
        ),
    }

    # Missing layer raises a clear ValueError before registering.
    incomplete = {k: v for k, v in kv_caches.items() if k != "draft_0"}
    with pytest.raises(ValueError, match="Missing KV cache tensors"):
        w.register_kv_caches(incomplete)

    # Full cache dict registers both sub-shards cleanly.
    w.register_kv_caches(kv_caches)
    layout = w.token_dbs[0].store_layout
    assert isinstance(layout, MixedRankLocalStoreLayout)
    assert len(layout._shard_layouts[0].kv_caches_base_addr) == 3
    assert len(layout._shard_layouts[1].kv_caches_base_addr) == 1

    # Verify _boundary_puts deduplicates Shard 0 across 4 ranks while writing
    # Shard 1 on every rank.
    workers = [
        _make_worker_for_rank(
            tp_rank=r,
            tp_size=4,
            num_kv_head=64,
            group=group,
            store_service=svc,
            num_blocks=num_blocks,
        )
        for r in range(4)
    ]
    h0 = BlockHash(b"\xd0" * 32)
    req = ReqMeta(
        req_id="req-boundary",
        token_len_chunk=block_size,
        block_ids=([1],),
        block_hashes=[h0],
        can_save=True,
        store_job_id=1,
        boundary_puts=((0, 1, block_size),),
    )
    boundary_keys_by_rank: list[list[str]] = []
    for r, rw in enumerate(workers):
        rank_caches = _register_mixed_caches_for_worker(
            rw,
            num_blocks,
            block_size,
            mla_tensors={k: v for k, v in kv_caches.items() if k != "draft_0"},
            draft_tensor=kv_caches["draft_0"],
        )
        sender = KVCacheStoreSendingThread(
            svc,
            rw.coord,
            rw.token_dbs,
            block_size,
            tp_rank=r,
            group_put_steps=rw._group_tp_replication_factors,
            kv_role="kv_both",
            ready_event=MagicMock(),
            enable_kv_event=False,
            replicate_config=MagicMock(),
            group_participates=[True],
        )
        puts = sender._boundary_puts(req)
        boundary_keys_by_rank.append([k for k, _, _, _ in puts])
        del rank_caches

    all_boundary_keys = [k for ks in boundary_keys_by_rank for k in ks]
    shard0_keys = [k for k in all_boundary_keys if "@sub:0@" in k]
    shard1_keys = [k for k in all_boundary_keys if "@sub:1@" in k]
    assert len(shard0_keys) == 1
    assert len(shard1_keys) == 4
    assert len(set(shard1_keys)) == 4


def test_pp_dcp_empty_stage_kv_events_quorum():
    """PP > 1 + DCP > 1 + enable_kv_events=True with an empty PP stage:
    - Pure-replicated single-stage group (min_unprojected_factor=2 > group_factor=1)
      falls back to RankLocalStoreLayout on both stages so KV-event quorum agrees.
    - Same group with enable_kv_events=False or pp_size=1 still deduplicates (2x).
    - Mixed {mla(2), draft(1)} group (min_unprojected_factor=1 == group_factor)
      keeps MixedRankLocalStoreLayout even with PP > 1 + DCP > 1 + KV events.
    """
    block_size = 64
    num_blocks = 4
    mla_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        max_tp_shards=1,
    )
    mgr_cfg = FullAttentionManager.layer_config(mla_spec).manager_config
    empty_stage_group = KVCacheGroup(
        kv_cache_specs={},
        unprojected_specs=(mla_spec,),
        manager_config=mgr_cfg,
        block_size=block_size,
        dcp_sharded=True,
    )
    owning_stage_group = KVCacheGroup(
        kv_cache_specs={"draft_mla": mla_spec},
        unprojected_specs=(mla_spec,),
        manager_config=mgr_cfg,
        block_size=block_size,
        dcp_sharded=True,
    )
    svc = _InMemoryStoreService()

    # 1) PP=2, TP=4, DCP=2, enable_kv_events=True: both stages must agree on
    #    RankLocalStoreLayout and group_tp_replication_factors == (1,).
    pp0_workers = [
        _make_worker_for_rank(
            tp_rank=r,
            tp_size=4,
            num_kv_head=64,
            group=empty_stage_group,
            store_service=svc,
            num_blocks=num_blocks,
            dcp_size=2,
            pp_rank=0,
            pp_size=2,
            enable_kv_events=True,
        )
        for r in range(4)
    ]
    pp1_workers = [
        _make_worker_for_rank(
            tp_rank=r,
            tp_size=4,
            num_kv_head=64,
            group=owning_stage_group,
            store_service=svc,
            num_blocks=num_blocks,
            dcp_size=2,
            pp_rank=1,
            pp_size=2,
            enable_kv_events=True,
        )
        for r in range(4)
    ]
    for w in (*pp0_workers, *pp1_workers):
        assert isinstance(w.token_dbs[0].store_layout, RankLocalStoreLayout)
        assert not isinstance(w.token_dbs[0].store_layout, MixedRankLocalStoreLayout)
        assert w.group_tp_replication_factors == (1,)

    # Simulate all 8 workers (4 on PP0 + 4 on PP1) storing block 0 and check
    # that MooncakeStoreKVEvents reaches exact quorum with zero leaked counters.
    dummy_cache = torch.zeros((num_blocks, block_size, 576), dtype=torch.uint8)
    for w in (*pp0_workers, *pp1_workers):
        w.token_dbs[0].store_layout.register_kv_caches([dummy_cache], num_blocks)

    h0 = BlockHash(b"\xe0" * 32)
    aggregator = MooncakeStoreKVEvents(
        num_workers=8,
        group_tp_replication_factors=pp0_workers[0].group_tp_replication_factors,
    )
    for stage_workers in (pp0_workers, pp1_workers):
        for r, w in enumerate(stage_workers):
            sender = KVCacheStoreSendingThread(
                svc,
                w.coord,
                w.token_dbs,
                block_size,
                tp_rank=r,
                group_put_steps=w._group_tp_replication_factors,
                kv_role="kv_both",
                ready_event=MagicMock(),
                enable_kv_event=True,
                replicate_config=MagicMock(),
                group_participates=[True],
            )
            req = ReqMeta(
                req_id="req-pp-dcp-ev",
                token_len_chunk=block_size,
                block_ids=([1],),
                block_hashes=[h0],
                can_save=True,
                store_job_id=1,
            )
            sender.request_queue = MagicMock()
            sender.stored_requests["req-pp-dcp-ev"] = {1}
            sender._handle_request(req)
            aggregator.add_events(sender.get_kv_events())

    assert len(aggregator.pop_common_events()) == 1
    assert not aggregator._event_counter

    # 2) Same PP=2 + DCP=2 owning stage with enable_kv_events=False keeps 2x dedup.
    w_no_ev = _make_worker_for_rank(
        tp_rank=0,
        tp_size=4,
        num_kv_head=64,
        group=owning_stage_group,
        store_service=svc,
        dcp_size=2,
        pp_rank=1,
        pp_size=2,
        enable_kv_events=False,
    )
    assert isinstance(w_no_ev.token_dbs[0].store_layout, MixedRankLocalStoreLayout)
    assert w_no_ev.token_dbs[0].store_layout.shard_factors == (2,)

    # 3) Single-stage (PP=1) + DCP=2 + enable_kv_events=True keeps 2x dedup.
    w_pp1_ev = _make_worker_for_rank(
        tp_rank=0,
        tp_size=4,
        num_kv_head=64,
        group=owning_stage_group,
        store_service=svc,
        dcp_size=2,
        pp_rank=0,
        pp_size=1,
        enable_kv_events=True,
    )
    assert isinstance(w_pp1_ev.token_dbs[0].store_layout, MixedRankLocalStoreLayout)
    assert w_pp1_ev.token_dbs[0].store_layout.shard_factors == (2,)
    assert w_pp1_ev.group_tp_replication_factors == (2,)

    # 4) Mixed {mla(2), draft(1)} under PP=2 + DCP=2 + enable_kv_events=True
    #    has min_unprojected_factor == 1 == group_factor, so dedup stays active.
    base_mixed = _make_mixed_group(block_size=block_size)
    mixed_dcp_group = KVCacheGroup(
        kv_cache_specs=base_mixed.kv_cache_specs,
        manager_config=base_mixed.manager_config,
        block_size=block_size,
        dcp_sharded=True,
    )
    w_mixed_pp_ev = _make_worker_for_rank(
        tp_rank=0,
        tp_size=4,
        num_kv_head=64,
        group=mixed_dcp_group,
        store_service=svc,
        dcp_size=2,
        pp_rank=1,
        pp_size=2,
        enable_kv_events=True,
    )
    assert isinstance(
        w_mixed_pp_ev.token_dbs[0].store_layout, MixedRankLocalStoreLayout
    )
    assert w_mixed_pp_ev.token_dbs[0].store_layout.shard_factors == (2, 1)
    assert w_mixed_pp_ev.group_tp_replication_factors == (1,)
