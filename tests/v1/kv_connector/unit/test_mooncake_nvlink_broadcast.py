# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for striped replicated KV loads and CUDA-IPC NVLink broadcast."""

import ctypes
import threading
import time
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.kv_connector.unit.test_mooncake_mixed_dedup import (
    _InMemoryStoreService,
    _make_mixed_group,
    _make_worker_for_rank,
    _register_mixed_caches_for_worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.broadcast import (
    _attach_shm_untracked,
    _BarrierAbortedError,
    _CudaIpcReplicaGroup,
    _ReplicatedShardBroadcaster,
    _ShardBroadcastOp,
    _ShmReplicaBarrier,
    init_replicated_shard_broadcaster,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (
    KVCacheGroup,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    LoadSpec,
    MooncakeStoreConnectorMetadata,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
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
from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec


class _InProcessMockCommunicator:
    """Thread-safe in-process CPU communicator matching `_CudaIpcReplicaGroup`."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._barrier = threading.Barrier(world_size)
        self._err_slots: list[bool] = [False] * world_size
        self._gather_slots: list[torch.Tensor | None] = [None] * world_size

    def make_rank_handle(self, rank: int) -> "_MockRankComm":
        return _MockRankComm(self, rank)

    def sync_error(self, rank: int, had_error: bool) -> bool:
        self._err_slots[rank] = had_error
        self._barrier.wait()
        any_err = any(self._err_slots)
        self._barrier.wait()
        return any_err

    def all_gather(
        self, rank: int, output_tensor: torch.Tensor, input_tensor: torch.Tensor
    ) -> None:
        self._gather_slots[rank] = input_tensor.clone()
        self._barrier.wait()
        rows_per_rank = input_tensor.shape[0]
        slot_idx = 0
        for r in range(self.world_size):
            if r == rank:
                continue
            slot = self._gather_slots[r]
            assert slot is not None
            output_tensor[
                slot_idx * rows_per_rank : (slot_idx + 1) * rows_per_rank
            ].copy_(slot)
            slot_idx += 1
        self._barrier.wait()

    def abort(self) -> None:
        self._barrier.abort()


class _MockRankComm:
    def __init__(self, backend: _InProcessMockCommunicator, rank: int) -> None:
        self._backend = backend
        self._rank = rank

    def sync_error(self, had_error: bool) -> bool:
        return self._backend.sync_error(self._rank, had_error)

    def all_gather(
        self, output_tensor: torch.Tensor, input_tensor: torch.Tensor, stream=None
    ) -> None:
        self._backend.all_gather(self._rank, output_tensor, input_tensor)

    def abort(self) -> None:
        self._backend.abort()


class _CountingStoreService(_InMemoryStoreService):
    """Tracks per-rank get calls and supports per-key failure injection / delays."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self.get_keys_by_rank: dict[int, list[str]] = {}
        self.get_fail_keys: set[str] = set()
        self.delay_keys: dict[str, float] = {}

    def get_for_rank(
        self,
        tp_rank: int,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
    ) -> list[int]:
        for k in keys:
            delay = self.delay_keys.get(k, 0.0)
            if delay > 0:
                time.sleep(delay)
        with self._lock:
            self.get_keys_by_rank.setdefault(tp_rank, []).extend(keys)
            res: list[int] = []
            for k, key_addrs, key_sizes in zip(keys, addrs, sizes, strict=True):
                if k in self.get_fail_keys:
                    res.append(-707)
                    continue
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


class _RankBoundStoreService:
    def __init__(self, shared: _CountingStoreService, tp_rank: int) -> None:
        import queue

        self._shared = shared
        self._tp_rank = tp_rank
        self.store = shared.store
        self.save_queue: queue.Queue = queue.Queue()
        self.load_queue: queue.Queue = queue.Queue()

    def check_save_exists(self, keys: list[str]) -> list[int]:
        return self._shared.check_save_exists(keys)

    def put(self, keys, addrs, sizes, replicate_config):
        return self._shared.put(keys, addrs, sizes, replicate_config)

    def get(self, keys, addrs, sizes):
        return self._shared.get_for_rank(self._tp_rank, keys, addrs, sizes)


@pytest.mark.parametrize(
    ("dcp_size", "num_req_blocks", "staging_bytes_per_rank"),
    [
        # DCP=1, factor=4, uneven 7 blocks (ranks fetch 2,2,2,1),
        # tiny 1-block staging loop
        (1, 7, 1),
        # DCP=1, factor=4, 1 block (ranks 1,2,3 fetch ZERO Shard 0 TCP keys!)
        (1, 1, 32 * 1024 * 1024),
        # DCP=2, factor=2, strided groups (0,2) and (1,3), uneven 5 blocks, tiny staging
        (2, 5, 1),
    ],
)
def test_nvlink_broadcaster_striped_tcp_and_exact_replication(
    dcp_size: int, num_req_blocks: int, staging_bytes_per_rank: int
):
    """Striped TCP + NVLink AllGather cuts Shard 0 TCP reads by `factor` and
    replicates every byte accurately across all ranks."""
    block_size = 64
    num_blocks = num_req_blocks + 3
    group = _make_mixed_group(block_size=block_size)
    shared_svc = _CountingStoreService()

    # Build source workers & populate Mooncake store
    gen = torch.Generator().manual_seed(123 + dcp_size * 10 + num_req_blocks)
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
        for _ in range(dcp_size)
    ]
    rank_draft = [
        torch.randn(
            (num_blocks, 2, block_size, 16, 64), dtype=torch.bfloat16, generator=gen
        )
        for _ in range(4)
    ]
    hashes = [BlockHash(bytes([0x40 + i]) * 32) for i in range(num_req_blocks)]
    # Block ID 0 is NULL_BLOCK_ID in vLLM; real blocks start at 1.
    src_block_ids = [i + 1 for i in range(num_req_blocks)]

    for r in range(4):
        w = _make_worker_for_rank(
            r, 4, 64, group, shared_svc, num_blocks=num_blocks, dcp_size=dcp_size
        )
        src_caches = _register_mixed_caches_for_worker(
            w,
            num_blocks,
            block_size,
            mla_tensors=dcp_mla[r % dcp_size],
            draft_tensor=rank_draft[r],
        )
        sender = KVCacheStoreSendingThread(
            shared_svc,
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
            req_id="req-save",
            token_len_chunk=num_req_blocks * block_size,
            block_ids=(src_block_ids,),
            block_hashes=hashes,
            can_save=True,
            store_job_id=1,
        )
        sender.request_queue = MagicMock()
        sender.stored_requests["req-save"] = {1}
        sender._handle_request(req)
        del src_caches

    # Build destination workers with zeroed caches + mock in-process communicators
    dst_workers = [
        _make_worker_for_rank(
            r, 4, 64, group, shared_svc, num_blocks=num_blocks, dcp_size=dcp_size
        )
        for r in range(4)
    ]
    zero_mla = {k: torch.zeros_like(v) for k, v in dcp_mla[0].items()}
    zero_draft = torch.zeros_like(rank_draft[0])
    dst_caches = [
        _register_mixed_caches_for_worker(
            w, num_blocks, block_size, mla_tensors=zero_mla, draft_tensor=zero_draft
        )
        for w in dst_workers
    ]

    # Create mock communicators per replica group
    replica_groups = sorted(
        {w.token_dbs[0].store_layout.shard_replica_tp_ranks(0) for w in dst_workers}
    )
    backends = {rg: _InProcessMockCommunicator(len(rg)) for rg in replica_groups}

    broadcasters: list[_ReplicatedShardBroadcaster] = []
    recv_threads: list[KVCacheStoreRecvingThread] = []
    for r, w in enumerate(dst_workers):
        rg = w.token_dbs[0].store_layout.shard_replica_tp_ranks(0)
        comm = backends[rg].make_rank_handle(rg.index(r))
        bc = _ReplicatedShardBroadcaster(
            {rg: comm},
            torch.device("cpu"),
            staging_bytes_per_rank=staging_bytes_per_rank,
        )
        broadcasters.append(bc)
        rank_svc = _RankBoundStoreService(shared_svc, r)
        rt = KVCacheStoreRecvingThread(
            rank_svc,  # type: ignore[arg-type]
            w.coord,
            w.token_dbs,
            block_size,
            tp_rank=r,
            ready_event=threading.Event(),
            group_participates=[True],
            shard_broadcaster=bc,
        )
        recv_threads.append(rt)

    # Load into shifted block IDs [2, 3, ...] to verify indirect indexing
    dst_block_ids = [i + 2 for i in range(num_req_blocks)]
    try:
        for bc in broadcasters:
            bc.enqueue_request("req-load")

        # Run all 4 recv threads concurrently
        threads = []
        for rt in recv_threads:
            req = ReqMeta(
                req_id="req-load",
                token_len_chunk=0,
                block_ids=(dst_block_ids,),
                block_hashes=hashes,
                load_spec=LoadSpec(
                    vllm_cached_tokens=0,
                    kvpool_cached_tokens=num_req_blocks * block_size,
                    can_load=True,
                ),
            )
            req.load_spec.token_len = num_req_blocks * block_size  # type: ignore[union-attr]
            rt.request_queue = MagicMock()
            t = threading.Thread(target=rt._handle_request, args=(req,))
            t.start()
            threads.append(t)
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive()

        # Wait for all broadcasters to finish
        for bc in broadcasters:
            deadline = time.monotonic() + 10.0
            done: set[str] = set()
            while "req-load" not in done and time.monotonic() < deadline:
                done |= bc.get_and_clear_finished_requests()
                time.sleep(0.005)
            assert "req-load" in done
            assert bc.get_and_clear_failed_requests() == set()
            assert bc.get_and_clear_block_ids_with_load_errors() == set()

        # Verify TCP read count: each Shard 0 key read ONCE per DCP group
        # (not `factor` times).
        shard0_gets = sum(
            1
            for keys in shared_svc.get_keys_by_rank.values()
            for k in keys
            if "@sub:0" in k
        )
        shard1_gets = sum(
            1
            for keys in shared_svc.get_keys_by_rank.values()
            for k in keys
            if "@sub:1" in k
        )
        assert shard0_gets == num_req_blocks * dcp_size
        assert shard1_gets == num_req_blocks * 4

        # Verify exact byte-for-byte match across all 4 ranks and all layers
        for r in range(4):
            for layer_name in ("mla_0", "mla_1", "idx_0"):
                torch.testing.assert_close(
                    dst_caches[r][layer_name][dst_block_ids],
                    dcp_mla[r % dcp_size][layer_name][src_block_ids],
                )
            torch.testing.assert_close(
                dst_caches[r]["draft_0"][dst_block_ids],
                rank_draft[r][src_block_ids],
            )
    finally:
        for bc in broadcasters:
            bc.close()


def test_nvlink_broadcaster_propagates_single_rank_failure_and_fifo_order():
    """Verify:
    1) A -707 error on ONLY Rank 2 for a replicated Shard 0 key propagates via
       `sync_error` so ALL 4 ranks report failure cleanly without deadlock.
    2) Multiple queued requests finishing TCP out of order drain in strict FIFO
       order without barrier mismatch.
    """
    block_size = 64
    num_blocks = 10
    group = _make_mixed_group(block_size=block_size)
    shared_svc = _CountingStoreService()

    gen = torch.Generator().manual_seed(999)
    mla = {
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
    draft = [
        torch.randn(
            (num_blocks, 2, block_size, 16, 64), dtype=torch.bfloat16, generator=gen
        )
        for _ in range(4)
    ]
    hashes_a = [BlockHash(bytes([0x80 + i]) * 32) for i in range(4)]
    hashes_b = [BlockHash(bytes([0x90 + i]) * 32) for i in range(4)]

    for r in range(4):
        w = _make_worker_for_rank(r, 4, 64, group, shared_svc, num_blocks=num_blocks)
        src_caches = _register_mixed_caches_for_worker(
            w, num_blocks, block_size, mla_tensors=mla, draft_tensor=draft[r]
        )
        sender = KVCacheStoreSendingThread(
            shared_svc,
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
        for req_id, b_ids, h_list in [
            ("save-a", [1, 2, 3, 4], hashes_a),
            ("save-b", [5, 6, 7, 8], hashes_b),
        ]:
            req = ReqMeta(
                req_id=req_id,
                token_len_chunk=4 * block_size,
                block_ids=(b_ids,),
                block_hashes=h_list,
                can_save=True,
                store_job_id=1,
            )
            sender.request_queue = MagicMock()
            sender.stored_requests[req_id] = {1}
            sender._handle_request(req)
        del src_caches

    dst_workers = [
        _make_worker_for_rank(r, 4, 64, group, shared_svc, num_blocks=num_blocks)
        for r in range(4)
    ]
    dst_caches = [
        _register_mixed_caches_for_worker(
            w,
            num_blocks,
            block_size,
            mla_tensors={k: torch.zeros_like(v) for k, v in mla.items()},
            draft_tensor=torch.zeros_like(draft[0]),
        )
        for w in dst_workers
    ]

    # Inject -707 ONLY on Rank 2's chunk (chunk 2 of req-fail -> hashes_a[2])
    fail_key = dst_workers[2].token_dbs[0].store_layout.key_for(0, hashes_a[2])
    shared_svc.get_fail_keys.add(fail_key)
    # Delay Rank 0's key on req-fail so req-ok finishes TCP BEFORE req-fail on Rank 0!
    delay_key = dst_workers[0].token_dbs[0].store_layout.key_for(0, hashes_a[0])
    shared_svc.delay_keys[delay_key] = 0.05

    rg = (0, 1, 2, 3)
    backend = _InProcessMockCommunicator(4)
    broadcasters = [
        _ReplicatedShardBroadcaster(
            {rg: backend.make_rank_handle(r)}, torch.device("cpu")
        )
        for r in range(4)
    ]
    recv_threads = [
        KVCacheStoreRecvingThread(
            _RankBoundStoreService(shared_svc, r),  # type: ignore[arg-type]
            w.coord,
            w.token_dbs,
            block_size,
            tp_rank=r,
            ready_event=threading.Event(),
            group_participates=[True],
            shard_broadcaster=broadcasters[r],
        )
        for r, w in enumerate(dst_workers)
    ]

    try:
        # Enqueue in deterministic FIFO order: req-fail first, then req-ok
        for bc in broadcasters:
            bc.enqueue_request("req-fail")
            bc.enqueue_request("req-ok")

        # Run both requests concurrently per rank (out-of-order TCP completion!)
        threads = []
        for rt in recv_threads:
            rt.request_queue = MagicMock()
            for req_id, b_ids, h_list in [
                ("req-fail", [1, 2, 3, 4], hashes_a),
                ("req-ok", [5, 6, 7, 8], hashes_b),
            ]:
                req = ReqMeta(
                    req_id=req_id,
                    token_len_chunk=0,
                    block_ids=(b_ids,),
                    block_hashes=h_list,
                    load_spec=LoadSpec(
                        vllm_cached_tokens=0,
                        kvpool_cached_tokens=4 * block_size,
                        can_load=True,
                    ),
                )
                req.load_spec.token_len = 4 * block_size  # type: ignore[union-attr]
                t = threading.Thread(target=rt._handle_request, args=(req,))
                t.start()
                threads.append(t)
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive()

        for r, bc in enumerate(broadcasters):
            deadline = time.monotonic() + 10.0
            done: set[str] = set()
            while len(done) < 2 and time.monotonic() < deadline:
                done |= bc.get_and_clear_finished_requests()
                time.sleep(0.005)
            assert done == {"req-fail", "req-ok"}
            # Every single rank must report req-fail as failed (propagated from Rank 2!)
            assert bc.get_and_clear_failed_requests() == {"req-fail"}
            assert bc.get_and_clear_block_ids_with_load_errors() == {1, 2, 3, 4}
            # Meanwhile req-ok succeeded and replicated every byte accurately!
            for layer_name in ("mla_0", "mla_1", "idx_0"):
                torch.testing.assert_close(
                    dst_caches[r][layer_name][5:9],
                    mla[layer_name][5:9],
                )
            torch.testing.assert_close(
                dst_caches[r]["draft_0"][5:9],
                draft[r][5:9],
            )
    finally:
        for bc in broadcasters:
            bc.close()


def test_dcp2_single_factor_pure_mla_group_dedup_and_broadcast():
    """Under TP=4, DCP=2 with separate KVCacheGroups (Group 0 = pure MLA/indexer
    layers with factor=2; Group 1 = MHA draft with factor=1), Group 0 must
    activate single-shard MixedRankLocalStoreLayout (2x storage dedup + strided
    (0,2)/(1,3) NVLink broadcast) while Group 1 stays rank-local."""
    block_size = 64
    num_blocks = 12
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
    group = KVCacheGroup(
        kv_cache_specs={"mla_0": mla_spec, "mla_1": mla_spec, "idx_0": idx_spec},
        manager_config=FullAttentionManager.layer_config(mla_spec).manager_config,
        block_size=block_size,
        dcp_sharded=True,
    )
    svc = _InMemoryStoreService()
    workers = [
        _make_worker_for_rank(
            r,
            tp_size=4,
            num_kv_head=64,
            group=group,
            store_service=svc,
            num_blocks=num_blocks,
            dcp_size=2,
        )
        for r in range(4)
    ]
    layouts = [w.token_dbs[0].store_layout for w in workers]
    assert all(isinstance(lay, MixedRankLocalStoreLayout) for lay in layouts)
    for r, lay in enumerate(layouts):
        assert isinstance(lay, MixedRankLocalStoreLayout)
        assert lay.shard_factors == (2,)
        assert lay.local_shard_ids == (0,)
        assert lay.shard_replica_rank(0) == r // 2
        assert lay.shard_replica_tp_ranks(0) == ((0, 2) if r % 2 == 0 else (1, 3))

    # Lookup prefixes should only contain 2 canonical DCP keys (not 4 TP ranks!)
    assert len(workers[0]._lookup_key_prefixes[0]) == 2

    # Save 6 blocks with 8-byte aligned MLA tensors (exercises int64 wide path)
    gen = torch.Generator().manual_seed(2026)
    dcp_src = [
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
    hashes = [BlockHash(bytes([20 + i]) * 32) for i in range(6)]
    b_ids = list(range(1, 7))
    for r, w in enumerate(workers):
        layout = w.token_dbs[0].store_layout
        assert isinstance(layout, MixedRankLocalStoreLayout)
        layout.register_kv_caches_by_layer(
            {k: [v] for k, v in dcp_src[r % 2].items()}, num_blocks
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
            req_id="req-pure-mla-dcp2",
            token_len_chunk=6 * block_size,
            block_ids=(b_ids,),
            block_hashes=hashes,
            can_save=True,
            store_job_id=1,
        )
        sender.request_queue = MagicMock()
        sender.stored_requests["req-pure-mla-dcp2"] = {1}
        sender._handle_request(req)

    # 6 blocks * 2 canonical DCP shards = 12 blobs (2x dedup vs 24!)
    assert len(svc.blobs) == 12

    # Load into fresh workers with striped TCP + NVLink (0,2)/(1,3) broadcast
    dst_workers = [
        _make_worker_for_rank(
            r,
            tp_size=4,
            num_kv_head=64,
            group=group,
            store_service=svc,
            num_blocks=num_blocks,
            dcp_size=2,
        )
        for r in range(4)
    ]
    dst_caches = [
        {
            "mla_0": torch.zeros((num_blocks, block_size, 576), dtype=torch.uint8),
            "mla_1": torch.zeros((num_blocks, block_size, 576), dtype=torch.uint8),
            "idx_0": torch.zeros((num_blocks, block_size, 132), dtype=torch.uint8),
        }
        for _ in range(4)
    ]
    for r, w in enumerate(dst_workers):
        layout = w.token_dbs[0].store_layout
        assert isinstance(layout, MixedRankLocalStoreLayout)
        layout.register_kv_caches_by_layer(
            {k: [v] for k, v in dst_caches[r].items()}, num_blocks
        )

    backends = {
        (0, 2): _InProcessMockCommunicator(2),
        (1, 3): _InProcessMockCommunicator(2),
    }
    broadcasters = []
    recv_threads = []
    get_keys_by_rank: list[list[str]] = [[] for _ in range(4)]

    class _CountingSvc:
        def __init__(self, inner: _InMemoryStoreService, rank_idx: int) -> None:
            self._inner = inner
            self._rank_idx = rank_idx
            self.store = inner.store
            self.load_queue = inner.load_queue

        def get(self, keys, addrs, sizes):
            get_keys_by_rank[self._rank_idx].extend(keys)
            return self._inner.get(keys, addrs, sizes)

    for r, w in enumerate(dst_workers):
        g_key = (0, 2) if r % 2 == 0 else (1, 3)
        comm = backends[g_key].make_rank_handle(r // 2)
        bc = _ReplicatedShardBroadcaster(
            {g_key: comm},
            device=torch.device("cpu"),
            staging_bytes_per_rank=64 * 1024 * 1024,
        )
        broadcasters.append(bc)
        recv_threads.append(
            KVCacheStoreRecvingThread(
                _CountingSvc(svc, r),
                w.coord,
                w.token_dbs,
                block_size,
                tp_rank=r,
                ready_event=MagicMock(),
                is_hma_required=False,
                group_participates=[True],
                shard_broadcaster=bc,
            )
        )

    try:
        for bc in broadcasters:
            bc.enqueue_request("req-load-dcp2")
        threads = []
        for rt in recv_threads:
            rt.request_queue = MagicMock()
            req = ReqMeta(
                req_id="req-load-dcp2",
                token_len_chunk=0,
                block_ids=(b_ids,),
                block_hashes=hashes,
                load_spec=LoadSpec(
                    vllm_cached_tokens=0,
                    kvpool_cached_tokens=6 * block_size,
                    can_load=True,
                ),
            )
            req.load_spec.token_len = 6 * block_size  # type: ignore[union-attr]
            t = threading.Thread(target=rt._handle_request, args=(req,))
            t.start()
            threads.append(t)
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive()

        for r, bc in enumerate(broadcasters):
            deadline = time.monotonic() + 10.0
            done: set[str] = set()
            while "req-load-dcp2" not in done and time.monotonic() < deadline:
                done |= bc.get_and_clear_finished_requests()
                time.sleep(0.005)
            assert "req-load-dcp2" in done
            assert not bc.get_and_clear_failed_requests()
            for layer_name in ("mla_0", "mla_1", "idx_0"):
                torch.testing.assert_close(
                    dst_caches[r][layer_name][1:7],
                    dcp_src[r % 2][layer_name][1:7],
                )
        # Each of the 4 ranks fetches 3 keys over TCP (12 total, 2x savings!)
        assert [len(ks) for ks in get_keys_by_rank] == [3, 3, 3, 3]
    finally:
        for bc in broadcasters:
            bc.close()


def test_shm_replica_barrier_4way_stress_and_errors() -> None:
    """_ShmReplicaBarrier must safely synchronize 4 concurrent threads across
    many generations (past 4-slot wraparound) and propagate error flags."""
    from multiprocessing.shared_memory import SharedMemory

    shm = SharedMemory(create=True, size=4096)
    assert shm.buf is not None
    shm.buf[:4096] = bytes(4096)
    world_size = 4
    n_iters = 200
    peers = [_attach_shm_untracked(shm.name) for _ in range(world_size)]
    shm.unlink()
    barriers = [_ShmReplicaBarrier(peers[r], r, world_size) for r in range(world_size)]
    results: list[list[bool]] = [[] for _ in range(world_size)]

    def worker_fn(rank: int) -> None:
        b = barriers[rank]
        out: list[bool] = []
        for i in range(n_iters):
            # Inject an error on one rank every 13th iteration
            err = (i % 13 == 0) and (rank == (i % world_size))
            out.append(b.sync_error(err))
        results[rank] = out

    try:
        threads = [
            threading.Thread(target=worker_fn, args=(r,)) for r in range(world_size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive()

        expected = [(i % 13 == 0) for i in range(n_iters)]
        for r in range(world_size):
            assert results[r] == expected
    finally:
        for b in barriers:
            b.close()
        shm.close()


def test_broadcaster_uses_ipc_sync_error_and_preallocated_buffers() -> None:
    """When a communicator exposes `local_send_buffer` and `local_recv_buffer`
    (as `_CudaIpcReplicaGroup` does), `_ReplicatedShardBroadcaster` packs and
    receives directly into them with `(factor - 1)` peer slots and allocates
    zero fallback staging buffers."""
    world_size = 4
    num_blocks = 8
    block_bytes = 64
    src_data = torch.arange(num_blocks * block_bytes, dtype=torch.uint8).view(
        num_blocks, block_bytes
    )

    send_bufs = [torch.empty(1024, dtype=torch.uint8) for _ in range(world_size)]
    recv_bufs = [
        torch.empty((world_size - 1) * 1024, dtype=torch.uint8)
        for _ in range(world_size)
    ]
    barrier = threading.Barrier(world_size)
    err_flags = [False] * world_size
    direct_send_hits = [0] * world_size
    direct_recv_hits = [0] * world_size

    class _FakeIpcComm:
        def __init__(self, rank: int) -> None:
            self._rank = rank
            self.local_send_buffer = send_bufs[rank]
            self.local_recv_buffer = recv_bufs[rank]

        def sync_error(self, had_error: bool) -> bool:
            err_flags[self._rank] = had_error
            barrier.wait()
            any_err = any(err_flags)
            barrier.wait()
            return any_err

        def all_gather(self, recv_view, send_view, stream=None) -> None:
            if send_view.data_ptr() == self.local_send_buffer.data_ptr():
                direct_send_hits[self._rank] += 1
            if recv_view.data_ptr() == self.local_recv_buffer.data_ptr():
                direct_recv_hits[self._rank] += 1
            n = send_view.numel()
            assert recv_view.numel() == (world_size - 1) * n
            barrier.wait()
            recv_flat = recv_view.view(-1)
            slot_idx = 0
            for src in range(world_size):
                if src == self._rank:
                    continue
                recv_flat[slot_idx * n : (slot_idx + 1) * n].copy_(send_bufs[src][:n])
                slot_idx += 1
            barrier.wait()

    dst_views = [
        torch.zeros((num_blocks, block_bytes), dtype=torch.uint8)
        for _ in range(world_size)
    ]
    for r in range(world_size):
        dst_views[r][r].copy_(src_data[r])
        dst_views[r][r + 4].copy_(src_data[r + 4])

    replica_ranks = (0, 1, 2, 3)
    bcs = [
        _ReplicatedShardBroadcaster(
            {replica_ranks: _FakeIpcComm(r)},
            device=torch.device("cpu"),
            staging_bytes_per_rank=4096,
        )
        for r in range(world_size)
    ]
    try:
        blocks_by_rank = tuple([r, r + 4] for r in range(world_size))
        for r, bc in enumerate(bcs):
            bc.enqueue_request("ipc-req")
            op = _ShardBroadcastOp(
                replica_tp_ranks=replica_ranks,
                my_replica_rank=r,
                region_byte_views=(dst_views[r],),
                blocks_by_replica_rank=blocks_by_rank,
            )
            bc.complete_tcp(
                req_id="ipc-req",
                broadcast_ops=[op],
                replicated_failed=False,
                all_replicated_block_ids=list(range(8)),
                local_failed=False,
                local_failed_block_ids=[],
            )
        for r, bc in enumerate(bcs):
            deadline = time.monotonic() + 5.0
            done: set[str] = set()
            while "ipc-req" not in done and time.monotonic() < deadline:
                done |= bc.get_and_clear_finished_requests()
                time.sleep(0.005)
            assert "ipc-req" in done
            assert not bc.get_and_clear_failed_requests()
            assert bc._send_buf is None
            assert bc._recv_buf is None
            torch.testing.assert_close(dst_views[r], src_data)
        assert direct_send_hits == [1, 1, 1, 1]
        assert direct_recv_hits == [1, 1, 1, 1]
    finally:
        for bc in bcs:
            bc.close()


def test_rank_local_pure_mla_dcp1_striped_load_and_broadcast() -> None:
    """Plain `RankLocalStoreLayout(replication_factor=4, raw_tp_rank=r)` (the
    pure-MLA DCP=1 path) stripes remote reads 4-way and replicates accurately."""
    block_size = 64
    num_blocks = 10
    num_req_blocks = 6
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
        dcp_sharded=False,
    )
    shared_svc = _CountingStoreService()
    gen = torch.Generator().manual_seed(5150)
    src_mla = {
        "mla_0": torch.randint(
            0, 256, (num_blocks, block_size, 576), dtype=torch.uint8, generator=gen
        ),
        "mla_1": torch.randint(
            0, 256, (num_blocks, block_size, 576), dtype=torch.uint8, generator=gen
        ),
    }
    hashes = [BlockHash(bytes([0x60 + i]) * 32) for i in range(num_req_blocks)]
    src_bids = list(range(1, num_req_blocks + 1))

    for r in range(4):
        w = _make_worker_for_rank(
            r, 4, 64, mla_group, shared_svc, num_blocks=num_blocks, dcp_size=1
        )
        layout = w.token_dbs[0].store_layout
        assert isinstance(layout, RankLocalStoreLayout)
        assert not isinstance(layout, MixedRankLocalStoreLayout)
        assert layout.shard_replication_factor(0) == 4
        assert layout.shard_replica_rank(0) == r
        assert layout.shard_replica_tp_ranks(0) == (0, 1, 2, 3)

        layout.register_kv_caches([src_mla["mla_0"], src_mla["mla_1"]], num_blocks)
        sender = KVCacheStoreSendingThread(
            shared_svc,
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
            req_id="req-pure-mla-save",
            token_len_chunk=num_req_blocks * block_size,
            block_ids=(src_bids,),
            block_hashes=hashes,
            can_save=True,
            store_job_id=1,
        )
        sender.request_queue = MagicMock()
        sender.stored_requests["req-pure-mla-save"] = {1}
        sender._handle_request(req)

    assert len(shared_svc.blobs) == num_req_blocks

    rg = (0, 1, 2, 3)
    backend = _InProcessMockCommunicator(4)
    dst_caches = [
        {
            "mla_0": torch.zeros_like(src_mla["mla_0"]),
            "mla_1": torch.zeros_like(src_mla["mla_1"]),
        }
        for _ in range(4)
    ]
    broadcasters: list[_ReplicatedShardBroadcaster] = []
    recv_threads: list[KVCacheStoreRecvingThread] = []
    for r in range(4):
        w = _make_worker_for_rank(
            r, 4, 64, mla_group, shared_svc, num_blocks=num_blocks, dcp_size=1
        )
        layout = w.token_dbs[0].store_layout
        assert isinstance(layout, RankLocalStoreLayout)
        layout.register_kv_caches(
            [dst_caches[r]["mla_0"], dst_caches[r]["mla_1"]], num_blocks
        )
        bc = _ReplicatedShardBroadcaster(
            {rg: backend.make_rank_handle(r)},
            torch.device("cpu"),
        )
        broadcasters.append(bc)
        recv_threads.append(
            KVCacheStoreRecvingThread(
                _RankBoundStoreService(shared_svc, r),  # type: ignore[arg-type]
                w.coord,
                w.token_dbs,
                block_size,
                tp_rank=r,
                ready_event=threading.Event(),
                group_participates=[True],
                shard_broadcaster=bc,
            )
        )

    dst_bids = list(range(2, num_req_blocks + 2))
    try:
        for bc in broadcasters:
            bc.enqueue_request("req-pure-mla-load")
        threads = []
        for rt in recv_threads:
            rt.request_queue = MagicMock()
            req = ReqMeta(
                req_id="req-pure-mla-load",
                token_len_chunk=0,
                block_ids=(dst_bids,),
                block_hashes=hashes,
                load_spec=LoadSpec(
                    vllm_cached_tokens=0,
                    kvpool_cached_tokens=num_req_blocks * block_size,
                    can_load=True,
                    token_len=num_req_blocks * block_size,
                ),
            )
            t = threading.Thread(target=rt._handle_request, args=(req,))
            t.start()
            threads.append(t)
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive()

        for r, bc in enumerate(broadcasters):
            deadline = time.monotonic() + 10.0
            done: set[str] = set()
            while "req-pure-mla-load" not in done and time.monotonic() < deadline:
                done |= bc.get_and_clear_finished_requests()
                time.sleep(0.005)
            assert "req-pure-mla-load" in done
            assert bc.get_and_clear_failed_requests() == set()
            for layer_name in ("mla_0", "mla_1"):
                torch.testing.assert_close(
                    dst_caches[r][layer_name][dst_bids],
                    src_mla[layer_name][src_bids],
                )
        total_gets = sum(len(ks) for ks in shared_svc.get_keys_by_rank.values())
        assert total_gets == num_req_blocks
    finally:
        for bc in broadcasters:
            bc.close()


def test_shm_replica_barrier_abort_timeout_and_close_safety() -> None:
    """Verify:
    1) Calling `abort()` on peer 2 immediately wakes rank 0 even while rank 0
       is waiting on slow peer 1 (`world_size=3`), and `is_aborted()` becomes
       True across every peer.
    2) A missing peer triggers `TimeoutError` and sets the abort flag.
    3) `_ReplicatedShardBroadcaster.close()` aborts a thread blocked inside a
       barrier OR blocked in `ticket.tcp_done.wait()` and joins cleanly before
       calling `comm.destroy()`.
    4) An exception in partition 0 inside `_run()` aborts partition 1 so peers
       waiting on partition 1 unblock immediately instead of hitting timeout.
    """
    from multiprocessing.shared_memory import SharedMemory

    # 1) Peer 2 abort immediately wakes rank 0 waiting on slow peer 1.
    shm = SharedMemory(create=True, size=4096)
    assert shm.buf is not None
    shm.buf[:4096] = bytes(4096)
    p0 = _attach_shm_untracked(shm.name)
    p1 = _attach_shm_untracked(shm.name)
    p2 = _attach_shm_untracked(shm.name)
    shm.unlink()
    b0 = _ShmReplicaBarrier(p0, 0, 3, timeout_s=5.0)
    b1 = _ShmReplicaBarrier(p1, 1, 3, timeout_s=5.0)
    b2 = _ShmReplicaBarrier(p2, 2, 3, timeout_s=5.0)
    exc_box: list[BaseException] = []

    def _wait_rank0() -> None:
        try:
            b0.barrier(0)
        except BaseException as e:
            exc_box.append(e)

    try:
        assert not b0.is_aborted() and not b1.is_aborted() and not b2.is_aborted()
        t = threading.Thread(target=_wait_rank0)
        t.start()
        time.sleep(0.02)
        b2.abort()
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert len(exc_box) == 1 and isinstance(exc_box[0], _BarrierAbortedError)
        assert b0.is_aborted() and b1.is_aborted() and b2.is_aborted()
    finally:
        b0.close()
        b1.close()
        b2.close()
        shm.close()

    # 2) Missing peer hits timeout cleanly instead of spinning forever.
    shm2 = SharedMemory(create=True, size=4096)
    assert shm2.buf is not None
    shm2.buf[:4096] = bytes(4096)
    p_only = _attach_shm_untracked(shm2.name)
    shm2.unlink()
    b_timeout = _ShmReplicaBarrier(p_only, 0, 2, timeout_s=0.05)
    try:
        with pytest.raises(TimeoutError):
            b_timeout.barrier(0)
        assert b_timeout.is_aborted()
        with pytest.raises(_BarrierAbortedError):
            b_timeout.barrier(0)
    finally:
        b_timeout.close()
        shm2.close()

    # 3a) Broadcaster.close() aborts a stuck barrier, marks supports() False,
    #     and waits for exit before destroy().
    entered_barrier = threading.Event()
    destroyed = threading.Event()
    shm3 = SharedMemory(create=True, size=4096)
    assert shm3.buf is not None
    shm3.buf[:4096] = bytes(4096)
    p_stuck = _attach_shm_untracked(shm3.name)
    shm3.unlink()
    stuck_barrier = _ShmReplicaBarrier(p_stuck, 0, 2, timeout_s=30.0)

    class _StuckComm:
        def is_healthy(self) -> bool:
            return not stuck_barrier.is_aborted()

        def sync_error(self, had_error: bool) -> bool:
            entered_barrier.set()
            return stuck_barrier.sync_error(had_error)

        def abort(self) -> None:
            stuck_barrier.abort()

        def destroy(self) -> None:
            stuck_barrier.close()
            destroyed.set()

    bc = _ReplicatedShardBroadcaster({(0, 1): _StuckComm()}, torch.device("cpu"))
    assert bc.supports((0, 1))
    view = torch.zeros((2, 16), dtype=torch.uint8)
    bc.enqueue_request("stuck-req")
    bc.complete_tcp(
        "stuck-req",
        [
            _ShardBroadcastOp(
                replica_tp_ranks=(0, 1),
                my_replica_rank=0,
                region_byte_views=(view,),
                blocks_by_replica_rank=([1], []),
            )
        ],
        replicated_failed=False,
        all_replicated_block_ids=[1],
        local_failed=False,
        local_failed_block_ids=[],
    )
    assert entered_barrier.wait(timeout=2.0)
    bc.close(timeout=0.1)
    assert not bc.supports((0, 1))
    assert not bc._thread.is_alive()
    assert destroyed.is_set()
    shm3.close()

    # 3b) Broadcaster.close() wakes a thread stuck on ticket.tcp_done.wait()
    #     (e.g. recv thread hung in Mooncake) and destroys communicators cleanly.
    destroyed_tcp = threading.Event()

    class _IdleComm:
        def destroy(self) -> None:
            destroyed_tcp.set()

    bc_tcp = _ReplicatedShardBroadcaster({(0, 1): _IdleComm()}, torch.device("cpu"))
    bc_tcp.enqueue_request("never-completes-tcp")
    time.sleep(0.02)
    bc_tcp.close(timeout=0.05)
    assert not bc_tcp._thread.is_alive()
    assert destroyed_tcp.is_set()

    # 4) Exception in group 0 aborts group 1 so peers do not hang for 60s.
    g1_aborted = threading.Event()

    class _ExplodingComm:
        def sync_error(self, had_error: bool) -> bool:
            raise RuntimeError("boom in group 0")

        def abort(self) -> None:
            pass

    class _SecondGroupComm:
        def is_healthy(self) -> bool:
            return not g1_aborted.is_set()

        def sync_error(self, had_error: bool) -> bool:
            return False

        def abort(self) -> None:
            g1_aborted.set()

    bc_multi = _ReplicatedShardBroadcaster(
        {(0, 1): _ExplodingComm(), (0, 1, 2, 3): _SecondGroupComm()},
        torch.device("cpu"),
    )
    try:
        assert bc_multi.supports((0, 1, 2, 3))
        bc_multi.enqueue_request("multi-fail")
        bc_multi.complete_tcp(
            "multi-fail",
            [
                _ShardBroadcastOp(
                    replica_tp_ranks=(0, 1),
                    my_replica_rank=0,
                    region_byte_views=(view,),
                    blocks_by_replica_rank=([0], [1]),
                ),
                _ShardBroadcastOp(
                    replica_tp_ranks=(0, 1, 2, 3),
                    my_replica_rank=0,
                    region_byte_views=(view,),
                    blocks_by_replica_rank=([0], [1], [], []),
                ),
            ],
            replicated_failed=False,
            all_replicated_block_ids=[0, 1],
            local_failed=False,
            local_failed_block_ids=[],
        )
        assert g1_aborted.wait(timeout=2.0)
        assert not bc_multi.supports((0, 1, 2, 3))
    finally:
        bc_multi.close()


@pytest.mark.parametrize(
    "fail_stage",
    ["multi_host_asymmetric", "cudaMalloc", "shm_attach", "ipc_open", "dma_probe"],
)
def test_init_replicated_shard_broadcaster_consensus_and_rollback(
    monkeypatch: pytest.MonkeyPatch, fail_stage: str
) -> None:
    """If ANY single rank fails during asymmetric multi-host detection,
    cudaMalloc, SHM attach, IPC open, or startup DMA probe, all ranks reach
    consensus without deadlocking, return None, drain sticky CUDA errors, and
    free every partial GPU allocation, IPC handle, and SHM segment."""
    import vllm.distributed.device_communicators.cuda_wrapper as cuda_wrapper_mod
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
        broadcast as bc_mod,
    )

    world_size = 4
    dcp_size = 2 if fail_stage == "multi_host_asymmetric" else 1
    group = _make_mixed_group(block_size=64)
    svc = _InMemoryStoreService()
    workers = [
        _make_worker_for_rank(
            r, world_size, 64, group, svc, num_blocks=4, dcp_size=dcp_size
        )
        for r in range(world_size)
    ]

    # Fake CUDA region views (CPU tensors with .is_cuda monkeypatched on a tiny proxy).
    class _FakeCudaView:
        def __init__(self, shape: tuple[int, int]) -> None:
            self.shape = shape
            self.is_cuda = True
            self.device = torch.device("cuda:0")

    for w in workers:
        layout = w.token_dbs[0].store_layout
        assert isinstance(layout, MixedRankLocalStoreLayout)
        layout._shard_layouts[0]._region_byte_views = (  # type: ignore[assignment]
            _FakeCudaView((4, 1024)),
        )

    # In-process simulated torch.distributed collectives across 4 threads.
    coll_barrier = threading.Barrier(world_size)
    reduce_vals: list[int] = [0] * world_size
    gather_vals: list[object] = [None] * world_size
    tid_to_rank: dict[int, int] = {}

    def _fake_all_reduce(tensor: torch.Tensor, op=None, group=None) -> None:
        r = tid_to_rank[threading.get_ident()]
        reduce_vals[r] = int(tensor.item())
        coll_barrier.wait()
        tensor.fill_(min(reduce_vals))
        coll_barrier.wait()

    def _fake_all_gather_object(out_list: list, obj: object, group=None) -> None:
        r = tid_to_rank[threading.get_ident()]
        # Under multi_host_asymmetric with DCP=2: ranks 0,1,2 on hostA, rank 3 on hostB
        # so group (0,2) is same-host while group (1,3) spans hosts!
        if fail_stage == "multi_host_asymmetric" and isinstance(obj, str):
            obj = "hostB" if r == 3 else "hostA"
        gather_vals[r] = obj
        coll_barrier.wait()
        for i in range(world_size):
            out_list[i] = gather_vals[i]
        coll_barrier.wait()

    # Track allocations, opens, frees, closes, and cudaGetLastError drains.
    track_lock = threading.Lock()
    next_ptr = [0x10000]
    allocated_ptrs: set[int] = set()
    freed_ptrs: set[int] = set()
    opened_ipc_ptrs: set[int] = set()
    closed_ipc_ptrs: set[int] = set()
    drained_errors: list[int] = []

    class _FakeCudaRTLib:
        def __init__(self) -> None:
            self.funcs = {"cudaMemcpyAsync": lambda *a, **kw: 0}

        def cudaMalloc(self, size: int) -> ctypes.c_void_p:
            r = tid_to_rank[threading.get_ident()]
            if fail_stage == "cudaMalloc" and r == 2:
                raise RuntimeError("simulated OOM on rank 2")
            with track_lock:
                ptr = next_ptr[0]
                next_ptr[0] += 0x1000
                allocated_ptrs.add(ptr)
            return ctypes.c_void_p(ptr)

        def cudaFree(self, ptr: ctypes.c_void_p) -> None:
            with track_lock:
                freed_ptrs.add(int(ptr.value or 0))

        def cudaIpcGetMemHandle(
            self, dev_ptr: ctypes.c_void_p
        ) -> cuda_wrapper_mod.cudaIpcMemHandle_t:
            h = cuda_wrapper_mod.cudaIpcMemHandle_t()
            raw = int(dev_ptr.value or 0).to_bytes(8, "little")
            ctypes.memmove(ctypes.addressof(h), raw, 8)
            return h

        def cudaIpcOpenMemHandle(
            self, handle: cuda_wrapper_mod.cudaIpcMemHandle_t
        ) -> ctypes.c_void_p:
            r = tid_to_rank[threading.get_ident()]
            if fail_stage == "ipc_open" and r == 3:
                raise RuntimeError("cudaErrorPeerAccessUnsupported on rank 3")
            with track_lock:
                ptr = next_ptr[0]
                next_ptr[0] += 0x1000
                opened_ipc_ptrs.add(ptr)
            return ctypes.c_void_p(ptr)

        def cudaIpcCloseMemHandle(self, ptr: ctypes.c_void_p) -> None:
            with track_lock:
                closed_ipc_ptrs.add(int(ptr.value or 0))

        def cudaMemcpyAsync(
            self,
            dst: ctypes.c_void_p,
            src: ctypes.c_void_p,
            count: int,
            stream: ctypes.c_void_p,
            *,
            kind: int = 4,
        ) -> None:
            r = tid_to_rank[threading.get_ident()]
            if fail_stage == "dma_probe" and r == 2:
                raise RuntimeError("cudaErrorInvalidValue during P2P DMA probe")

        def cudaGetLastError(self) -> int:
            r = tid_to_rank[threading.get_ident()]
            with track_lock:
                drained_errors.append(r)
            return 0

    class _FakeStream:
        def __init__(self, device=None) -> None:
            self.cuda_stream = 0xBEEF

        def synchronize(self) -> None:
            pass

    orig_attach = bc_mod._attach_shm_untracked

    def _fake_attach(name: str):
        r = tid_to_rank[threading.get_ident()]
        if fail_stage == "shm_attach" and r == 1:
            raise FileNotFoundError(f"no shared /dev/shm on rank 1 for {name}")
        return orig_attach(name)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)
    monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_all_gather_object)
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda dev: None)
    monkeypatch.setattr(bc_mod, "get_tp_group", lambda: MagicMock(cpu_group="fake-pg"))
    monkeypatch.setattr(bc_mod, "_attach_shm_untracked", _fake_attach)
    monkeypatch.setattr(
        bc_mod,
        "_wrap_cuda_uint8_ptr",
        lambda ptr, nbytes, device: torch.empty(nbytes, dtype=torch.uint8),
    )
    monkeypatch.setattr(cuda_wrapper_mod, "CudaRTLibrary", _FakeCudaRTLib)

    results: list[object] = ["unset"] * world_size
    errors: list[BaseException] = []

    def _run_init(rank: int) -> None:
        tid_to_rank[threading.get_ident()] = rank
        try:
            results[rank] = init_replicated_shard_broadcaster(
                enabled=True,
                tp_rank=rank,
                tp_size=world_size,
                kv_cache_groups=workers[rank]._kv_cache_groups,
                token_dbs=workers[rank].token_dbs,
                staging_bytes_per_rank=16 * 1024 * 1024,
                is_hma_required=False,
            )
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=_run_init, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive(), f"deadlocked during {fail_stage}"

    assert errors == []
    assert results == [None] * world_size
    assert freed_ptrs == allocated_ptrs
    assert closed_ipc_ptrs == opened_ipc_ptrs
    if fail_stage in ("cudaMalloc", "ipc_open", "dma_probe"):
        assert len(drained_errors) > 0


def test_cuda_ipc_replica_group_direct_and_multi_partition_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise `_CudaIpcReplicaGroup` directly (pointer arithmetic, keyword
    `kind=3` D2D, stream synchronization, double barrier, `is_healthy`,
    `destroy` with device context + `cudaGetLastError` drain) and verify
    multi-partition staging budget stays bounded by `staging_bytes_per_rank`."""
    from multiprocessing.shared_memory import SharedMemory

    import vllm.distributed.device_communicators.cuda_wrapper as cuda_wrapper_mod
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
        broadcast as bc_mod,
    )

    # 1) Direct 2-rank `_CudaIpcReplicaGroup` copy & destroy test using CPU buffers.
    world_size = 2
    slot_bytes = 256
    send_bufs = [torch.empty(slot_bytes, dtype=torch.uint8) for _ in range(world_size)]
    recv_bufs = [torch.empty(slot_bytes, dtype=torch.uint8) for _ in range(world_size)]
    send_bufs[0].fill_(0xAA)
    send_bufs[1].fill_(0x55)

    shm = SharedMemory(create=True, size=4096)
    assert shm.buf is not None
    shm.buf[:4096] = bytes(4096)
    shm_peers = [_attach_shm_untracked(shm.name) for _ in range(world_size)]
    shm.unlink()
    barriers = [
        _ShmReplicaBarrier(shm_peers[r], r, world_size) for r in range(world_size)
    ]

    memcpy_calls: list[tuple[int, int, int, int, int]] = []
    destroyed_devices: list[torch.device] = []
    freed: list[int] = []
    closed_ipc: list[int] = []
    drained: list[int] = []

    class _SimCudaRT:
        def cudaMemcpyAsync(
            self,
            dst: ctypes.c_void_p,
            src: ctypes.c_void_p,
            count: int,
            stream: ctypes.c_void_p,
            *,
            kind: int = 4,
        ) -> None:
            d = int(dst.value or 0)
            s = int(src.value or 0)
            memcpy_calls.append((d, s, count, int(stream.value or 0), kind))
            ctypes.memmove(d, s, count)

        def cudaIpcCloseMemHandle(self, ptr: ctypes.c_void_p) -> None:
            closed_ipc.append(int(ptr.value or 0))
            raise RuntimeError("simulated close error")

        def cudaFree(self, ptr: ctypes.c_void_p) -> None:
            freed.append(int(ptr.value or 0))

        def cudaGetLastError(self) -> int:
            drained.append(1)
            return 0

    class _FakeStream:
        def __init__(self, stream_id: int) -> None:
            self.cuda_stream = stream_id
            self.syncs = 0

        def synchronize(self) -> None:
            self.syncs += 1

    ptr_to_tensor = {
        send_bufs[0].data_ptr(): send_bufs[0],
        send_bufs[1].data_ptr(): send_bufs[1],
        recv_bufs[0].data_ptr(): recv_bufs[0],
        recv_bufs[1].data_ptr(): recv_bufs[1],
    }
    monkeypatch.setattr(
        bc_mod, "_wrap_cuda_uint8_ptr", lambda ptr, nbytes, dev: ptr_to_tensor[ptr]
    )
    monkeypatch.setattr(
        torch.accelerator,
        "set_device_index",
        lambda dev: destroyed_devices.append(dev),
    )

    cudart = _SimCudaRT()
    peer_ptrs = (send_bufs[0].data_ptr(), send_bufs[1].data_ptr())
    comms = [
        _CudaIpcReplicaGroup(
            cudart=cudart,
            device=torch.device(f"cuda:{r}"),
            my_rank=r,
            world_size=world_size,
            send_slot_bytes=slot_bytes,
            local_send_ptr=send_bufs[r].data_ptr(),
            local_recv_ptr=recv_bufs[r].data_ptr(),
            peer_ptrs=peer_ptrs,
            shm_barrier=barriers[r],
        )
        for r in range(world_size)
    ]
    streams = [_FakeStream(100 + r) for r in range(world_size)]
    threads = [
        threading.Thread(
            target=comms[r].all_gather,
            args=(recv_bufs[r][:128], send_bufs[r][:128], streams[r]),
        )
        for r in range(world_size)
    ]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
            assert not t.is_alive()

        # Exact peer bytes copied with keyword kind=3 (D2D) and 2 stream syncs per rank.
        assert torch.equal(
            recv_bufs[0][:128], torch.full((128,), 0x55, dtype=torch.uint8)
        )
        assert torch.equal(
            recv_bufs[1][:128], torch.full((128,), 0xAA, dtype=torch.uint8)
        )
        assert len(memcpy_calls) == 2
        assert all(call[4] == 3 and call[2] == 128 for call in memcpy_calls)
        assert [s.syncs for s in streams] == [2, 2]
        assert all(c.is_healthy() for c in comms)
    finally:
        for c in comms:
            c.destroy()
        shm.close()
    assert not any(c.is_healthy() for c in comms)
    assert destroyed_devices == [torch.device("cuda:0"), torch.device("cuda:1")]
    assert len(closed_ipc) == 2 and len(drained) == 2 and len(freed) == 4

    # 2) Multi-partition staging budget: 2 distinct replica partitions (factor=4
    #    and factor=2 on TP=4) split staging_bytes_per_rank so total <= budget.
    block_size = 64
    mla_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        max_tp_shards=1,
    )
    gqa_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
    )
    two_part_group = KVCacheGroup(
        kv_cache_specs={"mla_0": mla_spec, "gqa_0": gqa_spec},
        manager_config=FullAttentionManager.layer_config(mla_spec).manager_config,
        block_size=block_size,
        dcp_sharded=False,
    )
    svc = _InMemoryStoreService()
    tp_workers = [
        _make_worker_for_rank(r, 4, 2, two_part_group, svc, num_blocks=4)
        for r in range(4)
    ]

    class _TinyCudaView:
        def __init__(self, shape: tuple[int, int]) -> None:
            self.shape = shape
            self.is_cuda = True
            self.device = torch.device("cuda:0")

    for w in tp_workers:
        layout = w.token_dbs[0].store_layout
        assert isinstance(layout, MixedRankLocalStoreLayout)
        assert layout.shard_factors == (4, 2)
        for s in layout._shard_layouts:
            s._region_byte_views = (_TinyCudaView((4, 1024)),)  # type: ignore[assignment]

    coll_b = threading.Barrier(4)
    red_v = [0] * 4
    gat_v: list[object] = [None] * 4
    tid_r: dict[int, int] = {}
    alloc_bytes_by_rank: list[int] = [0] * 4
    alloc_lock = threading.Lock()
    next_p = [0x20000]

    def _ar(t: torch.Tensor, op=None, group=None) -> None:
        r = tid_r[threading.get_ident()]
        red_v[r] = int(t.item())
        coll_b.wait()
        t.fill_(min(red_v))
        coll_b.wait()

    def _ag(out: list, obj: object, group=None) -> None:
        r = tid_r[threading.get_ident()]
        gat_v[r] = obj
        coll_b.wait()
        for i in range(4):
            out[i] = gat_v[i]
        coll_b.wait()

    class _BudgetCudaRT:
        def __init__(self) -> None:
            self.funcs = {"cudaMemcpyAsync": lambda *a, **kw: 0}

        def cudaMalloc(self, size: int) -> ctypes.c_void_p:
            r = tid_r[threading.get_ident()]
            with alloc_lock:
                alloc_bytes_by_rank[r] += size
                p = next_p[0]
                next_p[0] += 0x1000
            return ctypes.c_void_p(p)

        def cudaFree(self, ptr: ctypes.c_void_p) -> None:
            pass

        def cudaIpcGetMemHandle(
            self, dev_ptr: ctypes.c_void_p
        ) -> cuda_wrapper_mod.cudaIpcMemHandle_t:
            h = cuda_wrapper_mod.cudaIpcMemHandle_t()
            ctypes.memmove(
                ctypes.addressof(h), int(dev_ptr.value or 0).to_bytes(8, "little"), 8
            )
            return h

        def cudaIpcOpenMemHandle(
            self, handle: cuda_wrapper_mod.cudaIpcMemHandle_t
        ) -> ctypes.c_void_p:
            with alloc_lock:
                p = next_p[0]
                next_p[0] += 0x1000
            return ctypes.c_void_p(p)

        def cudaIpcCloseMemHandle(self, ptr: ctypes.c_void_p) -> None:
            pass

        def cudaMemcpyAsync(self, *args, **kwargs) -> None:
            pass

        def cudaGetLastError(self) -> int:
            return 0

    class _NoopStream:
        def __init__(self, device=None, priority=0) -> None:
            self.cuda_stream = 1

        def synchronize(self) -> None:
            pass

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", _NoopStream)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_reduce", _ar)
    monkeypatch.setattr(torch.distributed, "all_gather_object", _ag)
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda dev: None)
    monkeypatch.setattr(bc_mod, "get_tp_group", lambda: MagicMock(cpu_group="pg"))
    monkeypatch.setattr(
        bc_mod,
        "_wrap_cuda_uint8_ptr",
        lambda ptr, nbytes, dev: torch.empty(nbytes, dtype=torch.uint8),
    )
    monkeypatch.setattr(cuda_wrapper_mod, "CudaRTLibrary", _BudgetCudaRT)

    budget = 8 * 1024 * 1024
    bcs: list[_ReplicatedShardBroadcaster | None] = [None] * 4

    def _init_r(rank: int) -> None:
        tid_r[threading.get_ident()] = rank
        bcs[rank] = init_replicated_shard_broadcaster(
            enabled=True,
            tp_rank=rank,
            tp_size=4,
            kv_cache_groups=tp_workers[rank]._kv_cache_groups,
            token_dbs=tp_workers[rank].token_dbs,
            staging_bytes_per_rank=budget,
            is_hma_required=False,
        )

    init_threads = [threading.Thread(target=_init_r, args=(r,)) for r in range(4)]
    for t in init_threads:
        t.start()
    for t in init_threads:
        t.join(timeout=10.0)
        assert not t.is_alive()

    try:
        for r, bc in enumerate(bcs):
            assert bc is not None
            assert len(bc._communicators) == 2
            assert alloc_bytes_by_rank[r] <= budget
    finally:
        for bc in bcs:
            if bc is not None:
                bc.close()


def test_worker_integration_opt_in_default_unaligned_views_and_disk_offload() -> None:
    """Verify:
    1) `nvlink_broadcast_replicated_loads` defaults to False (opt-in).
    2) Non-8-byte-aligned region views fall back cleanly to uint8 pack/unpack.
    3) `MooncakeStoreWorker.start_load_kv` / `get_finished` /
       `get_transfer_results` / `get_block_ids_with_load_errors` / `close`
       integrate cleanly with `_ReplicatedShardBroadcaster`, including disk-offload
       batch splitting and `oversized_key` error propagation.
    """
    assert MooncakeStoreWorker._nvlink_broadcast_replicated_loads is False

    # Non-8-byte-aligned region width (width=13 bytes) exercises uint8 path.
    world_size = 2
    num_blocks = 4
    odd_width = 13
    src = torch.arange(num_blocks * odd_width, dtype=torch.uint8).view(
        num_blocks, odd_width
    )
    dst_views = [torch.zeros_like(src) for _ in range(world_size)]
    dst_views[0][1].copy_(src[1])
    dst_views[1][2].copy_(src[2])

    backend = _InProcessMockCommunicator(world_size)
    bcs = [
        _ReplicatedShardBroadcaster(
            {(0, 1): backend.make_rank_handle(r)},
            torch.device("cpu"),
            staging_bytes_per_rank=1024,
        )
        for r in range(world_size)
    ]
    try:
        for r, bc in enumerate(bcs):
            bc.enqueue_request("odd-req")
            bc.complete_tcp(
                "odd-req",
                [
                    _ShardBroadcastOp(
                        replica_tp_ranks=(0, 1),
                        my_replica_rank=r,
                        region_byte_views=(dst_views[r],),
                        blocks_by_replica_rank=([1], [2]),
                    )
                ],
                replicated_failed=False,
                all_replicated_block_ids=[1, 2],
                local_failed=False,
                local_failed_block_ids=[],
            )
        for r, bc in enumerate(bcs):
            deadline = time.monotonic() + 5.0
            done: set[str] = set()
            while "odd-req" not in done and time.monotonic() < deadline:
                done |= bc.get_and_clear_finished_requests()
                time.sleep(0.005)
            assert "odd-req" in done
            assert not bc.get_and_clear_failed_requests()
            torch.testing.assert_close(dst_views[r][[1, 2]], src[[1, 2]])
    finally:
        for bc in bcs:
            bc.close()

    # Worker integration + disk offload oversized_key propagation.
    block_size = 64
    num_blocks = 4
    group = _make_mixed_group(block_size=block_size)
    svc = _CountingStoreService()
    workers = [
        _make_worker_for_rank(r, 2, 64, group, svc, num_blocks=num_blocks)
        for r in range(2)
    ]
    # Keep zeroed caches alive.
    caches = [
        _register_mixed_caches_for_worker(
            w,
            num_blocks,
            block_size,
            mla_tensors={
                "mla_0": torch.zeros((num_blocks, block_size, 576), dtype=torch.uint8),
                "mla_1": torch.zeros((num_blocks, block_size, 576), dtype=torch.uint8),
                "idx_0": torch.zeros((num_blocks, block_size, 132), dtype=torch.uint8),
            },
            draft_tensor=torch.zeros(
                (num_blocks, 2, block_size, 16, 64), dtype=torch.bfloat16
            ),
        )
        for w in workers
    ]
    rg = (0, 1)
    backend2 = _InProcessMockCommunicator(2)
    broadcasters = [
        _ReplicatedShardBroadcaster(
            {rg: backend2.make_rank_handle(r)}, torch.device("cpu")
        )
        for r in range(2)
    ]
    for r, w in enumerate(workers):
        w.can_put = False
        w.load_async = True
        w.kv_send_thread = None
        w._shard_broadcaster = broadcasters[r]
        rank_svc = _RankBoundStoreService(svc, r)
        w.store_service = rank_svc  # type: ignore[assignment]
        rt = KVCacheStoreRecvingThread(
            rank_svc,  # type: ignore[arg-type]
            w.coord,
            w.token_dbs,
            block_size,
            tp_rank=r,
            ready_event=threading.Event(),
            group_participates=[True],
            shard_broadcaster=broadcasters[r],
            disk_offload_buffer_budget_bytes=16,  # forces oversized_key on rank 0
        )
        rt.request_queue = rank_svc.load_queue
        w.kv_recv_threads = [rt]

    h0 = BlockHash(b"\xe0" * 32)
    meta = MooncakeStoreConnectorMetadata(
        unfinished_request_ids=set(),
        preempted_req_ids=set(),
    )
    meta.requests = [
        ReqMeta(
            req_id="req-oversized",
            token_len_chunk=0,
            block_ids=([1],),
            block_hashes=[h0],
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=block_size,
                can_load=True,
            ),
        )
    ]
    try:
        for w in workers:
            w.start_load_kv(meta)
        threads = []
        for w in workers:
            rt = w.kv_recv_threads[0]
            req_item = rt.request_queue.get_nowait()
            t = threading.Thread(target=rt._handle_request, args=(req_item,))
            t.start()
            threads.append(t)
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive()

        for w in workers:
            deadline = time.monotonic() + 5.0
            res = None
            while time.monotonic() < deadline:
                res = w.get_transfer_results(set(), meta)
                if "req-oversized" in res.finished_recving:
                    break
                time.sleep(0.005)
            assert res is not None and "req-oversized" in res.finished_recving
            assert "req-oversized" in res.failed_recving
            assert w.get_block_ids_with_load_errors() == {1}
    finally:
        for w in workers:
            w.close()
        del caches


def test_post_abort_degrades_to_direct_get_and_ticket_key_isolation() -> None:
    """Verify:
    1) Once a replica communicator aborts, subsequent requests degrade cleanly
       to full direct Mooncake GETs on every rank and succeed bit-for-bit.
    2) Concurrent in-flight requests sharing the same `req_id` stay isolated
       when keyed by `ticket_key=id(req_meta)`.
    """
    block_size = 64
    num_blocks = 6
    group = _make_mixed_group(block_size=block_size)
    svc = _CountingStoreService()

    gen = torch.Generator().manual_seed(77)
    src_mla = {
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
    src_draft = [
        torch.randn(
            num_blocks, 2, block_size, 16, 64, dtype=torch.bfloat16, generator=gen
        )
        for _ in range(2)
    ]
    hashes = [BlockHash(bytes([0xD0 + i]) * 32) for i in range(4)]

    for r in range(2):
        w = _make_worker_for_rank(r, 2, 64, group, svc, num_blocks=num_blocks)
        src_caches = _register_mixed_caches_for_worker(
            w, num_blocks, block_size, mla_tensors=src_mla, draft_tensor=src_draft[r]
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
            req_id="save-degrade",
            token_len_chunk=4 * block_size,
            block_ids=([1, 2, 3, 4],),
            block_hashes=hashes,
            can_save=True,
            store_job_id=1,
        )
        sender.request_queue = MagicMock()
        sender.stored_requests["save-degrade"] = {1}
        sender._handle_request(req)
        del src_caches

    # Build 2 destination ranks with a real SHM-backed health flag that aborts.
    from multiprocessing.shared_memory import SharedMemory

    shm = SharedMemory(create=True, size=4096)
    assert shm.buf is not None
    shm.buf[:4096] = bytes(4096)
    shm_peers = [_attach_shm_untracked(shm.name) for _ in range(2)]
    shm.unlink()
    barriers = [_ShmReplicaBarrier(shm_peers[r], r, 2, timeout_s=5.0) for r in range(2)]

    class _AbortableComm:
        def __init__(self, b: _ShmReplicaBarrier) -> None:
            self._b = b

        def is_healthy(self) -> bool:
            return not self._b.is_aborted()

        def sync_error(self, had_error: bool) -> bool:
            return self._b.sync_error(had_error)

        def abort(self) -> None:
            self._b.abort()

        def destroy(self) -> None:
            self._b.close()

    dst_workers = [
        _make_worker_for_rank(r, 2, 64, group, svc, num_blocks=num_blocks)
        for r in range(2)
    ]
    dst_caches = [
        _register_mixed_caches_for_worker(
            w,
            num_blocks,
            block_size,
            mla_tensors={k: torch.zeros_like(v) for k, v in src_mla.items()},
            draft_tensor=torch.zeros_like(src_draft[0]),
        )
        for w in dst_workers
    ]
    bcs = [
        _ReplicatedShardBroadcaster(
            {(0, 1): _AbortableComm(barriers[r])}, torch.device("cpu")
        )
        for r in range(2)
    ]
    recv_threads = [
        KVCacheStoreRecvingThread(
            _RankBoundStoreService(svc, r),  # type: ignore[arg-type]
            dst_workers[r].coord,
            dst_workers[r].token_dbs,
            block_size,
            tp_rank=r,
            ready_event=threading.Event(),
            group_participates=[True],
            shard_broadcaster=bcs[r],
        )
        for r in range(2)
    ]
    try:
        # Abort rank 0's barrier: BOTH ranks immediately see supports((0, 1)) == False.
        barriers[0].abort()
        assert not bcs[0].supports((0, 1))
        assert not bcs[1].supports((0, 1))

        # Subsequent load must fall back to full direct Mooncake GET on BOTH ranks!
        for r, rt in enumerate(recv_threads):
            rt.request_queue = MagicMock()
            req = ReqMeta(
                req_id="req-after-abort",
                token_len_chunk=0,
                block_ids=([1, 2, 3, 4],),
                block_hashes=hashes,
                load_spec=LoadSpec(
                    vllm_cached_tokens=0,
                    kvpool_cached_tokens=4 * block_size,
                    can_load=True,
                    token_len=4 * block_size,
                ),
            )
            bcs[r].enqueue_request(req.req_id, ticket_key=id(req))
            rt._handle_request(req)

        for r, bc in enumerate(bcs):
            deadline = time.monotonic() + 5.0
            done: set[str] = set()
            while "req-after-abort" not in done and time.monotonic() < deadline:
                done |= bc.get_and_clear_finished_requests()
                time.sleep(0.005)
            assert "req-after-abort" in done
            assert bc.get_and_clear_failed_requests() == set()
            for layer_name in ("mla_0", "mla_1", "idx_0"):
                torch.testing.assert_close(
                    dst_caches[r][layer_name][1:5], src_mla[layer_name][1:5]
                )
            torch.testing.assert_close(dst_caches[r]["draft_0"][1:5], src_draft[r][1:5])

        # Every rank fetched all 4 replicated + 4 local keys directly (8 keys/rank).
        assert len(svc.get_keys_by_rank[0]) == 8
        assert len(svc.get_keys_by_rank[1]) == 8

        # 2) Same req_id completed out-of-order stays isolated via ticket_key.
        t_old = bcs[0].enqueue_request("dup-id", ticket_key=1001)
        t_new = bcs[0].enqueue_request("dup-id", ticket_key=1002)
        bcs[0].complete_tcp(
            "dup-id",
            [],
            replicated_failed=False,
            all_replicated_block_ids=[],
            local_failed=False,
            local_failed_block_ids=[],
            ticket_key=1002,
        )
        assert t_new.tcp_done.is_set() and not t_old.tcp_done.is_set()
        bcs[0].complete_tcp(
            "dup-id",
            [],
            replicated_failed=False,
            all_replicated_block_ids=[],
            local_failed=False,
            local_failed_block_ids=[],
            ticket_key=1001,
        )
        assert t_old.tcp_done.is_set()
    finally:
        for bc in bcs:
            bc.close()
        shm.close()
        del dst_caches
