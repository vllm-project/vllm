# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mooncake store host-tier policies for hybrid (Mamba "align") models:
interior-state dropping (store_state_tail_tokens), superseded-checkpoint
pruning (resume and lag1 policies), sliding-window tails at stored states,
and slot-packed group pinning."""

import struct
import threading
from unittest.mock import MagicMock

import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    mamba_layer,
    sliding_window_layer,
)
from tests.v1.kv_connector.unit.test_mooncake_store_hma_e2e import (
    _DictStore,
    _full_plus_mamba_worker,
    _store_keys,
)
from tests.v1.kv_connector.unit.test_mooncake_store_scheduler import (
    _make_bare_scheduler,
    _make_offload_only_output,
    _make_worker_output,
    _register_offload_request,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (  # noqa: E501
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    BoundaryPut,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.scheduler import (  # noqa: E501
    _non_mamba_boundary_puts,
    _state_window_tail_puts,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.store_service import (  # noqa: E501
    MooncakeStoreService,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (  # noqa: E501
    MOONCAKE_OBJECT_HAS_LEASE,
    MOONCAKE_OBJECT_NOT_FOUND,
    KVCacheStoreSendingThread,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash

# ----------------------------------------------------------------------------
# Scheduler: store_state_tail_tokens and prune bookkeeping
# ----------------------------------------------------------------------------


def _offload_scheduler():
    scheduler = _make_bare_scheduler(hash_block_size=4, enable_partial_hash_hits=True)
    _register_offload_request(scheduler, prefill_end_tokens=64, num_prompt_tokens=64)
    return scheduler


def test_every_boundary_state_is_stored_by_default():
    scheduler = _offload_scheduler()
    meta = scheduler.build_connector_meta(
        _make_offload_only_output([(1, 7, 16), (1, 8, 32), (1, 9, 48)])
    )
    assert meta.requests[0].boundary_puts == [(1, 7, 16), (1, 8, 32), (1, 9, 48)]
    assert meta.requests[0].prune_resume_tokens == 0


def test_state_tail_tokens_drops_interior_states():
    scheduler = _offload_scheduler()
    # Keep from the last block boundary <= 64 - 32 = 32.
    scheduler._state_tail_tokens = 32
    meta = scheduler.build_connector_meta(
        _make_offload_only_output([(1, 7, 16), (1, 8, 32), (1, 9, 48)])
    )
    assert meta.requests[0].boundary_puts == [(1, 8, 32), (1, 9, 48)]


def test_first_state_beyond_the_resume_point_prunes_it_once():
    scheduler = _offload_scheduler()
    scheduler.prune_superseded_checkpoints = True
    scheduler._resume_tokens["req-0"] = 32

    meta = scheduler.build_connector_meta(_make_offload_only_output([(1, 7, 32)]))
    assert meta.requests[0].prune_resume_tokens == 0
    assert scheduler._resume_tokens == {"req-0": 32}

    meta = scheduler.build_connector_meta(_make_offload_only_output([(1, 8, 48)]))
    assert meta.requests[0].prune_resume_tokens == 32
    assert scheduler._resume_tokens == {}

    meta = scheduler.build_connector_meta(_make_offload_only_output([(1, 9, 64)]))
    assert meta.requests[0].prune_resume_tokens == 0


def _lag1_scheduler():
    scheduler = _offload_scheduler()
    scheduler.prune_superseded_checkpoints = True
    scheduler.prune_policy = "lag1"
    scheduler._prune_delay_s = 65.0
    scheduler._prune_lag_ttl_s = 330.0
    scheduler._resume_tokens["req-0"] = 32
    scheduler._req_origin_tokens["req-0"] = 32
    return scheduler


def test_lag1_prunes_the_producers_resume_point_and_delays_its_own():
    scheduler = _lag1_scheduler()
    hashes = scheduler._unfinished_requests["req-0"][0].block_hashes
    # The state at 32 tokens was produced by a request that resumed at 16.
    scheduler._state_origin[bytes(hashes[32 // 4 - 1])] = 16

    meta = scheduler.build_connector_meta(_make_offload_only_output([(1, 9, 48)]))

    req_meta = meta.requests[0]
    assert req_meta.prune_resume_tokens == 0
    assert req_meta.prune_targets == ((16, 65.0), (32, 330.0))
    assert req_meta.prune_origin_lookups == ()
    assert req_meta.state_origin_tokens == 32
    # This request's state at 48 records its own resume point.
    assert scheduler._state_origin[bytes(hashes[48 // 4 - 1])] == 32


def test_lag1_reads_an_unknown_origin_from_the_store():
    scheduler = _lag1_scheduler()
    meta = scheduler.build_connector_meta(_make_offload_only_output([(1, 9, 48)]))
    req_meta = meta.requests[0]
    assert req_meta.prune_origin_lookups == ((32, 65.0),)
    assert req_meta.prune_targets == ((32, 330.0),)


# ----------------------------------------------------------------------------
# Sliding-window tails at stored Mamba states
# ----------------------------------------------------------------------------


def _swa_mamba_coord() -> MooncakeStoreCoordinator:
    return MooncakeStoreCoordinator(
        [
            make_kv_cache_group(
                ["swa"],
                sliding_window_layer(
                    sliding_window=32,
                    block_size=16,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            make_kv_cache_group(
                ["mamba"],
                mamba_layer(
                    block_size=16,
                    shapes=((1,),),
                    dtypes=(torch.float32,),
                    enable_prefix_caching=True,
                ),
            ),
        ],
        16,
        16,
    )


def _state_job(completed: int) -> ReqMeta:
    return ReqMeta(
        req_id="r",
        token_len_chunk=0,
        block_ids=([1, 2, 3, 4, 5], [9]),
        block_hashes=[BlockHash(bytes([i + 1]) * 4) for i in range(6)],
        can_save=True,
        num_prompt_tokens=96,
        completed_token_len=completed,
        boundary_puts=[BoundaryPut(1, 9, 64)],
    )


def test_window_tail_blocks_cover_a_hit():
    assert _swa_mamba_coord().window_tail_blocks == {0: 2}


def test_window_tails_end_at_each_stored_state():
    coord = _swa_mamba_coord()
    assert _state_window_tail_puts(coord, _state_job(80), [16, 16]) == [
        BoundaryPut(0, 3, 48),
        BoundaryPut(0, 4, 64),
    ]
    # Blocks past the computed prefix are not stored.
    assert _state_window_tail_puts(coord, _state_job(48), [16, 16]) == [
        BoundaryPut(0, 3, 48)
    ]


def test_window_tails_are_off_by_default():
    coord = _swa_mamba_coord()
    assert _non_mamba_boundary_puts(coord, _state_job(80), [16, 16], False) == []
    assert _non_mamba_boundary_puts(coord, _state_job(80), [16, 16], True) == [
        BoundaryPut(0, 3, 48),
        BoundaryPut(0, 4, 64),
    ]


# ----------------------------------------------------------------------------
# Slot-packed groups
# ----------------------------------------------------------------------------


def test_slot_group_blocks_are_pinned_in_their_own_pool():
    scheduler = _make_bare_scheduler()
    slot_pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    scheduler._slot_group_ids = frozenset({0})
    scheduler._slot_pools = {0: slot_pool}

    shared, slots = scheduler._split_slot_ids([(0, 3), (1, 7), (0, 3), (1, 8)])
    assert shared == [7, 8]
    assert slots == {0: [3]}

    scheduler._pinned_saves[5] = ([], 1)
    scheduler._pin_slots(5, slots)
    assert slot_pool.blocks[3].ref_cnt == 1
    assert scheduler._gpu_block_pool.blocks[3].ref_cnt == 0

    scheduler.update_connector_output(_make_worker_output({5: 1}))
    assert slot_pool.blocks[3].ref_cnt == 0
    assert scheduler._pinned_slots == {}


def test_without_slot_groups_every_block_is_shared():
    scheduler = _make_bare_scheduler()
    shared, slots = scheduler._split_slot_ids([(0, 3), (1, 7), (0, 3)])
    assert shared == [3, 7]
    assert slots == {}


# ----------------------------------------------------------------------------
# Worker: pruning queue, lease retries and lag1 origin objects
# ----------------------------------------------------------------------------


def _prune_thread(store):
    worker = _full_plus_mamba_worker(_DictStore())
    thread = KVCacheStoreSendingThread(
        store_service=MooncakeStoreService(store),
        token_databases=worker.token_dbs,
        block_size=worker.block_size,
        coord=worker.coord,
        tp_rank=0,
        group_put_steps=[1, 1],
        kv_role="kv_both",
        ready_event=threading.Event(),
        replicate_config=MagicMock(),
    )
    thread.prune_delay_s = 0.0
    return worker, thread


def _hs(n: int = 4) -> list[BlockHash]:
    return [BlockHash(bytes([i + 1]) * 4) for i in range(n)]


def test_resume_state_keys_are_the_state_and_sub_chunk_keys():
    worker, thread = _prune_thread(MagicMock())
    hs = _hs()
    # Block-aligned resume point: the full-attention keys there are chain
    # blocks other prefixes share; only the Mamba state goes.
    assert thread._resume_state_keys(32, hs) == _store_keys(worker, 1, hs[1])
    assert thread._resume_state_keys(0, hs) is None


def test_superseded_state_is_removed_after_its_lease():
    store = MagicMock()
    store.batch_remove.side_effect = [
        [MOONCAKE_OBJECT_HAS_LEASE],
        [0],
    ]
    worker, thread = _prune_thread(store)
    hs = _hs()
    req = ReqMeta(
        req_id="r",
        token_len_chunk=0,
        block_ids=([], []),
        block_hashes=hs,
        prune_resume_tokens=32,
    )
    thread._prune_superseded(req)
    thread._drain_prune_queue()
    # Still leased: retried after the delay.
    thread._drain_prune_queue()

    keys = _store_keys(worker, 1, hs[1])
    assert [c[0][0] for c in store.batch_remove.call_args_list] == [keys, keys]
    assert not thread._prune_queue


def test_prune_gives_up_after_max_attempts():
    store = MagicMock()
    store.batch_remove.side_effect = lambda keys: [MOONCAKE_OBJECT_HAS_LEASE] * len(
        keys
    )
    _, thread = _prune_thread(store)
    thread.prune_max_attempts = 2
    req = ReqMeta(
        req_id="r",
        token_len_chunk=0,
        block_ids=([], []),
        block_hashes=_hs(),
        prune_resume_tokens=32,
    )
    thread._prune_superseded(req)
    for _ in range(4):
        thread._drain_prune_queue()
    assert store.batch_remove.call_count == 2


def test_missing_keys_count_as_removed():
    store = MagicMock()
    store.batch_remove.return_value = [MOONCAKE_OBJECT_NOT_FOUND]
    _, thread = _prune_thread(store)
    thread._queue_prune(["k"], 0.0)
    thread._drain_prune_queue()
    thread._drain_prune_queue()
    assert store.batch_remove.call_count == 1


def test_lag1_origin_round_trip_through_the_store():
    objects: dict[str, bytes] = {}
    store = MagicMock()
    store.put.side_effect = lambda key, value: objects.__setitem__(key, value) or 0
    store.get.side_effect = lambda key: objects.get(key, b"")
    store.batch_remove.side_effect = lambda keys: [0] * len(keys)
    worker, thread = _prune_thread(store)
    hs = _hs()

    # A producer that resumed at 16 stores its state at 32.
    thread._store_state_origins(
        ReqMeta(
            req_id="p",
            token_len_chunk=0,
            block_ids=([], []),
            block_hashes=hs,
            boundary_puts=[BoundaryPut(1, 3, 32)],
            state_origin_tokens=16,
        )
    )
    origin_key = thread._origin_key(32, hs)
    assert origin_key is not None and origin_key.endswith("#origin")
    assert objects == {origin_key: struct.pack("<q", 16)}

    # A follow-up on another engine resumes at 32: the producer's resume
    # point (16) is read from the store and pruned with its origin object.
    thread._prune_origin_lookups(
        ReqMeta(
            req_id="f",
            token_len_chunk=0,
            block_ids=([], []),
            block_hashes=hs,
            prune_origin_lookups=((32, 0.0),),
        )
    )
    thread._drain_prune_queue()
    removed = store.batch_remove.call_args[0][0]
    assert removed == [*_store_keys(worker, 1, hs[0]), thread._origin_key(16, hs)]
