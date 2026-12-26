# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from collections import OrderedDict
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.test_config import (
    _make_mamba_hybrid_kv_cache_config,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    circular_buffer_layer,
    make_kv_cache_group,
    mamba_layer,
)
from tests.v1.kv_connector.unit.test_mooncake_store_worker import (
    _load_done_configs,
    _make_store_sending_thread,
    _run_store_req,
)
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ParallelConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    BoundaryPut,
    LoadSpec,
    MooncakeLookupResult,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreWorkerMetadata,
    ReqMeta,
    RequestTracker,
    TailKeyBoundary,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.load_done import (
    LoadDoneListener,
    LoadDoneNotifier,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.scheduler import (
    MooncakeStoreScheduler,
    _partial_tail_non_mamba_puts,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.sched.output import (
    KVConnectorBlockState,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus


class _TestMooncakeStoreScheduler(MooncakeStoreScheduler):
    _gpu_block_pool: BlockPool
    _store_coord: MooncakeStoreCoordinator


def _make_bare_scheduler(
    *,
    hash_block_size: int = 16,
    enable_partial_hash_hits: bool = False,
    kv_role: str = "kv_both",
    save_decode_cache: bool = False,
    drop_consumed_tails: bool = False,
    keep_loaded_tail: bool = False,
) -> _TestMooncakeStoreScheduler:
    scheduler = object.__new__(_TestMooncakeStoreScheduler)
    scheduler.kv_role = kv_role
    scheduler.save_decode_cache = save_decode_cache
    scheduler.enable_kv_events = False
    scheduler.lookup_async = False
    scheduler.client = _StubLookupClient(hit_tokens=0)
    scheduler.enable_lookup = True
    scheduler._capacity_only = False
    scheduler._block_size = 16
    scheduler._hash_block_size = hash_block_size
    scheduler.enable_partial_hash_hits = enable_partial_hash_hits
    scheduler.kv_cache_config = SimpleNamespace()
    scheduler._store_group_ids = (0,)
    scheduler._store_group_id_by_kv_cache_group_id = {0: 0, 1: 1}
    scheduler.load_specs = {}
    scheduler._unfinished_request_ids = {"req-0"}
    scheduler._unfinished_requests = {}
    scheduler._load_failed_req_ids = set()
    scheduler._request_trackers = {}
    scheduler._finished_partial_tail_metas = {}
    scheduler._finished_lookahead_metas = {}
    scheduler._drop_consumed_tails = drop_consumed_tails
    scheduler._keep_loaded_tail = keep_loaded_tail
    scheduler._consumed_tails = OrderedDict()
    scheduler._gpu_block_pool = BlockPool(
        num_gpu_blocks=64, enable_caching=True, hash_block_size=hash_block_size
    )
    scheduler.bind_kv_cache_manager(_pool_kv_manager(scheduler._gpu_block_pool))
    scheduler._num_workers = 1
    scheduler._load_done = None
    scheduler._starts_loads_early = False
    scheduler._load_start = None
    scheduler._last_step_seq = 0
    scheduler._early_loaded_req_ids = set()
    scheduler._next_store_job_id = 0
    scheduler._pinned_saves = {}
    scheduler._boundary_state_group_ids = frozenset({1})
    scheduler._store_coord = MooncakeStoreCoordinator(
        [
            make_kv_cache_group(
                ["attention"],
                AttentionSpec(
                    block_size=max(16, hash_block_size),
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            make_kv_cache_group(
                ["mamba"],
                mamba_layer(
                    block_size=max(16, hash_block_size),
                    shapes=((1,),),
                    dtypes=(torch.float32,),
                    enable_prefix_caching=True,
                ),
            ),
        ],
        max(16, hash_block_size),
        hash_block_size,
        enable_partial_hash_hits=enable_partial_hash_hits,
    )
    return scheduler


def _make_connector_block_state(
    block_ids: tuple[list[int], ...] | None = None,
    offloads: list[tuple[int, int, int]] | None = None,
) -> KVConnectorBlockState:
    tables = {} if block_ids is None else {"req-0": block_ids}
    return KVConnectorBlockState(
        req_ids=set(tables),
        resolve_block_ids=tables.__getitem__,
        boundary_state_offloads=({} if offloads is None else {"req-0": offloads}),
    )


def _make_scheduler_output(*, scheduled_spec_tokens: list[int] | None):
    return SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["req-0"],
            new_block_ids=[([2],)],
            num_computed_tokens=[44],
        ),
        num_scheduled_tokens={"req-0": 4},
        scheduled_spec_decode_tokens=(
            {"req-0": scheduled_spec_tokens} if scheduled_spec_tokens else {}
        ),
        kv_connector_block_state=_make_connector_block_state(block_ids=([0, 1, 2],)),
    )


def _make_decode_scheduler_output(
    *, num_computed_tokens: int, num_scheduled_tokens: int = 1
) -> SimpleNamespace:
    return SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["req-0"],
            # The block that becomes full was allocated on an earlier step.
            new_block_ids=[()],
            num_computed_tokens=[num_computed_tokens],
        ),
        num_scheduled_tokens={"req-0": num_scheduled_tokens},
        scheduled_spec_decode_tokens={},
        kv_connector_block_state=_make_connector_block_state(block_ids=([0, 1, 2],)),
    )


def _make_new_scheduler_output(*, hash_block_size: int = 16) -> SimpleNamespace:
    request = SimpleNamespace(
        req_id="req-0",
        kv_transfer_params=None,
        num_computed_tokens=0,
        prompt_token_ids=list(range(32)),
        num_prompt_tokens=32,
        prefill_token_ids=list(range(32)),
        block_ids=([0, 1],),
        block_hashes=[f"h{i}".encode() for i in range(32 // hash_block_size)],
        num_tokens=32,
    )
    return SimpleNamespace(
        request=request,
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[request],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            new_block_ids=[],
            num_computed_tokens=[],
        ),
        num_scheduled_tokens={"req-0": 32},
        scheduled_spec_decode_tokens={},
        kv_connector_block_state=_make_connector_block_state(block_ids=([0, 1],)),
    )


def test_scheduler_only_tracks_token_ids_for_kv_events():
    for enable_kv_events in (False, True):
        scheduler = _make_bare_scheduler()
        scheduler.enable_kv_events = enable_kv_events
        scheduler._unfinished_requests["req-0"] = (
            _make_new_scheduler_output().request,
            ([0, 1],),
        )

        meta = scheduler.build_connector_meta(_make_new_scheduler_output())

        tracker = scheduler._request_trackers["req-0"]
        req_meta = meta.requests[0]
        if enable_kv_events:
            assert tracker.token_ids == list(range(32))
            assert req_meta.token_ids == list(range(32))
            assert req_meta.token_ids_start == 0
            tracker.token_ids.append(99)
            assert req_meta.token_ids == list(range(32))
        else:
            assert tracker.token_ids is None
            assert req_meta.token_ids is None


@pytest.mark.parametrize("token_len", [4, 12, 15, 16, 20, 32])
def test_scheduler_saves_only_at_common_hybrid_boundaries(token_len):
    scheduler = _make_bare_scheduler(hash_block_size=4, enable_partial_hash_hits=True)
    out = _make_new_scheduler_output(hash_block_size=4)
    out.num_scheduled_tokens["req-0"] = token_len
    scheduler._unfinished_requests["req-0"] = (out.request, out.request.block_ids)

    meta = scheduler.build_connector_meta(out)

    checkpoint_len = token_len // scheduler._block_size * scheduler._block_size
    assert scheduler._request_trackers["req-0"].num_saved_tokens == checkpoint_len
    if checkpoint_len:
        assert len(meta.requests) == 1
        assert meta.requests[0].token_len_chunk == checkpoint_len
    else:
        assert meta.requests == []
        assert scheduler._pinned_saves == {}


def _make_preemption_scheduler_output():
    return SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids={"req-0"},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            new_block_ids=[],
            num_computed_tokens=[],
        ),
        num_scheduled_tokens={},
        scheduled_spec_decode_tokens={},
    )


def _preempt(scheduler: MooncakeStoreScheduler):
    scheduler._unfinished_requests["req-0"][0].status = RequestStatus.PREEMPTED
    return scheduler.build_connector_meta(_make_preemption_scheduler_output())


def _make_worker_output(completed_saves: dict[int, int]) -> KVConnectorOutput:
    return KVConnectorOutput(
        kv_connector_worker_meta=MooncakeStoreWorkerMetadata(
            completed_saves=completed_saves
        )
    )


def _add_unfinished_request(
    scheduler: MooncakeStoreScheduler,
    *,
    token_ids: list[int],
    block_hashes: list[bytes],
    prefill_end_tokens: int,
) -> None:
    request = SimpleNamespace(
        all_token_ids=token_ids,
        num_prompt_tokens=prefill_end_tokens,
        block_hashes=block_hashes,
        num_output_placeholders=0,
    )
    scheduler._unfinished_requests["req-0"] = (request, ([0, 1],))
    scheduler._request_trackers["req-0"] = RequestTracker(
        req_id="req-0",
        token_len=44,
        allocated_block_ids=([0, 1],),
        num_saved_tokens=32,
        token_ids=token_ids[:44],
        prefill_end_tokens=prefill_end_tokens,
    )


def test_pending_load_for_non_chosen_connector_is_dropped():
    """A MultiConnector loser must not turn its proposed load into a save."""
    scheduler = _make_bare_scheduler()
    request = SimpleNamespace(
        request_id="req-0",
        block_hashes=[b"h0", b"h1", b"h2"],
        kv_transfer_params=None,
    )
    blocks = SimpleNamespace(get_block_ids=lambda: ([1, 2], [9]))
    scheduler.load_specs["req-0"] = LoadSpec(
        vllm_cached_tokens=0,
        kvpool_cached_tokens=48,
        can_load=False,
    )

    scheduler.update_state_after_alloc(request, blocks, num_external_tokens=0)
    meta = scheduler.build_connector_meta(_make_pending_load_scheduler_output())

    # MultiConnector exposes the real allocation to every child, but only the
    # chosen child receives external tokens. The losing store connector must
    # neither retain those blocks for a pending load nor enqueue a save from
    # the rejected speculative LoadSpec.
    assert scheduler._unfinished_requests["req-0"][1] == ()
    assert meta.requests == []
    assert "req-0" not in scheduler.load_specs
    assert "req-0" not in scheduler._request_trackers


def _make_qsa_hybrid_cache_config():
    full = AttentionSpec(block_size=800, num_kv_heads=8, head_size=64, dtype=None)
    circular = circular_buffer_layer(
        block_size=8,
        num_kv_heads=1,
        head_size=64,
        head_size_v=0,
        dtype=torch.float16,
    )
    mamba = mamba_layer(
        block_size=800,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )
    return KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(["full"], full),
            make_kv_cache_group(["qsa"], circular),
            make_kv_cache_group(["mamba"], mamba),
        ],
    )


def test_scheduler_projects_nonprefix_groups_and_mamba_ids():
    vllm_config = SimpleNamespace(
        num_hash_lookahead_tokens=0,
        speculative_config=None,
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_both", kv_connector_extra_config={}
        ),
        kv_events_config=None,
        cache_config=SimpleNamespace(
            block_size=800, enable_prefix_caching=True, prefix_match_unit=None
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, world_size=1),
    )

    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
        "scheduler.LookupKeyClient"
    ):
        scheduler = MooncakeStoreScheduler(vllm_config, _make_qsa_hybrid_cache_config())

    assert scheduler._store_group_ids == (0, 2)
    assert scheduler._boundary_state_group_ids == frozenset({1})


def test_current_save_block_ids_use_store_group_projection():
    scheduler = _make_bare_scheduler()
    scheduler.kv_cache_config = _make_qsa_hybrid_cache_config()
    scheduler._store_group_ids = (0, 2)
    meta = MooncakeStoreConnectorMetadata(set(), set())
    req_meta = ReqMeta(
        req_id="req-0",
        token_len_chunk=800,
        block_ids=(),
        block_hashes=[BlockHash(b"h0")],
        can_save=True,
    )
    meta.add_request(req_meta)
    output = SimpleNamespace(
        kv_connector_block_state=_make_connector_block_state(([10], [80], [30]))
    )

    scheduler._apply_current_save_block_ids(meta, output)

    assert req_meta.block_ids == ([10], [30])


def test_update_state_excludes_nontransfer_groups():
    """Store metadata must match the worker's registered cache groups."""
    scheduler = _make_bare_scheduler()
    scheduler._store_group_ids = (0,)
    request = SimpleNamespace(request_id="req-1", kv_transfer_params=None)
    blocks = KVCacheBlocks(([KVCacheBlock(1), KVCacheBlock(2)], [KVCacheBlock(9)]))

    scheduler.update_state_after_alloc(request, blocks, num_external_tokens=32)

    assert scheduler._unfinished_requests["req-1"][1] == ([1, 2],)


def _setup_decode_request(
    *,
    kv_role: str = "kv_consumer",
    save_decode_cache: bool = False,
    token_len: int = 47,
) -> tuple[_TestMooncakeStoreScheduler, RequestTracker]:
    scheduler = _make_bare_scheduler(
        kv_role=kv_role, save_decode_cache=save_decode_cache
    )
    token_ids = list(range(token_len + 1))
    _add_unfinished_request(
        scheduler,
        token_ids=token_ids,
        block_hashes=[b"h0", b"h1", b"h2"],
        prefill_end_tokens=32,
    )
    tracker = scheduler._request_trackers["req-0"]
    tracker.token_len = token_len
    tracker.allocated_block_ids = ([0, 1, 2],)
    tracker.token_ids = token_ids[:token_len]
    return scheduler, tracker


def test_cached_request_with_spec_decode_does_not_save_scheduled_drafts():
    # Drafts in scheduled_spec_decode_tokens are not appended to all_token_ids
    # yet, so the tracker's token_len does not advance and num_tokens_to_save
    # stays below chunk_boundary — the save is naturally skipped.
    scheduler = _make_bare_scheduler()
    _add_unfinished_request(
        scheduler,
        token_ids=list(range(44)),
        block_hashes=[b"h0", b"h1"],
        prefill_end_tokens=48,
    )

    meta = scheduler.build_connector_meta(
        _make_scheduler_output(scheduled_spec_tokens=[101, 102, 103])
    )

    assert meta.requests == []
    tracker = scheduler._request_trackers["req-0"]
    assert tracker.token_len == 44
    assert tracker.num_saved_tokens == 32
    assert tracker.allocated_block_ids == ([0, 1, 2],)


def test_cached_request_without_spec_decode_keeps_current_step_save_overlap():
    scheduler = _make_bare_scheduler()
    _add_unfinished_request(
        scheduler,
        token_ids=list(range(48)),
        block_hashes=[b"h0", b"h1", b"h2"],
        prefill_end_tokens=48,
    )

    meta = scheduler.build_connector_meta(
        _make_scheduler_output(scheduled_spec_tokens=None)
    )

    assert len(meta.requests) == 1
    req_meta = meta.requests[0]
    assert req_meta.req_id == "req-0"
    assert req_meta.can_save is True
    assert req_meta.token_len_chunk == 48
    tracker = scheduler._request_trackers["req-0"]
    assert tracker.token_len == 48
    assert tracker.num_saved_tokens == 48


@pytest.mark.parametrize("kv_role", ["kv_consumer", "kv_both"])
def test_decode_tracking_is_skipped_by_default(kv_role):
    scheduler, tracker = _setup_decode_request(kv_role=kv_role)

    meta = scheduler.build_connector_meta(
        _make_decode_scheduler_output(num_computed_tokens=47)
    )

    assert meta.requests == []
    assert tracker.token_len == 47
    assert tracker.num_saved_tokens == 32
    assert tracker.allocated_block_ids == ([0, 1, 2],)
    assert tracker.token_ids == list(range(47))


def test_fresh_consumer_first_decode_save_can_backfill_missing_prompt():
    scheduler = _make_bare_scheduler(
        kv_role="kv_consumer",
        save_decode_cache=True,
    )
    scheduler.enable_kv_events = True
    new_output = _make_new_scheduler_output()
    request = new_output.request
    request.block_ids = ([0, 1, 2],)
    request.block_hashes = [b"h0", b"h1", b"h2"]
    request.all_token_ids = list(range(48))
    request.num_tokens = len(request.all_token_ids)
    request.num_output_placeholders = 0
    scheduler._unfinished_requests["req-0"] = (request, request.block_ids)

    # The consumer does not save during prefill, so its first decode save must
    # still cover the prompt. The worker deduplicates prompt blocks already in
    # the Store and fills any that are missing, preserving a complete prefix.
    assert scheduler.build_connector_meta(new_output).requests == []
    tracker = scheduler._request_trackers["req-0"]
    assert tracker.num_saved_tokens == 0

    # The first decode step checks/saves the block-aligned prompt. The worker's
    # Store dedup turns this into a no-op when the producer already saved it.
    [prompt_meta] = scheduler.build_connector_meta(
        _make_decode_scheduler_output(num_computed_tokens=32)
    ).requests
    assert prompt_meta.token_len_chunk == 32
    assert prompt_meta.token_ids_start == 0
    assert prompt_meta.token_ids == list(range(32))

    for num_computed_tokens in range(33, 48):
        meta = scheduler.build_connector_meta(
            _make_decode_scheduler_output(
                num_computed_tokens=num_computed_tokens,
            )
        )
        if num_computed_tokens < 47:
            assert meta.requests == []

    [req_meta] = meta.requests
    assert req_meta.token_len_chunk == 48
    assert req_meta.token_ids_start == 32
    assert req_meta.token_ids == list(range(32, 48))
    assert tracker.num_saved_tokens == 48


@pytest.mark.parametrize("token_len, saved_tokens", [(46, 32), (47, 48)])
def test_consumer_saves_only_full_decode_blocks(token_len, saved_tokens):
    scheduler, tracker = _setup_decode_request(
        save_decode_cache=True, token_len=token_len
    )

    meta = scheduler.build_connector_meta(
        _make_decode_scheduler_output(num_computed_tokens=token_len)
    )

    assert tracker.token_len == token_len + 1
    assert tracker.num_saved_tokens == saved_tokens
    if saved_tokens == 32:
        assert meta.requests == []
    else:
        [req_meta] = meta.requests
        assert req_meta.can_save is True
        assert req_meta.token_len_chunk == 48
        assert req_meta.block_ids == ([0, 1, 2],)
        assert req_meta.token_ids == list(range(32, 48))
        assert req_meta.token_ids_start == 32
        assert tracker.token_ids is not None
        tracker.token_ids.append(999)
        assert req_meta.token_ids == list(range(32, 48))


def test_preemption_removes_tracker():
    scheduler = _make_bare_scheduler()
    _add_unfinished_request(
        scheduler,
        token_ids=list(range(44)),
        block_hashes=[b"h0", b"h1"],
        prefill_end_tokens=48,
    )
    scheduler._request_trackers["req-0"].has_pending_offload = True

    _preempt(scheduler)

    assert "req-0" not in scheduler._request_trackers


def test_preemption_clears_stale_load_state():
    scheduler = _make_bare_scheduler()
    _make_pending_load_unfinished_request(
        scheduler,
        num_tokens=48,
        block_hashes=[b"h0", b"h1", b"h2"],
        block_ids=([10, 11, 12],),
    )
    scheduler.load_specs["req-0"] = LoadSpec(
        vllm_cached_tokens=0,
        kvpool_cached_tokens=48,
        can_load=True,
    )

    meta = _preempt(scheduler)

    assert meta.requests == []
    assert "req-0" not in scheduler.load_specs
    assert "req-0" not in scheduler._unfinished_requests


def _make_pending_load_unfinished_request(
    scheduler: MooncakeStoreScheduler,
    *,
    num_tokens: int,
    block_hashes: list[bytes],
    block_ids: tuple[list[int], ...] = ([0, 1, 2],),
) -> None:
    request = SimpleNamespace(
        num_tokens=num_tokens,
        num_prompt_tokens=num_tokens,
        block_hashes=block_hashes,
        num_output_placeholders=0,
    )
    scheduler._unfinished_requests["req-0"] = (request, block_ids)


def _make_pending_load_scheduler_output() -> SimpleNamespace:
    """scheduler_output for a step where req-0 is parked on a pending load
    (not in scheduled_new_reqs or scheduled_cached_reqs)."""
    return SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            new_block_ids=[],
            num_computed_tokens=[],
        ),
        num_scheduled_tokens={},
        scheduled_spec_decode_tokens={},
    )


def test_pending_load_does_not_co_queue_save():
    # Regression: a cache-hit request waiting on an async load must not also
    # enqueue a save in the same scheduling step. Co-queuing both produces a
    # recv+send pair for the same req_id, and the scheduler's
    # _update_from_kv_xfer_finished then trips `assert req_id in self.requests`
    # when a completion lands for a request it has already dropped.
    scheduler = _make_bare_scheduler()
    _make_pending_load_unfinished_request(
        scheduler,
        num_tokens=48,
        block_hashes=[b"h0", b"h1", b"h2"],
    )
    scheduler.load_specs["req-0"] = LoadSpec(
        vllm_cached_tokens=0,
        kvpool_cached_tokens=48,
        can_load=True,
    )

    meta = scheduler.build_connector_meta(_make_pending_load_scheduler_output())

    assert len(meta.requests) == 1
    req_meta = meta.requests[0]
    assert req_meta.req_id == "req-0"
    # Save must be off so the worker does not call add_stored_request.
    assert req_meta.can_save is False
    # Load is still issued as planned.
    assert req_meta.load_spec is not None
    assert req_meta.load_spec.can_load is True
    # Pending loads must not leave a tracker eligible for finish-time saves.
    assert "req-0" not in scheduler._request_trackers


def _make_resumed_unfinished_request(
    scheduler: MooncakeStoreScheduler,
    *,
    token_ids: list[int],
    block_hashes: list[bytes],
    num_computed_tokens: int,
) -> None:
    request = SimpleNamespace(
        kv_transfer_params=None,
        all_token_ids=token_ids,
        num_tokens=len(token_ids),
        num_prompt_tokens=32,
        block_hashes=block_hashes,
        num_computed_tokens=num_computed_tokens,
        num_output_placeholders=0,
    )
    scheduler._unfinished_requests["req-0"] = (request, ([0, 1],))


def _make_resumed_scheduler_output(*, num_scheduled_tokens: int) -> SimpleNamespace:
    # A resumed-from-preemption step: the scheduler lists the request in
    # scheduled_new_reqs with the FULL block table and its prompt + previously
    # generated tokens as prefill_token_ids.
    return SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="req-0",
                num_computed_tokens=0,
                prompt_token_ids=list(range(32)),
                prefill_token_ids=list(range(48)),
                block_ids=([0, 1, 2],),
            )
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            new_block_ids=[],
            num_computed_tokens=[],
        ),
        num_scheduled_tokens={"req-0": num_scheduled_tokens},
        scheduled_spec_decode_tokens={},
        kv_connector_block_state=_make_connector_block_state(block_ids=([0, 1, 2],)),
    )


def test_resumed_from_preemption_with_load_skips_save():
    # On resume-from-preemption with a cache hit, the same co-queueing race
    # applies: the new-request path in build_connector_meta also passes
    # load_spec.can_load=True. Skip save in this step; subsequent
    # cached_reqs steps will save new tokens normally.
    scheduler = _make_bare_scheduler()
    _make_resumed_unfinished_request(
        scheduler,
        token_ids=list(range(48)),
        block_hashes=[b"h0", b"h1", b"h2"],
        num_computed_tokens=0,
    )
    scheduler.load_specs["req-0"] = LoadSpec(
        vllm_cached_tokens=0,
        kvpool_cached_tokens=48,
        can_load=True,
    )

    meta = scheduler.build_connector_meta(
        _make_resumed_scheduler_output(num_scheduled_tokens=48)
    )

    assert len(meta.requests) == 1
    req_meta = meta.requests[0]
    assert req_meta.req_id == "req-0"
    assert req_meta.can_save is False
    assert req_meta.load_spec is not None
    assert req_meta.load_spec.can_load is True
    tracker = scheduler._request_trackers["req-0"]
    assert tracker.num_saved_tokens == 0


def test_resumed_from_preemption_without_load_still_saves():
    # No load_spec → behavior is unchanged: save proceeds.
    scheduler = _make_bare_scheduler()
    _make_resumed_unfinished_request(
        scheduler,
        token_ids=list(range(48)),
        block_hashes=[b"h0", b"h1", b"h2"],
        num_computed_tokens=0,
    )

    meta = scheduler.build_connector_meta(
        _make_resumed_scheduler_output(num_scheduled_tokens=48)
    )

    assert len(meta.requests) == 1
    req_meta = meta.requests[0]
    assert req_meta.req_id == "req-0"
    assert req_meta.can_save is True
    assert req_meta.load_spec is None
    tracker = scheduler._request_trackers["req-0"]
    assert tracker.num_saved_tokens == 48


def test_running_request_appends_blocks():
    """Regression: a running request carries a *delta* new_block_ids and must be
    APPENDED to the tracker's existing blocks.
    Treating it as resumed would replace allocated_block_ids with just the
    delta while token_len stays at the full computed length, so the store
    path's block_ids[start // block_size] runs off the end (the
    "list index out of range" / token_len >> len(block_ids) bug).
    """
    scheduler = _make_bare_scheduler()
    _add_unfinished_request(
        scheduler,
        token_ids=list(range(48)),
        block_hashes=[b"h0", b"h1", b"h2"],
        prefill_end_tokens=48,
    )

    meta = scheduler.build_connector_meta(
        _make_scheduler_output(scheduled_spec_tokens=None)
    )

    tracker = scheduler._request_trackers["req-0"]
    # Delta [2] appended to existing [0, 1] (decode path), not replaced by [2].
    assert tracker.allocated_block_ids == ([0, 1, 2],)
    # token_len stays covered by the block table: no store-path under-count.
    blocks_held = sum(len(g) for g in tracker.allocated_block_ids)
    assert tracker.token_len // scheduler._block_size <= blocks_held
    assert len(meta.requests) == 1
    assert meta.requests[0].token_len_chunk == 48


def test_resumed_request_replaces_blocks():
    """A resumed request gets the FULL block table in scheduled_new_reqs and must
    REPLACE the tracker's blocks (not append), even if a stale tracker from
    before preemption is still present."""
    scheduler = _make_bare_scheduler()
    _make_resumed_unfinished_request(
        scheduler,
        token_ids=list(range(48)),
        block_hashes=[b"h0", b"h1", b"h2"],
        num_computed_tokens=0,
    )
    # Stale pre-preemption tracker that must be overwritten, not appended to.
    scheduler._request_trackers["req-0"] = RequestTracker(
        req_id="req-0",
        token_len=99,
        allocated_block_ids=([7, 8, 9],),
        num_saved_tokens=0,
    )

    scheduler.build_connector_meta(
        _make_resumed_scheduler_output(num_scheduled_tokens=48)
    )

    tracker = scheduler._request_trackers["req-0"]
    # Replaced with the full table from block_ids, not appended to [7,8,9].
    assert tracker.allocated_block_ids == ([0, 1, 2],)
    assert tracker.token_len == 48
    blocks_held = sum(len(g) for g in tracker.allocated_block_ids)
    assert tracker.token_len // scheduler._block_size <= blocks_held


# Focused tests for ReqMeta.from_request_tracker — the centralized guard that
# enforces "a ReqMeta never carries both a save and a load".


def test_from_request_tracker_load_overrides_caller_skip_save():
    # Caller asks for skip_save=False, but load_spec.can_load=True. The
    # function must force skip_save=True to avoid producing a ReqMeta the
    # worker would enqueue on both kv_send_thread and kv_recv_thread.
    tracker = RequestTracker(
        req_id="req-0",
        token_len=48,
        allocated_block_ids=([0, 1, 2],),
        num_saved_tokens=0,
    )
    load_spec = LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=48, can_load=True)

    req_meta = ReqMeta.from_request_tracker(
        tracker,
        block_size=16,
        hash_block_size=16,
        load_spec=load_spec,
        skip_save=False,
        block_hashes=[BlockHash(b"h0"), BlockHash(b"h1"), BlockHash(b"h2")],
    )

    assert req_meta is not None
    assert req_meta.can_save is False
    assert req_meta.load_spec is load_spec
    assert tracker.num_saved_tokens == 0


def test_from_request_tracker_load_with_can_load_false_still_saves():
    # A LoadSpec with can_load=False (e.g., no external tokens to load after
    # update_state_after_alloc) must not suppress the save.
    tracker = RequestTracker(
        req_id="req-0",
        token_len=48,
        allocated_block_ids=([0, 1, 2],),
        num_saved_tokens=0,
    )
    load_spec = LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=48, can_load=False)

    req_meta = ReqMeta.from_request_tracker(
        tracker,
        block_size=16,
        hash_block_size=16,
        load_spec=load_spec,
        skip_save=False,
        block_hashes=[BlockHash(b"h0"), BlockHash(b"h1"), BlockHash(b"h2")],
    )

    assert req_meta is not None
    assert req_meta.can_save is True
    # from_request_tracker clears load_spec when can_load is False.
    assert req_meta.load_spec is None
    assert tracker.num_saved_tokens == 48


@pytest.mark.parametrize("token_len,save_partial_tail", [(48, False), (13, True)])
def test_from_request_tracker_no_load_saves_normally(token_len, save_partial_tail):
    tracker = RequestTracker(
        req_id="req-0",
        token_len=token_len,
        allocated_block_ids=([0, 1, 2],),
        num_saved_tokens=0,
        prefill_end_tokens=token_len,
    )
    if save_partial_tail:
        tracker.token_len = 8
        assert (
            ReqMeta.from_request_tracker(
                tracker, 16, 16, save_partial_tail=True, num_prompt_tokens=token_len
            )
            is None
        )
        tracker.token_len = token_len

    req_meta = ReqMeta.from_request_tracker(
        tracker,
        block_size=16,
        hash_block_size=16,
        load_spec=None,
        skip_save=False,
        block_hashes=[BlockHash(b"h0"), BlockHash(b"h1"), BlockHash(b"h2")],
        save_partial_tail=save_partial_tail,
        num_prompt_tokens=token_len,
    )

    assert req_meta is not None
    assert req_meta.can_save is True
    assert req_meta.load_spec is None
    assert req_meta.token_len_chunk == token_len // 16 * 16
    assert req_meta.completed_token_len == token_len
    assert req_meta.boundary_puts is None
    assert tracker.num_saved_tokens == token_len // 16 * 16
    assert (
        ReqMeta.from_request_tracker(
            tracker,
            16,
            16,
            save_partial_tail=save_partial_tail,
            num_prompt_tokens=token_len,
        )
        is None
    )


def test_partial_tail_is_resolved_once_on_the_prompt_completing_save():
    scheduler = _make_bare_scheduler(
        hash_block_size=4, enable_partial_hash_hits=True, save_decode_cache=True
    )
    scheduler._store_group_ids = (0, 1)
    _add_unfinished_request(
        scheduler,
        token_ids=list(range(48)),
        block_hashes=[bytes([i]) for i in range(12)],
        prefill_end_tokens=45,
    )
    block_ids = ([0, 1, 2], [50])
    scheduler._request_trackers["req-0"].allocated_block_ids = block_ids

    def step(num_computed_tokens: int, num_scheduled_tokens: int):
        return scheduler.build_connector_meta(
            SimpleNamespace(
                finished_req_ids=set(),
                preempted_req_ids=set(),
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["req-0"],
                    new_block_ids=[()],
                    num_computed_tokens=[num_computed_tokens],
                ),
                num_scheduled_tokens={"req-0": num_scheduled_tokens},
                scheduled_spec_decode_tokens={},
                kv_connector_block_state=_make_connector_block_state(block_ids),
            )
        ).requests

    # The save that completes the prompt carries the tail for the worker.
    (req_meta,) = step(44, 1)
    assert req_meta.publish_partial_tail
    assert req_meta.boundary_puts == [(0, 2, 44)]

    # A later save does not recompute or resend it.
    (req_meta,) = step(45, 3)
    assert req_meta.token_len_chunk == 48
    assert not req_meta.publish_partial_tail
    assert req_meta.boundary_puts is None


@pytest.mark.cpu_test
@pytest.mark.parametrize("hash_block_size", [4, 16])
@pytest.mark.parametrize("can_load", [False, True])
def test_from_request_tracker_caps_save_length_without_changing_load(
    hash_block_size, can_load
):
    tracker = RequestTracker(
        req_id="req-0",
        token_len=48,
        allocated_block_ids=([1, 2, 3],),
        num_saved_tokens=0,
    )
    load_spec = LoadSpec(0, 48, can_load=True) if can_load else None
    for hash_tokens in (0, 20, 48, 64):
        hashes = [bytes([i]) for i in range(hash_tokens // hash_block_size)]
        meta = ReqMeta.from_request_tracker(
            tracker,
            16,
            hash_block_size,
            block_hashes=hashes,
            load_spec=load_spec,
        )
        if can_load:
            assert meta is not None and not meta.can_save
            assert meta.token_len_chunk == min(hash_tokens // 16 * 16, 48)
            assert meta.load_spec is not None and meta.load_spec is load_spec
            assert meta.load_spec.kvpool_cached_tokens == 48
            assert tracker.num_saved_tokens == 0
        elif hash_tokens in (0, 64):
            assert meta is None
        else:
            assert meta is not None and meta.can_save
            assert meta.token_len_chunk == hash_tokens // 16 * 16
            assert tracker.num_saved_tokens == meta.token_len_chunk


class _StubLookupClient:
    def __init__(self, hit_tokens: int, peek_hit: int | None = None) -> None:
        self._hit_tokens = hit_tokens
        self._peek_hit = peek_hit
        self.num_tokens: list[int] = []
        self.prefetched: list[tuple[str, int]] = []
        self.discarded: list[str] = []

    def discard(self, req_id):
        self.discarded.append(req_id)

    def prefetch(self, req_id: str, num_tokens: int, block_hashes: list[bytes]):
        self.prefetched.append((req_id, num_tokens))
        return True

    def peek(self, req_id: str) -> int | None:
        return self._peek_hit

    def lookup(
        self,
        req_id: str,
        num_tokens: int,
        block_hashes: list[bytes],
        non_block: bool = False,
    ) -> MooncakeLookupResult:
        self.num_tokens.append(num_tokens)
        return MooncakeLookupResult(self._hit_tokens)


def _make_admission_request(request_id="req-0"):
    return SimpleNamespace(
        request_id=request_id,
        num_tokens=48,
        block_hashes=[b"h0", b"h1", b"h2"],
        skip_reading_external_kv=False,
    )


def test_admission_lookup_waits_to_create_load_until_local_hit_is_known():
    scheduler = _make_bare_scheduler()
    scheduler.lookup_async = scheduler.load_async = True
    scheduler.client = _StubLookupClient(hit_tokens=32)
    request = _make_admission_request()

    scheduler.start_lookup_prefetch(request)

    assert isinstance(scheduler.client, _StubLookupClient)
    assert scheduler.client.prefetched == [(request.request_id, 48)]
    assert scheduler.load_specs == {}
    assert scheduler._unfinished_requests == {}
    assert scheduler.get_num_new_matched_tokens(request, 16) == (16, True)
    assert scheduler.load_specs[request.request_id].vllm_cached_tokens == 16
    assert scheduler.load_specs[request.request_id].can_load is False


@pytest.mark.parametrize(
    "option", ["sync", "disabled", "skip_cache", "short", "no_hash"]
)
def test_admission_lookup_skips_ineligible_requests(option):
    scheduler = _make_bare_scheduler()
    scheduler.lookup_async = True
    scheduler.client = _StubLookupClient(hit_tokens=32)
    request = _make_admission_request()
    if option == "sync":
        scheduler.lookup_async = False
    elif option == "disabled":
        scheduler.enable_lookup = False
    elif option == "skip_cache":
        request.skip_reading_external_kv = True
    elif option == "short":
        request.num_tokens = 12
    else:
        request.block_hashes = []

    scheduler.start_lookup_prefetch(request)
    assert isinstance(scheduler.client, _StubLookupClient)
    assert scheduler.client.prefetched == []


@pytest.mark.parametrize(
    "option, expected",
    [
        ("lookup_in_flight", True),
        ("lookup_hit", True),
        ("lookup_miss", False),
        ("sync_lookup", True),
        ("disabled", False),
        ("sync_load", False),
        ("short", False),
        ("load_failed", False),
    ],
)
def test_may_load_async_reports_requests_that_can_still_hit(option, expected):
    """Such requests enter the async-load queue, whose loads start while the
    running batch is full; a finished lookup without a hit cannot load."""
    scheduler = _make_bare_scheduler()
    scheduler.start_loads_when_full = scheduler.lookup_async = True
    scheduler.load_async = True
    peek_hit = {"lookup_hit": 32, "lookup_miss": 0}.get(option)
    scheduler.client = _StubLookupClient(hit_tokens=32, peek_hit=peek_hit)
    request = _make_admission_request()
    if option == "sync_lookup":
        scheduler.lookup_async = False
    elif option == "disabled":
        scheduler.start_loads_when_full = False
    elif option == "sync_load":
        scheduler.load_async = False
    elif option == "short":
        request.num_tokens = 12
    elif option == "load_failed":
        scheduler._load_failed_req_ids.add(request.request_id)

    assert scheduler.may_load_async(request) is expected


def test_admission_lookup_is_discarded_on_preemption():
    """Finished requests are released in request_finished; preempted ones
    are not finished, so build_connector_meta discards their lookup."""
    scheduler = _make_bare_scheduler()
    scheduler.lookup_async = True
    scheduler.client = _StubLookupClient(hit_tokens=32)
    request = _make_admission_request()

    scheduler.build_connector_meta(_make_preemption_scheduler_output())

    assert isinstance(scheduler.client, _StubLookupClient)
    assert scheduler.client.discarded == [request.request_id]


def test_full_external_hit_keeps_kvpool_cached_tokens_block_aligned():
    # The worker re-derives a full external hit below the request end on an
    # existing boundary, so the scheduler receives the usable aligned hit.
    scheduler = _make_bare_scheduler()
    scheduler.load_async = True
    lookup_client = _StubLookupClient(hit_tokens=32)
    scheduler.client = lookup_client

    request = _make_admission_request()

    need_to_allocate, load_async = scheduler.get_num_new_matched_tokens(
        request, num_computed_tokens=16
    )

    # 47 // 16 * 16 == 32 tokens left in external store after reserving the
    # sub-block tail for sampling. 32 - 16 (local) == 16 to load.
    assert need_to_allocate == 16
    assert load_async is True
    load_spec = scheduler.load_specs["req-0"]
    assert lookup_client.num_tokens == [48]
    # The load mask must use the request length the lookup used.
    assert load_spec.num_request_tokens == 48
    assert load_spec.vllm_cached_tokens == 16
    assert load_spec.kvpool_cached_tokens == 32
    assert load_spec.kvpool_cached_tokens % 16 == 0


def test_full_external_hit_with_full_local_hit_skips_load():
    # When local prefix cache already covers the block-aligned external hit,
    # there is nothing for the connector to load. The pre-fix behavior would
    # have scheduled a 15-token load that the recv thread couldn't translate
    # into any block-aligned key.
    scheduler = _make_bare_scheduler()
    scheduler.load_async = True
    lookup_client = _StubLookupClient(hit_tokens=32)
    scheduler.client = lookup_client

    request = _make_admission_request()

    need_to_allocate, load_async = scheduler.get_num_new_matched_tokens(
        request, num_computed_tokens=32
    )

    assert need_to_allocate == 0
    assert load_async is False
    assert "req-0" not in scheduler.load_specs


def test_partial_hash_hit_block_aligned_local_loads_partial_tail():
    # Fine-grained on (hash=4, block=16): a block-aligned local hit can pull a
    # sub-block remote hit (24 = a hash boundary inside block 1). Loads [16, 24).
    scheduler = _make_bare_scheduler(hash_block_size=4, enable_partial_hash_hits=True)
    scheduler.load_async = True
    lookup_client = _StubLookupClient(hit_tokens=24)
    scheduler.client = lookup_client

    request = SimpleNamespace(
        skip_reading_external_kv=False,
        request_id="req-0",
        num_tokens=32,
        block_hashes=[
            b"h0",
            b"h1",
            b"h2",
            b"h3",
            b"h4",
            b"h5",
            b"h6",
            b"h7",
        ],
    )

    need_to_allocate, load_async = scheduler.get_num_new_matched_tokens(
        request, num_computed_tokens=16
    )

    assert need_to_allocate == 8
    assert load_async is True
    load_spec = scheduler.load_specs["req-0"]
    assert load_spec.vllm_cached_tokens == 16
    assert load_spec.kvpool_cached_tokens == 24


def test_partial_hash_hit_no_remote_gain_skips_load():
    # Core always presents a block-aligned local hit (it floors a sub-block
    # tail before calling the connector). When the remote hit does not exceed
    # that block-aligned local hit, nothing is loaded.
    scheduler = _make_bare_scheduler(hash_block_size=4, enable_partial_hash_hits=True)
    scheduler.load_async = True
    lookup_client = _StubLookupClient(hit_tokens=16)
    scheduler.client = lookup_client

    request = SimpleNamespace(
        skip_reading_external_kv=False,
        request_id="req-0",
        num_tokens=32,
        block_hashes=[
            b"h0",
            b"h1",
            b"h2",
            b"h3",
            b"h4",
            b"h5",
            b"h6",
            b"h7",
        ],
    )

    need_to_allocate, load_async = scheduler.get_num_new_matched_tokens(
        request, num_computed_tokens=16
    )

    assert need_to_allocate == 0
    assert load_async is False
    assert "req-0" not in scheduler.load_specs


def test_sub_block_prompt_looks_up_with_fine_grained():
    # A prompt smaller than one block (12 < block 16). With fine-grained partial
    # hits the sub-block prefix is worth looking up (floor is the hash unit 4,
    # not a full block), so a remote partial hit is loaded. Pre-change the
    # block-size floor returned (0, False) for such prompts.
    scheduler = _make_bare_scheduler(hash_block_size=4, enable_partial_hash_hits=True)
    scheduler.load_async = True
    lookup_client = _StubLookupClient(hit_tokens=8)
    scheduler.client = lookup_client

    request = SimpleNamespace(
        skip_reading_external_kv=False,
        request_id="req-0",
        num_tokens=12,
        block_hashes=[b"h0", b"h1", b"h2"],
    )

    need_to_allocate, load_async = scheduler.get_num_new_matched_tokens(
        request, num_computed_tokens=0
    )

    assert need_to_allocate == 8
    assert load_async is True
    assert scheduler.load_specs["req-0"].kvpool_cached_tokens == 8


def test_sub_block_prompt_not_looked_up_without_fine_grained():
    # Without fine-grained partial hits, sub-block prompts still skip the lookup
    # (there is no full block, and no sub-block key granularity).
    scheduler = _make_bare_scheduler()
    lookup_client = _StubLookupClient(hit_tokens=8)
    scheduler.client = lookup_client

    request = SimpleNamespace(
        skip_reading_external_kv=False,
        request_id="req-0",
        num_tokens=12,
        block_hashes=[b"h0", b"h1", b"h2"],
    )

    need_to_allocate, load_async = scheduler.get_num_new_matched_tokens(
        request, num_computed_tokens=0
    )

    assert need_to_allocate == 0
    assert load_async is False
    assert "req-0" not in scheduler.load_specs


def test_request_skip_external_kv_avoids_store_lookup():
    scheduler = _make_bare_scheduler()
    scheduler.client = _StubLookupClient(hit_tokens=32)
    request = _make_admission_request()
    request.skip_reading_external_kv = True

    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    assert isinstance(scheduler.client, _StubLookupClient)
    assert scheduler.client.num_tokens == []
    assert scheduler.load_specs == {}


def test_failed_load_skips_store_lookup_until_finished():
    # A store whose lookup keeps hitting while the GET keeps failing must not
    # make the request reload forever; it recomputes locally instead.
    scheduler = _make_bare_scheduler()
    scheduler.load_async = True
    lookup_client = _StubLookupClient(hit_tokens=32)
    scheduler.client = lookup_client
    request = _make_admission_request()
    assert scheduler.get_num_new_matched_tokens(request, 0) == (32, True)
    scheduler.update_connector_output(
        KVConnectorOutput(failed_recving={request.request_id})
    )

    num_lookups = len(lookup_client.num_tokens)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    assert len(lookup_client.num_tokens) == num_lookups

    finished_output = _make_preemption_scheduler_output()
    finished_output.preempted_req_ids = set()
    finished_output.finished_req_ids = {request.request_id}
    scheduler.build_connector_meta(finished_output)
    assert scheduler._load_failed_req_ids == set()


def test_early_load_report_replaces_step_output_report(monkeypatch):
    """A load every rank reported early finishes once, and the request
    loads again only after the step-output report of that load."""
    with _load_done_configs(monkeypatch, num_ranks=2) as configs:
        scheduler = _make_bare_scheduler()
        scheduler.load_async = True
        scheduler.client = _StubLookupClient(hit_tokens=32)
        scheduler._load_done = LoadDoneListener(configs[0], num_workers=2)
        _make_pending_load_unfinished_request(
            scheduler, num_tokens=48, block_hashes=[b"h0", b"h1", b"h2"]
        )
        scheduler.load_specs["req-0"] = LoadSpec(
            vllm_cached_tokens=0, kvpool_cached_tokens=48, can_load=True
        )
        meta = scheduler.build_connector_meta(_make_pending_load_scheduler_output())
        notifiers = [LoadDoneNotifier(config) for config in configs]
        for notifier in notifiers:
            notifier.notify("req-0", meta.requests[0].load_seq)

        output = KVConnectorOutput()
        deadline = time.monotonic() + 5.0
        while output.finished_recving is None and time.monotonic() < deadline:
            scheduler.update_connector_output(output)
        assert output.finished_recving == {"req-0"}

        request = _make_admission_request()
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        output = KVConnectorOutput(finished_recving={"req-0"})
        scheduler.update_connector_output(output)
        assert output.finished_recving is None
        assert scheduler.get_num_new_matched_tokens(request, 0) == (32, True)


def test_failed_load_of_aborted_request_is_not_tracked():
    # An abort cleans the request up before its in-flight load reports the
    # failure; the late report must not leave a stale entry behind.
    scheduler = _make_bare_scheduler()
    finished_output = _make_preemption_scheduler_output()
    finished_output.preempted_req_ids = set()
    finished_output.finished_req_ids = {"req-0"}
    scheduler.build_connector_meta(finished_output)

    scheduler.update_connector_output(KVConnectorOutput(failed_recving={"req-0"}))
    assert scheduler._load_failed_req_ids == set()


def test_disabled_lookup_reports_no_hit_without_querying_client():
    # With enable_lookup=False the connector reports no external hit without
    # consulting the lookup client, so admission is never deferred on a store
    # lookup. Used by instances that only contribute store capacity.
    scheduler = _make_bare_scheduler()
    scheduler.enable_lookup = False
    lookup_client = _StubLookupClient(hit_tokens=32)
    scheduler.client = lookup_client

    request = SimpleNamespace(
        request_id="req-0",
        num_tokens=48,
        block_hashes=[b"h0", b"h1", b"h2"],
    )

    need_to_allocate, load_async = scheduler.get_num_new_matched_tokens(
        request, num_computed_tokens=0
    )

    assert need_to_allocate == 0
    assert load_async is False
    assert lookup_client.num_tokens == []
    assert scheduler.load_specs == {}


def _add_pending_partial_tail_request(
    scheduler: MooncakeStoreScheduler,
    *,
    num_tokens: int,
    block_hashes: list[bytes],
    block_ids: tuple[list[int], ...],
) -> SimpleNamespace:
    """Register a sub-block request and return the step that offloads its tail.

    The CoW block holding the tail is block 7, which the core deliberately keeps
    out of the request's block table.
    """
    request = SimpleNamespace(
        all_token_ids=list(range(num_tokens)),
        block_hashes=block_hashes,
        num_output_placeholders=0,
        num_prompt_tokens=13,
    )
    scheduler._unfinished_requests["req-0"] = (request, block_ids)
    scheduler._request_trackers["req-0"] = RequestTracker(
        req_id="req-0",
        token_len=num_tokens,
        allocated_block_ids=block_ids,
        num_saved_tokens=0,
        token_ids=list(range(num_tokens)),
        prefill_end_tokens=num_tokens,
    )
    return SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            new_block_ids=[],
            num_computed_tokens=[],
        ),
        num_scheduled_tokens={},
        scheduled_spec_decode_tokens={},
        kv_connector_block_state=_make_connector_block_state(
            block_ids=block_ids,
            offloads=[(1, 7, 12)],
        ),
    )


def test_pending_partial_tail_emits_offload_only_reqmeta():
    # A sub-block prompt never produces a block-aligned save, so the partial-
    # tail offload arriving this step is emitted as an offload-only ReqMeta
    # (can_save=True so it takes the normal enqueue path, token_len_chunk=0 so
    # the worker skips the normal save), without advancing the normal-save
    # watermark before the put succeeds.
    scheduler = _make_bare_scheduler(hash_block_size=4, enable_partial_hash_hits=True)
    out = _add_pending_partial_tail_request(
        scheduler,
        num_tokens=13,
        block_hashes=[b"h0", b"h1", b"h2"],
        block_ids=([0],),
    )

    meta = scheduler.build_connector_meta(out)

    assert len(meta.requests) == 1
    req_meta = meta.requests[0]
    assert req_meta.req_id == "req-0"
    assert req_meta.can_save is True
    assert req_meta.token_len_chunk == 0
    assert req_meta.boundary_puts == [(1, 7, 12)]
    assert req_meta.num_prompt_tokens == 13
    assert req_meta.block_ids == ([0],)
    store_job_id = req_meta.store_job_id
    assert store_job_id is not None
    assert scheduler._pinned_saves[store_job_id][0] == [7]
    assert scheduler._gpu_block_pool.blocks[0].ref_cnt == 0
    assert scheduler._gpu_block_pool.blocks[7].ref_cnt == 1
    tracker = scheduler._request_trackers["req-0"]
    assert tracker.num_saved_tokens == 0
    assert tracker.has_pending_offload is True


@pytest.mark.parametrize("attention_block_size", [4, 8, 16])
@pytest.mark.parametrize("num_workers", [1, 2])
def test_finished_partial_tail_is_pre_pinned_as_store_job(
    attention_block_size, num_workers
):
    scheduler = _make_bare_scheduler(hash_block_size=4, enable_partial_hash_hits=True)
    scheduler._store_group_ids = (0, 1)
    scheduler.client = SimpleNamespace(discard=lambda *_: None)
    scheduler._num_workers = num_workers
    groups = list(scheduler._store_coord.kv_cache_groups)
    groups[0] = make_kv_cache_group(
        ["attention"],
        AttentionSpec(
            block_size=attention_block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
        ),
    )
    scheduler._store_coord = MooncakeStoreCoordinator(
        groups, 16, 4, enable_partial_hash_hits=True
    )
    prompt_tokens = 45
    attention_ids = list(
        range(1, (prompt_tokens + attention_block_size - 1) // attention_block_size + 1)
    )
    block_ids = (attention_ids, [50])
    request = SimpleNamespace(
        request_id="req-0",
        block_hashes=[bytes([i]) for i in range(prompt_tokens // 4)],
        num_computed_tokens=prompt_tokens,
        num_prompt_tokens=prompt_tokens,
    )
    scheduler._request_trackers["req-0"] = RequestTracker(
        req_id="req-0",
        token_len=prompt_tokens,
        allocated_block_ids=block_ids,
        token_ids=list(range(prompt_tokens)),
        prefill_end_tokens=prompt_tokens,
    )
    pool = scheduler._gpu_block_pool
    owned_ids = attention_ids + [50]
    pool.touch([pool.blocks[i] for i in owned_ids])

    delay_free = scheduler.register_finished_partial_tail(
        request,
        block_ids,
        [(1, 50, 44)],
    )

    # The exact source is pinned immediately, so the request can be freed
    # before the next connector metadata build.
    assert delay_free is False
    checkpoint = 44
    expected = attention_ids[
        32 // attention_block_size : (checkpoint + attention_block_size - 1)
        // attention_block_size
    ]
    pool.free_blocks([pool.blocks[i] for i in owned_ids])
    assert all(
        pool.blocks[i].ref_cnt == (1 if i in expected else 0) for i in attention_ids
    )
    assert pool.blocks[50].ref_cnt == 1

    out = SimpleNamespace(
        finished_req_ids={"req-0"},
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            new_block_ids=[],
            num_computed_tokens=[],
        ),
        num_scheduled_tokens={},
        scheduled_spec_decode_tokens={},
        kv_connector_block_state=_make_connector_block_state(),
    )
    meta = scheduler.build_connector_meta(out)

    assert len(meta.requests) == 1
    req_meta = meta.requests[0]
    assert req_meta.req_id == "req-0"
    assert req_meta.token_len_chunk == 0
    assert req_meta.block_ids == block_ids
    assert req_meta.block_hashes == request.block_hashes
    assert req_meta.boundary_puts == [
        (0, attention_ids[idx], min((idx + 1) * attention_block_size, checkpoint))
        for idx in range(
            32 // attention_block_size,
            (checkpoint + attention_block_size - 1) // attention_block_size,
        )
    ] + [(1, 50, 44)]
    assert req_meta.store_job_id is not None
    assert set(scheduler._pinned_saves[req_meta.store_job_id][0]) == {50, *expected}
    assert all(pool.blocks[i].ref_cnt == 1 for i in expected + [50])
    assert scheduler._finished_partial_tail_metas == {}

    for _ in range(num_workers - 1):
        scheduler.update_connector_output(
            _make_worker_output({req_meta.store_job_id: 1})
        )
        assert all(pool.blocks[i].ref_cnt == 1 for i in expected + [50])
    scheduler.update_connector_output(_make_worker_output({req_meta.store_job_id: 1}))
    assert all(pool.blocks[i].ref_cnt == 0 for i in owned_ids)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "num_lookahead, mamba_tail, expected",
    [
        (0, 72, [BoundaryPut(0, 9, 72)]),
        # One lookahead token leaves the aligned checkpoint at 72.
        (1, 72, [BoundaryPut(0, 9, 72)]),
        (5, 68, [BoundaryPut(0, 9, 68)]),
        (10, 60, [BoundaryPut(0, 7, 56), BoundaryPut(0, 8, 60)]),
    ],
)
@pytest.mark.parametrize("publish", [False, True])
def test_partial_tail_follows_lookahead_checkpoint(
    num_lookahead, mamba_tail, expected, publish
):
    """Partial-tail saves follow the checkpoint's hash-ready boundary."""
    groups = [
        make_kv_cache_group(
            ["attention"],
            AttentionSpec(
                block_size=8, num_kv_heads=1, head_size=1, dtype=torch.float32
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
    ]
    coord = MooncakeStoreCoordinator(
        groups, 16, 4, num_hash_lookahead_tokens=num_lookahead
    )
    req_meta = ReqMeta(
        req_id="req-0",
        token_len_chunk=0,
        block_ids=(list(range(1, 11)), [50, 51, 52, 53, 54]),
        block_hashes=[
            BlockHash(bytes([i])) for i in range(max(0, 73 - num_lookahead) // 4)
        ],
        num_prompt_tokens=73,
        completed_token_len=73,
        boundary_puts=[BoundaryPut(1, 60, mamba_tail)],
        publish_partial_tail=publish,
    )

    assert (
        _partial_tail_non_mamba_puts(
            coord,
            req_meta,
            [8, 16],
        )
        == expected
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "completed, mamba_tails, publish, max_offload_tokens, expected",
    [
        # The chunk ending at the junction (40) hands off its Mamba state. Its
        # attention KV comes from the normal saves, so nothing is added here.
        (40, [40], False, None, []),
        # The prompt-completing save: blocks from the LCM floor 64 up to the
        # prompt checkpoint 72, whether or not the junction hand-off is
        # in the same save.
        (75, [72], True, None, [BoundaryPut(0, 17, 68), BoundaryPut(0, 18, 72)]),
        (75, [40, 72], True, None, [BoundaryPut(0, 17, 68), BoundaryPut(0, 18, 72)]),
        # The offload limit must cover the checkpoint at 72.
        (75, [72], True, 0, []),
        (75, [72], True, 68, []),
        (75, [72], True, 71, []),
        (75, [72], True, 72, [BoundaryPut(0, 17, 68), BoundaryPut(0, 18, 72)]),
    ],
)
def test_shared_prefix_junction_handoff_adds_no_attention_tail(
    completed, mamba_tails, publish, max_offload_tokens, expected
):
    """`--enable-mamba-shared-prefix-checkpoint` also hands off a sub-block
    Mamba state at the shared-prefix junction, below the prompt checkpoint."""
    groups = [
        make_kv_cache_group(
            ["attention"],
            AttentionSpec(
                block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32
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
    ]
    coord = MooncakeStoreCoordinator(groups, 16, 4, enable_partial_hash_hits=True)
    # 75-token prompt: the final reusable checkpoint is at 72.
    req_meta = ReqMeta(
        req_id="req-0",
        token_len_chunk=0,
        block_ids=(list(range(1, 20)), [50, 51, 52, 53, 54]),
        block_hashes=[BlockHash(bytes([i])) for i in range(18)],
        num_prompt_tokens=75,
        completed_token_len=completed,
        boundary_puts=[BoundaryPut(1, 60 + i, n) for i, n in enumerate(mamba_tails)],
        publish_partial_tail=publish,
        max_offload_tokens=max_offload_tokens,
    )

    assert _partial_tail_non_mamba_puts(coord, req_meta, [4, 16]) == expected


@pytest.mark.parametrize(
    ("num_admitted_tokens", "drafter_puts"),
    [
        (0, [BoundaryPut(2, 116, 68), BoundaryPut(2, 117, 72)]),
        (64, [BoundaryPut(2, 116, 68), BoundaryPut(2, 117, 72)]),
        # A drafter hit ending inside block 16 backed it fresh.
        (66, [BoundaryPut(2, 117, 72)]),
        (70, []),
    ],
)
def test_partial_tail_skips_drafter_blocks_a_hit_left_partly_unwritten(
    num_admitted_tokens, drafter_puts
):
    """The prompt tail publishes only the DFlash/DSpark drafter blocks the
    request wrote in full; full attention copies its partial hit block."""
    spec = AttentionSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32)
    groups = [
        make_kv_cache_group(["attention"], spec),
        make_kv_cache_group(
            ["mamba"],
            mamba_layer(
                block_size=16,
                shapes=((1,),),
                dtypes=(torch.float32,),
                enable_prefix_caching=True,
            ),
        ),
        make_kv_cache_group(
            ["drafter"],
            DFlashSlidingWindowManager.layer_config(
                spec, sliding_window=8, num_speculative_tokens=2
            ),
        ),
    ]
    coord = MooncakeStoreCoordinator(groups, 16, 4, enable_partial_hash_hits=True)
    scheduler = object.__new__(MooncakeStoreScheduler)
    scheduler._store_coord = coord
    first_storable_blocks = scheduler._first_storable_blocks(num_admitted_tokens)
    assert first_storable_blocks[:2] == (0, 0)
    # 75-token prompt: the final reusable checkpoint is at 72.
    req_meta = ReqMeta(
        req_id="req-0",
        token_len_chunk=0,
        block_ids=(list(range(1, 20)), [50, 51, 52, 53, 54], list(range(100, 119))),
        block_hashes=[BlockHash(bytes([i])) for i in range(18)],
        num_prompt_tokens=75,
        completed_token_len=75,
        publish_partial_tail=True,
        first_storable_blocks=first_storable_blocks,
    )

    assert (
        _partial_tail_non_mamba_puts(coord, req_meta, [4, 16, 4])
        == [BoundaryPut(0, 17, 68), BoundaryPut(0, 18, 72)] + drafter_puts
    )


@pytest.mark.parametrize(
    ("num_admitted_tokens", "prefill_end_tokens", "published"),
    [
        (64, 75, True),
        (70, 75, True),
        # Resumed past its prompt: the tail block also holds hit tokens.
        (70, 80, False),
        (64, 80, True),
    ],
)
def test_partial_tail_publishes_the_drafter_prompt_tail(
    num_admitted_tokens, prefill_end_tokens, published
):
    """The drafter's prompt tail, keyed at the checkpoint inside its block, is
    published even in the block its hit backed fresh: a request longer than the
    prompt reads only past the hit there. A request resumed past its prompt
    publishes it only from a block it wrote in full."""
    spec = AttentionSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32)
    groups = [
        make_kv_cache_group(["attention"], spec),
        make_kv_cache_group(
            ["mamba"],
            mamba_layer(
                block_size=16,
                shapes=((1,),),
                dtypes=(torch.float32,),
                enable_prefix_caching=True,
            ),
        ),
        make_kv_cache_group(
            ["drafter"],
            DFlashSlidingWindowManager.layer_config(
                AttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
                sliding_window=8,
                num_speculative_tokens=2,
            ),
        ),
    ]
    coord = MooncakeStoreCoordinator(groups, 16, 4, enable_partial_hash_hits=True)
    scheduler = object.__new__(MooncakeStoreScheduler)
    scheduler._store_coord = coord
    req_meta = ReqMeta(
        req_id="req-0",
        token_len_chunk=0,
        block_ids=(list(range(1, 20)), [50, 51, 52, 53, 54], [0, 0, 0, 0, 104]),
        block_hashes=[BlockHash(bytes([i])) for i in range(18)],
        num_prompt_tokens=75,
        completed_token_len=75,
        publish_partial_tail=True,
        prefill_end_tokens=prefill_end_tokens,
        first_storable_blocks=scheduler._first_storable_blocks(num_admitted_tokens),
    )

    puts = _partial_tail_non_mamba_puts(coord, req_meta, [4, 16, 16])
    assert [put for put in puts if put.group_id == 2] == (
        [BoundaryPut(2, 104, 72)] if published else []
    )


def test_decode_boundary_state_offload_dropped_unclaimed():
    # A hand-off past the prefill end can never complete a joint hybrid hit
    # (every other group stops saving there), so it is neither transferred nor
    # claimed — leaving the core free to release the block immediately.
    scheduler = _make_bare_scheduler(hash_block_size=4, enable_partial_hash_hits=True)
    request = SimpleNamespace(
        all_token_ids=list(range(24)),
        block_hashes=[
            b"h0",
            b"h1",
            b"h2",
            b"h3",
            b"h4",
            b"h5",
        ],
        num_output_placeholders=0,
        num_prompt_tokens=12,
    )
    scheduler._unfinished_requests["req-0"] = (request, ([0],))
    scheduler._request_trackers["req-0"] = RequestTracker(
        req_id="req-0",
        token_len=12,
        allocated_block_ids=([0],),
        num_saved_tokens=12,
        token_ids=list(range(12)),
        prefill_end_tokens=12,
    )

    out = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            new_block_ids=[],
            num_computed_tokens=[],
        ),
        num_scheduled_tokens={},
        scheduled_spec_decode_tokens={},
        # Boundary 16 is a decode boundary for a 12-token prefill.
        kv_connector_block_state=_make_connector_block_state(offloads=[(1, 7, 16)]),
    )

    meta = scheduler.build_connector_meta(out)

    assert meta.requests == []
    assert scheduler._pinned_saves == {}
    assert scheduler._gpu_block_pool.blocks[7].ref_cnt == 0
    assert scheduler._request_trackers["req-0"].has_pending_offload is False


def _register_offload_request(scheduler, *, prefill_end_tokens, num_prompt_tokens):
    request = SimpleNamespace(
        all_token_ids=list(range(64)),
        block_hashes=[bytes([i]) for i in range(16)],
        num_output_placeholders=0,
        num_prompt_tokens=num_prompt_tokens,
    )
    scheduler._unfinished_requests["req-0"] = (request, ([0],))
    scheduler._request_trackers["req-0"] = RequestTracker(
        req_id="req-0",
        token_len=prefill_end_tokens,
        allocated_block_ids=([0],),
        num_saved_tokens=prefill_end_tokens,
        token_ids=list(range(prefill_end_tokens)),
        prefill_end_tokens=prefill_end_tokens,
    )


def _make_offload_only_output(entries, block_ids=([0],)):
    return SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            new_block_ids=[],
            num_computed_tokens=[],
        ),
        num_scheduled_tokens={},
        scheduled_spec_decode_tokens={},
        kv_connector_block_state=_make_connector_block_state(
            block_ids=block_ids,
            offloads=entries,
        ),
    )


def test_boundary_state_group_ids_are_remapped_to_store_projection():
    scheduler = _make_bare_scheduler(hash_block_size=800, enable_partial_hash_hits=True)
    scheduler.kv_cache_config = _make_qsa_hybrid_cache_config()
    scheduler._store_group_ids = (0, 2)
    scheduler._store_group_id_by_kv_cache_group_id = {0: 0, 2: 1}
    scheduler._boundary_state_group_ids = frozenset({1})
    _register_offload_request(scheduler, prefill_end_tokens=800, num_prompt_tokens=800)
    meta = MooncakeStoreConnectorMetadata(set(), set())

    scheduler._handle_boundary_state_offloads({"req-0": [(2, 7, 800)]}, meta)

    assert meta.requests[0].boundary_puts == [(1, 7, 800)]


def test_resumed_prefill_claims_boundaries_past_prompt_length():
    # A resumed request re-prefills its previously generated tokens, so its
    # save window (`prefill_end_tokens`) extends past `num_prompt_tokens`.
    # Boundaries in that range must still be claimed, or the mamba key would be
    # missing for boundaries full attention does store and no joint hit could
    # complete there.
    scheduler = _make_bare_scheduler(hash_block_size=4, enable_partial_hash_hits=True)
    _register_offload_request(scheduler, prefill_end_tokens=37, num_prompt_tokens=13)
    out = _make_offload_only_output([(1, 7, 16), (1, 9, 32), (1, 11, 48)])

    meta = scheduler.build_connector_meta(out)

    # Aligned states at 16 and 32 are inside the resumed prefill; 48 is past it.
    assert meta.requests[0].boundary_puts == [(1, 7, 16), (1, 9, 32)]
    store_job_id = meta.requests[0].store_job_id
    assert store_job_id is not None
    assert scheduler._pinned_saves[store_job_id][0] == [7, 9]


def test_boundary_state_job_pins_exact_blocks_once():
    scheduler = _make_bare_scheduler(hash_block_size=4, enable_partial_hash_hits=True)
    _register_offload_request(scheduler, prefill_end_tokens=64, num_prompt_tokens=64)
    scheduler._request_trackers["req-0"].allocated_block_ids = ([7],)
    out = _make_offload_only_output(
        [(1, 7, 16), (1, 8, 32), (1, 9, 48)], block_ids=([7],)
    )

    meta = scheduler.build_connector_meta(out)

    req_meta = meta.requests[0]

    assert req_meta.boundary_puts == [
        (1, 7, 16),
        (1, 8, 32),
        (1, 9, 48),
    ]
    store_job_id = req_meta.store_job_id
    assert store_job_id is not None
    assert scheduler._pinned_saves[store_job_id][0] == [7, 8, 9]
    assert [scheduler._gpu_block_pool.blocks[i].ref_cnt for i in (7, 8, 9)] == [
        1,
        1,
        1,
    ]

    scheduler.update_connector_output(_make_worker_output({store_job_id: 1}))
    assert [scheduler._gpu_block_pool.blocks[i].ref_cnt for i in (7, 8, 9)] == [
        0,
        0,
        0,
    ]


def test_store_job_pins_current_non_null_non_mamba_blocks():
    scheduler = _make_bare_scheduler(hash_block_size=4, enable_partial_hash_hits=True)
    scheduler._store_group_ids = (0, 1)
    request = SimpleNamespace(
        all_token_ids=list(range(48)),
        block_hashes=[bytes([i]) for i in range(12)],
        num_prompt_tokens=48,
        num_output_placeholders=0,
    )
    scheduler._unfinished_requests["req-0"] = (request, ([7, 2, 0], [21, 0, 22]))
    scheduler._request_trackers["req-0"] = RequestTracker(
        req_id="req-0",
        token_len=44,
        allocated_block_ids=([7, 2, 0], [21, 0, 22]),
        num_saved_tokens=32,
        token_ids=list(range(44)),
        prefill_end_tokens=48,
    )
    stale_block_ids = ([7, 2, 0, 5], [21, 0, 22, 23])
    current_block_ids = ([7, 2, 0, 6], [24, 0, 25, 26])
    out = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["req-0"],
            new_block_ids=[([5], [23])],
            num_computed_tokens=[44],
        ),
        num_scheduled_tokens={"req-0": 4},
        scheduled_spec_decode_tokens={},
        kv_connector_block_state=_make_connector_block_state(
            block_ids=current_block_ids,
            offloads=[(1, 8, 16)],
        ),
    )
    pool = scheduler._gpu_block_pool

    meta = scheduler.build_connector_meta(out)

    assert scheduler._request_trackers["req-0"].allocated_block_ids == stale_block_ids
    req_meta = meta.requests[0]
    assert req_meta.block_ids == current_block_ids
    store_job_id = req_meta.store_job_id
    assert store_job_id is not None
    assert scheduler._pinned_saves[store_job_id][0] == [8, 7, 2, 6]
    assert pool.blocks[0].ref_cnt == 0
    assert pool.blocks[5].ref_cnt == 0
    assert [pool.blocks[i].ref_cnt for i in (21, 22, 23, 24, 25, 26)] == [
        0,
        0,
        0,
        0,
        0,
        0,
    ]
    assert [pool.blocks[i].ref_cnt for i in (8, 7, 2, 6)] == [1, 1, 1, 1]

    scheduler.update_connector_output(_make_worker_output({store_job_id: 1}))

    assert [pool.blocks[i].ref_cnt for i in (8, 7, 2, 6)] == [0, 0, 0, 0]


def test_boundary_state_release_is_per_store_job():
    scheduler = _make_bare_scheduler(hash_block_size=4, enable_partial_hash_hits=True)
    _register_offload_request(scheduler, prefill_end_tokens=64, num_prompt_tokens=64)
    first = scheduler.build_connector_meta(_make_offload_only_output([(1, 7, 16)]))
    second = scheduler.build_connector_meta(_make_offload_only_output([(1, 8, 32)]))
    first_job_id = first.requests[0].store_job_id
    assert first_job_id is not None
    second_job_id = second.requests[0].store_job_id
    assert second_job_id is not None

    scheduler.update_connector_output(_make_worker_output({first_job_id: 1}))

    assert scheduler._gpu_block_pool.blocks[7].ref_cnt == 0
    assert scheduler._gpu_block_pool.blocks[8].ref_cnt == 1
    assert first_job_id not in scheduler._pinned_saves
    assert second_job_id in scheduler._pinned_saves


def test_preemption_and_request_id_reuse_do_not_release_inflight_job():
    scheduler = _make_bare_scheduler(hash_block_size=4, enable_partial_hash_hits=True)
    _register_offload_request(scheduler, prefill_end_tokens=64, num_prompt_tokens=64)
    first = scheduler.build_connector_meta(_make_offload_only_output([(1, 7, 16)]))
    first_job_id = first.requests[0].store_job_id
    assert first_job_id is not None

    _preempt(scheduler)
    assert scheduler._gpu_block_pool.blocks[7].ref_cnt == 1
    assert first_job_id in scheduler._pinned_saves

    _register_offload_request(scheduler, prefill_end_tokens=64, num_prompt_tokens=64)
    second = scheduler.build_connector_meta(_make_offload_only_output([(1, 8, 32)]))
    second_job_id = second.requests[0].store_job_id
    assert second_job_id is not None
    assert second.requests[0].boundary_puts == [(1, 8, 32)]

    scheduler.update_connector_output(_make_worker_output({first_job_id: 1}))
    assert scheduler._gpu_block_pool.blocks[7].ref_cnt == 0
    assert scheduler._gpu_block_pool.blocks[8].ref_cnt == 1
    assert second_job_id in scheduler._pinned_saves


def test_boundary_state_never_claimed_without_a_send_thread():
    # A kv_consumer has no store job that can acknowledge the block reference.
    scheduler = _make_bare_scheduler(hash_block_size=4, enable_partial_hash_hits=True)
    scheduler.kv_role = "kv_consumer"
    _register_offload_request(scheduler, prefill_end_tokens=64, num_prompt_tokens=64)
    out = _make_offload_only_output([(1, 7, 16)])

    assert scheduler.build_connector_meta(out).requests == []
    assert scheduler._pinned_saves == {}
    assert scheduler._gpu_block_pool.blocks[7].ref_cnt == 0


def test_decode_consumer_claims_only_decode_boundary_state():
    scheduler = _make_bare_scheduler(
        hash_block_size=4,
        enable_partial_hash_hits=True,
        kv_role="kv_consumer",
        save_decode_cache=True,
    )
    _register_offload_request(scheduler, prefill_end_tokens=12, num_prompt_tokens=12)
    out = _make_offload_only_output([(1, 7, 8), (1, 9, 16)])

    meta = scheduler.build_connector_meta(out)

    assert meta.requests[0].boundary_puts == [(1, 9, 16)]
    store_job_id = meta.requests[0].store_job_id
    assert store_job_id is not None
    assert scheduler._pinned_saves[store_job_id][0] == [9]


def test_resumed_partial_tail_uses_exact_boundary():
    scheduler = _make_bare_scheduler(hash_block_size=4, enable_partial_hash_hits=True)
    # Resumption replays prompt + previously generated tokens.
    out = _add_pending_partial_tail_request(
        scheduler,
        num_tokens=20,
        block_hashes=[
            b"h0",
            b"h1",
            b"h2",
            b"h3",
            b"h4",
        ],
        block_ids=([0, 1],),
    )

    meta = scheduler.build_connector_meta(out)

    assert len(meta.requests) == 1
    assert meta.requests[0].boundary_puts == [(1, 7, 12)]
    assert meta.requests[0].num_prompt_tokens == 13
    assert meta.requests[0].prefill_end_tokens == 20
    tracker = scheduler._request_trackers["req-0"]
    assert tracker.num_saved_tokens == 0
    assert tracker.has_pending_offload is True


def test_resumed_partial_tail_attached_to_save_keeps_exact_boundary():
    scheduler = _make_bare_scheduler(hash_block_size=4, enable_partial_hash_hits=True)
    scheduler._boundary_state_group_ids = frozenset({0})
    scheduler._store_coord = MooncakeStoreCoordinator(
        [scheduler._store_coord.kv_cache_groups[1]],
        16,
        4,
        enable_partial_hash_hits=True,
    )
    request = SimpleNamespace(
        all_token_ids=list(range(48)),
        block_hashes=[bytes([i]) for i in range(12)],
        num_output_placeholders=0,
        num_prompt_tokens=37,
    )
    scheduler._unfinished_requests["req-0"] = (request, ([0, 1],))
    scheduler._request_trackers["req-0"] = RequestTracker(
        req_id="req-0",
        token_len=44,
        allocated_block_ids=([0, 1],),
        num_saved_tokens=32,
        token_ids=list(range(44)),
        prefill_end_tokens=48,
    )
    out = _make_scheduler_output(scheduled_spec_tokens=None)
    out.kv_connector_block_state.boundary_state_offloads = {"req-0": [(0, 7, 36)]}

    meta = scheduler.build_connector_meta(out)

    assert len(meta.requests) == 1
    assert meta.requests[0].can_save is True
    assert meta.requests[0].boundary_puts == [(0, 7, 36)]
    assert meta.requests[0].num_prompt_tokens == 37
    assert meta.requests[0].prefill_end_tokens == 48
    # Ordinary saving still covers the full resumed prefill range.
    tracker = scheduler._request_trackers["req-0"]
    assert tracker.num_saved_tokens == 48
    assert tracker.has_pending_offload is True


def test_partial_tail_cow_block_is_referenced_for_the_job():
    # The CoW block a partial-tail offload reads is deliberately kept out of the
    # request block table, so it is absent from ReqMeta.block_ids. The worker
    # DMAs out of it just as asynchronously, so it needs its own reference.
    scheduler = _make_bare_scheduler(hash_block_size=4, enable_partial_hash_hits=True)
    out = _add_pending_partial_tail_request(
        scheduler,
        num_tokens=13,
        block_hashes=[b"h0", b"h1", b"h2"],
        block_ids=([0],),
    )
    pool = scheduler._gpu_block_pool

    meta = scheduler.build_connector_meta(out)

    store_job_id = meta.requests[0].store_job_id
    assert store_job_id is not None
    # It leads the list, as in `pop_blocks_for_free`, so that the reversed free
    # puts it last in eviction priority.
    assert scheduler._pinned_saves[store_job_id][0] == [7]
    assert pool.blocks[0].ref_cnt == 0
    assert pool.blocks[7].ref_cnt == 1

    scheduler.update_connector_output(_make_worker_output({store_job_id: 1}))
    assert pool.blocks[7].ref_cnt == 0


def test_store_job_blocks_are_released_once_every_rank_reports():
    # Every rank DMAs the job's blocks on its own, so the reference can only be
    # dropped once the last of them reports. Until then the engine has to keep
    # stepping: a completion only reaches the scheduler as worker metadata
    # attached to a step, and a finishing request no longer defers its own free.
    scheduler = _make_bare_scheduler()
    scheduler._num_workers = 2
    _add_unfinished_request(
        scheduler,
        token_ids=list(range(48)),
        block_hashes=[b"h0", b"h1", b"h2"],
        prefill_end_tokens=48,
    )
    pool = scheduler._gpu_block_pool
    assert scheduler.has_pending_push_work() is False

    meta = scheduler.build_connector_meta(
        _make_scheduler_output(scheduled_spec_tokens=None)
    )
    store_job_id = meta.requests[0].store_job_id
    assert store_job_id is not None
    assert pool.blocks[2].ref_cnt == 1
    assert scheduler.has_pending_push_work() is True

    scheduler.update_connector_output(_make_worker_output({store_job_id: 1}))
    assert pool.blocks[2].ref_cnt == 1
    assert scheduler.has_pending_push_work() is True

    scheduler.update_connector_output(_make_worker_output({store_job_id: 1}))
    assert pool.blocks[2].ref_cnt == 0
    assert scheduler.has_pending_push_work() is False


def test_worker_metadata_aggregates_completions_across_ranks():
    # The engine merges each rank's metadata before the scheduler sees it, so a
    # job that every rank finished in one step arrives as a single count.
    merged = MooncakeStoreWorkerMetadata(completed_saves={1: 1}).aggregate(
        MooncakeStoreWorkerMetadata(completed_saves={1: 1, 2: 1})
    )
    assert merged.completed_saves == {1: 2, 2: 1}


@pytest.fixture
def store_scheduler() -> MooncakeStoreScheduler:
    config = VllmConfig(
        device_config=DeviceConfig("cpu"),
        cache_config=CacheConfig(block_size=16, prefix_match_unit=4),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MooncakeStoreConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"save_decode_cache": True},
        ),
    )
    cache = _make_mamba_hybrid_kv_cache_config()
    cache.cache_hit_alignment_tokens = 4
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
        "scheduler.LookupKeyClient",
        return_value=_StubLookupClient(hit_tokens=16),
    ):
        scheduler = MooncakeStoreScheduler(config, cache)
    scheduler.bind_kv_cache_manager(
        _pool_kv_manager(
            BlockPool(num_gpu_blocks=64, enable_caching=True, hash_block_size=4)
        )
    )
    return scheduler


def _pool_kv_manager(pool: BlockPool) -> Any:
    return SimpleNamespace(
        touch_block_ids=lambda ids: pool.touch([pool.blocks[bid] for bid in ids]),
        free_block_ids=lambda ids: pool.free_blocks(pool.blocks[bid] for bid in ids),
    )


def _make_offload_policy_request(
    max_offload_tokens: int | None, num_tokens: int = 30
) -> Request:
    init_none_hash(sha256)
    return Request(
        request_id="req-0",
        prompt_token_ids=list(range(num_tokens)),
        sampling_params=SamplingParams(
            max_tokens=32,
            extra_args={
                "kv_transfer_params": {"max_offload_tokens": max_offload_tokens}
            },
        ),
        pooling_params=None,
        block_hasher=get_request_block_hasher(4, sha256),
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("max_offload_tokens", "expect_stores"), [(None, True), (0, False), (False, True)]
)
def test_zero_offload_policy_suppresses_prefill_decode_and_finish_stores(
    store_scheduler: MooncakeStoreScheduler,
    max_offload_tokens: int | None,
    expect_stores: bool,
) -> None:
    scheduler = store_scheduler
    request = _make_offload_policy_request(max_offload_tokens)
    block_ids = ([1, 2, 6], [0, 3, 4])
    scheduler.update_state_after_alloc(request, KVCacheBlocks(()), 0)
    output = SchedulerOutput.make_empty()
    output.scheduled_new_reqs = [
        NewRequestData.from_request(request, block_ids, list(range(30)))
    ]
    output.num_scheduled_tokens = {request.request_id: 30}
    output.kv_connector_block_state = _make_connector_block_state(
        block_ids, [(1, 5, 28)]
    )
    prefill = scheduler.build_connector_meta(output)

    request.num_computed_tokens = 30
    request.append_output_token_ids(list(range(18)))
    output = SchedulerOutput.make_empty()
    output.scheduled_cached_reqs.req_ids = [request.request_id]
    output.scheduled_cached_reqs.new_block_ids = [()]
    output.scheduled_cached_reqs.num_computed_tokens = [30]
    output.num_scheduled_tokens = {request.request_id: 18}
    output.kv_connector_block_state = _make_connector_block_state(
        block_ids, [(1, 4, 48)]
    )
    decode = scheduler.build_connector_meta(output)
    request.num_computed_tokens = 48
    scheduler.register_finished_partial_tail(request, block_ids, [(1, 5, 28)])

    if not expect_stores:
        assert prefill.requests == []
        assert decode.requests == []
        assert scheduler._pinned_saves == {}
        assert scheduler._finished_partial_tail_metas == {}
        assert not scheduler.has_pending_push_work()
    else:
        assert any(meta.can_save for meta in prefill.requests)
        assert any(meta.can_save for meta in decode.requests)
        assert scheduler._finished_partial_tail_metas

    output = SchedulerOutput.make_empty()
    output.finished_req_ids = {request.request_id}
    scheduler.build_connector_meta(output)
    # Reusing the request ID must not inherit the previous write policy.
    request = _make_offload_policy_request(None)
    scheduler.update_state_after_alloc(request, KVCacheBlocks(()), 0)
    output = SchedulerOutput.make_empty()
    output.scheduled_new_reqs = [
        NewRequestData.from_request(request, block_ids, list(range(30)))
    ]
    output.num_scheduled_tokens = {request.request_id: 30}
    output.kv_connector_block_state = _make_connector_block_state(block_ids)
    assert any(
        meta.can_save for meta in scheduler.build_connector_meta(output).requests
    )


@pytest.mark.cpu_test
def test_zero_offload_policy_preserves_loads(
    store_scheduler: MooncakeStoreScheduler,
) -> None:
    scheduler = store_scheduler
    request = _make_offload_policy_request(0)
    matched, asynchronous = scheduler.get_num_new_matched_tokens(request, 0)
    assert (matched, asynchronous) == (16, True)
    blocks = KVCacheBlocks(([KVCacheBlock(1)], [KVCacheBlock(2)]))
    scheduler.update_state_after_alloc(request, blocks, 16)
    output = SchedulerOutput.make_empty()
    output.scheduled_new_reqs = [
        NewRequestData.from_request(request, ([1, 3], [2, 4]), list(range(30)))
    ]
    output.num_scheduled_tokens = {request.request_id: 14}
    meta = scheduler.build_connector_meta(output)
    [load] = meta.requests
    assert not load.can_save
    assert load.load_spec is not None and load.load_spec.can_load
    assert load.load_spec.kvpool_cached_tokens == 16
    assert scheduler._pinned_saves == {}


@pytest.mark.cpu_test
@pytest.mark.parametrize("max_offload_tokens", [0, 15, 16, 100, 131, 132, None])
def test_request_offload_limit_bounds_regular_and_checkpoint_stores(
    store_scheduler: MooncakeStoreScheduler, max_offload_tokens: int | None
) -> None:
    scheduler = store_scheduler
    request = _make_offload_policy_request(max_offload_tokens, num_tokens=134)
    block_ids = (list(range(1, 10)), [0] * 8 + [20])
    scheduler.update_state_after_alloc(request, KVCacheBlocks(()), 0)
    output = SchedulerOutput.make_empty()
    output.scheduled_new_reqs = [
        NewRequestData.from_request(request, block_ids, list(range(134)))
    ]
    output.num_scheduled_tokens = {request.request_id: 134}
    output.kv_connector_block_state = _make_connector_block_state(
        block_ids, [(1, 30, 96), (1, 31, 112), (1, 32, 132)]
    )
    meta = scheduler.build_connector_meta(output)
    limit = 134 if max_offload_tokens is None else max_offload_tokens
    expected_regular_tokens = min(limit, 134) // 16 * 16
    assert (
        max((item.token_len_chunk for item in meta.requests), default=0)
        == expected_regular_tokens
    )
    assert {
        put.num_tokens
        for item in meta.requests
        for put in item.boundary_puts or []
        if put.group_id == 1
    } == {boundary for boundary in (96, 112, 132) if boundary <= limit}
    assert all(
        put.num_tokens <= limit
        for item in meta.requests
        for put in item.boundary_puts or []
    )

    request.num_computed_tokens = 134
    scheduler.register_finished_partial_tail(request, block_ids, [(1, 32, 132)])
    assert bool(scheduler._finished_partial_tail_metas) == (limit >= 132)

    request.append_output_token_ids(list(range(26)))
    output = SchedulerOutput.make_empty()
    output.scheduled_cached_reqs.req_ids = [request.request_id]
    output.scheduled_cached_reqs.new_block_ids = [()]
    output.scheduled_cached_reqs.num_computed_tokens = [134]
    output.num_scheduled_tokens = {request.request_id: 26}
    output.kv_connector_block_state = _make_connector_block_state(
        block_ids, [(1, 33, 160)]
    )
    decode = scheduler.build_connector_meta(output)
    if max_offload_tokens is not None:
        assert all(item.token_len_chunk <= limit for item in decode.requests)
        assert all(
            put.num_tokens <= limit
            for item in decode.requests
            for put in item.boundary_puts or []
        )
    else:
        assert any(item.token_len_chunk == 160 for item in decode.requests)


def _scheduled_save_case() -> tuple[
    MooncakeStoreScheduler,
    BlockPool,
    list[KVCacheBlock],
    MooncakeStoreConnectorMetadata,
]:
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        cache_config=CacheConfig(block_size=16),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2, distributed_executor_backend="mp"
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MooncakeStoreConnector",
            kv_role="kv_both",
        ),
    )
    kv_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["layer"],
                AttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            )
        ],
    )
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.scheduler.LookupKeyClient"
    ):
        scheduler = MooncakeStoreScheduler(config, kv_config)
    pool = BlockPool(num_gpu_blocks=64, enable_caching=True, hash_block_size=16)
    scheduler.bind_kv_cache_manager(_pool_kv_manager(pool))
    tokens = list(range(32))
    request = Request(
        "admission",
        tokens,
        SamplingParams(max_tokens=1),
        None,
        block_hashes=[BlockHash(b"a0"), BlockHash(b"a1")],
    )
    blocks = pool.get_new_blocks(2)
    ids = ([b.block_id for b in blocks],)
    scheduler.update_state_after_alloc(request, KVCacheBlocks((blocks,)), 0)
    output = SchedulerOutput.make_empty()
    output.scheduled_new_reqs = [NewRequestData.from_request(request, ids, tokens)]
    output.num_scheduled_tokens = {request.request_id: 32}
    output.total_num_scheduled_tokens = 32
    output.kv_connector_block_state = KVConnectorBlockState(
        req_ids={request.request_id},
        resolve_block_ids=lambda _: ids,
        boundary_state_offloads={},
    )
    return scheduler, pool, blocks, scheduler.build_connector_meta(output)


def test_failed_save_releases_hbm_only_after_every_worker_finishes():
    scheduler, pool, blocks, meta = _scheduled_save_case()
    request = meta.requests[0]
    pool.free_blocks(blocks)
    assert [block.ref_cnt for block in blocks] == [1, 1]
    for rank in range(2):
        store = MagicMock()
        store.batch_is_exist.return_value = [0, 0]
        store.batch_put_from_multi_buffers.return_value = [-900, -900]
        sender = _make_store_sending_thread(
            store,
            coord=scheduler._store_coord,
            tp_rank=rank,
        )
        _run_store_req(sender, request)
        scheduler.update_connector_output(
            KVConnectorOutput(
                kv_connector_worker_meta=MooncakeStoreWorkerMetadata(
                    completed_saves=sender.take_completed_saves(),
                ),
            )
        )
        assert sender.request_queue.unfinished_tasks == 0
        assert [block.ref_cnt for block in blocks] == [1 - rank, 1 - rank]
        assert store.batch_put_from_multi_buffers.call_count == 1
        assert sender._saved_offset.get(request.req_id, 0) == 0
    assert not scheduler.has_pending_push_work()


def _make_first_decode_step_output(
    *, prompt_len: int, num_drafts: int
) -> tuple[SimpleNamespace, SimpleNamespace]:
    """A P/D decode request whose whole prompt was loaded, scheduled for the
    first time.

    The step recomputes the last prompt token and is padded with spec-decode
    draft slots, so num_computed_tokens + num_scheduled_tokens runs past the
    request's real tokens. Drafts are not tokens yet and have no block hashes.
    """
    request = SimpleNamespace(
        req_id="req-0",
        num_computed_tokens=prompt_len - 1,
        prompt_token_ids=list(range(prompt_len)),
        num_prompt_tokens=prompt_len,
        prefill_token_ids=list(range(prompt_len)),
        block_ids=([0, 1, 2, 3],),
        block_hashes=[b"h%d" % i for i in range(prompt_len // 16)],
        all_token_ids=list(range(prompt_len)),
        num_tokens=prompt_len,
        num_output_placeholders=0,
        kv_transfer_params=None,
    )
    output = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[request],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[], new_block_ids=[], num_computed_tokens=[]
        ),
        num_scheduled_tokens={"req-0": 1 + num_drafts},
        scheduled_spec_decode_tokens={"req-0": list(range(100, 100 + num_drafts))},
        kv_connector_block_state=_make_connector_block_state(block_ids=([0, 1, 2, 3],)),
    )
    return request, output


@pytest.mark.parametrize("prompt_len", [44, 45, 46, 47, 48])
def test_new_request_save_does_not_count_scheduled_drafts(prompt_len):
    num_drafts = 3
    scheduler = _make_bare_scheduler(kv_role="kv_both", save_decode_cache=True)
    scheduler.enable_kv_events = True
    request, output = _make_first_decode_step_output(
        prompt_len=prompt_len, num_drafts=num_drafts
    )
    scheduler._unfinished_requests["req-0"] = (request, request.block_ids)

    meta = scheduler.build_connector_meta(output)

    tracker = scheduler._request_trackers["req-0"]
    assert tracker.token_len == prompt_len
    for req_meta in meta.requests:
        assert req_meta.token_len_chunk // 16 <= len(request.block_hashes)

    # The step accepts every draft plus a bonus token. The next step's save must
    # carry the token ids of the positions it saves; counting the drafts in
    # the first step's token_len would skip them when slicing all_token_ids.
    num_tokens = prompt_len + num_drafts + 1
    request.all_token_ids = list(range(num_tokens))
    request.num_tokens = num_tokens
    request.block_hashes = [b"h%d" % i for i in range(num_tokens // 16)]
    output = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["req-0"], new_block_ids=[()], num_computed_tokens=[num_tokens - 1]
        ),
        num_scheduled_tokens={"req-0": 1 + num_drafts},
        scheduled_spec_decode_tokens={"req-0": list(range(100, 100 + num_drafts))},
        kv_connector_block_state=_make_connector_block_state(block_ids=([0, 1, 2, 3],)),
    )

    meta = scheduler.build_connector_meta(output)

    assert tracker.token_ids == list(range(num_tokens))
    # Prompts 44..47 reach 48..51 tokens and complete block [32, 48) in this
    # step, so the step must save it; a 48-token prompt saved all its blocks in
    # the first step and completes none here.
    saves = [req_meta for req_meta in meta.requests if req_meta.can_save]
    expected_save = (prompt_len // 16 * 16, num_tokens // 16 * 16)
    if expected_save[0] < expected_save[1]:
        assert [(m.token_ids_start, m.token_len_chunk) for m in saves] == [
            expected_save
        ]
    else:
        assert saves == []
    for req_meta in saves:
        assert req_meta.token_ids == list(
            range(req_meta.token_ids_start, req_meta.token_len_chunk)
        )


def _load_tails_then_hand_off(
    scheduler: MooncakeStoreScheduler,
    tail_key_boundaries: tuple[TailKeyBoundary, ...],
    offloads: list[tuple[int, int, int]],
    older_tail_boundaries: tuple[TailKeyBoundary, ...] = (),
) -> ReqMeta:
    """Load a 45-token prompt's hit with ``tail_key_boundaries``, then hand off
    ``offloads`` once the prompt is computed. Returns the hand-off store job."""
    _make_pending_load_unfinished_request(
        scheduler,
        num_tokens=45,
        block_hashes=[bytes([i]) for i in range(11)],
        block_ids=([5, 6, 7],),
    )
    scheduler.load_specs["req-0"] = LoadSpec(
        vllm_cached_tokens=0,
        kvpool_cached_tokens=24,
        can_load=True,
        tail_key_boundaries=tail_key_boundaries,
        older_tail_boundaries=older_tail_boundaries,
    )
    load_meta = scheduler.build_connector_meta(_make_pending_load_scheduler_output())
    assert load_meta.requests[0].load_spec is not None

    _register_offload_request(scheduler, prefill_end_tokens=45, num_prompt_tokens=45)
    meta = scheduler.build_connector_meta(
        _make_offload_only_output(offloads, block_ids=([5, 6, 7],))
    )
    assert len(meta.requests) == 1
    return meta.requests[0]


def test_superseding_tail_job_removes_the_consumed_tails():
    scheduler = _make_bare_scheduler(
        hash_block_size=4, enable_partial_hash_hits=True, drop_consumed_tails=True
    )
    consumed = (TailKeyBoundary(0, 24), TailKeyBoundary(1, 24))

    req_meta = _load_tails_then_hand_off(scheduler, consumed, [(1, 9, 44)])

    # The prompt checkpoint at 44 publishes the attention tail with the state.
    assert req_meta.boundary_puts == [(0, 7, 44), (1, 9, 44)]
    assert req_meta.remove_tail_keys == [(0, 24), (1, 24)]

    # The consumed tails are handed to exactly one job.
    meta = scheduler.build_connector_meta(
        _make_offload_only_output([(1, 9, 44)], block_ids=([5, 6, 7],))
    )
    assert meta.requests[0].remove_tail_keys is None


def test_keep_loaded_tail_removes_only_older_tails():
    scheduler = _make_bare_scheduler(
        hash_block_size=4,
        enable_partial_hash_hits=True,
        drop_consumed_tails=True,
        keep_loaded_tail=True,
    )
    loaded = (TailKeyBoundary(0, 24), TailKeyBoundary(1, 24))
    older = (TailKeyBoundary(0, 12), TailKeyBoundary(1, 12), TailKeyBoundary(1, 20))

    req_meta = _load_tails_then_hand_off(
        scheduler, loaded, [(1, 9, 44)], older_tail_boundaries=older
    )

    # The tail this request loaded stays for a prompt that branches back to it.
    assert req_meta.boundary_puts == [(0, 7, 44), (1, 9, 44)]
    assert req_meta.remove_tail_keys == [(0, 12), (1, 12), (1, 20)]


@pytest.mark.parametrize(
    "drop_consumed_tails, consumed",
    [
        # Disabled by default.
        (False, (TailKeyBoundary(0, 24), TailKeyBoundary(1, 24))),
        # LCM-aligned keys are full pages that longer prefixes share.
        (True, (TailKeyBoundary(0, 32), TailKeyBoundary(1, 32))),
        # A repeat of the same prompt loaded the checkpoint it stores again.
        (True, (TailKeyBoundary(0, 44), TailKeyBoundary(1, 44))),
    ],
)
def test_consumed_tails_are_kept_unless_superseded(drop_consumed_tails, consumed):
    scheduler = _make_bare_scheduler(
        hash_block_size=4,
        enable_partial_hash_hits=True,
        drop_consumed_tails=drop_consumed_tails,
    )

    req_meta = _load_tails_then_hand_off(scheduler, consumed, [(1, 9, 44)])

    assert req_meta.boundary_puts == [(0, 7, 44), (1, 9, 44)]
    assert req_meta.remove_tail_keys is None


def test_mamba_only_handoff_defers_removal_to_the_attention_tail():
    """A shared-prefix junction hands off only a Mamba state, which does not
    supersede the loaded tail; the later prompt-tail job does."""
    scheduler = _make_bare_scheduler(
        hash_block_size=4, enable_partial_hash_hits=True, drop_consumed_tails=True
    )
    consumed = (TailKeyBoundary(0, 24), TailKeyBoundary(1, 24))

    junction = _load_tails_then_hand_off(scheduler, consumed, [(1, 9, 40)])
    assert junction.boundary_puts == [(1, 9, 40)]
    assert junction.remove_tail_keys is None

    meta = scheduler.build_connector_meta(
        _make_offload_only_output([(1, 11, 44)], block_ids=([5, 6, 7],))
    )
    assert meta.requests[0].boundary_puts == [(0, 7, 44), (1, 11, 44)]
    assert meta.requests[0].remove_tail_keys == [(0, 24), (1, 24)]


def test_finish_time_tail_removes_the_consumed_tails():
    """The finish-time tail job is emitted after the request's bookkeeping is
    dropped, so the removal is attached when the job is registered."""
    scheduler = _make_bare_scheduler(
        hash_block_size=4, enable_partial_hash_hits=True, drop_consumed_tails=True
    )
    scheduler._store_group_ids = (0, 1)
    _make_pending_load_unfinished_request(
        scheduler,
        num_tokens=45,
        block_hashes=[bytes([i]) for i in range(11)],
        block_ids=([1, 2, 3], [50]),
    )
    scheduler.load_specs["req-0"] = LoadSpec(
        vllm_cached_tokens=0,
        kvpool_cached_tokens=24,
        can_load=True,
        tail_key_boundaries=(TailKeyBoundary(0, 24), TailKeyBoundary(1, 24)),
    )
    scheduler.build_connector_meta(_make_pending_load_scheduler_output())
    request = SimpleNamespace(
        request_id="req-0",
        block_hashes=[bytes([i]) for i in range(11)],
        num_computed_tokens=45,
        num_prompt_tokens=45,
    )
    scheduler._request_trackers["req-0"] = RequestTracker(
        req_id="req-0",
        token_len=45,
        allocated_block_ids=([1, 2, 3], [50]),
        prefill_end_tokens=45,
    )

    scheduler.register_finished_partial_tail(request, ([1, 2, 3], [50]), [(1, 50, 44)])
    out = _make_pending_load_scheduler_output()
    out.finished_req_ids = {"req-0"}
    meta = scheduler.build_connector_meta(out)

    assert len(meta.requests) == 1
    assert meta.requests[0].boundary_puts == [(0, 3, 44), (1, 50, 44)]
    assert meta.requests[0].remove_tail_keys == [(0, 24), (1, 24)]


def _load_fence_scheduler(load_start=None) -> _TestMooncakeStoreScheduler:
    scheduler = _make_bare_scheduler()
    scheduler._starts_loads_early = True
    scheduler._load_start = load_start
    return scheduler


def _load_meta(*vllm_cached_tokens: int) -> MooncakeStoreConnectorMetadata:
    """A step's metadata with one store load per local hit length."""
    meta = MooncakeStoreConnectorMetadata(set(), set())
    for i, cached in enumerate(vllm_cached_tokens):
        meta.add_request(
            ReqMeta(
                req_id=f"req-{i}",
                token_len_chunk=0,
                block_ids=([i],),
                block_hashes=[],
                load_spec=LoadSpec(
                    vllm_cached_tokens=cached,
                    kvpool_cached_tokens=cached + 16,
                    can_load=True,
                ),
                load_seq=i,
            )
        )
    return meta


def _step(step_seq: int | None, oldest_unprocessed_step_seq: int | None):
    return SimpleNamespace(
        step_seq=step_seq, oldest_unprocessed_step_seq=oldest_unprocessed_step_seq
    )


def _fences(meta: MooncakeStoreConnectorMetadata) -> list[int | None]:
    return [req_meta.fence_step_seq for req_meta in meta.requests]


def test_load_fence_tags_step_and_sends_loads():
    """start_loads_early: each step carries its sequence number, each load its
    fence step, and with pipeline parallelism the loads go out as the step is
    built."""
    publisher = MagicMock()
    scheduler = _load_fence_scheduler(publisher)

    meta = _load_meta(0, 32)
    scheduler._set_load_fence(meta, _step(4, 2))
    assert meta.step_seq == 4
    assert _fences(meta) == [2, 2]
    publisher.publish.assert_called_once_with(2, meta.requests)

    # A step without tokens issuing loads while step 4 is in flight.
    publisher.reset_mock()
    meta = _load_meta(16)
    scheduler._set_load_fence(meta, _step(None, 4))
    assert meta.step_seq is None
    assert _fences(meta) == [4]
    publisher.publish.assert_called_once_with(4, meta.requests)


def test_load_fence_sends_nothing_for_steps_yet_to_be_built():
    """With nothing in flight a step without tokens waits for the next step
    that has some, which the workers have not recorded yet: its loads are
    started from its metadata."""
    publisher = MagicMock()
    scheduler = _load_fence_scheduler(publisher)
    scheduler._set_load_fence(_load_meta(), _step(3, 3))
    publisher.publish.assert_not_called()  # no loads

    meta = _load_meta(0)
    scheduler._set_load_fence(meta, _step(None, 4))
    assert _fences(meta) == [4]
    publisher.publish.assert_not_called()


def test_load_fence_keeps_own_fence_for_partial_local_hits():
    """A load into the tail block of a partial local hit also waits for that
    block's copy in its own step."""
    publisher = MagicMock()
    scheduler = _load_fence_scheduler(publisher)
    meta = _load_meta(0, 8)
    scheduler._set_load_fence(meta, _step(5, 3))
    assert _fences(meta) == [3, None]
    publisher.publish.assert_called_once_with(3, meta.requests[:1])


def test_load_fence_sends_only_loads_with_sequence_numbers():
    publisher = MagicMock()
    scheduler = _load_fence_scheduler(publisher)
    meta = _load_meta(0, 16)
    meta.requests[1].load_seq = None
    scheduler._set_load_fence(meta, _step(2, 1))
    assert _fences(meta) == [1, 1]
    publisher.publish.assert_called_once_with(1, meta.requests[:1])


def test_load_fence_without_pipeline_parallelism_only_tags():
    scheduler = _load_fence_scheduler()
    meta = _load_meta(0)
    scheduler._set_load_fence(meta, _step(2, 1))
    assert meta.step_seq == 2
    assert _fences(meta) == [1]


def test_load_fence_off_by_default():
    scheduler = _make_bare_scheduler()
    scheduler._unfinished_requests["req-0"] = (
        _make_new_scheduler_output().request,
        ([0, 1],),
    )
    out = _make_new_scheduler_output()
    out.step_seq, out.oldest_unprocessed_step_seq = 3, 2
    meta = scheduler.build_connector_meta(out)
    assert meta.step_seq is None
    assert all(fence is None for fence in _fences(meta))
