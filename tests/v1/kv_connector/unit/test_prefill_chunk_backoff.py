# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for `SchedulerConfig.prefill_chunk_backoff`."""

from unittest.mock import patch

import pytest

from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus

from .utils import (
    assert_scheduler_empty,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
)

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 16
CHUNK_TOKENS = BLOCK_SIZE * 16


def _make_scheduler(num_blocks: int, prefill_chunk_backoff: bool):
    vllm_config = create_vllm_config(
        block_size=BLOCK_SIZE, max_num_batched_tokens=CHUNK_TOKENS
    )
    vllm_config.scheduler_config.prefill_chunk_backoff = prefill_chunk_backoff
    return create_scheduler(
        vllm_config,
        num_blocks=num_blocks,
        kv_cache_config=make_kv_cache_config(
            BLOCK_SIZE,
            swa_enabled=True,
            sw_size=BLOCK_SIZE * 2,
            num_blocks=num_blocks,
        ),
    )


def _step(scheduler, finished_sending: set[str] | None = None) -> dict[str, int]:
    """Run one engine step; a prefill samples a token only on its last chunk."""
    scheduler_output = scheduler.schedule()
    req_ids = list(scheduler_output.num_scheduled_tokens)
    sampled_token_ids = []
    for req_id in req_ids:
        req = scheduler.requests[req_id]
        prefill_done = req.num_computed_tokens >= req.num_tokens
        sampled_token_ids.append([0] if prefill_done else [])
    scheduler.update_from_output(
        scheduler_output,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled_token_ids,
            kv_connector_output=(
                KVConnectorOutput(finished_sending=finished_sending)
                if finished_sending
                else None
            ),
        ),
    )
    return dict(scheduler_output.num_scheduled_tokens)


@pytest.mark.parametrize("prefill_chunk_backoff", [False, True])
def test_prefill_chunk_backoff_when_idle(prefill_chunk_backoff):
    """KV held outside admission reservations (here: a finished P/D producer
    request whose KV the decode side has not pulled yet) leaves too few free
    blocks for the head's full-sequence check at a full chunk. Nothing runs,
    so without the backoff the engine idles until the KV is released; with it
    the head finishes its prefill at smaller chunks, without preemption.
    """
    # Full attention + sliding window (32 tokens). Admitting the 1024-token
    # head needs 64 + 19 blocks with 256 tokens in flight but 64 + 11 with
    # 128; 77 of the 111 usable blocks are free while `held` is held. Tokens
    # in flight are one chunk, or two with async scheduling.
    scheduler = _make_scheduler(112, prefill_chunk_backoff)
    held = create_request(
        request_id=1,
        block_size=BLOCK_SIZE,
        num_tokens=BLOCK_SIZE * 32,
        do_remote_decode=True,
    )
    scheduler.add_request(held)
    while not held.is_finished():
        _step(scheduler)
    head = create_request(
        request_id=2,
        block_size=BLOCK_SIZE,
        num_tokens=BLOCK_SIZE * 64,
        do_remote_decode=True,
    )
    scheduler.add_request(head)

    chunks = [_step(scheduler).get(head.request_id, 0) for _ in range(20)]

    if not prefill_chunk_backoff:
        assert not any(chunks)
        return
    assert head.is_finished()
    assert sum(chunks) == head.num_prompt_tokens
    in_flight_batches = scheduler.vllm_config.max_concurrent_batches
    assert max(chunks) == CHUNK_TOKENS // (2 * in_flight_batches)
    assert head.num_preemptions == 0
    assert scheduler.num_prefill_chunk_backoffs == 1

    # The decode side pulls the KV: the chunk cap goes with the blocks.
    _step(scheduler, finished_sending={held.request_id, head.request_id})
    assert_scheduler_empty(scheduler)
    kv_cache_manager = scheduler.kv_cache_manager
    assert not kv_cache_manager.prefill_chunk_caps
    assert not any(
        manager.admission_cap_overrides
        for manager in kv_cache_manager.coordinator.single_type_managers
    )


@pytest.mark.parametrize("num_blocks", [100, 1000], ids=["tight", "roomy"])
def test_prefill_chunk_backoff_noop_when_not_idle(num_blocks):
    """Steps that schedule something are scheduled exactly as without the
    backoff, including steps where a waiting request does not fit."""
    traces = []
    for prefill_chunk_backoff in (False, True):
        scheduler = _make_scheduler(num_blocks, prefill_chunk_backoff)
        reqs = [
            create_request(
                request_id=i,
                block_size=BLOCK_SIZE,
                num_tokens=num_tokens,
                do_remote_decode=i % 2 == 0,
            )
            for i, num_tokens in enumerate((700, 300, 1000, 200, 500, 64), 1)
        ]
        for req in reqs:
            scheduler.add_request(req)
        trace = []
        finished_sending: set[str] = set()
        for _ in range(60):
            trace.append(_step(scheduler, finished_sending))
            # The decode side pulls each finished request's KV a step later.
            finished_sending = {
                req.request_id
                for req in reqs
                if req.is_finished() and req.request_id in scheduler.requests
            }
        assert all(req.is_finished() for req in reqs)
        assert scheduler.num_prefill_chunk_backoffs == 0
        traces.append(trace)
    assert traces[0] == traces[1]


def test_prefill_chunk_backoff_keeps_blocks_its_prefix_hit_shares():
    """The backoff retries keep the other in-flight prefills' reservations,
    including the blocks the head's own prefix hit stops a parked load from
    recycling."""
    scheduler = _make_scheduler(64, prefill_chunk_backoff=True)
    prefix = BLOCK_SIZE * 2
    warmup = create_request(
        request_id=1,
        block_size=BLOCK_SIZE,
        num_tokens=prefix,
        common_prefix_len=prefix,
        max_tokens=1,
    )
    scheduler.add_request(warmup)
    while not warmup.is_finished():
        _step(scheduler)

    # `parked` loads one block past the shared prefix and waits for it.
    remote_tokens = prefix + BLOCK_SIZE

    def matched(request, num_computed_tokens, *_args, **_kwargs):
        if not (request.kv_transfer_params or {}).get("do_remote_prefill"):
            return (0, False)
        external = remote_tokens - num_computed_tokens
        return (external, True) if external > 0 else (0, False)

    parked = create_request(
        request_id=2,
        block_size=BLOCK_SIZE,
        num_tokens=remote_tokens + BLOCK_SIZE * 16,
        common_prefix_len=prefix,
        do_remote_prefill=True,
        max_tokens=1,
    )
    # Too long for the pool at any chunk size: every backoff attempt fails,
    # and each one shows the reservation it was checked against.
    head = create_request(
        request_id=3,
        block_size=BLOCK_SIZE,
        num_tokens=BLOCK_SIZE * 80,
        common_prefix_len=prefix,
        max_tokens=1,
    )
    with patch.object(
        scheduler.connector, "get_num_new_matched_tokens", side_effect=matched
    ):
        scheduler.add_request(parked)
        scheduler.schedule()
        assert parked.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        parked_reservation = scheduler._parked_reservations[parked]

        scheduler.add_request(head)
        hits, _, _, _ = scheduler._get_local_prefix_cache_hit(head)
        shared = (
            scheduler.kv_cache_manager.coordinator.extra_reservation_for_shared_blocks(
                (parked.request_id,), hits.blocks
            )
        )
        num_shared = shared[parked.request_id]
        assert num_shared >= 1

        reserved: list[int] = []
        real_allocate = scheduler.kv_cache_manager.allocate_slots

        def spy_allocate(*args, **kwargs):
            reserved.append(kwargs.get("reserved_blocks", 0))
            return real_allocate(*args, **kwargs)

        with patch.object(
            scheduler.kv_cache_manager, "allocate_slots", side_effect=spy_allocate
        ):
            scheduler_output = scheduler.schedule()

    assert not scheduler_output.num_scheduled_tokens
    # The plain attempt of a request that is not an async load reserves
    # nothing; the backoff attempts follow it.
    assert reserved[0] == 0
    assert len(reserved) > 1
    assert set(reserved[1:]) == {parked_reservation + num_shared}
    assert scheduler.num_prefill_chunk_backoffs == 0
    assert not scheduler.kv_cache_manager.prefill_chunk_caps
