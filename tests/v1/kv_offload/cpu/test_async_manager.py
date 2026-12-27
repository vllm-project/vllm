# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""When a request's commit holds and releases its chunks, and what a store answers.

Fill the cache so a store can only reuse a released chunk.
"""

from collections.abc import Iterator
from functools import partial

import pytest

from tests.v1.kv_offload.cpu.test_manager_process import (
    can_store,
    complete,
    result_of,
    store,
    wait_until,
)
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import (
    CommittedHits,
    CompletedTransfer,
    LookupResult,
    OffloadingManager,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StoreRetry,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu import async_manager, manager_process
from vllm.v1.kv_offload.cpu.async_manager import AsyncCPUOffloadingManager
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.manager_process import ManagerProcessClient

_KEY = make_offload_key(b"key", 0)
_OTHER_KEY = make_offload_key(b"other", 0)
_CTX = ReqContext("req")


def store_chunks(client: ManagerProcessClient, keys: list[OffloadKey]) -> list[int]:
    ctx = ReqContext("writer")
    positions = list(range(16, 16 * len(keys) + 1, 16))
    client.submit(OffloadingManager.on_new_request, ctx)
    output = result_of(
        client,
        client.submit(
            OffloadingManager.prepare_store,
            keys,
            positions,
            ctx,
            trigger=StoreTrigger.ON_COMPUTE,
        ),
    )
    assert output is not None and output.keys_to_store == keys
    assert isinstance(output.store_spec, CPULoadStoreSpec)
    complete(client, CompletedTransfer(keys, positions, ctx, StoreTrigger.ON_COMPUTE))
    client.submit(OffloadingManager.on_request_finished, ctx)
    return output.store_spec.chunk_ids.tolist()


@pytest.fixture
def client(request) -> Iterator[ManagerProcessClient]:
    num_chunks = getattr(request, "param", 1)
    client = ManagerProcessClient(partial(CPUOffloadingManager, num_chunks))
    try:
        store_chunks(client, [_KEY])
        yield client
    finally:
        client.shutdown()


@pytest.fixture
def manager(client) -> AsyncCPUOffloadingManager:
    return AsyncCPUOffloadingManager(client)


def commit(manager: AsyncCPUOffloadingManager) -> CommittedHits | None:
    return manager.commit_hits([_KEY], [16], _CTX)


def end_step(manager: AsyncCPUOffloadingManager, *live_plan_req_ids: str) -> None:
    """End a step and take in the answers to its commits."""
    manager.on_schedule_end(ScheduleEndContext((), (), live_plan_req_ids))
    wait_until(lambda: not manager.on_step_end(StepEndContext()).pending)


def look_up(manager: AsyncCPUOffloadingManager, key: OffloadKey) -> LookupResult:
    """Look one key up in a step of its own."""
    (result,) = manager.lookup([key], _CTX)
    end_step(manager)
    return result


def test_new_lookups_are_spread_over_steps(client, manager, monkeypatch):
    monkeypatch.setattr(async_manager, "_MAX_NEW_KEYS_PER_STEP", 2)
    hit, retry = LookupResult.HIT, LookupResult.RETRY
    # The first two keep asking. They must not hold back the others.
    for expected in ([retry] * 5, [hit, hit, retry, retry, retry], [hit] * 4 + [retry]):
        results = [manager.lookup([_KEY], ReqContext(str(i)))[0] for i in range(5)]
        assert results == expected
        end_step(manager)
        # Replies come in order, so the lookups are answered as well.
        result_of(client, client.submit(OffloadingManager.config_info))


def commit_until_readable(manager: AsyncCPUOffloadingManager) -> None:
    hits = commit(manager)
    assert hits is not None and not hits.readable
    end_step(manager)
    hits = commit(manager)
    assert hits is not None and hits.readable


def test_commit_holds_while_the_request_asks_on_every_step(client, manager):
    commit_until_readable(manager)
    end_step(manager)
    assert not can_store(client, _OTHER_KEY)
    end_step(manager)
    assert can_store(client, _OTHER_KEY)


def test_commit_holds_while_its_plan_is_live(client, manager):
    commit_until_readable(manager)
    end_step(manager)
    end_step(manager, _CTX.req_id)
    assert not can_store(client, _OTHER_KEY)


def test_released_commit_frees_its_chunk_within_the_step(client, manager):
    commit_until_readable(manager)
    assert manager.commit_hits((), (), _CTX) is None
    assert can_store(client, _OTHER_KEY)


def test_commit_holds_until_a_request_that_was_passed_over_asks_again(client, manager):
    assert commit(manager) is not None
    for _ in range(3):
        end_step(manager)
    assert not can_store(client, _OTHER_KEY)
    hits = commit(manager)
    assert hits is not None and hits.readable


def test_miss_turns_into_a_hit_when_another_request_stores_the_key(client, manager):
    wait_until(lambda: look_up(manager, _OTHER_KEY) is LookupResult.MISS)
    store_chunks(client, [_OTHER_KEY])
    wait_until(lambda: look_up(manager, _OTHER_KEY) is LookupResult.HIT)


def test_uncommitted_hit_turns_into_a_miss_when_it_is_evicted(client, manager):
    wait_until(lambda: look_up(manager, _KEY) is LookupResult.HIT)
    store_chunks(client, [_OTHER_KEY])
    wait_until(lambda: look_up(manager, _KEY) is LookupResult.MISS)


def test_lookup_keeps_hits_as_the_local_prefix_shrinks_and_oscillates():
    keys = [make_offload_key(bytes([i]), 0) for i in range(14)]
    client = ManagerProcessClient(partial(CPUOffloadingManager, len(keys)))
    manager = AsyncCPUOffloadingManager(client)
    try:
        store_chunks(client, keys)
        hits: list[LookupResult] = []
        for start in reversed(range(len(keys))):
            assert manager.lookup(keys[start:], _CTX) == [LookupResult.RETRY, *hits]
            end_step(manager)
            result_of(client, client.submit(OffloadingManager.config_info))
            hits.append(LookupResult.HIT)

        for start in (0, 1, 0):
            assert manager.lookup(keys[start:], _CTX) == hits[start:]
            end_step(manager)
    finally:
        manager.shutdown()


def test_request_recomputes_when_shorter_commits_keep_replacing_its_commit(manager):
    keys = [_OTHER_KEY, _KEY]
    for step in range(32):
        manager.commit_hits(keys[step % 2 :], [16, 32][step % 2 :], _CTX)
        end_step(manager)
        manager.commit_hits((), (), _CTX)
    assert manager.lookup(keys, _CTX) == [LookupResult.MISS] * 2


def test_partial_load_releases_only_the_unused_slots():
    client = ManagerProcessClient(partial(CPUOffloadingManager, 3))
    manager = AsyncCPUOffloadingManager(client)
    try:
        keys = [_KEY, _OTHER_KEY, make_offload_key(b"last", 0)]
        slots = store_chunks(client, keys)
        manager.on_new_request(_CTX)
        manager.commit_hits(keys, [16, 32, 48], _CTX)
        end_step(manager)
        hits = manager.commit_hits(keys, [16, 32, 48], _CTX)
        assert hits is not None and hits.readable
        selected = [keys[2], keys[0]]
        spec = manager.prepare_load(selected, [48, 16], _CTX)
        assert isinstance(spec, CPULoadStoreSpec)
        assert spec.chunk_ids.tolist() == [slots[2], slots[0]]
        assert store_chunks(client, [make_offload_key(b"new", 0)]) == [slots[1]]
        transfer = CompletedTransfer(selected, [48, 16], _CTX, trigger=None)
        manager.on_step_end(StepEndContext([transfer]))
        others = [make_offload_key(k, 0) for k in (b"a", b"b", b"c")]
        assert sorted(store_chunks(client, others)) == sorted(slots)
    finally:
        manager.shutdown()


@pytest.mark.parametrize("num_early_commits", [0, 3])
def test_chunk_becomes_readable_when_its_store_ends(client, manager, num_early_commits):
    store_ctx = ReqContext("other")
    on_compute = StoreTrigger.ON_COMPUTE
    client.submit(
        OffloadingManager.prepare_store,
        [_OTHER_KEY],
        [16],
        store_ctx,
        trigger=on_compute,
    )
    wait_until(lambda: look_up(manager, _OTHER_KEY) is LookupResult.HIT_PENDING)

    def can_load() -> bool:
        hits = manager.commit_hits([_OTHER_KEY], [16], _CTX)
        assert hits is not None
        result = look_up(manager, _OTHER_KEY)
        return hits.readable and result is LookupResult.HIT

    for _ in range(num_early_commits):
        assert not can_load()
    stored = CompletedTransfer([_OTHER_KEY], [16], store_ctx, on_compute)
    client.submit(OffloadingManager.on_step_end, StepEndContext([stored]))
    wait_until(can_load)


@pytest.mark.parametrize("admitted", [False, True])
def test_request_invalidation_preserves_only_accepted_loads(client, manager, admitted):
    action = KvHintAction("a", "cpu.invalidate", "1.0", {"scope": "request"})
    writer = ReqContext("writer", kv_hints=KvHintsEnvelope("0.1", "m", [action]))
    slots, _ = store(client, _OTHER_KEY, writer)
    keys = [_OTHER_KEY]
    manager.commit_hits(keys, [16], _CTX)
    end_step(manager)
    if admitted:
        hits = manager.commit_hits(keys, [16], _CTX)
        assert hits is not None and hits.readable
        end_step(manager, _CTX.req_id)

    manager.on_request_finished(writer)
    if admitted:
        spec = manager.prepare_load(keys, [16], _CTX)
        assert isinstance(spec, CPULoadStoreSpec)
        assert spec.chunk_ids.tolist() == slots
        assert not can_store(client, _KEY)
        complete(client, CompletedTransfer(keys, [16], _CTX, trigger=None))
    else:
        # The first reply was still unread when the writer finished.
        hits = manager.commit_hits(keys, [16], _CTX)
        assert hits is None or not hits.readable
        end_step(manager)
        assert manager.commit_hits(keys, [16], _CTX) is None
    assert can_store(client, _KEY)


@pytest.mark.parametrize(
    "repeated, skipped", [(False, False), (True, False), (True, True)]
)
def test_unrelated_invalidations_do_not_stall_a_waiting_request(
    client, manager, repeated, skipped
):
    commit_until_readable(manager)
    end_step(manager)
    invalidate = KvHintAction("a", "cpu.invalidate", "1.0", {"lease_id": "unrelated"})
    hints = KvHintsEnvelope("0.1", "m", [invalidate])
    manager.on_new_request(ReqContext("a", kv_hints=hints))
    hits = commit(manager)
    assert hits is not None and not hits.readable
    end_step(manager)
    if repeated:
        manager.on_new_request(ReqContext("b", kv_hints=hints))
        if skipped:
            # Another request runs this step. It can already reuse the slot.
            end_step(manager)
            assert can_store(client, _OTHER_KEY)
        assert commit(manager) is None
        assert manager.lookup([_KEY], _CTX) == [LookupResult.MISS]
        end_step(manager, _CTX.req_id)
        if not skipped:
            assert can_store(client, _OTHER_KEY)
    else:
        hits = commit(manager)
        assert hits is not None and hits.readable


def test_request_reusing_an_id_commits_again(client, manager):
    commit_until_readable(manager)
    manager.on_request_finished(_CTX)
    assert can_store(client, _OTHER_KEY)
    manager.on_new_request(_CTX)
    hits = commit(manager)
    assert hits is not None and not hits.readable
    end_step(manager)
    assert commit(manager) is None


def test_store_is_undecided_until_it_is_answered(manager, monkeypatch):
    def offer():
        output = manager.prepare_store(
            [_OTHER_KEY], [16], _CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert output is not None
        return output

    with monkeypatch.context() as patch:
        patch.setattr(manager_process, "_MAX_OPTIONAL_CALLS", 0)
        assert offer().retry_reason is StoreRetry.PENDING
        end_step(manager)
    # Once the queue has room, send the offer and ask again before polling.
    assert offer().retry_reason is StoreRetry.PENDING
    output = offer()
    assert output.keys_to_store == [] and output.keys_to_retry == [_OTHER_KEY]
    assert output.retry_reason is StoreRetry.PENDING
    end_step(manager)
    output = offer()
    assert output.keys_to_store == [_OTHER_KEY] and not output.keys_to_retry


def test_new_group_in_an_offer_keeps_the_other_groups_reservation(manager):
    reserved = make_offload_key(b"other", 1)
    trigger = StoreTrigger.ON_COMPUTE
    manager.prepare_store([reserved], [16], _CTX, trigger=trigger)
    end_step(manager)
    output = manager.prepare_store(
        [_OTHER_KEY, reserved], [16, 16], _CTX, trigger=trigger
    )
    assert output is not None
    assert output.keys_to_store == [reserved]
    assert output.keys_to_retry == [_OTHER_KEY]
    assert output.retry_reason is StoreRetry.PENDING


@pytest.mark.parametrize("client", [2], indirect=True)
@pytest.mark.parametrize("retry_refused", [False, True])
def test_repeated_group_tails_stop_retrying_after_partial_admission(
    client, manager, retry_refused
):
    a, b = (make_offload_key(b"tail", group) for group in (1, 2))
    hold = ReqContext("hold")
    client.submit(OffloadingManager.prepare_load, [_KEY], [16], hold)
    release = StepEndContext([CompletedTransfer([_KEY], [16], hold, trigger=None)])

    def offer():
        output = manager.prepare_store(
            [a, b], [16, 16], _CTX, trigger=StoreTrigger.ON_COMPUTE, drain=True
        )
        assert output is not None
        return output

    assert offer().keys_to_retry == [a, b]
    end_step(manager)
    if not retry_refused:
        manager.on_step_end(release)
    first = offer()
    assert first.keys_to_store == [a] and first.keys_to_retry == [b]
    end_step(manager)

    if retry_refused:
        manager.on_step_end(release)
        retry = offer()
        assert retry.retry_reason is StoreRetry.RECHECKING
        assert retry.keys_to_retry == [b]
        end_step(manager)
    last = offer()
    assert last.keys_to_store == [b] and last.keys_to_retry == []


@pytest.mark.parametrize("rescheduled", [False, True])
def test_preempted_request_keeps_its_slots_only_if_rescheduled(
    client, manager, rescheduled
):
    manager.prepare_store([_OTHER_KEY], [16], _CTX, trigger=StoreTrigger.ON_COMPUTE)
    live = [_CTX.req_id] if rescheduled else []
    manager.on_schedule_end(ScheduleEndContext((), [_CTX.req_id], live))
    end_step(manager)
    assert can_store(client, _KEY) is not rescheduled


def test_store_that_cannot_wait_is_refused(client, manager):
    assert (
        manager.prepare_store([_OTHER_KEY], [16], _CTX, trigger=StoreTrigger.ON_HANDOFF)
        is None
    )
