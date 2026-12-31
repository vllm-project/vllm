# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for StoreTrigger.ON_HIT: the chunks a request is admitted with."""

import pytest

from tests.v1.kv_connector.unit.offloading_connector.test_preemption_offload import (
    _attach_cpu_manager,
    _RecordingCPUManager,
)
from tests.v1.kv_connector.unit.offloading_connector.test_scheduler import (
    _full_and_swa_groups,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    RequestRunner,
    generate_store_output,
    store_missing,
)
from tests.v1.kv_connector.unit.utils import EOS_TOKEN_ID
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadKey,
    ReqContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test

_ON_HIT = StoreTrigger.ON_HIT
_ON_COMPUTE = StoreTrigger.ON_COMPUTE


def _make_runner(request_runner, window: int | None, **kwargs) -> RequestRunner:
    return request_runner(
        block_size=4 if window else 8,
        num_gpu_blocks=40,
        async_scheduling=kwargs.pop("async_scheduling", False),
        kv_cache_groups=_full_and_swa_groups(8, 4, window) if window else None,
        **kwargs,
    )


def _request_keys(
    runner: RequestRunner, window: int | None
) -> tuple[list[OffloadKey], list[OffloadKey]]:
    """The newest request's keys: full attention, then sliding window."""
    hashes = runner.scheduler.requests[str(runner.req_id)].block_hashes
    if window is None:
        return [make_offload_key(h, 0) for h in hashes], []
    return (
        [make_offload_key(h, 0) for h in hashes[1::2]],
        [make_offload_key(h, 1) for h in hashes],
    )


def _finish(runner: RequestRunner) -> None:
    runner._run(decoded_tokens=[0, EOS_TOKEN_ID], complete_transfers=True)


def _store(manager: _RecordingCPUManager, name: str, keys: list[OffloadKey]):
    """Store unrelated keys and return the ones evicted for them."""
    ctx = ReqContext(name)
    positions = [8 * (i + 1) for i in range(len(keys))]
    output = manager.prepare_store(keys, positions, ctx, trigger=_ON_COMPUTE)
    assert output is not None
    assert output.keys_to_store == keys
    manager.complete_store(keys, positions, ctx, trigger=_ON_COMPUTE)
    manager.on_request_finished(ctx)
    return output.evicted_keys


@pytest.mark.parametrize("hit", ["gpu_only", "mixed_async", "mixed_sync"])
@pytest.mark.parametrize("window,stale_chunks", [(None, 0), (8, 2), (12, 1), (16, 0)])
@pytest.mark.parametrize("async_scheduling", [True, False])
def test_hit_refreshes_cpu_prefix(
    request_runner, hit, window, stale_chunks, async_scheduling
):
    """The chunks the GPU serves must not age out of the CPU before older,
    unrelated ones: the rest of the prefix is useless on a cold GPU without
    them. A sliding window needs only the last window of the hit."""
    runner = _make_runner(request_runner, window, async_scheduling=async_scheduling)
    if hit == "mixed_sync":
        scheduler = runner.connector_scheduler
        scheduler.config = scheduler.config._replace(sync_load_budget_bytes=1 << 30)
    manager = _attach_cpu_manager(runner, num_chunks=7 if window else 3)

    runner.new_request([1] * 17)
    full, swa = _request_keys(runner, window)
    _finish(runner)
    # Keep on the GPU either the whole 16-token prefix or its first 8 tokens.
    runner.scheduler.reset_prefix_cache()
    runner.new_request([1] * (17 if hit == "gpu_only" else 9))
    _finish(runner)
    other = make_offload_key(b"other", 0)
    assert not _store(manager, "other", [other])

    runner.new_request([1] * 17)
    req_status = runner.connector_scheduler._req_status[str(runner.req_id)]
    _finish(runner)
    assert req_status.num_locally_computed_tokens == (16 if hit == "gpu_only" else 8)

    expected = [*reversed(swa[:stale_chunks]), other]
    pressure = [make_offload_key(b"new%d" % i, 0) for i in range(len(expected))]
    assert set(_store(manager, "pressure", pressure)) == set(expected)


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_evicted_prefix_is_stored_after_an_async_load(request_runner, async_scheduling):
    """A GPU-resident prefix that the CPU evicted is stored again. The store
    waits for the async load of the tail, which excludes other jobs."""
    runner = _make_runner(request_runner, None, async_scheduling=async_scheduling)
    manager = _attach_cpu_manager(runner, num_chunks=3)
    runner.new_request([1] * 9)
    _finish(runner)

    # Leave only the tail of the 16-token prefix in the CPU.
    runner.new_request([1] * 17)
    head, tail = _request_keys(runner, None)[0]
    others = [make_offload_key(b"other%d" % i, 0) for i in range(3)]
    _store(manager, "others", others)
    _store(manager, "tail", [tail])
    assert manager.lookup([head], ReqContext("probe"))[0] is LookupResult.MISS

    offers = []
    prepare_store = manager.prepare_store
    scheduler = runner.connector_scheduler
    req_status = scheduler._req_status[str(runner.req_id)]

    def record(keys, positions, req_context, *, trigger, drain=False):
        assert all(
            scheduler._job_statuses[job_id].is_store
            for job_id in req_status.transfer_jobs
        )
        output = prepare_store(
            keys, positions, req_context, trigger=trigger, drain=drain
        )
        offers.append((trigger, list(keys), output.keys_to_store))
        return output

    manager.prepare_store = record
    _finish(runner)

    assert offers == [(_ON_HIT, [head, tail], [head])]
    assert manager.lookup([head], ReqContext("probe"))[0] is LookupResult.HIT


@pytest.mark.parametrize("retention_interval", [None, 0])
@pytest.mark.parametrize("num_hit_chunks", [1, 2, 3])
def test_on_hit_and_on_compute_meet_at_the_hit_boundary(
    request_runner, num_hit_chunks, retention_interval
):
    """Each hit chunk is offered once, as ON_HIT, and each other chunk once, as
    ON_COMPUTE. Sparse retention only thins out the chunks past the hit."""
    runner = _make_runner(
        request_runner, window=8, retention_interval=retention_interval
    )
    offers: dict[StoreTrigger, list[OffloadKey]] = {_ON_HIT: [], _ON_COMPUTE: []}

    def prepare_store(keys, positions, req_context, trigger, **_):
        offers[trigger].extend(keys)
        return generate_store_output(keys)

    runner.manager.prepare_store.side_effect = prepare_store
    runner.new_request([1] * (8 * num_hit_chunks + 1))
    _finish(runner)
    assert not offers[_ON_HIT]
    offers[_ON_COMPUTE].clear()

    # A longer prompt with the same prefix.
    runner.new_request([1] * (8 * num_hit_chunks) + [2] * 17)
    full, swa = _request_keys(runner, window=8)
    _finish(runner)

    # The hit reads one window, two chunks, of the sliding-window group.
    end = 2 * num_hit_chunks
    assert offers[_ON_HIT] == full[:num_hit_chunks] + swa[end - 2 : end]
    computed = {*full[num_hit_chunks:], *swa[end:]}
    if retention_interval is None:
        assert set(offers[_ON_COMPUTE]) == computed
    else:
        assert set(full[num_hit_chunks:]) < set(offers[_ON_COMPUTE]) <= computed
    assert len(offers[_ON_COMPUTE]) == len(set(offers[_ON_COMPUTE]))


def _run_gpu_hit(runner: RequestRunner, on_hit, decoded_tokens: list[int]) -> list:
    """Run a request with a 3-chunk GPU hit; `on_hit(call, keys)` returns the
    number of keys to store, or None to decline the offer.

    Returns:
        The ON_HIT offers, as lists of chunk indices.

    """
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.new_request([1] * 25)
    _finish(runner)

    offers = []

    def prepare_store(keys, positions, req_context, trigger, **_):
        if trigger is not _ON_HIT:
            return generate_store_output(keys)
        num_stored = on_hit(len(offers), keys)
        offers.append([position // 8 - 1 for position in positions])
        if num_stored is None:
            return None
        output = generate_store_output(keys[:num_stored])
        output.keys_to_retry = list(keys[num_stored:])
        return output

    runner.manager.prepare_store.side_effect = prepare_store
    runner.manager.on_request_finished.reset_mock()
    runner.new_request([1] * 25)
    runner._run(decoded_tokens=decoded_tokens, complete_transfers=True)
    return offers


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_declined_hit_chunks_are_offered_again(request_runner, async_scheduling):
    """A peer that needs the whole request waits for every chunk, so a full
    tier must delay a hit chunk, not drop it."""
    runner = _make_runner(request_runner, None, async_scheduling=async_scheduling)
    offers = _run_gpu_hit(
        runner, lambda call, keys: [None, 1, 0, 2][call], [0] * 6 + [EOS_TOKEN_ID]
    )
    assert offers == [[0, 1, 2], [0, 1, 2], [1, 2], [1, 2]]


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_declined_hit_chunks_are_drained_after_finish(request_runner, async_scheduling):
    """The manager hears that the request finished only after the drain."""
    runner = _make_runner(request_runner, None, async_scheduling=async_scheduling)

    def on_hit(call, keys):
        runner.manager.on_request_finished.assert_not_called()
        request = runner.scheduler.requests.get(str(runner.req_id))
        return 1 if request is None or request.is_finished() else 0

    offers = _run_gpu_hit(runner, on_hit, [EOS_TOKEN_ID])
    assert offers[-3:] == [[0, 1, 2], [1, 2], [2]]
    runner.manager.on_request_finished.assert_called_once()
    assert not runner.connector_scheduler._req_status


def test_resumed_request_offers_its_declined_chunks_as_computed(request_runner):
    """A request that was preempted before its chunks were stored hits them on
    the GPU. A tier that takes only computed chunks still needs them."""
    runner = _make_runner(request_runner, None)
    accept = False
    stored: dict[StoreTrigger, list[int]] = {_ON_HIT: [], _ON_COMPUTE: []}
    held = store_missing()

    def prepare_store(keys, positions, req_context, trigger, **_):
        if not accept:
            return None
        output = held(keys, positions, req_context)
        stored[trigger].extend(
            position // 8 - 1
            for key, position in zip(keys, positions, strict=True)
            if key in output.keys_to_store
        )
        return output

    runner.manager.prepare_store.side_effect = prepare_store
    runner.new_request([1] * 25)
    runner._run(decoded_tokens=[0], complete_transfers=True)
    request = runner.scheduler.requests[str(runner.req_id)]
    runner.scheduler.running.remove(request)
    runner.scheduler._preempt_request(request, 0.0)
    accept = True
    _finish(runner)

    assert request.num_preemptions == 1
    assert stored == {_ON_HIT: [], _ON_COMPUTE: [0, 1, 2]}


def test_hit_decode_chunks_are_offered_as_computed(request_runner):
    """With offload_prompt_only, a turn does not offer its decode chunks. The
    next turn hits them on the GPU. A tier that takes only computed chunks
    still needs them."""
    runner = _make_runner(
        request_runner, None, extra_config_overrides={"offload_prompt_only": True}
    )
    offers: list[int] = []

    def prepare_store(keys, positions, req_context, trigger, **_):
        if trigger is _ON_COMPUTE:
            offers.extend(position // 8 - 1 for position in positions)
        return generate_store_output(keys)

    runner.manager.prepare_store.side_effect = prepare_store
    runner.new_request([1] * 16)
    runner._run(decoded_tokens=[2] * 16 + [EOS_TOKEN_ID], complete_transfers=True)
    assert offers == [0, 1]

    runner.new_request([1] * 16 + [2] * 16 + [3] * 16)
    _finish(runner)
    assert offers == [0, 1, 2, 3, 4, 5]


def test_preempted_hit_is_not_stored_from_freed_blocks(request_runner):
    """A preempted request's block ids belong to other requests. Aborting it
    must not store its declined chunks from them."""
    runner = _make_runner(request_runner, None)
    offers = _run_gpu_hit(runner, lambda call, keys: 0, [0])
    assert offers
    num_offers = len(offers)
    request = runner.scheduler.requests[str(runner.req_id)]
    runner.scheduler.running.remove(request)
    runner.scheduler._preempt_request(request, 0.0)
    runner.scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    runner._run(decoded_tokens=[], complete_transfers=True)

    assert len(offers) == num_offers
    assert not runner.connector_scheduler._req_status
