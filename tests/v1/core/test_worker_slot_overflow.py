# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the V2 model runner "No free indices" assertion.

The V2 model runner stores per-request state in a fixed-size slab sized to
`max_num_seqs` (`RequestState.free_indices` in
`vllm/v1/worker/gpu/states.py`). A slot is occupied from the moment a request
appears in `scheduled_new_reqs` (worker `add_requests`) until it appears in
`finished_req_ids`/`preempted_req_ids` (worker `finish_requests`), with a
defensive same-id `_remove_request` on re-add. If the scheduler ever lets the
number of slot-holding requests exceed `max_num_seqs`, `add_request` trips::

    assert len(self.free_indices) > 0, "No free indices"

The invariant the scheduler must preserve is: *every request that still holds a
worker slot is counted against the admission limit*. These tests exercise two
ways that invariant can break, by replaying real scheduler outputs through a
faithful model of the worker's slot accounting.
"""

import pytest

from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_vllm_config,
)
from tests.v1.kv_connector.unit.utils import create_request as create_kv_request
from tests.v1.kv_connector.unit.utils import create_scheduler as create_kv_scheduler
from vllm.config import LoRAConfig
from vllm.lora.request import LoRARequest
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from .test_scheduler import create_scheduler_with_priority
from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test


class WorkerSlots:
    """Faithful model of the V2 model runner's request-slot accounting.

    Mirrors `GPUModelRunner.finish_requests` + `add_requests` and
    `RequestState.add_request`/`remove_request` (the `free_indices` pool).
    `apply` raises `AssertionError("No free indices")` exactly where the real
    worker would, so a scheduler over-admission surfaces as the same failure.
    """

    def __init__(self, max_num_reqs: int):
        self.max_num_reqs = max_num_reqs
        self.occupied: set[str] = set()

    def apply(self, scheduler_output) -> None:
        # finish_requests: free finished and preempted slots first.
        freed = set(scheduler_output.finished_req_ids)
        freed |= set(scheduler_output.preempted_req_ids)
        self.occupied -= freed

        # update_requests: cached reqs must already own a slot, else the
        # worker's req_id_to_index lookup would KeyError.
        for req_id in scheduler_output.scheduled_cached_reqs.req_ids:
            assert req_id in self.occupied, f"cached req {req_id!r} has no worker slot"

        # add_requests: new (and, under V2, resumed) reqs claim a slot. The
        # same-id _remove_request guard frees a stale slot for the same id.
        for new_req in scheduler_output.scheduled_new_reqs:
            self.occupied.discard(new_req.req_id)
            assert len(self.occupied) < self.max_num_reqs, "No free indices"
            self.occupied.add(new_req.req_id)


def _model_runner_output(req_ids: list[str], sampled: list[list[int]]):
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=sampled,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def test_streaming_pause_does_not_over_admit_worker_slot():
    """A paused resumable session keeps its worker slot; with max_num_seqs=1 a
    new request must not be admitted on top of it.

    Repro of the "No free indices" crash: the session pauses into
    WAITING_FOR_STREAMING_REQ (removed from `running` but never reported as
    finished/preempted, so the worker keeps its slot), then a different request
    is admitted into the single slot.
    """
    STOP_TOKEN = 7
    scheduler = create_scheduler(max_num_seqs=1)
    slots = WorkerSlots(max_num_reqs=1)

    # A resumable streaming session.
    (session,) = create_requests(
        num_requests=1,
        num_tokens=4,
        req_ids=["session"],
        stop_token_ids=[STOP_TOKEN],
        max_tokens=16,
    )
    session.resumable = True
    scheduler.add_request(session)

    out = scheduler.schedule()
    slots.apply(out)
    assert [r.req_id for r in out.scheduled_new_reqs] == ["session"]

    # The session emits its stop token and pauses, waiting for the next input
    # chunk. It leaves `running` but is NOT finished/preempted, so the worker
    # still holds its slot.
    scheduler.update_from_output(out, _model_runner_output(["session"], [[STOP_TOKEN]]))
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    # The paused session keeps its KV blocks, so it lands in kv_holding_waiting.
    assert session in scheduler.kv_holding_waiting
    assert scheduler.num_waiting_for_streaming_input == 1

    # A different request arrives while the session is paused.
    (other,) = create_requests(
        num_requests=1, num_tokens=4, req_ids=["other"], max_tokens=16
    )
    scheduler.add_request(other)

    out = scheduler.schedule()
    # Before the fix this admits `other` as a new request while the session's
    # slot is still held -> WorkerSlots.apply raises "No free indices".
    slots.apply(out)

    # After the fix: `other` is deferred until the session resumes or finishes.
    assert "other" not in [r.req_id for r in out.scheduled_new_reqs]
    assert other in scheduler.waiting


def test_reset_prefix_cache_priority_does_not_over_admit_worker_slot():
    """reset_prefix_cache(reset_running_requests=True) force-preempts the running
    request out-of-band; under priority scheduling a higher-priority newcomer
    jumps ahead of the preempted request and would over-admit the single worker
    slot unless the preemption is reported to the worker.

    The fix buffers the force-preemption and reports it in the next scheduler
    output's preempted_req_ids, so the worker frees the slot before the newcomer
    is admitted.
    """
    scheduler = create_scheduler_with_priority(
        max_num_seqs=1, enable_prefix_caching=True
    )
    slots = WorkerSlots(max_num_reqs=1)

    # Low-priority request A (larger priority value == lower priority).
    (req_a,) = create_requests(
        num_requests=1, num_tokens=4, req_ids=["A"], ignore_eos=True, max_tokens=100
    )
    req_a.priority = 10
    scheduler.add_request(req_a)

    out = scheduler.schedule()
    slots.apply(out)
    assert [r.req_id for r in out.scheduled_new_reqs] == ["A"]

    scheduler.update_from_output(out, _model_runner_output(["A"], [[42]]))
    assert req_a.status == RequestStatus.RUNNING
    assert req_a in scheduler.running

    # Force a prefix-cache reset that preempts A out-of-band. A goes back to the
    # waiting queue (PREEMPTED); the preemption is buffered for the next output.
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    assert req_a.status == RequestStatus.PREEMPTED

    # A higher-priority request B arrives and outranks the preempted A.
    (req_b,) = create_requests(
        num_requests=1, num_tokens=4, req_ids=["B"], ignore_eos=True, max_tokens=100
    )
    req_b.priority = 0
    scheduler.add_request(req_b)

    out = scheduler.schedule()
    # The fix reports A's force-preemption here, so the worker frees A's slot
    # before B is admitted -> no overflow.
    assert "A" in out.preempted_req_ids
    assert "B" in [r.req_id for r in out.scheduled_new_reqs]
    slots.apply(out)
    assert slots.occupied == {"B"}


def test_reset_prefix_cache_same_step_resume_purges_then_re_adds():
    """When a force-preempted request resumes in the SAME step (FCFS, no
    competing request), it appears in both preempted_req_ids and (under V2)
    scheduled_new_reqs. The worker runs finish_requests before add_requests, so
    the request's slot is purged and then cleanly re-added.
    """
    scheduler = create_scheduler(max_num_seqs=1)
    slots = WorkerSlots(max_num_reqs=1)

    (req_a,) = create_requests(
        num_requests=1, num_tokens=4, req_ids=["A"], ignore_eos=True, max_tokens=100
    )
    scheduler.add_request(req_a)

    out = scheduler.schedule()
    slots.apply(out)
    scheduler.update_from_output(out, _model_runner_output(["A"], [[42]]))
    assert req_a in scheduler.running

    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    assert req_a.status == RequestStatus.PREEMPTED
    # Reset invalidates A's computed tokens; it will re-prefill from scratch.
    assert req_a.num_computed_tokens == 0

    out = scheduler.schedule()
    # A is force-preempted AND resumed in this one step.
    assert out.preempted_req_ids is not None
    assert "A" in out.preempted_req_ids
    assert "A" in [r.req_id for r in out.scheduled_new_reqs]
    # WorkerSlots mirrors finish-before-add: purge frees the slot, re-add fills
    # it. No overflow, A still occupies its single slot afterward.
    slots.apply(out)
    assert slots.occupied == {"A"}


def test_resumed_streaming_session_keeps_worker_slot_against_lora_skip():
    """Regression for #69139: a resumed streaming session skipped on a LoRA
    limit still holds its worker slot, so another request must not take it."""
    STOP_TOKEN = 7
    scheduler = create_scheduler(max_num_seqs=2, lora_config=LoRAConfig(max_loras=1))
    slots = WorkerSlots(max_num_reqs=2)

    (session,) = create_requests(
        num_requests=1,
        num_tokens=4,
        req_ids=["session"],
        stop_token_ids=[STOP_TOKEN],
        max_tokens=16,
    )
    session.resumable = True
    session.lora_request = LoRARequest("lora-2", 2, "/path/2")
    scheduler.add_request(session)

    out = scheduler.schedule()
    slots.apply(out)
    scheduler.update_from_output(out, _model_runner_output(["session"], [[STOP_TOKEN]]))
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ

    (req_a,) = create_requests(
        num_requests=1, num_tokens=4, req_ids=["a"], ignore_eos=True, max_tokens=100
    )
    req_a.lora_request = LoRARequest("lora-1", 1, "/path/1")
    scheduler.add_request(req_a)

    out = scheduler.schedule()
    slots.apply(out)
    scheduler.update_from_output(out, _model_runner_output(["a"], [[42]]))
    assert req_a.status == RequestStatus.RUNNING

    # Resuming S moves it from WAITING_FOR_STREAMING_REQ to WAITING while it
    # still holds its worker slot.
    (session_update,) = create_requests(
        num_requests=1, num_tokens=2, req_ids=["session"], max_tokens=16
    )
    session_update.resumable = True
    scheduler.add_request(session_update)
    assert session.status == RequestStatus.WAITING

    # Request B arrives without a LoRA; S is skipped on max_loras=1, and B must
    # NOT be admitted into S's occupied worker slot.
    (req_b,) = create_requests(
        num_requests=1, num_tokens=4, req_ids=["b"], ignore_eos=True, max_tokens=100
    )
    scheduler.add_request(req_b)

    out = scheduler.schedule()
    slots.apply(out)
    assert "b" not in [r.req_id for r in out.scheduled_new_reqs]
    assert req_b in scheduler.waiting


def test_resumed_session_runs_when_it_holds_the_only_slot():
    """A resumed streaming session must be allowed to re-enter running in the
    worker slot it already owns, even when max_num_seqs is full."""
    STOP_TOKEN = 7
    scheduler = create_scheduler(max_num_seqs=1)
    slots = WorkerSlots(max_num_reqs=1)

    (session,) = create_requests(
        num_requests=1,
        num_tokens=4,
        req_ids=["session"],
        stop_token_ids=[STOP_TOKEN],
        max_tokens=16,
    )
    session.resumable = True
    scheduler.add_request(session)

    out = scheduler.schedule()
    slots.apply(out)
    scheduler.update_from_output(out, _model_runner_output(["session"], [[STOP_TOKEN]]))
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ

    (update,) = create_requests(
        num_requests=1, num_tokens=2, req_ids=["session"], max_tokens=16
    )
    update.resumable = True
    scheduler.add_request(update)
    assert session.status == RequestStatus.WAITING

    out = scheduler.schedule()
    slots.apply(out)
    assert set(out.num_scheduled_tokens) == {"session"}
    assert slots.occupied == {"session"}


def test_resumed_session_runs_ahead_of_loaded_request_waiting_for_slot():
    """When all worker slots are occupied by a resumed session, a KV-holding
    waiting request ahead of it must be skipped while the resumed session runs
    in its own slot."""
    STOP_TOKEN = 7
    scheduler = create_scheduler(max_num_seqs=1)
    slots = WorkerSlots(max_num_reqs=1)

    (session,) = create_requests(
        num_requests=1,
        num_tokens=4,
        req_ids=["session"],
        stop_token_ids=[STOP_TOKEN],
        max_tokens=16,
    )
    session.resumable = True
    scheduler.add_request(session)

    out = scheduler.schedule()
    slots.apply(out)
    scheduler.update_from_output(out, _model_runner_output(["session"], [[STOP_TOKEN]]))
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ

    # Place a non-slot-holding KV-loaded request ahead of the session in
    # kv_holding_waiting (e.g. a completed async KV load waiting for a slot).
    (loaded,) = create_requests(
        num_requests=1, num_tokens=4, req_ids=["loaded"], max_tokens=16
    )
    loaded.num_computed_tokens = 2
    scheduler.requests["loaded"] = loaded
    scheduler.kv_holding_waiting.prepend_request(loaded)

    (update,) = create_requests(
        num_requests=1, num_tokens=2, req_ids=["session"], max_tokens=16
    )
    update.resumable = True
    scheduler.add_request(update)

    out = scheduler.schedule()
    slots.apply(out)
    assert set(out.num_scheduled_tokens) == {"session"}
    assert loaded in scheduler.kv_holding_waiting
    assert loaded not in scheduler.deferred_waiting
    assert slots.occupied == {"session"}


def test_session_resumed_by_queued_input_keeps_worker_slot_until_aborted():
    """When the next streaming input is already queued before the stop token
    arrives, _handle_stopped_request transitions the session directly to
    WAITING; its worker slot must stay reserved until scheduled or aborted."""
    STOP_TOKEN = 7
    scheduler = create_scheduler(max_num_seqs=1)
    slots = WorkerSlots(max_num_reqs=1)

    (session,) = create_requests(
        num_requests=1,
        num_tokens=4,
        req_ids=["session"],
        stop_token_ids=[STOP_TOKEN],
        max_tokens=16,
    )
    session.resumable = True
    scheduler.add_request(session)

    out = scheduler.schedule()
    slots.apply(out)

    # Queue the next input chunk WHILE session is still RUNNING.
    (queued_update,) = create_requests(
        num_requests=1, num_tokens=2, req_ids=["session"], max_tokens=16
    )
    queued_update.resumable = True
    scheduler.add_request(queued_update)

    # Stop token arrives: _handle_stopped_request consumes queued_update and
    # puts session straight into WAITING without ever parking.
    scheduler.update_from_output(out, _model_runner_output(["session"], [[STOP_TOKEN]]))
    assert session.status == RequestStatus.WAITING
    assert "session" in scheduler.held_streaming_slot_req_ids

    # Simulate the resumed session being skipped on the next step (e.g.
    # waiting on deliverable stale output or LoRA capacity) while req_b waits.
    session.num_stale_output_tokens = 1
    session.drop_stale_output = False
    (req_b,) = create_requests(
        num_requests=1, num_tokens=4, req_ids=["b"], ignore_eos=True, max_tokens=100
    )
    scheduler.add_request(req_b)

    out = scheduler.schedule()
    # Before the fix, req_b over-admits the single worker slot ("No free indices").
    slots.apply(out)
    assert "b" not in [r.req_id for r in out.scheduled_new_reqs]
    assert req_b in scheduler.waiting

    # Aborting session releases its held worker slot so req_b can be admitted.
    scheduler.finish_requests("session", RequestStatus.FINISHED_ABORTED)
    assert "session" not in scheduler.held_streaming_slot_req_ids

    out = scheduler.schedule()
    slots.apply(out)
    assert [r.req_id for r in out.scheduled_new_reqs] == ["b"]
    assert slots.occupied == {"b"}


def test_session_parked_after_preemption_reserves_no_slot():
    """If a running streaming session is preempted while a step is in flight
    and that step's stop token then parks it, the worker already freed its
    slot on preemption, so it must not block another waiting request."""
    STOP_TOKEN = 7
    scheduler = create_scheduler(max_num_seqs=1, enable_prefix_caching=True)
    slots = WorkerSlots(max_num_reqs=1)

    (session,) = create_requests(
        num_requests=1,
        num_tokens=4,
        req_ids=["session"],
        stop_token_ids=[STOP_TOKEN],
        max_tokens=16,
    )
    session.resumable = True
    scheduler.add_request(session)

    out = scheduler.schedule()
    slots.apply(out)

    # Preempt the session while step 1 is still in flight (freeing its slot).
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    assert session.status == RequestStatus.PREEMPTED

    # Step 1's output arrives with a stop token (simulate non-dropped stale
    # output from an async preemption) and parks the session.
    session.drop_stale_output = False
    scheduler.update_from_output(out, _model_runner_output(["session"], [[STOP_TOKEN]]))
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert "session" not in scheduler.held_streaming_slot_req_ids

    # Another request arrives and must be admitted into the free slot.
    (other,) = create_requests(
        num_requests=1, num_tokens=4, req_ids=["other"], max_tokens=16
    )
    scheduler.add_request(other)

    out = scheduler.schedule()
    slots.apply(out)
    assert set(out.num_scheduled_tokens) == {"other"}
    assert slots.occupied == {"other"}


def test_resumed_session_preserves_async_kv_loads_when_slots_full():
    """Scanning for a resumed streaming session while all runner slots are full
    must leave async_kv_waiting intact so loads_only can still start async KV
    loads in the same step once resumed_req_ids drains."""
    vllm_config = create_vllm_config(max_num_seqs=1)
    vllm_config.scheduler_config.max_num_inflight_kv_loads = 1
    block_size = vllm_config.cache_config.block_size
    scheduler = create_kv_scheduler(vllm_config)
    slots = WorkerSlots(max_num_reqs=1)

    session = create_kv_request(
        request_id=1, block_size=block_size, num_tokens=block_size
    )
    session.resumable = True
    scheduler.add_request(session)

    out = scheduler.schedule()
    slots.apply(out)
    scheduler.update_from_output(
        out, create_model_runner_output([session], use_eos=True)
    )
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ

    # Remote-prefill request queued in async_kv_waiting with an earlier arrival
    # time than the session update.
    remote = create_kv_request(
        request_id=2,
        block_size=block_size,
        num_tokens=block_size * 3,
        do_remote_prefill=True,
    )
    remote.arrival_time = 1.0
    scheduler.add_request(remote)
    assert remote in scheduler.async_kv_waiting

    update = create_kv_request(
        request_id=1, block_size=block_size, num_tokens=block_size
    )
    update.resumable = True
    update.arrival_time = 2.0
    scheduler.add_request(update)

    # Also exercise the waiting-queue fallback path (kv_holding_waiting empty,
    # resumed session in self.waiting while an earlier request is in
    # async_kv_waiting).
    scheduler.kv_holding_waiting.remove_request(session)
    scheduler.waiting.add_request(session)

    out = scheduler.schedule()
    slots.apply(out)
    assert set(out.num_scheduled_tokens) == {session.request_id}
    assert remote.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert slots.occupied == {session.request_id}
