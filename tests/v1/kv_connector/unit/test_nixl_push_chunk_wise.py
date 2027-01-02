# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for chunk-wise push in NixlPushConnector.

Everything runs without NIXL or a GPU: the writer's state machine is driven
round by round against stubbed NIXL calls, and the scheduler is built
the way `test_nixl_push_connector` builds it.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

import msgspec
import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    push_scheduler,
    push_worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    PUSH_FAIL_NOTIF_PREFIX,
    PUSH_REG_NOTIF_PREFIX,
    NixlConnectorMetadata,
    PushChunkMeta,
    PushFinishedMeta,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheGroupRole, MLAAttentionSpec
from vllm.v1.request import RequestStatus

from .test_nixl_push_connector import (
    _BlocksMock,
    _make_request,
    _registration_data,
    _stub_sw_clipping,
    _StubWriterWorker,
)
from .utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
    make_nixl_push_scheduler,
)

BLOCK = 4
# The id the router assigns to the one prefill/decode pair under test.
XFER = "xfer-0"
# P computes an 18-token prompt (5 blocks: 10..14) in two chunks; D already
# holds block 0 in its prefix cache and registered blocks 50..53 for the rest.
FIRST = PushChunkMeta(XFER, ([10, 11, 12],), 9, 18)
LAST = PushChunkMeta(XFER, ([13, 14],), 18, 18)
FINISHED = ([10, 11, 12, 13, 14],)


def _registration(**kw):
    return (
        _registration_data(
            "r-d",
            local_block_ids=kw.pop("local_block_ids", ([50, 51, 52, 53],)),
        )
        | {"local_block_offsets": kw.pop("offsets", [1])}
        | kw
    )


class _Pushing:
    """A P worker whose WRITEs, handshake and device events are scripted."""

    def __init__(self, block_sizes=None, groups=1, registration=True):
        w = _StubWriterWorker.fresh()
        self.w = w
        w._group_spec_types = (object,) * groups
        w._chunk_group_block_sizes = {0: BLOCK} if block_sizes is None else block_sizes
        w._logical_to_kernel_block_ids = lambda b, ratio: b
        w._reqs_to_process.add("r")
        w._remote_agents = {"decode-engine": {(0, 0): "agent0", (0, 1): "agent1"}}
        w._single_remote_stage = lambda engine_id: SimpleNamespace(pp_rank=0)
        w.source_ranks = {"decode-engine": [(0, 1)] * groups}
        w._log_failure = MagicMock()
        w.nixl_wrapper = MagicMock()
        self.handshake = None  # None: done
        w._ensure_handshake = lambda *a, **k: self.handshake
        self.writes: list[tuple] = []
        # Whether each WRITE carried D's completion notif.
        self.carried: list[bool] = []
        self.pending: set[int] = set()
        self.failing: set[int] = set()
        self._next_handle = 100
        self.real_xfer = w._submit_blocks_for_req
        w._submit_blocks_for_req = self._xfer
        w._pop_done_transfers = self._pop_done
        if registration:
            w._pending_d_registrations[XFER] = _registration()

    def _xfer(self, req_id, reg, local, remote, handles, notif):
        if not any(local):
            return
        self.w._inflight_pushes[req_id] = reg["decode_engine_id"]
        handle = self._next_handle
        self._next_handle += 1
        self.pending.add(handle)
        handles.append(handle)
        self.carried.append(bool(notif))
        self.writes.append(
            (
                [list(g) for g in local],
                [list(g) for g in remote],
            )
        )
        return True

    def _pop_done(self, transfers):
        done, failed = set(), set()
        for req_id, handles in list(transfers.items()):
            left = [h for h in handles if h in self.pending]
            if left:
                transfers[req_id] = left
                continue
            del transfers[req_id]
            (failed if any(h in self.failing for h in handles) else done).add(req_id)
        return done, failed

    @property
    def notifs(self):
        return [
            c.kwargs["notif_msg"] for c in self.w.nixl_wrapper.send_notif.mock_calls
        ]

    def put(self, item, event=None):
        if not isinstance(item, PushChunkMeta):  # the finishing step sets the lease
            self.w._reqs_to_send["r"] = time.perf_counter() + 60
            item = PushFinishedMeta(XFER, item, None)
        self.w._queued_push_items.append((event, {"r": item}))

    def step(self):
        return self.w._push_writer_step()

    def land(self, *handles):
        """The given WRITEs (all of them by default) are DONE."""
        if handles:
            self.pending.difference_update(handles)
        else:
            self.pending.clear()
        self.step()


class _Event:
    def __init__(self, done=False):
        self.done = done

    def record(self):
        pass

    def query(self):
        return self.done


# ----------------------------------------------------------------- #
#  Writer: chunks, ordering, completion                              #
# ----------------------------------------------------------------- #


def test_chunks_are_written_as_computed_and_notified_once_all_done():
    p = _Pushing()
    p.put(FIRST)
    p.step()
    # Only complete blocks are WRITTEN, and D's cached block 0 is skipped.
    assert p.writes == [([[11]], [[50]])]

    p.put(LAST)
    p.put(FINISHED)
    p.step()
    # The last chunk (with the partial tail block) leaves at once, without
    # waiting for the first one.
    assert p.writes[1:] == [([[12, 13, 14]], [[51, 52, 53]])]
    assert p.notifs == []

    # The last WRITE lands first: still no notif, an earlier one is in flight.
    p.land(101)
    assert p.notifs == []
    p.land(100)
    assert p.notifs == [b"r-d:1", b"r-d:1"]
    # The main thread reports the request as sent.
    assert p.w._finished_pushes == {"r"}
    p.step()
    assert len(p.notifs) == 2  # once


@pytest.mark.parametrize(
    "chunk_wise,cancel,commit_first",
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, False, True),
    ],
)
def test_forward_anchored_send_settles_once(chunk_wise, cancel, commit_first):
    cfg = create_vllm_config(
        kv_connector="NixlPushConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={"chunk_wise_push": chunk_wise},
    )
    cfg.scheduler_config.async_scheduling = True
    with patch.object(
        push_scheduler, "current_platform", MagicMock(is_cuda_alike=lambda: True)
    ):
        sched = create_scheduler(cfg)
    req = create_request(request_id=1, num_tokens=80, do_remote_decode=True)
    rid = req.request_id
    assert req.kv_transfer_params is not None
    req.kv_transfer_params["transfer_id"] = XFER
    sched.add_request(req)
    p = _Pushing(block_sizes={0: cfg.cache_config.block_size} if chunk_wise else {})
    p.w._reqs_to_process.clear()
    p.w._pending_d_registrations[XFER] = _registration(
        local_block_ids=([50, 51, 52, 53, 54],), offsets=[0]
    )
    event = _Event(done=True)
    with (
        patch.object(p.w, "_send_heartbeats"),
        patch.object(p.w, "_step_housekeeping"),
        patch.object(
            push_worker, "current_platform", SimpleNamespace(device_type="cuda")
        ),
        patch.object(torch, "Event", return_value=event),
        patch.object(
            NixlBaseConnectorWorker,
            "get_transfer_results",
            side_effect=KVConnectorTransferResults,
        ),
    ):
        first = sched.schedule()
        meta = first.kv_connector_metadata
        assert isinstance(meta, NixlConnectorMetadata) and not meta.push_armed_blocks
        p.w.start_load_kv(meta)
        p.w.wait_for_save(meta)
        p.step()
        assert len(p.writes) == int(chunk_wise)
        partial = create_model_runner_output([req])
        partial.sampled_token_ids = [[]]
        sched.update_from_output(first, partial)

        last = sched.schedule()
        meta = last.kv_connector_metadata
        assert isinstance(meta, NixlConnectorMetadata)
        assert rid in meta.push_armed_blocks and rid not in meta.push_chunks
        event.done = False
        p.w.start_load_kv(meta)
        p.w.wait_for_save(meta)
        p.step()
        assert len(p.writes) == int(chunk_wise)
        event.done = True
        p.step()
        assert [block for _, remote in p.writes for block in remote[0]] == [
            50,
            51,
            52,
            53,
            54,
        ]
        if not commit_first:
            p.land()
            assert p.carried == ([False, False] if chunk_wise else [True])
            assert p.notifs == ([b"r-d:1"] * 2 if chunk_wise else [])
        assert not p.w.get_transfer_results().finished_sending

        if cancel:
            sched.finish_requests(rid, RequestStatus.FINISHED_ABORTED)
        sched.update_from_output(
            last, create_model_runner_output([] if cancel else [req])
        )
        assert rid in sched.requests  # The scheduler still owns the source blocks.
        settle = sched.schedule()
        meta = settle.kv_connector_metadata
        assert isinstance(meta, NixlConnectorMetadata)
        assert not meta.push_finished_blocks and not meta.push_armed_blocks
        p.w.start_load_kv(meta)
        p.step()
        if commit_first:
            assert not p.w.get_transfer_results().finished_sending
            p.land()
        released = p.w.get_transfer_results().finished_sending
        assert released == {rid}
        sched.update_from_output(
            settle, create_model_runner_output([], finished_sending=released)
        )
        assert rid not in sched.requests
        p.step()
        assert not p.w.get_transfer_results().finished_sending
        assert p.notifs == ([b"r-d:1"] * 2 if chunk_wise else [])


def test_chunk_cursors_advance_independently_after_prefix_hit():
    p = _Pushing(block_sizes={0: 4, 1: 8}, groups=2, registration=False)
    # D cached eight tokens: two blocks in group 0, one in group 1.
    reg = _registration(local_block_ids=([50, 51, 52], [60, 61]), offsets=[2, 1])
    notif = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(reg)
    p.w.nixl_wrapper.get_new_notifs.return_value = {"peer": [notif]}

    p.put(PushChunkMeta(XFER, ([10, 11, 12, 13], [20, 21]), 13, 18))
    p.step()
    p.w.nixl_wrapper.get_new_notifs.return_value = {}
    assert p.writes == [([[12], []], [[50], []])]

    # Both open blocks fill without allocating any new ones.
    p.put(PushChunkMeta(XFER, None, 16, 18))
    p.step()
    assert p.writes[1:] == [([[13], [21]], [[51], [60]])]

    p.put(([10, 11, 12, 13, 14], [20, 21, 22]))
    p.step()
    assert p.writes[2:] == [([[14], [22]], [[52], [61]])]
    p.land()
    assert p.notifs == [b"r-d:1"] * 2


def test_registration_arriving_after_the_chunks():
    p = _Pushing(registration=False)
    p.put(FIRST)
    assert p.step()  # Poll for the registration.
    assert p.writes == []

    # D registers under the transfer id P knows, whatever its request id is.
    reg = _registration(request_id="r")
    notif = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(reg)
    p.w.nixl_wrapper.get_new_notifs.return_value = {"peer": [notif]}
    p.step()
    assert p.writes == [([[11]], [[50]])]
    # A duplicate registration stays pending rather than starting a second WRITE.
    assert not p.w._pending_d_registrations
    p.step()
    assert XFER in p.w._pending_d_registrations
    assert len(p.writes) == 1


def test_registration_matches_by_transfer_id_despite_different_request_ids():
    p = _Pushing(registration=False)
    base = "cmpl-12345678-aaaa-bbbb-cccc-1234567890ab-0"
    p.w._reqs_to_process.add(f"{base}-aaaaaaaa")
    p.w._queued_push_items.append((None, {f"{base}-aaaaaaaa": FIRST}))
    p.step()
    reg = _registration(request_id=f"{base}-bbbbbbbb")
    p.w.nixl_wrapper.get_new_notifs.return_value = {
        "peer": [PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(reg)]
    }
    p.step()
    assert p.writes == [([[11]], [[50]])]


def test_chunks_wait_for_their_device_event_in_order():
    p = _Pushing()
    first, last = _Event(), _Event()
    p.put(FIRST, first)
    p.put(LAST, last)
    p.put(FINISHED)
    last.done = True  # the later event cannot overtake the earlier one
    assert p.step()  # Poll for the head event even though the later event is ready.
    assert p.writes == [] and not p.w._push_generators

    first.done = True
    p.step()
    # Both chunks are known now: their blocks go out together.
    assert [w[0] for w in p.writes] == [[[11, 12, 13, 14]]]
    assert not p.w._queued_push_items


def test_new_push_accepts_later_chunks_from_the_same_step():
    p = _Pushing()
    p.put(FIRST)
    p.put(LAST)

    p.step()

    assert p.writes == [([[11, 12, 13, 14]], [[50, 51, 52, 53]])]


def test_wait_for_save_queues_chunks_behind_their_event():
    p = _Pushing()
    meta = NixlConnectorMetadata()
    meta.push_chunks["r"] = FIRST
    event = _Event()
    p.w._push_writer_wake.clear()

    with (
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker."
            "current_platform.device_type",
            "cuda",
        ),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker.torch.Event",
            return_value=event,
        ),
    ):
        p.w.wait_for_save(meta)

    # The batch owns a copy of this step's chunks and waits on the event.
    assert list(p.w._queued_push_items) == [(event, {"r": FIRST})]
    assert p.w._push_writer_wake.is_set()
    meta.push_chunks.clear()
    assert p.w._queued_push_items[0][1] == {"r": FIRST}


def test_wait_for_save_ignores_chunks_without_chunk_wise_groups():
    p = _Pushing(block_sizes={})
    meta = NixlConnectorMetadata()
    meta.push_chunks["r"] = FIRST
    p.w._push_writer_wake.clear()

    p.w.wait_for_save(meta)

    assert not p.w._queued_push_items
    assert not p.w._push_writer_wake.is_set()


def test_failed_event_query_never_sends_the_chunk():
    p = _Pushing()
    broken = MagicMock()
    broken.query.side_effect = RuntimeError("device lost")
    p.put(FIRST, broken)
    p.step()
    assert p.writes == []
    # Abort precedes registration matching; D falls back to its timeout.
    assert not p.notifs
    assert not p.w._finished_pushes  # reported once the request is finished
    p.put(FINISHED)
    p.step()
    assert p.w._finished_pushes == {"r"}


def test_failed_event_query_aborts_the_whole_batch():
    p = _Pushing()
    p.w._reqs_to_process.add("r2")
    p.w._pending_d_registrations["xfer-1"] = _registration(request_id="r2-d")
    r2_chunk = PushChunkMeta("xfer-1", ([20],), 4, 8)
    broken = MagicMock()
    broken.query.side_effect = RuntimeError("device lost")
    p.w._queued_push_items.append((broken, {"r": FIRST, "r2": r2_chunk}))

    p.step()

    assert broken.query.call_count == 1
    assert p.writes == []
    assert set(p.w._push_generators) == {"r", "r2"}
    assert not p.notifs  # Neither request matched its registration before abort.


def test_hybrid_model_pushes_other_groups_whole_when_finished():
    p = _Pushing(groups=2, block_sizes={0: BLOCK})
    p.w._pending_d_registrations[XFER] = _registration(
        local_block_ids=([50, 51], [60]), offsets=[0, 0]
    )
    p.put(PushChunkMeta(XFER, ([10, 11], [90]), 8, 8))
    p.step()
    assert p.writes == [([[10, 11], []], [[50, 51], []])]
    p.put(([10, 11], [70]))
    p.step()
    assert p.writes[1:] == [([[], [70]], [[], [60]])]
    p.land()
    assert p.w._finished_pushes == {"r"}


def test_preemption_falls_back_to_a_whole_write_after_old_writes_land():
    p = _Pushing()
    p.w._pending_d_registrations[XFER] = _registration(
        local_block_ids=([50, 51, 52],), offsets=[0]
    )
    p.put(PushChunkMeta(XFER, ([10, 11, 12],), 8, 12))
    p.step()
    assert p.writes == [([[10, 11]], [[50, 51]])]

    # The runner cannot reuse the old pages until the outstanding read lands.
    waiting = threading.Event()
    cond = p.w._sending_transfers_lock
    original_wait = cond.wait

    def wait(timeout=None):
        waiting.set()
        return original_wait(timeout)

    with patch.object(cond, "wait", wait):
        fence = threading.Thread(target=p.w.drain_preempted_chunks, args=({"r"},))
        fence.start()
        assert waiting.wait(timeout=5)
        assert fence.is_alive()
        p.land()
        fence.join(timeout=5)
        assert not fence.is_alive()

    # Old queued chunks and the resumed request cannot submit stale reads.
    p.put(PushChunkMeta(XFER, ([20, 21, 22],), 4, 12))
    p.step()
    assert len(p.writes) == 1
    p.put(([20, 21, 22],))
    p.step()
    assert p.writes[1:] == [([[20, 21, 22]], [[50, 51, 52]])]
    assert p.carried == [False, True]
    p.land()
    assert not p.notifs and p.w._finished_pushes == {"r"}


# ----------------------------------------------------------------- #
#  Writer: single-WRITE push, failures, release                      #
# ----------------------------------------------------------------- #


def test_request_pushed_whole_has_its_single_write_carry_the_notif():
    """The community path, unchanged: one WRITE, the notif rides on it."""
    p = _Pushing()
    p.w._pending_d_registrations[XFER] = _registration(
        local_block_ids=([50, 51, 52],), offsets=[0]
    )
    p.put(([10, 11, 12],))
    p.step()
    assert p.writes == [([[10, 11, 12]], [[50, 51, 52]])]
    assert p.carried == [True]
    p.land()
    # The WRITE carried it: nothing is sent on its own.
    assert p.notifs == []
    assert p.w._finished_pushes == {"r"}


def test_in_flight_chunk_keeps_the_notif_off_the_final_write():
    """A chunk still on the wire: the round that completes the request must not
    carry the notif, or D could learn the push is done before that chunk
    lands."""
    p = _Pushing()  # group 0 is chunk-wise, BLOCK tokens per block
    p.w._pending_d_registrations[XFER] = _registration(
        local_block_ids=([50, 51, 52],), offsets=[0]
    )
    p.put(PushChunkMeta(XFER, ([10, 11],), 8, 12))
    p.step()
    # Two of three blocks are computed: this round leaves one behind, so it
    # cannot carry the notif.
    assert p.carried == [False]
    p.put(([10, 11, 12],))
    p.step()
    # Even without a last chunk event, finish must send the missing tail.
    assert p.writes[-1] == ([[12]], [[52]])
    assert p.carried == [False, False]
    p.land()
    assert p.notifs == [b"r-d:1", b"r-d:1"]


@pytest.mark.parametrize("finish_after_last_write", [False, True])
def test_chunk_wise_notifies_separately_even_if_earlier_chunks_landed(
    finish_after_last_write,
):
    p = _Pushing()
    p.put(FIRST)
    p.step()
    assert p.carried == [False]
    p.land()
    p.put(LAST)
    if finish_after_last_write:
        p.step()
        p.land()
        # All chunks have landed, but the final table hasn't arrived.
        assert not p.notifs and not p.w._finished_pushes
    p.put(FINISHED)
    p.step()
    assert p.writes[1:] == [([[12, 13, 14]], [[51, 52, 53]])]
    assert p.carried == [False, False]
    if not finish_after_last_write:
        assert not p.notifs
        p.land()
    assert p.w._finished_pushes == {"r"}
    assert p.notifs == [b"r-d:1"] * 2


def test_missing_final_block_fails_instead_of_notifying_success():
    p = _Pushing()
    p.put(FIRST)
    p.step()
    p.put(([10, 11],))  # The registered suffix needs blocks through index 4.
    p.step()
    assert not p.notifs  # The earlier WRITE still owns D's memory.
    p.land()
    assert p.notifs == [PUSH_FAIL_NOTIF_PREFIX + b"r-d:1"] * 2
    assert p.w._finished_pushes == {"r"}


def test_drained_failure_is_reported_once():
    p = _Pushing()
    p.put(FIRST)
    p.step()
    p.failing.add(100)
    p.land()  # The WRITE fails: D is told; P reports once the request is finished.
    assert not p.w._finished_pushes
    p.put(FINISHED)
    p.step()
    assert p.w._finished_pushes == {"r"}

    with patch.object(
        NixlBaseConnectorWorker,
        "get_transfer_results",
        side_effect=KVConnectorTransferResults,
    ):
        assert p.w.get_transfer_results().finished_sending == {"r"}
        assert not p.w.get_transfer_results().finished_sending
    p.step()
    assert not p.w._finished_pushes
    assert "r" not in p.w._push_generators


def test_cancelling_a_failed_push_expires_its_lease():
    """Cancellation still expires the lease after the push was reported."""
    p = _Pushing()
    p.put(FIRST)
    p.step()
    p.failing.add(100)
    p.land()
    assert not p.w._finished_pushes
    meta = NixlConnectorMetadata()
    meta.push_cancelled_reqs.add("r")
    p.w.start_load_kv(meta)
    p.step()
    assert p.w._finished_pushes == {"r"}
    assert p.w._reqs_to_send["r"] <= time.perf_counter()


def test_late_event_failure_keeps_a_failed_push_parked():
    p = _Pushing()
    p.put(FIRST)
    p.step()
    p.failing.add(100)
    p.land()
    assert "r" in p.w._push_generators

    broken = MagicMock()
    broken.query.side_effect = RuntimeError("device lost")
    p.put(LAST, broken)
    p.step()
    # The failed push swallowed the late failure without restarting or
    # duplicating its terminal report.
    assert "r" in p.w._push_generators
    assert not p.w._finished_pushes
    assert len(p.writes) == 1


def test_failed_write_tells_d_and_reports_after_draining():
    p = _Pushing()
    p.put(FIRST)
    p.step()
    p.failing.add(100)
    p.land()
    assert not p.w._finished_pushes
    assert not p.w._inflight_pushes
    # D is told once, by every rank, that the push failed.
    assert p.notifs == [PUSH_FAIL_NOTIF_PREFIX + b"r-d:1"] * 2
    p.put(LAST)
    p.put(FINISHED)
    p.step()
    assert len(p.writes) == 1 and len(p.notifs) == 2
    assert p.w._finished_pushes == {"r"}


def test_failed_handshake_abandons_the_push():
    p = _Pushing()
    p.w._remote_agents = {}  # the handshake never completed
    p.handshake = fut = MagicMock()
    fut.done.return_value = False
    p.put(FIRST)
    p.step()
    assert p.writes == [] and not p.w._finished_pushes
    # The writer is woken once the handshake resolves, here with an error.
    fut.add_done_callback.call_args.args[0](fut)
    assert p.w._push_writer_wake.is_set()
    fut.done.return_value = True
    fut.result.side_effect = RuntimeError("boom")
    p.step()
    assert not p.w._finished_pushes
    assert p.writes == []
    cast(MagicMock, p.w._log_failure).assert_called_once()
    # D was never reached, so it cannot be told either.
    p.w.nixl_wrapper.send_notif.assert_not_called()
    p.put(FINISHED)
    p.step()
    assert p.w._finished_pushes == {"r"}


def test_released_request_waits_for_its_writes_then_goes():
    p = _Pushing()
    p.put(FIRST)
    p.step()
    p.w._reqs_to_process.discard("r")
    p.step()
    assert not p.w._finished_pushes and p.w._inflight_pushes
    assert p.notifs == []  # a WRITE still reads the blocks
    p.land()
    assert "r" not in p.w._push_generators and not p.w._inflight_pushes
    # Released unfinished, D gets no KV: it is told, once the WRITEs are over.
    assert p.notifs == [PUSH_FAIL_NOTIF_PREFIX + b"r-d:1"] * 2


def test_released_request_with_nothing_in_flight_tells_d_at_once():
    p = _Pushing()
    p.put(FIRST)
    p.step()
    p.land()
    p.w._reqs_to_process.discard("r")
    p.step()
    assert "r" not in p.w._push_generators
    assert p.notifs == [PUSH_FAIL_NOTIF_PREFIX + b"r-d:1"] * 2


def test_completed_request_released_tells_d_nothing_more():
    p = _Pushing()
    p.put(FIRST)
    p.put(LAST)
    p.put(FINISHED)
    p.step()
    p.land()
    assert p.w._finished_pushes == {"r"}
    notifs = list(p.notifs)
    p.w._reqs_to_process.discard("r")
    p.step()
    assert "r" not in p.w._push_generators and p.notifs == notifs


def test_lease_expired_request_gets_no_new_writes():
    p = _Pushing()
    p.w._submit_blocks_for_req = p.real_xfer
    p.w._reqs_to_send["r"] = time.perf_counter() - 1
    p.put(FIRST)
    p.step()
    assert p.writes == []
    assert p.notifs == [PUSH_FAIL_NOTIF_PREFIX + b"r-d:1"] * 2
    assert p.w._finished_pushes == {"r"}


@pytest.mark.parametrize("ready_at", ["before_abort", "with_abort", "after_abort"])
def test_abort_discards_queued_chunks_but_drains_submitted_writes(ready_at):
    p = _Pushing()
    submitted = ready_at == "before_abort"
    event = _Event(submitted)
    p.put(FIRST, event)
    p.step()
    assert len(p.writes) == int(submitted)

    meta = NixlConnectorMetadata()
    event.done |= ready_at == "with_abort"
    meta.push_cancelled_reqs.add("r")
    with patch.object(p.w, "_send_heartbeats"), patch.object(p.w, "_step_housekeeping"):
        p.w.start_load_kv(meta)
    p.step()
    event.done = True
    p.put(LAST)
    p.step()
    if submitted:
        assert not p.w._finished_pushes and not p.notifs
        p.land()
    assert p.w._finished_pushes == {"r"}
    # Only a push that submitted before abort matched D's registration.
    expected_notifs = [PUSH_FAIL_NOTIF_PREFIX + b"r-d:1"] * 2 if submitted else []
    assert p.notifs == expected_notifs
    assert len(p.writes) == int(submitted)
    # Once drained, the terminal report lets the scheduler reclaim the blocks.
    with patch.object(
        NixlBaseConnectorWorker,
        "get_transfer_results",
        side_effect=KVConnectorTransferResults,
    ):
        assert p.w.get_transfer_results().finished_sending == {"r"}
        assert not p.w.get_transfer_results().finished_sending
    p.step()
    assert not p.w._push_generators


def test_repeated_cancel_during_drain_waits_for_every_write():
    p = _Pushing()
    p.put(FIRST)
    p.step()
    p.put(LAST)
    p.step()

    meta = NixlConnectorMetadata()
    meta.push_cancelled_reqs.add("r")
    for _ in range(2):
        p.w.start_load_kv(meta)
        assert p.step()  # Keep polling even when cancelled again during drain.

    p.land(101)
    p.w.start_load_kv(NixlConnectorMetadata())  # Run the lease reaper.
    assert not p.w._expired_send_reqs and not p.w._finished_pushes
    assert not p.notifs
    p.land(100)
    assert p.notifs == [PUSH_FAIL_NOTIF_PREFIX + b"r-d:1"] * 2
    assert p.w._finished_pushes == {"r"}


def test_request_finished_without_chunks_is_pushed_whole():
    p = _Pushing(block_sizes={})  # no chunk-wise group at all
    p.w._pending_d_registrations[XFER] = _registration(local_block_ids=([50, 51],))
    p.put(([10, 11],))
    p.step()
    assert p.writes == [([[10, 11]], [[50, 51]])]


# ----------------------------------------------------------------- #
#  D side: a failed push ends the receive                            #
# ----------------------------------------------------------------- #


@pytest.mark.parametrize("failing_first", [True, False])
def test_d_fails_the_receive_once_every_producer_rank_reported(failing_first):
    w = _StubWriterWorker.fresh()
    w._recving_metadata["r-d"] = MagicMock(pp_size=1)
    w._recving_metadata["r-d"].remote = MagicMock(engine_id="prefill-engine")
    w._push_senders["prefill-engine"] = {0: 2}
    ok, fail = b"r-d:2", PUSH_FAIL_NOTIF_PREFIX + b"r-d:2"
    first, second = (fail, ok) if failing_first else (ok, fail)

    w._pending_format_notifs.put(first)
    w._get_new_notifs()
    # One of the two producer ranks may still be WRITing.
    assert w._failed_recv_reqs.empty() and "r-d" not in w._recving_transfers

    w._pending_format_notifs.put(second)
    w._get_new_notifs()
    assert w._failed_recv_reqs.get_nowait() == "r-d"
    assert "r-d" not in w._recving_transfers
    assert not w._push_failed_recvs


def test_shutdown_leaves_handles_of_a_writer_that_did_not_stop():
    p = _Pushing()
    p.put(FIRST)
    p.step()
    w = p.w
    w._push_writer_thread = MagicMock()
    w._push_writer_thread.is_alive.return_value = True
    with patch.object(NixlBaseConnectorWorker, "shutdown"):
        w.shutdown()
    w.nixl_wrapper.release_xfer_handle.assert_not_called()


# ----------------------------------------------------------------- #
#  Scheduler                                                         #
# ----------------------------------------------------------------- #


def _chunk_scheduler():
    sched = make_nixl_push_scheduler()
    _stub_sw_clipping(sched)
    sched._chunk_wise_push_enabled = True
    return sched


def _scheduled(new=(), cached=(), tokens=None):
    out = MagicMock(preempted_req_ids=set())
    out.scheduled_new_reqs = [
        SimpleNamespace(req_id=req_id, block_ids=block_ids) for req_id, block_ids in new
    ]
    out.scheduled_cached_reqs = SimpleNamespace(
        req_ids=[req_id for req_id, _ in cached],
        new_block_ids=[block_ids for _, block_ids in cached],
    )
    out.num_scheduled_tokens = tokens or {}
    return out


def _build_meta(sched, scheduler_output):
    with patch.object(
        sched.__class__.__mro__[1],
        "build_connector_meta",
        return_value=NixlConnectorMetadata(),
    ):
        return sched.build_connector_meta(scheduler_output)


def test_scheduler_ships_each_prefill_chunk_to_the_workers():
    sched = _chunk_scheduler()
    request = MagicMock(num_computed_tokens=0, num_prompt_tokens=18)
    request.request_id = "r"
    request.kv_transfer_params = {"do_remote_decode": True, "transfer_id": XFER}
    sched.update_state_after_alloc(request, _BlocksMock(([10, 11, 12],)), 0)
    assert "r" in sched._chunk_push_reqs

    meta = _build_meta(sched, _scheduled(new=[("r", ([10, 11, 12],))], tokens={"r": 9}))
    assert meta.push_chunks["r"] == PushChunkMeta(XFER, ([10, 11, 12],), 9, 18)

    request.num_computed_tokens = 9
    meta = _build_meta(sched, _scheduled(cached=[("r", ([13, 14],))], tokens={"r": 9}))
    # The prefill is complete, nothing is left to chunk.
    assert meta.push_chunks["r"] == PushChunkMeta(XFER, ([13, 14],), 18, 18)
    request.num_computed_tokens = 18
    meta = _build_meta(sched, _scheduled(cached=[("r", None)], tokens={"r": 1}))
    assert not meta.push_chunks


def test_scheduler_ships_all_groups_for_worker_side_filtering():
    sched = _chunk_scheduler()
    sched.kv_cache_config = make_kv_cache_config(block_size=16, swa_enabled=True)
    request = MagicMock(num_computed_tokens=0, num_prompt_tokens=18)
    request.request_id = "r"
    request.kv_transfer_params = {"do_remote_decode": True, "transfer_id": XFER}
    sched.update_state_after_alloc(request, _BlocksMock(([10], [20])), 0)

    meta = _build_meta(sched, _scheduled(new=[("r", ([10], [20]))], tokens={"r": 9}))

    assert meta.push_chunks["r"].new_block_ids == ([10], [20])


def test_scheduler_ignores_requests_that_are_not_prefilling_here():
    sched = _chunk_scheduler()
    meta = _build_meta(sched, _scheduled(new=[("other", ([1],))], tokens={"other": 4}))
    assert meta.push_chunks == {}


def test_scheduler_does_not_chunk_a_request_without_transfer_id():
    sched = _chunk_scheduler()
    request = MagicMock(num_computed_tokens=0, num_prompt_tokens=18)
    request.request_id = "r"
    request.kv_transfer_params = {"do_remote_decode": True}
    sched.update_state_after_alloc(request, _BlocksMock(([10, 11, 12],)), 0)

    assert "r" not in sched._chunk_push_reqs
    meta = _build_meta(sched, _scheduled(new=[("r", ([10, 11, 12],))], tokens={"r": 9}))
    assert not meta.push_chunks


@pytest.mark.parametrize("pcp,dcp", [(2, 1), (1, 2), (2, 2)])
def test_context_parallel_chunk_push(pcp, dcp):
    cfg = create_vllm_config(
        kv_connector="NixlPushConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={"chunk_wise_push": True},
        max_num_batched_tokens=48,
    )
    assert cfg.kv_transfer_config is not None
    cfg.kv_transfer_config.kv_buffer_device = "cuda"
    cfg.parallel_config.tensor_parallel_size = 2 // pcp
    cfg.parallel_config.prefill_context_parallel_size = pcp
    cfg.parallel_config.decode_context_parallel_size = dcp
    span = 16 * dcp
    sched = create_scheduler(cfg, scheduler_block_size=span, hash_block_size=span)
    req = create_request(num_tokens=96, block_size=span, do_remote_decode=True)
    assert req.kv_transfer_params is not None
    req.kv_transfer_params["transfer_id"] = XFER
    sched.add_request(req)
    first = sched.schedule()
    meta = first.kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    assert req.request_id in meta.push_chunks

    # At 48 tokens DCP=2 has allocated two blocks but filled only the first.
    sizes = _chunk_block_sizes(cfg, sched.kv_cache_manager.kv_cache_config)
    source = sched.kv_cache_manager.get_block_ids(req.request_id)[0]
    remote = list(range(50, 50 + 96 // span))
    for rank in range(2):
        p = _Pushing(block_sizes=sizes)
        p.w.pcp_rank = rank if pcp > 1 else 0
        p.w.pcp_dcp_sharded = pcp > 1 and dcp > 1
        p.w.dcp_size = dcp
        p.w._pending_d_registrations[XFER] = _registration(
            local_block_ids=(remote,), offsets=[0]
        )
        p.w.start_load_kv(meta)
        with patch.object(torch, "Event", return_value=_Event(done=True)):
            p.w.wait_for_save(meta)
        p.step()
        if pcp > 1 and dcp == 1 and rank == 1:
            assert not p.writes  # Only PCP rank zero writes replicated KV.
        else:
            n = 48 // span
            assert p.writes == [([source[:n]], [remote[:n]])]

    sched.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
    cancel = sched.schedule().kv_connector_metadata
    assert isinstance(cancel, NixlConnectorMetadata)
    assert cancel.push_cancelled_reqs == {req.request_id}


def test_aborted_request_with_chunks_pushed_keeps_its_blocks_under_a_lease():
    sched = _chunk_scheduler()
    request = _make_request(request_id="r", is_d_side=False, finished=False)
    request.status = RequestStatus.FINISHED_ABORTED

    sched.update_state_after_alloc(request, _BlocksMock(([20, 21],)), 0)
    delay, params = sched.request_finished(request, ([20, 21],))

    # No block table or artificial expiration: cancel by request ID alone.
    assert delay is True and params is None
    assert not sched._reqs_need_send
    meta = _build_meta(sched, _scheduled())
    assert meta.push_finished_blocks == {}
    assert meta.push_cancelled_reqs == {"r"}
    assert not sched._newly_cancelled_push_reqs
    assert sched.has_pending_push_work()
    assert "r" not in sched._reqs_not_processed
    assert "r" not in sched._chunk_push_reqs


def test_aborted_chunk_request_without_block_ids_frees_its_blocks():
    sched = _chunk_scheduler()
    request = _make_request(request_id="r", is_d_side=False, finished=False)
    request.status = RequestStatus.FINISHED_ABORTED
    sched.update_state_after_alloc(request, _BlocksMock(([],)), 0)
    assert "r" in sched._chunk_push_reqs

    delay, params = sched.request_finished(request, ([],))

    assert delay is False and params is None
    assert "r" in sched._reqs_not_processed
    assert not sched._newly_cancelled_push_reqs


def test_aborted_request_without_chunks_pushed_frees_its_blocks():
    sched = _chunk_scheduler()
    request = _make_request(request_id="r", is_d_side=False, finished=False)
    request.status = RequestStatus.FINISHED_ABORTED

    delay, params = sched.request_finished(request, ([20, 21],))

    assert delay is False and params is None
    assert "r" in sched._reqs_not_processed
    assert "r" not in sched._reqs_need_send


def test_dcp_registration_skips_one_sharded_prefix_block():
    cfg = create_vllm_config(kv_connector="NixlPushConnector", kv_role="kv_consumer")
    cfg.parallel_config.tensor_parallel_size = 2
    cfg.parallel_config.decode_context_parallel_size = 2
    sched = create_scheduler(cfg, scheduler_block_size=32, hash_block_size=32)
    cached = create_request(
        num_tokens=32, common_prefix_len=32, block_size=32, max_tokens=1
    )
    sched.add_request(cached)
    sched.update_from_output(sched.schedule(), create_model_runner_output([cached]))

    req = create_request(
        num_tokens=64, common_prefix_len=32, block_size=32, do_remote_prefill=True
    )
    assert req.kv_transfer_params is not None
    req.kv_transfer_params.update(transfer_id=XFER, tp_size=2, dcp_size=2)
    sched.add_request(req)
    meta = sched.schedule().kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    reg = meta.push_registrations[req.request_id]
    assert reg["local_block_offsets"] == [1]
    assert len(reg["local_block_ids"][0]) == 1


def test_d_registration_tells_p_how_many_blocks_d_already_holds():
    sched = make_nixl_push_scheduler()
    sched.kv_cache_config = make_kv_cache_config(16, swa_enabled=True)
    sched._is_hma_required = True
    sched.blocks_per_sw = [0, 1]
    sched._ssm_spec_blocks = (None, None)
    blocks = KVCacheBlocks(
        (
            [KVCacheBlock(1, block_hash=b"h"), KVCacheBlock(2)],
            [KVCacheBlock(0, is_null=True), KVCacheBlock(3), KVCacheBlock(4)],
        )
    )
    sched.update_state_after_alloc(_make_request(request_id="r"), blocks, 48)

    reg = sched._push_pending_registrations["r"]
    # Only the dense group's offset is used. The SWA group still registers
    # just its in-window tail, not its null padding or its clipped block.
    assert reg["local_block_offsets"][0] == 1
    # The SWA group has no positional offset: its registration is clipped state.
    assert reg["local_block_offsets"][1] is None
    assert reg["local_block_ids"] == ([2], [4])


# ----------------------------------------------------------------- #
#  Which groups are pushed chunk by chunk                            #
# ----------------------------------------------------------------- #


def _vllm_config(enabled=True, device="cuda"):
    transfer = SimpleNamespace(
        kv_buffer_device=device,
        get_from_extra_config=lambda key, default: (
            enabled if key == "chunk_wise_push" else default
        ),
    )
    return SimpleNamespace(
        kv_transfer_config=transfer,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        cache_config=SimpleNamespace(kv_cache_host_pinned=False),
    )


def _chunk_block_sizes(vllm_config, cache_config):
    with patch.object(NixlBaseConnectorWorker, "__init__", return_value=None):
        worker = _StubWriterWorker(vllm_config, "engine", cache_config)
    return worker._chunk_group_block_sizes


def test_chunk_wise_push_is_off_unless_enabled():
    config = make_kv_cache_config(block_size=16)
    assert _chunk_block_sizes(_vllm_config(enabled=False), config) == {}
    assert _chunk_block_sizes(_vllm_config(), config) == {0: 16}


def test_only_full_attention_groups_are_pushed_chunk_by_chunk():
    config = make_kv_cache_config(block_size=16, swa_enabled=True)
    assert _chunk_block_sizes(_vllm_config(), config) == {0: 16}


def _group(
    manager_cls,
    block_size,
    tokens_per_state,
    *,
    role=KVCacheGroupRole.DEFAULT,
    host_resident=False,
):
    spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        tokens_per_state=tokens_per_state,
    )
    return SimpleNamespace(
        role=role,
        host_resident=host_resident,
        manager_cls=manager_cls,
        block_size=block_size,
        dcp_sharded=spec.dcp_sharded,
        kv_cache_specs={"layer": spec},
    )


def test_compressed_groups_are_pushed_chunk_by_chunk():
    # DeepSeek-V4 layout: sliding-window groups and a state buffer are pushed
    # when the request finishes; compressed full-attention groups per chunk.
    config = SimpleNamespace(
        transfer_groups=(
            _group(SlidingWindowManager, 32, 1),
            _group(FullAttentionManager, 64, 4),
            _group(FullAttentionManager, 64, 1),
            _group(CircularBufferManager, 8, 1),
        )
    )
    assert _chunk_block_sizes(_vllm_config(), config) == {1: 64, 2: 64}


def test_state_straddling_a_block_is_not_pushed_chunk_by_chunk():
    config = SimpleNamespace(transfer_groups=(_group(FullAttentionManager, 64, 128),))
    assert _chunk_block_sizes(_vllm_config(), config) == {}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"role": KVCacheGroupRole.HISPARSE_INDEXER},
        {"host_resident": True},
    ],
    ids=["indexer", "host-resident"],
)
def test_non_default_or_host_resident_groups_are_not_pushed_chunk_by_chunk(kwargs):
    config = SimpleNamespace(
        transfer_groups=(_group(FullAttentionManager, 16, 1, **kwargs),)
    )
    assert _chunk_block_sizes(_vllm_config(), config) == {}


def test_cpu_buffer_falls_back_to_whole_request_push():
    config = make_kv_cache_config(block_size=16)
    assert _chunk_block_sizes(_vllm_config(device="cpu"), config) == {}
