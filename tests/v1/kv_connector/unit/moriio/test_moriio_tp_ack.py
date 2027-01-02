# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import queue
import socket
import subprocess
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import zmq

from tests.utils import spawn_new_process_for_each_test
from vllm.distributed.kv_transfer.kv_connector.v1.moriio import (
    moriio_common,
    moriio_engine,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    HandshakeError,
    MoRIIOConnectorMetadata,
    MoRIIOMode,
    MoRIIOTransferAck,
    TransferError,
    zmq_ctx,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector import (
    MoRIIOConnector,
    MoRIIOConnectorWorker,
    get_moriio_expected_ack_count,
    get_moriio_remote_tp_rank,
    resolve_moriio_transfer_ack,
    validate_moriio_heterogeneous_tp_kv_heads,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
    MoRIIOWrapper,
)
from vllm.utils.network_utils import make_zmq_path


@pytest.mark.cpu_test
@pytest.mark.timeout(10)
def test_notify_listener_bind_failure_reaches_caller():
    """A notification bind failure must stop startup, not just its thread."""
    wrapper = MoRIIOWrapper()

    with socket.socket() as occupied_port:
        occupied_port.bind(("", 0))
        occupied_port.listen()
        wrapper.notify_port = occupied_port.getsockname()[1]

        try:
            with pytest.raises(HandshakeError, match="Address already in use"):
                wrapper.async_wait_reqid()
        finally:
            # Hold the port until the listener has attempted to bind.
            if wrapper.notify_thread is not None:
                wrapper.notify_thread.join(timeout=5)
                assert not wrapper.notify_thread.is_alive()

    assert wrapper.notify_thread is None


@pytest.mark.cpu_test
def test_notify_listener_exit_before_ready_reaches_caller():
    """A listener that exits without a startup result must not hang its caller."""
    script = """
from unittest.mock import patch

import zmq

from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    HandshakeError,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
    MoRIIOWrapper,
)

def exit_context(*args, **kwargs):
    print("EXIT_BEFORE_STARTUP_RESULT", flush=True)
    raise SystemExit("injected ZeroMQ initialization exit")

wrapper = MoRIIOWrapper()
wrapper.notify_port = 0
with patch.object(zmq, "Context", side_effect=exit_context):
    try:
        wrapper.async_wait_reqid()
    except HandshakeError as error:
        assert "exited before reporting startup status" in str(error), str(error)
    else:
        raise AssertionError("Startup returned without reporting listener exit")
assert wrapper.notify_thread is None
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired as error:
        output = (error.stdout or b"").decode(errors="replace")
        assert "EXIT_BEFORE_STARTUP_RESULT" in output, output
        pytest.fail("Listener exited, but startup did not report it before timeout")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "EXIT_BEFORE_STARTUP_RESULT" in result.stdout


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _port_is_bound(port: int) -> bool:
    with socket.socket() as sock:
        try:
            sock.bind(("", port))
        except OSError:
            return True
        return False


@pytest.mark.cpu_test
@pytest.mark.timeout(30)
@spawn_new_process_for_each_test
def test_notify_listener_retry_after_bind_failure_starts_listener():
    """A failed start must not make later calls a no-op: on main,
    `notify_thread` stayed set and every later call skipped the listener."""
    wrapper = MoRIIOWrapper()
    with socket.socket() as occupied_port:
        occupied_port.bind(("", 0))
        occupied_port.listen()
        wrapper.notify_port = occupied_port.getsockname()[1]
        with pytest.raises(HandshakeError):
            wrapper.async_wait_reqid()

    wrapper.notify_port = _free_port()
    wrapper.async_wait_reqid()

    assert wrapper.notify_thread is not None
    assert wrapper.notify_thread.is_alive()
    assert _port_is_bound(wrapper.notify_port)


@pytest.mark.cpu_test
@pytest.mark.timeout(30)
@spawn_new_process_for_each_test
def test_notify_listener_is_bound_and_receives_when_startup_returns():
    """On main the bind happened after async_wait_reqid returned; it must be
    done by then, and the listener must still deliver messages."""
    wrapper = MoRIIOWrapper()
    wrapper.notify_port = _free_port()
    got_message = threading.Event()
    received: list[bytes] = []

    def _record(msg: bytes):
        received.append(msg)
        got_message.set()

    wrapper._forward_to_stages = lambda _msg: None  # type: ignore[method-assign]
    wrapper._handle_message = _record  # type: ignore[method-assign]
    wrapper.async_wait_reqid()
    assert _port_is_bound(wrapper.notify_port)

    first = wrapper.notify_thread
    # start_load_kv calls this every step; it must keep the running listener.
    wrapper.async_wait_reqid()
    assert wrapper.notify_thread is first

    path = make_zmq_path("tcp", "127.0.0.1", wrapper.notify_port)
    with zmq_ctx(zmq.DEALER, path) as sock:
        sock.send(b"transfer-1")
        assert got_message.wait(5)
    assert received == [b"transfer-1"]


def test_remote_tp_rank_same_tp_maps_to_self():
    assert [get_moriio_remote_tp_rank(rank, 4, 4) for rank in range(4)] == [
        0,
        1,
        2,
        3,
    ]


def test_remote_tp_rank_p4_d8_floor_maps_decode_to_prefill():
    assert [get_moriio_remote_tp_rank(rank, 8, 4) for rank in range(8)] == [
        0,
        0,
        1,
        1,
        2,
        2,
        3,
        3,
    ]


def test_remote_tp_rank_p8_d4_maps_to_first_prefill_rank_per_pair():
    assert [get_moriio_remote_tp_rank(rank, 4, 8) for rank in range(4)] == [
        0,
        2,
        4,
        6,
    ]


@pytest.mark.parametrize(
    ("local_tp_rank", "local_tp_size", "remote_tp_size"),
    [
        (0, 6, 4),
        (0, 4, 6),
    ],
)
def test_remote_tp_rank_invalid_non_multiple_tp_raises(
    local_tp_rank: int, local_tp_size: int, remote_tp_size: int
):
    with pytest.raises(ValueError, match="multiple"):
        get_moriio_remote_tp_rank(local_tp_rank, local_tp_size, remote_tp_size)


@pytest.mark.parametrize(
    ("local_tp_size", "remote_tp_size", "total_num_kv_heads"),
    [
        (4, 4, 8),
        (8, 4, 4),
        (4, 8, 4),
    ],
)
def test_heterogeneous_tp_head_guard_allows_supported_layouts(
    local_tp_size: int, remote_tp_size: int, total_num_kv_heads: int
):
    validate_moriio_heterogeneous_tp_kv_heads(
        local_tp_size,
        remote_tp_size,
        total_num_kv_heads,
        is_mla=False,
    )


def test_heterogeneous_tp_head_guard_allows_mla_layouts():
    validate_moriio_heterogeneous_tp_kv_heads(
        local_tp_size=2,
        remote_tp_size=4,
        total_num_kv_heads=4,
        is_mla=True,
    )


@pytest.mark.parametrize(
    ("local_tp_size", "remote_tp_size", "total_num_kv_heads"),
    [
        (4, 2, 4),
        (2, 4, 4),
    ],
)
def test_heterogeneous_tp_head_guard_rejects_split_kv_heads(
    local_tp_size: int, remote_tp_size: int, total_num_kv_heads: int
):
    with pytest.raises(NotImplementedError, match="replicated KV heads"):
        validate_moriio_heterogeneous_tp_kv_heads(
            local_tp_size,
            remote_tp_size,
            total_num_kv_heads,
            is_mla=False,
        )


def test_expected_ack_count_for_homogeneous_or_smaller_consumer_tp_is_one():
    assert get_moriio_expected_ack_count(4, 4) == 1
    assert get_moriio_expected_ack_count(8, 4) == 1


def test_expected_ack_count_for_decode_fan_in():
    assert get_moriio_expected_ack_count(4, 8) == 2


def test_expected_ack_count_rejects_non_multiple_fan_in():
    with pytest.raises(ValueError, match="multiple"):
        get_moriio_expected_ack_count(4, 6)


def test_plain_string_ack_is_backward_compatible_single_ack():
    notification_counts: dict[str, int] = {}
    completed_transfer_ids: set[str] = set()

    assert (
        resolve_moriio_transfer_ack(
            "tx-plain",
            producer_tp_size=4,
            live_transfer_ids={"tx-plain"},
            notification_counts=notification_counts,
            completed_transfer_ids=completed_transfer_ids,
        )
        == "tx-plain"
    )
    assert notification_counts == {}
    assert completed_transfer_ids == {"tx-plain"}


def test_structured_release_ack_waits_for_all_expected_acks():
    ack = MoRIIOTransferAck("tx-fanin", consumer_tp_size=8)
    notification_counts: dict[str, int] = {}
    completed_transfer_ids: set[str] = set()

    assert (
        resolve_moriio_transfer_ack(
            ack,
            producer_tp_size=4,
            live_transfer_ids={"tx-fanin"},
            notification_counts=notification_counts,
            completed_transfer_ids=completed_transfer_ids,
        )
        is None
    )
    assert notification_counts == {"tx-fanin": 1}
    assert completed_transfer_ids == set()

    assert (
        resolve_moriio_transfer_ack(
            ack,
            producer_tp_size=4,
            live_transfer_ids={"tx-fanin"},
            notification_counts=notification_counts,
            completed_transfer_ids=completed_transfer_ids,
        )
        == "tx-fanin"
    )
    assert notification_counts == {}
    assert completed_transfer_ids == {"tx-fanin"}


def test_duplicate_ack_after_completion_does_not_resolve_twice():
    ack = MoRIIOTransferAck("tx-dup", consumer_tp_size=8)
    notification_counts: dict[str, int] = {}
    completed_transfer_ids: set[str] = set()

    assert (
        resolve_moriio_transfer_ack(
            ack,
            producer_tp_size=4,
            live_transfer_ids={"tx-dup"},
            notification_counts=notification_counts,
            completed_transfer_ids=completed_transfer_ids,
        )
        is None
    )
    assert (
        resolve_moriio_transfer_ack(
            ack,
            producer_tp_size=4,
            live_transfer_ids={"tx-dup"},
            notification_counts=notification_counts,
            completed_transfer_ids=completed_transfer_ids,
        )
        == "tx-dup"
    )
    assert (
        resolve_moriio_transfer_ack(
            ack,
            producer_tp_size=4,
            live_transfer_ids={"tx-dup"},
            notification_counts=notification_counts,
            completed_transfer_ids=completed_transfer_ids,
        )
        is None
    )
    assert notification_counts == {}
    assert completed_transfer_ids == {"tx-dup"}


def test_ack_for_non_live_transfer_is_ignored():
    notification_counts: dict[str, int] = {}
    completed_transfer_ids: set[str] = set()

    assert (
        resolve_moriio_transfer_ack(
            MoRIIOTransferAck("tx-stale", consumer_tp_size=8),
            producer_tp_size=4,
            live_transfer_ids={"tx-live"},
            notification_counts=notification_counts,
            completed_transfer_ids=completed_transfer_ids,
        )
        is None
    )
    assert notification_counts == {}
    assert completed_transfer_ids == set()


def test_worker_get_finished_counts_structured_release_fan_in():
    class FakeWrapper:
        def __init__(self):
            self.batches = [
                [MoRIIOTransferAck("tx-fanin", consumer_tp_size=8)],
                [MoRIIOTransferAck("tx-fanin", consumer_tp_size=8)],
            ]

        def pop_finished_req_ids(self):
            return self.batches.pop(0)

        def shutdown(self):
            pass

    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker.is_producer = True
    worker.mode = MoRIIOMode.READ
    worker.world_size = 4
    worker.moriio_wrapper = FakeWrapper()
    worker.transfer_id_to_request_id = {"tx-fanin": "req-fanin"}
    worker._consumer_notification_counts = {}
    worker._completed_consumer_notifications = set()
    worker._completed_notification_owners = {}
    worker._pending_unmapped_acks = []

    assert worker.get_finished() == (set(), set())
    assert worker._consumer_notification_counts == {"tx-fanin": 1}

    assert worker.get_finished() == ({"req-fanin"}, set())
    assert worker._consumer_notification_counts == {}
    assert worker._completed_consumer_notifications == {"tx-fanin"}


@pytest.mark.parametrize("exit_kind", ["killed", "eof"])
def test_worker_reports_unexpected_heartbeat_exit(exit_kind):
    from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_heartbeat import (
        MoRIIOHeartbeat,
    )

    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker.is_producer = True
    worker.mode = MoRIIOMode.READ
    worker.moriio_wrapper = SimpleNamespace(
        pop_finished_req_ids=lambda: [],
        async_wait_reqid=lambda: None,
        shutdown=lambda: None,
    )
    worker._pending_unmapped_acks = []
    worker._consumer_notification_counts = {}
    worker._completed_consumer_notifications = set()
    worker._completed_notification_owners = {}
    worker._heartbeat = MoRIIOHeartbeat("tcp://127.0.0.1:1", {"type": "P"}, 0.02)
    process = worker._heartbeat._process
    metadata = SimpleNamespace(transfer_id_to_request_id={})
    try:
        worker.start_load_kv(metadata)
        if exit_kind == "killed":
            process.kill()
        else:
            assert process.stdin is not None
            process.stdin.close()
        returncode = process.wait(timeout=5)
        # Checked once per step, not by the (possibly polled) get_finished().
        assert worker.get_finished() == (set(), set())
        with pytest.raises(RuntimeError, match=f"heartbeat.*{returncode}"):
            worker.start_load_kv(metadata)
    finally:
        worker.shutdown()


def test_read_completion_sends_structured_release_with_consumer_tp_size():
    class DoneStatus:
        def Succeeded(self):
            return True

        def Failed(self):
            return False

    class FakeWrapper:
        def __init__(self):
            self.lock = threading.Lock()
            self.sent = []

        # Exercise the real batch verdict rather than restating it here.
        poll_transfer_batch = MoRIIOWrapper.poll_transfer_batch

        def send_notify(
            self,
            transfer_id,
            host,
            port,
            message_type=None,
            message_fields=None,
        ):
            self.sent.append((transfer_id, host, port, message_type, message_fields))

        def shutdown(self):
            pass

    wrapper = FakeWrapper()
    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker.world_size = 8
    worker.moriio_config = SimpleNamespace(recv_abort_timeout=600.0)
    worker.moriio_wrapper = wrapper
    # A layer maps to the list of reads posted for it (a KDA layer posts two).
    worker._recving_transfers = defaultdict(
        dict, {"req": {"layer0": [DoneStatus(), DoneStatus()]}}
    )
    worker._recving_transfers_callback_addr = {
        "req": ("127.0.0.1", ("7000",), "tx-release")
    }
    # Transfer-timeout reaping state consulted by _pop_done_transfers.
    worker._recving_transfers_start = {}
    # Load-error bookkeeping cleared alongside a completed transfer.
    worker._recving_local_blocks = {}
    worker._invalid_block_ids = set()

    assert worker._pop_done_transfers() == {"tx-release"}
    assert wrapper.sent == [
        (
            "tx-release",
            "127.0.0.1",
            "7000",
            "release",
            {"consumer_tp_size": 8},
        )
    ]
    assert worker._recving_transfers == {}
    assert worker._recving_transfers_callback_addr == {}


def test_aborted_read_without_local_blocks_only_releases_remote_blocks():
    class FakeWrapper:
        def __init__(self):
            self.sent = []

        def send_notify(
            self,
            transfer_id,
            host,
            port,
            message_type=None,
            message_fields=None,
        ):
            self.sent.append((transfer_id, host, port, message_type, message_fields))

        def shutdown(self):
            pass

    wrapper = FakeWrapper()
    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker.mode = MoRIIOMode.READ
    worker.world_size = 8
    worker.moriio_wrapper = wrapper

    worker._read_blocks(
        local_block_ids=[],
        remote_block_ids=[[10, 11], [90]],
        dst_engine_id="prefill",
        request_id="req-aborted",
        transfer_id="tx-aborted",
        remote_host="127.0.0.1",
        remote_notify_port=7000,
        remote_tp_size=8,
        remote_dp_rank=0,
        chosen_tp=2,
    )

    assert wrapper.sent == [
        (
            "tx-aborted",
            "127.0.0.1",
            "7002",
            "release",
            {"consumer_tp_size": 8},
        )
    ]


def test_read_completion_waits_for_every_posted_read():
    class Status:
        def __init__(self, done: bool):
            self.done = done

        def Succeeded(self):
            return self.done

        def Failed(self):
            return False

    class FakeWrapper:
        def __init__(self):
            self.lock = threading.Lock()
            self.sent = []

        poll_transfer_batch = MoRIIOWrapper.poll_transfer_batch

        def send_notify(self, *args, **kwargs):
            self.sent.append((args, kwargs))

        def shutdown(self):
            pass

    wrapper = FakeWrapper()
    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker.world_size = 8
    worker.moriio_config = SimpleNamespace(recv_abort_timeout=600.0)
    worker.moriio_wrapper = wrapper
    worker._recving_transfers = defaultdict(
        dict, {"req": {"kda_layer": [Status(done=True), Status(done=False)]}}
    )
    worker._recving_transfers_callback_addr = {
        "req": ("127.0.0.1", ("7000",), "tx-pending")
    }
    worker._recving_transfers_start = {"req": float("inf")}
    worker._recving_local_blocks = {"req": [1, 2]}
    worker._invalid_block_ids = set()

    assert worker._pop_done_transfers() == set()
    assert "req" in worker._recving_transfers
    assert wrapper.sent == []


@pytest.mark.parametrize(
    ("has_mamba", "single_group", "expected_invalid", "expected_failed"),
    [
        (False, True, {1, 2}, set()),
        (True, True, set(), {"req"}),
        (False, False, set(), {"req"}),
    ],
)
def test_failed_read_reports_blocks_only_for_one_group(
    has_mamba, single_group, expected_invalid, expected_failed
):
    """Block-level recovery needs one KV cache group and no recurrent state;
    otherwise the request is reported for request-level recovery."""
    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker._has_mamba = has_mamba
    worker._single_kv_cache_group = single_group
    worker._recving_local_blocks = {"req": [1, 2]}
    worker._invalid_block_ids = set()
    worker._failed_sync_recving = set()
    worker._unzeroed_read_block_ids = set()
    worker._failed_read_block_ids_to_zero = set()
    worker.mode = MoRIIOMode.READ
    worker.is_producer = False
    worker.transfer_id_to_request_id = {}

    worker._record_failed_recv("req")

    assert worker.get_block_ids_with_load_errors() == expected_invalid
    assert worker.get_transfer_results().failed_sync_recving == expected_failed


_COMPLETION_ERROR = "transport retry counter exceeded"
_POST_ERROR = "ibv_post_send failed with 12: Cannot allocate memory (posted 3/8 WRs)"
_XGMI_COMPLETION_ERROR = "XGMI: hipEventQuery failed: invalid resource handle"
_XGMI_LAUNCH_ERROR = "XGMI: memcpy failed: invalid argument"


@pytest.mark.parametrize(
    ("has_mamba", "single_group", "qps", "message", "fails_step"),
    [
        (True, False, 1, _COMPLETION_ERROR, False),
        (True, True, 1, _COMPLETION_ERROR, False),
        (False, False, 1, _COMPLETION_ERROR, False),
        # An xGMI failure never shows the copies finished, and MoRI-IO may copy
        # over xGMI whatever the configured backend.
        (True, False, 1, _XGMI_COMPLETION_ERROR, True),
        (True, False, 1, _XGMI_LAUNCH_ERROR, True),
        (True, False, 4, _COMPLETION_ERROR, True),
        (False, False, 4, _COMPLETION_ERROR, True),
        (False, True, 4, _COMPLETION_ERROR, False),
        (True, False, 1, _POST_ERROR, True),
        (True, False, 1, "SQ full (read): ep=0", True),
        (True, False, 1, "EP is degraded, rejecting new submissions", True),
        (True, False, 1, "verbs async event IBV_EVENT_CQ_ERR: cq error", True),
        (False, True, 1, _POST_ERROR, False),
        (False, True, 1, _XGMI_COMPLETION_ERROR, False),
    ],
)
def test_terminal_read_failure_fails_the_step_only_while_dma_may_continue(
    has_mamba, single_group, qps, message, fails_step
):
    """Once every READ is terminal the failure is reported instead of killing
    the engine, unless request-level recovery would free blocks that the
    failed transfer may still write into: through another QP, an xGMI copy, or
    work requests posted before a post failure. Block-level recovery for a
    single KV cache group is unchanged."""

    class FailingWrapper:
        def waiting_for_transfer_complete(self, _statuses, fail_fast=True):
            raise TransferError("failed")

        def shutdown(self):
            pass

    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker._has_mamba = has_mamba
    worker._single_kv_cache_group = single_group
    worker.moriio_config = SimpleNamespace(qp_per_transfer=qps)
    worker._reads_issued_this_step = [_ReadStatus("failed", message)]
    worker.moriio_wrapper = FailingWrapper()

    if fails_step:
        with pytest.raises(TransferError, match="failed"):
            worker._await_reads_issued_this_step()
    else:
        worker._await_reads_issued_this_step()
    assert worker._reads_issued_this_step == []


@pytest.mark.parametrize(
    ("env", "config_qps", "fails_step"),
    [
        ("4", 1, True),  # MoRI-IO runs 4 QPs whatever the config says
        (" +4", 1, True),
        ("1", 4, False),
        ("4x", 1, False),  # invalid: MoRI-IO keeps the config value
        ("0", 1, False),
        ("\u0664", 1, False),  # not a digit to MoRI-IO's strtol
    ],
)
def test_read_failure_gate_uses_the_qp_count_mori_runs(
    monkeypatch, env, config_qps, fails_step
):
    """MORI_IO_QP_PER_TRANSFER overrides qp_per_transfer inside MoRI-IO, so the
    gate must count the QPs MoRI-IO actually runs."""

    class FailingWrapper:
        def waiting_for_transfer_complete(self, _statuses, fail_fast=True):
            raise TransferError("failed")

        def shutdown(self):
            pass

    monkeypatch.setenv("MORI_IO_QP_PER_TRANSFER", env)
    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker._has_mamba = True
    worker._single_kv_cache_group = False
    worker.moriio_config = SimpleNamespace(qp_per_transfer=config_qps)
    worker._reads_issued_this_step = [_ReadStatus("failed", _COMPLETION_ERROR)]
    worker.moriio_wrapper = FailingWrapper()

    if fails_step:
        with pytest.raises(TransferError, match="failed"):
            worker._await_reads_issued_this_step()
    else:
        worker._await_reads_issued_this_step()


def test_step_barrier_awaits_every_read_before_forward():
    class RecordingWrapper:
        def __init__(self):
            self.awaited = []

        def waiting_for_transfer_complete(self, statuses, fail_fast=True):
            self.awaited.append(list(statuses))

        def shutdown(self):
            pass

    attn, indexer, mtp_attn = object(), object(), object()
    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker._has_mamba = False
    worker._single_kv_cache_group = True
    worker._reads_issued_this_step = [attn, indexer, mtp_attn]
    wrapper = RecordingWrapper()
    worker.moriio_wrapper = wrapper

    worker._await_reads_issued_this_step()
    worker._await_reads_issued_this_step()

    assert wrapper.awaited == [[attn, indexer, mtp_attn]]
    assert worker._reads_issued_this_step == []


def test_wait_for_layer_load_is_noop():
    class _Boom:
        def __getattr__(self, name):
            raise AssertionError("wait_for_layer_load must not touch the worker")

    connector = MoRIIOConnector.__new__(MoRIIOConnector)
    connector.connector_worker = _Boom()

    wait_for_layer_load: Callable[[str], object] = connector.wait_for_layer_load
    assert wait_for_layer_load("layer") is None


def test_step_barrier_without_mamba_does_not_raise_on_failure():
    # Without HMA, failures go to get_block_ids_with_load_errors.
    class FailingWrapper:
        def waiting_for_transfer_complete(self, _statuses, fail_fast=True):
            raise TransferError("failed")

        def shutdown(self):
            pass

    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker._has_mamba = False
    worker._single_kv_cache_group = True
    worker._reads_issued_this_step = [_ReadStatus("failed", _COMPLETION_ERROR)]
    worker.moriio_wrapper = FailingWrapper()

    worker._await_reads_issued_this_step()
    assert worker._reads_issued_this_step == []


class _ReadStatus:
    def __init__(self, state: str, message: str = "SQ full"):
        self.state = state
        self.message = message

    def Succeeded(self):
        return self.state == "success"

    def Failed(self):
        return self.state == "failed"

    def Message(self):
        return self.message

    def Code(self):
        return -1


class _PolledStatus(_ReadStatus):
    """Lands on its succeed_after-th Succeeded() poll; never if None."""

    def __init__(self, succeed_after: int | None = None):
        super().__init__("in_progress")
        self.succeed_after = succeed_after
        self.polls = 0

    def Succeeded(self):
        self.polls += 1
        if self.polls == self.succeed_after:
            self.state = "success"
        return super().Succeeded()


class _FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = 0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps += 1
        self.now += seconds


@pytest.fixture
def fake_clock(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr(moriio_engine, "time", clock)
    return clock


def _worker_with_failed_and_pending_read(has_mamba, pending_b, monkeypatch):
    failed_a = _ReadStatus("failed", _COMPLETION_ERROR)
    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker._has_mamba = has_mamba
    worker._single_kv_cache_group = True
    worker.world_size = 1
    worker.moriio_config = SimpleNamespace(
        recv_abort_timeout=600.0, backend="rdma", qp_per_transfer=1
    )
    worker.moriio_wrapper = MoRIIOWrapper(moriio_engine=object(), transfer_timeout=5.0)
    monkeypatch.setattr(worker.moriio_wrapper, "send_notify", lambda *a, **kw: None)
    worker._reads_issued_this_step = [failed_a, pending_b]
    worker._recving_transfers = {
        "a": {"layer0": [failed_a]},
        "b": {"layer0": [pending_b]},
    }
    worker._recving_transfers_callback_addr = {
        "a": ("127.0.0.1", ("7000",), "tx-a"),
        "b": ("127.0.0.1", ("7000",), "tx-b"),
    }
    worker._recving_transfers_start = {}
    worker._recving_local_blocks = {"a": [1, 2], "b": [3, 4]}
    worker._invalid_block_ids = set()
    worker._failed_sync_recving = set()
    worker._unzeroed_read_block_ids = set()
    worker._failed_read_block_ids_to_zero = set()
    worker.mode = MoRIIOMode.READ
    worker.is_producer = False
    worker.transfer_id_to_request_id = {}
    return worker


def test_step_barrier_failure_still_awaits_other_requests(monkeypatch, fake_clock):
    late_b = _PolledStatus(succeed_after=5)
    worker = _worker_with_failed_and_pending_read(False, late_b, monkeypatch)

    worker._await_reads_issued_this_step()

    assert late_b.state == "success"
    assert late_b.polls >= 5
    assert fake_clock.sleeps >= 4
    assert worker._pop_done_transfers() == {"tx-b"}
    assert worker.get_block_ids_with_load_errors() == {1, 2}


def test_hybrid_step_barrier_failure_awaits_other_requests(monkeypatch, fake_clock):
    late_b = _PolledStatus(succeed_after=5)
    worker = _worker_with_failed_and_pending_read(True, late_b, monkeypatch)

    worker._await_reads_issued_this_step()

    assert late_b.state == "success"
    assert worker._pop_done_transfers() == {"tx-b"}
    assert worker.get_block_ids_with_load_errors() == set()
    assert worker.get_transfer_results().failed_sync_recving == {"a"}
    assert worker.get_transfer_results().failed_sync_recving == set()


@pytest.mark.parametrize("has_mamba", [False, True])
def test_step_barrier_timeout_fails_closed_while_reads_in_flight(has_mamba, fake_clock):
    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker._has_mamba = has_mamba
    worker._single_kv_cache_group = True
    worker.moriio_wrapper = MoRIIOWrapper(moriio_engine=object(), transfer_timeout=0.05)
    worker._reads_issued_this_step = [_PolledStatus(), _PolledStatus()]

    with pytest.raises(TransferError, match="timed out"):
        worker._await_reads_issued_this_step()

    assert fake_clock.now > 0.05


@pytest.mark.skipif(
    moriio_engine.StatusCode is None, reason="mori batched wait unavailable"
)
@pytest.mark.parametrize("has_mamba", [False, True])
def test_step_barrier_native_timeout_fails_closed_while_reads_in_flight(
    has_mamba, fake_clock
):
    def wait_all(statuses, timeout_ms):
        fake_clock.sleep(timeout_ms / 1000)
        return moriio_engine.StatusCode.IN_PROGRESS

    engine = SimpleNamespace(wait_all=Mock(side_effect=wait_all))
    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker._has_mamba = has_mamba
    worker._single_kv_cache_group = True
    worker.moriio_wrapper = MoRIIOWrapper(moriio_engine=engine, transfer_timeout=0.05)
    worker._reads_issued_this_step = [_PolledStatus(), _PolledStatus()]

    with pytest.raises(TransferError, match="timed out"):
        worker._await_reads_issued_this_step()

    assert fake_clock.now >= 0.05
    assert all(c.kwargs["timeout_ms"] <= 10 for c in engine.wait_all.call_args_list)


def test_step_barrier_noop_when_no_reads_posted():
    class RecordingWrapper:
        def __init__(self):
            self.called = False

        def waiting_for_transfer_complete(self, _statuses):
            self.called = True

        def shutdown(self):
            pass

    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker._has_mamba = False
    worker._single_kv_cache_group = True
    worker._reads_issued_this_step = []
    wrapper = RecordingWrapper()
    worker.moriio_wrapper = wrapper

    worker._await_reads_issued_this_step()

    assert wrapper.called is False


def test_write_mode_read_blocks_posts_no_read():
    class RecordingWrapper:
        def __init__(self):
            self.sent = []

        def send_notify(self, *args, **kwargs):
            self.sent.append((args, kwargs))

        def shutdown(self):
            pass

    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker.mode = MoRIIOMode.WRITE
    worker._reads_issued_this_step = []
    wrapper = RecordingWrapper()
    worker.moriio_wrapper = wrapper

    worker._read_blocks(
        local_block_ids=[[1, 2]],
        remote_block_ids=[[10, 11], [90]],
        dst_engine_id="prefill",
        request_id="req-write",
        transfer_id="tx-write",
        remote_host="127.0.0.1",
        remote_notify_port=7000,
        remote_tp_size=8,
    )

    assert worker._reads_issued_this_step == []
    assert wrapper.sent == []


class _RecordingStream:
    def __init__(self, events: list[str]):
        self.events = events

    def synchronize(self):
        self.events.append("sync")


@pytest.fixture
def stream_events(monkeypatch):
    events: list[str] = []
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: _RecordingStream(events))
    return events


def _read_step_metadata(
    order_reads_after_compute_stream: bool, *req_ids: str
) -> MoRIIOConnectorMetadata:
    metadata = MoRIIOConnectorMetadata()
    for req_id in req_ids:
        metadata.add_new_req(
            request_id=req_id,
            local_block_ids=[[1, 2]],
            kv_transfer_params={
                "transfer_id": f"tx-{req_id}",
                "remote_engine_id": "prefill",
                "remote_block_ids": [[10, 11]],
                "remote_host": "127.0.0.1",
                "remote_handshake_port": 6000,
                "remote_notify_port": 6001,
            },
        )
    metadata.order_reads_after_compute_stream = order_reads_after_compute_stream
    return metadata


def _consumer_worker(events: list[str], mode: MoRIIOMode) -> MoRIIOConnectorWorker:
    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker.is_producer = False
    worker.mode = mode
    worker.moriio_config = SimpleNamespace(transfer_timeout=30.0)
    worker._eager_handshaked_engines = {"127.0.0.1:6000"}
    worker._remote_agents = {}
    worker._ready_requests = queue.Queue()
    worker.load_ready_flag = {}
    worker._eager_handshake_all_dp_ranks = lambda metadata: set()  # type: ignore[method-assign]
    worker._read_blocks_for_req = lambda req_id, meta: events.append(f"read:{req_id}")  # type: ignore[method-assign]
    worker._await_reads_issued_this_step = lambda: None  # type: ignore[method-assign]
    worker._pop_done_transfers = set  # type: ignore[method-assign]
    return worker


def test_producer_start_load_kv_posts_no_read(stream_events):
    class RecordingWrapper:
        def __init__(self):
            self.waited = False
            self.async_waited = False

        def async_wait_reqid(self):
            self.async_waited = True

        def waiting_for_transfer_complete(self, _statuses):
            self.waited = True

        def shutdown(self):
            pass

    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker.mode = MoRIIOMode.READ
    worker.is_producer = True
    worker._reads_issued_this_step = []
    worker._consumer_notification_counts = {}
    worker._completed_consumer_notifications = set()
    worker._completed_notification_owners = {}
    wrapper = RecordingWrapper()
    worker.moriio_wrapper = wrapper

    worker.start_load_kv(
        SimpleNamespace(
            transfer_id_to_request_id={}, order_reads_after_compute_stream=True
        )
    )

    assert worker._reads_issued_this_step == []
    assert wrapper.async_waited is True
    assert wrapper.waited is False
    assert stream_events == []


def test_read_step_waits_for_compute_stream_before_first_read(stream_events):
    worker = _consumer_worker(stream_events, MoRIIOMode.READ)

    worker.start_load_kv(_read_step_metadata(True, "a", "b"))

    assert stream_events == ["sync", "read:a", "read:b"]


def test_read_step_without_stream_work_does_not_wait_for_compute_stream(
    stream_events,
):
    worker = _consumer_worker(stream_events, MoRIIOMode.READ)

    worker.start_load_kv(_read_step_metadata(False, "a"))

    assert stream_events == ["read:a"]


def test_write_consumer_start_load_kv_does_not_wait_for_compute_stream(
    stream_events,
):
    worker = _consumer_worker(stream_events, MoRIIOMode.WRITE)

    worker.start_load_kv(_read_step_metadata(True, "a"))

    assert stream_events == []


def _failed_read_worker_meta(stream_events, dst_block_ids, unzeroed_block_ids):
    worker = _consumer_worker(stream_events, MoRIIOMode.READ)
    worker._has_mamba = False
    worker._single_kv_cache_group = True
    worker._recving_local_blocks = {"a": dst_block_ids}
    worker._invalid_block_ids = set()
    worker._failed_read_block_ids_to_zero = set()
    metadata = _read_step_metadata(False, "a")
    metadata.unzeroed_read_block_ids = unzeroed_block_ids
    connector = MoRIIOConnector.__new__(MoRIIOConnector)
    connector.connector_worker = worker

    worker.start_load_kv(metadata)
    worker._record_failed_recv("a")
    return connector.build_connector_worker_meta(), connector


def test_failed_read_returns_its_unzeroed_destinations_once(stream_events):
    worker_meta, connector = _failed_read_worker_meta(
        stream_events, [1, 2, 3], {2, 3, 9}
    )

    assert worker_meta is not None
    assert isinstance(worker_meta, moriio_common.MoRIIOConnectorWorkerMetadata)
    assert worker_meta.blocks_to_zero == {2, 3}
    assert connector.build_connector_worker_meta() is None


def test_unzeroed_destinations_of_every_rank_are_merged(stream_events):
    first, _ = _failed_read_worker_meta(stream_events, [1, 2], {1, 2, 3})
    second, _ = _failed_read_worker_meta(stream_events, [2, 3], {1, 2, 3})

    assert first is not None and second is not None
    merged = first.aggregate(second)
    assert isinstance(merged, moriio_common.MoRIIOConnectorWorkerMetadata)
    assert merged.blocks_to_zero == {1, 2, 3}


def test_requested_cudagraph_mode_is_never_overridden():
    # The configured cudagraph mode is always honored: the barrier fires when
    # the operator sets cudagraph_mode=PIECEWISE, and READ mode with full
    # graphs only warns instead of silently forcing PIECEWISE.
    assert (
        MoRIIOConnector.requires_piecewise_for_cudagraph({"read_mode": True}) is False
    )
    assert (
        MoRIIOConnector.requires_piecewise_for_cudagraph({"read_mode": False}) is False
    )


def test_unmatched_release_is_dropped_after_defer_timeout(monkeypatch):
    """A release whose transfer prefill no longer knows (e.g. a second release
    for a failed request) is retried for a while, then dropped."""
    acks = [["tx-gone"]]

    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker.is_producer = True
    worker.mode = MoRIIOMode.READ
    worker.world_size = 1
    worker.moriio_config = SimpleNamespace(defer_timeout=60.0)
    worker.moriio_wrapper = SimpleNamespace(
        pop_finished_req_ids=lambda: acks.pop() if acks else [],
        shutdown=lambda: None,
    )
    worker.transfer_id_to_request_id = {}
    worker._consumer_notification_counts = {}
    worker._completed_consumer_notifications = set()
    worker._pending_unmapped_acks = []
    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    assert worker.get_finished() == (set(), set())
    assert len(worker._pending_unmapped_acks) == 1
    now[0] += 30
    worker.get_finished()
    assert len(worker._pending_unmapped_acks) == 1
    now[0] += 31
    worker.get_finished()
    assert worker._pending_unmapped_acks == []
