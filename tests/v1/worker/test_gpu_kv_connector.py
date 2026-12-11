# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import socket
import threading
import time
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import zmq

import vllm.v1.worker.gpu.kv_connector as kv_connector_module
from vllm.config import KVTransferConfig, ParallelConfig
from vllm.distributed.kv_transfer.kv_connector.channel import (
    KVConnectorChannelReceiver,
)
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorTransferResults,
    KVConnectorWorkerMetadata,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    AsyncModelRunnerOutput,
    KVConnectorOutput,
)
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler
from vllm.v1.worker.mm_encoder_model_runner import MMEncoderModelRunner


def _make_connector(
    monkeypatch: pytest.MonkeyPatch,
    events: list[str],
    polls: bool = False,
    parallel_config: ParallelConfig | None = None,
    checksum_worker: object | None = None,
) -> ActiveKVConnector:
    backend = Mock()
    backend.supports_transfer_polling = polls
    backend.handle_preemptions.side_effect = lambda _: events.append("handle")
    backend.bind_connector_metadata.side_effect = lambda _: events.append("bind")
    backend.start_load_kv.side_effect = lambda *_args, **_kwargs: events.append("start")
    backend.wait_for_save.side_effect = lambda: events.append("wait")

    def get_transfer_results(_finished_req_ids):
        events.append("results")
        return KVConnectorTransferResults()

    backend.get_transfer_results.side_effect = get_transfer_results
    backend.get_block_ids_with_load_errors.return_value = set()
    backend.get_kv_connector_stats.return_value = None
    backend.get_kv_connector_kv_cache_events.return_value = None
    backend.build_connector_worker_meta.return_value = None
    backend.clear_connector_metadata.side_effect = lambda: events.append("clear")
    monkeypatch.setattr(kv_connector_module, "get_kv_transfer_group", lambda: backend)
    monkeypatch.setattr(
        kv_connector_module,
        "create_kv_checksum_worker",
        lambda *_args: checksum_worker,
    )
    monkeypatch.setattr(
        kv_connector_module, "is_forward_context_available", lambda: True
    )
    monkeypatch.setattr(kv_connector_module, "get_forward_context", object)

    kv_config = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_consumer",
        kv_buffer_device="cpu",
    )
    vllm_config = SimpleNamespace(
        kv_transfer_config=kv_config,
        parallel_config=parallel_config or ParallelConfig(),
    )
    connector = ActiveKVConnector(vllm_config, Mock(), {}, Mock())
    events.clear()
    return connector


def _scheduler_output(
    has_sync_kv_loads: bool, has_pending_kv_transfers: bool = False
) -> SchedulerOutput:
    output = SchedulerOutput.make_empty()
    output.kv_connector_metadata = KVConnectorMetadata()
    output.has_sync_kv_loads = has_sync_kv_loads
    output.has_pending_kv_transfers = has_pending_kv_transfers
    return output


@pytest.mark.parametrize("has_sync_kv_loads", [False, True])
def test_load_start_phase(
    monkeypatch: pytest.MonkeyPatch,
    has_sync_kv_loads: bool,
):
    events: list[str] = []
    connector = _make_connector(monkeypatch, events)
    output = _scheduler_output(has_sync_kv_loads)

    request_indices = torch.tensor([3, 1])
    request_ids = ["first", "second"]
    input_batch = SimpleNamespace(
        idx_mapping=request_indices, req_ids=request_ids, num_tokens=5
    )
    attn_metadata = {"layer": object()}
    connector.handle_preemptions(output)
    connector.pre_forward(output, input_batch, attn_metadata=attn_metadata)
    assert events == (
        ["handle", "bind", "start"] if has_sync_kv_loads else ["handle", "bind"]
    )

    connector.post_forward(set())
    assert events == ["handle", "bind", "start", "wait", "results", "clear"]

    start_load_kv = connector.kv_connector.start_load_kv
    assert isinstance(start_load_kv, Mock)
    kwargs = start_load_kv.call_args.kwargs
    assert kwargs["request_state_indices"] is request_indices
    assert kwargs["request_ids"] is request_ids
    assert kwargs["num_tokens"] == 5
    assert kwargs["scheduler_output"] is output
    assert kwargs["attn_metadata"] is attn_metadata

    # A subsequent step without a forward must not reuse the prior batch.
    no_forward_output = _scheduler_output(False)
    connector.handle_preemptions(no_forward_output)
    connector.no_forward(no_forward_output)
    assert start_load_kv.call_count == 2
    assert start_load_kv.call_args.kwargs == {}


def test_no_forward_starts_deferred_load_once(monkeypatch: pytest.MonkeyPatch):
    events: list[str] = []
    connector = _make_connector(monkeypatch, events)

    output = _scheduler_output(False)
    connector.handle_preemptions(output)
    connector.no_forward(output)

    assert events == ["handle", "bind", "start", "wait", "results", "clear"]


def test_deferred_finalize_collects_results_before_saving(
    monkeypatch: pytest.MonkeyPatch,
):
    """With a drafter, the transfer results are collected right after the
    target forward, and the saves and metadata are finalized after the
    drafter writes its KV."""
    events: list[str] = []
    connector = _make_connector(monkeypatch, events)
    output = _scheduler_output(False)
    connector.handle_preemptions(output)
    connector.pre_forward(output)

    connector.post_forward(set(), defer_finalize=True)
    assert events == ["handle", "bind", "start", "results"]

    connector.finalize_step()
    assert events == ["handle", "bind", "start", "results", "wait", "clear"]


@dataclass
class _WorkerMeta(KVConnectorWorkerMetadata):
    tag: str

    def aggregate(self, other: KVConnectorWorkerMetadata) -> "_WorkerMeta":
        raise NotImplementedError


_ENGINE_ID = b"engine-core"


def _backend(connector: ActiveKVConnector) -> Mock:
    backend = connector.kv_connector
    assert isinstance(backend, Mock)
    return backend


def _worker_end(
    monkeypatch: pytest.MonkeyPatch,
    *results: KVConnectorTransferResults,
    polls: bool = True,
    parallel_config: ParallelConfig | None = None,
    checksum_worker: object | None = None,
) -> tuple[ActiveKVConnector, str]:
    """A connector whose transfer checks return `results`, then nothing, with
    its end of the channel open."""
    # A report that goes missing fails the test instead of stalling it.
    monkeypatch.setenv("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "10")
    connector = _make_connector(
        monkeypatch, [], polls, parallel_config, checksum_worker
    )
    _backend(connector).get_transfer_results.side_effect = [
        *results,
        *(KVConnectorTransferResults() for _ in range(8)),
    ]
    address = connector.init_channel(rank=0, engine_id=_ENGINE_ID)
    assert address is not None
    return connector, address


def _engine_end(address: str) -> KVConnectorChannelReceiver:
    return KVConnectorChannelReceiver(
        [address], _ENGINE_ID, KVOutputAggregator(expected_finished_count=1)
    )


def _connector_with_channel(
    monkeypatch: pytest.MonkeyPatch,
    *results: KVConnectorTransferResults,
    polls: bool = True,
) -> tuple[ActiveKVConnector, KVConnectorChannelReceiver]:
    connector, address = _worker_end(monkeypatch, *results, polls=polls)
    return connector, _engine_end(address)


def _empty_output():
    output = copy(EMPTY_MODEL_RUNNER_OUTPUT)
    output.kv_connector_output = KVConnectorOutput()
    return output


def _sync_load_step(connector: ActiveKVConnector, block_id: int) -> KVConnectorOutput:
    """Run a step whose sync loads fail to load `block_id`."""
    backend = _backend(connector)
    connector.pre_forward(_scheduler_output(True, has_pending_kv_transfers=True))
    backend.get_block_ids_with_load_errors.return_value = {block_id}
    kv_output = connector.post_forward(set())
    backend.get_block_ids_with_load_errors.return_value = set()
    assert kv_output is not None
    return kv_output


def test_polling_only_while_loads_pending(monkeypatch: pytest.MonkeyPatch):
    connector, _ = _worker_end(monkeypatch)
    assert connector.next_poll_time() is None
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    assert connector.next_poll_time() is not None
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=False))
    assert connector.next_poll_time() is None

    connector, _ = _worker_end(monkeypatch, polls=False)
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    assert connector.next_poll_time() is None


def test_failed_output_keeps_kv_checksums(monkeypatch: pytest.MonkeyPatch):
    """The KV output salvaged from a step whose output fails carries the
    step's checksums, already copied to host memory."""
    kv_copy = Mock(record="record")
    monkeypatch.setattr(kv_connector_module, "KVChecksumCopy", lambda *_args: kv_copy)
    monkeypatch.setattr(kv_connector_module, "current_stream", Mock())
    checksum_worker = Mock(post_forward=Mock(return_value="pending"))
    connector = _make_connector(monkeypatch, [], checksum_worker=checksum_worker)
    connector.pre_forward(_scheduler_output(False))
    kv_output = connector.post_forward(set())

    failed_output = Mock(spec=AsyncModelRunnerOutput)
    failed_output.get_output.side_effect = RuntimeError("bad step")
    failed_output.get_kv_connector_output.return_value = kv_output
    output = connector.add_kv_checksums(failed_output)
    with pytest.raises(RuntimeError, match="bad step"):
        output.get_output()
    kv_copy.copy_event.synchronize.assert_called_once_with()
    salvaged = output.get_kv_connector_output()
    assert salvaged is not None and salvaged.kv_checksums == ["record"]


def _checksum_connector(
    monkeypatch: pytest.MonkeyPatch, *results: KVConnectorTransferResults
) -> tuple[ActiveKVConnector, KVConnectorChannelReceiver, list[SimpleNamespace]]:
    """A polling connector with a checksum worker that checksums finished loads,
    its channel, and the fake copies of their checksums."""
    worker = Mock(
        post_forward=Mock(
            side_effect=lambda results, _: Mock() if results.finished_recving else None
        )
    )
    copies: list[SimpleNamespace] = []

    def make_copy(*_args):
        copies.append(SimpleNamespace(record=object(), copy_event=Mock()))
        return copies[-1]

    monkeypatch.setattr(kv_connector_module, "KVChecksumCopy", make_copy)
    connector, address = _worker_end(monkeypatch, *results, checksum_worker=worker)
    return connector, _engine_end(address), copies


def test_polled_checksums_stay_with_their_loads(monkeypatch: pytest.MonkeyPatch):
    """With KV checksums, polls pause while a step is bound, and the loads a
    poll finds are applied with the latest step's output, which carries their
    checksums and whose reader waits for their copy, even when the next step
    runs before that output is taken."""
    connector, channel, copies = _checksum_connector(
        monkeypatch,
        KVConnectorTransferResults(),
        KVConnectorTransferResults(finished_recving={"a"}),
        KVConnectorTransferResults(),
        KVConnectorTransferResults(finished_recving={"b"}),
    )
    takes = []
    for _ in range(2):
        connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
        assert connector.next_poll_time() is None
        take = connector.transfer_results_taker()
        assert take is not None
        takes.append(take)
        connector.post_forward(set())
        assert connector.next_poll_time() is not None
        connector.poll()

    for take, kv_copy, recving in zip(takes, copies, ({"a"}, {"b"})):
        output = _empty_output()
        take(output)
        kv_output = output.kv_connector_output
        assert kv_output is not None and kv_output.kv_checksums == [kv_copy.record]
        kv_copy.copy_event.synchronize.assert_called_once()
        [report] = channel.take(kv_output.kv_report_fence)
        assert report.finished_recving == recving


def test_output_with_earlier_polled_checksums_names_its_own_report(
    monkeypatch: pytest.MonkeyPatch,
):
    """With async scheduling, a step's output can be taken, off the model
    thread, before a poll finds checksummed loads. The next step's output
    carries their checksums and still names the report of its own step's
    checksummed loads, so both are applied with it."""
    connector, channel, copies = _checksum_connector(
        monkeypatch,
        KVConnectorTransferResults(),
        KVConnectorTransferResults(finished_recving={"a"}),
        KVConnectorTransferResults(finished_recving={"b"}),
    )

    def run_step() -> KVConnectorOutput:
        connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
        take = connector.transfer_results_taker()
        assert take is not None
        output = _empty_output()
        output.kv_connector_output = connector.post_forward(set())
        # Taken like the multiproc executor's async output thread does.
        thread = threading.Thread(target=take, args=(output,))
        thread.start()
        thread.join()
        assert output.kv_connector_output is not None
        return output.kv_connector_output

    run_step()
    connector.poll()
    kv_output = run_step()
    assert kv_output.kv_checksums == [copies[1].record, copies[0].record]
    reports = channel.take(kv_output.kv_report_fence)
    assert [r.finished_recving for r in reports] == [{"a"}, {"b"}]


def test_failed_output_keeps_polled_checksums(monkeypatch: pytest.MonkeyPatch):
    """The KV output salvaged from a step whose output fails names the reports
    of its loads and carries their checksums, already copied to host memory."""
    connector, channel, copies = _checksum_connector(
        monkeypatch,
        KVConnectorTransferResults(finished_recving={"a"}),
        KVConnectorTransferResults(finished_recving={"b"}),
    )
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    failed_output = object.__new__(AsyncOutput)
    failed_output.copy_event = Mock()
    failed_output.copy_event.synchronize.side_effect = RuntimeError("bad step")
    failed_output.take_kv_transfer_results = connector.transfer_results_taker()
    failed_output.model_runner_output = _empty_output()
    failed_output.model_runner_output.kv_connector_output = connector.post_forward(
        set()
    )
    connector.poll()

    with pytest.raises(RuntimeError, match="bad step"):
        connector.add_kv_checksums(failed_output).get_output()
    salvaged = failed_output.get_kv_connector_output()
    assert salvaged is not None
    assert salvaged.kv_checksums == [copy.record for copy in copies]
    reports = channel.take(salvaged.kv_report_fence)
    assert [r.finished_recving for r in reports] == [{"a"}, {"b"}]
    # Copies are ordered on one stream: the last covers the others.
    copies[-1].copy_event.synchronize.assert_called_once_with()


def test_no_forward_leaves_checksum_wait_to_output_reader(
    monkeypatch: pytest.MonkeyPatch,
):
    """An output without GPU work, built on the model thread, carries the
    checksums of loads polled since the last step without waiting for their
    copy: its reader waits instead."""
    connector, channel, copies = _checksum_connector(
        monkeypatch,
        KVConnectorTransferResults(),
        KVConnectorTransferResults(finished_recving={"a"}),
    )
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    connector.post_forward(set())
    connector.poll()

    output = connector.no_forward(
        _scheduler_output(False, has_pending_kv_transfers=True)
    )
    copies[0].copy_event.synchronize.assert_not_called()
    async_output = connector.add_kv_checksums(output)
    assert isinstance(async_output, kv_connector_module.AsyncKVChecksumOutput)
    kv_output = async_output.get_output().kv_connector_output
    copies[0].copy_event.synchronize.assert_called_once()
    assert kv_output is not None and kv_output.kv_checksums == [copies[0].record]
    [report] = channel.take(kv_output.kv_report_fence)
    assert report.finished_recving == {"a"}


class _RecordingSender:
    """Records each report the worker sends and whether it is step-bound."""

    def __init__(self, *_args) -> None:
        self.sent: list[tuple[KVConnectorOutput, bool]] = []
        self.fence: dict[int, int] | None = None
        self.address = "inproc://recording"

    def send(self, report: KVConnectorOutput, step_bound: bool = False) -> None:
        self.sent.append((report, step_bound))
        self.fence = {0: len(self.sent)}


@pytest.mark.parametrize("checksummed", [True, False])
def test_checksummed_loads_are_applied_with_their_step(
    monkeypatch: pytest.MonkeyPatch, checksummed: bool
):
    """The scheduler verifies a finished load against the KV checksums that
    ride the output of the step that finished it, so that step's report is
    bound to it rather than applied with an earlier output."""
    monkeypatch.setattr(
        kv_connector_module, "KVChecksumCopy", lambda *_args: Mock(record="record")
    )
    monkeypatch.setattr(kv_connector_module, "current_stream", Mock())
    senders: list[_RecordingSender] = []
    monkeypatch.setattr(
        kv_connector_module,
        "KVConnectorChannelSender",
        lambda *args: senders.append(_RecordingSender(*args)) or senders[-1],
    )
    pending = "pending" if checksummed else None
    connector = _make_connector(
        monkeypatch, [], checksum_worker=Mock(post_forward=Mock(return_value=pending))
    )
    _backend(connector).get_transfer_results.side_effect = [
        KVConnectorTransferResults(finished_recving={"a"})
    ]
    connector.init_channel(rank=0, engine_id=_ENGINE_ID)
    connector.pre_forward(_scheduler_output(False))

    kv_output = connector.post_forward(set())
    assert kv_output is not None and kv_output.kv_report_fence == {0: 1}
    assert kv_output.kv_checksums == (["record"] if checksummed else None)
    [(report, step_bound)] = senders[0].sent
    assert report.finished_recving == {"a"}
    assert step_bound == checksummed


def test_results_reach_the_engine_through_the_channel(
    monkeypatch: pytest.MonkeyPatch,
):
    """Results found by post_forward() and by polls go to the engine in the
    order found; the step output carries none of them."""
    connector, channel = _connector_with_channel(
        monkeypatch,
        KVConnectorTransferResults(finished_recving={"a"}),
        KVConnectorTransferResults(finished_recving={"b"}, finished_sending={"c"}),
    )
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    assert connector.post_forward(set()) == KVConnectorOutput(kv_report_fence={0: 1})
    connector.poll()

    reports = channel.take({0: 2})
    assert [r.finished_recving for r in reports] == [{"a"}, {"b"}]
    assert reports[1].finished_sending == {"c"}


def test_reports_join_the_shared_empty_output(monkeypatch: pytest.MonkeyPatch):
    """A step that runs nothing returns the shared empty output; reports that
    arrive meanwhile are added to a copy of it."""
    connector, channel = _connector_with_channel(
        monkeypatch, KVConnectorTransferResults(finished_recving={"a"})
    )
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    connector.poll()

    deadline = time.monotonic() + 10
    while (output := channel.add_reports(EMPTY_MODEL_RUNNER_OUTPUT)) is (
        EMPTY_MODEL_RUNNER_OUTPUT
    ):
        assert time.monotonic() < deadline
    assert output.kv_connector_output is not None
    assert output.kv_connector_output.finished_recving == {"a"}
    assert EMPTY_MODEL_RUNNER_OUTPUT.kv_connector_output is None


def test_reports_reach_only_the_engine_core(monkeypatch: pytest.MonkeyPatch):
    """A report sent before the engine core connects waits for it, and another
    peer connected to the worker's end receives nothing."""
    connector, address = _worker_end(
        monkeypatch, KVConnectorTransferResults(finished_recving={"a"})
    )
    stranger = zmq.Context.instance().socket(zmq.DEALER)
    stranger.setsockopt(zmq.PROBE_ROUTER, 1)
    stranger.connect(address)
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))

    channels: list[KVConnectorChannelReceiver] = []
    thread = threading.Thread(target=lambda: channels.append(_engine_end(address)))
    thread.start()
    connector.poll()
    thread.join()

    [report] = channels[0].take({0: 1})
    assert report.finished_recving == {"a"}
    assert not stranger.poll(0)
    stranger.close(linger=0)


def test_reports_reach_the_engine_core_over_ipv6(monkeypatch: pytest.MonkeyPatch):
    """Across nodes, workers bind their ends on VLLM_HOST_IP, which may be an
    IPv6 address."""
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_DGRAM) as sock:
            sock.bind(("::1", 0))
    except OSError:
        pytest.skip("IPv6 loopback is not available")
    monkeypatch.setenv("VLLM_HOST_IP", "::1")
    connector, address = _worker_end(
        monkeypatch,
        KVConnectorTransferResults(finished_recving={"a"}),
        parallel_config=ParallelConfig(
            nnodes=2, tensor_parallel_size=2, distributed_executor_backend="mp"
        ),
    )
    assert address.startswith("tcp://[::1]:")
    channel = _engine_end(address)
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    connector.poll()

    [report] = channel.take({0: 1})
    assert report.finished_recving == {"a"}


def test_close_ends_the_receiver_thread(monkeypatch: pytest.MonkeyPatch):
    """Shutdown ends the engine core's receiver thread, so an engine run
    in-process leaves no thread behind."""
    connector, address = _worker_end(monkeypatch)
    threads = set(threading.enumerate())
    channel = _engine_end(address)
    (receiver_thread,) = set(threading.enumerate()) - threads

    channel.close()
    connector.close()
    receiver_thread.join(timeout=10)
    assert not receiver_thread.is_alive()


def test_worker_meta_stays_with_transfer_results(monkeypatch: pytest.MonkeyPatch):
    """A connector may also report a load's completion in its worker metadata
    (e.g. OffloadingConnector's completed_jobs); the scheduler needs it in the
    same report as the load's finished_recving."""
    connector, channel = _connector_with_channel(
        monkeypatch,
        KVConnectorTransferResults(),
        KVConnectorTransferResults(finished_recving={"a"}),
    )
    backend = _backend(connector)
    backend.build_connector_worker_meta.side_effect = [
        _WorkerMeta("step"),
        _WorkerMeta("poll"),
    ]
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    connector.post_forward(set())
    connector.poll()
    # Polls that find nothing leave worker metadata to the next step.
    connector.poll()
    assert backend.build_connector_worker_meta.call_count == 2

    step_report, poll_report = channel.take({0: 2})
    assert step_report.kv_connector_worker_meta == _WorkerMeta("step")
    assert poll_report.finished_recving == {"a"}
    assert poll_report.kv_connector_worker_meta == _WorkerMeta("poll")


def test_failures_stay_with_completions(monkeypatch: pytest.MonkeyPatch):
    connector, channel = _connector_with_channel(
        monkeypatch,
        KVConnectorTransferResults(finished_recving={"a"}, failed_recving={"a"}),
    )
    backend = _backend(connector)
    backend.get_block_ids_with_load_errors.return_value = {7}
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    connector.poll()

    [report] = channel.take({0: 1})
    assert report.finished_recving == {"a"}
    assert report.failed_recving == {"a"}
    assert report.invalid_block_ids == {7}


@pytest.mark.parametrize("polls", [True, False], ids=["polling", "no-polling"])
@pytest.mark.parametrize("has_sync_kv_loads", [True, False], ids=["sync", "async"])
def test_step_output_names_its_report(
    monkeypatch: pytest.MonkeyPatch, polls: bool, has_sync_kv_loads: bool
):
    """A step's output names the report its post_forward() sent, so that report
    is applied with the output at the latest."""
    connector, channel = _connector_with_channel(monkeypatch, polls=polls)
    backend = _backend(connector)
    backend.get_block_ids_with_load_errors.return_value = {7}
    connector.pre_forward(
        _scheduler_output(has_sync_kv_loads, has_pending_kv_transfers=True)
    )

    kv_output = connector.post_forward(set())
    assert kv_output is not None and kv_output.kv_report_fence == {0: 1}
    [report] = channel.take(kv_output.kv_report_fence)
    assert report.invalid_block_ids == {7}


def test_consecutive_sync_load_steps_name_their_own_reports(
    monkeypatch: pytest.MonkeyPatch,
):
    """With async scheduling, later steps report before an earlier step's output
    is processed; each step's output names the report of its own sync loads."""
    connector, channel = _connector_with_channel(monkeypatch)
    fences = [_sync_load_step(connector, i).kv_report_fence for i in (1, 2)]
    _backend(connector).get_transfer_results.side_effect = [
        KVConnectorTransferResults(finished_recving={"async"})
    ]
    connector.poll()
    assert fences == [{0: 1}, {0: 2}]

    reports = channel.take({0: 3})
    assert [r.invalid_block_ids for r in reports] == [{1}, {2}, set()]
    assert reports[2].finished_recving == {"async"}


def test_next_output_names_a_lost_outputs_report(monkeypatch: pytest.MonkeyPatch):
    """A step output may never reach the scheduler (fault tolerance recovery
    drops a deferred step when it drains the batch queue). The next output
    still names that step's step-bound report, so the worker's stream does not
    stall."""
    connector, channel = _connector_with_channel(monkeypatch)
    _sync_load_step(connector, 7)

    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    kv_output = connector.post_forward(set())
    assert kv_output is not None and kv_output.kv_report_fence == {0: 1}
    [report] = channel.take(kv_output.kv_report_fence)
    assert report.invalid_block_ids == {7}


def test_poll_error_fails_next_step(monkeypatch: pytest.MonkeyPatch):
    connector, _ = _worker_end(monkeypatch)
    backend = _backend(connector)
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    backend.get_transfer_results.side_effect = RuntimeError("lost transfer")
    connector.poll()
    assert connector.next_poll_time() is None
    backend.get_transfer_results.side_effect = None
    backend.get_transfer_results.return_value = KVConnectorTransferResults()

    with pytest.raises(RuntimeError, match="lost transfer"):
        connector.post_forward(set())
    assert connector.post_forward(set()) is not None


@pytest.mark.parametrize("on_model_thread", [True, False])
def test_output_polls_only_on_model_thread(
    monkeypatch: pytest.MonkeyPatch, on_model_thread: bool
):
    """Outputs collected by the model thread (uniproc or synchronous scheduling)
    poll first and are applied with what they find; the connector must not be
    called from another thread."""
    connector, channel = _connector_with_channel(
        monkeypatch,
        KVConnectorTransferResults(),
        KVConnectorTransferResults(finished_recving={"a"}),
    )
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    take = connector.transfer_results_taker()
    assert take is not None
    connector.post_forward(set())

    output = _empty_output()
    if on_model_thread:
        take(output)
    else:
        thread = threading.Thread(target=take, args=(output,))
        thread.start()
        thread.join()
    assert output.kv_connector_output is not None
    fence = output.kv_connector_output.kv_report_fence
    if on_model_thread:
        [report] = channel.take(fence)
        assert report.finished_recving == {"a"}
    else:
        assert fence is None


def test_output_poll_waits_for_a_later_steps_report(monkeypatch: pytest.MonkeyPatch):
    """Uniproc with async scheduling collects an output after the next step has
    reported; what that output's poll finds cannot overtake that report."""
    connector, channel = _connector_with_channel(
        monkeypatch,
        KVConnectorTransferResults(),
        KVConnectorTransferResults(),
        KVConnectorTransferResults(finished_recving={"a"}),
    )
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    take = connector.transfer_results_taker()
    assert take is not None
    connector.post_forward(set())
    next_kv_output = _sync_load_step(connector, 7)

    output = _empty_output()
    take(output)
    assert output.kv_connector_output is not None
    assert output.kv_connector_output.kv_report_fence is None
    assert next_kv_output.kv_report_fence == {0: 1}
    reports = channel.take({0: 2})
    assert [r.invalid_block_ids for r in reports] == [{7}, set()]
    assert reports[1].finished_recving == {"a"}


def test_no_transfer_results_taker_when_disabled_or_not_polling(
    monkeypatch: pytest.MonkeyPatch,
):
    """Warmup outputs are never collected."""
    # set_disabled() changes the global connector.
    monkeypatch.setattr(
        kv_connector_module.kv_transfer_state, "_KV_CONNECTOR_AGENT", None
    )
    connector, _ = _worker_end(monkeypatch)
    connector.set_disabled(True)
    assert connector.transfer_results_taker() is None
    connector.set_disabled(False)
    assert connector.transfer_results_taker() is not None

    connector, _ = _worker_end(monkeypatch, polls=False)
    assert connector.transfer_results_taker() is None


def test_connector_reads_old_kv_before_block_reuse(
    vllm_runner, monkeypatch: pytest.MonkeyPatch, tmp_path
):
    """Reassigning a KV block must preserve a connector's pending read."""
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    result_path = tmp_path / "reuse_checked"
    config = KVTransferConfig(
        kv_connector="DeferredReadConnector",
        kv_connector_module_path="tests.v1.kv_connector.unit.utils",
        kv_role="kv_both",
        kv_connector_extra_config={"result_path": str(result_path)},
    )
    with vllm_runner(
        "Qwen/Qwen3.5-0.8B",
        language_model_only=True,
        max_model_len=2048,
        max_num_batched_tokens=2048,
        max_num_seqs=1,
        num_gpu_blocks_override=8,
        gpu_memory_utilization=0.4,
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        disable_hybrid_kv_cache_manager=False,
        kv_transfer_config=config,
    ) as runner:
        # Each prefill uses four attention blocks out of seven usable blocks.
        # At least one released attention block must be cleared for the next owner.
        runner.generate_greedy([[42] * 1920], max_tokens=1)
        runner.generate_greedy([[43] * 1920], max_tokens=1)

    assert result_path.exists(), "no pending read was checked before page zeroing"


@pytest.mark.parametrize(
    "runner_cls,dummy_run,num_tokens,disabled",
    [
        (GPUModelRunner, False, 0, False),
        (GPUModelRunner, False, 1, False),
        (GPUModelRunner, True, 0, False),
        (GPUModelRunner, True, 1, False),
        (GPUModelRunner, True, 0, True),
        (GPUModelRunner, True, 1, True),
        (MMEncoderModelRunner, False, 0, False),
        (MMEncoderModelRunner, False, 1, False),
    ],
    ids=[
        "decoder-zero",
        "decoder-work",
        "dummy-zero",
        "dummy-work",
        "disabled-dummy-zero",
        "disabled-dummy-work",
        "encoder-zero",
        "encoder-work",
    ],
)
def test_runner_drains_preempted_saves_before_reusing_pages(
    monkeypatch: pytest.MonkeyPatch,
    runner_cls: type[GPUModelRunner],
    dummy_run: bool,
    num_tokens: int,
    disabled: bool,
):
    events: list[str] = []
    connector = _make_connector(monkeypatch, events)
    output = _scheduler_output(False)
    if disabled:
        monkeypatch.setattr(
            kv_connector_module.kv_transfer_state, "_KV_CONNECTOR_AGENT", None
        )
        connector.set_disabled(True)
        output.kv_connector_metadata = None
    output.total_num_scheduled_tokens = num_tokens
    output.num_scheduled_tokens = {"new": num_tokens}
    runner = object.__new__(runner_cls)
    if isinstance(runner, MMEncoderModelRunner):
        monkeypatch.setattr(runner, "input_tensor_semaphore", nullcontext)
    runner.kv_connector = connector
    runner.aux_output_connector = None
    runner.encoder_cache = None
    runner.draft_tokens_handler = DraftTokensHandler(torch.device("cpu"))
    monkeypatch.setattr(runner, "update_pp_decode_requests", Mock())
    monkeypatch.setattr(runner, "finish_requests", Mock())
    monkeypatch.setattr(runner, "free_states", Mock())
    monkeypatch.setattr(runner, "add_requests", Mock())

    def reuse_pages(_):
        assert events == ["handle"], "a pending save can still read reused pages"
        events.append("reuse")

    monkeypatch.setattr(runner, "update_requests", reuse_pages)
    runner.block_tables = SimpleNamespace(apply_staged_writes=lambda: None)
    monkeypatch.setattr(
        runner, "_merge_ec_connector_no_forward", lambda _, result: result
    )

    expected_events = [] if disabled else ["handle"]
    if not dummy_run:
        expected_events.append("reuse")
    if dummy_run and not num_tokens:
        runner.lora_config = None
        runner.is_encoder_decoder = False
        runner.cudagraph_manager = None
        runner.parallel_config = SimpleNamespace(
            data_parallel_size=1, data_parallel_rank=0
        )
        runner.ubatch_runner = None
        runner.decode_query_len = 1
        runner.execute_model(output, dummy_run=True, is_profile=True)
    elif num_tokens:

        class InputsReached(Exception):
            pass

        monkeypatch.setattr(
            runner, "gather_batch_req_state", Mock(side_effect=InputsReached)
        )
        with pytest.raises(InputsReached):
            runner.execute_model(output, dummy_run=dummy_run)
    else:
        runner.execute_model(output)
    if not num_tokens and not disabled:
        expected_events.extend(["bind", "start", "wait", "results", "clear"])
    assert events == expected_events
    handle_preemptions = connector.kv_connector.handle_preemptions
    assert isinstance(handle_preemptions, Mock)
    assert handle_preemptions.call_count == int(not disabled)
