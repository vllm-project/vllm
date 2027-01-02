# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
from contextlib import nullcontext
from copy import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm.v1.worker.gpu.kv_connector as kv_connector_module
import vllm.v1.worker.gpu.model_runner as model_runner_module
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorTransferResults,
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
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        model_config=SimpleNamespace(runner_type="generate"),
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


def _polling_connector(
    monkeypatch: pytest.MonkeyPatch, *results: KVConnectorTransferResults
) -> ActiveKVConnector:
    connector = _make_connector(monkeypatch, [], polls=True)
    backend = connector.kv_connector
    assert isinstance(backend, Mock)
    backend.get_transfer_results.side_effect = [
        *results,
        *(KVConnectorTransferResults() for _ in range(8)),
    ]
    return connector


def _empty_output():
    output = copy(EMPTY_MODEL_RUNNER_OUTPUT)
    output.kv_connector_output = KVConnectorOutput()
    return output


def test_polling_only_while_loads_pending(monkeypatch: pytest.MonkeyPatch):
    connector = _polling_connector(monkeypatch)
    assert connector.next_poll_time() is None
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    assert connector.next_poll_time() is not None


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
) -> tuple[ActiveKVConnector, list[SimpleNamespace]]:
    """A polling connector with a checksum worker that checksums finished loads,
    and the fake copies of their checksums."""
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
    connector = _make_connector(monkeypatch, [], polls=True, checksum_worker=worker)
    backend = connector.kv_connector
    assert isinstance(backend, Mock)
    backend.get_transfer_results.side_effect = [
        *results,
        *(KVConnectorTransferResults() for _ in range(8)),
    ]
    return connector, copies


def test_polled_checksums_stay_with_their_loads(monkeypatch: pytest.MonkeyPatch):
    """With KV checksums, polls pause while a step is bound, and a poll's
    checksums are held with the loads it found for the latest step's output,
    whose reader waits for their copy; an earlier pending output does not take
    them."""
    connector, copies = _checksum_connector(
        monkeypatch,
        KVConnectorTransferResults(),
        KVConnectorTransferResults(finished_recving={"a"}),
    )
    earlier_take = connector.transfer_results_taker()
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    assert connector.next_poll_time() is None
    take = connector.transfer_results_taker()
    assert earlier_take is not None and take is not None
    connector.post_forward(set())
    assert connector.next_poll_time() is not None
    connector.poll()

    earlier = _empty_output()
    earlier_take(earlier)
    assert earlier.kv_connector_output == KVConnectorOutput()
    output = _empty_output()
    take(output)
    assert output.kv_connector_output is not None
    assert output.kv_connector_output.finished_recving == {"a"}
    assert output.kv_connector_output.kv_checksums == [copies[0].record]
    copies[0].copy_event.synchronize.assert_called_once()


def test_failed_output_keeps_polled_checksums(monkeypatch: pytest.MonkeyPatch):
    """The KV output salvaged from a step whose output fails carries the loads
    held for it and their checksums, already copied to host memory."""
    connector, copies = _checksum_connector(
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
    assert salvaged is not None and salvaged.finished_recving == {"a", "b"}
    assert salvaged.kv_checksums == [copy.record for copy in copies]
    # Copies are ordered on one stream: the last covers the others.
    copies[-1].copy_event.synchronize.assert_called_once_with()


def test_no_forward_leaves_checksum_wait_to_output_reader(
    monkeypatch: pytest.MonkeyPatch,
):
    """An output without GPU work, built on the model thread, takes its loads'
    checksums without waiting for their copy: its reader waits instead."""
    connector, copies = _checksum_connector(
        monkeypatch, KVConnectorTransferResults(finished_recving={"a"})
    )
    output = connector.no_forward(
        _scheduler_output(False, has_pending_kv_transfers=True)
    )
    copies[0].copy_event.synchronize.assert_not_called()
    async_output = connector.add_kv_checksums(output)
    assert isinstance(async_output, kv_connector_module.AsyncKVChecksumOutput)
    kv_output = async_output.get_output().kv_connector_output
    copies[0].copy_event.synchronize.assert_called_once()
    assert kv_output is not None and kv_output.finished_recving == {"a"}
    assert kv_output.kv_checksums == [copies[0].record]


def test_held_results_go_to_next_output(monkeypatch: pytest.MonkeyPatch):
    """Results found by post_forward() and by polls are held until an output,
    after its step's GPU work, takes them, each exactly once."""
    connector = _polling_connector(
        monkeypatch,
        KVConnectorTransferResults(finished_recving={"a"}),
        KVConnectorTransferResults(finished_recving={"b"}, finished_sending={"c"}),
    )
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    take = connector.transfer_results_taker()
    assert take is not None
    step_kv_output = connector.post_forward(set())
    assert step_kv_output is not None and step_kv_output.finished_recving is None
    connector.poll()

    output = _empty_output()
    output.kv_connector_output = step_kv_output
    take(output)
    assert step_kv_output.finished_recving == {"a", "b"}
    assert step_kv_output.finished_sending == {"c"}

    later = _empty_output()
    take = connector.transfer_results_taker()
    assert take is not None
    take(later)
    assert later.kv_connector_output == KVConnectorOutput()


def test_worker_meta_stays_with_transfer_results(monkeypatch: pytest.MonkeyPatch):
    """A connector may also report a load's completion in its worker metadata
    (e.g. OffloadingConnector's completed_jobs); the scheduler needs it in the
    same output as the load's finished_recving."""
    connector = _polling_connector(
        monkeypatch,
        KVConnectorTransferResults(),
        KVConnectorTransferResults(finished_recving={"a"}),
    )
    backend = connector.kv_connector
    assert isinstance(backend, Mock)
    step_meta, poll_meta, merged_meta = Mock(), Mock(), Mock()
    step_meta.aggregate.return_value = merged_meta
    backend.build_connector_worker_meta.side_effect = [step_meta, poll_meta]
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    take = connector.transfer_results_taker()
    assert take is not None
    step_kv_output = connector.post_forward(set())
    assert step_kv_output is not None
    assert step_kv_output.kv_connector_worker_meta is None
    connector.poll()
    # Polls that find nothing leave worker metadata to the next step.
    connector.poll()
    assert backend.build_connector_worker_meta.call_count == 2

    output = _empty_output()
    output.kv_connector_output = step_kv_output
    take(output)
    assert step_kv_output.finished_recving == {"a"}
    assert step_kv_output.kv_connector_worker_meta is merged_meta
    step_meta.aggregate.assert_called_once_with(poll_meta)


def test_held_failures_stay_with_completions(monkeypatch: pytest.MonkeyPatch):
    connector = _polling_connector(
        monkeypatch,
        KVConnectorTransferResults(finished_recving={"a"}, failed_recving={"a"}),
    )
    backend = connector.kv_connector
    assert isinstance(backend, Mock)
    backend.get_block_ids_with_load_errors.return_value = {7}
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    connector.poll()

    output = copy(EMPTY_MODEL_RUNNER_OUTPUT)
    take = connector.transfer_results_taker()
    assert take is not None
    take(output)
    kv_output = output.kv_connector_output
    assert kv_output is not None
    assert kv_output.finished_recving == {"a"}
    assert kv_output.failed_recving == {"a"}
    assert kv_output.invalid_block_ids == {7}


def test_no_forward_output_takes_held_results(monkeypatch: pytest.MonkeyPatch):
    connector = _polling_connector(
        monkeypatch,
        KVConnectorTransferResults(finished_recving={"a"}),
        KVConnectorTransferResults(finished_recving={"b"}),
    )
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    connector.poll()

    output = connector.no_forward(
        _scheduler_output(False, has_pending_kv_transfers=True)
    )
    assert output is not EMPTY_MODEL_RUNNER_OUTPUT
    assert output.kv_connector_output is not None
    assert output.kv_connector_output.finished_recving == {"a", "b"}


def test_no_forward_output_defers_to_pending_output(monkeypatch: pytest.MonkeyPatch):
    """An output without GPU work must not take results while an earlier step's
    output, processed first, has yet to take them."""
    connector = _polling_connector(
        monkeypatch, KVConnectorTransferResults(finished_sending={"a"})
    )
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    take = connector.transfer_results_taker()
    assert take is not None
    connector.post_forward(set())

    empty = connector.no_forward(_scheduler_output(False))
    assert empty.kv_connector_output is None or not (
        empty.kv_connector_output.finished_sending
    )
    output = _empty_output()
    take(output)
    assert output.kv_connector_output is not None
    assert output.kv_connector_output.finished_sending == {"a"}


def test_no_polling_without_opt_in(monkeypatch: pytest.MonkeyPatch):
    connector = _make_connector(monkeypatch, [], polls=False)
    assert connector.transfer_results_taker() is None


def test_polling_paused_from_take_until_next_step(monkeypatch: pytest.MonkeyPatch):
    """Once an output takes held results, polling waits for the next step."""
    connector = _polling_connector(monkeypatch)
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    take = connector.transfer_results_taker()
    assert take is not None
    connector.post_forward(set())
    assert connector.next_poll_time() is not None

    take(_empty_output())
    assert connector.next_poll_time() is None

    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    assert connector.next_poll_time() is None
    connector.post_forward(set())
    assert connector.next_poll_time() is not None


def test_sync_load_failures_stay_with_their_step(monkeypatch: pytest.MonkeyPatch):
    """An earlier pending output must not take a later step's sync load failures,
    nor anything collected after them."""
    connector = _polling_connector(
        monkeypatch,
        KVConnectorTransferResults(failed_sync_recving={"sync"}),
        KVConnectorTransferResults(finished_recving={"async"}),
    )
    backend = connector.kv_connector
    assert isinstance(backend, Mock)
    earlier_take = connector.transfer_results_taker()

    connector.pre_forward(_scheduler_output(True, has_pending_kv_transfers=True))
    assert connector.next_poll_time() is None
    take = connector.transfer_results_taker()
    assert earlier_take is not None and take is not None
    backend.get_block_ids_with_load_errors.return_value = {7}
    connector.post_forward(set())
    backend.get_block_ids_with_load_errors.return_value = set()
    assert connector.next_poll_time() is not None
    connector.poll()

    earlier = _empty_output()
    earlier_take(earlier)
    assert earlier.kv_connector_output == KVConnectorOutput()
    output = _empty_output()
    take(output)
    assert output.kv_connector_output.invalid_block_ids == {7}
    assert output.kv_connector_output.failed_sync_recving == {"sync"}
    assert output.kv_connector_output.finished_recving == {"async"}


def test_sync_load_failure_alone_reaches_its_step(monkeypatch: pytest.MonkeyPatch):
    """A failed sync load is reported even when it is the step's only result."""
    connector = _polling_connector(
        monkeypatch, KVConnectorTransferResults(failed_sync_recving={"sync"})
    )
    connector.pre_forward(_scheduler_output(True, has_pending_kv_transfers=True))
    take = connector.transfer_results_taker()
    assert take is not None
    connector.post_forward(set())

    output = _empty_output()
    take(output)
    assert output.kv_connector_output.failed_sync_recving == {"sync"}


def test_poll_error_fails_next_step(monkeypatch: pytest.MonkeyPatch):
    connector = _polling_connector(monkeypatch)
    backend = connector.kv_connector
    assert isinstance(backend, Mock)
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
    poll first; the connector must not be called from another thread."""
    connector = _polling_connector(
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
    assert output.kv_connector_output.finished_recving == (
        {"a"} if on_model_thread else None
    )


def test_uncollected_outputs_do_not_strand_results(monkeypatch: pytest.MonkeyPatch):
    """Warmup outputs, and ones lost to a failed step, are never collected."""
    # set_disabled() changes the global connector.
    monkeypatch.setattr(
        kv_connector_module.kv_transfer_state, "_KV_CONNECTOR_AGENT", None
    )
    connector = _polling_connector(
        monkeypatch, KVConnectorTransferResults(finished_recving={"a"})
    )
    connector.set_disabled(True)
    assert connector.transfer_results_taker() is None
    connector.set_disabled(False)
    output = connector.no_forward(_scheduler_output(False))
    assert output.kv_connector_output is not None
    assert output.kv_connector_output.finished_recving == {"a"}

    lost, take = connector.transfer_results_taker(), connector.transfer_results_taker()
    assert lost is not None and take is not None
    take(_empty_output())
    backend = connector.kv_connector
    assert isinstance(backend, Mock)
    backend.get_transfer_results.side_effect = [
        KVConnectorTransferResults(finished_recving={"b"})
    ]
    output = connector.no_forward(_scheduler_output(False))
    assert output.kv_connector_output is not None
    assert output.kv_connector_output.finished_recving == {"b"}


def test_consecutive_sync_load_failures_stay_with_their_steps(
    monkeypatch: pytest.MonkeyPatch,
):
    """With async scheduling, the next step's results are collected before this
    step's output takes its own."""
    connector = _polling_connector(monkeypatch)
    backend = connector.kv_connector
    assert isinstance(backend, Mock)
    takes = []
    for block_id in (1, 2, 3):
        connector.pre_forward(_scheduler_output(True, has_pending_kv_transfers=True))
        takes.append(connector.transfer_results_taker())
        backend.get_block_ids_with_load_errors.return_value = {block_id}
        connector.post_forward(set())
    backend.get_block_ids_with_load_errors.return_value = set()
    connector.pre_forward(_scheduler_output(False, has_pending_kv_transfers=True))
    last_take = connector.transfer_results_taker()
    backend.get_transfer_results.side_effect = [
        KVConnectorTransferResults(finished_recving={"async"})
    ]
    connector.post_forward(set())

    outputs = []
    # Outputs are collected on another thread, which doesn't poll.
    connector._model_thread = -1
    for take in (*takes, last_take):
        assert take is not None
        output = _empty_output()
        take(output)
        outputs.append(output.kv_connector_output)
    assert [o.invalid_block_ids for o in outputs] == [{1}, {2}, {3}, set()]
    assert outputs[2].finished_recving == {"async"}
    assert not (outputs[0].finished_recving or outputs[1].finished_recving)


def _backend(connector: ActiveKVConnector) -> Mock:
    backend = connector.kv_connector
    assert isinstance(backend, Mock)
    return backend


def _input_batch() -> SimpleNamespace:
    return SimpleNamespace(idx_mapping=torch.tensor([0]), req_ids=["r"], num_tokens=1)


@pytest.mark.parametrize("capable", [False, True])
@pytest.mark.parametrize("has_sync_kv_loads", [False, True])
def test_sync_loads_start_before_state_prep(
    monkeypatch: pytest.MonkeyPatch,
    capable: bool,
    has_sync_kv_loads: bool,
):
    """A capable connector's sync loads start before the runner prepares state
    (e.g. the Mamba prefix-cache pre-copy, which reads loaded blocks), and
    pre_forward then does not bind or start them again."""
    events: list[str] = []
    connector = _make_connector(monkeypatch, events)
    _backend(connector).starts_sync_loads_before_state_prep = capable
    output = _scheduler_output(has_sync_kv_loads)
    early = capable and has_sync_kv_loads

    # The runner drains preemptions first, then starts sync loads.
    connector.handle_preemptions(output)
    connector.start_sync_loads(output, _input_batch())
    assert events == (["handle", "bind", "start"] if early else ["handle"])

    connector.pre_forward(output, _input_batch(), attn_metadata={})
    if early:
        assert events == ["handle", "bind", "start"]
    else:
        assert events == (
            ["handle", "bind", "start"] if has_sync_kv_loads else ["handle", "bind"]
        )

    connector.post_forward(set())
    # Loads start exactly once per step, sync or async.
    assert events.count("start") == 1
    if early:
        # Started without attention metadata, which does not exist yet.
        kwargs = _backend(connector).start_load_kv.call_args.kwargs
        assert "attn_metadata" not in kwargs
        assert kwargs["scheduler_output"] is output


def test_early_sync_load_start_applies_to_its_step_only(
    monkeypatch: pytest.MonkeyPatch,
):
    """If a step fails after its early start, the next step's pre_forward still
    binds and starts that step's loads."""
    events: list[str] = []
    connector = _make_connector(monkeypatch, events)
    _backend(connector).starts_sync_loads_before_state_prep = True

    first = _scheduler_output(True)
    connector.handle_preemptions(first)
    connector.start_sync_loads(first, _input_batch())
    events.clear()
    second = _scheduler_output(True)
    connector.handle_preemptions(second)
    connector.pre_forward(second, _input_batch(), attn_metadata={})
    assert events == ["handle", "bind", "start"]


def test_early_sync_load_start_keeps_its_failures(monkeypatch: pytest.MonkeyPatch):
    """Sync loads started before state preparation are tracked like those
    started in pre_forward(): polling pauses and their failures go to their
    own step's output, not to an earlier pending one."""
    connector = _polling_connector(monkeypatch)
    backend = _backend(connector)
    backend.starts_sync_loads_before_state_prep = True
    earlier_take = connector.transfer_results_taker()

    output = _scheduler_output(True, has_pending_kv_transfers=True)
    connector.handle_preemptions(output)
    connector.start_sync_loads(output, _input_batch())
    assert connector.next_poll_time() is None
    connector.pre_forward(output, _input_batch(), attn_metadata={})
    take = connector.transfer_results_taker()
    assert earlier_take is not None and take is not None
    backend.get_block_ids_with_load_errors.return_value = {7}
    connector.post_forward(set())
    backend.get_block_ids_with_load_errors.return_value = set()
    assert backend.start_load_kv.call_count == 1

    earlier = _empty_output()
    earlier_take(earlier)
    assert earlier.kv_connector_output == KVConnectorOutput()
    later = _empty_output()
    take(later)
    assert later.kv_connector_output.invalid_block_ids == {7}


def test_early_sync_load_start_binds_kv_checksums(monkeypatch: pytest.MonkeyPatch):
    """A step whose sync loads start before state preparation still binds its
    KV checksum requests, once and before the loads start."""
    events: list[str] = []
    worker = Mock(post_forward=Mock(return_value=None))
    worker.bind.side_effect = lambda _: events.append("checksum_bind")
    connector = _make_connector(monkeypatch, events, checksum_worker=worker)
    _backend(connector).starts_sync_loads_before_state_prep = True

    output = _scheduler_output(True)
    connector.start_sync_loads(output, _input_batch())
    connector.pre_forward(output, _input_batch(), attn_metadata={})
    assert events == ["bind", "checksum_bind", "start"]
    worker.bind.assert_called_once_with(output.kv_checksum_scheduled)


def test_multi_connector_starts_sync_loads_early_only_if_all_children_do():
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
    )

    def multi(*flags: bool) -> MultiConnector:
        connector = MultiConnector.__new__(MultiConnector)
        connector._connectors = [
            Mock(starts_sync_loads_before_state_prep=f) for f in flags
        ]
        return connector

    assert multi(True, True).starts_sync_loads_before_state_prep
    assert not multi(True, False).starts_sync_loads_before_state_prep
    assert not multi().starts_sync_loads_before_state_prep


def test_offloading_connector_starts_sync_loads_early():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnector,
    )

    connector = OffloadingConnector.__new__(OffloadingConnector)
    assert connector.starts_sync_loads_before_state_prep


def test_connector_reads_old_kv_before_block_reuse(vllm_runner, tmp_path):
    """Reassigning a KV block must preserve a connector's pending read."""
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


@pytest.mark.parametrize("postprocess_writes_kv", [False, True])
def test_sample_tokens_saves_kv_after_postprocess_kv_writes(
    monkeypatch: pytest.MonkeyPatch,
    postprocess_writes_kv: bool,
):
    """Without a speculator, postprocess can still write KV pages (ReplaySSM), so
    the save and the output's completion must come after it. Otherwise the save
    keeps its place before postprocess and no extra wait is added."""
    events: list[str] = []
    connector = _make_connector(monkeypatch, events)
    connector.requires_step_completion = True
    connector.pre_forward(_scheduler_output(False))
    events.clear()

    async_output = Mock()
    async_output.wait_for_stream.side_effect = lambda _: events.append("complete")
    monkeypatch.setattr(
        model_runner_module, "AsyncOutput", Mock(return_value=async_output)
    )
    runner = Mock(
        is_last_pp_rank=True,
        kv_connector=connector,
        model_state=SimpleNamespace(postprocess_writes_kv=postprocess_writes_kv),
        pcp_manager=None,
        pp_handler=None,
        speculator=None,
        aux_output_connector=None,
        num_speculative_steps=0,
    )
    runner.sample.return_value = (Mock(), Mock(), None)
    runner._get_num_drafted_and_verified.return_value = (None, None)
    runner.postprocess_sampled.side_effect = lambda *_: events.append("postprocess")

    GPUModelRunner.sample_tokens(runner, None)

    if postprocess_writes_kv:
        expected = "start results postprocess wait clear complete"
        async_output.wait_for_stream.assert_called_once_with(runner.main_stream)
    else:
        expected = "start wait results clear postprocess"
    assert events == expected.split()
