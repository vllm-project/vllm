# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for mori-io write_done routing (#51681)."""

import queue
import threading
import time
from collections import OrderedDict
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch

from vllm.config import KVTransferConfig, ParallelConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.moriio import (
    moriio_common,
    moriio_connector,
    moriio_engine,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    ROLE,
    LayerTransferPlan,
    MoRIIOConfig,
    MoRIIOConnectorMetadata,
    MoRIIOError,
    MoRIIOMode,
    RemoteAllocInfo,
    ReqMeta,
    WriteTask,
    WriteTransferState,
    get_port_offset,
    get_role,
    set_role,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector import (
    MoRIIOConnector,
    MoRIIOConnectorScheduler,
    MoRIIOConnectorWorker,
    _prefill_waits_for_decode_alloc,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
    MoRIIOWrapper,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_tp_mapping import (
    MoRIIOWriteTPMapping,
    compute_write_tp_mapping,
)
from vllm.v1.request import RequestStatus

from ..utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    make_moriio_writer,
)
from .test_moriio_connector import _setup_kv_transfer_request, create_vllm_config

pytestmark = pytest.mark.cpu_test


def _fake_worker(
    alloc: dict[str, Any],
    *,
    tp_rank: int = 0,
    world_size: int = 1,
    set_remote_dp_size_local: int | None = None,
) -> Any:
    wrapper = SimpleNamespace(
        done_remote_allocate_req_dict=alloc,
        lock=threading.Lock(),
        done_req_ids=[],
        sent_notifies=[],
        sent_fields=[],
        waited_statuses=[],
    )

    def send_notify(
        transfer_id, remote_ip, remote_port, message_type, message_fields=None
    ):
        wrapper.sent_notifies.append(
            (transfer_id, remote_ip, remote_port, message_type)
        )
        wrapper.sent_fields.append(message_fields)

    wrapper.send_notify = send_notify
    wrapper.waiting_for_transfer_complete = lambda statuses: (
        wrapper.waited_statuses.append(list(statuses))
    )
    wrapper._mark_transfer_terminal_locked = lambda transfer_id: None
    wrapper._is_transfer_terminal_locked = lambda transfer_id: False
    worker = SimpleNamespace(
        moriio_wrapper=wrapper,
        tp_rank=tp_rank,
        world_size=world_size,
        pp_rank=0,
        pp_size=1,
    )
    if set_remote_dp_size_local is not None:
        worker.remote_dp_size_local = set_remote_dp_size_local
    return worker


def _req_meta(
    *,
    transfer_id: str = "tA",
    remote_host: str = "10.0.0.1",
    multi_pod_hosts: list[str] | None = None,
    remote_dp_size: int = 16,
    remote_dp_size_local: int = 8,
    tp_size: int = 1,
) -> ReqMeta:
    return ReqMeta(
        transfer_id=transfer_id,
        local_block_ids=[[1]],
        remote_block_ids=[[2]],
        remote_host=remote_host,
        remote_port=1,
        remote_handshake_port=2,
        remote_notify_port=20000,
        remote_engine_id="remote-engine",
        tp_size=tp_size,
        remote_dp_size=remote_dp_size,
        multi_pod_hosts=list(multi_pod_hosts or []),
        remote_dp_size_local=remote_dp_size_local,
    )


def _write_task(
    transfer_id: str,
    remote_ip: str,
    *,
    multi_pod_hosts: list[str] | None = None,
    remote_dp_size_local: int = 0,
    remote_dp_size: int = 1,
    request_id: str = "req",
    tp_mapping: MoRIIOWriteTPMapping | None = None,
) -> WriteTask:
    return WriteTask(
        request_id=request_id,
        transfer_id=transfer_id,
        dst_engine_id="remote-engine",
        local_block_ids=[[1, 3]],
        remote_block_ids_hint=None,
        layer_name="layer0",
        event=None,
        remote_notify_port=20000,
        remote_ip=remote_ip,
        multi_pod_hosts=multi_pod_hosts or [],
        remote_dp_size_local=remote_dp_size_local,
        remote_dp_size=remote_dp_size,
        remote_tp_size=None if tp_mapping is None else tp_mapping.consumer_tp_size,
        tp_mapping=tp_mapping,
    )


# Prefill rank 1 of TP2 writing an MLA latent to decode TP4: ranks 2 and 3.
MLA_FANOUT = compute_write_tp_mapping(1, 2, 4, 1, True, False)


def _real_wrapper() -> MoRIIOWrapper:
    return MoRIIOWrapper()


def test_execute_write_task_ip_is_per_task_under_overwrite():
    alloc = {"tA": RemoteAllocInfo(block_ids=None, decode_dp_rank=0)}
    worker = _fake_worker(alloc)
    worker.multi_pod_hosts = ["10.0.0.2"]
    worker.remote_dp_size_local = 1

    writer = make_moriio_writer(worker)
    task_a = _write_task(
        "tA", "10.0.0.1", multi_pod_hosts=["10.0.0.1"], remote_dp_size_local=1
    )
    writer._execute_write_task(task_a)

    assert alloc["tA"].completion_remote_ip == "10.0.0.1"
    assert alloc["tA"].completion_remote_ip != "10.0.0.2"


def test_deferred_task_ip_is_per_task_under_overwrite():
    alloc = {"tA": RemoteAllocInfo(block_ids=None, decode_dp_rank=0)}
    worker = _fake_worker(alloc)
    worker.multi_pod_hosts = ["10.0.0.2"]
    worker.remote_dp_size_local = 1

    writer = make_moriio_writer(worker)
    task_a = _write_task(
        "tA", "10.0.0.1", multi_pod_hosts=["10.0.0.1"], remote_dp_size_local=1
    )
    writer._deferred_tasks["tA"] = [task_a]
    writer._process_deferred_tasks()

    assert alloc["tA"].completion_remote_ip == "10.0.0.1"
    assert writer._deferred_tasks == {}


def test_two_requests_resolve_distinct_hosts():
    alloc = {
        "tA": RemoteAllocInfo(block_ids=None, decode_dp_rank=0),
        "tB": RemoteAllocInfo(block_ids=None, decode_dp_rank=3),
    }
    worker = _fake_worker(alloc)
    writer = make_moriio_writer(worker)

    task_a = _write_task(
        "tA", "10.0.0.1", multi_pod_hosts=["10.0.0.1"], remote_dp_size_local=1
    )
    task_b = _write_task(
        "tB", "10.0.0.2", multi_pod_hosts=["10.0.0.2"], remote_dp_size_local=1
    )
    worker.multi_pod_hosts = ["10.0.0.2"]
    writer._execute_write_task(task_a)
    writer._execute_write_task(task_b)

    assert alloc["tA"].completion_remote_ip == "10.0.0.1"
    assert alloc["tB"].completion_remote_ip == "10.0.0.2"


def test_finalize_notify_port_uses_pod_local_rank():
    base = 20000
    info = RemoteAllocInfo(block_ids=None, decode_dp_rank=9)
    alloc = {"tA": info}
    worker = _fake_worker(alloc, tp_rank=0)
    writer = make_moriio_writer(worker)

    task = _write_task(
        "tA",
        "10.0.0.1",
        multi_pod_hosts=["10.0.0.1", "10.0.0.2"],
        remote_dp_size_local=8,
    )
    writer._execute_write_task(task)
    assert info.completion_remote_ip == "10.0.0.2"

    info.writes_expected = 1
    info.writes_done = 1
    writer._finalize_if_complete("tA", info)

    assert worker.moriio_wrapper.sent_notifies
    _tid, ip, port, mtype = worker.moriio_wrapper.sent_notifies[-1]
    assert mtype == "write_done"
    assert ip == "10.0.0.2"
    assert port == base + get_port_offset(9 % 8, 0, 1)


def test_finalize_port_ignores_stale_worker_dp_local():
    base = 20000
    info = RemoteAllocInfo(block_ids=None, decode_dp_rank=9)
    alloc = {"tA": info}
    worker = _fake_worker(alloc, tp_rank=0, set_remote_dp_size_local=1)
    writer = make_moriio_writer(worker)

    task = _write_task(
        "tA",
        "10.0.0.1",
        multi_pod_hosts=["10.0.0.1", "10.0.0.2"],
        remote_dp_size_local=8,
    )
    writer._execute_write_task(task)
    assert info.completion_notify_port == base + get_port_offset(9 % 8, 0, 1)

    info.writes_expected = 1
    info.writes_done = 1
    writer._finalize_if_complete("tA", info)

    _tid, _ip, port, mtype = worker.moriio_wrapper.sent_notifies[-1]
    assert mtype == "write_done"
    assert port == base + get_port_offset(9 % 8, 0, 1)
    assert port != base + get_port_offset(9 % 1, 0, 1)


def test_finalize_single_pod_port_uses_global_rank():
    base = 20000
    info = RemoteAllocInfo(block_ids=None, decode_dp_rank=3)
    alloc = {"tA": info}
    worker = _fake_worker(alloc, tp_rank=2, world_size=4)
    writer = make_moriio_writer(worker)

    task = _write_task("tA", "10.0.0.1", multi_pod_hosts=[], remote_dp_size_local=0)
    writer._execute_write_task(task)
    assert info.completion_remote_ip == "10.0.0.1"
    assert info.completion_notify_port == base + get_port_offset(3, 2, 4)

    info.writes_expected = 1
    info.writes_done = 1
    writer._finalize_if_complete("tA", info)

    _tid, _ip, port, _mtype = worker.moriio_wrapper.sent_notifies[-1]
    assert port == base + get_port_offset(3, 2, 4)


def test_execute_write_task_writes_every_fanout_target():
    info = RemoteAllocInfo(block_ids=[[2]], decode_dp_rank=0)
    alloc = {"tA": info}
    worker = _fake_worker(alloc)
    session_engine_ids: list[str] = []

    worker.get_engine_name_with_dp_tp = lambda engine_id, dp_rank, tp_rank: (
        f"{engine_id}_dp{dp_rank}_tp{tp_rank}"
    )

    def _get_built_session(engine_id: str):
        session_engine_ids.append(engine_id)
        return [engine_id], f"metadata-{engine_id}"

    worker._get_built_session = _get_built_session
    worker._is_mamba_layer = lambda layer_name: False
    worker._write_tp_mapping = lambda remote_tp_size, layer_name=None: MLA_FANOUT
    writer = make_moriio_writer(worker)
    write_sessions: list[list[str]] = []

    def _prepare_transfer_plan(
        task,
        request_info,
        remote_moriio_meta,
        remote_engine_id=None,
        target=None,
        tp_mapping=None,
    ):
        return SimpleNamespace(transfer_sizes=[])

    def _do_layer_write(plan, sessions):
        write_sessions.append(sessions)
        return [f"status-{sessions[0]}"]

    writer._prepare_transfer_plan = _prepare_transfer_plan
    writer._do_layer_write = _do_layer_write

    task = _write_task("tA", "10.0.0.1", tp_mapping=MLA_FANOUT)
    task.event = SimpleNamespace(synchronize=lambda: None)
    writer._execute_write_task(task)

    assert session_engine_ids == [
        "remote-engine_dp0_tp2",
        "remote-engine_dp0_tp3",
    ]
    assert write_sessions == [
        ["remote-engine_dp0_tp2"],
        ["remote-engine_dp0_tp3"],
    ]
    assert info.transfer_statuses == [
        "status-remote-engine_dp0_tp2",
        "status-remote-engine_dp0_tp3",
    ]


def test_fanout_write_done_notifies_every_target_after_completion():
    base = 20000
    info = RemoteAllocInfo(block_ids=None, decode_dp_rank=1)
    alloc = {"tA": info}
    worker = _fake_worker(alloc, tp_rank=0)
    writer = make_moriio_writer(worker)

    task = _write_task("tA", "10.0.0.1", tp_mapping=MLA_FANOUT)
    writer._execute_write_task(task)

    assert info.completion_notify_targets == {
        ("10.0.0.1", base + get_port_offset(1, 2, 4)): 1,
        ("10.0.0.1", base + get_port_offset(1, 3, 4)): 1,
    }

    info.writes_expected = 1
    info.transfer_statuses.extend(["write-to-tp2", "write-to-tp3"])
    writer._finalize_if_complete("tA", info)
    assert worker.moriio_wrapper.waited_statuses == []
    assert worker.moriio_wrapper.sent_notifies == []

    info.writes_done = 1
    writer._finalize_if_complete("tA", info)

    assert worker.moriio_wrapper.waited_statuses == [["write-to-tp2", "write-to-tp3"]]
    assert worker.moriio_wrapper.sent_notifies == [
        (
            "tA",
            "10.0.0.1",
            base + get_port_offset(1, 2, 4),
            "write_done",
        ),
        (
            "tA",
            "10.0.0.1",
            base + get_port_offset(1, 3, 4),
            "write_done",
        ),
    ]


def test_write_blocks_for_req_forwards_routing_to_schedule_write():
    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker.tp_rank = 0
    worker.world_size = 1
    worker.use_mla = False
    worker._has_mamba = False
    worker.model_config = SimpleNamespace(get_total_num_kv_heads=lambda: 8)
    captured: dict[str, Any] = {}

    def _capture_schedule_write_blocks(**kwargs: Any) -> None:
        captured.update(kwargs)

    worker.schedule_write_blocks = _capture_schedule_write_blocks  # type: ignore[method-assign]

    meta = _req_meta(
        remote_host="10.0.0.1",
        multi_pod_hosts=["10.0.0.1", "10.0.0.2"],
        remote_dp_size_local=8,
    )
    worker._write_blocks_for_req("req-a", meta, "layer0", kv_layer=None)

    assert captured["multi_pod_hosts"] == ["10.0.0.1", "10.0.0.2"]
    assert captured["remote_dp_size_local"] == 8
    assert captured["remote_ip"] == "10.0.0.1"
    assert captured["local_block_ids"] == [[1]]
    assert captured["remote_block_ids"] == [[2]]
    assert not hasattr(worker, "multi_pod_hosts")


def test_write_blocks_for_req_falls_back_when_multi_pod_hosts_empty():
    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker.tp_rank = 0
    worker.world_size = 1
    worker.use_mla = False
    worker._has_mamba = False
    worker.model_config = SimpleNamespace(get_total_num_kv_heads=lambda: 8)
    captured: dict[str, Any] = {}

    def _capture_schedule_write_blocks(**kwargs: Any) -> None:
        captured.update(kwargs)

    worker.schedule_write_blocks = _capture_schedule_write_blocks  # type: ignore[method-assign]

    meta = _req_meta(
        remote_host="10.0.0.9",
        multi_pod_hosts=[],
        remote_dp_size=4,
        remote_dp_size_local=0,
    )
    worker._write_blocks_for_req("req-b", meta, "layer0", kv_layer=None)

    assert captured["multi_pod_hosts"] == ["10.0.0.9"]
    assert captured["remote_dp_size_local"] == 4
    assert captured["local_block_ids"] == [[1]]
    assert captured["remote_block_ids"] == [[2]]


def test_write_blocks_for_req_schedules_mla_write_fanout():
    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker.tp_rank = 1
    worker.world_size = 2
    worker.use_mla = True
    worker._has_mamba = False
    captured: dict[str, Any] = {}

    def _capture_schedule_write_blocks(**kwargs: Any) -> None:
        captured.update(kwargs)

    worker.schedule_write_blocks = _capture_schedule_write_blocks  # type: ignore[method-assign]

    meta = _req_meta(tp_size=4)
    worker._write_blocks_for_req("req-c", meta, "layer0", kv_layer=None)

    assert captured["tp_mapping"].target_tp_ranks == (2, 3)
    assert captured["remote_tp_size"] == 4


class _FanoutSaveWorker(MoRIIOConnectorWorker):
    handshakes: list[str]
    writes: list[str]

    def _background_moriio_handshake(
        self, req_id: str, remote_engine_id: str, meta: ReqMeta
    ) -> None:
        self.handshakes.append(req_id)

    def _write_blocks_for_req(self, req_id: str, meta: ReqMeta, layer_name, kv_layer):
        self.writes.append(req_id)


def _fanout_save_worker(remote_agents: set[str]) -> _FanoutSaveWorker:
    worker = _FanoutSaveWorker.__new__(_FanoutSaveWorker)
    worker.is_producer = True
    worker.mode = MoRIIOMode.WRITE
    worker.tp_rank = 0
    worker.world_size = 1
    worker.pp_size = 1
    worker.use_mla = True
    worker._has_mamba = False
    worker.layer_to_spec = {}
    worker._transfer_layer_names = {"layer0"}
    worker._remote_agents = {engine_id: {"agent"} for engine_id in remote_agents}
    # Set by the handshake callback even when one of the targets failed.
    worker.write_ready_flags = {"10.0.0.1:2": True}
    worker._handshake_lock = threading.Lock()
    worker._ready_requests = queue.Queue()
    worker.moriio_config = SimpleNamespace(transfer_timeout=0.01)
    worker.handshakes = []
    worker.writes = []
    worker.moriio_wrapper = _real_wrapper()
    worker._writer = make_moriio_writer(worker)
    return worker


def test_fanout_write_retries_handshake_after_one_target_failed():
    worker = _fanout_save_worker({"10.0.0.1:2_dp0_tp0"})
    metadata = MoRIIOConnectorMetadata()
    metadata.reqs_to_save["req"] = _req_meta(tp_size=2)

    worker.save_kv_layer(metadata, "layer0", kv_layer=None, attn_metadata=None)

    assert worker.handshakes == ["req"]
    assert worker.writes == []


def test_fanout_write_proceeds_once_every_target_session_exists():
    worker = _fanout_save_worker({"10.0.0.1:2_dp0_tp0", "10.0.0.1:2_dp0_tp1"})
    metadata = MoRIIOConnectorMetadata()
    metadata.reqs_to_save["req"] = _req_meta(tp_size=2)

    worker.save_kv_layer(metadata, "layer0", kv_layer=None, attn_metadata=None)

    assert worker.handshakes == []
    assert worker.writes == ["req"]


def test_rank_with_nothing_to_write_does_not_wait_for_a_handshake():
    # MLA fan-in: prefill rank 1 of TP2 holds the same latent as rank 0, which
    # writes it to the single decode rank.
    worker = _fanout_save_worker(set())
    worker.tp_rank = 1
    worker.world_size = 2
    worker.write_ready_flags = {}
    worker.moriio_config = SimpleNamespace(transfer_timeout=30.0)
    metadata = MoRIIOConnectorMetadata()
    metadata.reqs_to_save["req"] = _req_meta(tp_size=1)

    start = time.monotonic()
    worker.save_kv_layer(metadata, "layer0", kv_layer=None, attn_metadata=None)

    assert time.monotonic() - start < 5
    assert worker.handshakes == []
    assert worker.writes == ["req"]


def test_save_kv_layer_ignores_layers_outside_the_transfer_groups():
    """A layer that reads another layer's KV cache (KV sharing) has no cache
    of its own, and a write queued for it would never complete."""
    metadata = MoRIIOConnectorMetadata()
    # Already bound to the writer, so save_kv_layer needs no MoRIIOWriter.
    metadata.reqs_to_save["req"] = _req_meta()
    metadata.reqs_to_save["req"].transfer_state = WriteTransferState()
    written_layers: list[str] = []
    connected = _fanout_save_worker({"10.0.0.1:2_dp0"})
    connected._write_blocks_for_req = (  # type: ignore[method-assign]
        lambda req_id, meta, layer_name, kv_layer: written_layers.append(layer_name)
    )
    unconnected = _fanout_save_worker(set())

    for layer_name in ("layer0", "layer1"):
        connected.save_kv_layer(metadata, layer_name, kv_layer=None, attn_metadata=None)
    unconnected.save_kv_layer(metadata, "layer1", kv_layer=None, attn_metadata=None)

    assert written_layers == ["layer0"]
    assert unconnected.handshakes == []


@pytest.mark.parametrize(
    ("params", "expected_ports"),
    [
        ({"remote_tp_size": 2}, [20000, 20001]),
        ({"tp_size": 8}, list(range(20000, 20008))),
        ({}, list(range(20000, 20004))),
        # TP2 x DP2 prefill: DP rank 1 listens at offsets 2 and 3.
        ({"remote_dp_rank": 1, "remote_tp_size": 2}, [20002, 20003]),
        ({"remote_dp_rank": 1, "tp_size": 2}, [20002, 20003]),
    ],
)
def test_release_reaches_every_prefill_rank_and_no_other(params, expected_ports):
    scheduler = MoRIIOConnectorScheduler.__new__(MoRIIOConnectorScheduler)
    scheduler.tp_size = 4
    sent: list[tuple[str, str, int]] = []
    scheduler._send_transfer_release = (  # type: ignore[method-assign]
        lambda transfer_id, host, port: sent.append((transfer_id, host, port))
    )

    scheduler._release_write_prefill_blocks(
        "req",
        {
            "transfer_id": "tA",
            "remote_dp_rank": 0,
            "remote_host": "10.0.0.1",
            "remote_notify_port": 20000,
            **params,
        },
    )

    assert sent == [("tA", "10.0.0.1", port) for port in expected_ports]


def test_deferred_write_timeout_fails_transfer_on_every_decode_rank(
    monkeypatch: pytest.MonkeyPatch,
):
    wrapper = _real_wrapper()
    sent: list[tuple[str, int, str]] = []
    monkeypatch.setattr(
        wrapper,
        "send_notify",
        lambda tid, ip, port, message_type, message_fields=None: sent.append(
            (ip, port, message_type)
        ),
    )
    writer = make_moriio_writer(
        SimpleNamespace(
            moriio_wrapper=wrapper, tp_rank=0, pp_rank=0, pp_size=1, world_size=1
        )
    )
    task = _write_task(
        "tA",
        "10.0.0.1",
        multi_pod_hosts=["10.0.0.1", "10.0.0.2"],
        remote_dp_size_local=2,
        remote_dp_size=4,
    )
    task.enqueue_time = time.perf_counter() - 2 * writer._defer_timeout
    writer._deferred_tasks["tA"] = [task]

    writer._process_deferred_tasks()

    assert writer._deferred_tasks == {}
    assert [ack.transfer_id for ack in wrapper.done_req_ids] == ["tA"]
    # Global DP ranks 0-3, two per pod: the owning rank is unknown.
    assert sent == [
        (host, 20000 + get_port_offset(local_rank, 0, 1), "write_failed")
        for host in ("10.0.0.1", "10.0.0.2")
        for local_rank in (0, 1)
    ]

    # A late decode allocation must not resurrect a write into freed blocks.
    with patch.object(moriio_engine, "get_role", return_value=ROLE.PRODUCER):
        wrapper._handle_remote_blocks_message(
            {"transfer_id": "tA", "block_notify_list": [7], "decode_rank": 1}
        )
    assert wrapper.done_remote_allocate_req_dict == {}


def test_deferred_write_timeout_notifies_every_fanout_target(
    monkeypatch: pytest.MonkeyPatch,
):
    wrapper = _real_wrapper()
    sent: list[tuple[str, int, str]] = []
    monkeypatch.setattr(
        wrapper,
        "send_notify",
        lambda tid, ip, port, message_type, message_fields=None: sent.append(
            (ip, port, message_type)
        ),
    )
    writer = make_moriio_writer(
        SimpleNamespace(
            moriio_wrapper=wrapper, tp_rank=0, pp_rank=0, pp_size=1, world_size=1
        )
    )
    task = _write_task(
        "tA",
        "10.0.0.1",
        remote_dp_size_local=2,
        remote_dp_size=2,
        tp_mapping=MLA_FANOUT,
    )
    task.enqueue_time = time.perf_counter() - 2 * writer._defer_timeout
    writer._deferred_tasks["tA"] = [task]

    writer._process_deferred_tasks()

    assert sent == [
        (
            "10.0.0.1",
            20000 + get_port_offset(dp_rank, tp_rank, 4),
            "write_failed",
        )
        for dp_rank in (0, 1)
        for tp_rank in (2, 3)
    ]


def test_write_scheduler_waits_for_worker_ack_past_defer_deadline():
    scheduler = SimpleNamespace(
        is_producer=True,
        mode=MoRIIOMode.WRITE,
        _wait_for_decode_alloc=False,
        _defer_timeout=60.0,
        _deferred_send_deadlines={"req-1": (time.monotonic() - 1.0, "tA")},
        _pending_sent_acks={},
        unmap_request_id=lambda *args, **kwargs: None,
    )
    output = SimpleNamespace(finished_sending=set())

    MoRIIOConnectorScheduler.update_connector_output(scheduler, output)
    assert output.finished_sending is None
    assert "req-1" in scheduler._deferred_send_deadlines

    output.finished_sending = {"req-1"}
    MoRIIOConnectorScheduler.update_connector_output(scheduler, output)
    assert output.finished_sending == {"req-1"}
    assert scheduler._deferred_send_deadlines == {}


@pytest.mark.parametrize("wait_for_decode_alloc", [False, True])
def test_write_producer_admits_request_after_decode_blocks(wait_for_decode_alloc):
    wrapper = _real_wrapper()
    if wait_for_decode_alloc:
        wrapper.new_allocated_transfer_ids = []
    worker = SimpleNamespace(
        _wait_for_decode_alloc=wait_for_decode_alloc,
        moriio_wrapper=wrapper,
        _failed_read_block_ids_to_zero=set(),
    )
    scheduler = SimpleNamespace(
        is_producer=True,
        mode=MoRIIOMode.WRITE,
        _wait_for_decode_alloc=wait_for_decode_alloc,
        _allocated_transfer_ids=set(),
        _finished_transfer_ids=OrderedDict(),
        _admission_deadlines={},
        _defer_timeout=60.0,
        _deferred_send_deadlines={},
        _pending_sent_acks={},
    )
    request = SimpleNamespace(
        kv_transfer_params={"do_remote_decode": True, "transfer_id": "tA"}
    )
    expected = (None, False) if wait_for_decode_alloc else (0, False)
    assert (
        MoRIIOConnectorScheduler.get_num_new_matched_tokens(scheduler, request, 0)
        == expected
    )

    with patch.object(moriio_engine, "get_role", return_value=ROLE.PRODUCER):
        wrapper._handle_structured_message(
            {"type": "remote_blocks", "transfer_id": "tA", "block_notify_list": [1]}
        )
    meta = MoRIIOConnectorWorker.build_connector_worker_meta(worker)
    assert wrapper.new_allocated_transfer_ids == ([] if wait_for_decode_alloc else None)
    output = SimpleNamespace(finished_sending=set(), kv_connector_worker_meta=meta)
    MoRIIOConnectorScheduler.update_connector_output(scheduler, output)

    assert MoRIIOConnectorScheduler.get_num_new_matched_tokens(
        scheduler, request, 0
    ) == (0, False)


def test_write_failed_is_reported_as_failed_recving_on_owning_rank():
    wrapper = _real_wrapper()
    with patch.object(moriio_engine, "get_role", return_value=ROLE.CONSUMER):
        for tid in ("tA", "tOtherRank"):
            wrapper._handle_structured_message(
                {"type": "write_failed", "transfer_id": tid}
            )
    worker = SimpleNamespace(
        mode=MoRIIOMode.WRITE,
        is_producer=False,
        moriio_wrapper=wrapper,
        transfer_id_to_request_id={"tA": "req-1"},
        _unmatched_write_failures=OrderedDict(),
        _failed_sync_recving=set(),
        get_finished=lambda: (set(), set()),
    )

    results = MoRIIOConnectorWorker.get_transfer_results(worker)

    assert results.finished_recving == {"req-1"}
    assert results.failed_recving == {"req-1"}
    assert wrapper.pop_finished_write_req_ids() == set()
    assert list(worker._unmatched_write_failures) == ["tOtherRank"]


def test_write_rejects_unmappable_tp_before_scheduling_any_layer(
    monkeypatch: pytest.MonkeyPatch,
):
    from unittest.mock import Mock

    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker._has_mamba = True
    worker.use_mla = False
    worker.tp_rank = 0
    worker.world_size = 2
    worker.model_config = SimpleNamespace(get_total_num_kv_heads=lambda: 8)
    monkeypatch.setattr(worker, "schedule_write_blocks", Mock())

    with pytest.raises(ValueError, match="multiple of the other"):
        worker._write_blocks_for_req(
            "req", _req_meta(tp_size=3), "attention", kv_layer=None
        )

    assert isinstance(worker.schedule_write_blocks, Mock)
    worker.schedule_write_blocks.assert_not_called()


@pytest.mark.parametrize(
    "notify,expected",
    [
        # Plain WRITE peers still send one flat attention list.
        ([7, 8], [[7, 8]]),
        # Hybrid WRITE sends one list per transfer group, kept as-is even
        # when the first group is empty (full attention hit, state only).
        ([[7], [9]], [[7], [9]]),
        ([[], [9]], [[], [9]]),
    ],
)
def test_remote_blocks_message_normalizes_to_grouped_block_ids(notify, expected):
    wrapper = _real_wrapper()
    with patch.object(moriio_engine, "get_role", return_value=ROLE.PRODUCER):
        wrapper._handle_remote_blocks_message(
            {"transfer_id": "tA", "block_notify_list": notify, "decode_rank": 2}
        )
    info = wrapper.done_remote_allocate_req_dict["tA"]
    assert info.block_ids == expected
    assert info.decode_dp_rank == 2


def test_empty_layer_plan_posts_no_rdma_write():
    from unittest.mock import Mock

    wrapper = SimpleNamespace(write_remote_data=Mock(), write_remote_data_single=Mock())
    writer = make_moriio_writer(SimpleNamespace(moriio_wrapper=wrapper))
    plan = LayerTransferPlan(
        request_id="req",
        transfer_id="tA",
        layer_name="layer0",
        sess_idx=0,
        transfer_local_offsets=[],
        transfer_remote_offsets=[],
        transfer_sizes=[],
    )

    assert writer._do_layer_write(plan, ["session"]) == []
    wrapper.write_remote_data.assert_not_called()
    wrapper.write_remote_data_single.assert_not_called()


@pytest.mark.parametrize("local_state", [[], [1, 2]])
def test_hybrid_write_requires_exactly_one_running_state_slot(local_state):
    worker = SimpleNamespace(
        _mamba_blocks_for_layer=lambda layer_name, block_ids: block_ids[1],
    )
    writer = make_moriio_writer(worker)
    task = _write_task("tA", "10.0.0.1")
    task.layer_name = "kda"
    task.local_block_ids = [[], local_state]

    with pytest.raises(MoRIIOError, match="one running-state slot"):
        writer._prepare_mamba_transfer_plans(task, RemoteAllocInfo(block_ids=[[], [9]]))


@pytest.mark.parametrize(
    ("dp_size", "tp_size", "expected_offsets"),
    [
        (2, 2, [[0, 1], [2, 3]]),
        (2, 3, [[0, 1, 2], [3, 4, 5]]),
        (3, 2, [[0, 1], [2, 3], [4, 5]]),
    ],
    ids=["dp2-tp2", "dp2-tp3", "dp3-tp2"],
)
def test_notify_ports_are_unique_across_tp_and_dp_ranks(
    monkeypatch, dp_size, tp_size, expected_offsets
):
    """Both listeners must match the explicit DP-by-TP port layout."""
    kv_config = KVTransferConfig(
        kv_connector="MoRIIOConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={
            "http_port": "8000",
            "handshake_port": "6301",
            "notify_port": "61005",
            "backend": "xgmi",
        },
    )
    monkeypatch.setattr(
        moriio_common, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    ports = []
    handshake_ports = []
    for dp_rank in range(dp_size):
        for tp_rank in range(tp_size):
            monkeypatch.setattr(
                moriio_common, "get_tensor_model_parallel_rank", lambda r=tp_rank: r
            )
            vllm_config = VllmConfig(
                kv_transfer_config=kv_config,
                parallel_config=ParallelConfig(
                    data_parallel_size=dp_size,
                    data_parallel_rank=dp_rank,
                    data_parallel_size_local=dp_size,
                ),
            )
            config = MoRIIOConfig.from_vllm_config(vllm_config)
            ports.append(config.notify_port)
            handshake_ports.append(config.handshake_port + config.port_offset)

    offsets = [offset for row in expected_offsets for offset in row]
    assert ports == [61005 + offset for offset in offsets]
    assert handshake_ports == [6301 + offset for offset in offsets]


_DECODE_HOST = "127.0.0.1"
_DECODE_PORT = 4789
_TOKEN_BUDGET = 64


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def producer_role():
    role = get_role()
    set_role(ROLE.PRODUCER)
    yield
    set_role(role)


@pytest.fixture
def scheduler_clock(monkeypatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(
        moriio_connector,
        "time",
        SimpleNamespace(
            monotonic=clock.monotonic, perf_counter=time.perf_counter, sleep=time.sleep
        ),
    )
    return clock


@pytest.fixture
def write_producer(monkeypatch, producer_role):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(
        torch.cuda, "Event", lambda: SimpleNamespace(record=lambda stream: None)
    )
    scheduler = create_scheduler(
        create_vllm_config(role="kv_producer", max_num_batched_tokens=_TOKEN_BUDGET)
    )
    wrapper = _real_wrapper()
    vars(wrapper).update(async_wait_reqid=lambda: None, paths={})
    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    vars(worker).update(
        is_producer=True,
        mode=MoRIIOMode.WRITE,
        tp_rank=0,
        world_size=1,
        pp_rank=0,
        pp_size=1,
        use_mla=False,
        _has_mamba=False,
        model_config=SimpleNamespace(get_total_num_kv_heads=lambda: 8),
        moriio_wrapper=wrapper,
        moriio_config=SimpleNamespace(transfer_timeout=30.0, defer_timeout=60.0),
        kv_caches={"layer0": None, "layer1": None},
        _transfer_layer_names={"layer0", "layer1"},
        _remote_agents={f"{_DECODE_HOST}:{_DECODE_PORT}_dp0": {"agent"}},
        write_ready_flags={f"{_DECODE_HOST}:{_DECODE_PORT}": True},
        _handshake_lock=threading.Lock(),
        _ready_requests=queue.Queue(),
        transfer_id_to_request_id={},
        _pending_unmapped_acks=[],
        _consumer_notification_counts={},
        _completed_consumer_notifications=set(),
        _completed_notification_owners={},
    )
    worker._writer = make_moriio_writer(worker)
    assert isinstance(scheduler.connector, MoRIIOConnector)
    assert scheduler.connector.connector_scheduler is not None
    return SimpleNamespace(
        scheduler=scheduler,
        connector=scheduler.connector.connector_scheduler,
        worker=worker,
        free_blocks=scheduler.kv_cache_manager.block_pool.get_num_free_blocks,
    )


def _add_write_request(producer, transfer_id: str, num_tokens: int):
    request = create_request(num_tokens=num_tokens, do_remote_decode=True)
    _setup_kv_transfer_request(
        request,
        remote_host=_DECODE_HOST,
        fake_port=_DECODE_PORT,
        fake_transfer_id=transfer_id,
    )
    producer.scheduler.add_request(request)
    return request


def _step(producer) -> None:
    scheduler, worker = producer.scheduler, producer.worker
    step = scheduler.schedule()
    metadata = step.kv_connector_metadata
    worker.start_load_kv(metadata)
    worker.wait_for_save(metadata)
    finished_sending, _ = worker.get_finished()
    requests = [scheduler.requests[req_id] for req_id in step.num_scheduled_tokens]
    output = create_model_runner_output(requests, finished_sending=finished_sending)
    output.sampled_token_ids = [
        [] if request.num_computed_tokens < request.num_prompt_tokens else sampled
        for request, sampled in zip(requests, output.sampled_token_ids)
    ]
    scheduler.update_from_output(step, output)


def _decode_releases(producer, transfer_id: str) -> None:
    producer.worker.moriio_wrapper._handle_structured_message(
        {"type": "release", "transfer_id": transfer_id, "consumer_tp_size": 1}
    )


class _WriteQueueDrained(Exception):
    pass


def _run_write_worker(writer) -> None:
    tasks = writer._write_task_q

    def next_task(timeout):
        try:
            return tasks.get_nowait()
        except queue.Empty:
            raise _WriteQueueDrained from None

    writer._write_task_q = SimpleNamespace(get=next_task)
    try:
        with pytest.raises(_WriteQueueDrained):
            writer._write_worker_loop()
    finally:
        writer._write_task_q = tasks


def test_decode_release_during_a_long_prefill_frees_its_blocks_when_it_finishes(
    write_producer, scheduler_clock
):
    producer = write_producer
    free_before = producer.free_blocks()
    request = _add_write_request(producer, "tA", num_tokens=4 * _TOKEN_BUDGET)

    _step(producer)
    _decode_releases(producer, "tA")
    _step(producer)
    scheduler_clock.now += 10 * producer.connector._defer_timeout
    _step(producer)
    _step(producer)

    assert request.is_finished()
    assert request.request_id not in producer.scheduler.requests
    assert producer.free_blocks() == free_before


def test_queued_request_frees_its_blocks_when_its_unmatched_release_was_dropped(
    write_producer,
):
    producer = write_producer
    running = _add_write_request(producer, "tA", num_tokens=4 * _TOKEN_BUDGET)
    queued = _add_write_request(producer, "tB", num_tokens=_TOKEN_BUDGET)
    _step(producer)
    _decode_releases(producer, "tB")
    _step(producer)
    assert producer.worker._pending_unmapped_acks
    # #50674 and #65690 drop unmatched releases after a timeout.
    producer.worker._pending_unmapped_acks.clear()
    _step(producer)
    _step(producer)
    assert running.is_finished()
    free_while_queued = producer.free_blocks()

    _step(producer)

    assert queued.is_finished()
    assert queued.request_id not in producer.scheduler.requests
    assert producer.free_blocks() == free_while_queued


@pytest.mark.parametrize("queued_writes", [False, True], ids=["unwritten", "queued"])
def test_request_reusing_an_ended_transfer_id_frees_its_blocks_when_it_finishes(
    write_producer, queued_writes
):
    producer = write_producer
    free_before = producer.free_blocks()
    first = _add_write_request(producer, "tA", num_tokens=_TOKEN_BUDGET)
    if queued_writes:
        _step(producer)
        _run_write_worker(producer.worker._writer)
        _decode_releases(producer, "tA")
        producer.worker._writer._process_deferred_tasks()
    else:
        _decode_releases(producer, "tA")
    _step(producer)
    assert first.request_id not in producer.scheduler.requests

    second = _add_write_request(producer, "tA", num_tokens=_TOKEN_BUDGET)
    _step(producer)

    assert second.is_finished()
    assert second.request_id not in producer.scheduler.requests
    assert producer.free_blocks() == free_before
    assert producer.worker._writer._write_task_q.empty()


def test_request_reusing_a_transfer_id_with_uncleared_writes_frees_its_blocks(
    write_producer,
):
    producer = write_producer
    free_before = producer.free_blocks()
    first = _add_write_request(producer, "tA", num_tokens=_TOKEN_BUDGET)
    _step(producer)
    _decode_releases(producer, "tA")
    _step(producer)
    assert first.request_id not in producer.scheduler.requests

    # The write worker has not yet dropped the queued writes of the first one.
    second = _add_write_request(producer, "tA", num_tokens=_TOKEN_BUDGET)
    _step(producer)
    _step(producer)

    assert "tA" in producer.worker._writer._scheduled_writes
    assert second.request_id not in producer.scheduler.requests
    assert producer.free_blocks() == free_before


def test_aborted_request_reusing_an_ended_transfer_id_frees_its_blocks(
    write_producer,
):
    producer = write_producer
    free_before = producer.free_blocks()
    first = _add_write_request(producer, "tA", num_tokens=_TOKEN_BUDGET)
    _decode_releases(producer, "tA")
    _step(producer)
    assert first.request_id not in producer.scheduler.requests

    second = _add_write_request(producer, "tA", num_tokens=4 * _TOKEN_BUDGET)
    _step(producer)
    producer.scheduler.finish_requests(
        second.request_id, RequestStatus.FINISHED_ABORTED
    )
    _step(producer)
    _step(producer)

    assert second.request_id not in producer.scheduler.requests
    assert producer.free_blocks() == free_before


@pytest.mark.parametrize("queued", [True, False], ids=["queued", "deferred"])
def test_release_of_a_transfer_with_scheduled_writes_leaves_no_writer_state(
    producer_role, queued
):
    wrapper = _real_wrapper()
    writer = make_moriio_writer(
        SimpleNamespace(moriio_wrapper=wrapper, world_size=1, pp_size=1)
    )
    for layer_name in ("layer0", "layer1"):
        task = _write_task("tA", "10.0.0.1")
        task.layer_name = layer_name
        assert writer.schedule_write(task)
    writer.seal_pending_transfers()
    if not queued:
        _run_write_worker(writer)
        assert len(writer._deferred_tasks["tA"]) == 2

    wrapper._handle_structured_message({"type": "release", "transfer_id": "tA"})
    writer._next_defer_sweep = 0.0
    _run_write_worker(writer)

    assert writer._deferred_tasks == {}
    assert "tA" not in writer._scheduled_writes
    assert "tA" not in writer._scheduled_layers
    assert "tA" not in writer._sealed_writes


def test_allocation_after_the_ready_check_wakes_the_deferred_task(producer_role):
    wrapper = _real_wrapper()
    writer = make_moriio_writer(
        SimpleNamespace(moriio_wrapper=wrapper, world_size=1, pp_size=1)
    )
    assert writer.schedule_write(_write_task("tA", "10.0.0.1"))
    is_remote_ready = writer._is_remote_ready

    def allocation_lands_after_the_check(task: WriteTask) -> bool:
        ready = is_remote_ready(task)
        wrapper._handle_remote_blocks_message(
            {"transfer_id": "tA", "block_notify_list": [7]}
        )
        return ready

    executed: list[WriteTask] = []
    vars(writer).update(
        _is_remote_ready=allocation_lands_after_the_check,
        _execute_write_task=executed.append,
        _next_defer_sweep=float("inf"),
    )
    _run_write_worker(writer)

    assert [task.transfer_id for task in executed] == ["tA"]
    assert writer._deferred_tasks == {}


def test_write_that_fails_after_a_release_leaves_no_writer_state(producer_role):
    wrapper = _real_wrapper()
    writer = make_moriio_writer(
        SimpleNamespace(moriio_wrapper=wrapper, world_size=1, pp_size=1)
    )
    assert writer.schedule_write(_write_task("tA", "10.0.0.1"))
    wrapper._handle_structured_message({"type": "release", "transfer_id": "tA"})

    writer._mark_request_done("tA")

    assert len(wrapper.done_req_ids) == 1
    assert "tA" not in writer._scheduled_writes
    assert "tA" not in writer._scheduled_layers


def test_parked_ack_of_an_aborted_prefill_is_dropped_after_the_defer_timeout(
    write_producer, scheduler_clock
):
    producer = write_producer
    free_before = producer.free_blocks()
    request = _add_write_request(producer, "tA", num_tokens=4 * _TOKEN_BUDGET)
    _step(producer)
    _decode_releases(producer, "tA")
    _step(producer)
    assert request.request_id in producer.connector._pending_sent_acks

    producer.scheduler.finish_requests(
        request.request_id, RequestStatus.FINISHED_ABORTED
    )
    scheduler_clock.now += producer.connector._defer_timeout + 1
    _step(producer)

    assert producer.connector._pending_sent_acks == {}
    assert request.request_id not in producer.scheduler.requests
    assert producer.free_blocks() == free_before


def _held_producer_scheduler():
    return SimpleNamespace(
        is_producer=True,
        mode=MoRIIOMode.WRITE,
        _wait_for_decode_alloc=True,
        _allocated_transfer_ids=set(),
        _finished_transfer_ids=OrderedDict(),
        _admission_deadlines={},
        _defer_timeout=60.0,
        _deferred_send_deadlines={},
        _pending_sent_acks={},
    )


def test_held_prefill_is_admitted_after_admission_deadline():
    scheduler = _held_producer_scheduler()
    request = SimpleNamespace(
        request_id="req-1",
        kv_transfer_params={"do_remote_decode": True, "transfer_id": "tA"},
    )
    get = MoRIIOConnectorScheduler.get_num_new_matched_tokens
    assert get(scheduler, request, 0) == (None, False)
    assert "tA" in scheduler._admission_deadlines

    # The decode never allocates: once the deadline passes, prefill anyway,
    # also on a later step if this one cannot schedule the request.
    scheduler._admission_deadlines["tA"] = time.monotonic() - 1.0
    assert get(scheduler, request, 0) == (0, False)
    assert get(scheduler, request, 0) == (0, False)


def test_decode_release_admits_held_prefill():
    wrapper = _real_wrapper()
    wrapper.new_allocated_transfer_ids = []
    worker = SimpleNamespace(
        _wait_for_decode_alloc=True,
        moriio_wrapper=wrapper,
        _failed_read_block_ids_to_zero=set(),
    )
    scheduler = _held_producer_scheduler()
    request = SimpleNamespace(
        request_id="req-1",
        kv_transfer_params={"do_remote_decode": True, "transfer_id": "tA"},
    )
    get = MoRIIOConnectorScheduler.get_num_new_matched_tokens
    assert get(scheduler, request, 0) == (None, False)

    # The decode aborted the request (or needs nothing from the prefill) and
    # releases the transfer instead of allocating it.
    with patch.object(moriio_engine, "get_role", return_value=ROLE.PRODUCER):
        wrapper._handle_structured_message({"type": "release", "transfer_id": "tA"})
    meta = MoRIIOConnectorWorker.build_connector_worker_meta(worker)
    output = SimpleNamespace(finished_sending=set(), kv_connector_worker_meta=meta)
    MoRIIOConnectorScheduler.update_connector_output(scheduler, output)

    assert get(scheduler, request, 0) == (0, False)


def test_decode_release_after_an_aborted_held_prefill_is_not_recorded(write_producer):
    producer = write_producer
    connector, worker = producer.connector, producer.worker
    connector._wait_for_decode_alloc = True
    vars(worker).update(
        _wait_for_decode_alloc=True, _failed_read_block_ids_to_zero=set()
    )
    worker.moriio_wrapper.new_allocated_transfer_ids = []
    request = _add_write_request(producer, "tA", num_tokens=_TOKEN_BUDGET)
    _step(producer)
    assert "tA" in connector._admission_deadlines

    # The client aborts the held prefill; the decode then aborts its request
    # too and only now releases the transfer.
    producer.scheduler.finish_requests(
        request.request_id, RequestStatus.FINISHED_ABORTED
    )
    _decode_releases(producer, "tA")
    meta = worker.build_connector_worker_meta()
    assert meta.allocated_transfer_ids == {"tA"}
    connector.update_connector_output(
        SimpleNamespace(finished_sending=set(), kv_connector_worker_meta=meta)
    )

    assert connector._allocated_transfer_ids == set()
    assert connector._admission_deadlines == {}


@pytest.mark.parametrize(
    ("extra", "mode", "expected"),
    [
        ({}, MoRIIOMode.WRITE, False),
        ({"prefill_admission": "immediate"}, MoRIIOMode.WRITE, False),
        ({"prefill_admission": "after_decode_alloc"}, MoRIIOMode.WRITE, True),
        ({"prefill_admission": "after_decode_alloc"}, MoRIIOMode.READ, False),
    ],
)
def test_prefill_admission_config(extra, mode, expected):
    config = SimpleNamespace(kv_connector_extra_config=extra)
    assert _prefill_waits_for_decode_alloc(config, mode) is expected


def test_prefill_admission_rejects_unknown_value():
    config = SimpleNamespace(kv_connector_extra_config={"prefill_admission": "on"})
    with pytest.raises(ValueError, match="prefill_admission"):
        _prefill_waits_for_decode_alloc(config, MoRIIOMode.WRITE)
