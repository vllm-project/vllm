# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import http.client
import json
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AsyncExitStack, ExitStack
from types import SimpleNamespace
from typing import cast
from urllib.parse import urlparse

import msgspec
import openai  # use the official client for correctness check
import pytest
import pytest_asyncio
import requests
import zmq

from tests.utils import RemoteOpenAIServer
from vllm.config import ParallelConfig, VllmConfig
from vllm.distributed.elastic_ep.external_elastic_ep import (
    ExternalElasticEPResizeRequest,
    ExternalElasticEPScaleConflict,
    ExternalElasticEPScaleCoordinator,
    ExternalElasticEPScalePhase,
    _ExternalElasticEPSharedStatus,
)
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port, make_zmq_socket
from vllm.v1.engine import ReconfigureDistributedRequest, ReconfigureRankType
from vllm.v1.engine.core_client import DPAsyncMPClient
from vllm.v1.executor import UniProcExecutor

MODEL_NAME = os.getenv("MODEL_NAME", "ibm-research/PowerMoE-3b")
ELASTIC_EP_MODEL_NAME = os.getenv(
    "ELASTIC_EP_MODEL_NAME", "deepseek-ai/DeepSeek-V2-Lite-Chat"
)

# Number of data parallel ranks for external LB testing
DP_SIZE = int(os.getenv("DP_SIZE", "2"))
# Default tensor parallel size to use
TP_SIZE = int(os.getenv("TP_SIZE", "1"))


class DictStore:
    def __init__(self, values: dict[str, bytes]):
        self.values = values
        self.writes: list[str] = []

    def check(self, keys: list[str]) -> bool:
        return all(key in self.values for key in keys)

    def get(self, key: str) -> bytes:
        return self.values[key]

    def set(self, key: str, value: bytes) -> None:
        self.writes.append(key)
        self.values[key] = value

    def compare_set(self, key: str, expected: bytes, desired: bytes) -> bytes:
        if self.values[key] == expected:
            self.set(key, desired)
        return self.values[key]


def test_external_elastic_ep_visible_epoch_has_bootstrap_and_phase(monkeypatch):
    client = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(
                data_parallel_size=2,
                data_parallel_master_port=12345,
                _data_parallel_master_port_list=[12346, 12347],
            )
        )
    )
    coordinator = ExternalElasticEPScaleCoordinator(cast("DPAsyncMPClient", client))
    control_store, reconfig_store = DictStore({}), DictStore({})
    coordinator.reconfig_store_ref = reconfig_store
    monkeypatch.setattr(
        coordinator, "_setup_reconfig_bootstrap", lambda: ("127.0.0.1", 12348)
    )
    epoch, bootstrap = coordinator._prepare_reconfig_bootstrap(
        control_store, 2, 3, "scale-1"
    )

    for store in (control_store, reconfig_store):
        # DictStore preserves insertion order: metadata must precede the epoch.
        assert list(store.values)[-1] == coordinator.key("current_epoch")
        assert store.get(coordinator.key(epoch, "bootstrap")) == msgspec.msgpack.encode(
            bootstrap
        )
        assert store.check([coordinator.key(epoch, "status")])
        assert store.get(coordinator.key("current_epoch")) == epoch.encode()
        monkeypatch.setattr(
            coordinator, "_get_reconfig_store", lambda store=store: store
        )
        assert coordinator.get_status().requested_data_parallel_size == 3


@pytest_asyncio.fixture
async def external_eep_coordinator():
    clients: list[DPAsyncMPClient] = []
    with ExitStack() as stack:
        ctx = stack.enter_context(zmq.Context())

        def create(dp_size: int = 2, dp_rank: int = 0):
            config = VllmConfig(
                parallel_config=ParallelConfig(
                    data_parallel_size=dp_size,
                    data_parallel_rank=dp_rank,
                    data_parallel_external_lb=True,
                    distributed_executor_backend="mp",
                    _coord_store_port=12345,
                )
            )
            address = f"tcp://127.0.0.1:{get_open_port()}"
            engine = stack.enter_context(ctx.socket(zmq.DEALER))
            engine.setsockopt(zmq.IDENTITY, dp_rank.to_bytes(2, "little"))
            engine.setsockopt(zmq.LINGER, 0)
            engine.connect(address)
            engine.send(b"")
            stats = stack.enter_context(
                make_zmq_socket(ctx, "tcp://127.0.0.1:0", zmq.XPUB, bind=True, linger=0)
            )
            client = DPAsyncMPClient(
                config,
                UniProcExecutor,
                collect_stats=False,
                client_addresses={
                    "input_address": address,
                    "output_address": f"tcp://127.0.0.1:{get_open_port()}",
                    "stats_update_address": stats.getsockopt_string(zmq.LAST_ENDPOINT),
                },
            )
            clients.append(client)
            return ExternalElasticEPScaleCoordinator(client)

        try:
            yield create
        finally:
            for client in clients:
                tasks = (
                    client.resources.stats_update_task,
                    client.resources.output_queue_task,
                )
                client.shutdown()
                await asyncio.gather(
                    *(task for task in tasks if task is not None),
                    return_exceptions=True,
                )
                client.resources.ctx.term()


def _operation_store(
    coordinator: ExternalElasticEPScaleCoordinator,
    *,
    phase: ExternalElasticEPScalePhase,
    epoch: str = "epoch-1",
    operation_id: str = "scale-1",
    target_dp_size: int = 3,
    effective_dp_size: int = 2,
    topology_known: bool = True,
    error: str | None = None,
) -> DictStore:
    bootstrap = ReconfigureDistributedRequest(
        new_data_parallel_size=target_dp_size,
        new_data_parallel_rank=ReconfigureRankType.KEEP_CURRENT_RANK,
        new_data_parallel_rank_local=ReconfigureRankType.KEEP_CURRENT_RANK,
        new_data_parallel_master_ip="127.0.0.1",
        new_data_parallel_master_port=1234,
        new_data_parallel_master_port_list=[1234],
        coord_store_port=4321,
    )
    status = _ExternalElasticEPSharedStatus(
        epoch=epoch,
        operation_id=operation_id,
        phase=phase,
        requested_dp_size=target_dp_size,
        effective_dp_size=effective_dp_size,
        topology_known=topology_known,
        committed_epoch=(
            epoch if phase == ExternalElasticEPScalePhase.COMPLETED else "initial"
        ),
        error=error,
    )
    return DictStore(
        {
            coordinator.key("current_epoch"): epoch.encode(),
            coordinator.key(epoch, "bootstrap"): msgspec.msgpack.encode(bootstrap),
            coordinator.key(epoch, "status"): msgspec.msgpack.encode(status),
        }
    )


def test_external_elastic_ep_status_reports_operation_state(
    external_eep_coordinator, monkeypatch
):
    coordinator = external_eep_coordinator()
    store = _operation_store(
        coordinator,
        phase=ExternalElasticEPScalePhase.COMMITTING,
        target_dp_size=2,
        effective_dp_size=3,
        topology_known=False,
    )
    monkeypatch.setattr(coordinator, "_get_reconfig_store", lambda: store)

    status = coordinator.get_status()

    assert status.operation_id == "scale-1"
    assert status.epoch == "epoch-1"
    assert status.phase == ExternalElasticEPScalePhase.COMMITTING
    assert status.requested_data_parallel_size == 2
    assert status.effective_data_parallel_size == 3
    assert not status.topology_known
    assert status.error is None


def test_external_elastic_ep_status_reports_failed_unknown_topology(
    external_eep_coordinator, monkeypatch
):
    coordinator = external_eep_coordinator()
    store = _operation_store(
        coordinator,
        phase=ExternalElasticEPScalePhase.FAILED,
        topology_known=False,
        error="commit failed",
    )
    monkeypatch.setattr(coordinator, "_get_reconfig_store", lambda: store)

    status = coordinator.get_status()

    assert status.phase == ExternalElasticEPScalePhase.FAILED
    assert status.error == "commit failed"
    assert not status.topology_known


@pytest.mark.parametrize("operation_id,target", [(None, 3), (None, 4), ("other", 3)])
def test_external_elastic_ep_commit_reports_active_before_unknown_topology(
    external_eep_coordinator, monkeypatch, operation_id, target
):
    coordinator = external_eep_coordinator()
    store = _operation_store(
        coordinator,
        phase=ExternalElasticEPScalePhase.COMMITTING,
        topology_known=False,
    )
    monkeypatch.setattr(
        "vllm.distributed.utils.get_cached_tcp_store_client", lambda *_: store
    )
    if operation_id is None and target == 3:
        status = coordinator.validate_request(target, operation_id)
        assert status.phase == ExternalElasticEPScalePhase.COMMITTING
        assert not status.topology_known
    else:
        with pytest.raises(ExternalElasticEPScaleConflict, match="already active"):
            coordinator.validate_request(target, operation_id)


def test_external_elastic_ep_unknown_topology_allows_only_same_operation(
    external_eep_coordinator, monkeypatch
):
    coordinator = external_eep_coordinator()
    store = _operation_store(
        coordinator,
        phase=ExternalElasticEPScalePhase.FAILED,
        topology_known=False,
        error="commit failed",
    )
    monkeypatch.setattr(coordinator, "_get_reconfig_store", lambda: store)

    status = coordinator.validate_request(3, "scale-1")
    assert status.phase == ExternalElasticEPScalePhase.FAILED

    with pytest.raises(ExternalElasticEPScaleConflict, match="restart or recover"):
        coordinator.validate_request(3, "scale-2")


def test_external_elastic_ep_bootstrap_rejects_unknown_topology(
    external_eep_coordinator,
):
    coordinator = external_eep_coordinator()
    store = _operation_store(
        coordinator,
        phase=ExternalElasticEPScalePhase.FAILED,
        topology_known=False,
        error="commit failed",
    )

    with pytest.raises(ExternalElasticEPScaleConflict, match="restart or recover"):
        coordinator._prepare_reconfig_bootstrap(store, 2, 3, "scale-2")


@pytest.mark.parametrize("snapshot", [None, b"invalid"])
def test_external_elastic_ep_unreadable_topology_rejects_new_operation(
    external_eep_coordinator, monkeypatch, snapshot
):
    coordinator = external_eep_coordinator()
    store = _operation_store(
        coordinator,
        phase=ExternalElasticEPScalePhase.FAILED,
        error="prepare failed",
    )
    status_key = coordinator.key("epoch-1", "status")
    if snapshot is None:
        del store.values[status_key]
    else:
        store.set(status_key, snapshot)
    monkeypatch.setattr(coordinator, "_get_reconfig_store", lambda: store)

    with pytest.raises((RuntimeError, msgspec.DecodeError)):
        coordinator.validate_request(3, "scale-2")


def test_external_elastic_ep_status_is_atomic_during_completion(
    external_eep_coordinator, monkeypatch
):
    coordinator = external_eep_coordinator()
    status_key = coordinator.key("epoch-1", "status")

    class CompletingStore(DictStore):
        complete = False

        def get(self, key):
            value = super().get(key)
            if key == status_key and self.complete:
                self.complete = False
                coordinator._publish_phase(
                    self, None, "epoch-1", ExternalElasticEPScalePhase.COMPLETED
                )
            return value

    store = CompletingStore(
        _operation_store(
            coordinator,
            phase=ExternalElasticEPScalePhase.COMMITTING,
            topology_known=False,
        ).values
    )
    monkeypatch.setattr(
        "vllm.distributed.utils.get_cached_tcp_store_client", lambda *_: store
    )
    before = coordinator.get_status()
    store.complete = True

    racing = coordinator.get_status()
    after = coordinator.get_status()

    assert racing == before
    assert racing.phase == ExternalElasticEPScalePhase.COMMITTING
    assert not racing.topology_known
    assert after.phase == ExternalElasticEPScalePhase.COMPLETED
    assert after.effective_data_parallel_size == 3
    assert after.topology_known
    assert after.topology_token != racing.topology_token


def test_external_elastic_ep_failure_wins_over_a_racing_commit(
    external_eep_coordinator,
):
    coordinator = external_eep_coordinator()
    status_key = coordinator.key("epoch-1", "status")
    reconfig_store = _operation_store(
        coordinator, phase=ExternalElasticEPScalePhase.PREPARING
    )

    class FailingStore(DictStore):
        fail = True

        def compare_set(self, key, expected, desired):
            if self.fail:
                assert key == status_key
                self.fail = False
                coordinator._publish_phase(
                    self,
                    reconfig_store,
                    "epoch-1",
                    ExternalElasticEPScalePhase.FAILED,
                    error="rank failed",
                )
            return super().compare_set(key, expected, desired)

    control_store = FailingStore(
        _operation_store(
            coordinator,
            phase=ExternalElasticEPScalePhase.COMMITTING,
            topology_known=False,
        ).values
    )
    with pytest.raises(RuntimeError, match="rank failed"):
        coordinator._publish_phase(
            control_store,
            reconfig_store,
            "epoch-1",
            ExternalElasticEPScalePhase.COMPLETED,
        )

    assert control_store.get(status_key) == reconfig_store.get(status_key)
    status = coordinator._read_shared_status(reconfig_store)
    assert status is not None
    assert status.phase == ExternalElasticEPScalePhase.FAILED
    assert not status.topology_known
    assert status.committed_epoch == "initial"


@pytest.mark.parametrize(
    "phase",
    [
        ExternalElasticEPScalePhase.PREPARING,
        ExternalElasticEPScalePhase.COMPLETED,
        ExternalElasticEPScalePhase.FAILED,
    ],
)
def test_external_elastic_ep_accepts_retry_of_same_operation(
    external_eep_coordinator, monkeypatch, phase
):
    coordinator = external_eep_coordinator()
    store = _operation_store(
        coordinator,
        phase=phase,
    )
    monkeypatch.setattr(coordinator, "_get_reconfig_store", lambda: store)

    status = coordinator.validate_request(3, "scale-1")

    assert status.operation_id == "scale-1"
    assert status.requested_data_parallel_size == 3
    assert status.phase == phase


@pytest.mark.parametrize(
    ("target_dp_size", "operation_id"),
    [(4, "scale-1"), (3, "scale-2")],
)
def test_external_elastic_ep_rejects_conflicting_operation(
    external_eep_coordinator,
    monkeypatch,
    target_dp_size: int,
    operation_id: str,
):
    coordinator = external_eep_coordinator()
    store = _operation_store(
        coordinator,
        phase=ExternalElasticEPScalePhase.PREPARING,
    )
    monkeypatch.setattr(coordinator, "_get_reconfig_store", lambda: store)

    with pytest.raises(ExternalElasticEPScaleConflict):
        coordinator.validate_request(
            target_dp_size,
            operation_id,
        )


def test_external_elastic_ep_rejects_token_from_replaced_instance(
    external_eep_coordinator, monkeypatch
):
    store = DictStore({})
    monkeypatch.setattr(
        "vllm.distributed.utils.get_cached_tcp_store_client", lambda *_: store
    )
    previous = external_eep_coordinator()
    replacement = external_eep_coordinator()
    request = ExternalElasticEPResizeRequest(
        operation_id="scale-1",
        base_topology_token=previous.get_status().topology_token,
        new_data_parallel_size=3,
        drain_timeout=120,
    )

    with pytest.raises(ExternalElasticEPScaleConflict, match="token is stale"):
        replacement.accept_request(request)

    assert replacement.get_status().local_submission is None


def test_external_elastic_ep_replays_the_original_token(
    external_eep_coordinator, monkeypatch
):
    coordinator = external_eep_coordinator()
    store = DictStore({})
    monkeypatch.setattr(
        "vllm.distributed.utils.get_cached_tcp_store_client", lambda *_: store
    )
    request = ExternalElasticEPResizeRequest(
        operation_id="scale-1",
        base_topology_token=coordinator.get_status().topology_token,
        new_data_parallel_size=2,
        drain_timeout=120,
    )
    accepted = coordinator.accept_request(request)
    assert coordinator.accept_request(request) == accepted

    coordinator.record_participation(request.operation_id)
    coordinator.record_participation(request.operation_id, finished=True)
    status = coordinator.get_status()
    assert status.topology_token != request.base_topology_token
    assert status.local_submission is not None and status.local_submission.finished
    assert coordinator.accept_request(request) == status.local_submission

    changed = msgspec.structs.replace(
        request, base_topology_token=status.topology_token
    )
    with pytest.raises(ExternalElasticEPScaleConflict, match="different immutable"):
        coordinator.accept_request(changed)


@pytest.mark.parametrize("started", [False, True])
def test_external_elastic_ep_receipt_preserves_whether_execution_started(
    external_eep_coordinator, monkeypatch, started
):
    coordinator = external_eep_coordinator()
    store = DictStore({})
    monkeypatch.setattr(
        "vllm.distributed.utils.get_cached_tcp_store_client", lambda *_: store
    )
    request = ExternalElasticEPResizeRequest(
        operation_id="scale-1",
        base_topology_token=coordinator.get_status().topology_token,
        new_data_parallel_size=2,
        drain_timeout=120,
    )
    coordinator.accept_request(request)
    if started:
        coordinator.record_participation(request.operation_id)
    coordinator.record_participation(request.operation_id, error="local failure")

    receipt = coordinator.accept_request(request)
    assert receipt.error == "local failure"
    assert receipt.finished
    assert receipt.started == started


@pytest.mark.asyncio
async def test_external_elastic_ep_bootstrap_rejects_other_operation(
    external_eep_coordinator,
):
    coordinator = external_eep_coordinator(dp_rank=1)
    store = _operation_store(
        coordinator,
        phase=ExternalElasticEPScalePhase.PREPARING,
    )
    store.set(coordinator.key("epoch-1", "prepared"), b"1")

    with pytest.raises(ExternalElasticEPScaleConflict):
        await coordinator._wait_for_bootstrap(
            store,
            requested_new_dp_size=3,
            operation_id="scale-2",
        )


@pytest.mark.asyncio
async def test_external_elastic_ep_bootstrap_skips_unrelated_safe_failure(
    external_eep_coordinator, monkeypatch
):
    coordinator = external_eep_coordinator(dp_rank=1)
    store = _operation_store(
        coordinator,
        phase=ExternalElasticEPScalePhase.FAILED,
        error="operation A prepare failed",
    )
    monkeypatch.setattr(coordinator, "_get_reconfig_store", lambda: store)
    replay = coordinator.validate_request(3, "scale-1")
    assert replay.terminal
    assert coordinator.active_epoch is None

    async def publish_next_operation(backoff_step):
        assert backoff_step == 0
        store.values.update(
            _operation_store(
                coordinator,
                phase=ExternalElasticEPScalePhase.PREPARING,
                epoch="epoch-2",
                operation_id="scale-2",
            ).values
        )
        store.set(coordinator.key("epoch-2", "prepared"), b"1")
        return backoff_step + 1

    monkeypatch.setattr(coordinator, "_sleep_with_backoff", publish_next_operation)

    epoch, bootstrap = await coordinator._wait_for_bootstrap(store, 3, "scale-2")

    assert epoch == "epoch-2"
    assert bootstrap.new_data_parallel_size == 3
    assert coordinator.active_epoch is None
    assert coordinator._get_error(store, "epoch-1") == "operation A prepare failed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation_id", "target_dp_size", "topology_known", "error_type", "message"),
    [
        ("scale-1", 3, True, RuntimeError, "prepare failed"),
        ("scale-1", 4, True, ExternalElasticEPScaleConflict, "already targets"),
        ("scale-2", 3, False, ExternalElasticEPScaleConflict, "restart or recover"),
    ],
)
async def test_external_elastic_ep_bootstrap_preserves_failure_guards(
    external_eep_coordinator,
    operation_id,
    target_dp_size,
    topology_known,
    error_type,
    message,
):
    coordinator = external_eep_coordinator(dp_rank=1)
    store = _operation_store(
        coordinator,
        phase=ExternalElasticEPScalePhase.FAILED,
        topology_known=topology_known,
        error="prepare failed",
    )

    with pytest.raises(error_type, match=message):
        await coordinator._wait_for_bootstrap(store, target_dp_size, operation_id)


def test_external_elastic_ep_calculates_target_expert_redundancy():
    client = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(get_num_experts=lambda: 128),
            parallel_config=SimpleNamespace(
                eplb_config=SimpleNamespace(num_redundant_experts=0)
            ),
        )
    )
    coordinator = ExternalElasticEPScaleCoordinator(cast("DPAsyncMPClient", client))

    assert coordinator._calculate_num_redundant_experts(2, 3) == 64


@pytest.mark.asyncio
@pytest.mark.parametrize("dp_rank", range(4))
async def test_validate_expert_capacity_on_every_rank(dp_rank, monkeypatch):
    """Validate expert capacity on every rank before waiting for an epoch."""
    client = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(get_num_experts=lambda: 128),
            parallel_config=SimpleNamespace(
                data_parallel_rank=dp_rank,
                elastic_ep_max_dp_size=4,
                data_parallel_master_ip="127.0.0.1",
                _coord_store_port=12345,
                eplb_config=SimpleNamespace(num_redundant_experts=0),
            ),
        )
    )
    coordinator = ExternalElasticEPScaleCoordinator(cast("DPAsyncMPClient", client))
    store = DictStore({})
    monkeypatch.setattr(
        "vllm.distributed.utils.get_cached_tcp_store_client", lambda *args: store
    )

    with pytest.raises(ValueError, match="cannot retain all model experts"):
        await asyncio.wait_for(coordinator.prepare(4, 2), timeout=1)

    assert not store.values
    assert coordinator.prepared_scale is None


@pytest.mark.asyncio
async def test_external_elastic_ep_late_rank_observes_epoch_error():
    coordinator = ExternalElasticEPScaleCoordinator(
        cast("DPAsyncMPClient", SimpleNamespace())
    )
    epoch = "failed-epoch"
    store = _operation_store(
        coordinator,
        epoch=epoch,
        phase=ExternalElasticEPScalePhase.FAILED,
        error="scale failed",
    )

    with pytest.raises(RuntimeError, match="scale failed"):
        await coordinator._wait_for_bootstrap(store, requested_new_dp_size=3)


class ExternalLBServerManager:
    """Manages data parallel vLLM server instances for external
    load balancer testing."""

    def __init__(
        self,
        model_name: str,
        dp_size: int,
        api_server_count: int,
        base_server_args: list,
        tp_size: int = TP_SIZE,
    ):
        self.model_name = model_name
        self.dp_size = dp_size
        self.tp_size = tp_size
        self.api_server_count = api_server_count
        self.base_server_args = base_server_args
        self.servers: list[tuple[RemoteOpenAIServer, list[str]]] = []
        self.server_threads: list[threading.Thread] = []

    def start_rank(
        self,
        rank: int,
        dp_size: int | None = None,
        elastic_ep_scale_up_launch: bool = False,
        extra_args: list[str] | None = None,
    ) -> tuple[RemoteOpenAIServer, list[str]]:
        """Start one externally managed DP rank."""
        dp_size = self.dp_size if dp_size is None else dp_size
        server_args = self.base_server_args.copy()
        server_args.extend(
            [
                "--data-parallel-size",
                str(dp_size),
                "--data-parallel-rank",
                str(rank),
                "--data-parallel-size-local",
                "1",
                "--tensor-parallel-size",
                str(self.tp_size),
                "--port",
                str(8000 + rank),
                "--api-server-count",
                str(self.api_server_count),
            ]
        )

        env_dict = {
            "VLLM_SERVER_DEV_MODE": "1",
        }
        if not current_platform.is_xpu():
            env_dict[current_platform.device_control_env_var] = ",".join(
                str(current_platform.device_id_to_physical_device_id(i))
                for i in range(rank * self.tp_size, (rank + 1) * self.tp_size)
            )
        if elastic_ep_scale_up_launch:
            env_dict["VLLM_ELASTIC_EP_SCALE_UP_LAUNCH"] = "1"
        if extra_args:
            server_args.extend(extra_args)

        server = RemoteOpenAIServer(
            self.model_name,
            server_args,
            auto_port=False,
            env_dict=env_dict,
        )
        print(
            f"Server rank {rank} started successfully with "
            f"{self.api_server_count} API servers"
        )
        server_and_args = (server, server_args)
        self.servers.append(server_and_args)
        return server_and_args

    def __enter__(self) -> list[tuple[RemoteOpenAIServer, list[str]]]:
        """Start all initial server instances for external LB mode."""
        start_errors: list[Exception] = []
        for rank in range(self.dp_size):
            # Use a thread to start each server to allow parallel initialization
            def start_server(r: int):
                try:
                    self.start_rank(r)
                except Exception as e:
                    print(f"Failed to start server rank {r}: {e}")
                    start_errors.append(e)

            thread = threading.Thread(target=start_server, args=(rank,))
            thread.start()

            self.server_threads.append(thread)

        # Wait for all servers to start
        for thread in self.server_threads:
            thread.join()

        if start_errors:
            start_error = start_errors[0]
            raise RuntimeError("Failed to start external LB servers") from start_error

        # Give servers additional time to fully initialize and coordinate
        time.sleep(2)

        if len(self.servers) != self.dp_size:
            raise Exception("Servers failed to start")

        return self.servers

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Stop all server instances."""
        servers = [s for s, _ in self.servers]
        self.servers.clear()
        try:
            RemoteOpenAIServer.shutdown_many(servers)
        except Exception as e:
            print(f"Error stopping servers: {e}")


@pytest.fixture(scope="module")
def default_server_args():
    return [
        # use half precision for speed and memory savings in CI environment
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "128",
        "--enforce-eager",
    ]


@pytest.fixture(
    scope="module",
    params=[(1, False), (4, False), (1, True)],
    ids=["api-1-standard", "api-4-standard", "api-1-ep-enabled"],
)
def server_manager(request, default_server_args):
    api_server_count, enable_expert_parallel = request.param
    server_args = default_server_args.copy()
    if enable_expert_parallel:
        server_args.append("--enable-expert-parallel")

    server_manager = ExternalLBServerManager(
        MODEL_NAME, DP_SIZE, api_server_count, server_args
    )

    with server_manager:
        yield server_manager


@pytest.fixture
def servers(server_manager):
    return server_manager.servers


@pytest_asyncio.fixture
async def clients(servers: list[tuple[RemoteOpenAIServer, list[str]]]):
    # Create a client for each server
    async with AsyncExitStack() as stack:
        yield [
            await stack.enter_async_context(server.get_async_client())
            for server, _ in servers
        ]


def _get_parallel_config(server: RemoteOpenAIServer):
    response = requests.get(server.url_for("server_info?config_format=json"))
    response.raise_for_status()

    vllm_config = response.json()["vllm_config"]
    return vllm_config["parallel_config"]


def _assert_expert_parallel_config(
    servers: list[tuple[RemoteOpenAIServer, list[str]]],
):
    for server, server_args in servers:
        expected = "--enable-expert-parallel" in server_args
        parallel_config = _get_parallel_config(server)
        assert parallel_config["enable_expert_parallel"] is expected


def _send_scale_command(
    server: RemoteOpenAIServer, new_dp_size: int
) -> requests.Response:
    return requests.post(
        server.url_for("scale_elastic_ep"),
        json={"new_data_parallel_size": new_dp_size},
        timeout=600,
    )


def _wait_for_scale_requests_to_start(
    scale_requests: list[Future[requests.Response]],
    timeout: float = 30,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for request in scale_requests:
            if request.done():
                response = request.result()
                pytest.fail(
                    "Scale request finished before the new rank was launched: "
                    f"{response.status_code} {response.text}"
                )

        if all(request.running() for request in scale_requests):
            return
        time.sleep(0.1)

    pytest.fail("Timed out waiting for all scale requests to start")


@pytest.mark.distributed(num_gpus=3)
@pytest.mark.skipif(
    not current_platform.is_cuda_alike()
    or TP_SIZE != 1
    or current_platform.device_count() < 3,
    reason="External Elastic EP scale-up requires three GPUs with TP_SIZE=1",
)
@pytest.mark.skipif(
    os.getenv("VLLM_USE_RUST_FRONTEND") == "1",
    reason="Elastic EP scaling is not supported by the Rust frontend",
)
@pytest.mark.parametrize("bounded_submission", [False, True])
def test_external_lb_elastic_ep_scale_up(
    default_server_args, monkeypatch, bounded_submission
) -> None:
    """A lost acceptance response cannot cancel native grow/shrink execution."""
    monkeypatch.setenv("VLLM_ELASTIC_EP_DRAIN_REQUESTS", "1")
    server_args = [
        *default_server_args,
        "--enable-expert-parallel",
        "--all2all-backend",
        "allgather_reducescatter",
        "--attention-backend",
        "TRITON_MLA",
        "--enable-elastic-ep",
        "--elastic-ep-max-dp-size",
        "3",
        "--enable-eplb",
        "--eplb-config",
        '{"communicator":"pynccl","num_redundant_experts":0,"use_async":false}',
    ]
    server_manager = ExternalLBServerManager(
        ELASTIC_EP_MODEL_NAME,
        dp_size=2,
        api_server_count=1,
        base_server_args=server_args,
    )

    with server_manager:
        existing_servers = [server for server, _ in server_manager.servers]
        initial = {
            server.url_root: _external_elastic_ep_status(server)
            for server in existing_servers
        }
        payloads = {
            server.url_root: {
                "operation_id": "bounded-grow",
                "base_topology_token": initial[server.url_root]["topology_token"],
                "new_data_parallel_size": 3,
                "drain_timeout": 120,
            }
            for server in existing_servers
        }
        first = existing_servers[0]
        payload = payloads[first.url_root]
        stale = requests.post(
            first.url_for("scale_elastic_ep"),
            json=payload
            | {
                "base_topology_token": initial[existing_servers[1].url_root][
                    "topology_token"
                ]
            },
            timeout=10,
        )
        assert stale.status_code == 409, stale.text
        assert _external_elastic_ep_status(first)["local_submission"] is None
        with ThreadPoolExecutor(max_workers=2) as executor:
            if bounded_submission:
                server = existing_servers[0]
                address = urlparse(server.url_root)
                connection = http.client.HTTPConnection(
                    address.hostname, address.port, timeout=10
                )
                try:
                    connection.request(
                        "POST",
                        "/scale_elastic_ep",
                        body=json.dumps(
                            payloads[server.url_root] | {"blocking": False}
                        ),
                        headers={"Content-Type": "application/json"},
                    )
                finally:
                    connection.close()
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline:
                    receipt = _external_elastic_ep_status(server)["local_submission"]
                    if receipt is not None:
                        assert receipt["request"] == payloads[server.url_root]
                        assert not receipt["finished"]
                        assert receipt["error"] is None
                        break
                    time.sleep(0.1)
                else:
                    pytest.fail("Disconnected caller left no native receipt")
                for server in existing_servers:
                    payload = payloads[server.url_root]
                    response = _submit_scale_command(server, payload)
                    assert response.status_code == 202, response.text
                    receipt = response.json()
                    assert receipt["request"] == payload
                    assert receipt["local_size"] == 1
                    assert not receipt["finished"]
                    assert receipt["error"] is None
                    conflict = _submit_scale_command(
                        server, payload | {"new_data_parallel_size": 2}
                    )
                    assert conflict.status_code == 409, conflict.text
                scale_requests = []
            else:
                scale_requests = [
                    executor.submit(
                        requests.post,
                        server.url_for("scale_elastic_ep"),
                        json=payloads[server.url_root],
                        timeout=600,
                    )
                    for server in existing_servers
                ]
                _wait_for_scale_requests_to_start(scale_requests)
                for server in existing_servers:
                    payload = payloads[server.url_root]
                    deadline = time.monotonic() + 15
                    while (observed := _external_elastic_ep_status(server))[
                        "operation_id"
                    ] != payload["operation_id"]:
                        assert time.monotonic() < deadline, observed
                        time.sleep(0.1)
                    replay = requests.post(
                        server.url_for("scale_elastic_ep"), json=payload, timeout=10
                    )
                    assert replay.status_code == 200, replay.text
                    assert replay.json()["operation_id"] == payload["operation_id"]
                    assert replay.json()["phase"] in ("preparing", "committing")
                    changed_token = requests.post(
                        server.url_for("scale_elastic_ep"),
                        json=payload
                        | {"base_topology_token": observed["topology_token"]},
                        timeout=10,
                    )
                    assert changed_token.status_code == 409, changed_token.text
                    accepted = _submit_scale_command(server, payload)
                    assert accepted.status_code == 202, accepted.text
                    conflict = _submit_scale_command(
                        server, payload | {"new_data_parallel_size": 2}
                    )
                    assert conflict.status_code == 409, conflict.text
                for server in existing_servers:
                    receipt = _external_elastic_ep_status(server)["local_submission"]
                    assert receipt["request"] == payloads[server.url_root]
                    assert not receipt["finished"]
            server_manager.start_rank(
                rank=2,
                dp_size=3,
                elastic_ep_scale_up_launch=True,
                # Manual joiners must supply the resized expert layout.
                extra_args=[
                    "--eplb-config",
                    '{"communicator":"pynccl","num_redundant_experts":32,"use_async":false}',
                ],
            )

            for request in scale_requests:
                response = request.result(timeout=600)
                assert response.status_code == 200, response.text

        for server in existing_servers:
            payload = payloads[server.url_root]
            _wait_for_external_elastic_ep_receipt(server, payload)
            replay = requests.post(
                server.url_for("scale_elastic_ep"), json=payload, timeout=10
            )
            assert replay.status_code == 200, replay.text
            assert replay.json()["operation_id"] == payload["operation_id"]
            assert replay.json()["phase"] == "completed"

        for server, _ in server_manager.servers:
            parallel_config = _get_parallel_config(server)
            assert parallel_config["data_parallel_size"] == 3
            assert parallel_config["eplb_config"]["num_redundant_experts"] == 32
            with server.get_client() as client:
                completion = client.completions.create(
                    model=ELASTIC_EP_MODEL_NAME,
                    prompt="Hello, my name is",
                    max_tokens=5,
                    temperature=0.0,
                )
            assert completion.choices[0].finish_reason in ("length", "stop")

        if bounded_submission:
            shrink = {}
            for server, _ in server_manager.servers:
                observed = _external_elastic_ep_status(server)
                payload = {
                    "operation_id": "bounded-shrink",
                    "base_topology_token": observed["topology_token"],
                    "new_data_parallel_size": 2,
                    "drain_timeout": 120,
                }
                shrink[server.url_root] = payload
                response = _submit_scale_command(server, payload)
                assert response.status_code in (200, 202), response.text
            for server, _ in server_manager.servers:
                _wait_for_external_elastic_ep_receipt(server, shrink[server.url_root])

            retired = next(
                server
                for server, _ in server_manager.servers
                if server not in existing_servers
            )
            before = _external_elastic_ep_status(retired)
            rejected = _submit_scale_command(
                retired,
                shrink[retired.url_root]
                | {
                    "operation_id": "retired-grow",
                    "base_topology_token": before["topology_token"],
                    "new_data_parallel_size": 3,
                },
            )
            assert rejected.status_code == 409, rejected.text
            after = _external_elastic_ep_status(retired)
            assert after["topology_token"] == before["topology_token"]
            assert after["local_submission"] == before["local_submission"]
            replay = _submit_scale_command(retired, shrink[retired.url_root])
            assert replay.status_code == 200, replay.text
            assert replay.json() == before["local_submission"]
            inference = requests.post(
                retired.url_for("v1/completions"),
                json={
                    "model": ELASTIC_EP_MODEL_NAME,
                    "prompt": "Hello",
                    "max_tokens": 1,
                },
                timeout=10,
            )
            assert inference.status_code == 503, inference.text

            for server in existing_servers:
                delayed = _submit_scale_command(server, payloads[server.url_root])
                assert delayed.status_code == 409, delayed.text
                with server.get_client() as client:
                    completion = client.completions.create(
                        model=ELASTIC_EP_MODEL_NAME,
                        prompt="Hello, my name is",
                        max_tokens=5,
                        temperature=0,
                    )
                assert completion.choices[0].finish_reason in ("length", "stop")


def _submit_scale_command(server: RemoteOpenAIServer, payload: dict):
    return requests.post(
        server.url_for("scale_elastic_ep"),
        json=payload | {"blocking": False},
        timeout=10,
    )


def _external_elastic_ep_status(server: RemoteOpenAIServer):
    response = requests.post(server.url_for("is_scaling_elastic_ep"), timeout=10)
    response.raise_for_status()
    return response.json()


def _wait_for_external_elastic_ep_receipt(
    server: RemoteOpenAIServer, payload: dict
) -> None:
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        observed = _external_elastic_ep_status(server)
        receipt = observed["local_submission"]
        assert observed["phase"] != "failed", observed
        if receipt is not None:
            assert receipt["request"] == payload
            assert receipt["error"] is None, receipt
            if receipt["finished"] and observed["phase"] == "completed":
                assert observed["operation_id"] == payload["operation_id"]
                assert (
                    observed["effective_data_parallel_size"]
                    == payload["new_data_parallel_size"]
                )
                assert observed["topology_known"]
                replay = _submit_scale_command(server, payload)
                assert replay.status_code == 200, replay.text
                assert replay.json()["request"] == payload
                assert replay.json()["finished"]
                return
        time.sleep(0.1)
    pytest.fail(f"Native participation did not complete: {payload['operation_id']}")


def test_external_lb_server_info(server_manager):
    servers = server_manager.servers
    api_server_count = server_manager.api_server_count

    for i, (server, _) in enumerate(servers):
        print(f"Testing {i=}")

        # Each request will hit one of the API servers
        # `n_reqs` is set so that there is a good chance each server
        # receives at least one request
        n_reqs = 2 * api_server_count * api_server_count
        parallel_configs = [_get_parallel_config(server) for _ in range(n_reqs)]
        api_process_counts = [c["_api_process_count"] for c in parallel_configs]
        api_process_ranks = [c["_api_process_rank"] for c in parallel_configs]

        assert all(c == api_server_count for c in api_process_counts), (
            api_process_counts
        )
        assert all(0 <= r < api_server_count for r in api_process_ranks), (
            api_process_ranks
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name",
    [MODEL_NAME],
)
async def test_external_lb_single_completion(
    clients: list[openai.AsyncOpenAI],
    servers: list[tuple[RemoteOpenAIServer, list[str]]],
    model_name: str,
) -> None:
    async def make_request(client: openai.AsyncOpenAI):
        completion = await client.completions.create(
            model=model_name, prompt="Hello, my name is", max_tokens=10, temperature=1.0
        )

        assert completion.id is not None
        assert completion.choices is not None and len(completion.choices) == 1

        choice = completion.choices[0]
        # The exact number of tokens can vary slightly with temperature=1.0,
        # so we check for a reasonable minimum length.
        assert len(choice.text) >= 1
        # Finish reason might not always be 'length' if the model finishes early
        # or due to other reasons, especially with high temperature.
        # So, we'll accept 'length' or 'stop'.
        assert choice.finish_reason in ("length", "stop")

        # Token counts can also vary, so we check they are positive.
        assert completion.usage.completion_tokens > 0
        assert completion.usage.prompt_tokens > 0
        assert completion.usage.total_tokens > 0
        return completion

    # Test single request to each server
    for i, client in enumerate(clients):
        result = await make_request(client)
        assert result is not None
        print(f"Server {i} handled single completion request successfully")

    await asyncio.sleep(0.5)

    # Send requests to all servers in round-robin fashion
    num_requests_per_server = 25  # Total 50 requests across 2 servers
    all_tasks = []

    for client in clients:
        tasks = [make_request(client) for _ in range(num_requests_per_server)]
        all_tasks.extend(tasks)

    results = await asyncio.gather(*all_tasks)
    assert len(results) == num_requests_per_server * len(clients)
    assert all(completion is not None for completion in results)

    await asyncio.sleep(0.5)

    # Second burst of requests
    all_tasks = []
    for client in clients:
        tasks = [make_request(client) for _ in range(num_requests_per_server)]
        all_tasks.extend(tasks)

    results = await asyncio.gather(*all_tasks)
    assert len(results) == num_requests_per_server * len(clients)
    assert all(completion is not None for completion in results)

    _, server_args = servers[0]
    api_server_count = (
        server_args.count("--api-server-count")
        and server_args[server_args.index("--api-server-count") + 1]
        or 1
    )
    print(
        f"Successfully completed external LB test with {len(clients)} servers "
        f"(API server count: {api_server_count})"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name",
    [MODEL_NAME],
)
async def test_external_lb_completion_streaming(
    clients: list[openai.AsyncOpenAI],
    servers: list[tuple[RemoteOpenAIServer, list[str]]],
    model_name: str,
) -> None:
    prompt = "What is an LLM?"

    async def make_streaming_request(client: openai.AsyncOpenAI):
        # Perform a non-streaming request to get the expected full output
        single_completion = await client.completions.create(
            model=model_name,
            prompt=prompt,
            max_tokens=5,
            temperature=0.0,
        )
        single_output = single_completion.choices[0].text

        # Perform the streaming request
        stream = await client.completions.create(
            model=model_name, prompt=prompt, max_tokens=5, temperature=0.0, stream=True
        )
        chunks: list[str] = []
        finish_reason_count = 0
        last_chunk = None
        async for chunk in stream:
            chunks.append(chunk.choices[0].text)
            if chunk.choices[0].finish_reason is not None:
                finish_reason_count += 1
            last_chunk = chunk  # Keep track of the last chunk

        # finish reason should only return in the last block for OpenAI API
        assert finish_reason_count == 1, "Finish reason should appear exactly once."
        assert last_chunk is not None, "Stream should have yielded at least one chunk."
        assert last_chunk.choices[0].finish_reason == "length", (
            "Finish reason should be 'length'."
        )
        # Check that the combined text matches the non-streamed version.
        assert "".join(chunks) == single_output, (
            "Streamed output should match non-streamed output."
        )
        return True  # Indicate success for this request

    # Test single request to each server
    for i, client in enumerate(clients):
        result = await make_streaming_request(client)
        assert result is not None
        print(f"Server {i} handled single streaming request successfully")

    await asyncio.sleep(0.5)

    # Send streaming requests to all servers in round-robin fashion
    num_requests_per_server = 25  # Total 50 requests across 2 servers
    all_tasks = []

    for client in clients:
        tasks = [make_streaming_request(client) for _ in range(num_requests_per_server)]
        all_tasks.extend(tasks)

    results = await asyncio.gather(*all_tasks)
    assert len(results) == num_requests_per_server * len(clients)
    assert all(results), "Not all streaming requests completed successfully."

    await asyncio.sleep(0.5)

    # Second burst of streaming requests
    all_tasks = []
    for client in clients:
        tasks = [make_streaming_request(client) for _ in range(num_requests_per_server)]
        all_tasks.extend(tasks)

    results = await asyncio.gather(*all_tasks)
    assert len(results) == num_requests_per_server * len(clients)
    assert all(results), "Not all streaming requests completed successfully."

    _, server_args = servers[0]
    api_server_count = (
        server_args.count("--api-server-count")
        and server_args[server_args.index("--api-server-count") + 1]
        or 1
    )
    print(
        f"Successfully completed external LB streaming test with "
        f"{len(clients)} servers (API server count: {api_server_count})"
    )
