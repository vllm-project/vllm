# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import sys
import threading
import types
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vllm.config import set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
    mooncake_connector as mc,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.backend import (
    MemoryRegion,
    RangeRequest,
    TransferOp,
    TransferState,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.factory import (
    create_transfer_backend,
    resolve_transfer_engine,
    resolve_transfer_engine_with_sources,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.tent import (
    TentTransferBackend,
    _import_tent_module,
)

from .test_mooncake_connector import (
    _make_test_kv_cache_config,
    _make_worker_vllm_config,
    patch_worker_dependencies,
)


class OpCode(IntEnum):
    READ = 0
    WRITE = 1


class Status(IntEnum):
    INITIAL = 0
    PENDING = 1
    INVALID = 2
    CANCELED = 3
    COMPLETED = 4
    TIMEOUT = 5
    FAILED = 6


class Segment:
    def __init__(self, peer: str) -> None:
        self.peer = peer


class BaseEngine:
    instances: list["BaseEngine"] = []
    next_available = True

    def __init__(self, config_path: str) -> None:
        self.config_path = Path(config_path)
        self.config = json.loads(self.config_path.read_text())
        self.registered: list[tuple[int, int]] = []
        self.unregistered: list[tuple[int, int | None]] = []
        self.opened: list[str] = []
        self.closed: list[str] = []
        self.array_calls: list[tuple[int, str, object, int]] = []
        self.statuses: list[int] = []
        self.submit_error: Exception | None = None
        self._available = BaseEngine.next_available
        BaseEngine.instances.append(self)

    def available(self) -> bool:
        return self._available

    def get_rpc_server_port(self) -> int:
        return 15012

    def get_segment_name(self) -> str:
        return f"127.0.0.1:{self.get_rpc_server_port()}"

    def register_local_memory_batch(self, addrs, sizes) -> None:
        self.registered.append((len(addrs), len(sizes)))

    def unregister_local_memory_batch(self, addrs, sizes=None) -> None:
        self.unregistered.append((len(addrs), None if sizes is None else len(sizes)))

    def open_segment(self, peer: str) -> Segment:
        self.opened.append(peer)
        return Segment(peer)

    def close_segment(self, segment: Segment) -> None:
        self.closed.append(segment.peer)


class Engine(BaseEngine):
    def transfer_sync_arrays(
        self, src, dst, lengths, target_id, opcode, timeout_ms: int = 0
    ):
        if self.submit_error is not None:
            raise self.submit_error
        self.array_calls.append((len(src), target_id.peer, opcode, timeout_ms))
        return np.asarray(self.statuses, dtype=np.uint8)


class MissingArraysEngine(BaseEngine):
    pass


class UntimedArraysEngine(BaseEngine):
    def transfer_sync_arrays(self, src, dst, lengths, target_id, opcode):
        return np.asarray(self.statuses, dtype=np.uint8)


def _make_pybind_callable(doc: str, impl):
    """Emulate a pybind11 method whose Python signature cannot be inspected."""

    class PybindMethod:
        __doc__ = doc

        @property
        def __signature__(self):
            raise ValueError("no signature")

        def __call__(self, *args, **kwargs):
            return impl(*args, **kwargs)

    return PybindMethod()


def fake_tent_module(engine_cls: type[BaseEngine] = Engine) -> Any:
    module: Any = types.ModuleType("tent")
    module.TransferEngine = engine_cls
    module.OpCode = OpCode
    module.TransferStatusEnum = Status
    return module


@pytest.fixture(autouse=True)
def engine(monkeypatch) -> None:
    BaseEngine.instances = []
    BaseEngine.next_available = True
    monkeypatch.delitem(sys.modules, "mooncake.tent", raising=False)
    monkeypatch.setitem(sys.modules, "tent", fake_tent_module())


def make_backend(timeout: float = 5.0) -> TentTransferBackend:
    return TentTransferBackend(
        hostname="127.0.0.1",
        protocol="tcp",
        device_name="",
        transfer_timeout_s=timeout,
    )


def two_ranges() -> list[RangeRequest]:
    return [
        RangeRequest(local_addr=1000, remote_addr=2000, length=16),
        RangeRequest(local_addr=1016, remote_addr=2016, length=16),
    ]


def test_missing_or_untimed_arrays_binding_is_rejected(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "tent", fake_tent_module(MissingArraysEngine))
    with pytest.raises(RuntimeError, match="98cf1a1"):
        make_backend()

    monkeypatch.setitem(sys.modules, "tent", fake_tent_module(UntimedArraysEngine))
    with pytest.raises(RuntimeError, match="timeout_ms"):
        make_backend(timeout=5.0)
    with pytest.raises(RuntimeError, match="timeout_ms"):
        make_backend(timeout=0)


def test_docstring_timeout_probe_for_pybind_callable(monkeypatch) -> None:
    calls: list[tuple[int, str, object, int]] = []

    class DocProbedEngine(BaseEngine):
        def __init__(self, config_path: str) -> None:
            super().__init__(config_path)

            def _sync_arrays(src, dst, lengths, target_id, opcode, timeout_ms=0):
                calls.append((len(src), target_id.peer, opcode, timeout_ms))
                return np.asarray(self.statuses, dtype=np.uint8)

            self.transfer_sync_arrays = _make_pybind_callable(
                "transfer_sync_arrays(src, dst, lengths, target_id, opcode, "
                "timeout_ms: int = 0) -> numpy.ndarray",
                _sync_arrays,
            )

    monkeypatch.setitem(sys.modules, "tent", fake_tent_module(DocProbedEngine))
    backend = make_backend(timeout=2.5)
    backend._engine.statuses = [Status.COMPLETED, Status.COMPLETED]
    events = backend.transfer("peer", TransferOp.WRITE, two_ranges())
    assert [event.state for event in events] == [TransferState.COMPLETED] * 2
    assert calls == [(2, "peer", OpCode.WRITE, 2500)]

    class OldDocEngine(BaseEngine):
        def __init__(self, config_path: str) -> None:
            super().__init__(config_path)
            self.transfer_sync_arrays = _make_pybind_callable(
                "transfer_sync_arrays(src, dst, lengths, target_id, opcode) "
                "-> numpy.ndarray\n\nThis build does not support timeout_ms.",
                lambda *_args: np.asarray([], dtype=np.uint8),
            )

    monkeypatch.setitem(sys.modules, "tent", fake_tent_module(OldDocEngine))
    with pytest.raises(RuntimeError, match="timeout_ms"):
        make_backend()


def test_unavailable_engine_is_rejected(engine) -> None:
    BaseEngine.next_available = False
    with pytest.raises(RuntimeError, match="not available"):
        make_backend()


def test_transfer_reports_completed_ranges(engine) -> None:
    backend = make_backend()
    backend._engine.statuses = [Status.COMPLETED] * 2
    events = backend.transfer("peer", TransferOp.WRITE, two_ranges())
    assert [event.state for event in events] == [TransferState.COMPLETED] * 2
    assert backend._engine.array_calls == [(2, "peer", OpCode.WRITE, 5000)]


def test_transfer_reports_failed_ranges(engine) -> None:
    backend = make_backend()
    backend._engine.statuses = [Status.COMPLETED, Status.FAILED]
    events = backend.transfer("peer", TransferOp.READ, two_ranges())
    assert events[0].state is TransferState.COMPLETED
    assert events[1].state is TransferState.FAILED
    assert "FAILED" in (events[1].error or "")
    assert backend._engine.array_calls == [(2, "peer", OpCode.READ, 5000)]


def test_empty_ranges_skip_the_engine(engine) -> None:
    backend = make_backend()
    assert backend.transfer("peer", TransferOp.WRITE, []) == []
    result = backend.transfer_sync_arrays(
        "peer",
        TransferOp.WRITE,
        np.empty(0, dtype=np.uint64),
        np.empty(0, dtype=np.uint64),
        np.empty(0, dtype=np.uint64),
    )
    assert result.state is TransferState.COMPLETED
    assert result.num_ranges == 0
    assert backend._engine.array_calls == []


def test_transfer_sync_arrays_reports_overall_result(engine) -> None:
    backend = make_backend()
    backend._engine.statuses = [Status.COMPLETED] * 2
    result = backend.transfer_sync_arrays(
        "peer",
        TransferOp.WRITE,
        np.asarray([1000, 1016], dtype=np.uint64),
        np.asarray([2000, 2016], dtype=np.uint64),
        np.asarray([16, 16], dtype=np.uint64),
    )
    assert result.state is TransferState.COMPLETED
    assert result.num_ranges == 2
    assert backend._engine.array_calls == [(2, "peer", OpCode.WRITE, 5000)]


def test_transfer_sync_arrays_reports_failures(engine) -> None:
    backend = make_backend()
    backend._engine.statuses = [Status.TIMEOUT, Status.FAILED]
    result = backend.transfer_sync_arrays(
        "peer",
        TransferOp.WRITE,
        np.asarray([1000, 1016], dtype=np.uint64),
        np.asarray([2000, 2016], dtype=np.uint64),
        np.asarray([16, 16], dtype=np.uint64),
    )
    assert result.state is TransferState.FAILED
    assert "TIMEOUT" in (result.error or "")
    assert "2 of 2" in (result.error or "")


def test_transfer_sync_arrays_rejects_mismatched_lengths(engine) -> None:
    backend = make_backend()
    with pytest.raises(ValueError, match="one local address"):
        backend.transfer_sync_arrays(
            "peer",
            TransferOp.WRITE,
            np.asarray([1000, 1016], dtype=np.uint64),
            np.asarray([2000], dtype=np.uint64),
            np.asarray([16, 16], dtype=np.uint64),
        )


def test_transfer_sync_arrays_rejects_invalid_columns(engine) -> None:
    backend = make_backend()
    valid = np.asarray([1000, 1016], dtype=np.uint64)
    with pytest.raises(ValueError, match="contiguous 1D native uint64"):
        backend.transfer_sync_arrays(
            "peer",
            TransferOp.WRITE,
            np.asarray([[1000, 1016]], dtype=np.uint64),
            valid,
            valid,
        )
    with pytest.raises(ValueError, match="contiguous 1D native uint64"):
        backend.transfer_sync_arrays(
            "peer",
            TransferOp.WRITE,
            np.asarray([1000, 1016], dtype=np.int64),
            valid,
            valid,
        )
    strided = np.asarray([1000, 0, 1016, 0], dtype=np.uint64)[::2]
    with pytest.raises(ValueError, match="contiguous 1D native uint64"):
        backend.transfer_sync_arrays("peer", TransferOp.WRITE, strided, valid, valid)


def test_segment_is_reused(engine) -> None:
    backend = make_backend()
    backend._engine.statuses = [Status.COMPLETED] * 2
    backend.transfer("peer", TransferOp.WRITE, two_ranges())
    backend.transfer("peer", TransferOp.WRITE, two_ranges())
    assert backend._engine.opened == ["peer"]


def test_engine_error_preserves_segment_and_releases_inflight(engine) -> None:
    backend = make_backend()
    backend._engine.submit_error = RuntimeError(
        "waitTransfer timed out after 5000 ms; do not reuse them"
    )
    with pytest.raises(RuntimeError, match="do not reuse them"):
        backend.transfer("peer", TransferOp.WRITE, two_ranges())
    assert backend._engine.closed == []
    backend.shutdown()
    assert backend._engine.closed == ["peer"]


def test_timeout_conversion_and_validation(engine) -> None:
    sub_ms = make_backend(timeout=0.0004)
    sub_ms._engine.statuses = [Status.COMPLETED, Status.COMPLETED]
    sub_ms.transfer("peer", TransferOp.WRITE, two_ranges())
    assert sub_ms._engine.array_calls == [(2, "peer", OpCode.WRITE, 1)]

    unbounded = make_backend(timeout=0)
    unbounded._engine.statuses = [Status.COMPLETED, Status.COMPLETED]
    unbounded.transfer("peer", TransferOp.WRITE, two_ranges())
    assert unbounded._engine.array_calls == [(2, "peer", OpCode.WRITE, 0)]

    for bad_timeout in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(RuntimeError, match="finite non-negative"):
            make_backend(timeout=bad_timeout)


def test_concurrent_transfers_to_same_peer_overlap(monkeypatch) -> None:
    barrier = threading.Barrier(2)

    class BarrierEngine(Engine):
        def transfer_sync_arrays(
            self, src, dst, lengths, target_id, opcode, timeout_ms: int = 0
        ):
            barrier.wait(timeout=2.0)
            return np.asarray([Status.COMPLETED] * len(src), dtype=np.uint8)

    monkeypatch.setitem(sys.modules, "tent", fake_tent_module(BarrierEngine))
    backend = make_backend()
    results: list[list[TransferState]] = []
    errors: list[Exception] = []

    def worker() -> None:
        try:
            events = backend.transfer("peer", TransferOp.WRITE, two_ranges())
            results.append([event.state for event in events])
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=3.0)
    assert errors == []
    assert results == [[TransferState.COMPLETED] * 2] * 2
    assert backend._engine.opened == ["peer"]


def test_shutdown_drains_inflight_before_closing_segments(monkeypatch) -> None:
    entered = threading.Event()
    release = threading.Event()

    class BlockingEngine(Engine):
        def transfer_sync_arrays(
            self, src, dst, lengths, target_id, opcode, timeout_ms: int = 0
        ):
            entered.set()
            assert release.wait(timeout=2.0)
            return np.asarray([Status.COMPLETED] * len(src), dtype=np.uint8)

    monkeypatch.setitem(sys.modules, "tent", fake_tent_module(BlockingEngine))
    backend = make_backend()
    transfer_thread = threading.Thread(
        target=backend.transfer, args=("peer", TransferOp.WRITE, two_ranges())
    )
    transfer_thread.start()
    assert entered.wait(timeout=2.0)

    shutdown_thread = threading.Thread(target=backend.shutdown)
    shutdown_thread.start()
    shutdown_thread.join(timeout=0.05)
    assert shutdown_thread.is_alive()
    assert backend._engine.closed == []

    release.set()
    transfer_thread.join(timeout=2.0)
    shutdown_thread.join(timeout=2.0)
    assert not shutdown_thread.is_alive()
    assert backend._engine.closed == ["peer"]


def test_shutdown_skips_closing_segments_when_drain_times_out(monkeypatch) -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer import tent

    monkeypatch.setattr(tent, "SHUTDOWN_TIMEOUT_S", 0.02)
    entered = threading.Event()
    release = threading.Event()

    class BlockingEngine(Engine):
        def transfer_sync_arrays(
            self, src, dst, lengths, target_id, opcode, timeout_ms: int = 0
        ):
            entered.set()
            release.wait(timeout=2.0)
            return np.asarray([Status.COMPLETED] * len(src), dtype=np.uint8)

    monkeypatch.setitem(sys.modules, "tent", fake_tent_module(BlockingEngine))
    backend = make_backend()
    transfer_thread = threading.Thread(
        target=backend.transfer, args=("peer", TransferOp.WRITE, two_ranges())
    )
    transfer_thread.start()
    assert entered.wait(timeout=2.0)

    try:
        backend.shutdown()
        assert backend._engine.closed == []
    finally:
        release.set()
        transfer_thread.join(timeout=2.0)


def test_transfers_are_rejected_after_shutdown(engine) -> None:
    backend = make_backend()
    backend.shutdown()
    with pytest.raises(RuntimeError, match="shutting down"):
        backend.transfer("peer", TransferOp.WRITE, two_ranges())


def test_nvlink_follows_the_rdma_protocol(engine) -> None:
    rdma = TentTransferBackend(
        hostname="127.0.0.1",
        protocol="rdma",
        device_name="",
        transfer_timeout_s=5.0,
    )
    assert "nvlink" not in rdma._engine.config["transports"]
    assert rdma._engine.config["transports"]["memfabric"] == {"enable": False}
    assert rdma._engine.config["metrics"] == {"enabled": False}
    tcp = make_backend()
    assert tcp._engine.config["transports"]["nvlink"] == {"enable": False}
    assert tcp._engine.config["transports"]["memfabric"] == {"enable": False}


def test_memfabric_protocol_config_and_validation(engine) -> None:
    memfabric = TentTransferBackend(
        hostname="127.0.0.1",
        protocol="memfabric",
        device_name="",
    )
    transports = memfabric._engine.config["transports"]
    assert transports["memfabric"] == {"enable": True}
    assert transports["rdma"] == {"enable": False}
    assert transports["tcp"] == {"enable": False}
    assert transports["nvlink"] == {"enable": False}

    with pytest.raises(RuntimeError, match="rdma, tcp, memfabric"):
        TentTransferBackend(
            hostname="127.0.0.1",
            protocol="bogus",
            device_name="",
        )


def test_import_tent_module_prefers_mooncake_wheel_and_falls_back(monkeypatch) -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer import tent

    wheel_mod = fake_tent_module()
    source_mod = fake_tent_module()
    monkeypatch.setitem(sys.modules, "mooncake.tent", wheel_mod)
    monkeypatch.setitem(sys.modules, "tent", source_mod)
    assert _import_tent_module() is wheel_mod

    monkeypatch.delitem(sys.modules, "mooncake.tent")
    monkeypatch.delitem(sys.modules, "tent")

    imported: list[str] = []

    def fake_import(name: str):
        imported.append(name)
        return wheel_mod if name == "mooncake.tent" else source_mod

    monkeypatch.setattr(tent.importlib, "import_module", fake_import)
    monkeypatch.setattr(
        tent.importlib.util,
        "find_spec",
        lambda name: object() if name in ("mooncake.tent", "tent") else None,
    )
    assert _import_tent_module() is wheel_mod
    assert imported == ["mooncake.tent"]

    imported.clear()

    def fake_find_spec(name: str):
        if name == "mooncake.tent":
            raise ModuleNotFoundError("No module named 'mooncake'", name="mooncake")
        if name == "tent":
            return object()
        return None

    monkeypatch.setattr(tent.importlib.util, "find_spec", fake_find_spec)
    assert _import_tent_module() is source_mod
    assert imported == ["tent"]

    monkeypatch.setattr(tent.importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(RuntimeError, match="mooncake\\.tent.*tent"):
        _import_tent_module()


def test_short_status_list_fails_every_range(engine) -> None:
    backend = make_backend()
    backend._engine.statuses = [Status.COMPLETED]
    events = backend.transfer("peer", TransferOp.WRITE, two_ranges())
    assert [event.state for event in events] == [TransferState.FAILED] * 2
    assert "terminal states" in (events[0].error or "")


def test_register_and_unregister_delegate(engine) -> None:
    backend = make_backend()
    backend.register_regions([MemoryRegion(base_addr=1, length=64)] * 2)
    backend.unregister_regions([MemoryRegion(base_addr=1, length=64)])
    assert backend._engine.registered == [(2, 2)]
    assert backend._engine.unregistered == [(1, 1)]


def test_shutdown_closes_open_segments(engine) -> None:
    backend = make_backend()
    backend._engine.statuses = [Status.COMPLETED]
    backend.transfer(
        "peer",
        TransferOp.WRITE,
        [RangeRequest(local_addr=1, remote_addr=2, length=16)],
    )
    backend.shutdown()
    assert backend._engine.closed == ["peer"]


def test_factory_defaults_to_te(engine) -> None:
    assert resolve_transfer_engine({}, environ={}) == "te"
    assert resolve_transfer_engine({"transfer_engine": "tent"}, environ={}) == "tent"
    assert resolve_transfer_engine({}, environ={"MC_USE_TENT": "1"}) == "tent"
    with pytest.raises(RuntimeError, match="transfer_engine"):
        resolve_transfer_engine({"transfer_engine": "te"}, environ={"MC_USE_TENT": "1"})
    with pytest.raises(RuntimeError, match="transfer_engine"):
        resolve_transfer_engine({"transfer_engine": "bogus"})


def test_factory_builds_tent_backend(engine) -> None:
    backend = create_transfer_backend(
        "tent",
        engine_cls=None,
        hostname="127.0.0.1",
        protocol="tcp",
        device_name="",
    )
    assert isinstance(backend, TentTransferBackend)
    assert backend.rpc_port == 15012


@pytest.mark.parametrize(
    "timeout,missing,protocol,device,error,match",
    [
        (-1, True, "bad", None, RuntimeError, "finite non-negative"),
        (True, True, "bad", None, RuntimeError, "finite non-negative"),
        (float("nan"), True, "bad", None, RuntimeError, "finite non-negative"),
        (float("inf"), True, "bad", None, RuntimeError, "finite non-negative"),
        ("bad", True, "bad", None, TypeError, "real number"),
        (None, True, "bad", None, RuntimeError, "mooncake.tent"),
        (0, False, "bad", None, RuntimeError, "supports"),
        (0, False, "rdma", None, AttributeError, "split"),
        (0, False, "rdma", "", RuntimeError, "mapping"),
    ],
)
def test_tent_initialization_error_order(
    monkeypatch, timeout, missing, protocol, device, error, match
):
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer import tent

    if missing:
        monkeypatch.delitem(sys.modules, "tent")
        monkeypatch.setattr(tent, "_find_module_spec", lambda name: None)
    with pytest.raises(error, match=match):
        create_transfer_backend(
            "tent",
            engine_cls=None,
            hostname="127.0.0.1",
            protocol=protocol,
            device_name=device,
            transfer_timeout_s=timeout,
            overrides=123,
        )
    config = _make_worker_vllm_config(
        "kv_consumer",
        {
            "transfer_engine": "tent",
            "transfer_timeout_s": timeout,
            "mooncake_protocol": protocol,
            "device_name": device,
            "tent_config": 123,
        },
    )
    with (
        set_current_vllm_config(config),
        patch_worker_dependencies(),
        pytest.raises(error, match=match),
    ):
        mc.MooncakeConnector(
            config, mc.KVConnectorRole.WORKER, _make_test_kv_cache_config()
        )


@pytest.mark.parametrize("requested", [None, "te", "tent", "TE", ""])
@pytest.mark.parametrize(
    "env,enabled",
    [
        ({}, ()),
        ({"MC_USE_TENT": "0", "MC_USE_TEV1": "FaLsE"}, ()),
        ({"MC_USE_TENT": "OFF", "MC_USE_TEV1": "NO"}, ()),
        ({"MC_USE_TENT": "", "MC_USE_TEV1": "0"}, ("MC_USE_TENT",)),
        ({"MC_USE_TENT": "false", "MC_USE_TEV1": " false "}, ("MC_USE_TEV1",)),
        ({"MC_USE_TENT": "1", "MC_USE_TEV1": "1"}, ("MC_USE_TENT", "MC_USE_TEV1")),
    ],
)
def test_engine_selection_sources(monkeypatch, requested, env, enabled):
    monkeypatch.setenv("MC_USE_TENT", "1")
    extra = {"transfer_engine": requested}
    if requested not in (None, "te", "tent") or (requested == "te" and enabled):
        match = "MC_USE_TENT" if requested == "te" else "must be one of"
        with pytest.raises(RuntimeError, match=match):
            resolve_transfer_engine_with_sources(extra, env)
        return
    selection = resolve_transfer_engine_with_sources(extra, env)
    expected = [("connector_default", "te")]
    if requested is not None:
        expected.append(("kv_connector_extra_config", requested))
    expected.extend((k, "tent") for k in enabled)
    assert selection.sources == tuple(expected)
    assert selection.engine == resolve_transfer_engine(extra, env) == expected[-1][1]


def test_worker_tent_config(monkeypatch):
    config = _make_worker_vllm_config(
        "kv_consumer",
        {
            "transfer_engine": "tent",
            "transfer_timeout_s": 45,
            "device_name": "mlx5_0, mlx5_1",
            "tent_config": {
                "log_level": "warning",
                "transports": {"rdma": {"endpoint": {"max_qp_wr": 512}}},
            },
        },
    )
    monkeypatch.setenv("VLLM_MOONCAKE_CONNECTOR_TIMEOUT", "3")
    with set_current_vllm_config(config), patch_worker_dependencies() as mocks:
        worker = mc.MooncakeConnector(
            config, mc.KVConnectorRole.WORKER, _make_test_kv_cache_config()
        ).connector_worker
        assert worker is not None
        try:
            mocks["load_engine"].assert_not_called()
            extra = config.kv_transfer_config.kv_connector_extra_config
            extra["tent_config"]["transports"]["rdma"]["endpoint"].clear()
            (engine,) = BaseEngine.instances
            assert not engine.config_path.exists()
            assert engine.config["log_level"] == "warning"
            assert engine.config["topology"]["rdma_whitelist"] == ["mlx5_0", "mlx5_1"]
            assert engine.config["transports"]["rdma"] == {
                "enable": True,
                "endpoint": {"max_qp_wr": 512},
            }
            engine.statuses = [Status.COMPLETED, Status.COMPLETED]
            worker.transfer_backend.transfer("peer", TransferOp.WRITE, two_ranges())
            assert engine.array_calls == [(2, "peer", OpCode.WRITE, 45000)]
        finally:
            worker.shutdown()
