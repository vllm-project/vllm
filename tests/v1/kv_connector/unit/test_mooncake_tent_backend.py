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
    StalePeerError,
    TentTransferBackend,
    _import_tent_module,
)

from .test_mooncake_connector import _config_worker, _make_worker_vllm_config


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
        self.config = json.loads(Path(config_path).read_text())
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


def make_backend(
    timeout: float = 5.0, max_cached_segments: int = 1024
) -> TentTransferBackend:
    return TentTransferBackend(
        hostname="127.0.0.1",
        protocol="tcp",
        device_name="",
        transfer_timeout_s=timeout,
        max_cached_segments=max_cached_segments,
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
    assert resolve_transfer_engine({}, environ={"MC_USE_TEV1": "1"}) == "tent"
    assert resolve_transfer_engine({"transfer_engine": "te"}, environ={}) == "te"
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
        max_cached_segments=3,
    )
    assert isinstance(backend, TentTransferBackend)
    assert backend.rpc_port == 15012
    assert backend._max_cached_segments == 3


@pytest.mark.parametrize("max_cached_segments", [None, 3])
def test_factory_rejects_disabled_explicit_protocol(
    engine, max_cached_segments
) -> None:
    with pytest.raises(RuntimeError, match="mooncake_protocol=tcp"):
        create_transfer_backend(
            "tent",
            engine_cls=None,
            hostname="127.0.0.1",
            protocol="tcp",
            protocol_explicit=True,
            device_name="",
            max_cached_segments=max_cached_segments,
            overrides={"transports": {"tcp": {"enable": False}}},
        )


@pytest.mark.parametrize(
    "env,enabled",
    [
        ({"MC_USE_TENT": "FaLsE", "MC_USE_TEV1": "OFF"}, ()),
        ({"MC_USE_TENT": "", "MC_USE_TEV1": "0"}, ("MC_USE_TENT",)),
        ({"MC_USE_TENT": "no", "MC_USE_TEV1": " false "}, ("MC_USE_TEV1",)),
        ({"MC_USE_TENT": "1", "MC_USE_TEV1": "1"}, ("MC_USE_TENT", "MC_USE_TEV1")),
    ],
)
def test_engine_selection_sources(env, enabled):
    selection = resolve_transfer_engine_with_sources({"transfer_engine": "tent"}, env)
    assert selection.sources == (
        ("connector_default", "te"),
        ("kv_connector_extra_config", "tent"),
        *((name, "tent") for name in enabled),
    )


@pytest.mark.parametrize("timeout,error", [(-1, "finite non-negative"), (0, "mapping")])
def test_worker_checks_timeout_before_tent_overrides(timeout, error):
    config = _make_worker_vllm_config(
        "kv_consumer",
        {
            "transfer_engine": "tent",
            "transfer_timeout_s": timeout,
            "tent_config": 123,
        },
    )
    with pytest.raises(RuntimeError, match=error), _config_worker(config):
        pass


def test_worker_tent_config():
    config = _make_worker_vllm_config(
        "kv_consumer",
        {
            "transfer_engine": "tent",
            "transfer_timeout_s": 45,
            "device_name": "mlx5_0, mlx5_1",
            "tent_config": {"log_level": "warning"},
        },
    )
    with _config_worker(config) as (worker, mocks):
        mocks["load_engine"].assert_not_called()
        assert worker.worker_config.sources["transfer_timeout_s"][-1].raw_value == 45
        (engine,) = BaseEngine.instances
        assert engine.config["log_level"] == "warning"
        assert engine.config["topology"]["rdma_whitelist"] == ["mlx5_0", "mlx5_1"]
        engine.statuses = [Status.COMPLETED, Status.COMPLETED]
        worker.transfer_backend.transfer("peer", TransferOp.WRITE, two_ranges())
        assert engine.array_calls == [(2, "peer", OpCode.WRITE, 45000)]


def test_max_cached_segments_validation(engine) -> None:
    for bad_limit in (0, -1, True, 1.5):
        with pytest.raises(RuntimeError, match="max_cached_segments"):
            TentTransferBackend(
                hostname="127.0.0.1",
                protocol="tcp",
                device_name="",
                max_cached_segments=bad_limit,  # type: ignore[arg-type]
            )


def test_invalidation_of_other_peer_does_not_stale_open(monkeypatch) -> None:
    entered = threading.Event()
    release = threading.Event()

    class SlowOpenEngine(Engine):
        def open_segment(self, peer: str) -> Segment:
            segment = super().open_segment(peer)
            if peer == "peer-a":
                entered.set()
                assert release.wait(timeout=2.0)
            return segment

    monkeypatch.setitem(sys.modules, "tent", fake_tent_module(SlowOpenEngine))
    backend = make_backend()
    backend._engine.statuses = [Status.COMPLETED] * 2
    backend.transfer("peer-b", TransferOp.WRITE, two_ranges())
    errors: list[Exception] = []

    def run() -> None:
        try:
            backend.transfer("peer-a", TransferOp.WRITE, two_ranges())
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    assert entered.wait(timeout=2.0)
    backend.invalidate_peer("peer-b")
    release.set()
    thread.join(timeout=2.0)
    assert errors == []
    assert "peer-a" in backend._segments


def test_close_failure_keeps_peer_closing_barrier(monkeypatch) -> None:
    class FlakyCloseEngine(Engine):
        fail_close = True

        def close_segment(self, segment: Segment) -> None:
            if self.fail_close:
                raise RuntimeError("close failed")
            super().close_segment(segment)

    monkeypatch.setitem(sys.modules, "tent", fake_tent_module(FlakyCloseEngine))
    backend = make_backend()
    backend._engine.statuses = [Status.COMPLETED] * 2
    backend.transfer("peer", TransferOp.WRITE, two_ranges())
    backend.invalidate_peer("peer")
    assert "peer" in backend._closing_peers
    with pytest.raises(RuntimeError, match="close"):
        backend.transfer("peer", TransferOp.WRITE, two_ranges())
    backend._engine.fail_close = False
    backend.shutdown()
    assert backend._engine.closed == ["peer"]


def test_pinned_quarantine_is_bounded(engine) -> None:
    backend = make_backend(max_cached_segments=1)
    backend._engine.submit_error = RuntimeError(
        "waitTransfer timed out after 5000 ms; do not reuse them"
    )
    with pytest.raises(RuntimeError, match="do not reuse"):
        backend.transfer("peer-1", TransferOp.WRITE, two_ranges())
    with pytest.raises(RuntimeError, match="max_cached_segments"):
        backend.transfer("peer-2", TransferOp.WRITE, two_ranges())
    assert backend._engine.opened == ["peer-1"]


def test_failed_open_segment_releases_open_lock_and_allows_retry(monkeypatch) -> None:
    attempts = 0

    class FlakyOpenEngine(Engine):
        def open_segment(self, peer: str) -> Segment:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("peer unreachable")
            return super().open_segment(peer)

    monkeypatch.setitem(sys.modules, "tent", fake_tent_module(FlakyOpenEngine))
    backend = make_backend()
    backend._engine.statuses = [Status.COMPLETED] * 2

    with pytest.raises(RuntimeError, match="peer unreachable"):
        backend.transfer("peer", TransferOp.WRITE, two_ranges())
    assert backend._open_locks == {}
    assert backend._segments == {}

    events = backend.transfer("peer", TransferOp.WRITE, two_ranges())
    assert [event.state for event in events] == [TransferState.COMPLETED] * 2
    assert backend._engine.opened == ["peer"]
    assert backend._open_locks == {}


def test_concurrent_open_waiters_survive_first_open_failure(monkeypatch) -> None:
    first_entered = threading.Event()
    release_first = threading.Event()
    attempts = 0

    class ContendedOpenEngine(Engine):
        def open_segment(self, peer: str) -> Segment:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                first_entered.set()
                assert release_first.wait(timeout=2.0)
                raise RuntimeError("transient open failure")
            return super().open_segment(peer)

    monkeypatch.setitem(sys.modules, "tent", fake_tent_module(ContendedOpenEngine))
    backend = make_backend()
    backend._engine.statuses = [Status.COMPLETED] * 2

    outcomes: dict[str, Any] = {}

    def run(name: str) -> None:
        try:
            outcomes[name] = [
                e.state
                for e in backend.transfer("peer", TransferOp.WRITE, two_ranges())
            ]
        except Exception as err:
            outcomes[name] = err

    t1 = threading.Thread(target=run, args=("first",))
    t2 = threading.Thread(target=run, args=("second",))
    t1.start()
    assert first_entered.wait(timeout=2.0)
    t2.start()
    # Wait until t2 registers as a waiter on the same per-peer open lock.
    deadline = threading.Event()
    for _ in range(100):
        with backend._segment_lock:
            open_entry = backend._open_locks.get("peer")
            if open_entry is not None and open_entry.waiters == 2:
                break
        deadline.wait(0.01)
    release_first.set()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)

    assert isinstance(outcomes["first"], RuntimeError)
    assert outcomes["second"] == [TransferState.COMPLETED] * 2
    assert backend._open_locks == {}
    assert backend._engine.opened == ["peer"]


def test_terminal_failure_invalidates_segment_and_reopens_fresh_handle(
    monkeypatch,
) -> None:
    seen_handles: list[Segment] = []

    class TrackingEngine(Engine):
        def transfer_sync_arrays(
            self, src, dst, lengths, target_id, opcode, timeout_ms: int = 0
        ):
            seen_handles.append(target_id)
            return super().transfer_sync_arrays(
                src, dst, lengths, target_id, opcode, timeout_ms
            )

    monkeypatch.setitem(sys.modules, "tent", fake_tent_module(TrackingEngine))
    backend = make_backend()
    backend._engine.statuses = [Status.COMPLETED, Status.FAILED]

    events = backend.transfer("peer", TransferOp.WRITE, two_ranges())
    assert events[1].state is TransferState.FAILED
    assert backend._engine.closed == ["peer"]
    assert "peer" not in backend._segments

    backend._engine.statuses = [Status.COMPLETED, Status.COMPLETED]
    events = backend.transfer("peer", TransferOp.WRITE, two_ranges())
    assert [event.state for event in events] == [TransferState.COMPLETED] * 2
    assert backend._engine.opened == ["peer", "peer"]
    assert seen_handles[0] is not seen_handles[1]


def test_invalidate_peer_defers_close_until_inflight_transfer_finishes(
    monkeypatch,
) -> None:
    entered = threading.Event()
    release = threading.Event()
    reopen_started = threading.Event()
    seen_handles: list[int] = []
    closed_handles: list[int] = []

    class SegmentManagerEngine(BaseEngine):
        """Models TENT's SegmentManager: open_segment returns the same integer
        SegmentID until close_segment removes that peer name."""

        def __init__(self, config_path: str) -> None:
            super().__init__(config_path)
            self._lock = threading.Lock()
            self._next_id = 1
            self._name_to_id: dict[str, int] = {}
            self._id_to_name: dict[int, str] = {}

        def open_segment(self, peer: str) -> int:  # ty: ignore[incompatible-method-override]
            with self._lock:
                self.opened.append(peer)
                if peer in self._name_to_id:
                    return self._name_to_id[peer]
                seg_id = self._next_id
                self._next_id += 1
                self._name_to_id[peer] = seg_id
                self._id_to_name[seg_id] = peer
                return seg_id

        def close_segment(self, segment: int) -> None:  # ty: ignore[incompatible-method-override]
            with self._lock:
                peer = self._id_to_name.pop(segment)
                self._name_to_id.pop(peer, None)
                self.closed.append(peer)
                closed_handles.append(segment)

        def transfer_sync_arrays(
            self, src, dst, lengths, target_id, opcode, timeout_ms: int = 0
        ):
            with self._lock:
                if target_id not in self._id_to_name:
                    raise RuntimeError(f"closed SegmentID {target_id}")
                seen_handles.append(target_id)
                call_num = len(seen_handles)
            if call_num == 1:
                entered.set()
                assert release.wait(timeout=2.0)
            with self._lock:
                if target_id not in self._id_to_name:
                    raise RuntimeError(f"SegmentID {target_id} closed in flight")
            return np.asarray([Status.COMPLETED] * len(src), dtype=np.uint8)

    monkeypatch.setitem(sys.modules, "tent", fake_tent_module(SegmentManagerEngine))
    backend = make_backend()

    t1_errors: list[Exception] = []
    t2_results: list[list[TransferState]] = []
    t2_errors: list[Exception] = []

    def run_t1() -> None:
        try:
            backend.transfer("peer", TransferOp.WRITE, two_ranges())
        except Exception as err:
            t1_errors.append(err)

    def run_t2() -> None:
        reopen_started.set()
        try:
            events = backend.transfer("peer", TransferOp.WRITE, two_ranges())
            t2_results.append([e.state for e in events])
        except Exception as err:
            t2_errors.append(err)

    t1 = threading.Thread(target=run_t1)
    t1.start()
    assert entered.wait(timeout=2.0)

    # Invalidate while t1 still holds SegmentID 1; it must not close yet.
    backend.invalidate_peer("peer")
    assert closed_handles == []

    # A second transfer for the same peer must wait for SegmentID 1 to close
    # before reopening, rather than colliding on the same SegmentID.
    t2 = threading.Thread(target=run_t2)
    t2.start()
    assert reopen_started.wait(timeout=2.0)
    t2.join(timeout=0.05)
    assert t2.is_alive()
    assert backend._engine.opened == ["peer"]
    assert closed_handles == []

    # Once t1 finishes, SegmentID 1 closes and t2 opens fresh SegmentID 2.
    release.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert t1_errors == []
    assert t2_errors == []
    assert t2_results == [[TransferState.COMPLETED] * 2]
    assert seen_handles == [1, 2]
    assert closed_handles == [1]
    assert "peer" in backend._segments

    backend.shutdown()
    assert closed_handles == [1, 2]


def test_invalidate_peer_during_open_segment_does_not_cache_stale_handle(
    monkeypatch,
) -> None:
    in_open = threading.Event()
    release_open = threading.Event()
    opened_handles: list[Segment] = []
    closed_handles: list[Segment] = []
    seen_handles: list[Segment] = []
    errors: list[Exception] = []

    class SlowOpenEngine(Engine):
        def open_segment(self, peer: str) -> Segment:
            seg = super().open_segment(peer)
            opened_handles.append(seg)
            if len(self.opened) == 1:
                in_open.set()
                assert release_open.wait(timeout=2.0)
            return seg

        def transfer_sync_arrays(
            self, src, dst, lengths, target_id, opcode, timeout_ms: int = 0
        ):
            seen_handles.append(target_id)
            return np.asarray([Status.COMPLETED] * len(src), dtype=np.uint8)

        def close_segment(self, segment: Segment) -> None:
            closed_handles.append(segment)
            super().close_segment(segment)

    monkeypatch.setitem(sys.modules, "tent", fake_tent_module(SlowOpenEngine))
    backend = make_backend()

    def run() -> None:
        try:
            backend.transfer("peer", TransferOp.WRITE, two_ranges())
        except Exception as error:
            errors.append(error)

    t1 = threading.Thread(target=run)
    t1.start()
    assert in_open.wait(timeout=2.0)

    backend.invalidate_peer("peer")
    release_open.set()
    t1.join(timeout=2.0)

    # The stale handle opened across invalidate_peer must not stay cached.
    assert "peer" not in backend._segments
    assert errors and isinstance(errors[0], StalePeerError)
    assert seen_handles == []
    assert closed_handles == opened_handles

    backend.transfer("peer", TransferOp.WRITE, two_ranges())
    assert backend._engine.opened == ["peer", "peer"]
    assert len(seen_handles) == 1
    assert seen_handles[0] is not opened_handles[0]


def test_post_open_stale_release_keeps_fast_path_lease_alive(monkeypatch) -> None:
    close_started = threading.Event()
    release_close = threading.Event()
    dma_started = threading.Event()
    release_dma = threading.Event()
    dma_done = threading.Event()
    target_closed_while_dma = False

    class BlockingCloseEngine(Engine):
        def close_segment(self, segment: Segment) -> None:
            nonlocal target_closed_while_dma
            if segment.peer == "evicted":
                close_started.set()
                assert release_close.wait(timeout=2.0)
            elif segment.peer == "peer" and not dma_done.is_set():
                target_closed_while_dma = True
            super().close_segment(segment)

        def transfer_sync_arrays(
            self, src, dst, lengths, target_id, opcode, timeout_ms: int = 0
        ):
            if target_id.peer == "peer":
                dma_started.set()
                assert release_dma.wait(timeout=2.0)
                dma_done.set()
            return np.asarray([Status.COMPLETED] * len(src), dtype=np.uint8)

    monkeypatch.setitem(sys.modules, "tent", fake_tent_module(BlockingCloseEngine))
    backend = TentTransferBackend(
        hostname="127.0.0.1",
        protocol="tcp",
        device_name="",
        max_cached_segments=1,
    )
    backend._engine.statuses = [Status.COMPLETED] * 2
    backend.transfer("evicted", TransferOp.WRITE, two_ranges())
    valid = True
    first_errors: list[Exception] = []
    second_errors: list[Exception] = []

    def run(errors: list[Exception]) -> None:
        try:
            backend.transfer_sync_arrays(
                "peer",
                TransferOp.WRITE,
                np.asarray([1], dtype=np.uint64),
                np.asarray([2], dtype=np.uint64),
                np.asarray([16], dtype=np.uint64),
                is_valid=lambda: valid,
            )
        except Exception as error:
            errors.append(error)

    first = threading.Thread(target=run, args=(first_errors,))
    first.start()
    assert close_started.wait(timeout=2.0)
    second = threading.Thread(target=run, args=(second_errors,))
    second.start()
    assert dma_started.wait(timeout=2.0)

    valid = False
    backend.invalidate_peer("peer")
    release_dma.set()
    release_close.set()
    first.join(timeout=2.0)
    second.join(timeout=2.0)

    assert len(first_errors) == 1
    assert isinstance(first_errors[0], StalePeerError)
    assert second_errors == []
    assert not target_closed_while_dma


def test_lru_evicts_and_closes_idle_segments_above_capacity(engine) -> None:
    backend = TentTransferBackend(
        hostname="127.0.0.1",
        protocol="tcp",
        device_name="",
        max_cached_segments=2,
    )
    backend._engine.statuses = [Status.COMPLETED] * 2

    backend.transfer("peer-1", TransferOp.WRITE, two_ranges())
    backend.transfer("peer-2", TransferOp.WRITE, two_ranges())
    # Touch peer-1 so peer-2 becomes least-recently-used.
    backend.transfer("peer-1", TransferOp.WRITE, two_ranges())
    backend.transfer("peer-3", TransferOp.WRITE, two_ranges())

    assert backend._engine.closed == ["peer-2"]
    assert list(backend._segments.keys()) == ["peer-1", "peer-3"]

    backend.shutdown()
    assert backend._engine.closed == ["peer-2", "peer-1", "peer-3"]


def test_lru_eviction_defers_close_and_serializes_reopen_for_inflight_peer(
    monkeypatch,
) -> None:
    entered = threading.Event()
    release = threading.Event()
    closed_handles: list[int] = []
    seen_handles: list[tuple[str, int]] = []

    class BlockingSegmentManagerEngine(BaseEngine):
        def __init__(self, config_path: str) -> None:
            super().__init__(config_path)
            self._lock = threading.Lock()
            self._next_id = 1
            self._name_to_id: dict[str, int] = {}
            self._id_to_name: dict[int, str] = {}

        def open_segment(self, peer: str) -> int:  # ty: ignore[incompatible-method-override]
            with self._lock:
                self.opened.append(peer)
                if peer in self._name_to_id:
                    return self._name_to_id[peer]
                seg_id = self._next_id
                self._next_id += 1
                self._name_to_id[peer] = seg_id
                self._id_to_name[seg_id] = peer
                return seg_id

        def close_segment(self, segment: int) -> None:  # ty: ignore[incompatible-method-override]
            with self._lock:
                peer = self._id_to_name.pop(segment)
                self._name_to_id.pop(peer, None)
                self.closed.append(peer)
                closed_handles.append(segment)

        def transfer_sync_arrays(
            self, src, dst, lengths, target_id, opcode, timeout_ms: int = 0
        ):
            with self._lock:
                peer = self._id_to_name[target_id]
                seen_handles.append((peer, target_id))
                is_first_peer1 = peer == "peer-1" and target_id == 1
            if is_first_peer1:
                entered.set()
                assert release.wait(timeout=2.0)
            with self._lock:
                assert target_id in self._id_to_name
            return np.asarray([Status.COMPLETED] * len(src), dtype=np.uint8)

    monkeypatch.setitem(
        sys.modules, "tent", fake_tent_module(BlockingSegmentManagerEngine)
    )
    backend = TentTransferBackend(
        hostname="127.0.0.1",
        protocol="tcp",
        device_name="",
        max_cached_segments=1,
    )

    t1 = threading.Thread(
        target=backend.transfer, args=("peer-1", TransferOp.WRITE, two_ranges())
    )
    t1.start()
    assert entered.wait(timeout=2.0)

    # Opening peer-2 evicts peer-1 from the cache, but peer-1 stays open until
    # t1 completes.
    backend.transfer("peer-2", TransferOp.WRITE, two_ranges())
    assert list(backend._segments.keys()) == ["peer-2"]
    assert closed_handles == []

    # Reopening peer-1 while its evicted SegmentID 1 is still draining waits
    # for close_segment(1) before acquiring a fresh SegmentID.
    t2_errors: list[Exception] = []

    def run_reopen() -> None:
        try:
            backend.transfer("peer-1", TransferOp.WRITE, two_ranges())
        except Exception as err:
            t2_errors.append(err)

    t2 = threading.Thread(target=run_reopen)
    t2.start()
    t2.join(timeout=0.05)
    assert t2.is_alive()

    release.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert t2_errors == []
    assert closed_handles == [1, 2]
    assert seen_handles == [("peer-1", 1), ("peer-2", 2), ("peer-1", 3)]


def test_pinned_segment_after_engine_error_stays_open_until_shutdown(engine) -> None:
    backend = make_backend()
    backend._engine.submit_error = RuntimeError(
        "waitTransfer timed out after 5000 ms; do not reuse them"
    )
    with pytest.raises(RuntimeError, match="do not reuse them"):
        backend.transfer("peer", TransferOp.WRITE, two_ranges())

    # Invalidating a pinned handle cannot close or reopen it before shutdown,
    # and subsequent transfers fail loudly instead of reusing stale metadata.
    backend.invalidate_peer("peer")
    assert backend._engine.closed == []
    assert "peer" in backend._segments

    backend._engine.submit_error = None
    backend._engine.statuses = [Status.COMPLETED] * 2
    with pytest.raises(RuntimeError, match="cannot be reopened until shutdown"):
        backend.transfer("peer", TransferOp.WRITE, two_ranges())
    assert backend._engine.opened == ["peer"]
    assert backend._engine.closed == []

    backend.shutdown()
    assert backend._engine.closed == ["peer"]
    # Second shutdown is a no-op (no double close).
    backend.shutdown()
    assert backend._engine.closed == ["peer"]


def test_invalidated_inflight_transfer_that_pins_wakes_waiter_with_error(
    monkeypatch,
) -> None:
    entered = threading.Event()
    release = threading.Event()

    class HangingErrorEngine(Engine):
        def transfer_sync_arrays(
            self, src, dst, lengths, target_id, opcode, timeout_ms: int = 0
        ):
            entered.set()
            assert release.wait(timeout=2.0)
            raise RuntimeError(
                "waitTransfer timed out after 5000 ms; do not reuse them"
            )

    monkeypatch.setitem(sys.modules, "tent", fake_tent_module(HangingErrorEngine))
    backend = make_backend()

    t1_errors: list[Exception] = []
    t2_errors: list[Exception] = []

    def run(bucket: list[Exception]) -> None:
        try:
            backend.transfer("peer", TransferOp.WRITE, two_ranges())
        except Exception as err:
            bucket.append(err)

    t1 = threading.Thread(target=run, args=(t1_errors,))
    t1.start()
    assert entered.wait(timeout=2.0)

    # Invalidate while t1 is in flight, then queue t2 behind close_segment.
    backend.invalidate_peer("peer")
    t2 = threading.Thread(target=run, args=(t2_errors,))
    t2.start()
    t2.join(timeout=0.05)
    assert t2.is_alive()

    # t1 fails with an undrained error and pins the invalidated handle; t2 must
    # wake up with an error rather than hanging or reusing the stale handle.
    release.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert len(t1_errors) == 1
    assert "do not reuse them" in str(t1_errors[0])
    assert len(t2_errors) == 1
    assert "cannot be reopened until shutdown" in str(t2_errors[0])
    assert backend._engine.opened == ["peer"]
    assert backend._engine.closed == []

    backend.shutdown()
    assert backend._engine.closed == ["peer"]


def test_presubmit_error_does_not_pin_segment(engine) -> None:
    backend = make_backend()
    backend._engine.submit_error = RuntimeError("TooManyRequests: No free batch slot")
    with pytest.raises(RuntimeError, match="No free batch slot"):
        backend.transfer("peer", TransferOp.WRITE, two_ranges())

    # Pre-submit errors leave no pending descriptors, so invalidation closes
    # the cached handle immediately and the next transfer reopens cleanly.
    backend.invalidate_peer("peer")
    assert backend._engine.closed == ["peer"]
    assert "peer" not in backend._segments

    backend._engine.submit_error = None
    backend._engine.statuses = [Status.COMPLETED] * 2
    events = backend.transfer("peer", TransferOp.WRITE, two_ranges())
    assert [e.state for e in events] == [TransferState.COMPLETED] * 2
    assert backend._engine.opened == ["peer", "peer"]


def test_is_valid_rejects_transfers_invalidated_during_open_segment(
    monkeypatch,
) -> None:
    in_open = threading.Event()
    release_open = threading.Event()
    submitted: list[Any] = []
    valid = True

    class SlowOpenEngine(Engine):
        def open_segment(self, peer: str) -> Segment:
            seg = super().open_segment(peer)
            in_open.set()
            assert release_open.wait(timeout=2.0)
            return seg

        def transfer_sync_arrays(
            self, src, dst, lengths, target_id, opcode, timeout_ms: int = 0
        ):
            submitted.append(target_id)
            return np.asarray([Status.COMPLETED] * len(src), dtype=np.uint8)

    monkeypatch.setitem(sys.modules, "tent", fake_tent_module(SlowOpenEngine))
    backend = make_backend()
    src = np.asarray([1], dtype=np.uint64)
    dst = np.asarray([2], dtype=np.uint64)
    lengths = np.asarray([16], dtype=np.uint64)

    errors: list[Exception] = []

    def run() -> None:
        try:
            backend.transfer_sync_arrays(
                "peer",
                TransferOp.WRITE,
                src,
                dst,
                lengths,
                is_valid=lambda: valid,
            )
        except Exception as err:
            errors.append(err)

    t1 = threading.Thread(target=run)
    t2 = threading.Thread(target=run)
    t1.start()
    assert in_open.wait(timeout=2.0)
    t2.start()
    # Wait until t2 queues on the same per-peer open lock.
    waiter = threading.Event()
    for _ in range(100):
        with backend._segment_lock:
            open_entry = backend._open_locks.get("peer")
            if open_entry is not None and open_entry.waiters == 2:
                break
        waiter.wait(0.01)

    # Invalidate the layout while t1 is inside open_segment and t2 is queued.
    valid = False
    backend.invalidate_peer("peer")
    release_open.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)

    assert len(errors) == 2
    assert all(isinstance(err, StalePeerError) for err in errors)
    assert submitted == []
    assert backend._engine.opened == ["peer"]
    assert backend._engine.closed == ["peer"]
    assert backend._segments == {}
    assert backend._open_locks == {}


def test_is_valid_rechecked_after_eviction_close_before_submit(monkeypatch) -> None:
    closing_evicted = threading.Event()
    release_close = threading.Event()
    submitted: list[Any] = []
    valid = True

    class SlowEvictCloseEngine(Engine):
        def close_segment(self, segment: Segment) -> None:
            if segment.peer == "peer-1":
                closing_evicted.set()
                assert release_close.wait(timeout=2.0)
            super().close_segment(segment)

        def transfer_sync_arrays(
            self, src, dst, lengths, target_id, opcode, timeout_ms: int = 0
        ):
            submitted.append(target_id.peer)
            return np.asarray([Status.COMPLETED] * len(src), dtype=np.uint8)

    monkeypatch.setitem(sys.modules, "tent", fake_tent_module(SlowEvictCloseEngine))
    backend = TentTransferBackend(
        hostname="127.0.0.1",
        protocol="tcp",
        device_name="",
        max_cached_segments=1,
    )
    src = np.asarray([1], dtype=np.uint64)
    dst = np.asarray([2], dtype=np.uint64)
    lengths = np.asarray([16], dtype=np.uint64)

    backend.transfer_sync_arrays("peer-1", TransferOp.WRITE, src, dst, lengths)
    assert submitted == ["peer-1"]

    errors: list[Exception] = []

    def run_peer2() -> None:
        try:
            backend.transfer_sync_arrays(
                "peer-2",
                TransferOp.WRITE,
                src,
                dst,
                lengths,
                is_valid=lambda: valid,
            )
        except Exception as err:
            errors.append(err)

    t = threading.Thread(target=run_peer2)
    t.start()
    assert closing_evicted.wait(timeout=2.0)

    # While peer-2's acquire is blocked closing evicted peer-1, invalidate peer-2.
    valid = False
    backend.invalidate_peer("peer-2")
    release_close.set()
    t.join(timeout=2.0)

    assert len(errors) == 1
    assert isinstance(errors[0], StalePeerError)
    assert submitted == ["peer-1"]
    assert backend._engine.closed == ["peer-1", "peer-2"]
    assert backend._segments == {}


def test_begin_submission_stale_peer_error_does_not_pin_segment(engine) -> None:
    """A pre-DMA StalePeerError raised inside _begin_submission must not pin."""
    backend = make_backend()
    backend._engine.statuses = [Status.COMPLETED] * 2
    src = np.asarray([1, 2], dtype=np.uint64)
    dst = np.asarray([3, 4], dtype=np.uint64)
    lengths = np.asarray([16, 16], dtype=np.uint64)

    # Warm the segment cache so the next transfer takes the fast path.
    result = backend.transfer_sync_arrays("peer", TransferOp.WRITE, src, dst, lengths)
    assert result.state == TransferState.COMPLETED
    assert len(backend._engine.array_calls) == 1

    # Return True in _acquire_segment, then False in _begin_submission so a
    # StalePeerError is raised after entry is leased but before DMA submission.
    checks = iter([True, False])
    with pytest.raises(StalePeerError):
        backend.transfer_sync_arrays(
            "peer",
            TransferOp.WRITE,
            src,
            dst,
            lengths,
            is_valid=lambda: next(checks),
        )
    assert len(backend._engine.array_calls) == 1
    assert not backend._segments["peer"].pinned_until_shutdown

    # Invalidation must close the unpinned segment cleanly, and reopening works.
    backend.invalidate_peer("peer")
    assert backend._engine.closed == ["peer"]
    assert "peer" not in backend._segments

    result2 = backend.transfer_sync_arrays("peer", TransferOp.WRITE, src, dst, lengths)
    assert result2.state == TransferState.COMPLETED
    assert backend._engine.opened == ["peer", "peer"]


def test_pinned_segment_rejected_on_fast_path_without_invalidation(
    monkeypatch,
) -> None:
    """A pinned segment must not be reused on fast path or _begin_submission."""
    entered_dma = threading.Event()
    release_dma = threading.Event()
    dma_calls: list[Any] = []

    class PinOnFirstCallEngine(Engine):
        def transfer_sync_arrays(
            self, src, dst, lengths, target_id, opcode, timeout_ms: int = 0
        ):
            dma_calls.append(target_id)
            if len(dma_calls) == 1:
                entered_dma.set()
                assert release_dma.wait(timeout=2.0)
                raise RuntimeError(
                    "waitTransfer timed out after 5000 ms; do not reuse them"
                )
            return np.asarray([Status.COMPLETED] * len(src), dtype=np.uint8)

    monkeypatch.setitem(sys.modules, "tent", fake_tent_module(PinOnFirstCallEngine))
    backend = make_backend()
    src = np.asarray([1, 2], dtype=np.uint64)
    dst = np.asarray([3, 4], dtype=np.uint64)
    lengths = np.asarray([16, 16], dtype=np.uint64)

    t1_errors: list[Exception] = []

    def run_first() -> None:
        try:
            backend.transfer_sync_arrays("peer", TransferOp.WRITE, src, dst, lengths)
        except Exception as err:
            t1_errors.append(err)

    t1 = threading.Thread(target=run_first)
    t1.start()
    assert entered_dma.wait(timeout=2.0)

    # Acquire a second lease concurrently before t1 pins the entry.
    second_entry = backend._acquire_segment("peer")
    release_dma.set()
    t1.join(timeout=2.0)
    assert len(t1_errors) == 1
    assert "do not reuse them" in str(t1_errors[0])

    # Concurrent caller entering _begin_submission after the pin must fail
    # loudly instead of submitting DMA on the pinned handle.
    with pytest.raises(RuntimeError, match="cannot be reopened until shutdown"):
        backend._begin_submission(second_entry, is_valid=None)
    backend._release_segment(second_entry, invalidate=False, pin_until_shutdown=False)

    # Without calling invalidate_peer, the fast path must also reject reuse.
    with pytest.raises(RuntimeError, match="cannot be reopened until shutdown"):
        backend.transfer_sync_arrays("peer", TransferOp.WRITE, src, dst, lengths)
    assert len(dma_calls) == 1
    assert backend._engine.closed == []

    backend.shutdown()
    assert backend._engine.closed == ["peer"]
