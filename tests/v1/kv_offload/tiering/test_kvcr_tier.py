# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import mmap
import threading
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("kvcr")

from kvcr import KVCRBindings
from kvcr.config import (
    G3Options,
    KVCRBackendConfigs,
    KVCRConfig,
    KVCRGuardConfig,
)

try:
    from kvcr.config import SsdPoolingG3Options
except ImportError:
    SsdPoolingG3Options = None  # type: ignore[assignment,misc]
from kvcr.policy import FIFOPolicy, G3FIFOPolicy, G3LRUPolicy, LRUPolicy
from kvcr.types import (
    BlockKey,
    CacheTier,
    InventoryEvent,
    KVCRStartupError,
    MemoryRef,
    OpEntryResult,
    OpEntryStatus,
    OpHandle,
    QueryStatus,
)

from tests.v1.kv_offload.conftest import flatten_stats
from vllm.v1.kv_hints import KvHintsEnvelope
from vllm.v1.kv_offload.base import (
    LookupResult,
    Medium,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    make_offload_key,
)
from vllm.v1.kv_offload.stats import OffloadingStats
from vllm.v1.kv_offload.tiering.backpressure import EMABackpressureDetector
from vllm.v1.kv_offload.tiering.base import (
    ClaimResult,
    JobResult,
    ParentContext,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.kvcr import manager as kvcr_manager
from vllm.v1.kv_offload.tiering.kvcr.manager import KVCRSecondaryTierManager
from vllm.v1.kv_offload.tiering.manager import (
    JobKind,
    TieringTransferJob,
)

_REQUIRES_SSD_POOLING = pytest.mark.skipif(
    SsdPoolingG3Options is None,
    reason="installed kvcr does not support ssd_pooling_g3",
)


def _parent_ctx(view):
    return ParentContext(threading.Lock(), view)


def _op_entries(
    entries: Mapping[BlockKey, bool],
) -> dict[BlockKey, OpEntryResult]:
    return {
        key: OpEntryResult(OpEntryStatus.SUCCESS if success else OpEntryStatus.FAILED)
        for key, success in entries.items()
    }


class _StubControlChannel:
    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint

    def send(self, endpoint: str, message: bytes) -> bool:
        return True

    def recv(self) -> list[bytes]:
        return []

    def close(self) -> None:
        pass


class RecordingKVCR:
    def __init__(self) -> None:
        self.config: KVCRConfig | None = None
        self.guard_config: KVCRGuardConfig | None = None
        self.backend_configs = KVCRBackendConfigs()
        self.constructor_bindings: KVCRBindings | None = None
        self.nixl_agent_name = "recording"
        self.framework_control: _StubControlChannel | None = None
        self.inventory_sink = None
        self.query_status = QueryStatus.MISS
        self.stats: OffloadingStats | None = None
        self.submit_hint_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.discard_hint_calls: list[str] = []
        self.align_sequence_calls: list[tuple[list[BlockKey], bool]] = []
        self.deliver_calls: list[
            tuple[OpHandle, dict[BlockKey, list[MemoryRef]], str | None]
        ] = []
        self.deposit_calls: list[tuple[OpHandle, dict[BlockKey, list[MemoryRef]]]] = []
        self.completed: list[tuple[OpHandle, dict[BlockKey, OpEntryResult]]] = []
        self._next_op_handle = 1

    def submit_hint(self, *args: Any, **kwargs: Any) -> None:
        self.submit_hint_calls.append((args, kwargs))

    def discard_hint(self, request_id: str) -> None:
        self.discard_hint_calls.append(request_id)

    def align_sequence(
        self, keys: list[BlockKey], use_current_time: bool = False
    ) -> None:
        self.align_sequence_calls.append((list(keys), use_current_time))

    def query(
        self,
        keys: Collection[BlockKey],
        request_id: str | None = None,
    ) -> list[tuple[QueryStatus, CacheTier | None]]:
        tier = {
            QueryStatus.HIT: CacheTier.LOCAL_G2,
            QueryStatus.FETCHING: CacheTier.LOCAL_G2,
            QueryStatus.FETCHABLE: CacheTier.REMOTE_G2,
            QueryStatus.MISS: None,
        }[self.query_status]
        return [(self.query_status, tier) for _ in keys]

    def deliver(
        self,
        blocks: Mapping[BlockKey, list[MemoryRef]],
        request_id: str | None = None,
    ) -> OpHandle:
        op_handle = self._next_op_handle
        self._next_op_handle += 1
        self.deliver_calls.append((op_handle, dict(blocks), request_id))
        self.complete(op_handle, {key: True for key in blocks})
        return op_handle

    def deposit(
        self,
        blocks: Mapping[BlockKey, list[MemoryRef]],
    ) -> OpHandle:
        op_handle = self._next_op_handle
        self._next_op_handle += 1
        self.deposit_calls.append((op_handle, dict(blocks)))
        self.complete(op_handle, {key: True for key in blocks})
        return op_handle

    def complete(
        self,
        op_handle: OpHandle,
        entries: Mapping[BlockKey, bool],
    ) -> None:
        self.completed.append((op_handle, _op_entries(entries)))

    def poll_completed(
        self,
    ) -> Iterable[tuple[OpHandle, dict[BlockKey, OpEntryResult]]]:
        completed = self.completed
        self.completed = []
        return completed

    def get_stats(self) -> OffloadingStats | None:
        stats = self.stats
        self.stats = None
        return stats

    def close(self) -> None:
        pass


class _ExternalPolicy(FIFOPolicy):
    pass


def _job(
    job_id: int,
    req_context: ReqContext,
    key: OffloadKey,
    chunk_id: int = 0,
    position: int | None = None,
) -> TransferJob:
    chunk_ids = np.array([chunk_id], dtype=np.int64)
    return TieringTransferJob(
        job_id=job_id,
        keys=[key],
        kind=JobKind.PROMOTION,
        req_context=req_context,
        alloc_fn=lambda keys, _positions, ctx: (list(keys), chunk_ids),
        positions={key: position} if position is not None else {},
    )


def _store_job(
    job_id: int,
    req_context: ReqContext,
    key: OffloadKey,
    chunk_id: int = 0,
    position: int | None = None,
) -> TransferJob:
    chunk_ids = np.array([chunk_id], dtype=np.int64)
    return TieringTransferJob(
        job_id=job_id,
        req_context=req_context,
        keys=[key],
        kind=JobKind.STORE,
        chunk_ids=chunk_ids,
        positions={key: position} if position is not None else {},
    )


def _deliver_raises(
    blocks: Mapping[BlockKey, list[MemoryRef]],
    request_id: str | None = None,
) -> OpHandle:
    raise RuntimeError("deliver rejected")


def _make_tier(
    monkeypatch,
    kvcr: RecordingKVCR,
    *,
    startup_error: BaseException | None = None,
    primary_kv_view: memoryview | None = None,
    enable_telemetry: bool = False,
    secondary_g2_slots: int = 0,
    kvcr_service_socket_path: str | None = None,
    compatibility_digest: str | None = None,
    enable_kv_cache_events: bool = False,
    self_describing_kv_events: bool = False,
    policy: str | None = None,
    g3: dict[str, object] | None = None,
    g3_paths_by_local_rank: bool = False,
    ssd_pooling_g3: dict[str, object] | None = None,
    ssd_pooling_g3_disks_by_local_rank: bool = False,
    forbid_resources: bool = False,
    control_ports: list[int] | None = None,
    data_parallel_rank_local: int | None = None,
    backpressure: dict[str, Any] | None = None,
) -> KVCRSecondaryTierManager:
    def make_control(_bind_host, bind_port, advertise_host):
        assert not forbid_resources, "invalid config acquired control resources"
        return _StubControlChannel(f"tcp://{advertise_host}:{int(bind_port)}")

    def make_kvcr(config, bindings, backend_configs, guard_config):
        kvcr.config = config
        kvcr.guard_config = guard_config
        kvcr.nixl_agent_name = config.nixl_agent_name
        kvcr.backend_configs = backend_configs
        kvcr.constructor_bindings = bindings
        kvcr.framework_control = bindings.framework_control
        kvcr.inventory_sink = bindings.inventory_sink
        if startup_error is not None:
            raise startup_error
        return kvcr

    monkeypatch.setattr(kvcr_manager, "KVCR", make_kvcr)
    monkeypatch.setattr(kvcr_manager, "ZmqPeerControlChannel", make_control)
    if forbid_resources:

        def forbid_mmap(*_args, **_kwargs):
            raise AssertionError("invalid config acquired mmap resources")

        monkeypatch.setattr(kvcr_manager, "mmap", SimpleNamespace(mmap=forbid_mmap))
    tier_config = {
        "type": "kvcr",
        "router_capabilities": ["router_hint"],
        "control_host": "127.0.0.1",
        "control_ports": control_ports if control_ports is not None else [7777],
        "control_advertise_host": "127.0.0.1",
        "enable_telemetry": enable_telemetry,
        "secondary_g2_slots": secondary_g2_slots,
        "kvcr_service_socket_path": kvcr_service_socket_path,
        "compatibility_digest": compatibility_digest,
        "policy": policy,
        "g3": g3,
        "g3_paths_by_local_rank": g3_paths_by_local_rank,
        "ssd_pooling_g3": ssd_pooling_g3,
        "ssd_pooling_g3_disks_by_local_rank": ssd_pooling_g3_disks_by_local_rank,
        "local_dram_backend": "UCX",
        "remote_fw_dram_backend": "UCX",
    }
    if backpressure is not None:
        tier_config["backpressure"] = backpressure
    tier = SecondaryTierFactory.create_secondary_tier(
        tier_config=tier_config,
        offloading_spec=SimpleNamespace(
            config=SimpleNamespace(
                parallel=SimpleNamespace(
                    data_parallel_rank_local=data_parallel_rank_local,
                )
            ),
            kv_events_config=SimpleNamespace(
                enable_kv_cache_events=enable_kv_cache_events,
                self_describing_kv_events=self_describing_kv_events,
            ),
        ),
        parent_ctx=_parent_ctx(
            primary_kv_view
            if primary_kv_view is not None
            else memoryview(np.zeros((4, 16), dtype=np.int8))
        ),
    )
    assert isinstance(tier, KVCRSecondaryTierManager)
    return tier


@pytest.mark.parametrize(
    "error_type", [RuntimeError, KVCRStartupError, KeyboardInterrupt]
)
@pytest.mark.parametrize("secondary_g2_slots", [0, 1])
def test_startup_failure_cleanup(monkeypatch, error_type, secondary_g2_slots):
    """Unsafe failures must hold a buffer export so nothing can unmap memory
    native work may still write into. Ordinary failures release everything."""
    retained: list[object] = []
    monkeypatch.setattr(kvcr_manager, "_RETAINED_NATIVE_BUFFERS", retained)
    close = Mock()
    monkeypatch.setattr(_StubControlChannel, "close", close)
    unsafe = error_type is not RuntimeError

    mapping = mmap.mmap(-1, mmap.PAGESIZE)
    primary_kv_view = memoryview(mapping)
    local_mapping = mmap.mmap(-1, mmap.PAGESIZE) if secondary_g2_slots else None
    monkeypatch.setattr(
        kvcr_manager, "mmap", SimpleNamespace(mmap=lambda *_: local_mapping)
    )

    with pytest.raises(error_type, match="startup failed"):
        _make_tier(
            monkeypatch,
            RecordingKVCR(),
            startup_error=error_type("startup failed"),
            primary_kv_view=primary_kv_view,
            secondary_g2_slots=secondary_g2_slots,
        )

    assert close.call_count == (0 if unsafe else 1)
    # Drop the test's own export, leaving only whatever the manager retained:
    # the mapping is unmappable afterwards only if that retention covers it.
    primary_kv_view.release()
    mappings = [mapping] if local_mapping is None else [mapping, local_mapping]
    if local_mapping is not None:
        assert local_mapping.closed is not unsafe
    for region in mappings:
        if unsafe:
            with pytest.raises(BufferError):
                region.close()
    retained.clear()
    for region in mappings:
        region.close()


@pytest.mark.parametrize("close_fails", [False, True], ids=["close_ok", "close_fails"])
def test_shutdown_after_drain_failure(monkeypatch, close_fails: bool):
    """Close is always attempted; a failed close keeps registered buffers alive."""
    retained: list[object] = []
    monkeypatch.setattr(kvcr_manager, "_RETAINED_NATIVE_BUFFERS", retained)
    mapping = mmap.mmap(-1, mmap.PAGESIZE)
    primary_kv_view = memoryview(mapping)
    local_mapping = mmap.mmap(-1, mmap.PAGESIZE)
    monkeypatch.setattr(
        kvcr_manager, "mmap", SimpleNamespace(mmap=lambda *_: local_mapping)
    )

    kvcr = RecordingKVCR()
    tier = _make_tier(
        monkeypatch,
        kvcr,
        primary_kv_view=primary_kv_view,
        secondary_g2_slots=1,
    )
    tier.submit_load(_job(12, ReqContext(req_id="req"), OffloadKey(b"k0"), 2))
    close_calls: list[bool] = []

    def poll_raises():
        raise RuntimeError("progress thread died")

    def close():
        close_calls.append(True)
        if close_fails:
            raise RuntimeError("close failed")

    monkeypatch.setattr(kvcr, "poll_completed", poll_raises)
    monkeypatch.setattr(kvcr, "close", close)
    try:
        with pytest.raises(RuntimeError, match="progress thread died"):
            tier.shutdown()

        assert close_calls == [True]
        if close_fails:
            primary_kv_view.release()
            assert retained
            assert not local_mapping.closed
            for region in (mapping, local_mapping):
                with pytest.raises(BufferError):
                    region.close()
        else:
            assert not retained
            assert local_mapping.closed
    finally:
        primary_kv_view.release()
        retained.clear()
        for region in (mapping, local_mapping):
            if not region.closed:
                region.close()


def test_kvcr_tier_configures_service_for_local_dp_rank(monkeypatch):
    """Keep the control endpoint and guard pool aligned to the local DP rank."""
    kvcr = RecordingKVCR()
    tier = _make_tier(
        monkeypatch,
        kvcr,
        kvcr_service_socket_path="/tmp/kvcr.sock",
        compatibility_digest="Opaque-Digest",
        secondary_g2_slots=1,
        control_ports=[7001, 7002],
        data_parallel_rank_local=1,
    )

    assert kvcr.framework_control is not None
    assert kvcr.framework_control.endpoint == "tcp://127.0.0.1:7002"
    assert kvcr.guard_config == KVCRGuardConfig(
        kvcr_service_socket_path="/tmp/kvcr.sock",
        guard_index=1,
        compatibility_digest="Opaque-Digest",
    )
    assert kvcr.config is not None
    assert kvcr.config.pool_layouts == [("", tier.block_size_bytes)]
    (region,) = kvcr.backend_configs.framework_regions
    assert region.addr == np.asarray(tier._primary_kv_view).ctypes.data
    assert (region.size, region.stride or region.size, region.count) == (16, 16, 4)
    assert (region.label, region.mem_type, region.device_Id) == ("", "DRAM", 0)
    assert kvcr.backend_configs.local_dram is None


def test_kvcr_tier_converts_g3_paths(monkeypatch, tmp_path):
    """Convert user-provided G3 paths to KVCR's typed configuration."""
    kvcr = RecordingKVCR()
    path = tmp_path / "g3.data"

    _make_tier(
        monkeypatch,
        kvcr,
        g3={"paths": [str(path)], "capacity_bytes_per_file": 64},
    )

    assert kvcr.backend_configs.g3 == G3Options(
        paths=(path,),
        capacity_bytes_per_file=64,
    )


@_REQUIRES_SSD_POOLING
@pytest.mark.parametrize("events_enabled", [False, True])
def test_kvcr_tier_accepts_ssd_pooling_through_factory(monkeypatch, events_enabled):
    """Select SSD Pooling while retaining framework-owned load destinations."""
    kvcr = RecordingKVCR()
    config = {
        "agent_config": {"name": "test-ssd-pooling", "disks": []},
        "namespace": "vllm.test.hex-v1",
    }
    tier = _make_tier(
        monkeypatch,
        kvcr,
        ssd_pooling_g3=config,
        enable_kv_cache_events=events_enabled,
        self_describing_kv_events=events_enabled,
    )
    assert SsdPoolingG3Options is not None
    assert kvcr.backend_configs.g3 is None
    assert kvcr.backend_configs.ssd_pooling_g3 == SsdPoolingG3Options(**config)
    tier.shutdown()


def test_file_g3_selects_path_for_local_rank(monkeypatch):
    """Select one distinct file-backed G3 path for the local DP rank."""
    kvcr = RecordingKVCR()
    tier = _make_tier(
        monkeypatch,
        kvcr,
        g3={"paths": ["/disk0", "/disk1"], "capacity_bytes_per_file": 64},
        g3_paths_by_local_rank=True,
        control_ports=[7777, 7778],
        data_parallel_rank_local=1,
    )
    assert kvcr.backend_configs.g3.paths == (Path("/disk1"),)
    tier.shutdown()


def test_file_g3_allows_empty_paths_without_local_rank_selection(monkeypatch):
    """Allow empty g3.paths when KVCR placement supplies the paths."""
    kvcr = RecordingKVCR()
    tier = _make_tier(
        monkeypatch,
        kvcr,
        g3={"paths": [], "capacity_bytes_per_file": 64},
    )
    assert kvcr.backend_configs.g3 == G3Options(paths=(), capacity_bytes_per_file=64)
    tier.shutdown()


@_REQUIRES_SSD_POOLING
def test_ssd_pooling_selects_disk_for_local_rank(monkeypatch):
    """Select one SSD Pooling disk and rank-qualified agent name per local DP rank."""
    kvcr = RecordingKVCR()
    disks = [{"path": "/disk0"}, {"path": "/disk1"}]
    config = {
        "agent_config": {"name": "agent", "disks": disks},
        "namespace": "vllm.test.hex-v1",
    }
    tier = _make_tier(
        monkeypatch,
        kvcr,
        ssd_pooling_g3=config,
        ssd_pooling_g3_disks_by_local_rank=True,
        control_ports=[7777, 7778],
        data_parallel_rank_local=1,
    )
    assert kvcr.backend_configs.ssd_pooling_g3.agent_config == {
        "name": "agent-1",
        "disks": [disks[1]],
    }
    assert config["agent_config"] == {"name": "agent", "disks": disks}
    tier.shutdown()


def test_kvcr_tier_rejects_both_storage_backends_before_resources(monkeypatch):
    """Reject ambiguous storage before control sockets or local mappings exist."""
    with pytest.raises(
        ValueError, match="g3 and ssd_pooling_g3 are mutually exclusive"
    ):
        _make_tier(
            monkeypatch,
            RecordingKVCR(),
            g3={},
            ssd_pooling_g3={},
            secondary_g2_slots=1,
            forbid_resources=True,
        )


@_REQUIRES_SSD_POOLING
def test_kvcr_tier_rejects_malformed_ssd_pooling_before_resources(monkeypatch):
    """Invalid SSD Pooling options cannot leave a control channel or pool behind."""
    with pytest.raises(TypeError, match="namespace"):
        _make_tier(
            monkeypatch,
            RecordingKVCR(),
            ssd_pooling_g3={"agent_config": {}},
            forbid_resources=True,
        )


def test_kvcr_tier_rejects_ssd_pooling_on_unsupported_kvcr_before_resources(
    monkeypatch,
):
    """Fail cleanly when ssd_pooling_g3 is configured against an older kvcr."""
    monkeypatch.setattr(kvcr_manager, "SsdPoolingG3Options", None)
    with pytest.raises(RuntimeError, match="does not support ssd_pooling_g3"):
        _make_tier(
            monkeypatch,
            RecordingKVCR(),
            ssd_pooling_g3={"agent_config": {}, "namespace": "vllm.test.hex-v1"},
            secondary_g2_slots=1,
            forbid_resources=True,
        )


def test_kvcr_tier_ssd_pooling_requires_self_describing_events_before_resources(
    monkeypatch,
):
    """SSD Pooling inventory has the same event contract as file-backed G3."""
    with pytest.raises(ValueError, match="self_describing_kv_events"):
        _make_tier(
            monkeypatch,
            RecordingKVCR(),
            ssd_pooling_g3={"agent_config": {}},
            enable_kv_cache_events=True,
            forbid_resources=True,
        )


@pytest.mark.parametrize(
    ("g3", "by_local_rank", "exc_type", "match"),
    [
        (None, True, ValueError, "g3_paths_by_local_rank requires g3"),
        ([], False, ValueError, "g3 must be a mapping"),
        ({"capacity_bytes_per_file": 64}, False, ValueError, r"g3\.paths"),
        (
            {"paths": [""], "capacity_bytes_per_file": 64},
            False,
            ValueError,
            r"g3\.paths",
        ),
        ({"paths": ["/disk0"]}, False, TypeError, "capacity_bytes_per_file"),
        (
            {"paths": ["/disk0"], "capacity_bytes_per_file": 64},
            True,
            ValueError,
            "one distinct path per local DP rank",
        ),
        (
            {"paths": ["/disk0", "/a/../disk0"], "capacity_bytes_per_file": 64},
            True,
            ValueError,
            "one distinct path per local DP rank",
        ),
        (
            {
                "paths": ["~/g3.bin", str(Path.home() / "g3.bin")],
                "capacity_bytes_per_file": 64,
            },
            True,
            ValueError,
            "one distinct path per local DP rank",
        ),
        (
            {
                "paths": ["/disk0", "/disk1"],
                "capacity_bytes_per_file": 64,
                "placement": {"mode": "local"},
            },
            True,
            ValueError,
            r"cannot be combined with g3\.placement",
        ),
    ],
    ids=[
        "flag-without-g3",
        "non-mapping-g3",
        "missing-paths",
        "empty-path",
        "missing-capacity",
        "wrong-path-count",
        "duplicate-resolved-paths",
        "duplicate-expanded-home-paths",
        "placement-conflict",
    ],
)
def test_kvcr_tier_rejects_invalid_file_g3_before_resources(
    monkeypatch, g3, by_local_rank, exc_type, match
):
    """Invalid file-backed G3 options cannot leak control or mmap resources."""
    with pytest.raises(exc_type, match=match):
        _make_tier(
            monkeypatch,
            RecordingKVCR(),
            g3=g3,
            g3_paths_by_local_rank=by_local_rank,
            control_ports=[7777, 7778],
            data_parallel_rank_local=0,
            secondary_g2_slots=1,
            forbid_resources=True,
        )


@_REQUIRES_SSD_POOLING
@pytest.mark.parametrize(
    ("ssd_pooling_g3", "match"),
    [
        (None, "ssd_pooling_g3_disks_by_local_rank requires ssd_pooling_g3"),
        ([], "ssd_pooling_g3 must be a mapping"),
        (
            {"agent_config": None, "namespace": "vllm.test.hex-v1"},
            "agent_config mapping",
        ),
        (
            {
                "agent_config": {"name": "agent", "disks": [{"path": "/disk0"}]},
                "namespace": "vllm.test.hex-v1",
            },
            "one disk per local DP rank",
        ),
        (
            {
                "agent_config": {"name": "agent", "disks": ["/disk0", "/disk1"]},
                "namespace": "vllm.test.hex-v1",
            },
            "disk entries must be mappings",
        ),
        (
            {
                "agent_config": {
                    "name": "agent",
                    "disks": [{"path": "/disk0"}, {"path": ""}],
                },
                "namespace": "vllm.test.hex-v1",
            },
            "distinct disk paths per local DP rank",
        ),
        (
            {
                "agent_config": {
                    "name": "agent",
                    "disks": [{"path": "/disk0"}, {"path": "/a/../disk0"}],
                },
                "namespace": "vllm.test.hex-v1",
            },
            "distinct disk paths per local DP rank",
        ),
        (
            {
                "agent_config": {
                    "name": "",
                    "disks": [{"path": "/disk0"}, {"path": "/disk1"}],
                },
                "namespace": "vllm.test.hex-v1",
            },
            "nonempty name",
        ),
        (
            {
                "agent_config": {
                    "name": "agent",
                    "disks": [{"path": "/disk0"}, {"path": "/disk1"}],
                },
                "namespace": "vllm.test.hex-v1",
                "placement": {"mode": "local"},
            },
            r"cannot be combined with ssd_pooling_g3\.placement",
        ),
    ],
    ids=[
        "flag-without-config",
        "non-mapping-config",
        "non-mapping-agent-config",
        "wrong-disk-count",
        "non-mapping-disk",
        "empty-disk-path",
        "duplicate-resolved-disk-paths",
        "empty-agent-name",
        "placement-conflict",
    ],
)
def test_kvcr_tier_rejects_invalid_ssd_pooling_by_local_rank_before_resources(
    monkeypatch, ssd_pooling_g3, match
):
    """Invalid per-rank SSD Pooling options fail cleanly before resources exist."""
    with pytest.raises(ValueError, match=match):
        _make_tier(
            monkeypatch,
            RecordingKVCR(),
            ssd_pooling_g3=ssd_pooling_g3,
            ssd_pooling_g3_disks_by_local_rank=True,
            control_ports=[7777, 7778],
            data_parallel_rank_local=0,
            secondary_g2_slots=1,
            forbid_resources=True,
        )


@pytest.mark.parametrize(
    "backpressure",
    [None, {"backpressure_cls": "EMABackpressureDetector"}],
    ids=["default", "backpressure"],
)
def test_kvcr_tier_adapts_request_and_load(monkeypatch, backpressure):
    """Factory-created tiers preserve configuration and complete hinted loads."""
    kvcr = RecordingKVCR()
    tier = _make_tier(monkeypatch, kvcr, backpressure=backpressure)
    if backpressure is None:
        assert tier.bp_detector is None
    else:
        assert isinstance(tier.bp_detector, EMABackpressureDetector)
    kv_hint = KvHintsEnvelope(protocol_version="0.1", message_id="msg", actions=[])
    ctx = ReqContext(
        req_id="req",
        kv_hints=kv_hint,
    )
    key = make_offload_key((123).to_bytes(8, "big"), 0)
    same_hash_other_group = make_offload_key((123).to_bytes(8, "big"), 7)
    other_key = make_offload_key((124).to_bytes(8, "big"), 0)

    tier.on_new_request(ctx)

    assert kvcr.submit_hint_calls == [((), {"request_id": "req", "hints": kv_hint})]

    bindings = kvcr.constructor_bindings
    assert bindings is not None
    assert bindings.key_adapter is not None
    monkeypatch.setenv("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES", "0")
    encode_to_router = bindings.key_adapter.encode_to_router
    hash_123 = (123).to_bytes(8, "big")
    assert encode_to_router(BlockKey(bytes(key))) == hash_123
    assert encode_to_router(BlockKey(bytes(same_hash_other_group))) == hash_123
    assert encode_to_router(BlockKey(bytes(other_key))) == (124).to_bytes(8, "big")

    tier.submit_load(_job(7, ctx, key=key, chunk_id=2))

    # Check load destinations and job completion independently of hint parsing.
    assert len(kvcr.submit_hint_calls) == 1
    _, blocks, request_id = kvcr.deliver_calls[0]
    assert request_id == "req"
    assert list(blocks) == [key]
    (descriptor,) = blocks[key]
    assert descriptor == MemoryRef(end_point_name=kvcr.nixl_agent_name, element_index=2)
    assert type(descriptor.element_index) is int
    assert list(tier.get_finished_jobs()) == [JobResult(7, True)]

    # Here we verify that request cleanup discards the request-scoped hint in
    # KVCR.
    tier.on_request_finished(ctx)
    assert kvcr.discard_hint_calls == ["req"]


@pytest.mark.parametrize(
    ("computed", "in_flight", "total_tokens", "expected_keys"),
    [
        (None, None, None, 5),
        (32, 16, 64, 1),
        (16, 16, 64, 0),
        (64, 0, 64, 4),
        (80, 0, 80, 4),
    ],
)
def test_kvcr_tier_refreshes_processed_prefix(
    monkeypatch, computed, in_flight, total_tokens, expected_keys
):
    """Refresh only processed keys on request completion."""
    kvcr = RecordingKVCR()
    tier = _make_tier(monkeypatch, kvcr)

    keys = [make_offload_key(bytes([index]), 0) for index in range(5)]
    ctx = ReqContext(
        req_id="req",
        num_computed_tokens=computed,
        num_in_flight_tokens=in_flight,
        num_prompt_tokens=64 if computed is not None else None,
        num_tokens=total_tokens if computed is not None else None,
    )
    tier.on_new_request(ctx)
    tier.on_request_keys(keys, [16, 32, 48, 64, 80], ctx)
    tier.on_request_finished(ctx)

    assert kvcr.submit_hint_calls == []
    assert kvcr.align_sequence_calls == (
        [(keys[:expected_keys], True)] if expected_keys else []
    )


def test_kvcr_tier_aligns_untransferred_keys_after_request_finished(monkeypatch):
    """A job that transfers only the tail aligns the request's earlier keys, even
    ones reported after its submission, and even when it completes after the
    request finished and its ID was reused."""
    kvcr = RecordingKVCR()
    tier = _make_tier(monkeypatch, kvcr)
    head, tail, reused = map(OffloadKey, (b"h", b"t", b"r"))
    ctx = ReqContext(req_id="req")
    tier.on_request_keys([tail], [32], ctx)
    tier.submit_store(_store_job(1, ctx, key=tail, position=32))
    tier.on_request_keys([head], [16], ctx)
    tier.on_request_finished(ctx)
    tier.on_request_keys([reused], [16], ctx)
    tier.submit_store(_store_job(2, ctx, key=reused, position=16))

    assert list(tier.get_finished_jobs()) == [JobResult(1, True), JobResult(2, True)]
    tier.on_request_finished(ctx)
    assert kvcr.align_sequence_calls == [
        ([head, tail], True),
        ([head, tail], False),
        ([reused], False),
        ([reused], True),
    ]


def test_kvcr_tier_batches_consecutive_completions(monkeypatch):
    """Batch consecutive completions of one request, without reordering
    requests that share keys."""
    kvcr = RecordingKVCR()
    tier = _make_tier(monkeypatch, kvcr)
    head, middle, tail, future = map(OffloadKey, (b"h", b"m", b"t", b"f"))
    ctx, ctx_next = ReqContext(req_id="req"), ReqContext(req_id="req")
    other = ReqContext(req_id="other")
    tier.on_request_keys([tail, head, future], [48, 16, 64], ctx)
    tier.on_request_keys([head, middle], [16, 32], ctx_next)
    tier.on_request_keys([head], [16], other)
    tier.submit_store(_store_job(7, ctx, key=tail, position=48))
    tier.submit_load(_job(8, ctx_next, key=middle, position=32))
    tier.submit_store(_store_job(9, other, key=head, position=16))
    tier.submit_load(_job(10, ctx_next, key=middle, position=32))

    assert [job.job_id for job in tier.get_finished_jobs()] == [7, 8, 9, 10]
    assert kvcr.align_sequence_calls == [
        ([head, middle, tail], False),
        ([head], False),
        ([head, middle], False),
    ]


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (QueryStatus.MISS, LookupResult.MISS),
        (QueryStatus.HIT, LookupResult.HIT),
        (QueryStatus.FETCHABLE, LookupResult.HIT),
        (QueryStatus.FETCHING, LookupResult.RETRY),
    ],
)
def test_kvcr_tier_maps_query_status(monkeypatch, status, expected):
    """Map KVCR cache states to the scheduler's lookup contract."""
    kvcr = RecordingKVCR()
    kvcr.query_status = status
    tier = _make_tier(monkeypatch, kvcr)

    assert tier.lookup([OffloadKey(b"k0")], ReqContext(req_id="req"))[0] is expected


@pytest.mark.parametrize(
    ("job_keys", "chunk_ids", "success"),
    [
        (None, [1, 3], True),
        ((b"k2", b"k0"), [3, 1], True),
        ((b"k0", b"other"), [1, 3], False),
    ],
    ids=["original-keys", "reordered-keys", "unexpected-key"],
)
def test_kvcr_tier_serves_primary_pin_request(
    monkeypatch, job_keys, chunk_ids, success
):
    """Validate pin jobs and hold accepted hits until KVCR releases the pin."""
    kvcr = RecordingKVCR()
    tier = _make_tier(monkeypatch, kvcr)
    keys = (BlockKey(b"k0"), BlockKey(b"k1"), BlockKey(b"k2"))
    hit_keys = (keys[0], keys[2])
    lifecycle: list[str] = []

    class Parent:
        def on_new_request(self, req_context):
            lifecycle.append("new")
            return SimpleNamespace()

        def lookup(self, keys, req_context):
            return [
                LookupResult.HIT if key in hit_keys else LookupResult.MISS
                for key in keys
            ]

        def claim_hits(self, requested_keys, req_context, *, promote=True):
            assert promote is False
            claimed = (
                tuple(key for key in requested_keys if key in hit_keys)
                if job_keys is None
                else job_keys
            )
            return ClaimResult(
                TieringTransferJob(
                    job_id=11,
                    keys=claimed,
                    chunk_ids=np.array(chunk_ids, dtype=np.int32),
                    kind=JobKind.SERVE,
                    req_context=req_context,
                ),
                pending_keys=[],
                missing_keys=[],
                rejected_keys=[],
            )

        def on_request_finished(self, req_context):
            lifecycle.append("finished")

        def on_demand(self, demanded_keys, at):
            demands.append(set(demanded_keys))

    demands: list[set] = []
    bindings = kvcr.constructor_bindings
    assert bindings is not None
    request = bindings.request_pin(keys)

    tier.serve_external_requests(Parent())
    # A pin request that is served is a demand for the hit keys.
    assert demands == ([set(hit_keys)] if success else [])

    [(queued_request, result)] = bindings.poll_pin_results()
    assert queued_request == request
    assert lifecycle == ["new", "finished"]
    if not success:
        assert result is None
        assert list(tier.get_finished_jobs()) == [JobResult(11, False)]
        return
    assert result is not None
    pin_handle, descriptors = result
    assert descriptors[keys[1]] is None
    block_descriptors = descriptors[keys[2]]
    assert block_descriptors is not None
    (descriptor,) = block_descriptors
    assert descriptor == MemoryRef(end_point_name=kvcr.nixl_agent_name, element_index=3)
    assert type(descriptor.element_index) is int

    polls = 0

    def release_pin():
        nonlocal polls
        polls += 1
        bindings.release_pin(pin_handle)
        return []

    monkeypatch.setattr(kvcr, "poll_completed", release_pin)
    tier.drain_jobs()

    assert polls == 1
    assert list(tier.get_finished_jobs()) == [JobResult(11, True)]


def test_kvcr_enable_telemetry_rejects_a_string(monkeypatch):
    with pytest.raises(ValueError, match="enable_telemetry must be a boolean"):
        KVCRSecondaryTierManager.build_metric_definitions({"enable_telemetry": "false"})
    with pytest.raises(ValueError, match="enable_telemetry must be a boolean"):
        _make_tier(
            monkeypatch,
            RecordingKVCR(),
            enable_telemetry="false",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("metric_name", "labelnames", "labels", "value"),
    [
        ("kvcr_transfer_blocks", ("operation",), ("remote_deliver",), 2),
        (
            "kvcr_unserved_blocks",
            ("scope", "reason"),
            ("remote_deliver", "not_resident"),
            128,
        ),
    ],
    ids=["transfer-blocks", "unserved-blocks"],
)
def test_kvcr_telemetry_is_opt_in_and_namespaced_at_vllm_boundary(
    monkeypatch, metric_name, labelnames, labels, value
):
    """Keep telemetry opt-in and namespace metrics only at the vLLM boundary."""
    assert KVCRSecondaryTierManager.build_metric_definitions({}) == {}
    definitions = KVCRSecondaryTierManager.build_metric_definitions(
        {"enable_telemetry": True}
    )
    assert "vllm:kvcr_duration_seconds" in definitions
    namespaced_name = f"vllm:{metric_name}"
    assert definitions[namespaced_name].labelnames == labelnames

    kvcr = RecordingKVCR()
    tier = _make_tier(monkeypatch, kvcr, enable_telemetry=True)
    bindings = kvcr.constructor_bindings
    assert bindings is not None
    assert bindings.stats_factory is not None
    stats = bindings.stats_factory()
    stats.increase_counter(metric_name, value, labels)
    kvcr.stats = stats

    returned = tier.get_stats()

    assert returned is stats
    assert flatten_stats(returned) == {f"{namespaced_name}:{labels}": value}


@pytest.mark.parametrize(
    ("policy", "expected_type"),
    [
        ("fifo", FIFOPolicy),
        ("lru", LRUPolicy),
        ("g3_fifo", G3FIFOPolicy),
        ("g3_lru", G3LRUPolicy),
        (f"{__name__}._ExternalPolicy", _ExternalPolicy),
    ],
)
def test_kvcr_tier_passes_selected_policy(monkeypatch, policy, expected_type):
    """Resolve every built-in and fully qualified external policy."""
    kvcr = RecordingKVCR()
    _make_tier(monkeypatch, kvcr, policy=policy)

    bindings = kvcr.constructor_bindings
    assert bindings is not None
    assert type(bindings.policy) is expected_type


@pytest.mark.parametrize(
    ("socket_path", "digest"),
    [("/tmp/kvcr.sock", None), (None, "Opaque-Digest")],
)
def test_kvcr_tier_requires_complete_service_config(monkeypatch, socket_path, digest):
    """Reject partial guard configuration before connecting to the service."""
    with pytest.raises(ValueError, match="configured together"):
        _make_tier(
            monkeypatch,
            RecordingKVCR(),
            kvcr_service_socket_path=socket_path,
            compatibility_digest=digest,
        )


def test_kvcr_tier_stores_and_emits_inventory(monkeypatch):
    """Cover store descriptors and inventory translation at the KVCR boundary."""
    kvcr = RecordingKVCR()
    tier = _make_tier(
        monkeypatch,
        kvcr,
        secondary_g2_slots=2,
        enable_kv_cache_events=True,
        self_describing_kv_events=True,
    )
    local_dram = kvcr.backend_configs.local_dram
    assert local_dram is not None
    assert [(name, size) for name, _, size in local_dram.pools] == [
        ("", 2 * tier.block_size_bytes)
    ]

    key = OffloadKey(b"k0")
    tier.submit_store(_store_job(11, ReqContext(req_id="req"), key, chunk_id=2))

    _, blocks = kvcr.deposit_calls[0]
    assert blocks[key] == [
        MemoryRef(end_point_name=kvcr.nixl_agent_name, element_index=2)
    ]
    assert type(blocks[key][0].element_index) is int
    assert list(tier.get_finished_jobs()) == [JobResult(11, True)]

    assert kvcr.inventory_sink is not None
    kvcr.inventory_sink(
        InventoryEvent((BlockKey(bytes(key)),), CacheTier.LOCAL_G2, False)
    )
    kvcr.inventory_sink(InventoryEvent((BlockKey(bytes(key)),), CacheTier.G3, False))
    events = list(tier.take_events())
    assert [
        (event.keys, event.medium, event.ownership, event.removed) for event in events
    ] == [
        ([key], Medium.CPU, "kvcr", False),
        ([key], Medium.STORAGE, "kvcr", False),
    ]
    assert all(event.removal_expected for event in events)
    tier.shutdown()


def test_kvcr_tier_requires_self_describing_inventory_events(monkeypatch):
    """Require tier-aware events whenever KVCR owns local cache inventory."""
    with pytest.raises(ValueError, match="self_describing_kv_events"):
        _make_tier(
            monkeypatch,
            RecordingKVCR(),
            secondary_g2_slots=1,
            enable_kv_cache_events=True,
        )


def test_kvcr_tier_reports_failed_store_when_deposit_raises(monkeypatch):
    """A deposit failure is surfaced as a failed JobResult to release pins."""
    kvcr = RecordingKVCR()
    tier = _make_tier(monkeypatch, kvcr)

    def deposit_raises(blocks):
        raise RuntimeError("deposit rejected")

    monkeypatch.setattr(kvcr, "deposit", deposit_raises)
    tier.submit_store(_store_job(11, ReqContext(req_id="req"), OffloadKey(b"k0"), 2))

    assert list(tier.get_finished_jobs()) == [JobResult(11, False)]


def test_kvcr_tier_reports_failed_load_when_deliver_raises(monkeypatch):
    """A deliver failure is reported as a failed JobResult."""
    kvcr = RecordingKVCR()
    tier = _make_tier(monkeypatch, kvcr)

    monkeypatch.setattr(kvcr, "deliver", _deliver_raises)
    tier.submit_load(_job(12, ReqContext(req_id="req"), OffloadKey(b"k0"), 2))

    assert list(tier.get_finished_jobs()) == [JobResult(12, False)]


def test_kvcr_tier_skips_lookups_after_failed_delivery(monkeypatch):
    """A failed delivery suppresses only that request until it finishes."""
    kvcr = RecordingKVCR()
    kvcr.query_status = QueryStatus.HIT
    tier = _make_tier(monkeypatch, kvcr)
    ctx = ReqContext(req_id="req")
    other_ctx = ReqContext(req_id="other")
    key = OffloadKey(b"k0")

    monkeypatch.setattr(kvcr, "deliver", _deliver_raises)
    assert tier.lookup([key], ctx)[0] is LookupResult.HIT
    assert tier.lookup([key], other_ctx)[0] is LookupResult.HIT

    tier.submit_load(_job(12, ctx, key, 2))
    assert tier.lookup([key], ctx)[0] is LookupResult.MISS
    assert tier.lookup([key], other_ctx)[0] is LookupResult.HIT

    tier.on_request_finished(ctx)
    assert tier.lookup([key], ctx)[0] is LookupResult.HIT


def test_kvcr_tier_clears_failed_delivery_for_preempted_request(monkeypatch):
    """Preemption clears only the failed request so it can be re-admitted."""
    kvcr = RecordingKVCR()
    kvcr.query_status = QueryStatus.HIT
    tier = _make_tier(monkeypatch, kvcr)
    ctx = ReqContext(req_id="req")
    other_ctx = ReqContext(req_id="other")
    key = OffloadKey(b"k0")

    monkeypatch.setattr(kvcr, "deliver", _deliver_raises)
    tier.submit_load(_job(12, ctx, key, 2))
    tier.submit_load(_job(13, other_ctx, key, 3))
    assert tier.lookup([key], ctx)[0] is LookupResult.MISS
    assert tier.lookup([key], other_ctx)[0] is LookupResult.MISS

    tier.on_schedule_end(ScheduleEndContext((), ("req",), ()))
    assert tier.lookup([key], ctx)[0] is LookupResult.HIT
    assert tier.lookup([key], other_ctx)[0] is LookupResult.MISS


def test_kvcr_tier_clears_failed_delivery_on_drain(monkeypatch):
    """A cache reset can retry a request after drain_jobs returns."""
    kvcr = RecordingKVCR()
    kvcr.query_status = QueryStatus.HIT
    tier = _make_tier(monkeypatch, kvcr)
    ctx = ReqContext(req_id="req")
    key = OffloadKey(b"k0")

    monkeypatch.setattr(kvcr, "deliver", _deliver_raises)
    tier.submit_load(_job(12, ctx, key, 2))
    assert tier.lookup([key], ctx)[0] is LookupResult.MISS

    tier.drain_jobs()
    assert tier.lookup([key], ctx)[0] is LookupResult.HIT


@pytest.mark.parametrize(
    ("successes", "expected"),
    [
        ((True, False), JobResult(13, False, {OffloadKey(b"k0")})),
        ((False, True), JobResult(13, False, {OffloadKey(b"k1")})),
        ((True, True), JobResult(13, True)),
    ],
    ids=["success-then-failure", "failure-then-success", "all-success"],
)
def test_kvcr_tier_accumulates_block_results(monkeypatch, successes, expected):
    """Wait for every block result and preserve partial success while draining."""
    kvcr = RecordingKVCR()
    tier = _make_tier(monkeypatch, kvcr)
    keys = [OffloadKey(b"k0"), OffloadKey(b"k1")]
    tier.submit_load(
        TieringTransferJob(
            job_id=13,
            keys=keys,
            kind=JobKind.PROMOTION,
            req_context=ReqContext(req_id="req"),
            alloc_fn=lambda keys, _positions, ctx: (
                list(keys),
                np.array([0, 1], dtype=np.int64),
            ),
        )
    )

    op_handle, _, _ = kvcr.deliver_calls[0]
    kvcr.completed.clear()
    kvcr.complete(op_handle, {keys[0]: successes[0]})
    assert list(tier.get_finished_jobs()) == []

    kvcr.complete(op_handle, {keys[1]: successes[1]})
    tier.drain_jobs()

    assert list(tier.get_finished_jobs()) == [expected]
