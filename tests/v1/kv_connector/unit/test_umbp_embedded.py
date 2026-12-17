# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import importlib.util
import sys
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.v1.kv_connector.umbp_test_utils import (
    _kv_cache_config,
    _vllm_config,
    _WorkerHandle,
    handshake,
    install_memory_runtime,
    make_kv_caches,
    mori_has_umbp,
    new_kv_cache_group,
)
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.connector import (
    UMBPStoreConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    BlockIdentityCodec,
    BlockLoadBatch,
    BlockTransferPlan,
    KVLayoutPlanner,
    KVRange,
    KVRegion,
    RankTopology,
    TransferJobStatus,
    UMBPConnectorMetadata,
    UMBPHandshakeMetadata,
    UMBPNamespace,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime import (
    EmbeddedRuntime,
    UMBPRuntimeConfig,
    UMBPRuntimeFactory,
    embedded,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.embedded import (
    _lookup_socket_path,
    _MoriLookupServer,
    _MoriSchedulerHandle,
    _MoriWorkerHandle,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.worker import (
    UMBPStoreConnectorWorker,
)
from vllm.platforms import current_platform
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheTensor,
    SlidingWindowSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.request import RequestStatus
from vllm.v1.worker.utils import allocate_kv_cache

mori_available = importlib.util.find_spec("mori") is not None

pytestmark = pytest.mark.skipif(
    not (current_platform.is_rocm() and mori_available),
    reason="UMBP is only available on ROCm with the mori package installed",
)


@pytest.mark.parametrize("for_store", [False, True])
def test_mori_range_arguments_preserve_sparse_offsets_and_empty_objects(for_store):
    plans = [
        BlockTransferPlan("empty", 0),
        BlockTransferPlan(
            "scatter",
            1,
            ranges=(
                KVRange("layer0", 0, 1, 1000, 64, 16, 48),
                KVRange("layer1", 0, 1, 2000, 64, 8, 0),
            ),
        ),
    ]
    assert _MoriWorkerHandle._range_args(plans, for_store=for_store) == (
        ["empty", "scatter"],
        [0, 64] if for_store else [],
        [[], [1000, 2000]],
        [[], [16, 8]],
        [[], [48, 0]],
    )


@pytest.fixture
def bulk_worker(monkeypatch, socket_dir):
    calls: list[
        tuple[list[str], list[int], list[list[int]], list[list[int]], list[list[int]]]
    ] = []

    def get(keys, pointers, sizes, offsets):
        calls.append((keys, [], pointers, sizes, offsets))
        return [key != "missing" for key in keys]

    def put(keys, object_sizes, pointers, sizes, offsets):
        calls.append((keys, object_sizes, pointers, sizes, offsets))
        return [True] * len(keys)

    monkeypatch.setitem(
        sys.modules,
        "mori.cpp",
        SimpleNamespace(MemoryLocationType=SimpleNamespace(CPU=0, GPU=1)),
    )
    client = SimpleNamespace(
        register_memory=lambda *a: True,
        deregister_memory=lambda *a: True,
        batch_get_ranges_into_ptr=get,
        batch_put_ranges_from_ptr=put,
        flush=lambda: True,
        close=lambda: None,
    )
    planner = KVLayoutPlanner(
        [
            KVRegion("a", 0, 64, 32, 0, 16),
            KVRegion("b", 1, 32, 16, 32, 16),
            KVRegion("c", 0, 128, 64, 48, 16),
        ]
    )
    handle = _MoriWorkerHandle(
        client,
        "bulk",
        RankTopology(),
        socket_dir,
        1,
        5,
        planner.describe(RankTopology()),
    )
    worker = UMBPStoreConnectorWorker(handle, planner)
    buffers = {
        r.layer_name: torch.empty((8, r.block_stride), dtype=torch.uint8)
        for r in planner.regions
    }
    worker.register_kv_caches(buffers)
    yield worker, buffers, calls
    handle.close()


@pytest.mark.parametrize("bulk", [True, False], ids=["bulk", "ranges"])
@pytest.mark.parametrize("layout", list(KVCacheLayout), ids=lambda x: x.name)
def test_every_kv_cache_layout_restores_blocks_exactly(
    monkeypatch, socket_dir, layout, bulk
):
    """Restoring a stored block equals copying each layer's block, whatever the
    layout interleaves with it (LHBNC and BHLNC split pages per head)."""
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=16, dtype=torch.float16
    )
    window = SlidingWindowSpec(
        block_size=spec.block_size,
        num_kv_heads=spec.num_kv_heads,
        head_size=spec.head_size,
        dtype=spec.dtype,
        sliding_window=32,
    )
    groups = [
        new_kv_cache_group(["a0", "a1"], spec),
        new_kv_cache_group(["s0", "s1"], window),
    ]
    planner_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: layout,
            num_gpu_blocks_override=4,
            prefix_cache_retention_interval=None,
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    config = get_kv_cache_config_from_groups(planner_config, groups, 1 << 30)
    config.kv_cache_layout = layout.name
    kv_caches = allocate_kv_cache(config, torch.device("cpu"), layout)

    objects: dict[str, bytes] = {}

    def put(keys, object_sizes, pointers, sizes, offsets):
        for key, size, *ranges in zip(keys, object_sizes, pointers, sizes, offsets):
            value = bytearray(size)
            for pointer, length, offset in zip(*ranges):
                value[offset : offset + length] = ctypes.string_at(pointer, length)
            objects[key] = bytes(value)
        return [True] * len(keys)

    def get(keys, pointers, sizes, offsets):
        for key, *ranges in zip(keys, pointers, sizes, offsets):
            for pointer, length, offset in zip(*ranges):
                ctypes.memmove(pointer, objects[key][offset : offset + length], length)
        return [True] * len(keys)

    monkeypatch.setitem(
        sys.modules,
        "mori.cpp",
        SimpleNamespace(MemoryLocationType=SimpleNamespace(CPU=0, GPU=1)),
    )
    client = SimpleNamespace(
        register_memory=lambda *a: True,
        deregister_memory=lambda *a: True,
        batch_get_ranges_into_ptr=get,
        batch_put_ranges_from_ptr=put,
        flush=lambda: True,
        close=lambda: None,
    )
    planner = KVLayoutPlanner.from_kv_cache_config(config)
    handle = _MoriWorkerHandle(
        client,
        "layouts",
        RankTopology(),
        socket_dir,
        1,
        5,
        planner.describe(RankTopology()),
    )
    try:
        UMBPStoreConnectorWorker(handle, planner).register_kv_caches(kv_caches)
        raw = torch.empty(0, dtype=torch.int8).set_(
            next(iter(kv_caches.values())).untyped_storage()
        )
        torch.manual_seed(0)
        raw.copy_(torch.randint(-128, 128, raw.shape, dtype=torch.int8))
        before = raw.clone()
        for cache in kv_caches.values():
            cache[3].copy_(cache[1])
        expected = raw.clone()
        raw.copy_(before)

        def transfer(store, block_id):
            plans = [BlockTransferPlan(f"g{g}", block_id, group_id=g) for g in (0, 1)]
            if bulk:
                job = (handle.store_blocks if store else handle.load_blocks)(plans)
                assert job is not None
            else:
                plans = [planner.materialize(plan) for plan in plans]
                job = (handle.store if store else handle.load)(plans)
            assert handle.wait(job).status is TransferJobStatus.COMPLETED

        transfer(True, 1)
        transfer(False, 3)
        assert torch.equal(raw, expected)
    finally:
        handle.close()


@pytest.mark.parametrize("batched", [False, True])
def test_bulk_load_preserves_group_order_failures_and_new_buffers(
    bulk_worker, batched, monkeypatch
):
    worker, buffers, calls = bulk_worker
    plans = [
        BlockTransferPlan("group1", 3, group_id=1, request_id="r"),
        BlockTransferPlan("missing", 4, group_id=0, request_id="r"),
        BlockTransferPlan("group0", 6, group_id=0, request_id="r"),
    ]
    for caches in (buffers, {name: torch.empty_like(t) for name, t in buffers.items()}):
        worker.register_kv_caches(caches)
        expected = _MoriWorkerHandle._range_args(
            [worker.layout.materialize(p) for p in plans], for_store=False
        )
        supplied = plans
        if batched:
            supplied = BlockLoadBatch(
                [p.key for p in plans],
                [p.block_id for p in plans],
                [p.group_id for p in plans],
                "r",
            )
            monkeypatch.setattr(
                BlockLoadBatch,
                "__getitem__",
                lambda *a: pytest.fail(
                    "bulk loading must not materialize per-block plans"
                ),
            )
        job = worker.runtime.load_blocks(supplied)
        assert job is not None
        result = worker.runtime.wait(job)
        assert calls[-1] == expected
        assert result.plans is supplied if batched else result.plans == tuple(plans)
        assert result.failed_block_ids == {4}
        assert result.completed_keys == {"group0", "group1"}
        assert result.completed_bytes == 112
    assert len(calls) == 2
    assert calls[0][2] != calls[1][2]


def test_bulk_store_matches_materialized_ranges(bulk_worker, monkeypatch):
    worker, _, calls = bulk_worker
    plans = [
        BlockTransferPlan("group1", 3, group_id=1, request_id="r"),
        BlockTransferPlan("group0", 6, group_id=0, request_id="r"),
    ]
    expected = _MoriWorkerHandle._range_args(
        [worker.layout.materialize(p) for p in plans]
    )
    monkeypatch.setattr(
        worker.layout,
        "materialize",
        lambda *a: pytest.fail("bulk stores must not materialize per-block plans"),
    )

    worker.enqueue_stores(UMBPConnectorMetadata(store_requests={"r": plans}))
    (job,) = worker._store_jobs.values()
    result = worker.runtime.wait(job)

    assert calls == [expected]
    assert result.plans == tuple(plans)
    assert result.completed_keys == {"group0", "group1"}
    assert result.completed_bytes == 112


@pytest.mark.parametrize("special", ["subblocks", "materialized", "batch-subblocks"])
def test_bulk_load_falls_back_for_entire_mixed_batch(bulk_worker, special):
    worker, buffers, calls = bulk_worker
    plans = [
        BlockTransferPlan("a", 1, group_id=1),
        BlockTransferPlan("c", 2, group_id=0),
    ]
    if special in ("subblocks", "batch-subblocks"):
        buffers["c"] = torch.empty((16, 32), dtype=torch.uint8)
        worker.register_kv_caches(buffers)
        if special == "batch-subblocks":
            plans = BlockLoadBatch(
                [p.key for p in plans],
                [p.block_id for p in plans],
                [p.group_id for p in plans],
                "r",
            )
    else:
        plans[1] = worker.layout.materialize(plans[1])
    assert worker.runtime.load_blocks(plans) is None
    assert not calls
    expected = _MoriWorkerHandle._range_args(
        [p if p.ranges else worker.layout.materialize(p) for p in plans],
        for_store=False,
    )
    worker.start_load_kv(None, UMBPConnectorMetadata(load_requests={"r": plans}))
    worker.wait_for_layer_load("")
    assert calls == [expected]


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"dram_low_watermark": 0.9, "dram_high_watermark": 0.7}, "must not"),
        ({"dram_use_hugepages": 1}, "boolean"),
        ({"dram_numa_node": -2}, ">= -1"),
        ({"dram_hugepage_size": 0}, "positive integer"),
        ({"capacity_bytes": 1024, "total_capacity_bytes": 4096}, "mutually exclusive"),
    ],
)
def test_runtime_config_rejects_invalid_embedded_dram_options(options, error):
    with pytest.raises(ValueError, match=error):
        UMBPRuntimeFactory.build(
            UMBPRuntimeConfig.from_vllm(_vllm_config({"mode": "embedded", **options}))
        )


@pytest.mark.skipif(not mori_has_umbp(), reason="MORI was built without UMBP")
def test_embedded_dram_watermarks_default_only_when_neither_is_set():
    from mori.cpp import UMBPConfig

    unset = UMBPConfig()
    embedded._configure_dram(unset, {"capacity_bytes": 1024})
    assert (unset.dram.high_watermark, unset.dram.low_watermark) == (0.99, 0.97)

    # Setting one keeps MORI's default for the other.
    one = UMBPConfig()
    embedded._configure_dram(one, {"capacity_bytes": 1024, "dram_high_watermark": 0.95})
    assert one.dram.high_watermark == 0.95
    assert one.dram.low_watermark == UMBPConfig().dram.low_watermark


def test_mori_client_is_created_only_for_worker(monkeypatch, socket_dir):
    """Scheduler lookup must not allocate a second, unused DRAM store."""
    monkeypatch.setitem(sys.modules, "mori.cpp", None)
    runtime = EmbeddedRuntime.from_config(
        UMBPRuntimeConfig(
            "embedded", {"capacity_bytes": 1024, "lookup_dir": socket_dir}
        )
    )
    topology = RankTopology()
    layout = KVLayoutPlanner.from_kv_cache_config(_kv_cache_config()).describe(topology)
    scheduler = runtime.create_scheduler_handle("worker-only", topology, layout)
    scheduler.close()
    with pytest.raises(RuntimeError, match="requires MORI"):
        runtime.create_worker_handle("worker-only", topology, layout)

    configs = []

    def create_client(config):
        configs.append(config)
        return SimpleNamespace(close=lambda: None)

    monkeypatch.setitem(
        sys.modules,
        "mori.cpp",
        SimpleNamespace(
            UMBPClient=create_client,
            UMBPConfig=lambda: SimpleNamespace(dram=SimpleNamespace()),
        ),
    )
    worker = runtime.create_worker_handle("worker-only", topology, layout)
    try:
        assert len(configs) == 1
        assert configs[0].dram.capacity_bytes == 1024
    finally:
        worker.close()


def test_runtime_config_resolves_total_embedded_capacity_per_rank():
    config = UMBPRuntimeConfig.from_vllm(
        _vllm_config({"mode": "embedded", "total_capacity_bytes": 4096})
    ).resolve_for_rank_count(4)

    runtime = EmbeddedRuntime.from_config(config)
    assert runtime.options["capacity_bytes"] == 1024
    assert config.options["total_capacity_bytes"] == 4096
    assert "capacity_bytes" not in config.options


def test_lookup_sockets_separate_engines_and_data_parallel_ranks(socket_dir):
    def path(options, dp_index=0):
        config = UMBPRuntimeConfig("embedded", {"lookup_dir": socket_dir, **options})
        handle = EmbeddedRuntime.from_config(
            replace(config, dp_index=dp_index)
        ).create_scheduler_handle("same-model", RankTopology(), None)
        return handle._paths[RankTopology().local_namespace]

    assert path({}) == path({})
    assert path({}, dp_index=0) != path({}, dp_index=1)
    assert path({"lookup_instance": "a"}) != path({"lookup_instance": "b"})
    with pytest.raises(ValueError, match="lookup_instance"):
        path({"lookup_instance": 1})


def test_lookup_server_refuses_a_socket_another_engine_serves(socket_dir):
    client = SimpleNamespace(batch_exists=lambda keys: [True] * len(keys))
    path = _lookup_socket_path("taken", (0, 0, 0, 0), socket_dir, "dp0")
    first = _MoriLookupServer(path, client)
    second = _MoriLookupServer(path, client)
    first.start()
    try:
        with pytest.raises(RuntimeError, match="another live engine"):
            second.start()
        second.close()
        scheduler = _MoriSchedulerHandle("taken", RankTopology(), socket_dir, "dp0")
        assert scheduler.lookup(["k"]) == [True]
    finally:
        second.close()
        first.close()


def test_lookup_server_replaces_a_stale_socket_file(socket_dir):
    import socket

    path = _lookup_socket_path("stale", (0, 0, 0, 0), socket_dir, "dp0")
    dead = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    dead.bind(path)
    dead.close()
    server = _MoriLookupServer(
        path, SimpleNamespace(batch_exists=lambda keys: [True] * len(keys))
    )
    server.start()
    try:
        scheduler = _MoriSchedulerHandle("stale", RankTopology(), socket_dir, "dp0")
        assert scheduler.lookup(["k"]) == [True]
    finally:
        server.close()


@pytest.mark.parametrize("close_rank", [None, 0, 1])
def test_mori_scheduler_routes_lookup_and_clear_to_all_ranks(socket_dir, close_rank):
    class _Client:
        def __init__(self, keys):
            self.keys = set(keys)

        def batch_exists(self, keys):
            return [key in self.keys for key in keys]

        def clear(self):
            self.keys.clear()
            return True

    namespace = "routed-lookup"
    topology = RankTopology(tp_size=2)
    codec0 = BlockIdentityCodec(UMBPNamespace(namespace), tp_rank=0)
    codec1 = BlockIdentityCodec(UMBPNamespace(namespace), tp_rank=1)
    keys = [codec0.key(b"a"), codec1.key(b"a")]
    servers = []
    clients = [_Client([key, "legacy-key"]) for key in keys]
    for rank, client in zip(topology.all_namespaces(), clients, strict=True):
        server = _MoriLookupServer(
            _lookup_socket_path(namespace, rank, socket_dir),
            client,
        )
        server.start()
        servers.append(server)
    scheduler = _MoriSchedulerHandle(namespace, topology, socket_dir)
    try:
        assert scheduler.lookup(keys) == [True, True]
        assert scheduler.last_lookup_diagnostics == {
            "unavailable_ranks": (),
            "missing_keys": (),
        }
        new_keys = [codec0.key(b"new"), codec1.key(b"new")]
        assert scheduler.lookup(new_keys) == [False, False]
        for client, key in zip(clients, new_keys, strict=True):
            client.keys.add(key)
        assert scheduler.lookup(new_keys) == [True, True]
        assert scheduler.lookup([keys[1], "legacy-key", keys[0]]) == [True] * 3
        if close_rank is not None:
            servers[close_rank].close()
            assert scheduler.lookup(keys) == [
                None if rank == close_rank else True for rank in range(2)
            ]
            assert scheduler.last_lookup_diagnostics["unavailable_ranks"] == (
                topology.all_namespaces()[close_rank],
            )
            assert scheduler.last_lookup_diagnostics["missing_keys"] == ()
        assert scheduler.clear() is (close_rank is None)
        for rank, client in enumerate(clients):
            if rank != close_rank:
                assert not client.keys
        assert scheduler.lookup(keys + ["legacy-key"]) == [
            *(None if rank == close_rank else False for rank in range(2)),
            False,
        ]
    finally:
        for server in servers:
            server.close()


def test_single_rank_lookup_returns_fresh_results(socket_dir):
    """The only rank also answers legacy keys, and hits are never cached."""
    namespace = "single-route"
    codec = BlockIdentityCodec(UMBPNamespace(namespace))
    topology = RankTopology()
    keys = [codec.key(b"known"), "legacy", codec.key(b"new")]
    resident = set(keys[:2])
    server = _MoriLookupServer(
        _lookup_socket_path(namespace, topology.local_namespace, socket_dir),
        SimpleNamespace(batch_exists=lambda keys: [key in resident for key in keys]),
    )
    scheduler = _MoriSchedulerHandle(namespace, topology, socket_dir)
    server.start()
    try:
        assert scheduler.lookup(keys) == [True, True, False]
        resident.clear()
        resident.add(keys[-1])
        assert scheduler.lookup(keys) == [False, False, True]
        server.close()
        assert scheduler.lookup(keys) == [None] * len(keys)
        assert scheduler.last_lookup_diagnostics["unavailable_ranks"] == (
            topology.local_namespace,
        )
    finally:
        scheduler.close()
        server.close()


@pytest.mark.parametrize("flush_succeeds", [False, True])
def test_mori_publication_does_not_flush_on_the_worker_thread(
    socket_dir, flush_succeeds
):
    flush_threads = []

    def flush():
        flush_threads.append(threading.get_ident())
        return flush_succeeds

    client = SimpleNamespace(
        batch_put_ranges_from_ptr=lambda keys, *args: [True] * len(keys),
        batch_exists=lambda keys: [True] * len(keys),
        flush=flush,
        close=lambda: None,
    )
    handle = _MoriWorkerHandle(client, "flush", RankTopology(), socket_dir, 1, 5)
    try:
        job = handle.wait(handle.store([BlockTransferPlan("key", 0)]))
        assert len(flush_threads) == 1
        assert flush_threads[0] != threading.get_ident()
        if flush_succeeds:
            handle.publish(job)
        else:
            assert job.status is TransferJobStatus.FAILED
            with pytest.raises(RuntimeError, match="incomplete"):
                handle.publish(job)
        assert len(flush_threads) == 1
    finally:
        handle.close()


def test_backend_timeout_fails_the_finished_job(socket_dir):
    """A TimeoutError from MORI itself must not read as buffers still in use."""

    def get(*args):
        raise TimeoutError("backend already stopped")

    handle = _MoriWorkerHandle(
        SimpleNamespace(batch_get_ranges_into_ptr=get, close=lambda: None),
        "timeout",
        RankTopology(),
        socket_dir,
        1,
        5,
    )
    try:
        job = handle.load([BlockTransferPlan("failed", 0)])
        assert handle.wait(job).status is TransferJobStatus.FAILED
        assert handle.poll(job) is job
    finally:
        handle.close()


@pytest.fixture(params=["load", "store", "flush"])
def blocked_transfer(request, monkeypatch, socket_dir):
    started = threading.Event()
    release = threading.Event()
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(embedded.time, "monotonic", lambda: clock.now)

    def block(stage):
        if request.param == stage:
            started.set()
            assert release.wait(5)

    def get(keys, *args):
        block("load")
        return [True] * len(keys)

    def put(keys, *args):
        block("store")
        return [True] * len(keys)

    def flush():
        block("flush")
        return True

    client = SimpleNamespace(
        batch_get_ranges_into_ptr=get,
        batch_put_ranges_from_ptr=put,
        flush=flush,
        close=lambda: None,
    )
    handle = _MoriWorkerHandle(client, "blocked", RankTopology(), socket_dir, 1, 0.1)
    transfer = handle.load if request.param == "load" else handle.store
    try:
        job = transfer([BlockTransferPlan("running", 0)])
        assert started.wait(5)
        yield handle, job, transfer, release, clock
    finally:
        release.set()
        handle.close()


@pytest.mark.parametrize("operation", ["poll", "wait", "cancel"])
def test_transfer_timeout_keeps_buffers_owned(blocked_transfer, operation):
    handle, job, _, release, clock = blocked_transfer
    assert handle.poll(job) is None
    clock.now += 1
    with pytest.raises(TimeoutError, match="buffers still in use"):
        getattr(handle, operation)(job)
    assert job.status is TransferJobStatus.RUNNING

    release.set()
    handle.close()
    assert handle.poll(job).status is TransferJobStatus.COMPLETED


def test_timeout_does_not_count_time_waiting_for_a_worker(blocked_transfer):
    handle, _, transfer, release, clock = blocked_transfer
    queued = transfer([BlockTransferPlan("queued", 1)])
    finished = threading.Event()
    handle._futures[id(queued)].add_done_callback(lambda _: finished.set())
    clock.now += 1
    assert handle.poll(queued) is None

    release.set()
    assert finished.wait(5)
    assert handle.poll(queued).status is TransferJobStatus.COMPLETED


@pytest.mark.parametrize("has_close", [False, True])
def test_worker_close_releases_mori(monkeypatch, socket_dir, has_close):
    """MORI builds without close() only get a final flush."""
    monkeypatch.setitem(
        sys.modules,
        "mori.cpp",
        SimpleNamespace(MemoryLocationType=SimpleNamespace(CPU=0, GPU=1)),
    )
    calls: list[str] = []

    def flush() -> bool:
        calls.append("flush")
        return True

    client = SimpleNamespace(
        register_memory=lambda *a: True,
        deregister_memory=lambda ptr: calls.append("deregister_memory"),
        batch_exists=lambda keys: [True] * len(keys),
        flush=flush,
    )
    if has_close:
        client.close = lambda: calls.append("close")
    handle = _MoriWorkerHandle(client, "release", RankTopology(), socket_dir, 1, 5)
    handle.register_buffers({"layer0": torch.zeros(16, dtype=torch.uint8)})
    scheduler = _MoriSchedulerHandle("release", RankTopology(), socket_dir)
    try:
        assert scheduler.lookup(["k"]) == [True]
        handle.close()
        assert scheduler.lookup(["k"]) == [None]
    finally:
        scheduler.close()
    assert calls == ["deregister_memory", "close" if has_close else "flush"]


def test_lookup_server_close_does_not_unlink_a_replacement(socket_dir):
    client = SimpleNamespace(batch_exists=lambda keys: [True] * len(keys))
    path = _lookup_socket_path("replaced", (0, 0, 0, 0), socket_dir)
    first = _MoriLookupServer(path, client)
    first.start()
    first.close()
    second = _MoriLookupServer(path, client)
    second.start()
    try:
        first.close()
        scheduler = _MoriSchedulerHandle("replaced", RankTopology(), socket_dir)
        assert scheduler.lookup(["k"]) == [True]
    finally:
        second.close()


def _engine_step(scheduler, worker, before_load=lambda: None):
    """One engine step with the worker connector driven as the model runner does."""
    output = scheduler.schedule()
    before_load()
    worker.bind_connector_metadata(output.kv_connector_metadata)
    worker.start_load_kv(None)
    worker.wait_for_save()
    results = worker.get_transfer_results(output.finished_req_ids)
    runner_output = create_model_runner_output(
        [scheduler.requests[req_id] for req_id in output.num_scheduled_tokens],
        finished_sending=results.finished_sending,
        finished_recving=results.finished_recving,
        failed_recving=results.failed_recving,
        invalid_block_ids=worker.get_block_ids_with_load_errors(),
        kv_connector_worker_meta=worker.build_connector_worker_meta(),
    )
    worker.clear_connector_metadata()
    scheduler.update_from_output(output, runner_output)
    return output


def _run_to_completion(scheduler, worker) -> dict[str, int]:
    scheduled: dict[str, int] = {}
    for _ in range(10):
        if not scheduler.has_requests():
            return scheduled
        output = _engine_step(scheduler, worker)
        for req_id, count in output.num_scheduled_tokens.items():
            scheduled[req_id] = scheduled.get(req_id, 0) + count
    raise AssertionError("the engine did not drain")


def _attention_and_sliding_window_config() -> KVCacheConfig:
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16
    )
    groups = [
        new_kv_cache_group(["full"], spec),
        new_kv_cache_group(
            ["window"],
            SlidingWindowSpec(
                block_size=spec.block_size,
                num_kv_heads=spec.num_kv_heads,
                head_size=spec.head_size,
                dtype=spec.dtype,
                sliding_window=64,
            ),
        ),
    ]
    page_bytes = groups[0].kv_cache_spec.page_size_bytes
    return KVCacheConfig(
        num_blocks=16,
        kv_cache_groups=groups,
        kv_cache_tensors=[
            KVCacheTensor(
                size=16 * page_bytes,
                layers=group.layer_names,
                layer_stride=16 * page_bytes,
                block_stride=page_bytes,
            )
            for group in groups
        ],
    )


@pytest.mark.parametrize(
    ("num_groups", "load_async"), [(1, True), (1, False), (2, True)]
)
@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_object_evicted_after_lookup_follows_failure_policy(
    monkeypatch, socket_dir, num_groups, load_async, policy
):
    """A hit that is gone by load time must fail or recompute, never reuse KV."""
    runtime = install_memory_runtime(monkeypatch)
    if num_groups == 1:
        kv_cache_config = _kv_cache_config()
        kv_caches = make_kv_caches()
    else:
        kv_cache_config = _attention_and_sliding_window_config()
        kv_caches = {
            name: torch.zeros(
                (16, kv_cache_config.kv_cache_tensors[0].block_stride),
                dtype=torch.uint8,
            )
            for name in ("full", "window")
        }
    vllm_config = create_vllm_config(
        kv_connector="UMBPStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "mode": "embedded",
            "lookup_dir": socket_dir,
            "load_async": load_async,
        },
        kv_load_failure_policy=policy,
    )
    scheduler = create_scheduler(
        vllm_config,
        num_blocks=kv_cache_config.num_blocks,
        kv_cache_config=kv_cache_config,
    )
    worker = UMBPStoreConnector(vllm_config, KVConnectorRole.WORKER, kv_cache_config)
    worker.register_kv_caches(kv_caches)
    handshake(scheduler.connector, worker)
    num_tokens = 3 * scheduler.block_size + 1
    num_hit_tokens = 3 * scheduler.block_size

    def same_prompt():
        return create_request(
            num_tokens=num_tokens, common_prefix_len=num_tokens, max_tokens=1
        )

    scheduler.add_request(same_prompt())
    _run_to_completion(scheduler, worker)
    assert scheduler.reset_prefix_cache()

    request = same_prompt()
    scheduler.add_request(request)
    free_blocks = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()

    def evict_after_lookup():
        assert request.prefill_stats.num_external_cached_tokens == num_hit_tokens
        runtime.evict_all()

    _engine_step(scheduler, worker, before_load=evict_after_lookup)
    if policy == "fail":
        assert request.status == RequestStatus.FINISHED_ERROR
        _run_to_completion(scheduler, worker)
        assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == (
            free_blocks
        )
    else:
        scheduled = _run_to_completion(scheduler, worker)
        assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
        assert scheduled[request.request_id] >= num_tokens
    # Blocks the failed load left unfilled must never serve a prefix hit.
    _, num_cached, _ = scheduler.kv_cache_manager.get_computed_blocks(same_prompt())
    assert num_cached == (0 if policy == "fail" else num_hit_tokens)
    worker.shutdown()


# ---------------------------------------------------------------------------
# Pipeline parallelism
#
# A pipeline-parallel producer keys each object by its stage (pp_rank). A KV
# cache group whose layers sit on some stages only (the DSpark drafter on the
# last stage) has objects on those stages only, so lookups, loads and the
# replicated-group agreement must follow the stages that report the group.
# These run on the in-memory runtime: no MORI client, no GPU.
# ---------------------------------------------------------------------------

_PP = {"pipeline_parallel_size": 2, "world_size": 2}


def _pp_handshake(pp_rank, group_ids, replicated=()):
    return UMBPHandshakeMetadata("ns", replicated, pp_rank, group_ids)


@pytest.fixture
def pp_scheduler(monkeypatch):
    """Build embedded scheduler connectors for a two-stage engine; shut them
    down after the test."""
    install_memory_runtime(monkeypatch)
    built = []

    def build(**extra):
        connector = UMBPStoreConnector(
            _vllm_config({"mode": "embedded", **extra}, **_PP),
            KVConnectorRole.SCHEDULER,
            _kv_cache_config(),
        )
        built.append(connector)
        return connector

    yield build
    for connector in built:
        connector.shutdown()


def _pp_vllm_config(num_layers: int = 4) -> SimpleNamespace:
    vllm_config = _vllm_config({"mode": "embedded"}, **_PP)
    vllm_config.model_config.get_total_num_hidden_layers = lambda: num_layers
    return vllm_config


def test_rank_topology_limits_namespaces_to_pp_ranks():
    topology = RankTopology(tp_size=2, pp_size=4, pp_rank=1)
    last_stage_only = RankTopology(tp_size=2, pp_size=4, pp_rank=1, pp_ranks=(3,))

    assert topology.rank_count == 8
    assert last_stage_only.rank_count == 2
    assert last_stage_only.all_namespaces() == ((0, 0, 0, 3), (1, 0, 0, 3))


def test_worker_drops_plans_of_groups_on_other_stages():
    planner = KVLayoutPlanner((KVRegion("attention", 0, 32, 32, 0, 16),))
    planner.register_kv_caches({"attention": torch.empty((8, 16), dtype=torch.float16)})
    worker = UMBPStoreConnectorWorker(_WorkerHandle(), planner)  # holds group 0
    plans = [
        BlockTransferPlan("attn-key", 2, group_id=0),
        BlockTransferPlan("draft-key", 3, group_id=1),
    ]
    batch = BlockLoadBatch(
        keys=["attn-key", "draft-key"],
        block_ids=[2, 3],
        group_ids=[0, 1],
        request_id="req",
    )

    assert worker.local_group_ids == (0,)
    assert [plan.key for plan in worker._select_local(plans)] == ["attn-key"]
    local = worker._select_local(batch)
    assert (local.keys, local.block_ids, local.group_ids) == (["attn-key"], [2], [0])


@pytest.mark.parametrize("key_namespace", ["auto", "explicit"])
def test_scheduler_looks_a_group_up_only_on_its_stages(pp_scheduler, key_namespace):
    scheduler = pp_scheduler(key_namespace=key_namespace)
    scheduler.set_xfer_handshake_metadata(
        {0: _pp_handshake(0, (0,)), 1: _pp_handshake(1, (0, 1))}
    )
    connector_scheduler = scheduler.connector_scheduler

    assert connector_scheduler._topology_for(0).rank_count == 2
    assert connector_scheduler._topology_for(1).all_namespaces() == ((0, 0, 0, 1),)


def test_stages_agree_on_replicated_groups_they_hold(pp_scheduler):
    """A group held by some stages only is replicated if its holders say so;
    holders that disagree are a configuration error."""
    scheduler = pp_scheduler()
    scheduler.set_xfer_handshake_metadata(
        {0: _pp_handshake(0, (0,)), 1: _pp_handshake(1, (0, 1), (1,))}
    )
    assert scheduler._replicated_groups == frozenset({1})

    with pytest.raises(ValueError, match="disagree"):
        scheduler.set_xfer_handshake_metadata(
            {0: _pp_handshake(0, (0, 1)), 1: _pp_handshake(1, (0, 1), (1,))}
        )


def test_layer_partition_changes_the_namespace(monkeypatch):
    """Stage keys name a stage, so engines that split the layers differently
    must not share objects."""
    namespaces = set()
    for partition in ("2,2", "3,1"):
        monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", partition)
        namespaces.add(
            UMBPNamespace.from_vllm_config(_pp_vllm_config(), _kv_cache_config())
        )
    assert len(namespaces) == 2


def test_group_block_size_changes_the_pp_namespace():
    first = _kv_cache_config()
    group = first.kv_cache_groups[0]
    spec = replace(group.kv_cache_spec, block_size=2 * group.kv_cache_spec.block_size)
    other = replace(
        first,
        kv_cache_groups=[
            replace(group, kv_cache_spec=spec),
            *first.kv_cache_groups[1:],
        ],
    )
    vllm_config = _pp_vllm_config()
    assert UMBPNamespace.from_vllm_config(
        vllm_config, first
    ) != UMBPNamespace.from_vllm_config(vllm_config, other)


def test_pipeline_stages_derive_one_namespace():
    """Each stage sees only its own layers; the namespace must still agree."""
    first = _kv_cache_config()
    last = replace(
        first,
        kv_cache_groups=[
            replace(group, layer_names=[f"{name}.last" for name in group.layer_names])
            for group in first.kv_cache_groups
        ],
    )

    vllm_config = _pp_vllm_config()
    assert UMBPNamespace.from_vllm_config(
        vllm_config, first
    ) == UMBPNamespace.from_vllm_config(vllm_config, last)
