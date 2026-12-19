# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for UMBP prefix lookup accounting."""

import threading
from contextlib import ExitStack
from functools import partial

import msgspec
import pytest
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from tests.v1.kv_connector.umbp_test_utils import (
    _kv_cache_config,
    _vllm_config,
    make_request,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiKVConnectorPromMetrics,
    MultiKVConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.connector import (
    UMBPStoreConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    BlockIdentityCodec,
    RankTopology,
    UMBPNamespace,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.embedded import (
    _lookup_socket_path,
    _MoriLookupServer,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.standalone import (
    _StandaloneSchedulerHandle,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler import (
    UMBPStoreConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.stats import (
    UMBPStoreConnectorStats,
)

RANK0 = "tp0:pcp0:dcp0:pp0"
RANK1 = "tp1:pcp0:dcp0:pp0"


class _Pool:
    def __init__(self, hit=True):
        self.hit = hit

    def batch_exists(self, keys):
        return [self.hit] * len(keys)

    def clear(self):
        return True


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(
    "first_hit,second_up", [(False, True), (True, True), (True, False)]
)
def test_prefix_lookup_counts_only_contacted_ranks(
    socket_dir, enabled, first_hit, second_up
):
    options = {"lookup_dir": socket_dir, "key_namespace": "test", "load_async": False}
    if enabled:
        options["enable_lookup_metrics"] = True
    config = _vllm_config(options, tensor_parallel_size=2, world_size=2)
    connector = UMBPStoreConnector(
        config, KVConnectorRole.SCHEDULER, _kv_cache_config()
    )
    with ExitStack() as stack:
        stack.callback(connector.shutdown)
        for i, rank in enumerate(RankTopology(tp_size=2).all_namespaces()):
            if i == 1 and not second_up:
                continue
            path = _lookup_socket_path("test", rank, socket_dir, ":dp0")
            server = _MoriLookupServer(path, _Pool(first_hit))
            server.start()
            stack.callback(server.close)
        assert connector.get_kv_connector_stats() is None
        # No full block can be queried if the final prompt token is reserved.
        connector.get_num_new_matched_tokens(make_request(num_tokens=16), 0)
        assert connector.get_kv_connector_stats() is None
        result = connector.get_num_new_matched_tokens(make_request(), 0)
        assert result == (16 if first_hit and second_up else 0, False)
        stats = connector.get_kv_connector_stats()
        assert connector.get_kv_connector_stats() is None
        if not enabled:
            assert stats is None
            return
        timing = stats.to_dict()["lookup_timing"]["sync"]
        assert timing["calls"] == 1
        assert timing["cpu_ns"] >= 0
        rpcs = timing["rpcs"]
        assert set(rpcs) == ({RANK0, RANK1} if first_hit else {RANK0})
        assert all(rpc["calls"] == 1 for rpc in rpcs.values())
        assert 0 < sum(rpc["wall_ns"] for rpc in rpcs.values()) <= timing["wall_ns"]


@pytest.mark.parametrize("cancel_queued", [False, True])
def test_pending_polls_and_rechecks_do_not_count_as_prefix_lookups(
    socket_dir, cancel_queued
):
    entered = threading.Event()
    release = threading.Event()

    class GatedPool(_Pool):
        def batch_exists(self, keys):
            entered.set()
            assert release.wait(timeout=5)
            return super().batch_exists(keys)

    config = _vllm_config(
        dict(
            key_namespace="test",
            lookup_dir=socket_dir,
            lookup_async=True,
            lookup_workers=1 if cancel_queued else 2,
            enable_lookup_metrics=True,
            load_async=False,
        )
    )
    connector = UMBPStoreConnector(
        config, KVConnectorRole.SCHEDULER, _kv_cache_config()
    )
    scheduler = connector.connector_scheduler
    path = _lookup_socket_path("test", (0, 0, 0, 0), socket_dir, ":dp0")
    server = _MoriLookupServer(path, GatedPool())
    server.start()
    requests = [make_request("a"), make_request("b")]
    try:
        for request in requests:
            assert connector.get_num_new_matched_tokens(request, 0) == (None, False)
        assert entered.wait(timeout=5)
        assert connector.get_num_new_matched_tokens(requests[0], 0) == (None, False)
        if cancel_queued:
            # Changing the request invalidates the queued work before it starts.
            short = make_request("b", num_tokens=1, block_hashes=[])
            assert connector.get_num_new_matched_tokens(short, 0) == (0, False)
            requests.pop()
        assert connector.get_kv_connector_stats() is None
        release.set()
        for request in requests:
            scheduler._pending_lookups[request.request_id].future.result(timeout=5)
            assert connector.get_num_new_matched_tokens(request, 0) == (16, False)
        stats = connector.get_kv_connector_stats()
        timings = stats.to_dict()["lookup_timing"]
        assert set(timings) == {"async"}
        assert timings["async"]["calls"] == len(requests)
        assert timings["async"]["rpcs"][RANK0]["calls"] == len(requests)
        # Store checks and event reconciliation share this lower-level path.
        assert scheduler._lookup_all_ranks([["other"]]) == [True]
        assert connector.get_kv_connector_stats() is None
    finally:
        release.set()
        connector.shutdown()
        server.close()


@pytest.mark.parametrize("short_reply", [True, False])
def test_standalone_lookup_has_no_rank_rpc(short_reply):
    class Pool(_Pool):
        def batch_exists(self, keys):
            return [] if short_reply else super().batch_exists(keys)

    scheduler = UMBPStoreConnectorScheduler(
        _vllm_config({"mode": "standalone", "enable_lookup_metrics": True}),
        _kv_cache_config(),
        _StandaloneSchedulerHandle(Pool(), "test", 1, 1),
        BlockIdentityCodec(UMBPNamespace("test")),
    )
    try:
        matched, _ = scheduler.get_num_new_matched_tokens(make_request(), 0)
        assert matched == (0 if short_reply else 16)
        stats = scheduler.get_kv_connector_stats()
        assert stats.reduce()["lookup_sync_calls"] == 1
        assert stats.to_dict()["lookup_timing"]["sync"]["rpcs"] == {}
    finally:
        scheduler.close()


def test_lookup_stats_aggregate_and_export_once_per_interval():
    registry = CollectorRegistry()
    args = (
        _vllm_config({}),
        {
            Counter: partial(Counter, registry=registry),
            Gauge: Gauge,
            Histogram: Histogram,
        },
        ["model_name", "engine"],
        {1: ["model", "1"]},
    )
    metrics = UMBPStoreConnector.build_prom_metrics(*args)
    name = "UMBPStoreConnector"
    multi = MultiKVConnectorPromMetrics(*args, {name: metrics})
    labels = {"model_name": "model", "engine": "1", "mode": "sync"}
    value = registry.get_sample_value
    assert value("vllm:umbp_lookup_calls_total", labels) is None
    stats = UMBPStoreConnectorStats()
    stats.record_lookup(
        "sync",
        1,
        250_000_000,
        125_000_000,
        {RANK0: {"calls": 1, "wall_ns": 125_000_000}},
    )
    wire = msgspec.msgpack.decode(msgspec.msgpack.encode(stats.to_dict()))
    restored = UMBPStoreConnector.build_kv_connector_stats(wire)
    metrics.observe(wire, 1)
    assert value("vllm:umbp_lookup_seconds_total", labels) == 0.25
    worker = UMBPStoreConnectorStats()
    worker.record("load", completed=1)
    combined = MultiKVConnectorStats({name: worker})
    combined.aggregate(MultiKVConnectorStats({name: restored}))
    multi.observe(combined.to_dict(), 1)
    assert value("vllm:umbp_lookup_calls_total", labels) == 2
    assert value("vllm:umbp_lookup_seconds_total", labels) == 0.5
    assert value("vllm:umbp_lookup_cpu_seconds_total", labels) == 0.25
    rank_labels = {**labels, "rank": RANK0}
    assert value("vllm:umbp_lookup_rpc_calls_total", rank_labels) == 2
    assert value("vllm:umbp_lookup_rpc_seconds_total", rank_labels) == 0.25
    load = {"model_name": "model", "engine": "1", "operation": "load"}
    assert value("vllm:umbp_transfer_completed_total", load) == 1
    assert (
        value(
            "vllm:umbp_transfer_completed_total", {**load, "operation": "lookup_timing"}
        )
        is None
    )
    total = stats.aggregate(restored)
    combined.reset()
    assert combined.is_empty()
    assert total.reduce()[f"lookup_sync_rpc_{RANK0}_wall_ns"] == 250_000_000
