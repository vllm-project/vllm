# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""touch_gpu_hits: a GPU prefix hit refreshes the pool's recency of its objects."""

import importlib.util
import logging
import threading
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from tests.v1.kv_connector.umbp_test_utils import (
    _hybrid_kv_cache_config,
    _kv_cache_config,
    _SchedulerHandle,
    _vllm_config,
    make_request,
    make_scheduler_output,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    BlockIdentityCodec,
    RankTopology,
    UMBPNamespace,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.embedded import (
    _lookup_socket_path,
    _MoriLookupServer,
    _MoriSchedulerHandle,
    _MoriWorkerHandle,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.standalone import (
    _StandaloneSchedulerHandle,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler import (
    UMBPStoreConnectorScheduler,
)
from vllm.platforms import current_platform
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

mori_available = importlib.util.find_spec("mori") is not None

pytestmark = pytest.mark.skipif(
    not (current_platform.is_rocm() and mori_available),
    reason="UMBP is only available on ROCm with the mori package installed",
)

_CODEC = BlockIdentityCodec(UMBPNamespace("touch"))


class _TouchHandle(_SchedulerHandle):
    """Scheduler handle whose pool records touches; futures resolve on demand."""

    def __init__(self, *, resolve: bool = True, error: Exception | None = None) -> None:
        super().__init__([])
        self.resolve = resolve
        self.error = error
        self.touches: list[list[str]] = []
        self.futures: list[Future] = []

    def touch_async(self, keys):
        self.touches.append(list(keys))
        future: Future = Future()
        if self.error is not None:
            future.set_exception(self.error)
        elif self.resolve:
            future.set_result(len(keys))
        self.futures.append(future)
        return future


def _scheduler(handle, kv_cache_config=None, prefix_match_unit=None, **extra):
    return UMBPStoreConnectorScheduler(
        _vllm_config(
            {"mode": "standalone", "lookup_async": False, **extra},
            prefix_match_unit=prefix_match_unit,
        ),
        kv_cache_config or _kv_cache_config(),
        handle,
        _CODEC,
    )


def _request(request_id: str = "r", block_hashes=(b"a", b"b", b"c")):
    return make_request(
        request_id,
        num_tokens=16 * len(block_hashes),
        block_hashes=list(block_hashes),
        block_ids=([3, 4, 5],),
    )


def _admit(scheduler, request, gpu_hit_tokens: int) -> None:
    """One waiting-request lookup, then admission with the request's blocks."""
    scheduler.get_num_new_matched_tokens(request, gpu_hit_tokens)
    scheduler.update_state_after_alloc(
        request,
        SimpleNamespace(get_block_ids=lambda group_ids: ([3, 4, 5],) * len(group_ids)),
        0,
    )


def _touched_after_admission(scheduler, handle, request, gpu_hit_tokens):
    try:
        _admit(scheduler, request, gpu_hit_tokens)
        scheduler.build_connector_meta(make_scheduler_output())
    finally:
        scheduler.close()
    return handle.touches


def _key(block_hash: bytes, group_id: int = 0) -> str:
    return _CODEC.key(block_hash, group_id)


def test_touch_is_on_by_default():
    handle = _TouchHandle()
    scheduler = _scheduler(handle)
    assert _touched_after_admission(scheduler, handle, _request(), 32) == [
        [_key(b"b"), _key(b"a")]
    ]


def test_touch_can_be_turned_off():
    handle = _TouchHandle()
    scheduler = _scheduler(handle, touch_gpu_hits=False)
    assert _touched_after_admission(scheduler, handle, _request(), 32) == []


def test_gpu_hit_touches_its_blocks_tail_first():
    handle = _TouchHandle()
    scheduler = _scheduler(handle, touch_gpu_hits=True)
    try:
        _admit(scheduler, _request(), 32)
        # Keys go out with the step's metadata, off the admission path.
        assert handle.touches == []
        scheduler.build_connector_meta(make_scheduler_output())
    finally:
        scheduler.close()
    # Only the two hit blocks; the head is sent last so it ends most recent.
    assert handle.touches == [[_key(b"b"), _key(b"a")]]


def test_hybrid_gpu_hit_touches_the_state_at_its_end():
    handle = _TouchHandle()
    scheduler = _scheduler(handle, _hybrid_kv_cache_config(), touch_gpu_hits=True)
    # Every attention block, but only the Mamba state the hit resumes from.
    assert _touched_after_admission(scheduler, handle, _request(), 32) == [
        [_key(b"b", 1), _key(b"b", 0), _key(b"a", 0)]
    ]


def test_hybrid_gpu_hit_inside_a_page_touches_the_partial_page():
    handle = _TouchHandle()
    scheduler = _scheduler(
        handle, _hybrid_kv_cache_config(), prefix_match_unit=4, touch_gpu_hits=True
    )
    assert scheduler.hash_block_size == 4
    hashes = [bytes([index]) for index in range(8)]
    request = make_request(
        "r", num_tokens=32, block_hashes=hashes, block_ids=([3, 4], [3, 4])
    )
    # 20 tokens: the full page ending at 16, then the page and the state that
    # a hit ending at 20 stores under the hash of tokens 16-20.
    assert _touched_after_admission(scheduler, handle, request, 20) == [
        [_key(hashes[4], 1), _key(hashes[4], 0), _key(hashes[3], 0)]
    ]


def test_sliding_window_gpu_hit_touches_only_the_window():
    config = _kv_cache_config()
    config.kv_cache_groups[0].manager_config = SlidingWindowManager.config(
        sliding_window=32
    )
    config.prefix_cache_retention_interval = 0
    handle = _TouchHandle()
    scheduler = _scheduler(handle, config, touch_gpu_hits=True)
    request = _request(block_hashes=(b"a", b"b", b"c", b"d", b"e"))
    assert _touched_after_admission(scheduler, handle, request, 64) == [
        [_key(b"d"), _key(b"c")]
    ]


def test_recently_touched_blocks_are_not_sent_again():
    handle = _TouchHandle()
    scheduler = _scheduler(handle, touch_gpu_hits=True)
    try:
        _admit(scheduler, _request("first"), 32)
        scheduler.build_connector_meta(make_scheduler_output())
        # A second request sharing the prefix and one more hit block.
        _admit(scheduler, _request("second"), 48)
        scheduler.build_connector_meta(make_scheduler_output())
    finally:
        scheduler.close()
    assert handle.touches == [[_key(b"b"), _key(b"a")], [_key(b"c")]]


def test_one_touch_in_flight_and_later_keys_wait_for_it():
    handle = _TouchHandle(resolve=False)
    scheduler = _scheduler(handle, touch_gpu_hits=True)
    try:
        _admit(scheduler, _request("first"), 16)
        scheduler.build_connector_meta(make_scheduler_output())
        _admit(scheduler, _request("second"), 32)
        scheduler.build_connector_meta(make_scheduler_output())
        assert handle.touches == [[_key(b"a")]]
        handle.futures[0].set_result(1)
        scheduler.build_connector_meta(make_scheduler_output())
    finally:
        scheduler.close()
    assert handle.touches == [[_key(b"a")], [_key(b"b")]]


def test_failed_touch_is_only_logged():
    handle = _TouchHandle(error=RuntimeError("pool went away"))
    scheduler = _scheduler(handle, touch_gpu_hits=True)
    try:
        _admit(scheduler, _request("first"), 16)
        scheduler.build_connector_meta(make_scheduler_output())
        _admit(scheduler, _request("second"), 32)
        scheduler.build_connector_meta(make_scheduler_output())
    finally:
        scheduler.close()
    assert scheduler._touch_enabled
    assert handle.touches == [[_key(b"a")], [_key(b"b")]]


class _NoTouchHandle(_SchedulerHandle):
    def touch_async(self, keys):
        return None


@pytest.mark.parametrize(
    "handle",
    [
        _SchedulerHandle([]),
        _NoTouchHandle([]),
        _TouchHandle(error=NotImplementedError("no batch_touch")),
    ],
    ids=["absent", "none", "pool-cannot-touch"],
)
def test_runtime_that_cannot_touch_disables_the_option(handle):
    scheduler = _scheduler(handle, touch_gpu_hits=True)
    try:
        _admit(scheduler, _request("first"), 32)
        scheduler.build_connector_meta(make_scheduler_output())
        _admit(scheduler, _request("second"), 48)
        scheduler.build_connector_meta(make_scheduler_output())
        assert not scheduler._touch_enabled
        _admit(scheduler, _request("third"), 48)
        scheduler.build_connector_meta(make_scheduler_output())
    finally:
        scheduler.close()
    assert len(getattr(handle, "touches", [None])) == 1
    assert scheduler._touch_pending == []
    assert scheduler._touch_local_tokens == {}


def test_default_touch_turns_off_without_a_warning(caplog):
    scheduler = _scheduler(_SchedulerHandle([]))
    with caplog.at_level(logging.INFO):
        try:
            _admit(scheduler, _request(), 32)
            scheduler.build_connector_meta(make_scheduler_output())
        finally:
            scheduler.close()
    assert not scheduler._touch_enabled
    assert [
        record.levelno
        for record in caplog.records
        if "touch_gpu_hits is disabled" in record.getMessage()
    ] == [logging.INFO]


def test_finished_waiting_request_forgets_its_gpu_hit():
    handle = _TouchHandle()
    scheduler = _scheduler(handle, touch_gpu_hits=True)
    request = _request()
    try:
        scheduler.get_num_new_matched_tokens(request, 32)
        scheduler.build_connector_meta(make_scheduler_output(finished=["r"]))
    finally:
        scheduler.close()
    assert scheduler._touch_local_tokens == {}
    assert handle.touches == []


class _TouchClient:
    def __init__(self, keys=(), *, block: threading.Event | None = None) -> None:
        self.keys = set(keys)
        self.calls: list[list[str]] = []
        self.block = block

    def batch_exists(self, keys):
        return [key in self.keys for key in keys]

    def batch_touch(self, keys):
        if self.block is not None:
            self.block.wait(timeout=5)
        self.calls.append(list(keys))
        return sum(key in self.keys for key in keys)

    def clear(self):
        return True

    def close(self):
        pass


def test_embedded_gpu_hit_touches_each_ranks_copies(socket_dir):
    namespace = "touch-ranks"
    topology = RankTopology(tp_size=2)
    codecs = [
        BlockIdentityCodec(UMBPNamespace(namespace), tp_rank=rank) for rank in (0, 1)
    ]
    clients = [_TouchClient([codec.key(b"a")]) for codec in codecs]
    servers = [
        _MoriLookupServer(_lookup_socket_path(namespace, rank, socket_dir), client)
        for rank, client in zip(topology.all_namespaces(), clients, strict=True)
    ]
    for server in servers:
        server.start()
    scheduler = UMBPStoreConnectorScheduler(
        _vllm_config(
            {"mode": "embedded", "lookup_async": False, "touch_gpu_hits": True},
            tensor_parallel_size=2,
            world_size=2,
        ),
        _kv_cache_config(),
        _MoriSchedulerHandle(namespace, topology, socket_dir),
        codecs[0],
        topology,
    )
    try:
        _admit(scheduler, _request(), 32)
        scheduler.build_connector_meta(make_scheduler_output())
        future = scheduler._touch_future
        assert future is not None
        # Each rank holds only its copy of the head block.
        assert future.result(timeout=5) == 2
    finally:
        scheduler.close()
        for server in servers:
            server.close()
    for client, codec in zip(clients, codecs, strict=True):
        assert client.calls == [[codec.key(b"b"), codec.key(b"a")]]


def test_embedded_touch_skips_an_unavailable_rank(socket_dir):
    namespace = "touch-down"
    topology = RankTopology(tp_size=2)
    codecs = [
        BlockIdentityCodec(UMBPNamespace(namespace), tp_rank=rank) for rank in (0, 1)
    ]
    client = _TouchClient([codecs[0].key(b"a")])
    server = _MoriLookupServer(
        _lookup_socket_path(namespace, topology.all_namespaces()[0], socket_dir),
        client,
    )
    server.start()
    handle = _MoriSchedulerHandle(namespace, topology, socket_dir)
    try:
        future = handle.touch_async([codec.key(b"a") for codec in codecs])
        assert future is not None
        assert future.result(timeout=5) == 1
    finally:
        handle.close()
        server.close()
    assert client.calls == [[codecs[0].key(b"a")]]


def test_embedded_worker_without_batch_touch_cannot_touch(socket_dir):
    path = _lookup_socket_path("touch-old", (0, 0, 0, 0), socket_dir)
    worker = _MoriWorkerHandle(
        SimpleNamespace(
            batch_exists=lambda keys: [False] * len(keys), close=lambda: None
        ),
        "touch-old",
        RankTopology(),
        socket_dir,
        1,
        1.0,
    )
    assert worker.batch_touch(["k"]) is None
    server = _MoriLookupServer(path, worker)
    server.start()
    handle = _MoriSchedulerHandle("touch-old", RankTopology(), socket_dir)
    try:
        future = handle.touch_async(["k"])
        assert future is not None
        with pytest.raises(NotImplementedError):
            future.result(timeout=5)
    finally:
        handle.close()
        server.close()
        worker.close()


def test_embedded_touch_batches_keys(socket_dir, monkeypatch):
    import vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.embedded as em

    monkeypatch.setattr(em, "_TOUCH_BATCH_KEYS", 2)
    client = _TouchClient(["k1", "k3"])
    server = _MoriLookupServer(
        _lookup_socket_path("touch-batch", (0, 0, 0, 0), socket_dir), client
    )
    server.start()
    handle = _MoriSchedulerHandle("touch-batch", RankTopology(), socket_dir)
    try:
        future = handle.touch_async(["k1", "k2", "k3"])
        assert future is not None
        assert future.result(timeout=5) == 2
    finally:
        handle.close()
        server.close()
    assert client.calls == [["k1", "k2"], ["k3"]]


def test_standalone_handle_batches_touches(monkeypatch):
    import vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.standalone as sa

    monkeypatch.setattr(sa, "_TOUCH_BATCH_KEYS", 2)
    client = _TouchClient(["k1", "k3"])
    handle = _StandaloneSchedulerHandle(client, "unix:///tmp/touch.sock", 1.0, 1.0)
    try:
        future = handle.touch_async(["k1", "k2", "k3"])
        assert future is not None
        assert future.result(timeout=5) == 2
    finally:
        handle.close()
    assert client.calls == [["k1", "k2"], ["k3"]]


def test_standalone_handle_without_batch_touch_cannot_touch():
    client = SimpleNamespace(close=lambda: None)
    handle = _StandaloneSchedulerHandle(client, "unix:///tmp/touch.sock", 1.0, 1.0)
    try:
        assert handle.touch_async(["k"]) is None
    finally:
        handle.close()


def test_standalone_close_leaves_a_stuck_touch_behind():
    gate = threading.Event()
    client = _TouchClient(block=gate)
    handle = _StandaloneSchedulerHandle(client, "unix:///tmp/touch.sock", 1.0, 0.1)
    try:
        handle.touch_async(["k"])
        handle.close()
        # MORI's close() would wait for the stuck call; the client is dropped.
        assert handle._client is None
    finally:
        gate.set()
