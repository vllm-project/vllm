# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""touch_gpu_hits: a GPU prefix hit refreshes the pool's recency of its blocks."""

import importlib.util
import threading
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from tests.v1.kv_connector.umbp_test_utils import (
    _kv_cache_config,
    _SchedulerHandle,
    _vllm_config,
    make_request,
    make_scheduler_output,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    BlockIdentityCodec,
    UMBPNamespace,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.standalone import (
    _StandaloneSchedulerHandle,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler import (
    UMBPStoreConnectorScheduler,
)
from vllm.platforms import current_platform

mori_available = importlib.util.find_spec("mori") is not None

pytestmark = pytest.mark.skipif(
    not (current_platform.is_rocm() and mori_available),
    reason="UMBP is only available on ROCm with the mori package installed",
)

_CODEC = BlockIdentityCodec(UMBPNamespace("touch"))


class _TouchHandle(_SchedulerHandle):
    """Scheduler handle whose pool records touches; futures resolve on demand."""

    def __init__(self, *, resolve: bool = True, fail: bool = False) -> None:
        super().__init__([])
        self.resolve = resolve
        self.fail = fail
        self.touches: list[list[str]] = []
        self.futures: list[Future] = []

    def touch_async(self, keys):
        self.touches.append(list(keys))
        future: Future = Future()
        if self.fail:
            future.set_exception(RuntimeError("pool went away"))
        elif self.resolve:
            future.set_result(len(keys))
        self.futures.append(future)
        return future


def _scheduler(handle, **extra) -> UMBPStoreConnectorScheduler:
    return UMBPStoreConnectorScheduler(
        _vllm_config({"mode": "standalone", "lookup_async": False, **extra}),
        _kv_cache_config(),
        handle,
        _CODEC,
    )


def _request(request_id: str = "r"):
    return make_request(
        request_id,
        num_tokens=48,
        block_hashes=[b"a", b"b", b"c"],
        block_ids=([3, 4, 5],),
    )


def _admit(scheduler, request, gpu_hit_tokens: int) -> None:
    """One waiting-request lookup, then admission with the request's blocks."""
    scheduler.get_num_new_matched_tokens(request, gpu_hit_tokens)
    scheduler.update_state_after_alloc(
        request,
        SimpleNamespace(get_block_ids=lambda group_ids: ([3, 4, 5],)),
        0,
    )


def _key(block_hash: bytes) -> str:
    return _CODEC.key(block_hash, 0)


def test_touch_is_off_by_default():
    handle = _TouchHandle()
    scheduler = _scheduler(handle)
    try:
        _admit(scheduler, _request(), 32)
        scheduler.build_connector_meta(make_scheduler_output())
    finally:
        scheduler.close()
    assert handle.touches == []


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


def test_request_without_gpu_hit_touches_nothing():
    handle = _TouchHandle()
    scheduler = _scheduler(handle, touch_gpu_hits=True)
    try:
        _admit(scheduler, _request(), 0)
        scheduler.build_connector_meta(make_scheduler_output())
    finally:
        scheduler.close()
    assert handle.touches == []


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
    handle = _TouchHandle(fail=True)
    scheduler = _scheduler(handle, touch_gpu_hits=True)
    try:
        _admit(scheduler, _request("first"), 16)
        scheduler.build_connector_meta(make_scheduler_output())
        _admit(scheduler, _request("second"), 32)
        scheduler.build_connector_meta(make_scheduler_output())
    finally:
        scheduler.close()
    assert handle.touches == [[_key(b"a")], [_key(b"b")]]


class _NoTouchHandle(_SchedulerHandle):
    def touch_async(self, keys):
        return None


@pytest.mark.parametrize(
    "handle", [_SchedulerHandle([]), _NoTouchHandle([])], ids=["absent", "none"]
)
def test_runtime_that_cannot_touch_disables_the_option(handle):
    scheduler = _scheduler(handle, touch_gpu_hits=True)
    try:
        _admit(scheduler, _request("first"), 32)
        scheduler.build_connector_meta(make_scheduler_output())
        assert not scheduler._touch_enabled
        _admit(scheduler, _request("second"), 48)
        scheduler.build_connector_meta(make_scheduler_output())
    finally:
        scheduler.close()
    assert scheduler._touch_pending == []
    assert scheduler._touch_local_tokens == {}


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
    def __init__(self, *, block: threading.Event | None = None) -> None:
        self.calls: list[list[str]] = []
        self.block = block

    def batch_touch(self, keys):
        if self.block is not None:
            self.block.wait(timeout=5)
        self.calls.append(list(keys))
        return len(keys) - 1

    def close(self):
        pass


def test_standalone_handle_batches_touches(monkeypatch):
    import vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.standalone as sa

    monkeypatch.setattr(sa, "_TOUCH_BATCH_KEYS", 2)
    client = _TouchClient()
    handle = _StandaloneSchedulerHandle(client, "unix:///tmp/touch.sock", 1.0, 1.0)
    try:
        future = handle.touch_async(["k1", "k2", "k3"])
        assert future is not None
        assert future.result(timeout=5) == 1 + 0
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
