# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from tests.v1.kv_connector.umbp_test_utils import (
    _kv_cache_config,
    _SchedulerHandle,
    _vllm_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    BlockIdentityCodec,
    LoadSpec,
    UMBPNamespace,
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


def test_scheduler_async_lookup_defers_then_returns_hit(monkeypatch):
    gate = threading.Event()
    key_calls = 0
    context_builds = 0
    original_keys = BlockIdentityCodec.keys_for_topology
    original_context = UMBPStoreConnectorScheduler._build_lookup_context

    def build_context(*args, **kwargs):
        nonlocal context_builds
        context_builds += 1
        return original_context(*args, **kwargs)

    def counted_keys(*args, **kwargs):
        nonlocal key_calls
        key_calls += 1
        return original_keys(*args, **kwargs)

    monkeypatch.setattr(BlockIdentityCodec, "keys_for_topology", counted_keys)
    monkeypatch.setattr(
        UMBPStoreConnectorScheduler, "_build_lookup_context", build_context
    )

    class _GatedHandle(_SchedulerHandle):
        def lookup(self, keys):
            gate.wait(timeout=5)
            return [True] * len(keys)

    scheduler = UMBPStoreConnectorScheduler(
        _vllm_config(
            {
                "mode": "embedded",
                "lookup_async": True,
                "load_async": False,
            }
        ),
        _kv_cache_config(),
        _GatedHandle([]),
        BlockIdentityCodec(UMBPNamespace("async")),
    )
    request = SimpleNamespace(
        request_id="async",
        num_tokens=32,
        block_hashes=[b"a", b"b"],
    )

    try:
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        for _ in range(3):
            assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        assert key_calls == 1
        gate.set()
        result = (None, False)
        for _ in range(100):
            result = scheduler.get_num_new_matched_tokens(request, 0)
            if result != (None, False):
                break
            time.sleep(0.01)
    finally:
        # Release the gated lookup so close() does not wait for its timeout.
        gate.set()
        scheduler.close()

    # The final prompt token must still execute, leaving one reusable block.
    assert result == (16, False)
    assert key_calls == 1
    assert context_builds == 1


@pytest.mark.parametrize("change", ["local", "length", "hash", "request"])
def test_async_lookup_discards_results_for_changed_request(monkeypatch, change):
    """A completed old query must not be interpreted using a new prefix."""
    scheduler = UMBPStoreConnectorScheduler(
        _vllm_config({"lookup_async": True}),
        _kv_cache_config(),
        _SchedulerHandle([]),
        BlockIdentityCodec(UMBPNamespace("changed-query")),
    )
    queries = []

    def submit(fn, keys):
        future: Future[list[bool]] = Future()
        queries.append((keys, future))
        return future

    monkeypatch.setattr(scheduler._lookup_executor, "submit", submit)
    request = SimpleNamespace(
        request_id="r", num_tokens=49, block_hashes=[b"a", b"b", b"c"]
    )
    try:
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        queries[0][1].set_result([True] * len(queries[0][0]))
        local_tokens = 0
        if change == "local":
            local_tokens = 16
        elif change == "length":
            request.num_tokens = 65
            request.block_hashes.append(b"d")
        elif change == "hash":
            request.block_hashes[-1] = b"different"
        else:
            request = SimpleNamespace(**vars(request))
        assert scheduler.get_num_new_matched_tokens(request, local_tokens) == (
            None,
            False,
        )
        assert len(queries) == 2
        queries[1][1].set_result([False] * len(queries[1][0]))
        assert scheduler.get_num_new_matched_tokens(request, local_tokens) == (0, False)
    finally:
        scheduler.close()


def test_scheduler_reset_clears_pending_lookup_state(monkeypatch):
    scheduler = UMBPStoreConnectorScheduler(
        _vllm_config({"mode": "embedded", "lookup_async": True}),
        _kv_cache_config(),
        _SchedulerHandle([]),
        BlockIdentityCodec(UMBPNamespace("reset")),
    )
    try:
        future: Future[list[bool]] = Future()
        monkeypatch.setattr(scheduler._lookup_executor, "submit", lambda *a: future)
        request = SimpleNamespace(request_id="req", num_tokens=32, block_hashes=[b"a"])
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        scheduler._load_specs["req"] = LoadSpec(0, 16)

        assert scheduler.reset_store()
        assert future.cancelled()
        assert scheduler._pending_lookups == {}
        assert scheduler._load_specs == {}
    finally:
        scheduler.close()


@pytest.mark.parametrize("failure", [TimeoutError("lookup timeout"), [True, False]])
def test_async_lookup_failure_recomputes_and_allows_retry(failure):
    class _Handle(_SchedulerHandle):
        def lookup(self, keys):
            if isinstance(self.hits, Exception):
                raise self.hits
            return self.hits

    handle = _Handle(failure)
    scheduler = UMBPStoreConnectorScheduler(
        _vllm_config({"lookup_async": True, "load_async": False}),
        _kv_cache_config(),
        handle,
        BlockIdentityCodec(UMBPNamespace("lookup-retry")),
    )
    request = SimpleNamespace(
        request_id="retry", num_tokens=32, block_hashes=[b"a", b"b"]
    )
    try:
        for expected in ((0, False), (16, False)):
            deadline = time.monotonic() + 5
            result = scheduler.get_num_new_matched_tokens(request, 0)
            while result == (None, False) and time.monotonic() < deadline:
                time.sleep(0.01)
                result = scheduler.get_num_new_matched_tokens(request, 0)
            assert result == expected
            handle.hits = [True]
    finally:
        scheduler.close()


def _lookahead_scheduler(monkeypatch, **extra):
    """A UMBP scheduler whose lookups are futures the test completes."""
    scheduler = UMBPStoreConnectorScheduler(
        _vllm_config(extra),
        _kv_cache_config(),
        _SchedulerHandle([]),
        BlockIdentityCodec(UMBPNamespace("lookahead")),
    )
    queries: list[tuple[list, Future]] = []

    def submit(fn, keys):
        future: Future[list[bool]] = Future()
        queries.append((keys, future))
        return future

    monkeypatch.setattr(scheduler._lookup_executor, "submit", submit)
    return scheduler, queries


def _request(request_id: str = "r"):
    return SimpleNamespace(
        request_id=request_id, num_tokens=32, block_hashes=[b"a", b"b"]
    )


def _lookahead(scheduler, request, *, may_start_lookup: bool = True):
    return scheduler.lookahead_num_new_matched_tokens(
        request, 0, may_start_lookup=may_start_lookup
    )


def test_lookahead_is_off_by_default(monkeypatch):
    scheduler, queries = _lookahead_scheduler(monkeypatch)
    try:
        assert _lookahead(scheduler, _request()) is None
        assert queries == []
    finally:
        scheduler.close()


@pytest.mark.parametrize("lookup_prefetch_limit", [0, 4])
def test_lookahead_without_may_start_lookup_starts_no_lookup(
    monkeypatch, lookup_prefetch_limit
):
    scheduler, queries = _lookahead_scheduler(
        monkeypatch, lookup_prefetch_limit=lookup_prefetch_limit
    )
    try:
        assert _lookahead(scheduler, _request(), may_start_lookup=False) is None
        assert queries == []
        assert scheduler._pending_lookups == {}
    finally:
        scheduler.close()


def test_lookahead_without_may_start_lookup_reads_finished_lookup(monkeypatch):
    """A lookup started ahead of admission is read once finished by a call
    that may not start one."""
    scheduler, queries = _lookahead_scheduler(monkeypatch, lookup_prefetch_limit=4)
    request = _request()
    try:
        assert _lookahead(scheduler, request) is None
        assert _lookahead(scheduler, request, may_start_lookup=False) is None
        queries[0][1].set_result([True] * len(queries[0][0]))
        assert _lookahead(scheduler, request, may_start_lookup=False) == 16
        assert len(queries) == 1
    finally:
        scheduler.close()


def test_lookahead_without_may_start_lookup_reads_admission_lookup(monkeypatch):
    """With lookups ahead of admission off, a finished lookup admission started
    (lookup_async) is still read, and admission then loads from it."""
    scheduler, queries = _lookahead_scheduler(monkeypatch, lookup_async=True)
    request = _request()
    try:
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        assert _lookahead(scheduler, request, may_start_lookup=False) is None
        queries[0][1].set_result([True] * len(queries[0][0]))
        assert _lookahead(scheduler, request, may_start_lookup=False) == 16
        assert scheduler.get_num_new_matched_tokens(request, 0) == (16, True)
        assert len(queries) == 1
    finally:
        scheduler.close()


@pytest.mark.parametrize("lookup_async", [False, True])
def test_lookahead_lookup_is_read_then_reused_by_admission(monkeypatch, lookup_async):
    """The lookahead starts one lookup, reports its hit without consuming it,
    and admission then uses that lookup instead of starting another."""
    scheduler, queries = _lookahead_scheduler(
        monkeypatch, lookup_prefetch_limit=4, lookup_async=lookup_async
    )
    request = _request()
    try:
        for _ in range(3):
            assert _lookahead(scheduler, request) is None
        assert len(queries) == 1
        queries[0][1].set_result([True] * len(queries[0][0]))
        for _ in range(2):
            assert _lookahead(scheduler, request) == 16

        assert scheduler.get_num_new_matched_tokens(request, 0) == (16, True)
        assert len(queries) == 1
    finally:
        scheduler.close()


def test_lookahead_bounds_lookups_in_flight(monkeypatch):
    scheduler, queries = _lookahead_scheduler(monkeypatch, lookup_prefetch_limit=1)
    first, second = _request("first"), _request("second")
    try:
        assert _lookahead(scheduler, first) is None
        assert _lookahead(scheduler, second) is None
        assert len(queries) == 1
        queries[0][1].set_result([False] * len(queries[0][0]))
        assert _lookahead(scheduler, first) == 0
        assert _lookahead(scheduler, second) is None
        assert len(queries) == 2
    finally:
        scheduler.close()


def test_admission_looks_up_afresh_after_lookahead_ttl(monkeypatch):
    """A lookahead result too old to trust for a load is not loaded from."""
    scheduler, queries = _lookahead_scheduler(
        monkeypatch, lookup_prefetch_limit=4, lookup_prefetch_ttl_s=0.0
    )
    request = _request()
    try:
        assert _lookahead(scheduler, request) is None
        queries[0][1].set_result([True] * len(queries[0][0]))
        time.sleep(0.01)
        # Sync-lookup mode looks up afresh in place; the fake runtime misses.
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
        assert len(queries) == 1
    finally:
        scheduler.close()
