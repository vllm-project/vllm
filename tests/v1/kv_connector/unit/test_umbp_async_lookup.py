# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from tests.v1.kv_connector.umbp_test_utils import (
    _hybrid_kv_cache_config,
    _kv_cache_config,
    _SchedulerHandle,
    _vllm_config,
)
from vllm import SamplingParams
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    BlockIdentityCodec,
    LoadSpec,
    UMBPNamespace,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.preview import LookupPreview
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler import (
    UMBPStoreConnectorScheduler,
)
from vllm.platforms import current_platform
from vllm.v1.request import Request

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


def _preview_request(request_id="preview", length=49):
    return Request(
        request_id=request_id,
        prompt_token_ids=list(range(length)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=lambda request: [
            bytes([index]) for index in range(request.num_tokens // 16)
        ],
    )


@pytest.mark.parametrize("hybrid", [False, True])
def test_preview_is_advisory_and_admission_rechecks_eviction(hybrid):
    class _MutableHandle(_SchedulerHandle):
        present = True

        def lookup(self, keys):
            return [self.present] * len(keys)

    handle = _MutableHandle([])
    scheduler = UMBPStoreConnectorScheduler(
        _vllm_config({"mode": "embedded"}),
        _hybrid_kv_cache_config() if hybrid else _kv_cache_config(),
        handle,
        BlockIdentityCodec(UMBPNamespace("preview")),
    )
    request = _preview_request()
    try:
        deadline = time.monotonic() + 5
        matched = scheduler.preview_num_matched_tokens(request, 0)
        while not matched and time.monotonic() < deadline:
            threading.Event().wait(0.001)
            matched = scheduler.preview_num_matched_tokens(request, 0)
        assert matched > 0
        assert scheduler._load_specs == {}
        assert scheduler._pending_loads == {}

        handle.present = False
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
        assert scheduler._load_specs == {}
    finally:
        scheduler.close()


def test_preview_failure_is_unknown_and_does_not_publish_state():
    class _FailingHandle(_SchedulerHandle):
        def lookup(self, keys):
            raise TimeoutError("preview timeout")

    scheduler = UMBPStoreConnectorScheduler(
        _vllm_config({"mode": "embedded"}),
        _kv_cache_config(),
        _FailingHandle([]),
        BlockIdentityCodec(UMBPNamespace("preview-failure")),
    )
    request = _preview_request()
    try:
        for _ in range(20):
            assert scheduler.preview_num_matched_tokens(request, 0) == 0
            if scheduler._preview is not None and all(
                not isinstance(entry, Future) or entry.done()
                for entry in scheduler._preview._entries.values()
            ):
                break
            threading.Event().wait(0.001)
        assert scheduler._load_specs == {}
        assert scheduler._pending_loads == {}
    finally:
        scheduler.close()


def test_preview_reduces_once_and_caches_the_small_result():
    calls = 0

    def lookup(objects):
        nonlocal calls
        calls += 1
        return [True, False]

    preview = LookupPreview(capacity=1, ttl=30, pending_limit=1)
    try:
        result = preview.get("one", lookup, (("a", "b"),), sum)
        deadline = time.monotonic() + 5
        while result is None and time.monotonic() < deadline:
            threading.Event().wait(0.001)
            result = preview.get("one", lookup, (("a", "b"),), sum)
        assert result == 1
        assert preview.get("one", lookup, (("a", "b"),), sum) == 1
        assert calls == 1
        entry = preview._entries["one"]
        assert not isinstance(entry, Future)
        assert entry[1] == 1
    finally:
        preview.close()


def test_preview_does_not_evict_a_fresh_result_and_thrash():
    calls = []

    def lookup(objects):
        calls.append(objects)
        return [True]

    preview = LookupPreview(capacity=1, ttl=30, pending_limit=1)
    try:
        assert preview.get("one", lookup, (("a",),), sum) is None
        deadline = time.monotonic() + 5
        result = None
        while result is None and time.monotonic() < deadline:
            threading.Event().wait(0.001)
            result = preview.get("one", lookup, (("a",),), sum)
        assert result == 1
        assert preview.get("two", lookup, (("b",),), sum) is None
        assert preview.get("one", lookup, (("a",),), sum) == 1
        assert calls == [(("a",),)]
    finally:
        preview.close()


def test_preview_bounds_materialized_pending_lookups():
    gate = threading.Event()
    started = threading.Event()
    calls = []

    def lookup(objects):
        calls.append(objects)
        started.set()
        gate.wait(timeout=5)
        return [True]

    preview = LookupPreview(capacity=3, ttl=30, pending_limit=1)
    try:
        assert preview.get("one", lookup, (("a",),), sum) is None
        assert started.wait(timeout=5)
        assert preview.get("two", lookup, (("b",),), sum) is None
        assert preview.get("three", lookup, (("c",),), sum) is None
        assert calls == [(("a",),)]
    finally:
        gate.set()
        preview.close()


def test_preview_bounds_completed_unconsumed_replies():
    """A request leaving the queue must not free its unreduced reply's slot."""
    materialized = []

    def objects():
        materialized.append("query")
        return (("a",),)

    preview = LookupPreview(capacity=3, ttl=30, pending_limit=1)
    try:
        assert preview.get("one", lambda keys: [True], objects, sum) is None
        # Wait for completion without consuming/reducing the reply.
        preview._entries["one"].result(timeout=5)
        assert preview.get("two", lambda keys: [True], objects, sum) is None
        assert materialized == ["query"]

        assert preview.get("one", lambda keys: [True], objects, sum) == 1
        assert preview.get("two", lambda keys: [True], objects, sum) is None
        assert materialized == ["query", "query"]
    finally:
        preview.close()
