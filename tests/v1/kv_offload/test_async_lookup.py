# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for AsyncLookupManager."""

import queue
import threading
import weakref
from collections.abc import Iterable

import pytest

from tests.v1.kv_offload.conftest import elapse_hang_timeout
from vllm.v1.kv_offload.async_lookup import AsyncLookupManager, LookupPhase
from vllm.v1.kv_offload.base import OffloadKey, ReqContext, make_offload_key
from vllm.v1.kv_offload.hang_watchdog import HangWatchdog


def _key(i: int) -> OffloadKey:
    return make_offload_key(str(i).encode(), 0)


def _ctx(req_id: str = "r1") -> ReqContext:
    return ReqContext(req_id=req_id)


class _SignalingQueue(queue.SimpleQueue):
    """Sets `ready` once a posted batch is visible to drain_results()."""

    ready: threading.Event

    def put(self, item, block=True, timeout=None):
        super().put(item, block, timeout)
        self.ready.set()


class InMemoryLookupManager(AsyncLookupManager):
    """Test subclass backed by an in-memory set."""

    def __init__(
        self,
        existing_keys: set[OffloadKey] | None = None,
        hang_watchdog: HangWatchdog | None = None,
    ):
        super().__init__(tier_type="test", hang_watchdog=hang_watchdog)
        self._existing = existing_keys or set()
        self._results_ready = threading.Event()
        self._pending_results = _SignalingQueue()
        self._pending_results.ready = self._results_ready
        self.batch_lookup_calls = 0

    def batch_lookup(self, keys: list[OffloadKey]) -> Iterable[bool]:
        self.batch_lookup_calls += 1
        return [k in self._existing for k in keys]

    def wait_for_result(self, key: OffloadKey, ctx: ReqContext) -> bool:
        while (result := self.lookup([key], ctx)[0]) is None:
            assert self._results_ready.wait(timeout=5)
            self._results_ready.clear()
            self.drain_results()
        return result


class TestAsyncLookupManager:
    @pytest.mark.parametrize("fail_after", [0, 1])
    def test_iterator_failure_returns_misses_and_preserves_progress(self, fail_after):
        failing_key = _key(1 + fail_after)

        class FailingIteratorLookupManager(InMemoryLookupManager):
            def batch_lookup(self, keys: list[OffloadKey]) -> Iterable[bool]:
                for key in keys:
                    if key == failing_key:
                        raise OSError("storage lookup failed during iteration")
                    yield True

        mgr = FailingIteratorLookupManager()
        failing_ctx = _ctx("failing")
        healthy_ctx = _ctx("healthy")
        later_ctx = _ctx("later")
        try:
            assert mgr.lookup([_key(1)], failing_ctx)[0] is None
            assert mgr.lookup([_key(2)], failing_ctx)[0] is None
            assert mgr.lookup([_key(3)], healthy_ctx)[0] is None
            mgr.flush()

            assert mgr.lookup([_key(4)], later_ctx)[0] is None
            mgr.flush()
            assert mgr.wait_for_result(_key(4), later_ctx) is True
            assert mgr.lookup([_key(1)], failing_ctx)[0] is False
            assert mgr.lookup([_key(2)], failing_ctx)[0] is False
            assert mgr.lookup([_key(3)], healthy_ctx)[0] is True
        finally:
            mgr.shutdown()

    @pytest.mark.parametrize("num_results", [0, 1, 3])
    def test_wrong_result_count_raises_on_scheduler_thread(
        self, num_results: int, monkeypatch: pytest.MonkeyPatch
    ):
        mgr = InMemoryLookupManager()
        monkeypatch.setattr(
            mgr, "batch_lookup", lambda keys: iter([True] * num_results)
        )
        try:
            assert mgr.lookup([_key(1)], _ctx())[0] is None
            assert mgr.lookup([_key(2)], _ctx())[0] is None
            mgr.flush()
            assert mgr._results_ready.wait(timeout=5)
            with pytest.raises(
                AssertionError, match=f"returned {num_results} results for 2 keys"
            ):
                mgr.lookup([_key(1)], _ctx())
        finally:
            mgr.shutdown()

    def test_new_key_returns_none(self):
        mgr = InMemoryLookupManager()
        assert mgr.lookup([_key(1)], _ctx())[0] is None
        mgr.shutdown()

    def test_batch_resolves_every_key(self):
        mgr = InMemoryLookupManager(existing_keys={_key(1)})
        keys = [_key(1), _key(2)]
        assert mgr.lookup(keys, _ctx()) == [None, None]
        assert mgr.batch_lookup_calls == 0

        mgr.flush()
        assert mgr._results_ready.wait(timeout=5)
        assert mgr.batch_lookup_calls == 1
        mgr._results_ready.clear()

        assert mgr.lookup(keys, _ctx()) == [True, False]
        mgr.shutdown()

    def test_found_key_returns_true(self):
        mgr = InMemoryLookupManager(existing_keys={_key(1)})
        assert mgr.lookup([_key(1)], _ctx())[0] is None
        assert mgr._lookup_state[_key(1)].phase is LookupPhase.PENDING
        mgr.flush()
        assert mgr._lookup_state[_key(1)].phase is LookupPhase.IN_FLIGHT
        mgr._results_ready.wait()
        mgr._results_ready.clear()
        assert mgr.lookup([_key(1)], _ctx())[0] is True
        assert mgr._lookup_state[_key(1)].phase is LookupPhase.RESOLVED
        mgr.shutdown()

    def test_not_found_key_returns_false(self):
        mgr = InMemoryLookupManager(existing_keys=set())
        assert mgr.lookup([_key(1)], _ctx())[0] is None
        mgr.flush()
        mgr._results_ready.wait()
        mgr._results_ready.clear()
        assert mgr.lookup([_key(1)], _ctx())[0] is False
        mgr.shutdown()

    def test_multiple_keys_single_step(self):
        existing = {_key(1), _key(3)}
        mgr = InMemoryLookupManager(existing_keys=existing)
        ctx = _ctx()
        for i in range(1, 5):
            assert mgr.lookup([_key(i)], ctx)[0] is None
        mgr.flush()
        mgr._results_ready.wait()
        mgr._results_ready.clear()
        assert mgr.lookup([_key(1)], ctx)[0] is True
        assert mgr.lookup([_key(2)], ctx)[0] is False
        assert mgr.lookup([_key(3)], ctx)[0] is True
        assert mgr.lookup([_key(4)], ctx)[0] is False
        mgr.shutdown()

    def test_publishes_completed_group_before_next_group_finishes(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """A completed group is drainable while a later group is blocked."""
        key_a = _key(1)
        key_b = _key(2)
        ctx_a = _ctx("req_a")
        ctx_b = _ctx("req_b")
        mgr = InMemoryLookupManager(existing_keys={key_a})
        groups_started = []
        group_b_started = threading.Event()
        release_group_b = threading.Event()
        batch_lookup = mgr.batch_lookup

        def blocking_lookup(keys):
            groups_started.append(keys)
            if key_b in keys:
                group_b_started.set()
                if not release_group_b.wait(timeout=5):
                    raise TimeoutError("Test did not release the blocked group")
            return batch_lookup(keys)

        monkeypatch.setattr(mgr, "batch_lookup", blocking_lookup)
        try:
            assert mgr.lookup([key_a], ctx_a)[0] is None
            assert mgr.lookup([key_b], ctx_b)[0] is None
            mgr.flush()
            assert group_b_started.wait(timeout=5)
            assert groups_started == [[key_a], [key_b]]

            assert mgr.lookup([key_a], ctx_a)[0] is True
            assert mgr.lookup([key_b], ctx_b)[0] is None
            assert mgr._lookup_state[key_b].phase is LookupPhase.IN_FLIGHT
            assert mgr._pending_results.empty()

            release_group_b.set()
            group_b_results = mgr._pending_results.get(timeout=5)
            mgr._pending_results.put(group_b_results)
            mgr.flush()
            assert mgr.lookup([key_b], ctx_b)[0] is False
        finally:
            release_group_b.set()
            mgr.shutdown()

        assert mgr.batch_lookup_calls == 2

    def test_lazy_results_publish_only_after_group_is_consumed(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """A lazy backend result is published only after full consumption."""
        key_a = _key(1)
        key_b = _key(2)
        ctx = _ctx()
        mgr = InMemoryLookupManager(existing_keys={key_a})
        iterator_started = threading.Event()
        release_iterator = threading.Event()

        def lazy_lookup(keys):
            def results():
                iterator_started.set()
                yield keys[0] in mgr._existing
                if not release_iterator.wait(timeout=5):
                    raise TimeoutError("Test did not release the lazy result")
                yield keys[1] in mgr._existing

            return results()

        monkeypatch.setattr(mgr, "batch_lookup", lazy_lookup)
        try:
            assert mgr.lookup([key_a], ctx)[0] is None
            assert mgr.lookup([key_b], ctx)[0] is None
            mgr.flush()
            assert iterator_started.wait(timeout=5)
            assert mgr._pending_results.empty()

            release_iterator.set()
            group_results = mgr._pending_results.get(timeout=5)
            assert group_results == (
                [
                    (key_a, mgr._lookup_state[key_a].generation),
                    (key_b, mgr._lookup_state[key_b].generation),
                ],
                [True, False],
            )
            mgr._pending_results.put(group_results)
            mgr.drain_results()
            assert mgr.lookup([key_a], ctx)[0] is True
            assert mgr.lookup([key_b], ctx)[0] is False
        finally:
            release_iterator.set()
            mgr.shutdown()

    def test_cleanup_removes_entries(self):
        mgr = InMemoryLookupManager(existing_keys={_key(1)})
        ctx = _ctx("req_a")
        mgr.lookup([_key(1)], ctx)[0]
        mgr.flush()
        mgr._results_ready.wait()
        mgr._results_ready.clear()
        assert mgr.lookup([_key(1)], ctx)[0] is True
        mgr.cleanup("req_a")
        assert _key(1) not in mgr._lookup_state
        mgr.shutdown()

    def test_pending_lookup_does_not_retain_request_context(self):
        class TrackedContext(ReqContext):
            __slots__ = ("__weakref__",)

        mgr = InMemoryLookupManager()
        try:
            ctx = TrackedContext(req_id="r1")
            ref = weakref.ref(ctx)
            assert mgr.lookup([_key(1)], ctx) == [None]
            del ctx
            assert ref() is None
        finally:
            mgr.shutdown()

    def test_idle_worker_releases_completed_key(self):
        released = threading.Event()

        class TrackedKey(bytes):
            def __del__(self):
                released.set()

        mgr = InMemoryLookupManager()
        try:
            ctx = _ctx()
            key = OffloadKey(TrackedKey(_key(1)))
            assert mgr.lookup([key], ctx) == [None]
            del key
            mgr.flush()
            assert mgr._results_ready.wait(timeout=5)
            mgr.drain_results()
            mgr.cleanup(ctx.req_id)

            # No further batch or shutdown should be needed to release the key.
            assert released.wait(timeout=5)
        finally:
            mgr.shutdown()

    def test_cleanup_preserves_shared_entries(self):
        mgr = InMemoryLookupManager(existing_keys={_key(1)})
        ctx_a = _ctx("req_a")
        ctx_b = _ctx("req_b")
        mgr.lookup([_key(1)], ctx_a)[0]
        mgr.lookup([_key(1)], ctx_b)[0]
        mgr.flush()
        mgr._results_ready.wait()
        mgr._results_ready.clear()
        # Drain so result is applied
        mgr.lookup([_key(1)], ctx_a)[0]
        mgr.cleanup("req_a")
        # Key still present because req_b still references it
        assert _key(1) in mgr._lookup_state
        mgr.cleanup("req_b")
        assert _key(1) not in mgr._lookup_state
        mgr.shutdown()

    @pytest.mark.parametrize("reset, expected_hit", [(False, True), (True, False)])
    def test_in_flight_probe_reuse_after_cleanup(self, reset: bool, expected_hit: bool):
        """A replacement request shares an orphaned probe only until reset."""
        key = _key(1)
        existing = {key}
        ctx_b = _ctx("req_b")
        probe_started = threading.Event()
        release_probe = threading.Event()
        probed_groups: list[list[OffloadKey]] = []

        class PausedLookup(InMemoryLookupManager):
            def batch_lookup(self, keys: list[OffloadKey]) -> list[bool]:
                probed_groups.append(keys)
                hits = list(super().batch_lookup(keys))
                probe_started.set()
                if not release_probe.wait(timeout=5):
                    raise TimeoutError("Test did not release the backend probe")
                return hits

        mgr = PausedLookup(existing)
        try:
            assert mgr.lookup([key], _ctx("req_a"))[0] is None
            # Same batch as the paused probe, so reset must skip it.
            assert mgr.lookup([_key(3)], _ctx("req_c"))[0] is None
            mgr.flush()
            assert probe_started.wait(timeout=5)
            assert mgr._lookup_state[key].phase is LookupPhase.IN_FLIGHT
            mgr.cleanup("req_a")
            existing.clear()
            if reset:
                # Reset must drop this queued batch before the worker probes it.
                assert mgr.lookup([_key(2)], ctx_b)[0] is None
                mgr.flush()
                mgr.reset()
            assert mgr.lookup([key], ctx_b)[0] is None
            mgr.flush()
            assert mgr._lookup_state[key].phase is LookupPhase.IN_FLIGHT

            # Release the old result only after the replacement has been flushed.
            release_probe.set()
            assert mgr.wait_for_result(key, ctx_b) is expected_hit
            if not reset:
                assert mgr.wait_for_result(_key(3), _ctx("req_c")) is False
        finally:
            release_probe.set()
            mgr.shutdown()

        assert probed_groups == [[key], [key if reset else _key(3)]]

    def test_unclaimed_probe_reclaimed_without_lookup(self):
        """Flush releases a completed orphan without another lookup."""
        key = _key(1)
        mgr = InMemoryLookupManager(existing_keys={key})
        try:
            mgr.lookup([key], _ctx("req_a"))[0]
            mgr.flush()
            mgr.cleanup("req_a")
            assert key in mgr._lookup_state
            assert not mgr._req_keys

            assert mgr._results_ready.wait(timeout=5)
            mgr.flush()
            assert key not in mgr._lookup_state
            assert mgr._pending_results.empty()
        finally:
            mgr.shutdown()

    def test_stale_result_ignored_after_cleanup_and_key_reuse(self):
        key = _key(1)
        mgr = InMemoryLookupManager()
        ctx_a = _ctx("req_a")
        ctx_b = _ctx("req_b")
        assert mgr.lookup([key], ctx_a)[0] is None
        stale_generation = mgr._lookup_state[key].generation
        mgr.cleanup("req_a")

        assert mgr.lookup([key], ctx_b)[0] is None
        generation = mgr._lookup_state[key].generation
        assert generation != stale_generation

        mgr.flush()
        mgr._results_ready.wait()
        mgr._results_ready.clear()
        current_result = mgr._pending_results.get(timeout=5)
        mgr._pending_results.put(([(key, stale_generation)], [True]))
        mgr._pending_results.put(current_result)
        mgr.drain_results()
        assert mgr.lookup([key], ctx_b)[0] is False
        mgr.shutdown()

    def test_flush_no_queue_post_when_empty(self):
        mgr = InMemoryLookupManager()
        mgr.flush()
        assert mgr._lookup_queue.empty()
        mgr.shutdown()

    def test_flush_skips_lookup_cleaned_up_before_submit(self):
        mgr = InMemoryLookupManager()
        try:
            mgr.lookup([_key(1)], _ctx("req_a"))
            mgr.cleanup("req_a")
            mgr.flush()

            # Wait for the FIFO worker to get past the first flush.
            key, ctx = _key(2), _ctx("req_b")
            mgr.lookup([key], ctx)
            mgr.flush()
            assert mgr.wait_for_result(key, ctx) is False
            assert mgr.batch_lookup_calls == 1
        finally:
            mgr.shutdown()

    def test_repeated_lookup_same_key_no_duplicate_batch(self):
        mgr = InMemoryLookupManager(existing_keys={_key(1)})
        ctx = _ctx()
        mgr.lookup([_key(1)], ctx)[0]
        mgr.lookup([_key(1)], ctx)[0]
        assert len(mgr._lookup_batch) == 1
        mgr.shutdown()

    def test_cleanup_unknown_req_id_is_noop(self):
        mgr = InMemoryLookupManager(existing_keys={_key(1)})
        ctx = _ctx("req_a")
        mgr.lookup([_key(1)], ctx)[0]
        mgr.flush()
        mgr._results_ready.wait()
        mgr._results_ready.clear()
        mgr.lookup([_key(1)], ctx)[0]
        mgr.cleanup("nonexistent")
        assert _key(1) in mgr._lookup_state
        mgr.shutdown()

    def test_multiple_flushes_across_steps(self):
        existing = {_key(1), _key(2), _key(3)}
        mgr = InMemoryLookupManager(existing_keys=existing)
        ctx = _ctx()

        # Step 1: lookup key 1, flush
        mgr.lookup([_key(1)], ctx)[0]
        mgr.flush()
        mgr._results_ready.wait()
        mgr._results_ready.clear()

        # Step 2: lookup keys 2 and 3, flush
        mgr.lookup([_key(2)], ctx)[0]
        mgr.lookup([_key(3)], ctx)[0]
        mgr.flush()
        mgr._results_ready.wait()
        mgr._results_ready.clear()

        # All results should be available
        assert mgr.lookup([_key(1)], ctx)[0] is True
        assert mgr.lookup([_key(2)], ctx)[0] is True
        assert mgr.lookup([_key(3)], ctx)[0] is True
        mgr.shutdown()

    def test_shutdown_unblocks_worker(self):
        mgr = InMemoryLookupManager()
        mgr.shutdown()
        assert not mgr._thread.is_alive()

    def test_shutdown_skips_pending_groups(self):
        started = threading.Event()
        released = threading.Event()

        class PausedLookup(InMemoryLookupManager):
            def batch_lookup(self, keys):
                if not self.batch_lookup_calls:
                    started.set()
                    released.wait(timeout=5)
                return super().batch_lookup(keys)

            def reset(self):
                super().reset()
                released.set()

        mgr = PausedLookup()
        try:
            mgr.lookup([_key(1)], _ctx("active"))
            mgr.lookup([_key(2)], _ctx("same_step"))
            mgr.flush()
            assert started.wait(timeout=5)
            mgr.lookup([_key(3)], _ctx("next_step"))
            mgr.flush()
        finally:
            mgr.shutdown()

        assert mgr.batch_lookup_calls == 1
        assert mgr._pending_results.empty()

    def test_mark_miss_flips_cached_verdict_without_reprobing(self):
        """Failed-load livelock regression (#49176). After a failed load the
        tier calls mark_miss(), flipping the cached True to False; every
        subsequent lookup then returns False (MISS) directly, WITHOUT enqueuing
        a fresh batch_lookup — that is what makes the request unable to loop.
        The entry is retained (as False) not dropped, so cleanup()'s reverse
        index stays consistent; an unknown key is a no-op."""
        mgr = InMemoryLookupManager(existing_keys={_key(1), _key(2)})
        ctx = _ctx("reqA")
        assert mgr.lookup([_key(1)], ctx)[0] is None
        mgr.lookup([_key(2)], ctx)[0]
        mgr.flush()
        mgr._results_ready.wait()
        mgr._results_ready.clear()
        assert mgr.lookup([_key(1)], ctx)[0] is True

        # An unknown key must not raise or plant an entry.
        mgr.mark_miss([_key(99)])
        assert _key(99) not in mgr._lookup_state

        # The block is still "present" per the backing set, so a re-probe would
        # wrongly return True again — the verdict must be served from cache as
        # False, with no re-probe enqueued, and stay False across steps.
        mgr.mark_miss([_key(1)])
        assert mgr.lookup([_key(1)], ctx)[0] is False
        assert mgr._lookup_batch == []  # no fresh probe enqueued
        mgr.flush()
        assert mgr._lookup_queue.empty()  # nothing posted to the worker
        assert mgr.lookup([_key(1)], ctx)[0] is False

        # Entry retained (now False) with reverse index intact, so cleanup()
        # (which direct-indexes _lookup_state per reverse-index key) tears down
        # both structures without raising.
        assert mgr._lookup_state[_key(1)].result is False
        assert _key(1) in mgr._req_keys["reqA"]
        mgr.cleanup("reqA")
        assert _key(1) not in mgr._lookup_state
        assert _key(2) not in mgr._lookup_state
        assert "reqA" not in mgr._req_keys
        mgr.shutdown()

    @pytest.mark.parametrize("flushed", [True, False], ids=["in_flight", "pending"])
    def test_mark_miss_skips_newer_unresolved_probe(self, flushed: bool):
        """A failed load reported for an older generation of a key must not
        touch a newer probe of that key. Sequence: request A resolves K and
        promotes it, A finishes (cleanup deletes the RESOLVED entry), request B
        re-probes K, then A's load fails and the tier calls mark_miss([K]).
        Forcing B's PENDING / IN_FLIGHT entry to RESOLVED made flush() or
        drain_results() assert on the scheduler thread."""
        mgr = InMemoryLookupManager(existing_keys={_key(1)})
        try:
            assert mgr.lookup([_key(1)], _ctx("A"))[0] is None
            mgr.flush()
            mgr._results_ready.wait()
            mgr._results_ready.clear()
            assert mgr.lookup([_key(1)], _ctx("A"))[0] is True
            mgr.cleanup("A")
            assert _key(1) not in mgr._lookup_state

            assert mgr.lookup([_key(1)], _ctx("B"))[0] is None
            if flushed:
                mgr.flush()
                mgr._results_ready.wait()
                mgr._results_ready.clear()
            expected = LookupPhase.IN_FLIGHT if flushed else LookupPhase.PENDING
            assert mgr._lookup_state[_key(1)].phase is expected

            mgr.mark_miss([_key(1)])
            if not flushed:
                mgr.flush()
                mgr._results_ready.wait()
                mgr._results_ready.clear()
            # B's own probe result is delivered.
            assert mgr.lookup([_key(1)], _ctx("B"))[0] is True
        finally:
            mgr.shutdown()

    def test_enqueue_once_invariant_enforced(self):
        """A key is enqueued for probing exactly once, so drain_results() may
        receive at most one result per key. Normal operation resolves a key a
        single time; a second result for an already-decided key trips the assert
        that guards the invariant (a silent overwrite could flip a corrected
        miss back to True and reopen the failed-load livelock)."""
        mgr = InMemoryLookupManager(existing_keys={_key(1)})
        ctx = _ctx("reqA")

        # (a) Normal operation: the key is enqueued once and resolved once, with
        # no second result left pending.
        assert mgr.lookup([_key(1)], ctx)[0] is None
        mgr.flush()
        mgr._results_ready.wait()
        mgr._results_ready.clear()
        assert mgr.lookup([_key(1)], ctx)[0] is True  # decided exactly once
        assert mgr._pending_results.empty()

        # (b) A stray/duplicate result for the now-decided key violates the
        # enqueue-once invariant and must trip the assert.
        generation = mgr._lookup_state[_key(1)].generation
        mgr._pending_results.put(([(_key(1), generation)], [True]))
        with pytest.raises(AssertionError):
            mgr.drain_results()
        mgr.shutdown()

    def test_store_drops_orphaned_in_flight_state(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """A store must not retain an in-flight state after its request ended."""
        key = _key(1)
        mgr = InMemoryLookupManager()
        probe_started = threading.Event()
        release_probe = threading.Event()
        batch_lookup = mgr.batch_lookup

        def blocking_lookup(keys):
            results = list(batch_lookup(keys))
            probe_started.set()
            if not release_probe.wait(timeout=5):
                raise TimeoutError("Test did not release the backend probe")
            return results

        monkeypatch.setattr(mgr, "batch_lookup", blocking_lookup)
        try:
            assert mgr.lookup([key], _ctx("req_a"))[0] is None
            mgr.flush()
            assert probe_started.wait(timeout=5)
            mgr.cleanup("req_a")
            assert key in mgr._lookup_state
            assert not mgr._lookup_state[key].request_ids

            mgr._existing.add(key)
            mgr.mark_present([key])
            assert key not in mgr._lookup_state
            release_probe.set()
        finally:
            release_probe.set()
            mgr.shutdown()

        assert key not in mgr._lookup_state

    def test_mark_present_handles_mixed_phases(self, monkeypatch: pytest.MonkeyPatch):
        """One call updates pending, in-flight and resolved keys independently."""
        pending_key, in_flight_key, resolved_key, unknown_key = (
            _key(1),
            _key(2),
            _key(3),
            _key(99),
        )
        mgr = InMemoryLookupManager()
        probe_started = threading.Event()
        release_probe = threading.Event()
        batch_lookup = mgr.batch_lookup
        calls = 0

        def blocking_lookup(keys):
            nonlocal calls
            calls += 1
            results = list(batch_lookup(keys))
            if calls == 2:
                probe_started.set()
                if not release_probe.wait(timeout=5):
                    raise TimeoutError("Test did not release the backend probe")
            return results

        monkeypatch.setattr(mgr, "batch_lookup", blocking_lookup)
        try:
            # Resolved: a probe delivered a miss.
            assert mgr.lookup([resolved_key], _ctx("req_c"))[0] is None
            mgr.flush()
            assert mgr._results_ready.wait(timeout=5)
            mgr._results_ready.clear()
            assert mgr.lookup([resolved_key], _ctx("req_c"))[0] is False

            # In flight: the worker is still inside this probe.
            assert mgr.lookup([in_flight_key], _ctx("req_b"))[0] is None
            mgr.flush()
            assert probe_started.wait(timeout=5)

            # Pending: accumulated this step, not flushed yet.
            assert mgr.lookup([pending_key], _ctx("req_a"))[0] is None

            mgr.mark_present([pending_key, in_flight_key, resolved_key, unknown_key])

            for key in (pending_key, in_flight_key, resolved_key):
                state = mgr._lookup_state[key]
                assert state.result is True
                assert state.phase is LookupPhase.RESOLVED
            assert unknown_key not in mgr._lookup_state

            # A stale pending entry is skipped when its batch is flushed.
            mgr.flush()

            assert mgr.lookup([pending_key], _ctx("req_a"))[0] is True
            assert mgr.lookup([in_flight_key], _ctx("req_b"))[0] is True
            assert mgr.lookup([resolved_key], _ctx("req_c"))[0] is True
            assert mgr.lookup([unknown_key], _ctx("req_d"))[0] is None

            release_probe.set()
        finally:
            release_probe.set()
            mgr.shutdown()

        # Only the two flushed probes ran: the pending batch was dropped, the
        # in-flight result was ignored, and unknown_key was never probed.
        assert calls == 2


_HANG_TIMEOUT_S = 0.25


class _BlockingProbe:
    """Blocks the worker inside batch_lookup until released, like a probe on
    a hung mount."""

    def __init__(self, mgr: InMemoryLookupManager, monkeypatch: pytest.MonkeyPatch):
        self.started = threading.Event()
        self.release = threading.Event()
        self._batch_lookup = mgr.batch_lookup
        monkeypatch.setattr(mgr, "batch_lookup", self)

    def __call__(self, keys):
        self.started.set()
        if not self.release.wait(timeout=10):
            raise TimeoutError("Test did not release the blocked probe")
        return self._batch_lookup(keys)


class TestHungStorage:
    def test_stalled_storage_misses_in_flight_and_new_lookups(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        blocked_key, new_key = _key(1), _key(2)
        watchdog = HangWatchdog("test storage", _HANG_TIMEOUT_S)
        mgr = InMemoryLookupManager({blocked_key, new_key}, watchdog)
        probe = _BlockingProbe(mgr, monkeypatch)
        try:
            assert mgr.lookup([blocked_key], _ctx("a")) == [None]
            mgr.flush()
            assert probe.started.wait(timeout=5)
            # Within the timeout the request keeps retrying.
            mgr.flush()
            assert mgr.lookup([blocked_key], _ctx("a")) == [None]

            elapse_hang_timeout(monkeypatch, _HANG_TIMEOUT_S)
            mgr.flush()
            assert watchdog.stalled
            # The retry of the in-flight key and a key never seen both miss,
            # and nothing more is queued behind the blocked probe.
            assert mgr.lookup([blocked_key], _ctx("a")) == [False]
            assert mgr.lookup([new_key], _ctx("b")) == [False]
            mgr.flush()
            assert mgr._lookup_queue.empty()

            # The storage coming back does not put the tier back in service,
            # and the probe's late result is drained without tripping the
            # one-result-per-generation assert.
            probe.release.set()
            assert mgr._results_ready.wait(timeout=5)
            mgr.flush()
            assert mgr.lookup([blocked_key], _ctx("a")) == [False]
        finally:
            probe.release.set()
            mgr.shutdown()

        assert mgr.batch_lookup_calls == 1

    def test_stall_seen_by_another_component_misses_lookups(self):
        key = _key(1)
        watchdog = HangWatchdog("test storage", _HANG_TIMEOUT_S)
        mgr = InMemoryLookupManager({key}, watchdog)
        try:
            watchdog.mark_stalled("test")
            assert mgr.lookup([key], _ctx()) == [False]
            mgr.flush()
        finally:
            mgr.shutdown()

        assert mgr.batch_lookup_calls == 0

    def test_lookups_that_keep_completing_do_not_stall(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        key, later_key = _key(1), _key(2)
        watchdog = HangWatchdog("test storage", _HANG_TIMEOUT_S)
        mgr = InMemoryLookupManager({key, later_key}, watchdog)
        try:
            assert mgr.lookup([key], _ctx()) == [None]
            mgr.flush()
            assert mgr._results_ready.wait(timeout=5)
            mgr._results_ready.clear()
            assert mgr.lookup([key], _ctx()) == [True]

            # An idle stretch longer than the timeout is not a stall.
            elapse_hang_timeout(monkeypatch, _HANG_TIMEOUT_S)
            mgr.flush()
            assert mgr.lookup([later_key], _ctx()) == [None]
            mgr.flush()
            assert mgr._results_ready.wait(timeout=5)
            assert mgr.lookup([later_key], _ctx()) == [True]
            assert not watchdog.stalled
        finally:
            mgr.shutdown()

    def test_reset_does_not_leave_discarded_probes_outstanding(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Probes discarded by reset() never post a result. Counting them as
        outstanding would take healthy storage out of service."""
        watchdog = HangWatchdog("test storage", _HANG_TIMEOUT_S)
        mgr = InMemoryLookupManager({_key(1), _key(2)}, watchdog)
        probe = _BlockingProbe(mgr, monkeypatch)
        try:
            assert mgr.lookup([_key(1)], _ctx("a")) == [None]
            mgr.flush()
            assert probe.started.wait(timeout=5)
            # Queued behind the running probe, then discarded.
            assert mgr.lookup([_key(2)], _ctx("b")) == [None]
            mgr.flush()
            mgr.reset()

            probe.release.set()
            assert mgr._results_ready.wait(timeout=5)
            mgr.flush()
            elapse_hang_timeout(monkeypatch, _HANG_TIMEOUT_S)
            mgr.flush()
            assert not watchdog.stalled
        finally:
            probe.release.set()
            mgr.shutdown()

    def test_shutdown_leaves_blocked_worker_behind(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        key = _key(1)
        watchdog = HangWatchdog("test storage", _HANG_TIMEOUT_S)
        mgr = InMemoryLookupManager({key}, watchdog)
        probe = _BlockingProbe(mgr, monkeypatch)
        try:
            assert mgr.lookup([key], _ctx()) == [None]
            mgr.flush()
            assert probe.started.wait(timeout=5)

            # Returns although the worker cannot be joined.
            mgr.shutdown()
            assert mgr._thread.is_alive()
            assert watchdog.stalled
            assert mgr.lookup([key], _ctx()) == [False]
        finally:
            probe.release.set()
            mgr._thread.join(timeout=5)
