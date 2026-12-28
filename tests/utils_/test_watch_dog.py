# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import threading
import time
from unittest.mock import MagicMock, patch

import pytest
import regex as re

from vllm.config import WatchdogConfig
from vllm.utils import watch_dog as watch_dog_module
from vllm.utils.watch_dog import (
    NoopWatchDog,
    ThreadedWatchDog,
    get_watch_dog,
    start_watch_dog,
)


@pytest.fixture(autouse=True)
def _reset_global_watch_dog():
    original_singleton = watch_dog_module._watch_dog
    original_handlers = list(ThreadedWatchDog.handlers)
    yield
    watch_dog_module._watch_dog = original_singleton
    ThreadedWatchDog.handlers = original_handlers


def _make_watch_dog(dump_dir, **kwargs) -> ThreadedWatchDog:
    config = WatchdogConfig(dump_dir=str(dump_dir), **kwargs)
    return ThreadedWatchDog("engine_0", config, MagicMock())


def _run_check_loop(wd: ThreadedWatchDog, ticks: int) -> int:
    """Run the check loop for `ticks` checks; return the dump count."""
    with (
        patch.object(wd.stop_event, "wait", side_effect=[False] * ticks + [True]),
        patch.object(wd, "handle_failure") as handle_failure,
    ):
        wd._check_loop()
    return handle_failure.call_count


def test_check_loop_dumps_once_per_stall(tmp_path):
    wd = _make_watch_dog(tmp_path)
    # Use a negative timeout so the elapsed-time comparison is true regardless
    # of the monotonic clock resolution.
    wd.timeout = -2
    wd.last_feed_time = time.monotonic() - 1
    assert _run_check_loop(wd, ticks=3) == 1
    # Without a new feed the same stall must not dump again.
    assert _run_check_loop(wd, ticks=3) == 0


def test_check_loop_dumps_again_after_new_feed(tmp_path):
    wd = _make_watch_dog(tmp_path)
    wd.timeout = -2
    wd.last_feed_time = time.monotonic() - 1
    assert _run_check_loop(wd, ticks=3) == 1
    # A feed after the previous dump opens a fresh timeout window.
    wd.feed()
    wd.last_timeout_log = wd.last_feed_time - 1
    assert _run_check_loop(wd, ticks=3) == 1


def test_check_loop_stays_quiet_while_fed(tmp_path):
    wd = _make_watch_dog(tmp_path)
    wd.feed()
    assert _run_check_loop(wd, ticks=3) == 0


def test_disable_suspends_detection_and_restarts_window(tmp_path):
    wd = _make_watch_dog(tmp_path, timeout=60)
    wd.last_feed_time = time.monotonic() - 3600
    with wd.disable():
        assert _run_check_loop(wd, ticks=3) == 0
    assert _run_check_loop(wd, ticks=3) == 0


def test_wait_overrides_timeout_then_restores_configured_value(tmp_path):
    wd = _make_watch_dog(tmp_path, timeout=60)
    with wd.wait(5):
        assert wd.timeout == 5
    assert wd.timeout == 60


def test_wait_starts_fresh_budget_on_entry_and_exit(tmp_path):
    wd = _make_watch_dog(tmp_path, timeout=60)
    # A stale feed must not eat into the budget granted by the context.
    wd.last_feed_time = time.monotonic() - 3600
    with wd.wait(600):
        assert _run_check_loop(wd, ticks=1) == 0
        # Simulate a long body that outlives the configured timeout.
        wd.last_feed_time = time.monotonic() - 3600
    # Exiting restarts the window too, so detection does not fire immediately.
    assert _run_check_loop(wd, ticks=1) == 0


def test_wait_restores_timeout_when_body_raises(tmp_path):
    wd = _make_watch_dog(tmp_path, timeout=60)
    with pytest.raises(RuntimeError, match="boom"), wd.wait(5):
        assert wd.timeout == 5
        raise RuntimeError("boom")
    assert wd.timeout == 60


def test_wait_nested_restores_outer_timeout(tmp_path):
    wd = _make_watch_dog(tmp_path, timeout=60)
    with wd.wait(300):
        assert wd.timeout == 300
        with wd.wait(120):
            assert wd.timeout == 120
        assert wd.timeout == 300
        with pytest.raises(RuntimeError, match="boom"), wd.wait(10):
            assert wd.timeout == 10
            raise RuntimeError("boom")
        assert wd.timeout == 300
    assert wd.timeout == 60


def test_wait_feeds_before_lowering_timeout(tmp_path):
    wd = _make_watch_dog(tmp_path, timeout=60)
    observed: list[tuple[str, int]] = []
    original_feed = wd.feed

    def record_feed() -> None:
        observed.append(("feed", wd.timeout))
        original_feed()

    with patch.object(wd, "feed", side_effect=record_feed), wd.wait(5):
        assert wd.timeout == 5
    assert observed == [("feed", 60), ("feed", 5)]


def test_noop_watch_dog_wait_is_a_noop_context():
    wd = NoopWatchDog()
    with wd.wait(5) as value:
        assert value is None


def test_handle_failure_appends_numbered_dumps(tmp_path):
    wd = _make_watch_dog(tmp_path / "dumps")
    wd.handle_failure("feed timeout")
    wd.handle_failure("SIGTERM")

    with open(wd.dump_file) as f:
        content = f.read()
    assert "dump #1" in content and "due to feed timeout" in content
    assert "dump #2" in content and "due to SIGTERM" in content
    assert test_handle_failure_appends_numbered_dumps.__name__ in content
    # New per-thread header format: "--- {name}thread {tid} ---".
    assert re.search(r"--- thread \d+ ---", content)


@pytest.mark.timeout(10)
def test_handle_failure_is_reentrant(tmp_path):
    # A second SIGTERM can re-enter handle_failure() while a dump holds the lock.
    wd = _make_watch_dog(tmp_path)
    with wd.lock:
        wd.handle_failure("SIGTERM")
    with open(wd.dump_file) as f:
        assert "due to SIGTERM" in f.read()


def test_handle_failure_does_not_raise_on_error(tmp_path):
    logger = MagicMock()
    config = WatchdogConfig(dump_dir=str(tmp_path))
    wd = ThreadedWatchDog("engine_0", config, logger)
    with patch("builtins.open", side_effect=OSError("boom")):
        wd.handle_failure("feed timeout")
    logger.warning.assert_called_once()


def test_start_watch_dog_disabled_leaves_singleton_untouched():
    with patch("faulthandler.enable") as enable:
        assert start_watch_dog("engine_0", WatchdogConfig(), MagicMock()) is None
    assert not isinstance(get_watch_dog(), ThreadedWatchDog)
    enable.assert_not_called()


def test_start_watch_dog_without_dump_dir_starts_threaded():
    # Detection is enabled independently of stack dumping.
    config = WatchdogConfig(enable=True)
    logger = MagicMock()
    with patch("faulthandler.enable") as enable:
        start_watch_dog("engine_0", config, logger)
    wd = get_watch_dog()
    try:
        assert isinstance(wd, ThreadedWatchDog)
        assert wd.dump_dir == ""
        assert not hasattr(wd, "dump_file")
        assert wd.thread is not None and wd.thread.is_alive()
        enable.assert_not_called()
        # The first log call reports the effective config; start() adds a
        # second "Started thread" line.
        assert logger.info.call_args_list[0].args == (
            "[Watchdog]Start with config: %s",
            config,
        )
    finally:
        wd.stop()


def test_start_watch_dog_with_dump_dir_and_dump_on_termination(tmp_path):
    config = WatchdogConfig(
        enable=True, dump_dir=str(tmp_path), dump_on_termination=True
    )
    with patch("faulthandler.enable") as enable:
        start_watch_dog("worker_1", config, MagicMock())
    wd = get_watch_dog()
    try:
        assert isinstance(wd, ThreadedWatchDog)
        enable.assert_called_once_with(all_threads=True)
        assert wd.thread is not None
        assert wd.thread.is_alive() and wd.thread.daemon
        wd.handle_failure("shutdown")
        assert os.path.exists(
            tmp_path / f"VLLM_STACK_DUMP_for_worker_1_{os.getpid()}.log"
        )
    finally:
        wd.stop()


def test_start_watch_dog_without_dump_on_termination_keeps_faulthandler_off(
    tmp_path,
):
    config = WatchdogConfig(enable=True, dump_dir=str(tmp_path))
    with patch("faulthandler.enable") as enable:
        start_watch_dog("worker_1", config, MagicMock())
    wd = get_watch_dog()
    try:
        assert isinstance(wd, ThreadedWatchDog)
        enable.assert_not_called()
    finally:
        wd.stop()


def test_dump_stack_writes_threads_in_reverse_order(tmp_path, monkeypatch):
    wd = _make_watch_dog(tmp_path)
    # Inject a known insertion order so the expected reverse sequence is exact.
    fake_frames = {11: None, 22: None, 33: None}
    monkeypatch.setattr("vllm.utils.watch_dog.sys._current_frames", lambda: fake_frames)

    wd.dump_stack("feed timeout")

    with open(wd.dump_file) as f:
        content = f.read()
    tids = [int(m) for m in re.findall(r"--- ?thread (\d+) ---", content)]
    assert tids == [33, 22, 11]


def test_register_handler_is_classmethod_shared_across_instances(tmp_path):
    calls = []

    def handler(reason):
        calls.append(reason)

    wd_a = _make_watch_dog(tmp_path / "a")
    wd_b = _make_watch_dog(tmp_path / "b")
    # Handlers live on the class, so two independent instances share them.
    wd_a.register_handler(handler)
    assert handler in ThreadedWatchDog.handlers
    assert wd_b.handlers is ThreadedWatchDog.handlers

    wd_a.handle_failure("reason-a")
    wd_b.handle_failure("reason-b")
    assert calls == ["reason-a", "reason-b"]


def test_register_handler_accumulates_multiple_handlers_in_order(tmp_path):
    calls = []
    ThreadedWatchDog.register_handler(lambda reason: calls.append(("a", reason)))
    ThreadedWatchDog.register_handler(lambda reason: calls.append(("b", reason)))
    wd = _make_watch_dog(tmp_path)
    wd.handle_failure("feed timeout")
    assert calls == [("a", "feed timeout"), ("b", "feed timeout")]


def test_handle_failure_invokes_all_registered_handlers(tmp_path):
    first = MagicMock()
    second = MagicMock()
    ThreadedWatchDog.register_handler(first)
    ThreadedWatchDog.register_handler(second)
    wd = _make_watch_dog(tmp_path)
    wd.handle_failure("feed timeout")
    first.assert_called_once_with("feed timeout")
    second.assert_called_once_with("feed timeout")
    assert os.path.exists(wd.dump_file)


def test_handle_failure_isolates_failing_handler(tmp_path):
    calls = []

    def failing_handler(reason):
        raise RuntimeError("boom")

    def next_handler(reason):
        calls.append(reason)

    ThreadedWatchDog.register_handler(failing_handler)
    ThreadedWatchDog.register_handler(next_handler)
    wd = _make_watch_dog(tmp_path)

    # A raising handler must not skip the remaining handlers or propagate.
    wd.handle_failure("feed timeout")

    assert calls == ["feed timeout"]


def test_handle_failure_invokes_plain_function_handler(tmp_path):
    # Regression: a plain `def` (or lambda) registered on the class must not be
    # auto-bound by the function descriptor, which would make `handler(reason)`
    # become `handler(self, reason)` and raise TypeError. See
    # vllm/utils/watch_dog.py::handle_failure.
    calls = []

    def handler(reason):
        calls.append(reason)

    ThreadedWatchDog.register_handler(handler)
    wd = _make_watch_dog(tmp_path)
    wd.handle_failure("feed timeout")
    assert calls == ["feed timeout"]


def test_handle_failure_invokes_lambda_handler(tmp_path):
    # Same descriptor-binding pitfall as
    # test_handle_failure_invokes_plain_function_handler, exercised through
    # a lambda since lambdas are a common real-world handler.
    calls = []
    ThreadedWatchDog.register_handler(lambda reason: calls.append(reason))
    wd = _make_watch_dog(tmp_path)
    wd.handle_failure("feed timeout")
    assert calls == ["feed timeout"]


def test_dump_stack_marks_main_thread(tmp_path, monkeypatch):
    wd = _make_watch_dog(tmp_path)
    wd.main_thread_id = 22
    frames = {11: None, 22: None, 33: None}
    monkeypatch.setattr("vllm.utils.watch_dog.sys._current_frames", lambda: frames)

    wd.dump_stack("feed timeout")

    with open(wd.dump_file) as f:
        content = f.read()
    headers = re.findall(r"--- .*?thread (\d+) ---", content)
    assert headers == ["33", "22", "11"]
    # Only the main-thread header carries the (Main) annotation.
    assert "--- (Main)thread 22 ---" in content
    assert "--- (Main)thread 11 ---" not in content
    assert "--- (Main)thread 33 ---" not in content


@pytest.mark.timeout(60)
def test_dump_stack_finds_main_thread_among_200_threads(tmp_path):
    # Concurrency smoke: with 200 real threads blocked on a barrier, the
    # dump produced on the main thread must (a) include the real main-thread
    # tid, (b) have exactly one "(Main)" header, and (c) carry at least one
    # worker thread in the output.
    import threading as _threading

    num = 200
    barrier = _threading.Barrier(num + 1)

    def worker():
        barrier.wait(timeout=5)
        barrier.wait(timeout=5)

    threads = [
        _threading.Thread(target=worker, name=f"wd_probe_{i}") for i in range(num)
    ]
    for t in threads:
        t.start()

    main_tid = _threading.get_ident()
    wd = _make_watch_dog(tmp_path)
    wd.main_thread_id = main_tid

    try:
        barrier.wait(timeout=5)  # all 200 workers are now blocked
        wd.dump_stack("feed timeout")
        barrier.wait(timeout=5)  # release workers
    finally:
        for t in threads:
            t.join(timeout=5)
            assert not t.is_alive()

    with open(wd.dump_file) as f:
        content = f.read()

    main_headers = re.findall(r"--- \(Main\)thread \d+ ---", content)
    assert len(main_headers) == 1, main_headers

    main_tid_in_dump = f"--- (Main)thread {main_tid} ---" in content
    sample_headers = re.findall(r"--- .*?thread \d+ ---", content)[:20]
    assert main_tid_in_dump, (
        f"main thread {main_tid} missing from dump; headers sampled: {sample_headers}"
    )

    all_tids = set(re.findall(r"--- (?:\(Main\))?thread (\d+) ---", content))
    assert len(all_tids) >= 2, "expected at least the main thread plus a worker"


@pytest.mark.parametrize("enable", [False, True])
@pytest.mark.parametrize("dump_on_termination", [False, True])
@pytest.mark.parametrize("has_dump_dir", [False, True])
def test_start_watch_dog_enable_and_dump_on_termination_matrix(
    tmp_path, enable, dump_on_termination, has_dump_dir
):
    dump_dir = str(tmp_path) if has_dump_dir else ""
    config = WatchdogConfig(
        enable=enable, dump_dir=dump_dir, dump_on_termination=dump_on_termination
    )
    with patch("faulthandler.enable") as faulthandler_enable:
        start_watch_dog("engine_0", config, MagicMock())
    if dump_on_termination:
        faulthandler_enable.assert_called_once_with(all_threads=True)
    else:
        faulthandler_enable.assert_not_called()

    wd = get_watch_dog()
    installed = isinstance(wd, ThreadedWatchDog)
    assert installed == (enable or dump_on_termination)
    wd.handle_failure("SIGTERM")
    dump_file = tmp_path / f"VLLM_STACK_DUMP_for_engine_0_{os.getpid()}.log"
    try:
        if installed:
            assert (wd.thread is not None) == enable
            if enable:
                assert wd.thread.is_alive()
            assert wd.main_thread_id == threading.get_ident()
        assert os.path.exists(dump_file) == (has_dump_dir and installed)
    finally:
        if installed:
            wd.stop()


def test_start_watch_dog_dump_only_invokes_registered_handlers(tmp_path):
    handler = MagicMock()
    ThreadedWatchDog.register_handler(handler)
    config = WatchdogConfig(
        enable=False, dump_dir=str(tmp_path), dump_on_termination=True
    )
    with patch("faulthandler.enable"):
        start_watch_dog("engine_0", config, MagicMock())
    wd = get_watch_dog()
    assert isinstance(wd, ThreadedWatchDog)
    assert wd.thread is None
    wd.handle_failure("SIGTERM")
    handler.assert_called_once_with("SIGTERM")
