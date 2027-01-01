# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import queue
import time
from types import SimpleNamespace

import pytest

from vllm.distributed.device_communicators.shm_broadcast import (
    MessageQueue,
    SpinCondition,
)


def test_spin_condition_wait_hooks_run_during_spin_until_readable():
    hook_calls: list[tuple[str, object]] = []
    metadata = [0, 0]

    cond = object.__new__(SpinCondition)
    cond.is_reader = True
    cond.last_read = time.monotonic()
    cond.last_notify_poll = cond.last_read
    cond.busy_loop_s = 10.0

    @contextlib.contextmanager
    def get_metadata(idx):
        yield metadata

    reader = SimpleNamespace(
        _is_remote_reader=False,
        _pending_overflow=False,
        _spin_condition=cond,
        local_reader_rank=0,
        current_idx=0,
        buffer=SimpleNamespace(get_metadata=get_metadata),
    )

    def on_wait(c):
        hook_calls.append(("wait", c))
        if len(hook_calls) >= 2:
            metadata[0] = 1

    def on_read(c):
        hook_calls.append(("read", c))

    SpinCondition.register_wait_hooks(on_wait=on_wait, on_read=on_read)
    try:
        MessageQueue.spin_until_readable(reader, [], time.monotonic() + 5.0)
        assert hook_calls == [("wait", cond), ("wait", cond)]

        # SpinCondition.wait() and record_read() invoke hooks directly too.
        hook_calls.clear()
        cond.wait()
        cond.record_read()
        assert hook_calls == [("wait", cond), ("read", cond)]
    finally:
        SpinCondition.unregister_wait_hooks(on_wait=on_wait, on_read=on_read)


def test_spin_condition_wait_hooks_stop_when_pending_arrives():
    calls = 0
    metadata = [0, 0]
    pending: list[int] = []
    cond = object.__new__(SpinCondition)
    cond.is_reader = True
    # Even if cond would be in idle mode, spin_until_readable must not block
    # in poller.poll() and must notice pending immediately on the next check.
    cond.last_read = 0.0
    cond.busy_loop_s = 0.0
    cond.poller = SimpleNamespace(
        poll=lambda **kwargs: pytest.fail("spin_until_readable must not poll ZMQ")
    )

    @contextlib.contextmanager
    def get_metadata(idx):
        yield metadata

    reader = SimpleNamespace(
        _is_remote_reader=False,
        _pending_overflow=False,
        _spin_condition=cond,
        local_reader_rank=0,
        current_idx=0,
        buffer=SimpleNamespace(get_metadata=get_metadata),
    )

    def on_wait(c):
        nonlocal calls
        calls += 1
        pending.append(1)

    SpinCondition.register_wait_hooks(on_wait=on_wait)
    try:
        MessageQueue.spin_until_readable(reader, pending, time.monotonic() + 5.0)
        assert calls == 1
        assert pending == [1]
    finally:
        SpinCondition.unregister_wait_hooks(on_wait=on_wait)


def test_engine_core_proc_init_and_idle_hooks():
    from vllm.v1.engine.core import EngineCoreProc

    seen: list[tuple[str, object]] = []

    def on_init(proc):
        seen.append(("init", proc))

    def on_idle(proc):
        seen.append(("idle", proc))
        # Enqueue an item so the blocking input_queue.get() unblocks cleanly.
        proc.input_queue.put_nowait(("item",))

    handled: list[tuple[object, ...]] = []
    proc = object.__new__(EngineCoreProc)
    proc._deferred_inputs = []
    proc.input_queue = queue.Queue()
    proc.aborts_queue = queue.Queue()
    proc.process_input_queue_block = True
    proc._reported_idle = False
    proc._notify_idle_state_callbacks = lambda: None
    proc._report_idle = lambda idle: None
    proc.has_work = lambda: bool(handled)
    proc.is_running = lambda: True
    proc._handle_client_request = lambda *args: handled.append(args)

    EngineCoreProc.register_init_hook(on_init)
    EngineCoreProc.register_idle_hook(on_idle)
    try:
        assert on_init in EngineCoreProc._init_hooks
        assert on_idle in EngineCoreProc._idle_hooks
        proc._process_input_queue()
        assert seen == [("idle", proc)]
        assert handled == [("item",)]
    finally:
        EngineCoreProc.unregister_init_hook(on_init)
        EngineCoreProc.unregister_idle_hook(on_idle)
        assert on_init not in EngineCoreProc._init_hooks
        assert on_idle not in EngineCoreProc._idle_hooks
