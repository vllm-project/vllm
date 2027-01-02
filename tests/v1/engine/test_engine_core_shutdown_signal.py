# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Regression tests for termination signals that arrive while EngineCoreProc is
# still being constructed.
#
# When this fix matters
# ---------------------
# Engine shutdown is driven from the frontend. If a frontend process dies while
# EngineCore is still starting up, the process manager sends SIGTERM to its
# children and force kills whatever is still alive after a short timeout (see
# shutdown in vllm/v1/utils.py). Construction is slow - it spawns the executor
# processes, loads weights, profiles and captures CUDA graphs - so that
# shutdown often lands inside the construction window. Bigger models and more
# ranks widen the window. This is the case PR 52299 (follow up to 43417) has to
# survive: 43417 stops EngineCore from exiting silently, but the request itself
# still has to outlive the construction window.
#
# run_engine_core installs the signal handler before engine_core exists, so in
# that window the handler runs with engine_core == None. Losing the request
# there is permanent, not a delay: shutdown_state stays RUNNING, and
# wakeup_engine returns early while consuming the one-shot SignalCallback. The
# busy loop then starts RUNNING and blocks on input_queue forever, so no later
# signal can wake it. Graceful shutdown is gone for good and the process only
# stops when something force kills it, which skips executor shutdown and GPU
# release. In a log this shows up as the signal being received, followed by a
# force kill of EngineCore after the process manager timeout.
#
# What these tests pin
# --------------------
# A request arriving in the window must be remembered somewhere other than
# engine_core, applied before run_busy_loop starts, and must not consume the
# one-shot wakeup callback, so a later signal can still wake an idle loop.

import queue
import signal as signal_module
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from vllm.config import WatchdogConfig
from vllm.lora.request import LoRARequest
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine import core as core_module
from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState
from vllm.v1.engine.lora_download import LoRADownloader

WAKEUP_ITEM = (EngineCoreRequestType.WAKEUP, None)
CONSTRUCTION_SIGNAL = signal_module.SIGTERM


class _FakeSignal:
    # Minimal stand-in for the signal module. It records the installed handler
    # so the test can fire it by hand, and avoids touching the real process
    # signal disposition. Signals is reused from the real module so the handler
    # can still resolve signal.Signals(signum).name.
    SIGTERM = signal_module.SIGTERM
    SIGINT = signal_module.SIGINT
    SIG_DFL = signal_module.SIG_DFL
    Signals = signal_module.Signals

    def __init__(self):
        self.handlers = {}

    def signal(self, signum, handler):
        self.handlers[signum] = handler

    def fire(self):
        self.handlers[CONSTRUCTION_SIGNAL](CONSTRUCTION_SIGNAL, None)


class _FakeSignalCallback:
    # One-shot stand-in for SignalCallback. The real class runs the callback on
    # a dedicated thread and exits after a single trigger, so every later
    # trigger is a no-op. Running the callback inline keeps the test
    # deterministic instead of depending on thread scheduling.
    instances: list["_FakeSignalCallback"] = []

    def __init__(self, callback):
        self.callback = callback
        self.trigger_count = 0
        self.consumed = False
        self.stopped = False
        _FakeSignalCallback.instances.append(self)

    def trigger(self):
        self.trigger_count += 1
        if self.stopped or self.consumed:
            return
        self.consumed = True
        callback, self.callback = self.callback, None
        callback()

    def stop(self):
        self.stopped = True


class _StubParallelConfig:
    def __init__(self):
        self.data_parallel_size = 1
        self.data_parallel_rank_local = 0
        self.data_parallel_index = 0
        self.data_parallel_rank = 0
        self.numa_bind = False

    def reconfigure_for_independent_dp_rank(self):
        pass


class _StubModelConfig:
    is_moe = False


class _StubVllmConfig:
    def __init__(self):
        self.parallel_config = _StubParallelConfig()
        self.model_config = _StubModelConfig()
        self.logging_config = None
        self.kv_transfer_config = None
        self.shutdown_timeout = 0
        # run_engine_core starts the watchdog from this field. The default
        # config has no dump_dir, so start_watch_dog returns immediately.
        self.watchdog_config = WatchdogConfig()


def _run_engine_core(
    monkeypatch,
    *,
    signal_during_construction=False,
    signal_while_idle=False,
):
    _FakeSignalCallback.instances.clear()
    fake_signal = _FakeSignal()
    trace = {}

    class StubEngineCoreProc:
        def __init__(self, *args, **kwargs):
            self.shutdown_state = EngineShutdownState.RUNNING
            # Same queue type as EngineCore, so the wakeup path under test is
            # the real one.
            self.input_queue = queue.Queue[tuple[EngineCoreRequestType, Any]]()
            self.vllm_config = kwargs.get("vllm_config")
            if signal_during_construction:
                # The termination signal lands mid construction, while the
                # caller still sees engine_core == None.
                fake_signal.fire()
            trace["constructed"] = True

        def run_busy_loop(self):
            # What the real loop sees on its first _handle_shutdown() check.
            trace["loop_entered"] = True
            trace["state_at_loop_entry"] = self.shutdown_state
            if signal_while_idle:
                fake_signal.fire()
            try:
                trace["wakeup"] = self.input_queue.get_nowait()
            except queue.Empty:
                trace["wakeup"] = None

        def shutdown(self):
            pass

        def _send_engine_dead(self):
            pass

        def has_work(self):
            return False

    monkeypatch.setattr(core_module, "signal", fake_signal)
    monkeypatch.setattr(core_module, "SignalCallback", _FakeSignalCallback)
    monkeypatch.setattr(core_module, "EngineCoreProc", StubEngineCoreProc)
    monkeypatch.setattr(core_module, "DPEngineCoreProc", StubEngineCoreProc)
    monkeypatch.setattr(core_module, "configure_logging", lambda *a, **k: None)
    monkeypatch.setattr(
        core_module, "maybe_register_config_serialize_by_value", lambda *a, **k: None
    )
    monkeypatch.setattr(core_module, "set_process_title", lambda *a, **k: None)
    monkeypatch.setattr(core_module, "maybe_init_worker_tracer", lambda *a, **k: None)
    monkeypatch.setattr(core_module, "decorate_logs", lambda *a, **k: None)

    EngineCoreProc.run_engine_core(vllm_config=_StubVllmConfig())
    return trace


def test_signal_during_construction_is_applied_before_loop(monkeypatch):
    trace = _run_engine_core(monkeypatch, signal_during_construction=True)

    assert trace["constructed"] is True
    assert trace["loop_entered"] is True
    # The request arrived while engine_core was None, so it could not be stored
    # there. It must still be applied before run_busy_loop starts, otherwise the
    # loop comes up as RUNNING, the shutdown is silently dropped, and force kill
    # becomes the only way out.
    assert trace["state_at_loop_entry"] == EngineShutdownState.REQUESTED, (
        "a signal received during construction must be applied before the loop "
        f"starts, got {trace['state_at_loop_entry']!r}"
    )


def test_signal_during_construction_keeps_later_wakeup_working(monkeypatch):
    trace = _run_engine_core(
        monkeypatch,
        signal_during_construction=True,
        signal_while_idle=True,
    )

    assert trace["state_at_loop_entry"] == EngineShutdownState.REQUESTED, (
        "the construction time signal must be applied before the loop starts, "
        f"got {trace['state_at_loop_entry']!r}"
    )
    # SignalCallback is one-shot. If the construction time signal consumed it,
    # no wakeup could be delivered afterwards and the idle busy loop would block
    # on input_queue forever instead of shutting down, so the process would sit
    # there holding GPU memory until something force kills it.
    assert trace["wakeup"] == WAKEUP_ITEM, (
        "a signal after construction must still wake the idle loop, "
        f"got {trace['wakeup']!r}"
    )


def test_signal_while_idle_still_wakes_the_loop(monkeypatch):
    trace = _run_engine_core(monkeypatch, signal_while_idle=True)

    assert trace["state_at_loop_entry"] == EngineShutdownState.RUNNING
    assert trace["wakeup"] == WAKEUP_ITEM


def test_no_signal_leaves_the_loop_running(monkeypatch):
    trace = _run_engine_core(monkeypatch)

    assert trace["state_at_loop_entry"] == EngineShutdownState.RUNNING
    assert trace["wakeup"] is None


def test_inputs_wait_for_a_lora_download(monkeypatch):
    """They stay in order, and a shutdown answers a waiting call exactly once."""
    asked, release = threading.Event(), threading.Event()

    def download(self, request, loaded):
        asked.set()
        release.wait(10)
        if request.lora_path == "org/none":
            raise ValueError
        return request

    monkeypatch.setattr(LoRADownloader, "_download", download)
    engine = object.__new__(EngineCoreProc)
    engine.input_queue, engine.output_queue = queue.Queue(), queue.Queue()
    engine.shutdown_state = EngineShutdownState.RUNNING
    downloader = LoRADownloader(engine)
    lora = LoRARequest("adapter", 1, "org/adapter")
    other = LoRARequest("other", 2, "org/other")
    utility, add = EngineCoreRequestType.UTILITY, EngineCoreRequestType.ADD
    abort = EngineCoreRequestType.ABORT

    # The engine answers these with an error, and nothing waits for a download yet.
    for method, args in [
        ("add_lora", []),
        ("add_lora", [5]),
        ("add_lora", [lora, 7]),
        ("remove_lora", [[1]]),
        ("list_loras", []),
    ]:
        assert not downloader.defer(utility, (0, 0, method, args))

    assert downloader.defer(utility, (0, 1, "add_lora", [lora]))
    waiting = SimpleNamespace(lora_request=lora, request_id="waiting")
    assert downloader.defer(add, (waiting, 2))
    assert downloader.defer(utility, (0, 3, "list_loras", []))
    assert not downloader.defer(add, (SimpleNamespace(lora_request=other), 4))
    assert not downloader.defer(EngineCoreRequestType.START_DP_WAVE, (5, 0))
    # The engine gets every abort at once, and again behind a request that waits.
    assert not downloader.defer(abort, ["running"])
    assert not downloader.defer(abort, ["waiting"])
    assert asked.wait(10) and engine.input_queue.empty()
    release.set()
    order = [engine.input_queue.get(timeout=10)[1] for _ in range(4)]
    assert [item[1] for item in order[:3]] == [1, 2, 3]
    assert order[3] == ["waiting"]

    asked.clear()
    release.clear()
    broken = LoRARequest("adapter", 1, "org/none")
    assert downloader.defer(utility, (0, 5, "add_lora", [broken]))
    assert asked.wait(10)
    engine.shutdown_state = EngineShutdownState.SHUTTING_DOWN
    downloader.release()
    assert not downloader.defer(utility, (0, 6, "list_loras", []))
    assert engine.output_queue.get_nowait()[1].utility_output.call_id == 5
    release.set()
    engine.shutdown_state = EngineShutdownState.RUNNING
    assert downloader.defer(utility, (0, 7, "remove_lora", [1]))
    assert engine.input_queue.get(timeout=10)[1][1] == 7
    assert engine.output_queue.empty()


@pytest.mark.parametrize("nnodes, use_ray", [(1, False), (2, False), (1, True)])
def test_a_failed_lora_download_is_not_repeated(monkeypatch, nnodes, use_ray):
    """The worker would stop all requests while it tries the download again."""

    def download(path):
        if path == "org/panic":
            raise BaseException(path)
        return path  # As if the Hub has no such repository

    monkeypatch.setattr("vllm.lora.utils.get_adapter_absolute_path", download)
    engine = object.__new__(EngineCoreProc)
    engine.input_queue, engine.output_queue = queue.Queue(), queue.Queue()
    engine.shutdown_state = EngineShutdownState.RUNNING
    parallel_config = SimpleNamespace(nnodes=nnodes, use_ray=use_ray)
    engine.vllm_config = SimpleNamespace(parallel_config=parallel_config)
    downloader = LoRADownloader(engine)
    calls = [
        (3, call_id, "add_lora", [LoRARequest("adapter", 1, path)])
        for call_id, path in enumerate(["org/none", "org/panic", "/no/folder"])
    ]
    for call in calls:
        assert downloader.defer(EngineCoreRequestType.UTILITY, call)

    if nnodes == 1 and not use_ray:  # Otherwise another host can have the files.
        for call_id, error in enumerate(["No adapter found for org/none", "org/panic"]):
            client, outputs = engine.output_queue.get(timeout=60)
            assert (client, outputs.utility_output.call_id) == (3, call_id)
            assert error in outputs.utility_output.failure_message
        calls = calls[2:]  # The worker reports what is wrong with a local folder.
    for call in calls:
        assert engine.input_queue.get(timeout=60)[1] == call
    assert engine.input_queue.empty() and engine.output_queue.empty()


def test_a_load_after_a_removal_replaces_the_adapter():
    """A request that still runs can have loaded the removed weights again."""
    inplace = []

    def add_lora(request):
        inplace.append(request.load_inplace)
        if request.lora_path == "org/broken":
            raise ValueError
        return True

    engine = object.__new__(EngineCoreProc)
    engine._removed_loras = set()
    engine.model_executor = SimpleNamespace(
        add_lora=add_lora, remove_lora=lambda lora_id: True
    )
    engine.add_lora(LoRARequest("adapter", 1, "org/adapter"))
    engine.remove_lora(1)
    with pytest.raises(ValueError):
        engine.add_lora(LoRARequest("adapter", 1, "org/broken"))
    engine.add_lora(LoRARequest("adapter", 1, "org/adapter"))
    engine.add_lora(LoRARequest("adapter", 1, "org/adapter"))
    assert inplace == [False, True, True, False]
