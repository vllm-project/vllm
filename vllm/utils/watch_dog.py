# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import faulthandler
import os
import sys
import threading
import time
import traceback
from abc import ABC, abstractmethod
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager
from logging import Logger

from vllm.config import WatchdogConfig


class WatchDog(ABC):
    @abstractmethod
    def feed(self) -> None:
        """Mark that the process is making progress."""

    @abstractmethod
    def disable(self) -> AbstractContextManager[None]:
        """Suspend timeout detection, e.g. while blocking on idle input."""

    @abstractmethod
    def handle_failure(self, reason: str) -> None:
        """Record the state of all threads for debugging."""


class NoopWatchDog(WatchDog):
    def feed(self) -> None:
        pass

    @contextmanager
    def disable(self) -> Generator[None]:
        yield

    def handle_failure(self, reason: str) -> None:
        pass


class ThreadedWatchDog(WatchDog):
    """Dumps the stacks of all threads when not fed within the timeout."""

    # Reentrant: handle_failure() may be re-entered from a signal handler.
    lock = threading.RLock()
    handler = None

    def __init__(self, name: str, watchdog_config: WatchdogConfig, logger: Logger):
        self.name = name
        self.timeout = watchdog_config.timeout
        self.check_interval = watchdog_config.check_interval
        self.dump_dir = watchdog_config.dump_dir
        self.dump_file = os.path.join(
            self.dump_dir, f"VLLM_STACK_DUMP_for_{name}_{os.getpid()}.log"
        )
        self.dump_seq = 1
        self.logger = logger
        self.last_feed_time = time.monotonic()
        # 0.0 so that the first timeout is always dumped.
        self.last_timeout_log = 0.0
        self.active = True
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.main_thread_id = 0
        self.worker_rpc: tuple[str, float] | None = None
        self.graph_replay: tuple[bool, int, float] | None = None
        self.async_output_start: float | None = None

    def mark_worker_rpc(self, method: str) -> None:
        self.worker_rpc = (method, time.monotonic())

    def mark_graph_replay(self, *, submitted: bool, num_tokens: int) -> None:
        self.graph_replay = (submitted, num_tokens, time.monotonic())

    @contextmanager
    def watch_async_output(self) -> Generator[None]:
        # This lane can stall while the main thread continues feeding or is idle.
        self.async_output_start = time.monotonic()
        try:
            yield
        finally:
            self.async_output_start = None

    def feed(self) -> None:
        self.last_feed_time = time.monotonic()

    @contextmanager
    def disable(self) -> Generator[None]:
        assert self.active, "WatchDog.disable() is not re-entrant"
        self.active = False
        try:
            yield
        finally:
            self.active = True

    def handle_failure(self, reason: str) -> None:
        """Append a numbered dump of all thread stacks to the dump file."""
        with self.lock:
            self.dump_stack(reason)
            # Read via the class to bypass the function descriptor, so a
            # plain `def handler(reason)` or lambda installed on `cls.handler`
            # is invoked as `handler(reason)`, not `handler(self, reason)`.
            handler = type(self).handler
            if handler is not None:
                handler(reason)

    def dump_stack(self, reason: str) -> None:
        try:
            os.makedirs(self.dump_dir, exist_ok=True)
            with open(self.dump_file, "a") as f:
                f.write(
                    f"\n>>> Call stack dump #{self.dump_seq} at "
                    f"{time.ctime()} due to {reason}\n\n"
                )
                rpc = self.worker_rpc
                replay = self.graph_replay
                async_output_start = self.async_output_start
                now = time.monotonic()
                if rpc is not None:
                    method, started = rpc
                    f.write(f"Last worker RPC: {method}, {now - started:.3f}s ago\n")
                if replay is not None:
                    submitted, num_tokens, updated = replay
                    phase = "submitted on host" if submitted else "submitting on host"
                    f.write(
                        f"Last CUDA graph replay: {phase}, padded_tokens={num_tokens}, "
                        f"{now - updated:.3f}s ago\n"
                    )
                if async_output_start is not None:
                    elapsed = now - async_output_start
                    f.write(f"Async output in progress for {elapsed:.3f}s\n")
                frames = sys._current_frames()
                for tid, frame in reversed(list(frames.items())):
                    name = ""
                    if tid == self.main_thread_id:
                        name = "(Main)"
                    f.write(f"--- {name}thread {tid} ---\n")
                    traceback.print_stack(frame, file=f)
                f.write("\n" + "=" * 64 + "\n")
            self.dump_seq += 1
            self.logger.info(
                "[Watchdog]Dumped stack to %s due to %s", self.dump_file, reason
            )
        except Exception as e:
            self.logger.warning(
                "[Watchdog]Failed to dump stack trace to %s: %s",
                self.dump_file,
                e,
            )

    @classmethod
    def set_handler(cls, handler) -> None:
        with cls.lock:
            cls.handler = handler

    def _check_loop(self) -> None:
        last_reported_output = None
        while not self.stop_event.wait(self.check_interval):
            now = time.monotonic()
            started = self.async_output_start
            if (
                started is not None
                and started != last_reported_output
                and now - started > self.timeout
            ):
                last_reported_output = started
                self.handle_failure("async output timeout")
            # While disabled, treat the watchdog as continuously fed so the
            # timeout window restarts once it is re-enabled.
            if not self.active:
                self.last_feed_time = now
                continue
            # Dump at most once per stall.
            if (
                now - self.last_feed_time > self.timeout
                and self.last_timeout_log < self.last_feed_time
            ):
                self.last_timeout_log = now
                self.handle_failure("feed timeout")

    def start(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.main_thread_id = threading.get_ident()
        self.thread = threading.Thread(target=self._check_loop, daemon=True)
        self.feed()
        self.thread.start()
        self.logger.info(
            "[Watchdog]Started thread for %s (pid=%d)", self.name, os.getpid()
        )

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
            # Keep a still-alive thread so a later start() won't spawn another.
            if not self.thread.is_alive():
                self.thread = None


_watch_dog: WatchDog = NoopWatchDog()


def get_watch_dog() -> WatchDog:
    """Return the process-wide WatchDog singleton."""
    return _watch_dog


def start_watch_dog(
    name: str,
    watchdog_config: WatchdogConfig,
    logger: Logger,
) -> WatchDog:
    """Start the process-wide watchdog if `watchdog_config.dump_dir` is set.

    Returns the WatchDog singleton either way.
    """
    global _watch_dog
    if not watchdog_config.dump_dir:
        return _watch_dog

    logger.info(
        "[Watchdog]Start with timeout=%s check_interval=%s dump_dir=%s",
        watchdog_config.timeout,
        watchdog_config.check_interval,
        watchdog_config.dump_dir,
    )
    faulthandler.enable(all_threads=True)
    _watch_dog = ThreadedWatchDog(name, watchdog_config, logger)
    _watch_dog.start()
    return _watch_dog
