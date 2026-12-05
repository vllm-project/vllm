# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import faulthandler
import io
import os
import sys
import threading
import time
import traceback
from abc import ABC, abstractmethod
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager, suppress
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

    _ABORT_DIAGNOSTICS_TIMEOUT: float = 10.0

    # Reentrant: handle_failure() may be re-entered from a signal handler.
    lock = threading.RLock()
    handler = None

    def __init__(self, name: str, watchdog_config: WatchdogConfig, logger: Logger):
        self.name = name
        self.timeout = watchdog_config.timeout
        self.check_interval = watchdog_config.check_interval
        self.dump_dir = watchdog_config.dump_dir
        self.abort_on_timeout = watchdog_config.abort_on_timeout
        self.dump_file = os.path.join(
            self.dump_dir, f"VLLM_STACK_DUMP_for_{name}_{os.getpid()}.log"
        )
        self.dump_seq = 1
        self.logger = logger
        self._state_lock = threading.Lock()
        self.last_feed_time = time.monotonic()
        # 0.0 so that the first timeout is always dumped.
        self.last_timeout_log = 0.0
        self.active = True
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.main_thread_id = 0

    def feed(self) -> None:
        with self._state_lock:
            self.last_feed_time = time.monotonic()

    @contextmanager
    def disable(self) -> Generator[None]:
        with self._state_lock:
            assert self.active, "WatchDog.disable() is not re-entrant"
            self.active = False
        try:
            yield
        finally:
            with self._state_lock:
                self.last_feed_time = time.monotonic()
                self.active = True

    def handle_failure(self, reason: str) -> None:
        """Dump all thread stacks and invoke the configured failure handler."""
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
            if not self.dump_dir:
                faulthandler.dump_traceback(all_threads=True)
                sys.stderr.flush()
                return
            dump_seq = self.dump_seq
            self.dump_seq += 1
            os.makedirs(self.dump_dir, exist_ok=True)
            with open(self.dump_file, "a") as f:
                f.write(
                    f"\n>>> Call stack dump #{dump_seq} at "
                    f"{time.ctime()} due to {reason}\n\n"
                )
                frames = sys._current_frames()
                for tid, frame in reversed(list(frames.items())):
                    name = ""
                    if tid == self.main_thread_id:
                        name = "(Main)"
                    f.write(f"--- {name}thread {tid} ---\n")
                    traceback.print_stack(frame, file=f)
                f.write("\n" + "=" * 64 + "\n")
            self.logger.info(
                "[Watchdog]Dumped stack to %s due to %s", self.dump_file, reason
            )
        except Exception as e:
            self.logger.warning(
                "[Watchdog]Failed to dump stack trace to %s: %s",
                self.dump_file if self.dump_dir else "stderr",
                e,
            )

    @classmethod
    def set_handler(cls, handler) -> None:
        with cls.lock:
            cls.handler = handler

    def _check_loop(self) -> None:
        while not self.stop_event.wait(self.check_interval):
            with self._state_lock:
                if not self.active:
                    continue
                now = time.monotonic()
                last_feed_time = self.last_feed_time
                # Dump at most once per stall.
                if not (
                    now - last_feed_time > self.timeout
                    and self.last_timeout_log < last_feed_time
                ):
                    continue
                self.last_timeout_log = now

            abort_timer = None
            if self.abort_on_timeout:
                abort_timer = threading.Timer(
                    self._ABORT_DIAGNOSTICS_TIMEOUT, os._exit, args=(1,)
                )
                abort_timer.daemon = True
                abort_timer.start()
            try:
                self.handle_failure("feed timeout")
            finally:
                if abort_timer is not None:
                    try:
                        self.logger.error(
                            "[Watchdog]%s stalled for %s seconds; terminating pid %d",
                            self.name,
                            self.timeout,
                            os.getpid(),
                        )
                    finally:
                        try:
                            for stream in (sys.stderr, sys.stdout):
                                if stream is not None:
                                    with suppress(OSError, ValueError):
                                        stream.flush()
                        finally:
                            try:
                                os._exit(1)
                            finally:
                                # Only reached if a test mocks os._exit.
                                abort_timer.cancel()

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
    """Start the process-wide watchdog for file dumps or fatal timeouts.

    Returns the WatchDog singleton either way.
    """
    global _watch_dog
    if not watchdog_config.dump_dir and not watchdog_config.abort_on_timeout:
        return _watch_dog

    logger.info(
        "[Watchdog]Start with timeout=%s check_interval=%s dump_dir=%s "
        "abort_on_timeout=%s",
        watchdog_config.timeout,
        watchdog_config.check_interval,
        watchdog_config.dump_dir,
        watchdog_config.abort_on_timeout,
    )
    try:
        faulthandler.enable(all_threads=True)
    except (io.UnsupportedOperation, AttributeError, ValueError, OSError) as e:
        logger.warning("[Watchdog]Failed to enable faulthandler: %s", e)
    _watch_dog = ThreadedWatchDog(name, watchdog_config, logger)
    _watch_dog.start()
    return _watch_dog
