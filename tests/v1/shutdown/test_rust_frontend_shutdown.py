# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rust frontend subprocess cleanup must survive an interrupt during join."""

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest


class _TestListener:
    def __init__(self):
        self.cleaned = False

    def cleanup(self):
        self.cleaned = True


def _wait_for_path(path: Path, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return True
        time.sleep(0.01)
    return path.exists()


@pytest.mark.skip_global_cleanup
@pytest.mark.skipif(os.name == "nt", reason="Requires POSIX process signals")
def test_rust_frontend_shutdown_kills_child_if_join_is_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """SIGINT during join must not bypass force-killing the Rust frontend."""
    from vllm.v1.utils import (
        _shutdown_subprocesses_and_cleanup_listeners,
        _SubprocessWrapper,
    )

    ready_path = tmp_path / "child-ready"
    term_path = tmp_path / "child-received-sigterm"
    child_code = """
import pathlib
import signal
import sys
import time

ready_path = pathlib.Path(sys.argv[1])
term_path = pathlib.Path(sys.argv[2])

def handle_sigterm(*_):
    term_path.write_text("received")

signal.signal(signal.SIGTERM, handle_sigterm)
ready_path.write_text("ready")
while True:
    time.sleep(0.05)
"""
    child = subprocess.Popen(
        [sys.executable, "-c", child_code, str(ready_path), str(term_path)]
    )
    wrapper = _SubprocessWrapper(child, "RustFrontendTest")
    listener = _TestListener()
    join_started = threading.Event()
    interrupt_sent = threading.Event()

    original_join = wrapper.join

    def tracked_join(timeout=None):
        join_started.set()
        original_join(timeout)

    monkeypatch.setattr(wrapper, "join", tracked_join)

    def interrupt_during_join():
        if _wait_for_path(term_path, timeout=10) and join_started.wait(timeout=10):
            # Let Popen.wait enter its blocking wait before delivering SIGINT.
            time.sleep(0.05)
            os.kill(os.getpid(), signal.SIGINT)
            interrupt_sent.set()

    interrupter = threading.Thread(target=interrupt_during_join, daemon=True)
    try:
        assert _wait_for_path(ready_path, timeout=10), "Child did not become ready"
        interrupter.start()

        with pytest.raises(KeyboardInterrupt):
            _shutdown_subprocesses_and_cleanup_listeners(
                [wrapper], [listener], timeout=5
            )

        interrupter.join(timeout=10)
        assert not interrupter.is_alive(), "Interrupt thread did not finish"
        assert interrupt_sent.is_set(), "SIGINT was not delivered during join"
        assert listener.cleaned, "Listener cleanup did not run"
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pytest.fail("Rust frontend subprocess survived an interrupted shutdown")
    finally:
        interrupter.join(timeout=10)
        if child.poll() is None:
            child.kill()
        child.wait(timeout=5)
