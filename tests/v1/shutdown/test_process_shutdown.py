# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Interrupting the shutdown grace period must still release child resources."""

import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import nullcontext, suppress
from pathlib import Path

import psutil
import pytest
from filelock import FileLock


def _hold_lock(path, ready, terminating):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, lambda *_: terminating.set())
    with FileLock(path):
        ready.set()
        threading.Event().wait()


@pytest.mark.parametrize("interrupt", [False, True])
def test_shutdown_releases_child_lock(tmp_path: Path, interrupt: bool):
    from vllm.v1.utils import shutdown

    ctx = multiprocessing.get_context("spawn")
    ready, terminating = ctx.Event(), ctx.Event()
    lock_path = str(tmp_path / "model.lock")
    child = ctx.Process(target=_hold_lock, args=(lock_path, ready, terminating))
    child.start()
    interrupter = None
    try:
        assert ready.wait(30), "Child did not acquire its lock"

        def interrupt_cleanup():
            if terminating.wait(10):
                os.kill(os.getpid(), signal.SIGINT)

        if interrupt:
            interrupter = threading.Thread(target=interrupt_cleanup)
            interrupter.start()
        with pytest.raises(KeyboardInterrupt) if interrupt else nullcontext():
            shutdown([child], timeout=5)

        child.join(5)
        assert not child.is_alive(), "Shutdown left a child holding the model lock"
        with FileLock(lock_path, timeout=0):
            pass
    finally:
        if interrupter is not None:
            interrupter.join(15)
        if child.is_alive():
            child.kill()
        child.join(5)
        child.close()


def _wait_until(predicate, timeout=30):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "Timed out waiting for shutdown test state"
        time.sleep(0.05)


def test_repeated_sigint_during_llm_startup(tmp_path: Path):
    """A second interrupt during startup cleanup must not leave EngineCore alive."""
    from vllm.transformers_utils.utils import maybe_model_redirect

    model = maybe_model_redirect("vllm-project/tiny-random-LlamaForCausalLM")
    log_path = tmp_path / "llm.log"
    code = (
        "from vllm import LLM; import sys; "
        "LLM(model=sys.argv[1], enforce_eager=True, max_model_len=128, "
        "max_num_seqs=1, gpu_memory_utilization=0.01)"
    )
    children = []
    with log_path.open("w") as output:
        proc = subprocess.Popen(
            [sys.executable, "-c", code, model],
            stdout=output,
            stderr=subprocess.STDOUT,
            env=os.environ | {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
        )
        try:
            _wait_until(
                lambda: "Initializing a V1 LLM engine" in log_path.read_text(),
                timeout=120,
            )
            children = psutil.Process(proc.pid).children(recursive=True)
            engine = next(p for p in children if "EngineCore" in p.name())
            # Keep initialization blocked so the first interrupt enters the
            # process manager's grace period instead of completing shutdown.
            engine.suspend()
            _wait_until(lambda: engine.status() == psutil.STATUS_STOPPED)
            proc.send_signal(signal.SIGINT)
            _wait_until(
                lambda: "send sigterm to process EngineCore" in log_path.read_text()
            )
            proc.send_signal(signal.SIGINT)
            _, alive = psutil.wait_procs([engine], timeout=10)
            assert not alive, log_path.read_text()
            proc.wait(timeout=10)
        finally:
            with suppress(psutil.NoSuchProcess):
                children.extend(psutil.Process(proc.pid).children(recursive=True))
            for child in children:
                with suppress(psutil.NoSuchProcess):
                    child.kill()
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)
            psutil.wait_procs(children, timeout=10)
