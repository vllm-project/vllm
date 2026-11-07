# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Shared-memory attachment and the futex wait backend's selection rules."""

import subprocess
import sys
from multiprocessing import resource_tracker, shared_memory
from types import SimpleNamespace

import pytest

from vllm.distributed.device_communicators import shm_utils
from vllm.distributed.device_communicators.shm_utils import (
    attach_shared_memory,
    resolve_shm_wait_backend,
)


def test_nonowner_can_close_without_unlinking_owner():
    owner = shared_memory.SharedMemory(create=True, size=1)
    assert owner.buf is not None
    try:
        owner.buf[0] = 41
        register = resource_tracker.register
        attached = attach_shared_memory(owner.name)
        try:
            assert attached.buf is not None
            assert attached.buf[0] == 41
            attached.buf[0] = 42
            assert owner.buf[0] == 42
            assert resource_tracker.register is register
        finally:
            attached.close()
        attach_shared_memory(owner.name).close()
    finally:
        owner.close()
        owner.unlink()
    with pytest.raises(FileNotFoundError):
        attach_shared_memory(owner.name)


def test_independent_process_does_not_unlink_owner():
    owner = shared_memory.SharedMemory(create=True, size=1)
    assert owner.buf is not None
    try:
        owner.buf[0] = 17
        child = (
            "import sys\n"
            "from vllm.distributed.device_communicators.shm_utils import "
            "attach_shared_memory\n"
            "shm = attach_shared_memory(sys.argv[1])\n"
            "assert shm.buf[0] == 17\n"
            "shm.close()\n"
        )
        done = subprocess.run(
            [sys.executable, "-I", "-B", "-c", child, owner.name],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        assert "resource_tracker" not in done.stderr
        attached = attach_shared_memory(owner.name)
        assert attached.buf is not None and attached.buf[0] == 17
        attached.close()
    finally:
        owner.close()
        owner.unlink()


def resolve_on(
    monkeypatch, mode, extension, platform="linux", machine="aarch64", gil=True
):
    """resolve_shm_wait_backend(mode) on the given runtime, where importing the
    extension returns or raises `extension`."""

    def import_module(name):
        if isinstance(extension, BaseException):
            raise extension
        return extension

    monkeypatch.setattr(shm_utils.sys, "platform", platform)
    monkeypatch.setattr(shm_utils.platform, "machine", lambda: machine)
    monkeypatch.setattr(shm_utils.sys, "_is_gil_enabled", lambda: gil, raising=False)
    monkeypatch.setattr(shm_utils.importlib, "import_module", import_module)
    return resolve_shm_wait_backend(mode)


CURRENT = SimpleNamespace(Endpoint=object, Doorbell=object)
OLDER = SimpleNamespace(Endpoint=object)  # built before the doorbell
MISSING = ModuleNotFoundError(name="vllm._shm_wait")
NOT_IMPORTED = AssertionError("the extension must not be imported")
NOT_INSTALLED = "optional vllm._shm_wait extension is not installed"
BUILT_FOR_OLDER = "vllm._shm_wait was built for an older vLLM"
REQUIRES = "futex requires 64-bit Linux x86_64/aarch64 CPython with the GIL enabled"


@pytest.mark.parametrize(
    "mode, extension, expected",
    [
        pytest.param("auto", CURRENT, ("futex", None), id="auto"),
        pytest.param("stock", NOT_IMPORTED, ("stock", None), id="stock"),
        pytest.param("auto", MISSING, ("stock", NOT_INSTALLED), id="auto-missing"),
        pytest.param("futex", MISSING, ModuleNotFoundError, id="futex-missing"),
        pytest.param("auto", OLDER, ("stock", BUILT_FOR_OLDER), id="auto-older"),
        pytest.param("futex", OLDER, ImportError, id="futex-older"),
        pytest.param(
            "auto",
            ModuleNotFoundError(name="transitive_dependency"),
            ModuleNotFoundError,
            id="broken-dependency",
        ),
        pytest.param("auto", ImportError("ABI mismatch"), ImportError, id="broken"),
        pytest.param("auto", OSError("loader failure"), OSError, id="loader-failure"),
    ],
)
def test_supported_runtime_selection(monkeypatch, mode, extension, expected):
    """Only a missing or older optional extension falls back, and only for auto:
    a broken installation is never hidden."""
    if isinstance(expected, type):
        with pytest.raises(expected):
            resolve_on(monkeypatch, mode, extension)
    else:
        assert resolve_on(monkeypatch, mode, extension) == expected


@pytest.mark.parametrize(
    "runtime",
    [{"platform": "darwin"}, {"machine": "s390x"}, {"gil": False}],
    ids=["darwin", "s390x", "free-threaded"],
)
def test_unsupported_runtime_falls_back_only_for_auto(monkeypatch, runtime):
    expected = ("stock", REQUIRES)
    assert resolve_on(monkeypatch, "auto", NOT_IMPORTED, **runtime) == expected
    with pytest.raises(ValueError, match=REQUIRES):
        resolve_on(monkeypatch, "futex", NOT_IMPORTED, **runtime)
