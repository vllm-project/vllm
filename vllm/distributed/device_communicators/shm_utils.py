# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
import platform
import sys
from multiprocessing import shared_memory


def attach_shared_memory(name: str | None) -> shared_memory.SharedMemory:
    """Attach without taking the creator's resource-tracker/unlink ownership."""
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(name=name, track=False)
    # Python 3.11/3.12 have no public non-tracking attachment parameter.
    from unittest.mock import patch

    with patch("multiprocessing.resource_tracker.register", lambda *a, **k: None):
        return shared_memory.SharedMemory(name=name)


def resolve_shm_wait_backend(mode: str) -> tuple[str, str | None]:
    """The backend that VLLM_SHM_WAIT_BACKEND's `mode` selects, and why `auto` fell
    back to stock; never hides a broken native installation."""
    if mode == "stock":
        return "stock", None

    gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
    supported = (
        sys.platform.startswith("linux")
        and platform.machine() in ("x86_64", "aarch64")
        and sys.maxsize > 2**32
        and sys.implementation.name == "cpython"
        and gil_enabled
    )
    if not supported:
        reason = (
            "futex requires 64-bit Linux x86_64/aarch64 CPython with the GIL enabled"
        )
        if mode == "futex":
            raise ValueError(reason)
        return "stock", reason

    try:
        module = importlib.import_module("vllm._shm_wait")
    except ModuleNotFoundError as error:
        if mode != "auto" or error.name != "vllm._shm_wait":
            raise
        return "stock", "optional vllm._shm_wait extension is not installed"
    if not hasattr(module, "Doorbell"):
        # Built before the doorbell and the read linger (an older precompiled
        # wheel, say): its waits do not take this vLLM's arguments.
        reason = "vllm._shm_wait was built for an older vLLM"
        if mode == "futex":
            raise ImportError(reason)
        return "stock", reason
    return "futex", None
