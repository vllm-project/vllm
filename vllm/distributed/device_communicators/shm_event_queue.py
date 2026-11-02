# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Local queue control; the explicit stock opt-out needs no native extension.

Payload ring, tensor arena, pickle/OOB, overflow and remote transports remain in
shm_broadcast.py.
"""

from __future__ import annotations

from contextlib import suppress
from multiprocessing import shared_memory
from typing import Any

import vllm.envs as envs
from vllm.distributed.device_communicators.shm_utils import (
    attach_shared_memory,
    resolve_shm_wait_backend,
)
from vllm.logger import init_logger

logger = init_logger(__name__)

# Bytes of control per local reader: one reader record per cache line pair.
READER_STRIDE = 128


class EventQueue:
    ABI = 1
    shm: shared_memory.SharedMemory
    endpoint: Any
    creator: bool
    handle: tuple[str, int, int, int]

    @classmethod
    def create(cls, readers: int, capacity: int):
        resolve_shm_wait_backend("futex")
        from vllm._shm_wait import Endpoint
        from vllm.distributed.device_communicators.shm_broadcast import (
            check_shm_free_space,
        )

        control_bytes = 128 + readers * READER_STRIDE
        check_shm_free_space(control_bytes)
        shm = shared_memory.SharedMemory(create=True, size=control_bytes)
        try:
            endpoint = Endpoint(shm.buf, readers, capacity, -1, True, READER_STRIDE)
        except BaseException:
            shm.close()
            shm.unlink()
            raise
        self = cls()
        self.shm, self.endpoint, self.creator = shm, endpoint, True
        self.handle = (shm.name, readers, capacity, cls.ABI)
        return self

    @classmethod
    def attach(cls, handle, rank: int):
        # Follow the writer's resolved backend, never the reader's environment.
        resolve_shm_wait_backend("futex")
        from vllm._shm_wait import Endpoint

        name, readers, capacity, abi = handle
        if abi != cls.ABI:
            raise ValueError("event queue ABI mismatch")
        shm = attach_shared_memory(name)
        try:
            endpoint = Endpoint(shm.buf, readers, capacity, rank, False, READER_STRIDE)
        except BaseException:
            shm.close()
            raise
        self = cls()
        self.shm, self.endpoint, self.creator = shm, endpoint, False
        self.handle = handle
        return self

    def cancel(self):
        self.endpoint.cancel()

    def __del__(self, _suppress=suppress):
        # Bound at definition time: module globals may already be None when
        # this runs during interpreter shutdown.
        if hasattr(self, "endpoint"):
            del self.endpoint
        if hasattr(self, "shm"):
            self.shm.close()
            if self.creator:
                with _suppress(FileNotFoundError):
                    self.shm.unlink()


def requested():
    mode, reason = resolve_shm_wait_backend(envs.VLLM_SHM_WAIT_BACKEND)
    if reason is not None:
        logger.info_once("Using stock MessageQueue wait backend: %s", reason)
    elif mode == "futex":
        logger.info_once("Using futex MessageQueue wait backend.")
    return mode == "futex"
