# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""A MessageQueue's futex wait control: the writer and its local readers sleep on
the ring's slots in vllm._shm_wait instead of polling them."""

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


def futex_selected() -> bool:
    """Whether a new writer's queue uses the futex backend (VLLM_SHM_WAIT_BACKEND);
    its readers follow the writer's handle."""
    mode, reason = resolve_shm_wait_backend(envs.VLLM_SHM_WAIT_BACKEND)
    if reason is not None:
        logger.info_once("Using stock MessageQueue wait backend: %s", reason)
    elif mode == "futex":
        logger.info_once("Using futex MessageQueue wait backend.")
        if envs.VLLM_USE_SPINLOOP_EXT:
            logger.warning_once(
                "VLLM_USE_SPINLOOP_EXT applies only to the stock wait backend; set "
                "VLLM_SHM_WAIT_BACKEND=stock to use it."
            )
    return mode == "futex"


class EventQueue:
    """The futex control of one ring: a slot API over a vllm._shm_wait Endpoint.
    `endpoint.stats()` and `endpoint.snapshot()` are diagnostics."""

    def __init__(
        self,
        shm: shared_memory.SharedMemory,
        endpoint: Any,
        creator: bool,
        handle: tuple[str, int, int],
    ):
        self.shm = shm
        self.endpoint = endpoint
        self.creator = creator
        self.handle = handle

    @classmethod
    def create(cls, readers: int, capacity: int) -> "EventQueue":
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
        return cls(shm, endpoint, True, (shm.name, readers, capacity))

    @classmethod
    def attach(cls, handle: tuple[str, int, int], rank: int) -> "EventQueue":
        from vllm._shm_wait import Endpoint

        name, readers, capacity = handle
        shm = attach_shared_memory(name)
        try:
            endpoint = Endpoint(shm.buf, readers, capacity, rank, False, READER_STRIDE)
        except BaseException:
            shm.close()
            raise
        return cls(shm, endpoint, False, handle)

    def acquire(self, timeout: float | None) -> int:
        """The next slot's index; TimeoutError when `timeout` seconds pass first."""
        return self.endpoint.acquire(timeout)

    def release(self, commit: bool) -> None:
        self.endpoint.release(commit)

    def readable(self) -> bool:
        """Whether acquire() returns at once: a slot is ready, or the writer has
        closed and acquire() raises BrokenPipeError."""
        try:
            return self.endpoint.readable()
        except BrokenPipeError:
            return True

    def cancel(self) -> None:
        self.endpoint.cancel()

    def __del__(self, _suppress=suppress):
        # Bound at definition time: module globals may already be None when
        # this runs during interpreter shutdown.
        del self.endpoint
        self.shm.close()
        if self.creator:
            with _suppress(FileNotFoundError):
                self.shm.unlink()
