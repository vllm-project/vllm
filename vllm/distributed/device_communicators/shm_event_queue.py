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
from vllm.utils.wait_slice import default_slice_bounds

logger = init_logger(__name__)

# Bytes of control per local reader: one reader record per cache line pair.
READER_STRIDE = 128
# A lingering reader's slices per read.
LINGER_COUNT = 8


def parse_read_linger(value: str) -> tuple[int, float] | None:
    """VLLM_SHM_READ_LINGER: 'auto' -> (8, the slice policy's linger slice in
    ms, at most the 1 s that Endpoint.acquire() takes); 'off' -> None.

    A lingering reader caps its first 8 waits of each acquire at the linger
    slice: one kernel timer per slice, so its idle CPU sees a short predicted
    idle and stays shallow. It never spins or polls; new work ends the train at
    once.
    """
    if value == "off":
        return None
    return LINGER_COUNT, min(default_slice_bounds().linger_s, 1.0) * 1000


def read_linger_for(vllm_config) -> tuple[int, float] | None:
    """The step-queue linger for a worker, or None.

    Only the workers of a KV-producing instance (kv_role kv_producer or
    kv_both) linger: by default 8 waits of the slice policy's linger slice
    after each step. That is the prefill side of a disaggregated deployment,
    and also a decode instance configured as kv_both. kv_consumer instances
    and deployments without KV transfer never do, and never read the slice
    policy.
    """
    mode = envs.VLLM_SHM_READ_LINGER  # validated on every instance
    kv = getattr(vllm_config, "kv_transfer_config", None)
    if kv is None or not getattr(kv, "is_kv_producer", False):
        return None
    return parse_read_linger(mode)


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

    @property
    def linger_timeouts(self) -> int:
        """Reader linger slices that ended with no message (evidence and
        tests). The endpoint counts them: the linger runs inside its wait."""
        return self.endpoint.stats()["linger_slices"]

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

    def acquire(
        self, timeout: float | None, linger_count: int = 0, linger_s: float = 0.0
    ) -> int:
        """The next slot's index; TimeoutError when `timeout` seconds pass first.
        A reader's linger caps its first `linger_count` parks at `linger_s` each
        (parse_read_linger)."""
        return self.endpoint.acquire(timeout, linger_count, linger_s)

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
