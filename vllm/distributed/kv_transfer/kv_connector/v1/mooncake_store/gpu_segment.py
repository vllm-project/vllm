# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Spare GPU memory as Mooncake Store segments (opt-in, `K31P_GPUSEG_GIB`)."""

import time
from collections.abc import Callable
from typing import Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

GiB = 1 << 30
_ALIGN = 2 << 20


class GpuSegment:
    """GPU memory one worker lends to the store pool.

    `mount` runs once the engine is ready, so the KV cache, warmup and CUDA graph
    capture have taken their memory. It only changes where store objects live.
    """

    def __init__(self) -> None:
        self.buffer: torch.Tensor | None = None
        self.segment_ids: list[str] = []

    def mount(self, store: Any, protocol: str) -> None:
        gib = envs.K31P_GPUSEG_GIB
        if gib in ("", "0", "off", "none") or self.buffer is not None:
            return
        mount_buffer = buffer_mount(store)
        if mount_buffer is None:
            logger.warning(
                "K31P_GPUSEG_GIB=%s: this Mooncake cannot mount a caller-owned "
                "buffer; no GPU segment",
                gib,
            )
            return
        # Return cached blocks, so that the segment gets an allocation of its own.
        torch.accelerator.synchronize()
        torch.accelerator.empty_cache()
        free, _ = torch.accelerator.get_memory_info()
        guard = int(envs.K31P_GPUSEG_GUARD_GIB * GiB)
        size = free - guard - GiB if gib == "auto" else int(float(gib) * GiB)
        size = size // _ALIGN * _ALIGN
        if size <= 0 or free - size - _ALIGN < guard:
            logger.warning(
                "K31P_GPUSEG_GIB=%s: %.2f GiB free with a %.1f GiB guard is too "
                "little; no GPU segment",
                gib,
                free / GiB,
                guard / GiB,
            )
            return
        start = time.perf_counter()
        # Mooncake needs a page-aligned pointer: mount an aligned window.
        buffer = torch.empty(size + _ALIGN, dtype=torch.uint8, device="cuda")
        ptr = (buffer.data_ptr() + _ALIGN - 1) // _ALIGN * _ALIGN
        result = mount_buffer(ptr, size, protocol, "*")
        if result["ret"] != 0:
            logger.error(
                "K31P_GPUSEG_GIB=%s: mounting %.2f GiB failed (%s); no GPU segment",
                gib,
                size / GiB,
                result["ret"],
            )
            del buffer
            torch.accelerator.empty_cache()
            return
        self.buffer = buffer
        self.segment_ids = list(result["segment_ids"])
        logger.info(
            "Mounted %.2f GiB of GPU memory as %d Mooncake store segment(s) in "
            "%.1f s; %.2f GiB left free",
            size / GiB,
            len(self.segment_ids),
            time.perf_counter() - start,
            torch.accelerator.get_memory_info()[0] / GiB,
        )

    def unmount(self, store: Any) -> None:
        if self.buffer is None:
            return
        ret = store.unmount_segment(self.segment_ids)
        if ret != 0:
            # Peers may still write into the segment, so its memory must stay.
            logger.warning("Unmounting the GPU segment failed (%s); kept", ret)
            return
        self.segment_ids = []
        self.buffer = None


def buffer_mount(store: Any) -> Callable[[int, int, str, str], Any] | None:
    """The store's mount of a caller-owned buffer, `(ptr, size, protocol,
    location) -> {"ret", "segment_ids"}`, or None if it has none."""
    if hasattr(store, "mount_buffer_segment"):
        return store.mount_buffer_segment
    # kvcache-ai/Mooncake#5953 added it as an overload of `mount_segment`; the
    # binding's docstring lists the signature of every overload.
    mount = getattr(store, "mount_segment", None)
    if mount is None or "buffer_ptr" not in (mount.__doc__ or ""):
        return None
    return lambda ptr, size, protocol, location: mount(
        buffer_ptr=ptr, size=size, protocol=protocol, location=location
    )
