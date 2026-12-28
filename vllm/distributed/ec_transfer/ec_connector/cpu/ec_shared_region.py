# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lightweight mmap-backed shared memory region for encoder cache (EC) data.

Modeled after SharedOffloadRegion (vllm/v1/kv_offload/cpu/) but simplified
for EC: flat shared layout, no multi-tensor cursor, no block_size_factor.
"""

import errno
import mmap
import os
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.host_memory import (
    host_error_text,
    register_host_range,
    unregister_host_range,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# MADV_POPULATE_WRITE was added in Linux 5.14 (value 23).
_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)
# Regions kept mapped until process exit because an unabortable RDMA transfer
# may still write into them after shutdown. Holding the ECSharedRegion here
# keeps its mmap object, tensor view, and fd alive even after the scheduler is
# garbage-collected.
_KEPT_MAPPINGS: list["ECSharedRegion"] = []


def _madvise_populate_write(mmap_obj: mmap.mmap, offset: int, length: int) -> None:
    mmap_obj.madvise(_MADV_POPULATE_WRITE, offset, length)


def _fallback_populate_write(mmap_obj: mmap.mmap, offset: int, length: int) -> None:
    # Touch one byte per page via a read-modify-write so existing bytes are
    # preserved — a peer worker may have already written EC data into this
    # shared mmap by the time we run on a kernel without MADV_POPULATE_WRITE.
    arr = np.frombuffer(mmap_obj, dtype=np.uint8)
    arr[offset : offset + length : mmap.PAGESIZE] |= 0


def _get_populate_write_fn(
    mmap_obj: mmap.mmap,
) -> Callable[[mmap.mmap, int, int], None]:
    """Select the pre-faulting method once for this mmap."""
    try:
        _madvise_populate_write(mmap_obj, 0, mmap.PAGESIZE)
    except OSError as e:
        if e.errno != errno.EINVAL:
            raise
        logger.warning(
            "MADV_POPULATE_WRITE is not supported; falling back to per-page "
            "writes for EC mmap pre-population. Startup may be slower."
        )
        return _fallback_populate_write
    return _madvise_populate_write


def _wait_for_file_size(fd: int, expected_size: int, timeout: float = 30.0):
    """Spin-wait until the file reaches expected_size (creator truncated it)."""
    deadline = time.monotonic() + timeout
    while True:
        if os.fstat(fd).st_size >= expected_size:
            return
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"Timed out waiting for EC mmap file to reach {expected_size} bytes"
            )
        time.sleep(0.005)


class ECSharedRegion:
    """Flat mmap-backed memory region shared across TP workers for
    encoder cache blocks.

    Layout: (num_blocks, block_size_bytes) — contiguous, no per-worker
    interleaving. All workers map the same file and see identical data.

    File path: /dev/shm/vllm_ec_{engine_id}.mmap

    This class owns only the shared memory substrate (mmap lifecycle, the
    `blocks` view, CUDA host registration). Block allocation and eviction
    are tracked by `EmbeddingCache` in the scheduler process.
    """

    def __init__(
        self,
        engine_id: str,
        num_blocks: int,
        block_size_bytes: int,
    ) -> None:
        self.num_blocks = num_blocks
        self.block_size_bytes = block_size_bytes

        total_size_bytes = num_blocks * block_size_bytes
        # Path in /dev/shm (tmpfs); unique per engine instance.
        self._mmap_path = f"/dev/shm/vllm_ec_{engine_id}.mmap"
        # True for the process that created the file (responsible for unlink).
        self._is_creator = False
        # True after successful host registration (cleanup must unregister).
        self._is_pinned = False

        # File descriptor for the shared memory backing file.
        try:
            self._fd: int | None = os.open(
                self._mmap_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600
            )
            os.ftruncate(self._fd, total_size_bytes)
            self._is_creator = True
            logger.info(
                "Created EC mmap file %s (%.2f MiB)",
                self._mmap_path,
                total_size_bytes / (1 << 20),
            )
        except FileExistsError:
            self._fd = os.open(self._mmap_path, os.O_RDWR)
            try:
                _wait_for_file_size(self._fd, total_size_bytes)
            except Exception:
                os.close(self._fd)
                self._fd = None
                raise
            logger.info("Opened existing EC mmap file %s", self._mmap_path)

        # MAP_SHARED mmap over _fd; all processes see the same pages.
        self._mmap_obj: mmap.mmap | None = mmap.mmap(
            self._fd,
            total_size_bytes,
            flags=mmap.MAP_SHARED,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )

        if self._is_creator:
            populate_write_fn = _get_populate_write_fn(self._mmap_obj)
            populate_write_fn(self._mmap_obj, 0, total_size_bytes)

        # (num_blocks, block_size_bytes) int8 tensor over the mmap buffer.
        self.blocks: torch.Tensor = torch.frombuffer(
            memoryview(self._mmap_obj), dtype=torch.int8
        ).view(num_blocks, block_size_bytes)
        # Cached for cudaHostRegister/Unregister and pointer math.
        self._blocks_ptr: int = self.blocks.data_ptr()
        self._blocks_nbytes: int = self.blocks.nbytes

    def pin_memory(self) -> None:
        """Register the entire mmap as pinned host memory for fast DMA.

        Each TP worker process owns its own virtual address for the same
        shared physical pages, so every process must register independently.
        No-op when no supported accelerator is available or already pinned.
        """
        if self._is_pinned:
            return
        if current_platform.is_cuda_alike() or current_platform.is_xpu():
            if (err := register_host_range(self._blocks_ptr, self._blocks_nbytes)) != 0:
                logger.warning(
                    "Host memory registration failed: %s — "
                    "transfers will still work but may be slower (unpinned DMA)",
                    host_error_text(err),
                )
            else:
                logger.debug(
                    "Registered host memory %.2f MB", self._blocks_nbytes / 1e6
                )
                self._is_pinned = True

    def cleanup(self, keep_mapping: bool = False) -> None:
        """Tear down the region. Lifecycle method; no concurrent access.

        With `keep_mapping`, only the file name is removed: a transfer that
        could not be cancelled may still write into the memory, so it stays
        mapped until the process exits.
        """
        logger.info("Starting ECSharedRegion cleanup...")
        if self._is_creator:
            try:
                os.unlink(self._mmap_path)
                logger.info("Removed EC mmap file %s", self._mmap_path)
            except Exception:
                logger.warning(
                    "Failed to unlink path %s", self._mmap_path, exc_info=True
                )
            self._is_creator = False
        if keep_mapping:
            if self not in _KEPT_MAPPINGS:
                _KEPT_MAPPINGS.append(self)
            logger.warning(
                "Keeping EC region %s mapped until exit: a transfer into it "
                "may still be in flight",
                self._mmap_path,
            )
            return
        if self._is_pinned:
            if (err := unregister_host_range(self._blocks_ptr)) != 0:
                logger.warning(
                    "Host memory unregistration failed: %s", host_error_text(err)
                )
            self._is_pinned = False
        if hasattr(self, "blocks"):
            del self.blocks
        if self._mmap_obj:
            try:
                self._mmap_obj.close()
            except Exception:
                logger.warning("Failed to close mmap_obj", exc_info=True)
            self._mmap_obj = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except Exception:
                logger.warning("Failed to close fd %s", self._fd, exc_info=True)
            self._fd = None


def create_ec_shared_region(vllm_config: "VllmConfig") -> ECSharedRegion:
    """Build the EC mmap region from `vllm_config`.

    Both `ECCPUScheduler` and `ECCPUWorker` call this to get the same
    shared region (same engine_id, same block_size_bytes).
    """
    ec_config = vllm_config.ec_transfer_config
    assert ec_config is not None, "ec_transfer_config required to build region"

    dp_index = vllm_config.parallel_config.data_parallel_index
    engine_id = f"{vllm_config.instance_id}_dp{dp_index}"

    dtype = vllm_config.model_config.dtype
    hidden_dim = vllm_config.model_config.get_inputs_embeds_size()
    element_size = torch.empty(0, dtype=dtype).element_size()
    block_size_bytes = hidden_dim * element_size

    cpu_bytes = ec_config.ec_connector_extra_config.get("ec_cpu_bytes")
    if not cpu_bytes:
        raise ValueError("ec_cpu_bytes must be specified in ec_connector_extra_config")
    cpu_bytes = int(cpu_bytes)
    num_blocks = cpu_bytes // block_size_bytes

    return ECSharedRegion(
        engine_id=engine_id,
        num_blocks=num_blocks,
        block_size_bytes=block_size_bytes,
    )
