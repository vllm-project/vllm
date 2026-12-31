# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lightweight mmap-backed shared memory region for encoder cache (EC) data.

Modeled after SharedOffloadRegion (vllm/v1/kv_offload/cpu/) but simplified
for EC: flat shared layout, no multi-tensor cursor, no block_size_factor.
"""

import errno
import mmap
import os
import shutil
import tempfile
import time
from collections.abc import Callable

import numpy as np
import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.host_memory import (
    host_error_text,
    register_host_range,
    unregister_host_range,
)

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
        st = os.fstat(fd)
        if st.st_size >= expected_size:
            return
        if st.st_nlink == 0:
            raise RuntimeError(
                "EC mmap backing file was removed before it reached the "
                f"expected size ({expected_size} bytes); the creator likely "
                "failed during initialization"
            )
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"Timed out waiting for EC mmap file to reach {expected_size} bytes"
            )
        time.sleep(0.005)


def _check_free_space(required_bytes: int, directory: str) -> None:
    """Raise if `directory` cannot hold the EC region.

    Kept local instead of importing `check_shm_free_space` from
    `shm_broadcast`, which would pull ZMQ into the gate-off CPU connector
    path. Runs before the file is sized and mapped so a full filesystem is
    reported with the path and the byte count rather than as a late ENOSPC.
    """
    free_bytes = shutil.disk_usage(directory).free
    if required_bytes > free_bytes:
        mib = 1 << 20
        raise RuntimeError(
            f"Insufficient space in {directory} for the EC shared region: "
            f"{required_bytes / mib:.0f} MiB required, "
            f"{free_bytes / mib:.0f} MiB free. Increase the space available "
            f"at {directory} (e.g. --shm-size or --ipc=host for /dev/shm) or "
            "reduce ec_cpu_bytes."
        )


def _default_shm_dir() -> str:
    """Directory that backs the shared EC region.

    `/dev/shm` is the fast tmpfs on Linux. Some supported hosts do not mount
    it (e.g. macOS); there the region can only live on a disk-backed
    filesystem, which consumes disk space and is slower, so it requires an
    explicit `VLLM_EC_ALLOW_DISK_BACKED_SHM=1` opt-in.
    """
    if os.path.isdir("/dev/shm"):
        return "/dev/shm"
    tmp_dir = tempfile.gettempdir()
    if not envs.VLLM_EC_ALLOW_DISK_BACKED_SHM:
        raise RuntimeError(
            "/dev/shm is unavailable, so the EC shared region cannot use "
            "tmpfs. Set VLLM_EC_ALLOW_DISK_BACKED_SHM=1 to place it in "
            f"{tmp_dir} instead (disk-backed: slower than tmpfs and it can "
            "consume up to ec_cpu_bytes of disk), or mount a tmpfs at "
            "/dev/shm."
        )
    logger.warning_once(
        "/dev/shm is unavailable; VLLM_EC_ALLOW_DISK_BACKED_SHM is set, so "
        "the EC shared region will be placed in %s. It is disk-backed and "
        "slower than tmpfs.",
        tmp_dir,
    )
    return tmp_dir


class ECSharedRegion:
    """Flat mmap-backed memory region shared across TP workers for
    encoder cache blocks.

    Layout: (num_blocks, block_size_bytes) — contiguous, no per-worker
    interleaving. All workers map the same file and see identical data.

    File path: `/dev/shm/vllm_ec_{engine_id}.mmap` when `/dev/shm` exists.
    Otherwise `<tempdir>/vllm_ec_{engine_id}.mmap`, which requires the
    `VLLM_EC_ALLOW_DISK_BACKED_SHM=1` opt-in because it is disk-backed.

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
        # Unique per engine instance; tmpfs when available.
        self._mmap_path = os.path.join(_default_shm_dir(), f"vllm_ec_{engine_id}.mmap")
        # True for the process that created the file (responsible for unlink).
        self._is_creator = False
        # True after successful host registration (cleanup must unregister).
        self._is_pinned = False

        # File descriptor and mapping; initialized so a failed constructor can
        # tear down whatever it managed to create.
        self._fd: int | None = None
        self._mmap_obj: mmap.mmap | None = None

        try:
            self._open_backing_file(total_size_bytes)

            # MAP_SHARED mmap over _fd; all processes see the same pages.
            self._mmap_obj = mmap.mmap(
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
        except BaseException:
            # Do not leak the backing file (creator) or leave joiners waiting
            # on an unsized stub after a failed preflight/mapping.
            self.cleanup()
            raise

    def _open_backing_file(self, total_size_bytes: int) -> None:
        """Create or open the backing file and size it for the mapping."""
        try:
            self._fd = os.open(
                self._mmap_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600
            )
        except FileExistsError:
            self._fd = os.open(self._mmap_path, os.O_RDWR)
            _wait_for_file_size(self._fd, total_size_bytes)
            logger.info("Opened existing EC mmap file %s", self._mmap_path)
            return

        # This process created the file, so it is responsible for sizing it.
        # Check capacity first: on a disk-backed fallback, writing the whole
        # region may otherwise fail late with ENOSPC during pre-faulting.
        self._is_creator = True
        region_dir = os.path.dirname(os.path.abspath(self._mmap_path))
        _check_free_space(total_size_bytes, region_dir)
        os.ftruncate(self._fd, total_size_bytes)
        logger.info(
            "Created EC mmap file %s (%.2f MiB)",
            self._mmap_path,
            total_size_bytes / (1 << 20),
        )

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

    def unlink(self) -> None:
        """Remove the file name. Existing mappings stay valid, but nobody can
        join the region afterwards."""
        assert self._fd is not None
        # Once our file has no name, the path may belong to a newer region.
        if os.fstat(self._fd).st_nlink == 0:
            return
        try:
            os.unlink(self._mmap_path)
            logger.info("Removed EC mmap file %s", self._mmap_path)
        except Exception:
            logger.warning("Failed to unlink path %s", self._mmap_path, exc_info=True)

    def cleanup(self, keep_mapping: bool = False) -> None:
        """Tear down the region. Lifecycle method; no concurrent access.

        With `keep_mapping`, only the file name is removed: a transfer that
        could not be cancelled may still write into the memory, so it stays
        mapped until the process exits.
        """
        logger.info("Starting ECSharedRegion cleanup...")
        if self._is_creator:
            self.unlink()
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
