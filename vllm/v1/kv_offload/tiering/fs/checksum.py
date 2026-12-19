# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in per-block CRC32C checksums for the filesystem tier."""

import contextlib
import errno
import logging
import os
import threading
import uuid

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.v1.kv_offload.base import OffloadingCounterMetadata, OffloadingMetricMetadata

logger = logging.getLogger(__name__)

# Extended attribute holding a block's CRC32C as four big-endian bytes. Must
# match kChecksumXattr in csrc/fs_io_checksum.h.
CHECKSUM_XATTR = "user.vllm.kv_crc32c"

CHECKSUM_FAILURES = "vllm:kv_offload_tiering_checksum_failures"


def _make_crc32c_table() -> tuple[int, ...]:
    table = []
    for i in range(256):
        crc = i
        for _ in range(8):
            crc = (crc >> 1) ^ 0x82F63B78 if crc & 1 else crc >> 1
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE = _make_crc32c_table()


def crc32c(data: memoryview | bytes) -> int:
    """CRC32C (Castagnoli) of *data*; must match crc32c in csrc/fs_io_checksum.h."""
    crc = 0xFFFFFFFF
    table = _CRC32C_TABLE
    for byte in memoryview(data).cast("B"):
        crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def probe_xattr(directory: str) -> bool:
    """Return whether user extended attributes work in *directory*."""
    if not hasattr(os, "setxattr"):
        return False
    path = os.path.join(directory, f".xattr_probe_{uuid.uuid4().hex}.tmp")
    value = bytes(4)
    try:
        fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o644)
        try:
            os.setxattr(fd, CHECKSUM_XATTR, value)
            return os.getxattr(fd, CHECKSUM_XATTR) == value
        finally:
            os.close(fd)
    except OSError:
        return False
    finally:
        with contextlib.suppress(OSError):
            os.remove(path)


def record_checksum(fd: int, data: memoryview) -> None:
    """Record the CRC32C of *data* on the open block file *fd*."""
    os.setxattr(fd, CHECKSUM_XATTR, crc32c(data).to_bytes(4, "big"))


def verify_checksum(fd: int, path: str, data: memoryview) -> None:
    """Verify a loaded block against its recorded CRC32C: a block with none still
    loads, and a mismatch removes the file and raises `EBADMSG`."""
    try:
        expected = os.getxattr(fd, CHECKSUM_XATTR)
    except OSError as exc:
        if exc.errno == errno.ENODATA:
            return
        raise
    if len(expected) == 4 and int.from_bytes(expected, "big") == crc32c(data):
        return
    try:
        os.remove(path)
    except OSError as cleanup_exc:
        logger.warning("Failed to remove corrupt file %s: %s", path, cleanup_exc)
    mismatch = OSError(errno.EBADMSG, "Block checksum mismatch", path)
    mismatch.checksum_failed = True  # ty: ignore[missing-attribute]
    raise mismatch


class ChecksumFailureCounter:
    """Counts loads that failed checksum verification, from any pool thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count = 0

    @staticmethod
    def metric_definitions() -> dict[str, OffloadingMetricMetadata]:
        return {
            CHECKSUM_FAILURES: OffloadingCounterMetadata(
                documentation="Number of blocks that failed checksum verification."
            )
        }

    def observe(self, exc: OSError) -> None:
        if getattr(exc, "checksum_failed", False):
            with self._lock:
                self._count += 1

    def take_stats(self) -> OffloadingConnectorStats | None:
        with self._lock:
            count, self._count = self._count, 0
        if count == 0:
            return None
        stats = OffloadingConnectorStats()
        stats.increase_counter(CHECKSUM_FAILURES, count)
        return stats
