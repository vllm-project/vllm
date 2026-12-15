# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import logging
import mmap
import os
import threading
import uuid
from collections.abc import Sequence

from vllm.v1.kv_offload.region import KVRegion

try:
    from vllm.fs_io_C import (  # pyright: ignore[reportMissingImports]
        batch_load_block as batch_load_block_C,
    )
    from vllm.fs_io_C import (
        batch_store_block as batch_store_block_C,
    )

    _HAS_FSIO_C = True
except ImportError:
    _HAS_FSIO_C = False

logger = logging.getLogger(__name__)

# O_DIRECT is Linux-specific and not available on macOS
O_DIRECT = getattr(os, "O_DIRECT", 0)

# Thread-local storage for unique temporary file suffixes
_thread_local = threading.local()


def _get_tmp_suffix() -> str:
    """Generate a thread-local unique suffix for temporary files."""
    try:
        return _thread_local.tmp_suffix
    except AttributeError:
        _thread_local.tmp_suffix = f"_{uuid.uuid4().hex}.tmp"
        return _thread_local.tmp_suffix


def probe_o_direct(directory: str) -> bool:
    """Return whether `O_DIRECT` I/O works in *directory*.

    `O_DIRECT` is unsupported on some filesystems (e.g. the overlayfs backing
    a container `/tmp`, older tmpfs, or some NFS mounts), where opening or
    writing a file with it fails with `EINVAL`. Probe once with an aligned
    single-page write so callers can fall back to buffered I/O instead of
    failing on every block.
    """
    if not O_DIRECT:
        return False
    path = os.path.join(directory, f".o_direct_probe{_get_tmp_suffix()}")
    page = mmap.mmap(-1, mmap.PAGESIZE)
    try:
        fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC | O_DIRECT, 0o644)
        try:
            os.write(fd, page)
        finally:
            os.close(fd)
        return True
    except OSError:
        return False
    finally:
        page.close()
        with contextlib.suppress(OSError):
            os.remove(path)


def region_is_o_direct_aligned(region: KVRegion) -> bool:
    """Whether every row piece of ``region`` meets O_DIRECT's alignment: its
    address, its length and its offset within the row's file."""
    align = mmap.PAGESIZE
    file_offset = 0
    for segment in region.segments:
        if (
            (region.base_addr + segment.offset) % align
            or segment.stride % align
            or segment.nbytes % align
            or file_offset % align
        ):
            return False
        file_offset += segment.nbytes
    return True


def _ensure_dirs(path: str) -> None:
    """Create parent directories of *path* if they don't exist."""
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _c_row(row: Sequence[memoryview]) -> memoryview | Sequence[memoryview]:
    """The C extension takes a contiguous row as one buffer, a split row as a
    list of its pieces (written and read with vectored I/O)."""
    return row[0] if len(row) == 1 else row


_IOV_MAX = os.sysconf("SC_IOV_MAX")


def _writev_all(fd: int, row: Sequence[memoryview], dest_path: str) -> None:
    for first in range(0, len(row), _IOV_MAX):
        pieces = row[first : first + _IOV_MAX]
        if os.writev(fd, pieces) < sum(len(piece) for piece in pieces):
            # writev(2) sets no errno on a short write, so name the likely
            # cause. Keep in sync with the message in csrc/fs_io.cpp.
            raise OSError(
                f"Encountered short-write error when writing {dest_path}. "
                "This could be a hardware error or the filesystem may be "
                "full (ENOSPC)"
            )


def _store_block(
    dest_path: str,
    row: Sequence[memoryview],
    use_o_direct: bool = True,
) -> bool:
    """Write to a temp file then atomically replace the target.

    Returns False, writing nothing, if the target already exists. A block
    another writer publishes during the rename still returns True: its bytes
    were written, so it counts for bandwidth accounting.
    """
    # Check if block already exists to avoid redundant writes
    if os.path.exists(dest_path):
        return False

    tmp_path = dest_path + _get_tmp_suffix()
    # Ensure parent directories exist
    _ensure_dirs(dest_path)

    o_direct = O_DIRECT if use_o_direct else 0
    # Only clean up after acquiring our own temp file.
    fd = os.open(
        tmp_path,
        os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_TRUNC | o_direct,
        0o644,
    )
    try:
        try:
            _writev_all(fd, row, dest_path)
        finally:
            os.close(fd)
        try:
            os.replace(tmp_path, dest_path)
        except FileExistsError:
            # Another writer published this block after the check above; some
            # shared filesystems fail the rename with EEXIST instead of
            # replacing. File names are content hashes, so the file already in
            # place holds this block and the store is done.
            with contextlib.suppress(OSError):
                os.remove(tmp_path)
        return True
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError as cleanup_exc:
            logger.warning("Failed to remove temp file %s: %s", tmp_path, cleanup_exc)
        raise


def _load_block(
    source_path: str,
    row: Sequence[memoryview],
    use_o_direct: bool = True,
) -> None:
    """Read one KV block from disk; remove the file only on a provable short
    read (a too-short file is genuine corruption) and leave it untouched on any
    other error."""
    fd: int | None = None
    row_nbytes = sum(len(piece) for piece in row)
    o_direct = O_DIRECT if use_o_direct else 0

    try:
        fd = os.open(source_path, os.O_RDONLY | o_direct)
        bytes_read = 0
        for first in range(0, len(row), _IOV_MAX):
            pieces = row[first : first + _IOV_MAX]
            n = os.readv(fd, pieces)
            bytes_read += n
            if n < sum(len(piece) for piece in pieces):
                break
        if bytes_read < row_nbytes:
            # A failure to remove must not mask the short-read error below.
            try:
                os.remove(source_path)
            except OSError as cleanup_exc:
                logger.warning(
                    "Failed to remove short-read file %s: %s",
                    source_path,
                    cleanup_exc,
                )
            raise OSError(f"Short read: expected {row_nbytes} bytes, read {bytes_read}")
    finally:
        if fd is not None:
            os.close(fd)


def batch_store_block(
    paths: list[str],
    rows: Sequence[Sequence[memoryview]],
    use_o_direct: bool = True,
) -> int:
    """Store a batch of KV rows to disk in one call.

    Row ``i`` (the concatenation of its pieces) is written atomically to
    ``paths[i]`` via a temp-file rename. Rows whose file already exists are
    skipped. Raises on first error.

    Returns:
        The number of bytes transferred, including rows another writer
        published during the call (written, then dropped).

    """
    if _HAS_FSIO_C:
        tmp_paths = [p + _get_tmp_suffix() for p in paths]
        return batch_store_block_C(
            tmp_paths, paths, [_c_row(row) for row in rows], use_o_direct
        )
    return sum(
        sum(len(piece) for piece in row)
        for path, row in zip(paths, rows)
        if _store_block(path, row, use_o_direct)
    )


def batch_load_block(
    paths: list[str],
    rows: Sequence[Sequence[memoryview]],
    use_o_direct: bool = True,
) -> None:
    """Load a batch of KV rows from disk in one call.

    ``paths[i]`` is read into the pieces of row ``i``, in order. Raises on
    first error (see _load_block for the delete-on-short-read policy). On
    failure the raised OSError carries ``num_succeeded`` = the number of rows
    loaded before the failing one, so the tier can keep them.
    """
    if _HAS_FSIO_C:
        return batch_load_block_C(paths, [_c_row(row) for row in rows], use_o_direct)
    for i, (path, row) in enumerate(zip(paths, rows)):
        try:
            _load_block(path, row, use_o_direct)
        except OSError as exc:
            # Rows 0..i-1 loaded fine; record the count for partial keep.
            # The C path sets the same attribute via PyObject_SetAttrString.
            exc.num_succeeded = i  # type: ignore[attr-defined]
            raise
