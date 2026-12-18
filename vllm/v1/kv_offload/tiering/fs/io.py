# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import errno
import logging
import mmap
import os
import threading
import uuid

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

# Upper bound on retries for transient interrupted read/write syscalls per
# block. Keep in sync with kMaxIoRetries in csrc/fs_io.cpp.
_MAX_IO_RETRIES = 10

# Errnos that indicate transient host, network, access, alignment/config, or
# path errors rather than corrupt on-disk block data. Keep in sync with
# should_delete() in csrc/fs_io.cpp.
_NON_DELETABLE_ERRNOS = frozenset(
    err
    for err in (
        errno.EACCES,
        errno.EAGAIN,
        errno.EBADF,
        errno.EBUSY,
        errno.ECONNABORTED,
        errno.ECONNREFUSED,
        errno.ECONNRESET,
        errno.EFAULT,
        getattr(errno, "EHOSTDOWN", None),
        errno.EHOSTUNREACH,
        errno.EINTR,
        errno.EINVAL,
        errno.EISDIR,
        getattr(errno, "EKEYEXPIRED", None),
        errno.ELOOP,
        errno.EMFILE,
        errno.ENAMETOOLONG,
        errno.ENETDOWN,
        errno.ENETUNREACH,
        errno.ENFILE,
        errno.ENOBUFS,
        errno.ENODEV,
        errno.ENOENT,
        errno.ENOLCK,
        errno.ENOMEM,
        errno.ENOTCONN,
        errno.ENOTDIR,
        errno.ENXIO,
        errno.EOPNOTSUPP,
        errno.EPERM,
        errno.EROFS,
        errno.ESTALE,
        errno.ETIMEDOUT,
        getattr(errno, "EWOULDBLOCK", None),
    )
    if err is not None
)


def should_delete(err: int | None) -> bool:
    """Return whether a failed read with *err* should delete the block file.

    Deletion is the default (for example EIO from checksum-validating
    filesystems or premature EOF with no errno); only known transient,
    resource, access, configuration, and path errors are escaped.
    """
    return err not in _NON_DELETABLE_ERRNOS


def should_retry(err: int | None, retries: int) -> bool:
    """Return whether a failed read/write syscall should be retried."""
    return retries < _MAX_IO_RETRIES and err == errno.EINTR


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


def _ensure_dirs(path: str) -> None:
    """Create parent directories of *path* if they don't exist."""
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _validate_offsets(view: memoryview, offsets: list[int], block_size: int) -> None:
    """Raise if any block would read/write past the bounds of `view`.

    Without this, an out-of-range offset silently clips to a shorter (or
    empty) slice instead of failing, since memoryview slicing follows
    Python's slice-clamping semantics rather than raising.
    """
    total_len = len(view.cast("B"))
    for offset in offsets:
        if offset < 0 or offset + block_size > total_len:
            raise ValueError(
                f"block offset {offset} (block_size {block_size}) is out of "
                f"bounds for a buffer of size {total_len}"
            )


def _write_with_retry(
    fd: int,
    view_slice: memoryview,
    dest_path: str,
    use_o_direct: bool,
) -> None:
    """Write *view_slice* to *fd*, retrying EINTR and partial writes.

    Under O_DIRECT, advancing into the buffer on an unaligned short write would
    fail with EINVAL, so seek back to offset 0 and retry the whole block.
    """
    short_write_msg = (
        f"Encountered short-write error when writing {dest_path}. "
        "This could be a hardware error or the filesystem may be "
        "full (ENOSPC)"
    )
    if use_o_direct:
        retries = 0
        while True:
            try:
                written = os.write(fd, view_slice)
            except OSError as exc:
                # PEP 475 retries EINTR inside os.write; kept for symmetry
                # with csrc/fs_io.cpp and monkeypatched tests.
                if should_retry(exc.errno, retries):
                    retries += 1
                    os.lseek(fd, 0, os.SEEK_SET)
                    continue
                raise
            if written == len(view_slice):
                return
            if written == 0 or retries >= _MAX_IO_RETRIES:
                raise OSError(short_write_msg)
            retries += 1
            os.lseek(fd, 0, os.SEEK_SET)

    remaining = view_slice
    retries = 0
    while remaining:
        try:
            written = os.write(fd, remaining)
        except OSError as exc:
            # PEP 475 retries EINTR inside os.write; kept for symmetry
            # with csrc/fs_io.cpp and monkeypatched tests.
            if should_retry(exc.errno, retries):
                retries += 1
                continue
            raise
        if written == 0:
            # write(2) sets no errno on a zero-byte write, so name the
            # likely cause. Keep in sync with the message in csrc/fs_io.cpp.
            raise OSError(short_write_msg)
        remaining = remaining[written:]


def _read_with_retry(
    fd: int,
    view_slice: memoryview,
    block_size: int,
    use_o_direct: bool,
) -> None:
    """Read *block_size* bytes from *fd* into *view_slice*, retrying EINTR and
    partial reads.

    Under O_DIRECT, advancing into the buffer on an unaligned short read would
    fail with EINVAL, so seek back to offset 0 and retry the whole block.
    """
    if use_o_direct:
        retries = 0
        while True:
            try:
                bytes_read = os.readv(fd, [view_slice])
            except OSError as exc:
                # PEP 475 retries EINTR inside os.readv; kept for symmetry
                # with csrc/fs_io.cpp and monkeypatched tests.
                if should_retry(exc.errno, retries):
                    retries += 1
                    os.lseek(fd, 0, os.SEEK_SET)
                    continue
                raise
            if bytes_read == block_size:
                return
            if bytes_read == 0 or retries >= _MAX_IO_RETRIES:
                raise OSError(
                    f"Short read: expected {block_size} bytes, read {bytes_read}"
                )
            retries += 1
            os.lseek(fd, 0, os.SEEK_SET)

    remaining = view_slice
    total_read = 0
    retries = 0
    while remaining:
        try:
            bytes_read = os.readv(fd, [remaining])
        except OSError as exc:
            # PEP 475 retries EINTR inside os.readv; kept for symmetry
            # with csrc/fs_io.cpp and monkeypatched tests.
            if should_retry(exc.errno, retries):
                retries += 1
                continue
            raise
        if bytes_read == 0:
            # Provable premature EOF: the block is genuinely truncated.
            raise OSError(f"Short read: expected {block_size} bytes, read {total_read}")
        total_read += bytes_read
        remaining = remaining[bytes_read:]


def _store_block(
    dest_path: str,
    buffer: memoryview,
    offset: int,
    block_size: int,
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

    # Write block atomically. Cast to a flat byte view so the slice uses byte
    # indices; the raw memoryview may be multi-dimensional with itemsize > 1.
    view_slice = buffer.cast("B")[offset : offset + block_size]
    o_direct = O_DIRECT if use_o_direct else 0
    # Only clean up after acquiring our own temp file.
    fd = os.open(
        tmp_path,
        os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_TRUNC | o_direct,
        0o644,
    )
    try:
        try:
            _write_with_retry(fd, view_slice, dest_path, use_o_direct)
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
    view: memoryview,
    offset: int,
    block_size: int,
    use_o_direct: bool = True,
) -> None:
    """Read one KV block from disk.

    Open failures return the errno without unlinking. Read failures delete the
    file by default (e.g. premature EOF or EIO from checksum-validating
    filesystems), escaping errnos for which `should_delete` returns False.
    """
    view_slice = view.cast("B")[offset : offset + block_size]
    o_direct = O_DIRECT if use_o_direct else 0
    delete_file = False

    # Open failures reflect host, mount, or path state rather than corrupt
    # block contents, so return the errno without unlinking.
    fd = os.open(source_path, os.O_RDONLY | o_direct)
    try:
        try:
            _read_with_retry(fd, view_slice, block_size, use_o_direct)
        except OSError as exc:
            if should_delete(exc.errno):
                delete_file = True
            raise
    finally:
        os.close(fd)
        if delete_file:
            # A failure to remove must not mask the load error above.
            try:
                os.remove(source_path)
            except OSError as cleanup_exc:
                logger.warning(
                    "Failed to remove corrupt block file %s: %s",
                    source_path,
                    cleanup_exc,
                )


def batch_store_block(
    paths: list[str],
    view: memoryview,
    offsets: list[int],
    block_size: int,
    use_o_direct: bool = True,
) -> int:
    """Store a batch of KV blocks from a shared buffer to disk in one call.

    Each block buffer[offsets[i] : offsets[i]+block_size] is written atomically
    to paths[i] via a temp-file rename. Blocks whose file already exists are
    skipped. Raises on first error.

    Returns:
        The number of blocks transferred, including blocks another writer
        published during the call (written, then dropped).

    """
    _validate_offsets(view, offsets, block_size)

    if _HAS_FSIO_C:
        view_B = view.cast("B")
        view_slices = [view_B[x : x + block_size] for x in offsets]
        tmp_paths = [p + _get_tmp_suffix() for p in paths]
        return batch_store_block_C(tmp_paths, paths, view_slices, use_o_direct)
    return sum(
        _store_block(path, view, offset, block_size, use_o_direct)
        for path, offset in zip(paths, offsets)
    )


def batch_load_block(
    paths: list[str],
    view: memoryview,
    offsets: list[int],
    block_size: int,
    use_o_direct: bool = True,
) -> None:
    """Load a batch of KV blocks from disk into a shared buffer in one call.

    Block i is read from source_paths[i] into view[offsets[i] : offsets[i]+block_size].
    Raises on first error (see _load_block and should_delete for the
    delete-on-failed-load policy).
    On failure the raised OSError carries `num_succeeded` = the number of
    blocks loaded before the failing one, so the tier can keep them.
    """
    _validate_offsets(view, offsets, block_size)

    if _HAS_FSIO_C:
        view_B = view.cast("B")
        view_slices = [view_B[x : x + block_size] for x in offsets]
        return batch_load_block_C(paths, view_slices, use_o_direct)
    else:
        for i, (path, offset) in enumerate(zip(paths, offsets)):
            try:
                _load_block(path, view, offset, block_size, use_o_direct)
            except OSError as exc:
                # Blocks 0..i-1 loaded fine; record the count for partial keep.
                # The C path sets the same attribute via PyObject_SetAttrString.
                exc.num_succeeded = i  # type: ignore[attr-defined]
                raise
