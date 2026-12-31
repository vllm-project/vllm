# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""File helpers with no dependency on torch or the model executor."""

import os
import stat
import tempfile
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import IO

from vllm.logger import init_logger

logger = init_logger(__name__)


def _target_permissions(filepath: str | Path, require_writable: bool) -> int | None:
    try:
        mode = os.lstat(filepath).st_mode
    except FileNotFoundError:
        return None

    if not stat.S_ISREG(mode):
        if require_writable:
            raise ValueError(f"Cannot replace non-regular file: {filepath}")
        return None
    if require_writable and not os.access(filepath, os.W_OK):
        raise PermissionError(f"Cannot replace read-only file: {filepath}")
    return mode & 0o777


@contextmanager
def atomic_writer(
    filepath: str | Path,
    mode: str = "w",
    encoding: str | None = None,
    *,
    follow_symlinks: bool = False,
    preserve_permissions: bool = False,
    require_writable_file: bool = False,
) -> Generator[IO]:
    """Write to a temporary file and atomically replace the target on success.

    The parent directory must be writable. Other hard links still refer
    to the old file.

    Args:
        filepath: The path to the file to write.
        mode: The file mode for the temporary file (e.g., 'w', 'wb').
        encoding: The encoding for text mode.
        follow_symlinks: Replace the resolved target of a symlink.
        preserve_permissions: Copy the existing file's read, write and execute
            bits. New files use normal creation permissions subject to umask.
        require_writable_file: Reject an existing target unless it is a
            writable regular file.

    Yields:
        A handle to the temporary file.

    """
    if follow_symlinks:
        filepath = Path(filepath).resolve()
    if require_writable_file:
        _target_permissions(filepath, require_writable=True)

    parent = os.path.dirname(filepath) or "."
    with ExitStack() as stack:
        try:
            if preserve_permissions:
                # Let the OS apply umask without exposing partial contents.
                tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=parent))
                directory = Path(tmp)
                directory.chmod(directory.stat().st_mode | stat.S_IRWXU)
                temp_path = directory / "output"
                temp_file = temp_path.open(mode, encoding=encoding)
            else:
                fd, name = tempfile.mkstemp(dir=parent)
                temp_path = Path(name)
                stack.callback(temp_path.unlink, missing_ok=True)
                temp_file = os.fdopen(fd, mode=mode, encoding=encoding)
        except PermissionError as exc:
            raise PermissionError(
                exc.errno, "Atomic writes require a writable directory", parent
            ) from exc

        try:
            with temp_file:
                yield temp_file

            if preserve_permissions or require_writable_file:
                permissions = _target_permissions(filepath, require_writable_file)
                if preserve_permissions and permissions is not None:
                    temp_path.chmod(permissions)
            os.replace(temp_path, filepath)
        except Exception:
            logger.exception(
                "Error during atomic write. Original file '%s' not modified", filepath
            )
            raise
