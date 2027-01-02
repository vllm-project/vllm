# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import stat
from contextlib import nullcontext

import pytest

from vllm.utils.file_utils import atomic_writer


def test_atomic_writer_replaces_file_on_success(tmp_path):
    target = tmp_path / "info.json"
    target.write_text("old", encoding="utf-8")
    sibling = tmp_path / "backup.json"
    sibling.hardlink_to(target)

    with atomic_writer(target, encoding="utf-8") as f:
        f.write("new")

    assert target.read_text(encoding="utf-8") == "new"
    assert sibling.read_text(encoding="utf-8") == "old"
    assert set(tmp_path.iterdir()) == {target, sibling}


def test_atomic_writer_keeps_original_on_error(tmp_path):
    target = tmp_path / "info.json"
    target.write_text("old", encoding="utf-8")

    with pytest.raises(RuntimeError), atomic_writer(target, encoding="utf-8") as f:
        f.write("partial")
        raise RuntimeError("boom")

    assert target.read_text(encoding="utf-8") == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["info.json"]


def test_atomic_writer_preserves_symlink_target_permissions(tmp_path):
    target = tmp_path / "data"
    target.touch()
    link = tmp_path / "current"
    link.symlink_to(target.name)

    with atomic_writer(link, follow_symlinks=True, preserve_permissions=True) as f:
        f.write("new")
        target.chmod(0o640)

    assert link.is_symlink()
    assert target.read_text() == "new"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


def test_atomic_writer_respects_write_access(tmp_path):
    target = tmp_path / "data"
    target.write_text("old")
    target.chmod(0o444)

    # Privileged users may still have write access to a 0444 file.
    writable = os.access(target, os.W_OK)
    with (
        nullcontext() if writable else pytest.raises(PermissionError),
        atomic_writer(target, require_writable_file=True) as f,
    ):
        assert writable
        f.write("new")

    assert target.read_text() == ("new" if writable else "old")


def test_atomic_writer_rejects_fifo_before_writing(tmp_path):
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)

    with (
        pytest.raises(ValueError, match="non-regular file"),
        atomic_writer(fifo, require_writable_file=True),
    ):
        pytest.fail("The writer should reject the FIFO before yielding")

    assert fifo.is_fifo()


@pytest.mark.parametrize("preserve_permissions", [False, True])
def test_atomic_writer_unwritable_directory(tmp_path, preserve_permissions):
    parent = tmp_path / "readonly"
    parent.mkdir(mode=0o555)
    target = parent / "data"

    writable = os.access(parent, os.W_OK)
    with (
        nullcontext()
        if writable
        else pytest.raises(PermissionError, match="writable directory"),
        atomic_writer(target, preserve_permissions=preserve_permissions) as f,
    ):
        f.write("new")

    assert target.exists() == writable
