# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The FS tier's errno classification."""

import errno

import pytest

from vllm.v1.kv_offload.tiering.fs.io_errors import classify_errno
from vllm.v1.kv_offload.tiering.fs.thread_pool import UNKNOWN_ERRNO
from vllm.v1.kv_offload.tiering.io_errors import IOFailureKind


@pytest.mark.parametrize(
    "err, kind",
    [
        (errno.EINTR, IOFailureKind.TRANSIENT),
        (errno.EAGAIN, IOFailureKind.TRANSIENT),
        (errno.EMFILE, IOFailureKind.TRANSIENT),
        (errno.ENFILE, IOFailureKind.TRANSIENT),
        (errno.ENOMEM, IOFailureKind.TRANSIENT),
        (errno.ENOSPC, IOFailureKind.UNKNOWN),
        (errno.EIO, IOFailureKind.UNKNOWN),
        (errno.EBUSY, IOFailureKind.UNKNOWN),
        (UNKNOWN_ERRNO, IOFailureKind.UNKNOWN),
    ],
)
def test_fs_classify_errno(err, kind):
    assert classify_errno(err) is kind
