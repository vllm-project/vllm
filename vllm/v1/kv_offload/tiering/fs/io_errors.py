# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Classify failed FS-tier I/O by errno."""

import errno

from vllm.v1.kv_offload.tiering.io_errors import IOFailureKind

# An interrupted or would-block call, or a process- or host-wide resource
# running out. EBUSY is not here: from open, write or rename it means the
# file, mount or FUSE/NFS backend is busy, which is about the tier.
_TRANSIENT_ERRNOS = frozenset(
    {
        errno.EINTR,
        errno.EAGAIN,
        errno.EWOULDBLOCK,
        errno.EMFILE,
        errno.ENFILE,
        errno.ENOMEM,
    }
)


def classify_errno(err: int) -> IOFailureKind:
    """Map the errno of a failed FS-tier I/O job to an `IOFailureKind`. Any
    errno not listed above, and `thread_pool.UNKNOWN_ERRNO` from a failure without one,
    is UNKNOWN."""
    if err in _TRANSIENT_ERRNOS:
        return IOFailureKind.TRANSIENT
    return IOFailureKind.UNKNOWN
