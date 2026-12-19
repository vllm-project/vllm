# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Why a tier I/O job failed, as reported by the tier in `JobResult`.

Each tier classifies its own failures (the FS tier does it from the errno in
`fs/io_errors.py`); the manager only uses the kind to decide whether a failed
store counts as back-pressure.
"""

import enum


class IOFailureKind(enum.Enum):
    """Why a tier I/O job failed."""

    CAPACITY = "capacity"
    """The tier is out of space."""

    TRANSIENT = "transient"
    """Likely to succeed if tried again and not a statement about the tier's
    health: an interrupted or would-block call, or exhaustion of a process- or
    host-wide resource (file descriptors, kernel memory)."""

    PERSISTENT = "persistent"
    """The tier rejects the operation and will keep doing so until something
    outside vLLM changes."""

    UNKNOWN = "unknown"
    """The tier did not say why the job failed."""


def indicates_tier_pressure(kind: IOFailureKind) -> bool:
    """Whether a store failure of this kind says the tier should receive fewer
    stores. Transient failures do not: they say nothing about the tier and are
    candidates for retry instead (#54363 item 4)."""
    return kind is not IOFailureKind.TRANSIENT
