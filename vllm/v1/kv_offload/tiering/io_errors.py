# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Why a tier I/O job failed, as reported by the tier in `JobResult`.

Each tier classifies its own failures (the FS tier does it from the errno in
`fs/io_errors.py`); the back-pressure detector uses the kind to decide whether
a failed store counts toward its failure threshold.
"""

import enum


class IOFailureKind(enum.Enum):
    """Why a tier I/O job failed."""

    TRANSIENT = "transient"
    """Likely to succeed if tried again and not a statement about the tier's
    health: an interrupted or would-block call, or exhaustion of a process- or
    host-wide resource (file descriptors, kernel memory)."""

    UNKNOWN = "unknown"
    """Any other failure, or one the tier can't explain."""
