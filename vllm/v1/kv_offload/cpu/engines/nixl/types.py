# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Public types of the NIXL copy mechanism."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol


class ComputeFence(Protocol):
    """Device work a transfer must observe before it is posted."""

    def ready(self) -> bool:
        """Whether the fenced work has completed."""


@dataclass(frozen=True, slots=True)
class NixlRegion:
    """A list of same-sized entries in one address space, plain or in rows.

    Entry i of a plain region starts at `base + i * stride`. A row region holds
    `entries_per_row` entries per row and repeats every `row_stride` bytes, so
    entry k of row r starts at `base + r * row_stride + k * entry_stride`. For a
    remote region, `peer` names the remote agent and `remote_base` is the
    region's address on that peer.
    """

    base: int
    stride: int
    entry_size: int
    count: int
    mem_type: str
    device_id: int = 0
    peer: str | None = None
    remote_base: int | None = None
    # Row-structured region: row r holds `entries_per_row` entries and starts
    # `row_stride` bytes after row r - 1. None for a plain list; `stride` is
    # then unused.
    row_stride: int | None = None
    entries_per_row: int | None = None
    # Distance between consecutive entries of a row when it differs from the
    # copy size (a padded page): entry k of row r lives at
    # base + r * row_stride + k * entry_stride.
    entry_stride: int | None = None


@dataclass(frozen=True, slots=True)
class NixlAgent:
    """The local agent and the lock that serializes every call into it."""

    agent: Any
    lock: threading.Lock


@dataclass(frozen=True, slots=True)
class NixlEngineConfig:
    agent: NixlAgent
    regions: tuple[NixlRegion, ...]
    record_compute_fence: Callable[[], ComputeFence]
    timeout_s: float = 30.0
    max_request_bytes: int = 32 << 20
    max_descriptors: int = 8192
