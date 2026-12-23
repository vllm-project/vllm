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
    """A contiguous list of same-sized entries in one address space.

    Entry i starts at `base + i * stride`. For a remote region, `peer` names the
    remote agent and `remote_base` is the region's address on that peer; the
    transfer addresses the peer at `remote_base + i * stride`.

    One memory registration must cover the whole region, including the gaps between
    entries.
    """

    base: int
    stride: int
    entry_size: int
    count: int
    mem_type: str
    device_id: int = 0
    peer: str | None = None
    remote_base: int | None = None


@dataclass(frozen=True, slots=True)
class NixlAgent:
    """The local agent and the lock that serializes every call into it."""

    agent: Any
    lock: threading.Lock


@dataclass(frozen=True, slots=True)
class NixlEngineConfig:
    """What a `NixlCopyEngine` copies between, and its limits.

    Every region, local and remote, must be registered with one common NIXL backend.
    """

    agent: NixlAgent
    regions: tuple[NixlRegion, ...]
    record_compute_fence: Callable[[], ComputeFence]
    timeout_s: float = 30.0
    max_request_bytes: int = 32 << 20
    max_descriptors: int = 8192
