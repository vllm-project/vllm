# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LoRA adapter residency, sent from workers to frontends. Mirrored by
`rust/src/engine-core-client/src/protocol/lora.rs`."""

from collections import deque
from typing import Literal

import msgspec

MAX_PENDING_LOAD_TIMINGS = 1024

LoRATransition = Literal["load", "activate"]


class LoRALoadTiming(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
    gc=False,
):
    """One measured adapter transition on the worker."""

    adapter_name: str
    transition: LoRATransition
    """`load`: read from disk into the CPU cache. `activate`: host time to
    start the copy from the CPU cache into a GPU slot, without the
    asynchronous copy itself."""
    seconds: float


class LoRALoadEvent(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
    gc=False,
):
    """Full snapshot of a worker's adapter caches, keyed by adapter name."""

    gpu_adapters: list[str] = []
    """Adapters activated into GPU slots (sorted)."""

    cpu_adapters: list[str] = []
    """Adapters resident in the CPU cache (sorted, superset of gpu_adapters)."""

    pinned_adapters: list[str] = []
    """Adapters pinned in the caches (sorted)."""

    ranks: dict[str, int] = {}
    """LoRA rank of each resident adapter, keyed by name."""

    load_times: list[LoRALoadTiming] = []
    """Adapter transitions completed since the previous event, in order."""


class PendingLoRALoadEvent:
    def __init__(self) -> None:
        self._event: LoRALoadEvent | None = None
        self._timings: deque[LoRALoadTiming] = deque(maxlen=MAX_PENDING_LOAD_TIMINGS)

    def update(self, event: LoRALoadEvent) -> None:
        self._event = event
        self._timings.extend(event.load_times)

    def take(self) -> LoRALoadEvent | None:
        event, self._event = self._event, None
        if event is None:
            return None
        timings = list(self._timings)
        self._timings.clear()
        return msgspec.structs.replace(event, load_times=timings)
