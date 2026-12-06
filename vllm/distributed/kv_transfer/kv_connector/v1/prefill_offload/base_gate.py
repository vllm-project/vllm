# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared foundation prefetch gate interfaces and K-unit sliding-window gate."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import regex as re

if TYPE_CHECKING:
    from .mover import EventHandle

_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
_ANY_INT_RE = re.compile(r"(\d+)")


def extract_decoder_unit_key(
    layer_name: str, fallback_order: int = 0
) -> tuple[int, int]:
    """Deterministic execution-order key for transformer sub-layers."""
    m = _LAYER_IDX_RE.search(layer_name)
    if m is not None:
        return (0, int(m.group(1)))
    m_any = _ANY_INT_RE.search(layer_name)
    if m_any is not None:
        return (1, int(m_any.group(1)))
    return (2, fallback_order)


@dataclass(frozen=True, slots=True)
class LayerPrefetchAction:
    """Instruction to launch H2D prefetch for one or more layers."""

    layer_names: tuple[str, ...]
    h2d_wait_events: tuple[EventHandle, ...] = ()
    foreground: bool = False


class SlotGate(ABC):
    """Abstract step-scoped gate coordinating layerwise H2D prefetch."""

    @abstractmethod
    def reset_step(self) -> None:
        """Reset mutable per-step tracking state."""

    @abstractmethod
    def initial_prefetch_actions(self) -> list[LayerPrefetchAction]:
        """Return initial H2D prefetch actions to launch at `start_load_kv`."""

    @abstractmethod
    def consume_write_wait_events(self, layer_name: str) -> tuple[EventHandle, ...]:
        """Pop and return recorded events `compute_stream` must wait on before writing
        `layer_name`.
        """

    @abstractmethod
    def mark_layer_d2h_done(
        self, layer_name: str, d2h_event: EventHandle | None
    ) -> list[LayerPrefetchAction]:
        """Record that `layer_name`'s D2H offload has been enqueued (or none needed)."""

    @abstractmethod
    def mark_layer_attn_done(
        self, layer_name: str, attn_event: EventHandle | None
    ) -> list[LayerPrefetchAction]:
        """Record that `layer_name` (or a KV-sharing consumer) finished reading KV."""


class SlidingWindowSlotGate(SlotGate):
    """Lock-free `K`-unit lookahead prefetch gate over independent HBM layers."""

    def __init__(
        self,
        stream_units: Sequence[Sequence[str]],
        prefetch_window_layers: int,
    ) -> None:
        self.stream_units: tuple[tuple[str, ...], ...] = tuple(
            tuple(u) for u in stream_units if u
        )
        self.prefetch_window_layers = max(1, int(prefetch_window_layers))
        self.layer_to_unit_idx: dict[str, int] = {
            name: u_idx
            for u_idx, names in enumerate(self.stream_units)
            for name in names
        }
        self._unit_remaining: dict[int, set[str]] = {}
        self._dispatched_units: set[int] = set()

    def reset_step(self) -> None:
        self._unit_remaining = {
            u_idx: set(names) for u_idx, names in enumerate(self.stream_units)
        }
        self._dispatched_units.clear()

    def initial_prefetch_actions(self) -> list[LayerPrefetchAction]:
        actions: list[LayerPrefetchAction] = []
        limit = min(self.prefetch_window_layers, len(self.stream_units))
        for u_idx in range(limit):
            if u_idx not in self._dispatched_units:
                self._dispatched_units.add(u_idx)
                actions.append(
                    LayerPrefetchAction(
                        layer_names=self.stream_units[u_idx],
                        foreground=(u_idx == 0),
                    )
                )
        return actions

    def consume_write_wait_events(self, layer_name: str) -> tuple[EventHandle, ...]:
        del layer_name
        return ()

    def mark_layer_d2h_done(
        self, layer_name: str, d2h_event: EventHandle | None
    ) -> list[LayerPrefetchAction]:
        del layer_name, d2h_event
        return []

    def advance_up_to_unit(self, target_unit_idx: int) -> list[LayerPrefetchAction]:
        """Fallback progression when an unhooked sub-layer skipped `save_kv_layer`."""
        if (
            0 <= target_unit_idx < len(self.stream_units)
            and target_unit_idx not in self._dispatched_units
        ):
            self._dispatched_units.add(target_unit_idx)
            return [
                LayerPrefetchAction(
                    layer_names=self.stream_units[target_unit_idx],
                    foreground=False,
                )
            ]
        return []

    def mark_layer_attn_done(
        self, layer_name: str, attn_event: EventHandle | None
    ) -> list[LayerPrefetchAction]:
        del attn_event
        u_idx = self.layer_to_unit_idx.get(layer_name)
        if u_idx is None:
            return []
        rem = self._unit_remaining.get(u_idx)
        if rem is None:
            return []
        rem.discard(layer_name)
        if rem:
            return []
        next_u = u_idx + self.prefetch_window_layers
        return self.advance_up_to_unit(next_u)
