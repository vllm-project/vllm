# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Event-fenced B-room HBM slot occupancy gate (`RoomSlotGate`).

Enforces strict stream-event ordering when multiple transformer layers share
`B` physical HBM rooms (`enable_layerwise_reuse=True` / `B_idx` / `B_swa`):
- Never waits on an unrecorded CUDA event (`event.recorded_seq >= 0`);
- Never releases a physical room until BOTH the outgoing occupant's D2H copy
  (`d2h_done`) AND its attention read (`attn_read_done`, plus any cross-layer
  KV-sharing consumer `attn_read_done`) have been recorded;
- Propagates `d2h_done` as a write fence (`write_wait_events`) to the next room
  occupant so even cold prefills (`H == 0`, no H2D) never overwrite an in-flight
  `d2h_stream` transfer on `compute_stream`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .base_gate import LayerPrefetchAction, SlidingWindowSlotGate, SlotGate

if TYPE_CHECKING:
    from .mover import EventHandle

RoomKey = tuple[int, int]  # (group_id, physical_room_idx)


@dataclass(slots=True)
class _RoomOccupantSpec:
    """Static definition of one sequential occupant of a physical HBM room."""

    room_key: RoomKey
    unit_idx: int
    target_layers: tuple[str, ...]
    required_attn_layers: frozenset[str]
    required_d2h_layers: frozenset[str]
    sub_order: int = 0


@dataclass(slots=True)
class _RoomRuntimeState:
    """Mutable per-step tracking for one physical HBM room."""

    occupants: tuple[_RoomOccupantSpec, ...]
    cursor: int = 0
    done_d2h_layers: set[str] = field(default_factory=set)
    done_attn_layers: set[str] = field(default_factory=set)
    d2h_events: list[EventHandle] = field(default_factory=list)
    attn_events: list[EventHandle] = field(default_factory=list)


class RoomSlotGate(SlotGate):
    """Event-fenced `B`-room occupancy gate (`any_layerwise_reuse=True`).

    Supports hybrid models mixing rotated groups (`room_key != None`) with
    unrotated auxiliary stream groups (`room_key == None`), as well as
    cross-layer `kv_sharing_target_layer_name` consumers.
    """

    def __init__(
        self,
        stream_units: Sequence[Sequence[str]],
        layer_rooms: Mapping[str, RoomKey],
        prefetch_window_layers: int,
        shared_consumers_by_target: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self.stream_units: tuple[tuple[str, ...], ...] = tuple(
            tuple(u) for u in stream_units if u
        )
        self.layer_rooms: dict[str, RoomKey] = dict(layer_rooms)
        self.prefetch_window_layers = max(1, int(prefetch_window_layers))

        self._layer_pos: dict[str, tuple[int, int]] = {
            lname: (u_idx, sub_idx)
            for u_idx, unit in enumerate(self.stream_units)
            for sub_idx, lname in enumerate(unit)
        }

        unrotated_units: list[tuple[str, ...]] = [
            tuple(name for name in unit if name not in self.layer_rooms)
            for unit in self.stream_units
        ]
        self._unrotated_gate = SlidingWindowSlotGate(
            [u for u in unrotated_units if u], self.prefetch_window_layers
        )

        consumers_map = shared_consumers_by_target or {}
        occupants_by_room: dict[RoomKey, list[_RoomOccupantSpec]] = {}
        self._attn_layer_to_rooms: dict[str, list[RoomKey]] = {}
        self._d2h_layer_to_room: dict[str, RoomKey] = {}

        for u_idx, unit in enumerate(self.stream_units):
            by_room: dict[RoomKey, list[str]] = {}
            first_sub_idx: dict[RoomKey, int] = {}
            for sub_idx, lname in enumerate(unit):
                rk = self.layer_rooms.get(lname)
                if rk is not None:
                    by_room.setdefault(rk, []).append(lname)
                    first_sub_idx.setdefault(rk, sub_idx)

            for rk, target_list in by_room.items():
                targets = tuple(target_list)
                req_attn = set(targets)
                for t_name in targets:
                    req_attn.update(consumers_map.get(t_name, ()))
                occ = _RoomOccupantSpec(
                    room_key=rk,
                    unit_idx=u_idx,
                    target_layers=targets,
                    required_attn_layers=frozenset(req_attn),
                    required_d2h_layers=frozenset(targets),
                    sub_order=first_sub_idx[rk],
                )
                occupants_by_room.setdefault(rk, []).append(occ)
                for t_name in targets:
                    self._d2h_layer_to_room[t_name] = rk
                for a_name in req_attn:
                    lst = self._attn_layer_to_rooms.setdefault(a_name, [])
                    if rk not in lst:
                        lst.append(rk)

        self._room_specs: dict[RoomKey, tuple[_RoomOccupantSpec, ...]] = {
            rk: tuple(occs) for rk, occs in occupants_by_room.items()
        }
        self._rooms: dict[RoomKey, _RoomRuntimeState] = {}
        self._pending_write_waits: dict[str, tuple[EventHandle, ...]] = {}

    @property
    def num_physical_rooms(self) -> int:
        return len(self._room_specs)

    def active_occupant_layers(self, room_key: RoomKey) -> tuple[str, ...] | None:
        st = self._rooms.get(room_key)
        if st is None or st.cursor >= len(st.occupants):
            return None
        return st.occupants[st.cursor].target_layers

    def reset_step(self) -> None:
        self._unrotated_gate.reset_step()
        self._rooms = {
            rk: _RoomRuntimeState(occupants=occs)
            for rk, occs in self._room_specs.items()
        }
        self._pending_write_waits.clear()

    def initial_prefetch_actions(self) -> list[LayerPrefetchAction]:
        # Interleave rotated head occupants and initial K unrotated stream units
        # strictly by `(unit_idx, sub_order)` so unit 0 sub-layers always launch
        # ahead of later units.
        candidates: list[tuple[int, int, int, RoomKey, tuple[str, ...]]] = []
        for st in self._rooms.values():
            if st.occupants:
                occ = st.occupants[0]
                candidates.append(
                    (occ.unit_idx, occ.sub_order, 0, occ.room_key, occ.target_layers)
                )
        for unrot_act in self._unrotated_gate.initial_prefetch_actions():
            if not unrot_act.layer_names:
                continue
            u_idx, sub_idx = self._layer_pos.get(unrot_act.layer_names[0], (10**9, 0))
            candidates.append((u_idx, sub_idx, 1, (-1, -1), unrot_act.layer_names))

        candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        return [
            LayerPrefetchAction(
                layer_names=layer_names,
                h2d_wait_events=(),
                foreground=(rank == 0 or u_idx == 0),
            )
            for rank, (u_idx, _, _, _, layer_names) in enumerate(candidates)
        ]

    def consume_write_wait_events(self, layer_name: str) -> tuple[EventHandle, ...]:
        return self._pending_write_waits.pop(layer_name, ())

    def mark_layer_d2h_done(
        self, layer_name: str, d2h_event: EventHandle | None
    ) -> list[LayerPrefetchAction]:
        rk = self._d2h_layer_to_room.get(layer_name)
        if rk is None:
            return []
        st = self._rooms.get(rk)
        if st is None or st.cursor >= len(st.occupants):
            return []
        cur_occ = st.occupants[st.cursor]
        if layer_name not in cur_occ.required_d2h_layers:
            return []
        if layer_name not in st.done_d2h_layers:
            if d2h_event is not None:
                assert d2h_event.recorded_seq >= 0, (
                    f"Unrecorded d2h_event {d2h_event.name!r} passed to RoomSlotGate"
                )
                st.d2h_events.append(d2h_event)
            st.done_d2h_layers.add(layer_name)
        return self._maybe_advance_room(rk, st)

    def mark_layer_attn_done(
        self, layer_name: str, attn_event: EventHandle | None
    ) -> list[LayerPrefetchAction]:
        actions: list[LayerPrefetchAction] = []
        actions.extend(
            self._unrotated_gate.mark_layer_attn_done(layer_name, attn_event)
        )

        room_keys = self._attn_layer_to_rooms.get(layer_name)
        if not room_keys:
            return actions

        for rk in room_keys:
            st = self._rooms.get(rk)
            if st is None or st.cursor >= len(st.occupants):
                continue
            cur_occ = st.occupants[st.cursor]
            if layer_name not in cur_occ.required_attn_layers:
                continue
            if layer_name not in st.done_attn_layers:
                if attn_event is not None:
                    assert attn_event.recorded_seq >= 0, (
                        f"Unrecorded attn_event {attn_event.name!r} passed to "
                        "RoomSlotGate"
                    )
                    st.attn_events.append(attn_event)
                st.done_attn_layers.add(layer_name)
            actions.extend(self._maybe_advance_room(rk, st))
        return actions

    def _maybe_advance_room(
        self, room_key: RoomKey, st: _RoomRuntimeState
    ) -> list[LayerPrefetchAction]:
        del room_key
        if st.cursor >= len(st.occupants):
            return []
        cur_occ = st.occupants[st.cursor]
        if not (
            cur_occ.required_d2h_layers.issubset(st.done_d2h_layers)
            and cur_occ.required_attn_layers.issubset(st.done_attn_layers)
        ):
            return []

        d2h_fences = tuple(st.d2h_events)
        h2d_fences = (*st.attn_events, *st.d2h_events)

        st.cursor += 1
        st.done_d2h_layers.clear()
        st.done_attn_layers.clear()
        st.d2h_events.clear()
        st.attn_events.clear()

        if st.cursor >= len(st.occupants):
            return []

        next_occ = st.occupants[st.cursor]
        if d2h_fences:
            for t_name in next_occ.target_layers:
                self._pending_write_waits[t_name] = d2h_fences

        return [
            LayerPrefetchAction(
                layer_names=next_occ.target_layers,
                h2d_wait_events=h2d_fences,
                foreground=False,
            )
        ]


__all__ = [
    "LayerPrefetchAction",
    "RoomKey",
    "RoomSlotGate",
    "SlidingWindowSlotGate",
    "SlotGate",
]
