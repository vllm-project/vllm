# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Event-fenced B-room HBM slot occupancy gate (`RoomSlotGate`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .mover import EventHandle

RoomKey = tuple[int, int]  # (group_id, physical_room_idx)


@dataclass(frozen=True, slots=True)
class LayerPrefetchAction:
    """Instruction to launch H2D prefetch for `layer_names` after `h2d_wait_events`."""

    layer_names: tuple[str, ...]
    h2d_wait_events: tuple[EventHandle, ...] = ()
    urgent: bool = False


class SlotGate:
    """Base slot gate interface."""

    def reset_step(self) -> None:
        raise NotImplementedError

    def initial_prefetch_actions(self) -> list[LayerPrefetchAction]:
        raise NotImplementedError

    def get_write_wait_events(self, layer_name: str) -> tuple[EventHandle, ...]:
        del layer_name
        return ()

    def get_room_h2d_wait_events(self, layer_name: str) -> tuple[EventHandle, ...]:
        del layer_name
        return ()

    def is_layer_room_active(self, layer_name: str) -> bool:
        del layer_name
        return True

    def mark_layer_d2h_done(
        self, layer_name: str, d2h_event: EventHandle | None
    ) -> list[LayerPrefetchAction]:
        del layer_name, d2h_event
        return []

    def mark_layer_attn_done(
        self, layer_name: str, attn_event: EventHandle | None
    ) -> list[LayerPrefetchAction]:
        del layer_name, attn_event
        return []


class SlidingWindowSlotGate(SlotGate):
    """Unrotated (`B = L`) lookahead prefetch gate."""

    def __init__(
        self, stream_units: Sequence[Sequence[str]], prefetch_window_layers: int
    ) -> None:
        self.stream_units = tuple(tuple(u) for u in stream_units if u)
        self.window = max(1, int(prefetch_window_layers))
        self._unit_by_last_layer = {
            unit[-1]: idx for idx, unit in enumerate(self.stream_units)
        }
        self._next_cursor = 0
        self._completed_units: set[int] = set()

    def reset_step(self) -> None:
        self._next_cursor = 0
        self._completed_units.clear()

    def initial_prefetch_actions(self) -> list[LayerPrefetchAction]:
        limit = min(len(self.stream_units), self.window)
        self._next_cursor = limit
        return [
            LayerPrefetchAction(self.stream_units[i], (), urgent=(i == 0))
            for i in range(limit)
        ]

    def mark_layer_attn_done(
        self, layer_name: str, attn_event: EventHandle | None
    ) -> list[LayerPrefetchAction]:
        u_idx = self._unit_by_last_layer.get(layer_name)
        if u_idx is None or u_idx in self._completed_units:
            return []
        self._completed_units.add(u_idx)
        if self._next_cursor >= len(self.stream_units):
            return []
        target = self.stream_units[self._next_cursor]
        self._next_cursor += 1
        waits = (attn_event,) if attn_event is not None else ()
        return [LayerPrefetchAction(target, waits, urgent=False)]


@dataclass(slots=True)
class _RoomOccupantSpec:
    room_key: RoomKey
    unit_idx: int
    target_layers: tuple[str, ...]
    required_attn_layers: frozenset[str]
    required_d2h_layers: frozenset[str]
    sub_order: int = 0


@dataclass(slots=True)
class _RoomRuntimeState:
    occupants: tuple[_RoomOccupantSpec, ...]
    cursor: int = 0
    done_d2h_layers: set[str] = field(default_factory=set)
    done_attn_layers: set[str] = field(default_factory=set)
    d2h_events: list[EventHandle] = field(default_factory=list)
    attn_events: list[EventHandle] = field(default_factory=list)


class RoomSlotGate(SlotGate):
    """Event-fenced `B`-room occupancy gate (`any_layerwise_reuse=True`)."""

    def __init__(
        self,
        stream_units: Sequence[Sequence[str]],
        layer_rooms: Mapping[str, RoomKey],
        prefetch_window_layers: int,
        shared_consumers_by_target: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self.stream_units = tuple(tuple(u) for u in stream_units if u)
        self.layer_rooms = dict(layer_rooms)
        self.prefetch_window_layers = max(1, int(prefetch_window_layers))
        self._layer_pos = {
            lname: (u_idx, sub_idx)
            for u_idx, unit in enumerate(self.stream_units)
            for sub_idx, lname in enumerate(unit)
        }
        consumers_map = shared_consumers_by_target or {}
        all_consumers = {c for cs in consumers_map.values() for c in cs}
        unrotated = [
            tuple(n for n in u if n not in self.layer_rooms and n not in all_consumers)
            for u in self.stream_units
        ]
        self._unrotated_gate = SlidingWindowSlotGate(
            [u for u in unrotated if u], self.prefetch_window_layers
        )

        occs_by_room: dict[RoomKey, list[_RoomOccupantSpec]] = {}
        self._attn_layer_to_rooms: dict[str, list[RoomKey]] = {}
        self._d2h_layer_to_room: dict[str, RoomKey] = {}
        self._layer_occ_pos: dict[str, tuple[RoomKey, int]] = {}

        for u_idx, unit in enumerate(self.stream_units):
            by_room: dict[RoomKey, list[str]] = {}
            first_sub: dict[RoomKey, int] = {}
            for sub_idx, lname in enumerate(unit):
                if (rk := self.layer_rooms.get(lname)) is not None:
                    by_room.setdefault(rk, []).append(lname)
                    first_sub.setdefault(rk, sub_idx)
            for rk, target_list in by_room.items():
                targets = tuple(target_list)
                req_attn = set(targets)
                for t_name in targets:
                    req_attn.update(consumers_map.get(t_name, ()))
                room_occs = occs_by_room.setdefault(rk, [])
                occ_idx = len(room_occs)
                room_occs.append(
                    _RoomOccupantSpec(
                        rk,
                        u_idx,
                        targets,
                        frozenset(req_attn),
                        frozenset(targets),
                        first_sub[rk],
                    )
                )
                for t_name in targets:
                    self._d2h_layer_to_room[t_name] = rk
                    self._layer_occ_pos[t_name] = (rk, occ_idx)
                for a_name in req_attn:
                    lst = self._attn_layer_to_rooms.setdefault(a_name, [])
                    if rk not in lst:
                        lst.append(rk)

        self._room_specs = {rk: tuple(occs) for rk, occs in occs_by_room.items()}
        self._rooms: dict[RoomKey, _RoomRuntimeState] = {}
        self._room_fences_by_layer: dict[str, tuple[EventHandle, ...]] = {}

    @property
    def num_physical_rooms(self) -> int:
        return len(self._room_specs)

    def active_occupant_layers(self, room_key: RoomKey) -> tuple[str, ...] | None:
        st = self._rooms.get(room_key)
        if st is None or st.cursor >= len(st.occupants):
            return None
        return st.occupants[st.cursor].target_layers

    def is_layer_room_active(self, layer_name: str) -> bool:
        rk = self.layer_rooms.get(layer_name)
        if rk is None:
            return True
        active = self.active_occupant_layers(rk)
        return active is not None and layer_name in active

    def reset_step(self) -> None:
        self._unrotated_gate.reset_step()
        self._rooms = {
            rk: _RoomRuntimeState(occupants=occs)
            for rk, occs in self._room_specs.items()
        }
        self._room_fences_by_layer.clear()

    def initial_prefetch_actions(self) -> list[LayerPrefetchAction]:
        candidates: list[tuple[int, int, int, RoomKey, tuple[str, ...]]] = [
            (
                st.occupants[0].unit_idx,
                st.occupants[0].sub_order,
                0,
                st.occupants[0].room_key,
                st.occupants[0].target_layers,
            )
            for st in self._rooms.values()
            if st.occupants
        ]
        for act in self._unrotated_gate.initial_prefetch_actions():
            if act.layer_names:
                u_idx, sub_idx = self._layer_pos.get(act.layer_names[0], (10**9, 0))
                candidates.append((u_idx, sub_idx, 1, (-1, -1), act.layer_names))
        candidates.sort(key=lambda item: item[:4])
        return [
            LayerPrefetchAction(names, (), urgent=(rank == 0 or u_idx == 0))
            for rank, (u_idx, _, _, _, names) in enumerate(candidates)
        ]

    def _ensure_room_ready(self, layer_name: str) -> None:
        occ_pos = self._layer_occ_pos.get(layer_name)
        if occ_pos is None:
            return
        rk, occ_idx = occ_pos
        st = self._rooms.get(rk)
        if st is not None and st.cursor < occ_idx:
            raise RuntimeError(
                f"Room {rk} busy with {st.occupants[st.cursor].target_layers}; "
                f"cannot write/load {layer_name!r}."
            )

    def get_write_wait_events(self, layer_name: str) -> tuple[EventHandle, ...]:
        self._ensure_room_ready(layer_name)
        return self._room_fences_by_layer.get(layer_name, ())

    def get_room_h2d_wait_events(self, layer_name: str) -> tuple[EventHandle, ...]:
        self._ensure_room_ready(layer_name)
        return self._room_fences_by_layer.get(layer_name, ())

    def mark_layer_d2h_done(
        self, layer_name: str, d2h_event: EventHandle | None
    ) -> list[LayerPrefetchAction]:
        rk = self._d2h_layer_to_room.get(layer_name)
        st = self._rooms.get(rk) if rk is not None else None
        if st is None or st.cursor >= len(st.occupants):
            return []
        cur_occ = st.occupants[st.cursor]
        if (
            layer_name in cur_occ.required_d2h_layers
            and layer_name not in st.done_d2h_layers
        ):
            if d2h_event is not None:
                assert d2h_event.recorded_seq >= 0
                st.d2h_events.append(d2h_event)
            st.done_d2h_layers.add(layer_name)
            return self._maybe_advance_room(st)
        return []

    def mark_layer_attn_done(
        self, layer_name: str, attn_event: EventHandle | None
    ) -> list[LayerPrefetchAction]:
        actions = list(
            self._unrotated_gate.mark_layer_attn_done(layer_name, attn_event)
        )
        for rk in self._attn_layer_to_rooms.get(layer_name, ()):
            st = self._rooms.get(rk)
            if st is None or st.cursor >= len(st.occupants):
                continue
            cur_occ = st.occupants[st.cursor]
            if (
                layer_name in cur_occ.required_attn_layers
                and layer_name not in st.done_attn_layers
            ):
                if attn_event is not None:
                    assert attn_event.recorded_seq >= 0
                    st.attn_events.append(attn_event)
                st.done_attn_layers.add(layer_name)
                actions.extend(self._maybe_advance_room(st))
        return actions

    def _maybe_advance_room(self, st: _RoomRuntimeState) -> list[LayerPrefetchAction]:
        if st.cursor >= len(st.occupants):
            return []
        cur = st.occupants[st.cursor]
        if not (
            cur.required_d2h_layers <= st.done_d2h_layers
            and cur.required_attn_layers <= st.done_attn_layers
        ):
            return []
        fences = (*st.attn_events, *st.d2h_events)
        st.cursor += 1
        st.done_d2h_layers.clear()
        st.done_attn_layers.clear()
        st.d2h_events.clear()
        st.attn_events.clear()
        if st.cursor >= len(st.occupants):
            return []
        nxt = st.occupants[st.cursor]
        if fences:
            for t_name in nxt.target_layers:
                self._room_fences_by_layer[t_name] = fences
        return [LayerPrefetchAction(nxt.target_layers, fences, urgent=False)]
