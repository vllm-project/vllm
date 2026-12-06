# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Module 1 (`PR-1`): Layerwise B-room HBM slot reuse scheduler & worker mixins."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger

from .ddr_pool import OffloadGroupRole
from .layerwise_builder import color_rotated_layers
from .slot_gate import RoomKey, RoomSlotGate

if TYPE_CHECKING:
    from .base_scheduler import BasePrefillOffloadScheduler
    from .base_worker import BasePrefillOffloadWorker

    _SchedBase = BasePrefillOffloadScheduler
    _WorkBase = BasePrefillOffloadWorker
else:
    _SchedBase = object
    _WorkBase = object

logger = init_logger(__name__)


class LayerReuseSchedulerMixin(_SchedBase):
    """Scheduler policy overrides when `B`-room HBM layerwise slot reuse is active."""

    def _should_disable_gpu_caching(self) -> bool:
        return super()._should_disable_gpu_caching() or bool(
            getattr(self.config, "any_layerwise_reuse", False)
        )

    def _should_include_max_tokens_in_reservation(self) -> bool:
        return super()._should_include_max_tokens_in_reservation() or bool(
            getattr(self.config, "any_layerwise_reuse", False)
        )

    def _should_retain_tail_blocks(self) -> bool:
        return super()._should_retain_tail_blocks() or bool(
            getattr(self.config, "any_layerwise_reuse", False)
        )

    def _should_save_every_step_tail(self, is_unfinished_chunk: bool) -> bool:
        return super()._should_save_every_step_tail(is_unfinished_chunk) or bool(
            getattr(self.config, "any_layerwise_reuse", False)
        )

    def _must_not_drop_on_exhaustion(self, is_unfinished_chunk: bool) -> bool:
        return super()._must_not_drop_on_exhaustion(is_unfinished_chunk) or bool(
            getattr(self.config, "any_layerwise_reuse", False)
        )

    def _is_group_rotated(self, group_id: int) -> bool:
        if super()._is_group_rotated(group_id):
            return True
        group = self.groups_by_id.get(group_id)
        rooms_fn = getattr(self.config, "rooms_for_role", None)
        if group is None or not callable(rooms_fn):
            return False
        return rooms_fn(group.role) is not None


class LayerReuseWorkerMixin(_WorkBase):
    """Worker room-coloring, `RoomSlotGate` wiring, and unhooked-occupant drain
    mixin.
    """

    def _init_worker_extensions(self) -> None:
        super()._init_worker_extensions()
        self.layer_rooms: dict[str, RoomKey] = {}

    def _should_rotate_indexers(
        self,
        raw_indexer_layers: list[str],
        phys_keys: dict[str, tuple[int, int]],
    ) -> bool:
        if super()._should_rotate_indexers(raw_indexer_layers, phys_keys):
            return True
        unique_idx_phys = {phys_keys[n] for n in raw_indexer_layers}
        return bool(
            getattr(self.config, "enable_indexer_layerwise_reuse", False)
            or len(unique_idx_phys) < len(raw_indexer_layers)
        )

    def _intra_unit_role_priority(self, role: OffloadGroupRole) -> int:
        if role == OffloadGroupRole.INDEXER:
            return 0
        if role == OffloadGroupRole.SLIDING_WINDOW:
            return 1 if getattr(self.config, "enable_swa_layerwise_reuse", False) else 2
        return 2

    def _setup_worker_extensions_on_register(
        self,
        relevant_tensors: dict[str, torch.Tensor],
        stream_layers_by_region: dict[
            tuple[int, OffloadGroupRole, tuple[int, int, int, bool]], list[str]
        ],
        phys_keys: dict[str, tuple[int, int]],
        reg_orders: dict[str, int],
    ) -> None:
        super()._setup_worker_extensions_on_register(
            relevant_tensors, stream_layers_by_region, phys_keys, reg_orders
        )
        self.layer_rooms.clear()

        next_room_idx_by_gid: dict[int, int] = defaultdict(int)
        for (gid, role, _), region_layers in stream_layers_by_region.items():
            ordered_role_layers = sorted(
                region_layers,
                key=lambda n: (self.layer_to_unit_idx[n], reg_orders[n]),
            )
            unique_phys: dict[tuple[int, int], int] = {}
            for n in ordered_role_layers:
                pk = phys_keys[n]
                if pk not in unique_phys:
                    unique_phys[pk] = len(unique_phys)

            rooms_fn = getattr(self.config, "rooms_for_role", None)
            target_rooms = rooms_fn(role) if callable(rooms_fn) else None
            if len(unique_phys) < len(ordered_role_layers):
                base = next_room_idx_by_gid[gid]
                for n in ordered_role_layers:
                    self.layer_rooms[n] = (gid, base + unique_phys[phys_keys[n]])
                next_room_idx_by_gid[gid] = base + len(unique_phys)
            elif target_rooms is not None:
                num_r, l2r = color_rotated_layers(
                    ordered_role_layers, target_rooms, self.shared_kv_layers
                )
                base = next_room_idx_by_gid[gid]
                for n in ordered_role_layers:
                    self.layer_rooms[n] = (gid, base + l2r[n])
                next_room_idx_by_gid[gid] = base + num_r

        if getattr(self.config, "any_layerwise_reuse", False) or self.layer_rooms:
            self.slot_gate = RoomSlotGate(
                stream_units=self.stream_units,
                layer_rooms=self.layer_rooms,
                prefetch_window_layers=self.config.prefetch_window_layers,
                shared_consumers_by_target=self.shared_consumers_by_target,
            )

    def _registration_summary_extra(self) -> list[str]:
        extra = list(super()._registration_summary_extra())
        extra.append(
            f"any_layerwise_reuse={getattr(self.config, 'any_layerwise_reuse', False)}"
        )
        extra.append(f"rotated_layers={len(self.layer_rooms)}")
        return extra

    def _teardown_worker_extensions(self) -> None:
        self.layer_rooms.clear()
        super()._teardown_worker_extensions()

    def _is_layer_room_active(self, layer_name: str) -> bool:
        """Return True unless `layer_name` belongs to a `RoomSlotGate` room held by an
        earlier layer.
        """
        if not isinstance(self.slot_gate, RoomSlotGate):
            return True
        rk = self.layer_rooms.get(layer_name)
        if rk is None:
            return True
        active = self.slot_gate.active_occupant_layers(rk)
        return active is not None and layer_name in active

    def _on_drain_occupant_iteration(self) -> None:
        pass

    def _force_drain_prior_occupant_if_needed(self, layer_name: str) -> None:
        """Safely drain an unhooked prior room occupant before `layer_name` touches
        its room.
        """
        if not isinstance(self.slot_gate, RoomSlotGate):
            return
        rk = self.layer_rooms.get(layer_name)
        if rk is None:
            return
        for _ in range(len(self.stream_units) + 1):
            active = self.slot_gate.active_occupant_layers(rk)
            if active is None or layer_name in active:
                break
            for prev_l in active:
                if prev_l not in self._waited_layers:
                    self.wait_for_layer_load(prev_l)
                if prev_l not in self._saved_layers:
                    self.save_kv_layer(prev_l)
                for c_name in self.shared_consumers_by_target.get(prev_l, ()):
                    if c_name not in self._consumer_attn_done:
                        self.save_kv_layer(c_name)
            self._on_drain_occupant_iteration()
            if self.slot_gate.active_occupant_layers(rk) == active:
                break

    def _before_layer_write_fence(self, layer_name: str) -> None:
        super()._before_layer_write_fence(layer_name)
        self._force_drain_prior_occupant_if_needed(layer_name)

    def _should_record_attn_event(self, layer_name: str) -> bool:
        if super()._should_record_attn_event(layer_name):
            return True
        return isinstance(self.slot_gate, RoomSlotGate) and (
            layer_name in self.shared_kv_layers or layer_name in self.layer_rooms
        )
