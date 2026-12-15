# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker handler for LayerwiseOffloadConnector (0 host syncs during forward)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import torch

from vllm.config.vllm import get_layers_from_vllm_config
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.math_utils import cdiv

from .builder import color_rotated_layers, resolve_shared_kv_layers
from .certification import certify_dense_layerwise_execution, extract_decoder_unit_key
from .config import LayerwiseOffloadConfig
from .ddr_arena import (
    DDRArena,
    DDRSizingPlan,
    OffloadGroupLayout,
    TPSyncContext,
    compute_ddr_sizing,
    resolve_tp_sync_context,
)
from .metadata import (
    GroupLoadPlan,
    LayerwiseOffloadMetadata,
    LayerwiseOffloadWorkerMetadata,
)
from .mover import (
    EventHandle,
    GPULayerTransferView,
    LayerBatchMover,
    StreamHandle,
    build_gpu_layer_view,
)
from .slot_gate import (
    LayerPrefetchAction,
    RoomKey,
    RoomSlotGate,
    SlidingWindowSlotGate,
    SlotGate,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.kv_cache_interface import KVCacheConfig


class LayerwiseOffloadWorker:
    """Worker-side layerwise H2D/D2H execution engine."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        config: LayerwiseOffloadConfig,
    ) -> None:
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.config = config

        self.device: torch.device | None = None
        self.sizing: DDRSizingPlan | None = None
        self.arena: DDRArena | None = None
        self.mover: LayerBatchMover | None = None
        self.slot_gate: SlotGate | None = None

        self.layer_views: dict[str, GPULayerTransferView] = {}
        self.layer_to_group: dict[str, OffloadGroupLayout] = {}
        self.shared_consumer_to_target: dict[str, str] = {}
        self.layer_rooms: dict[str, RoomKey] = {}
        self.stream_units: tuple[tuple[str, ...], ...] = ()

        self._meta: LayerwiseOffloadMetadata | None = None
        self._step_loads_started: bool = False
        self._prefetched_layers: set[str] = set()
        self._partial_h2d_events: dict[str, EventHandle] = {}
        self._layer_h2d_events: dict[str, list[EventHandle]] = {}
        self._early_saved_layers: set[str] = set()
        self._step_saved_layers: set[str] = set()
        self._registered_kv_caches: dict[str, torch.Tensor] = {}
        self._kv_unregistered: bool = False
        self._empty_kv_caches_registered: bool = False
        self._completed_commits: dict[int, int] = {}
        self._pending_d2h_commits: list[tuple[EventHandle, tuple[int, ...]]] = []
        self._last_step_d2h_event: EventHandle | None = None
        self._last_step_h2d_events: tuple[EventHandle, ...] = ()
        self._fenced_prev_d2h_on_compute: bool = False
        self._fenced_prev_h2d_on_compute: bool = False

    def _create_mover(self, device: torch.device) -> LayerBatchMover:
        return LayerBatchMover(device)

    def _get_tp_sync_context(self) -> TPSyncContext | None:
        if not self.config.share_tp_replicated_ddr:
            return None
        return resolve_tp_sync_context(self.vllm_config, shm_path=self.config.shm_path)

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        first_tensor = next(
            (t for t in kv_caches.values() if isinstance(t, torch.Tensor)), None
        )
        if not kv_caches or first_tensor is None:
            self._empty_kv_caches_registered = True
            return
        certify_dense_layerwise_execution(self.vllm_config)
        self._empty_kv_caches_registered = False

        pp_size = int(
            getattr(self.vllm_config.parallel_config, "pipeline_parallel_size", 1) or 1
        )
        shared_kv = resolve_shared_kv_layers(
            self.vllm_config,
            self.config,
            groups=(
                self.kv_cache_config.global_kv_cache_groups
                or self.kv_cache_config.kv_cache_groups
            ),
            kv_caches=kv_caches,
            groups_are_global=(
                bool(self.kv_cache_config.global_kv_cache_groups) or pp_size <= 1
            ),
        )
        new_shared = {c: t for c, t in shared_kv.items() if t in kv_caches}
        stage_targets = frozenset(
            lname for lname in kv_caches if lname not in new_shared
        )
        new_sizing = compute_ddr_sizing(
            self.vllm_config,
            self.kv_cache_config,
            self.config,
            stage_layers=stage_targets,
        )
        if self.arena is not None:
            self.unregister_kv_caches()
            self.arena.close()
            self.arena = None
        self.device = first_tensor.device
        self.shared_consumer_to_target = new_shared
        self.sizing = new_sizing
        self.arena = DDRArena(
            self.sizing,
            self.config,
            kv_caches,
            device=self.device,
            vllm_config=self.vllm_config,
            tp_sync=self._get_tp_sync_context(),
        )
        self._registered_kv_caches = dict(kv_caches)
        self._kv_unregistered = True
        try:
            self.mover = self._create_mover(self.device)
            self._bind_views_from_arena(self._registered_kv_caches)
        except Exception:
            self.mover = None
            self._clear_bound_views()
            if self.arena is not None:
                self.arena.close()
                self.arena = None
            self._registered_kv_caches.clear()
            self._kv_unregistered = False
            raise
        self._kv_unregistered = False

    def _bind_views_from_arena(self, kv_caches: dict[str, torch.Tensor]) -> None:
        assert self.sizing is not None and self.arena is not None
        consumers_by_target: dict[str, list[str]] = {}
        for c_name, t_name in self.shared_consumer_to_target.items():
            consumers_by_target.setdefault(t_name, []).append(c_name)
        self.layer_views.clear()
        self.layer_to_group.clear()
        self.layer_rooms.clear()

        next_extra_gid = (
            max((g.gpu_group_idx for g in self.sizing.groups), default=-1) + 1
        )
        live_attn = get_layers_from_vllm_config(
            self.vllm_config, cast(type[Any], AttentionLayerBase)
        )
        cache_cfg = getattr(self.vllm_config, "cache_config", None)
        layout_name = str(
            self.kv_cache_config.kv_cache_layout
            or (
                cache_cfg.get_resolved_kv_cache_layout().name
                if cache_cfg is not None
                and hasattr(cache_cfg, "get_resolved_kv_cache_layout")
                else "LBHNC"
            )
        )
        token_major = layout_name in ("LBNHC", "BLNHC")

        for grp in self.sizing.groups:
            target_names = [
                n for n in grp.layer_specs if n in self.arena.layers and n in kv_caches
            ]
            buckets: dict[tuple[Any, ...], list[str]] = {}
            for lname in target_names:
                self.layer_to_group[lname] = grp
                live_mod = live_attn.get(lname)
                live_kv = getattr(live_mod, "kv_cache", None) if live_mod else None
                if isinstance(live_kv, list | tuple) and live_kv:
                    live_kv = live_kv[0]
                self.layer_views[lname] = build_gpu_layer_view(
                    kv_caches[lname],
                    self.arena.layers[lname],
                    live_kv if isinstance(live_kv, torch.Tensor) else None,
                    token_major=token_major,
                )
                s = grp.layer_specs[lname]
                buckets.setdefault(
                    (
                        s.role,
                        s.page_size_bytes,
                        s.block_size,
                        s.num_heads,
                        s.num_states,
                        s.dtype,
                    ),
                    [],
                ).append(lname)

            used_primary = False
            for key, names in buckets.items():
                target_rooms = self.config.rooms_for_role(key[0])
                if target_rooms is None or not names:
                    continue
                room_gid = grp.gpu_group_idx if not used_primary else next_extra_gid
                if not used_primary:
                    used_primary = True
                else:
                    next_extra_gid += 1
                _, l2r = color_rotated_layers(
                    names,
                    target_rooms,
                    shared_kv_layers=self.shared_consumer_to_target,
                    independent_layers=self.config.independent_layers,
                )
                for lname, room_idx in l2r.items():
                    self.layer_rooms[lname] = (room_gid, room_idx)

        if self.config.any_layerwise_reuse:
            room_by_ptr: dict[tuple[int, int], RoomKey] = {}
            for lname in list(self.layer_rooms):
                t = kv_caches[lname]
                if t.numel() <= 0:
                    continue
                ptr_key = (self.layer_to_group[lname].gpu_group_idx, int(t.data_ptr()))
                if ptr_key in room_by_ptr:
                    self.layer_rooms[lname] = room_by_ptr[ptr_key]
                else:
                    room_by_ptr[ptr_key] = self.layer_rooms[lname]

        reg_order = [*self.layer_views.keys(), *self.shared_consumer_to_target.keys()]
        all_exec = [
            lname
            for _, _, lname in sorted(
                (extract_decoder_unit_key(n, idx), idx, n)
                for idx, n in enumerate(reg_order)
            )
        ]
        units_by_idx: dict[int, list[str]] = {}
        for idx, lname in enumerate(all_exec):
            u_idx, _ = extract_decoder_unit_key(lname, idx)
            units_by_idx.setdefault(u_idx, []).append(lname)
        self.stream_units = tuple(tuple(units_by_idx[k]) for k in sorted(units_by_idx))

        if self.config.any_layerwise_reuse and self.layer_rooms:
            self.slot_gate = RoomSlotGate(
                self.stream_units,
                self.layer_rooms,
                prefetch_window_layers=self.config.prefetch_window_layers,
                shared_consumers_by_target=consumers_by_target,
            )
        else:
            target_units = [
                tuple(n for n in u if n in self.layer_views) for u in self.stream_units
            ]
            self.slot_gate = SlidingWindowSlotGate(
                [u for u in target_units if u],
                prefetch_window_layers=self.config.prefetch_window_layers,
            )

    @property
    def num_ddr_blocks(self) -> int:
        if self.arena is None:
            raise RuntimeError("DDRArena has not been initialized yet.")
        return self.arena.num_ddr_blocks

    def _clear_bound_views(self) -> None:
        self.slot_gate = None
        self.layer_views.clear()
        self.layer_to_group.clear()
        self.layer_rooms.clear()

    def unregister_kv_caches(self) -> None:
        if self.mover is not None:
            self.mover.urgent_h2d_stream.synchronize()
            self.mover.bg_h2d_stream.synchronize()
            self.mover.d2h_stream.synchronize()
        self._drain_completed_d2h_commits()
        self._clear_bound_views()
        self._last_step_d2h_event = None
        self._last_step_h2d_events = ()
        self._fenced_prev_d2h_on_compute = False
        self._fenced_prev_h2d_on_compute = False
        if self.arena is not None:
            self._kv_unregistered = True

    def restore_kv_caches(self) -> None:
        if self._empty_kv_caches_registered and self.arena is None:
            return
        if self.arena is None or self.sizing is None or not self._registered_kv_caches:
            raise RuntimeError("Cannot restore KV caches before registration.")
        if not self._kv_unregistered:
            return
        if self.mover is None and self.device is not None:
            self.mover = self._create_mover(self.device)
        try:
            self._bind_views_from_arena(self._registered_kv_caches)
        except Exception:
            self._clear_bound_views()
            raise
        self._kv_unregistered = False

    def shutdown(self) -> None:
        self.unregister_kv_caches()
        self._kv_unregistered = False
        self._empty_kv_caches_registered = False
        self._registered_kv_caches.clear()
        self.mover = None
        if self.arena is not None:
            self.arena.close()
            self.arena = None

    def _capture_step_h2d_fence(self) -> None:
        if (
            self.mover is not None
            and self._step_loads_started
            and (self._layer_h2d_events or self._partial_h2d_events)
        ):
            self._last_step_h2d_events = (
                self.mover.urgent_h2d_stream.record_event("step_urgent_h2d_done"),
                self.mover.bg_h2d_stream.record_event("step_bg_h2d_done"),
            )
            self._fenced_prev_h2d_on_compute = False
            self._step_loads_started = False

    def _fence_compute_stream_on_prev_d2h(self) -> None:
        if self.mover is None:
            return
        if (
            self._last_step_d2h_event is not None
            and not self._fenced_prev_d2h_on_compute
        ):
            self.mover.current_compute_stream().wait_event(self._last_step_d2h_event)
            self._fenced_prev_d2h_on_compute = True
        if self._last_step_h2d_events and not self._fenced_prev_h2d_on_compute:
            self.mover.current_compute_stream().wait_events(self._last_step_h2d_events)
            self._fenced_prev_h2d_on_compute = True

    def _reset_step_state(self) -> None:
        self._step_loads_started = False
        self._prefetched_layers.clear()
        self._partial_h2d_events.clear()
        self._layer_h2d_events.clear()
        self._early_saved_layers.clear()
        self._step_saved_layers.clear()

    def handle_preemptions(self) -> None:
        self._fence_compute_stream_on_prev_d2h()

    def bind_connector_metadata(self, metadata: LayerwiseOffloadMetadata) -> None:
        self._capture_step_h2d_fence()
        self._meta = metadata
        self._reset_step_state()
        if self.slot_gate is not None:
            self.slot_gate.reset_step()
        self._fence_compute_stream_on_prev_d2h()
        if metadata.has_loads:
            self._ensure_initial_loads_started()

    def clear_connector_metadata(self) -> None:
        self._capture_step_h2d_fence()
        self._meta = None
        self._reset_step_state()

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        del forward_context, kwargs
        self._ensure_initial_loads_started()

    def _ensure_initial_loads_started(self) -> None:
        if self._step_loads_started or self._kv_unregistered:
            return
        self._step_loads_started = True
        if self._meta is None or self.slot_gate is None or self.mover is None:
            return
        compute_stream = self.mover.current_compute_stream()
        self._fence_compute_stream_on_prev_d2h()
        if not self._meta.has_loads:
            return
        compute_ev = compute_stream.record_event("step_pre_h2d")
        init_waits = (
            (compute_ev, self._last_step_d2h_event)
            if self._last_step_d2h_event is not None
            else (compute_ev,)
        )
        self.mover.urgent_h2d_stream.wait_events(init_waits)
        self.mover.bg_h2d_stream.wait_events(init_waits)
        for act in self.slot_gate.initial_prefetch_actions():
            self._dispatch_prefetch_action(act, extra_waits=init_waits)

    def _dispatch_prefetch_action(
        self,
        action: LayerPrefetchAction,
        *,
        extra_waits: Sequence[EventHandle] = (),
    ) -> None:
        if self._meta is None or self.mover is None:
            return
        waits = (*action.h2d_wait_events, *extra_waits)
        for lname in action.layer_names:
            if lname in self.layer_views:
                plan = self._meta.group_loads.get(
                    self.layer_to_group[lname].gpu_group_idx
                )
                if plan is not None and not plan.is_empty:
                    self._launch_layer_prefetch(
                        lname, plan, urgent=action.urgent, wait_events=waits
                    )

    @staticmethod
    def _token_to_state_ranges(
        view: GPULayerTransferView,
        token_ranges: Sequence[tuple[int, int, int, int]],
    ) -> list[tuple[int, int, int, int]]:
        if not token_ranges:
            return []
        tps, max_st = max(1, int(view.spec.tokens_per_state)), int(view.spec.num_states)
        return [
            (b0, b1, st0, st1)
            for b0, b1, tok0, tok1 in token_ranges
            if (st1 := min(max_st, cdiv(max(0, int(tok1)), tps)))
            > (st0 := max(0, int(tok0) // tps))
        ]

    def _ensure_partial_h2d(
        self, layer_name: str, plan: GroupLoadPlan, wait_events: Sequence[EventHandle]
    ) -> EventHandle | None:
        assert self.mover is not None
        if layer_name not in self._partial_h2d_events and (
            p_ranges := self._token_to_state_ranges(
                self.layer_views[layer_name], plan.partial_h2d_token_ranges
            )
        ):
            ev_p = self.mover.launch_state_range_transfer(
                self.layer_views[layer_name],
                p_ranges,
                is_h2d=True,
                urgent=True,
                wait_events=wait_events,
            )
            if ev_p is not None:
                self._partial_h2d_events[layer_name] = ev_p
                self._layer_h2d_events.setdefault(layer_name, []).append(ev_p)
        return self._partial_h2d_events.get(layer_name)

    def _launch_layer_prefetch(
        self,
        layer_name: str,
        plan: GroupLoadPlan,
        *,
        urgent: bool,
        wait_events: Sequence[EventHandle],
    ) -> None:
        assert self.mover is not None
        self._ensure_partial_h2d(layer_name, plan, wait_events)
        if layer_name in self._prefetched_layers or not plan.src_ddr_blocks:
            return
        ev_full = self.mover.launch_blocks_transfer(
            self.layer_views[layer_name],
            plan.src_ddr_blocks,
            plan.dst_gpu_blocks,
            is_h2d=True,
            urgent=urgent,
            wait_events=wait_events,
        )
        self._prefetched_layers.add(layer_name)
        if ev_full is not None:
            self._layer_h2d_events.setdefault(layer_name, []).append(ev_full)

    def wait_for_layer_write(self, layer_name: str) -> None:
        if (
            self._kv_unregistered
            or self._meta is None
            or self.mover is None
            or self.slot_gate is None
        ):
            return
        self._ensure_initial_loads_started()
        target = self.shared_consumer_to_target.get(layer_name, layer_name)
        compute_stream = self.mover.current_compute_stream()
        room_waits = self.slot_gate.get_write_wait_events(target)
        compute_stream.wait_events(room_waits)

        if target in self.layer_views:
            plan = self._meta.group_loads.get(self.layer_to_group[target].gpu_group_idx)
            if plan is not None and plan.partial_h2d_token_ranges:
                waits: Sequence[EventHandle] = (
                    (*room_waits, compute_stream.record_event(f"pre_partial:{target}"))
                    if target not in self._partial_h2d_events
                    else room_waits
                )
                if (p_ev := self._ensure_partial_h2d(target, plan, waits)) is not None:
                    compute_stream.wait_event(p_ev)

    def save_kv_layer_write(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        del kv_layer, attn_metadata, kwargs
        if (
            not self._kv_unregistered
            and layer_name not in self.shared_consumer_to_target
        ):
            self._launch_layer_d2h_if_needed(layer_name)
            self._early_saved_layers.add(layer_name)

    def wait_for_layer_load(self, layer_name: str) -> None:
        if (
            self._kv_unregistered
            or self._meta is None
            or self.mover is None
            or self.slot_gate is None
        ):
            return
        self._ensure_initial_loads_started()
        target = self.shared_consumer_to_target.get(layer_name, layer_name)
        compute_stream = self.mover.current_compute_stream()
        if target in self.layer_views and target not in self._prefetched_layers:
            self._launch_fallback_h2d(target, compute_stream)
        for ev in self._layer_h2d_events.get(target, ()):
            compute_stream.wait_event(ev)

    def _launch_fallback_h2d(self, target: str, compute_stream: StreamHandle) -> None:
        assert self._meta and self.mover and self.slot_gate
        plan = self._meta.group_loads.get(self.layer_to_group[target].gpu_group_idx)
        if plan is None or plan.is_empty:
            self._prefetched_layers.add(target)
            return
        room_waits = self.slot_gate.get_room_h2d_wait_events(target)
        pre_ev = compute_stream.record_event(f"fallback_pre_h2d:{target}")
        fb_waits = (
            (*room_waits, pre_ev, self._last_step_d2h_event)
            if self._last_step_d2h_event is not None
            else (*room_waits, pre_ev)
        )
        self._launch_layer_prefetch(target, plan, urgent=True, wait_events=fb_waits)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        del kv_layer, attn_metadata, kwargs
        if (
            self._kv_unregistered
            or self._meta is None
            or self.mover is None
            or self.slot_gate is None
        ):
            return
        if (
            layer_name not in self.shared_consumer_to_target
            and layer_name not in self._early_saved_layers
        ):
            self._launch_layer_d2h_if_needed(layer_name)
        attn_ev = self.mover.current_compute_stream().record_event(
            f"attn_done:{layer_name}"
        )
        for act in self.slot_gate.mark_layer_attn_done(layer_name, attn_ev):
            self._dispatch_prefetch_action(act)

    def _launch_layer_d2h_if_needed(self, layer_name: str) -> None:
        if (
            self._meta is None
            or self.mover is None
            or self.slot_gate is None
            or layer_name not in self.layer_views
        ):
            return
        save_plan = self._meta.group_saves.get(
            self.layer_to_group[layer_name].gpu_group_idx
        )
        self._step_saved_layers.add(layer_name)
        write_done_ev = self.mover.current_compute_stream().record_event(
            f"kv_write_done:{layer_name}"
        )
        last_d2h_ev: EventHandle | None = None
        is_writer = (
            self.arena.layers[layer_name].is_d2h_writer
            if self.arena is not None and layer_name in self.arena.layers
            else True
        )
        if is_writer and save_plan is not None and not save_plan.is_empty:
            view = self.layer_views[layer_name]
            d2h_waits = (*self._last_step_h2d_events, write_done_ev)
            if save_plan.src_gpu_blocks:
                last_d2h_ev = self.mover.launch_blocks_transfer(
                    view,
                    save_plan.src_gpu_blocks,
                    save_plan.dst_ddr_blocks,
                    is_h2d=False,
                    wait_events=d2h_waits,
                )
            if (
                p_ranges := self._token_to_state_ranges(
                    view, save_plan.partial_d2h_token_ranges
                )
            ) and (
                ev_p := self.mover.launch_state_range_transfer(
                    view, p_ranges, is_h2d=False, wait_events=d2h_waits
                )
            ) is not None:
                last_d2h_ev = ev_p

        gate_ev = last_d2h_ev if last_d2h_ev is not None else write_done_ev
        for act in self.slot_gate.mark_layer_d2h_done(layer_name, gate_ev):
            self._dispatch_prefetch_action(act)

    def _drain_completed_d2h_commits(self) -> None:
        if not self._pending_d2h_commits:
            return
        still_pending: list[tuple[EventHandle, tuple[int, ...]]] = []
        for ev, cids in self._pending_d2h_commits:
            if ev.query():
                for cid in cids:
                    self._completed_commits[cid] = 1
            else:
                still_pending.append((ev, cids))
        self._pending_d2h_commits = still_pending

    def _sync_d2h_and_drain_commits(self, commit_ids: Sequence[int] = ()) -> None:
        if self.mover is not None:
            with gpu_sync_allowed():
                self.mover.d2h_stream.synchronize()
        self._last_step_d2h_event = None
        self._fenced_prev_d2h_on_compute = False
        for _, cids in self._pending_d2h_commits:
            for cid in cids:
                self._completed_commits[cid] = 1
        self._pending_d2h_commits.clear()
        for cid in commit_ids:
            self._completed_commits[cid] = 1

    def wait_for_save(self) -> None:
        self._capture_step_h2d_fence()
        self._drain_completed_d2h_commits()
        if self._meta is None:
            return
        if (self._meta.has_saves or self._meta.has_loads) and (
            self._kv_unregistered
            or (not self._registered_kv_caches and not self._empty_kv_caches_registered)
        ):
            raise RuntimeError("Cannot execute KV transfers while unregistered.")
        shared_active = bool(
            self.arena is not None and self.arena.has_collective_shared_groups
        )
        if not self._meta.has_saves:
            if shared_active and self._meta.has_loads:
                if self.mover is not None:
                    with gpu_sync_allowed():
                        self.mover.urgent_h2d_stream.synchronize()
                        self.mover.bg_h2d_stream.synchronize()
                assert self.arena is not None
                self.arena.sync_shared_step()
            return
        commit_ids = tuple(
            sorted(
                {
                    sp.commit_id
                    for sp in self._meta.group_saves.values()
                    if sp.commit_id >= 0
                }
            )
        )
        if not self.layer_views:
            for cid in commit_ids:
                self._completed_commits[cid] = 1
            return
        if self.mover is None:
            return
        local_save_layers = [
            lname
            for lname, grp in self.layer_to_group.items()
            if (sp := self._meta.group_saves.get(grp.gpu_group_idx)) is not None
            and not sp.is_empty
        ]
        if missing := sorted(set(local_save_layers) - self._step_saved_layers):
            raise RuntimeError(f"Missing executed D2H save for layers {missing}.")
        shared_saves = bool(
            self.arena is not None
            and self.arena.has_collective_shared_saves(self._meta.group_saves)
        )
        if shared_saves or (shared_active and self._meta.has_loads):
            if self._meta.has_loads:
                with gpu_sync_allowed():
                    self.mover.urgent_h2d_stream.synchronize()
                    self.mover.bg_h2d_stream.synchronize()
            self._sync_d2h_and_drain_commits()
            assert self.arena is not None
            self.arena.sync_shared_step()
            for cid in commit_ids:
                self._completed_commits[cid] = 1
        elif self.config.sync_d2h_on_step_end:
            self._sync_d2h_and_drain_commits(commit_ids)
        else:
            ev = self.mover.d2h_stream.record_event(
                f"step_d2h_commit:{self._meta.step_seq}"
            )
            self._last_step_d2h_event = ev
            self._fenced_prev_d2h_on_compute = False
            if commit_ids:
                if ev.query():
                    for cid in commit_ids:
                        self._completed_commits[cid] = 1
                else:
                    self._pending_d2h_commits.append((ev, commit_ids))

    def build_connector_worker_meta(self) -> LayerwiseOffloadWorkerMetadata | None:
        self._drain_completed_d2h_commits()
        if not self._completed_commits:
            return None
        commits = dict(self._completed_commits)
        self._completed_commits.clear()
        return LayerwiseOffloadWorkerMetadata(completed_commits=commits)
