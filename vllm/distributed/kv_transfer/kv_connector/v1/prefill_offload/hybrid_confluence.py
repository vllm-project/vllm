# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Module 3 (`PR-3`): Hybrid early/late-bus confluence of LayerReuse + SparseLoad."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .base_gate import LayerPrefetchAction
from .ddr_pool import OffloadGroupRole
from .layer_reuse import LayerReuseSchedulerMixin, LayerReuseWorkerMixin
from .metadata import GroupLoadPlan
from .mover import EventHandle, StreamHandle
from .route_selector import RouteSelector
from .sparse_load import SparseLoadSchedulerMixin, SparseLoadWorkerMixin
from .sparse_topology import LayerSparseBinding, SparseBusKind


class HybridConfluenceSchedulerMixin(
    LayerReuseSchedulerMixin, SparseLoadSchedulerMixin
):
    """Scheduler confluence mixin wiring `RouteSelector` over `LayerReuse` +
    `SparseLoad`.
    """

    def _init_scheduler_extensions(self) -> None:
        super()._init_scheduler_extensions()
        self.route_selector = RouteSelector(self.config)  # type: ignore[arg-type]
        has_main = any(g.role == OffloadGroupRole.MAIN for g in self.offload_groups)
        has_swa = any(
            g.role == OffloadGroupRole.SLIDING_WINDOW for g in self.offload_groups
        )
        self._default_route_tag_role = (
            OffloadGroupRole.SLIDING_WINDOW
            if (not has_main and has_swa)
            else OffloadGroupRole.MAIN
        )

    def _should_decide_request_sparse(
        self, h_toks: int, q_toks: int, group_role: OffloadGroupRole
    ) -> bool:
        dec = self.route_selector.select_request_route(
            h_toks, q_toks, group_role=group_role
        )
        return not dec.force_full_load

    def _select_req_step_route_tag(self, h_toks: int, q_toks: int) -> str:
        return self.route_selector.select_request_route(
            h_toks, q_toks, group_role=self._default_route_tag_role
        ).kind.value


class HybridConfluenceWorkerMixin(LayerReuseWorkerMixin, SparseLoadWorkerMixin):
    """Worker confluence mixin resolving `RoomSlotGate` x `SparseLoad` interactions.

    Handles:
    1. `Delta >= B` room-fenced deferred sparse loads (`_deferred_sparse_loads`):
       queues `state_mask` when a lookahead consumer's physical room is still
       occupied by an earlier layer and dispatches it the instant `RoomSlotGate`
       promotes that consumer to head occupant.
    2. `B_idx` / `B_swa` anti-priority-inversion (`_pending_post_topk_actions`):
       defers next-occupant background H2D actions emitted at `save_kv_layer`
       until the current unit's urgent foreground `SPARSE_LATE` load submits on
       `on_indexer_topk_ready`.
    """

    def _init_worker_extensions(self) -> None:
        super()._init_worker_extensions()
        self._deferred_sparse_loads: dict[str, tuple[torch.Tensor, bool]] = {}
        self._pending_post_topk_actions: dict[str, list[LayerPrefetchAction]] = {}

    def _teardown_worker_extensions(self) -> None:
        self._deferred_sparse_loads.clear()
        self._pending_post_topk_actions.clear()
        super()._teardown_worker_extensions()

    def _reset_extension_step_tracking(self) -> None:
        self._deferred_sparse_loads.clear()
        self._pending_post_topk_actions.clear()
        super()._reset_extension_step_tracking()

    def _can_launch_sparse_for_consumer_now(
        self,
        consumer_layer: str,
        state_mask: torch.Tensor,
        is_late_bus: bool,
    ) -> bool:
        if not self._is_layer_room_active(consumer_layer):
            self._deferred_sparse_loads[consumer_layer] = (state_mask, is_late_bus)
            return False
        return True

    def _apply_single_prefetch_layer(
        self,
        lname: str,
        plan: GroupLoadPlan,
        *,
        foreground: bool,
        first_waits: tuple[EventHandle, ...],
    ) -> tuple[EventHandle, ...]:
        queued_sparse = self._deferred_sparse_loads.pop(lname, None)
        if queued_sparse is not None:
            assert self.mover is not None
            state_mask, is_late_bus = queued_sparse
            ev_early = self._launch_early_dense_subset_h2d(
                lname, foreground=foreground, wait_events=first_waits
            )
            if ev_early is not None:
                first_waits = ()
            room_waits = self._pending_room_h2d_waits.pop(lname, ())
            ev_sp = self.mover.launch_sparse_h2d(
                self.layer_views[lname],
                src_ddr_blocks=plan.src_ddr_blocks,
                dst_gpu_blocks=plan.dst_gpu_blocks,
                state_mask=state_mask,
                foreground=(is_late_bus or foreground),
                wait_events=(*room_waits, *first_waits),
            )
            self._prefetched_layers.add(lname)
            self._h2d_events[lname] = ev_sp
            return ()
        return super()._apply_single_prefetch_layer(
            lname, plan, foreground=foreground, first_waits=first_waits
        )

    def _ensure_fallback_h2d_launched(
        self, layer_name: str, compute_stream: StreamHandle
    ) -> None:
        queued_sparse = self._deferred_sparse_loads.pop(layer_name, None)
        if queued_sparse is not None and layer_name not in self._prefetched_layers:
            assert self._meta is not None and self.mover is not None
            state_mask, _ = queued_sparse
            group = self.layer_to_group[layer_name]
            plan = self._meta.group_loads.get(group.group_id)
            if plan is not None and plan.src_ddr_blocks:
                mid_fwd_ev = compute_stream.record_event(
                    f"mid_forward_sparse_ready:{layer_name}"
                )
                if layer_name not in self._early_dense_prefetched_layers:
                    self._launch_early_dense_subset_h2d(
                        layer_name, foreground=True, wait_event=mid_fwd_ev
                    )
                room_waits = self._pending_room_h2d_waits.pop(layer_name, ())
                ev_sp = self.mover.launch_sparse_h2d(
                    self.layer_views[layer_name],
                    src_ddr_blocks=plan.src_ddr_blocks,
                    dst_gpu_blocks=plan.dst_gpu_blocks,
                    state_mask=state_mask,
                    foreground=True,
                    wait_event=mid_fwd_ev,
                    wait_events=room_waits,
                )
                self._prefetched_layers.add(layer_name)
                self._h2d_events[layer_name] = ev_sp

        super()._ensure_fallback_h2d_launched(layer_name, compute_stream)
        self._flush_pending_post_topk_actions(
            only_resolved=True,
            current_unit_idx=self.layer_to_unit_idx.get(layer_name),
        )

    def _has_unprefetched_sparse_late_consumer(self, producer_layer: str) -> bool:
        """Return True when `producer_layer` (or its unit's sibling aux/tail cache)
        still owes a `SPARSE_LATE` H2D.
        """
        if (
            self._meta is None
            or not self._meta.has_loads
            or not getattr(self.config, "enable_sparse_load", False)
        ):
            return False
        target_layer = self.shared_kv_layers.get(producer_layer, producer_layer)
        view = self.layer_views.get(target_layer)
        if view is not None and view.spec.role == OffloadGroupRole.MAIN:
            return False

        candidate_bindings: list[LayerSparseBinding] = list(
            self.sparse_topology.get_consumers_for_indexer(target_layer)
        )
        u_idx = self.layer_to_unit_idx.get(target_layer)
        if u_idx is not None and 0 <= u_idx < len(self.stream_units):
            for sib in self.stream_units[u_idx]:
                b_sib = self.sparse_topology.get_binding(sib)
                if b_sib is not None and b_sib not in candidate_bindings:
                    candidate_bindings.append(b_sib)

        for b in candidate_bindings:
            if b.bus_kind != SparseBusKind.SPARSE_LATE:
                continue
            c_name = b.consumer_layer
            if (
                c_name not in self.layer_views
                or c_name in self._prefetched_layers
                or c_name in self._deferred_sparse_loads
            ):
                continue
            group = self.layer_to_group[c_name]
            plan = self._meta.group_loads.get(group.group_id)
            if (
                plan is not None
                and self._should_defer_for_sparse(c_name, plan) is not None
            ):
                return True
        return False

    def _dispatch_gate_actions(
        self, layer_name: str, actions: Sequence[LayerPrefetchAction]
    ) -> None:
        if not actions:
            return
        if self._has_unprefetched_sparse_late_consumer(layer_name):
            self._pending_post_topk_actions.setdefault(layer_name, []).extend(actions)
            return
        self._apply_prefetch_actions(actions)

    def _flush_pending_post_topk_actions(
        self,
        producer_layer: str | None = None,
        *,
        only_resolved: bool = False,
        current_unit_idx: int | None = None,
    ) -> None:
        if not self._pending_post_topk_actions:
            return
        if producer_layer is not None:
            candidate_keys = [producer_layer]
            u_idx = self.layer_to_unit_idx.get(producer_layer)
            if u_idx is not None and 0 <= u_idx < len(self.stream_units):
                for sib in self.stream_units[u_idx]:
                    if sib in self._pending_post_topk_actions and sib != producer_layer:
                        candidate_keys.append(sib)
        else:
            candidate_keys = list(self._pending_post_topk_actions.keys())

        merged: list[LayerPrefetchAction] = []
        for k in candidate_keys:
            if only_resolved:
                u_k = self.layer_to_unit_idx.get(self.shared_kv_layers.get(k, k))
                unit_already_passed = (
                    current_unit_idx is not None
                    and u_k is not None
                    and u_k < current_unit_idx
                )
                if (
                    not unit_already_passed
                    and self._has_unprefetched_sparse_late_consumer(k)
                ):
                    continue
            queued = self._pending_post_topk_actions.pop(k, None)
            if queued:
                merged.extend(queued)
        if merged:
            self._apply_prefetch_actions(merged)

    def _on_after_topk_ready_dispatch(self, producer_layer: str) -> None:
        self._flush_pending_post_topk_actions(producer_layer, only_resolved=True)

    def _on_drain_occupant_iteration(self) -> None:
        self._flush_pending_post_topk_actions(only_resolved=True)

    def _flush_extension_before_sync(self) -> None:
        self._flush_pending_post_topk_actions()
        super()._flush_extension_before_sync()


__all__ = [
    "HybridConfluenceSchedulerMixin",
    "HybridConfluenceWorkerMixin",
]
