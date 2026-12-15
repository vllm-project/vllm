# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker handler for LayerwiseOffloadConnector (0 host syncs during forward)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch

from vllm.config.vllm import get_layers_from_vllm_config
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.math_utils import cdiv

from .builder import color_rotated_layers, resolve_shared_kv_layers
from .certification import (
    certify_dense_layerwise_execution,
    certify_sparse_partial_residency,
    extract_decoder_unit_key,
)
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
    RequestLoadSpan,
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
from .sparse_mask import (
    MaskBufferSlot,
    SparseMaskBufferPool,
    async_upload_1d_ints,
    fill_mandatory_spans_i32,
    scatter_topk_to_bitmap_i32,
)
from .sparse_mover import SparseLayerMover
from .sparse_topology import (
    SparseBusKind,
    SparseConsumerBinding,
    SparseTopology,
    TopKIndexSemantics,
    build_sparse_topology,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.kv_cache_interface import KVCacheConfig

_RETAINED_PINNED_ARENAS: list[DDRArena] = []


@dataclass(slots=True)
class _DeferredSparseBundle:
    src_ddr_blocks: list[int]
    dst_gpu_blocks: list[int]
    state_mask: torch.Tensor
    mask_slot: MaskBufferSlot
    mask_ready_ev: EventHandle
    is_late_bus: bool
    preuploaded_blocks: tuple[torch.Tensor, torch.Tensor] | None = None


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
        self._init_sizing: DDRSizingPlan = compute_ddr_sizing(
            vllm_config, kv_cache_config, config
        )

        self.device: torch.device | None = None
        self.sizing: DDRSizingPlan | None = None
        self.arena: DDRArena | None = None
        self.mover: LayerBatchMover | None = None
        self.slot_gate: SlotGate | None = None

        self.layer_views: dict[str, GPULayerTransferView] = {}
        self.layer_to_group: dict[str, OffloadGroupLayout] = {}
        self.shared_consumer_to_target: dict[str, str] = {}
        self._consumers_by_target: dict[str, tuple[str, ...]] = {}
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

        self.sparse_topology = SparseTopology(by_producer={}, by_consumer={})
        self.sparse_mover: SparseLayerMover | None = None
        self.mask_pool: SparseMaskBufferPool | None = None
        self._step_batch_req_ids: list[str] | None = None
        self._initial_step_waits: tuple[EventHandle, ...] = ()
        self._full_partition_launched: set[str] = set()
        self._room_ready_waits: dict[str, tuple[EventHandle, ...]] = {}
        self._deferred_sparse_loads: dict[str, _DeferredSparseBundle] = {}
        self._hole_unsafe_consumers: set[str] = set()
        self._step_row_to_span_cache: dict[
            tuple[int, int, int | None, int, int], torch.Tensor | None
        ] = {}
        self._step_sparse_block_tensors: dict[
            int, tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._nixl_dram_export_bound: bool = bool(config.has_nixl_dram_export_sibling)
        self._retained_for_peer_registration: bool = False
        if config.has_nixl_dram_export_sibling:
            self.validate_nixl_dram_export()

    def _create_mover(self, device: torch.device) -> LayerBatchMover:
        return LayerBatchMover(device)

    def _get_tp_sync_context(self) -> TPSyncContext | None:
        if not self.config.share_tp_replicated_ddr:
            return None
        return resolve_tp_sync_context(self.vllm_config, shm_path=self.config.shm_path)

    def _is_token_major_layout(self) -> bool:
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
        return layout_name in ("LBNHC", "BLNHC")

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        first_tensor = next(
            (t for t in kv_caches.values() if isinstance(t, torch.Tensor)), None
        )
        if not kv_caches or first_tensor is None:
            self._empty_kv_caches_registered = True
            return
        if self._retained_for_peer_registration and self.arena is not None:
            raise RuntimeError(
                "Cannot replace DDRArena while a paired RDMA peer retains live "
                "memory registrations on the existing Host DRAM backing."
            )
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
            reserve_export_null_row=self._nixl_dram_export_bound,
            token_major=self._is_token_major_layout(),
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
        self._retained_for_peer_registration = False

    def _bind_views_from_arena(self, kv_caches: dict[str, torch.Tensor]) -> None:
        assert self.sizing is not None and self.arena is not None
        consumers_by_target: dict[str, list[str]] = {}
        for c_name, t_name in self.shared_consumer_to_target.items():
            consumers_by_target.setdefault(t_name, []).append(c_name)
        self._consumers_by_target = {
            t_name: tuple(sorted(cs)) for t_name, cs in consumers_by_target.items()
        }
        self.layer_views.clear()
        self.layer_to_group.clear()
        self.layer_rooms.clear()

        next_extra_gid = (
            max((g.gpu_group_idx for g in self.sizing.groups), default=-1) + 1
        )
        live_attn = get_layers_from_vllm_config(
            self.vllm_config, cast(type[Any], AttentionLayerBase)
        )
        token_major = self._is_token_major_layout()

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

        self.sparse_topology = build_sparse_topology(
            self.vllm_config, kv_caches, self.config, self.shared_consumer_to_target
        )
        if (
            self.config.enable_sparse_load
            and not self.sparse_topology.is_empty
            and self.device is not None
            and self.mover is not None
        ):
            readers = tuple(
                dict.fromkeys(
                    r
                    for c_name in self.sparse_topology.by_consumer
                    for r in (c_name, *self._consumers_by_target.get(c_name, ()))
                )
            )
            certify_sparse_partial_residency(self.vllm_config, readers)
            self.sparse_mover = SparseLayerMover(self.mover)
            self.mask_pool = SparseMaskBufferPool(
                self.device, ring_size=max(8, len(self.sparse_topology.by_producer) * 3)
            )
        else:
            if self.sparse_mover is not None:
                self.sparse_mover.clear_cache()
            self.sparse_mover = None
            self.mask_pool = None
        if self._nixl_dram_export_bound:
            self.validate_nixl_dram_export()

    def validate_nixl_dram_export(self) -> None:
        self._nixl_dram_export_bound = True
        if not self.config.sync_d2h_on_dram_export:
            raise ValueError("DRAM export requires sync_d2h_on_dram_export=True.")
        if not self.config.strict_admission_backpressure:
            raise ValueError("DRAM export requires strict_admission_backpressure=True.")
        from vllm.distributed.kv_transfer.kv_checksum.checksum import (
            kv_checksum_enabled,
        )

        parent_ktc = getattr(self.vllm_config, "_parent_kv_transfer_config", None)
        if kv_checksum_enabled(self.vllm_config) or bool(
            getattr(parent_ktc, "enable_kv_checksum", False)
        ):
            raise ValueError("DRAM export is incompatible with VLLM_KV_CHECKSUM.")
        sizing = self.sizing or self._init_sizing
        if sizing.has_unoffloaded_mamba:
            raise ValueError("DRAM export does not support unoffloaded Mamba state.")
        if split := sorted(
            lname
            for lname, v in self.layer_views.items()
            if v.kernel_split_ratio > 1 or v.kernel_block_stride > 1
        ):
            raise ValueError(
                f"DRAM export does not support sub-block kernel splitting on {split}."
            )
        gapped: list[str] = []
        for lname, v in self.layer_views.items():
            pad_b = (
                int(v.ddr_pad_view_2d.shape[1]) if v.ddr_pad_view_2d is not None else 0
            )
            covered = v.spec.page_size_bytes - pad_b
            if covered <= 0:
                continue
            page_base = (
                int(self.arena.layers[lname].page_view_2d.data_ptr())
                if self.arena is not None and lname in self.arena.layers
                else min(int(pp.ddr_view_4d.data_ptr()) for pp in v.planes)
            )
            ivs: list[tuple[int, int]] = []
            for pp in v.planes:
                d_4d = pp.ddr_view_4d
                rel = int(d_4d.data_ptr()) - page_base
                h_c, s_c, p_b = (
                    int(d_4d.shape[1]),
                    int(d_4d.shape[2]),
                    int(d_4d.shape[3]),
                )
                st_h, st_s = int(d_4d.stride(1)), int(d_4d.stride(2))
                if h_c <= 0 or s_c <= 0 or p_b <= 0:
                    continue
                if st_s == p_b:
                    for h_i in range(h_c):
                        off = rel + h_i * st_h
                        ivs.append((off, off + s_c * p_b))
                else:
                    for h_i in range(h_c):
                        for s_i in range(s_c):
                            off = rel + h_i * st_h + s_i * st_s
                            ivs.append((off, off + p_b))
            ivs.sort()
            merged: list[tuple[int, int]] = []
            overlap = False
            for lo, hi in ivs:
                if not merged:
                    merged.append((lo, hi))
                elif lo == merged[-1][1]:
                    merged[-1] = (merged[-1][0], hi)
                elif lo < merged[-1][1]:
                    overlap = True
                    break
                else:
                    merged.append((lo, hi))
            if overlap or merged != [(0, covered)]:
                gapped.append(lname)
        if gapped:
            raise ValueError(
                f"DRAM export does not support gapped intra-page strides on {gapped}."
            )

    @property
    def num_ddr_blocks(self) -> int:
        return (
            self.arena.num_ddr_blocks
            if self.arena is not None
            else self._init_sizing.num_ddr_blocks
        )

    @property
    def num_export_blocks(self) -> int:
        if self.arena is not None:
            return self.arena.num_export_blocks
        return self._init_sizing.num_ddr_blocks + (
            1 if self._nixl_dram_export_bound else 0
        )

    def get_dram_export_kv_caches(self) -> dict[str, torch.Tensor]:
        if self.arena is None:
            raise RuntimeError("DDRArena has not been initialized yet.")
        return {lname: buf.export_view for lname, buf in self.arena.layers.items()}

    def _release_unconsumed_deferred_sparse(self) -> None:
        for bundle in self._deferred_sparse_loads.values():
            SparseMaskBufferPool.release_consumer(bundle.mask_slot, None)
        self._deferred_sparse_loads.clear()

    def _clear_bound_views(self) -> None:
        self._release_unconsumed_deferred_sparse()
        self.sparse_topology = SparseTopology(by_producer={}, by_consumer={})
        if self.sparse_mover is not None:
            self.sparse_mover.clear_cache()
        self.sparse_mover = None
        self.mask_pool = None
        self.slot_gate = None
        self.layer_views.clear()
        self.layer_to_group.clear()
        self.layer_rooms.clear()
        self._consumers_by_target.clear()

    def unregister_kv_caches(self) -> None:
        if self.mover is not None:
            self.mover.urgent_h2d_stream.synchronize()
            self.mover.bg_h2d_stream.synchronize()
            self.mover.d2h_stream.synchronize()
        if self.sparse_mover is not None:
            self.sparse_mover.flush_stats()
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
        self.clear_retained_peer_registration()

    def suspend_for_retained_peer_registration(self) -> None:
        self.unregister_kv_caches()
        if self.arena is not None:
            self._retained_for_peer_registration = True
            if self.arena not in _RETAINED_PINNED_ARENAS:
                _RETAINED_PINNED_ARENAS.append(self.arena)

    def clear_retained_peer_registration(self) -> None:
        self._retained_for_peer_registration = False
        if self.arena is not None and self.arena in _RETAINED_PINNED_ARENAS:
            _RETAINED_PINNED_ARENAS.remove(self.arena)

    def shutdown(self) -> None:
        self.unregister_kv_caches()
        if self._retained_for_peer_registration:
            return
        self.clear_retained_peer_registration()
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
        self._release_unconsumed_deferred_sparse()
        self._step_loads_started = False
        self._prefetched_layers.clear()
        self._partial_h2d_events.clear()
        self._layer_h2d_events.clear()
        self._early_saved_layers.clear()
        self._step_saved_layers.clear()
        self._step_batch_req_ids = None
        self._initial_step_waits = ()
        self._full_partition_launched.clear()
        self._room_ready_waits.clear()
        self._hole_unsafe_consumers.clear()
        self._step_row_to_span_cache.clear()
        self._step_sparse_block_tensors.clear()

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
        del forward_context
        raw_req_ids = kwargs.get("request_ids")
        if (
            not self._step_saved_layers
            and isinstance(raw_req_ids, Sequence)
            and not isinstance(raw_req_ids, str | bytes)
        ):
            self._step_batch_req_ids = [r for r in raw_req_ids if isinstance(r, str)]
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
        self._initial_step_waits = init_waits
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
        if self._try_defer_or_partition_sparse_h2d(
            layer_name, plan, urgent=urgent, wait_events=wait_events
        ):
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

    @staticmethod
    def _partition_plan_pages(
        plan: GroupLoadPlan,
    ) -> tuple[
        list[int],
        list[int],
        list[int],
        list[int],
        list[tuple[RequestLoadSpan, int]],
    ]:
        if not plan.request_spans:
            return list(plan.src_ddr_blocks), list(plan.dst_gpu_blocks), [], [], []
        full_src: list[int] = []
        full_dst: list[int] = []
        sp_src: list[int] = []
        sp_dst: list[int] = []
        sp_spans: list[tuple[RequestLoadSpan, int]] = []
        for sp in plan.request_spans:
            s_sl = plan.src_ddr_blocks[sp.start_page : sp.end_page]
            d_sl = plan.dst_gpu_blocks[sp.start_page : sp.end_page]
            if sp.force_full:
                full_src.extend(s_sl)
                full_dst.extend(d_sl)
            else:
                sp_spans.append((sp, len(sp_src)))
                sp_src.extend(s_sl)
                sp_dst.extend(d_sl)
        return full_src, full_dst, sp_src, sp_dst, sp_spans

    def _launch_full_partition_if_needed(
        self,
        layer_name: str,
        full_src: Sequence[int],
        full_dst: Sequence[int],
        *,
        urgent: bool,
        wait_events: Sequence[EventHandle],
    ) -> None:
        assert self.mover is not None
        if not full_src or layer_name in self._full_partition_launched:
            return
        ev = self.mover.launch_blocks_transfer(
            self.layer_views[layer_name],
            full_src,
            full_dst,
            is_h2d=True,
            urgent=urgent,
            wait_events=wait_events,
        )
        self._full_partition_launched.add(layer_name)
        if ev is not None:
            self._layer_h2d_events.setdefault(layer_name, []).append(ev)

    def _launch_sparse_for_consumer(
        self,
        layer_name: str,
        plan: GroupLoadPlan,
        full_src: Sequence[int],
        full_dst: Sequence[int],
        sp_src: Sequence[int],
        sp_dst: Sequence[int],
        state_mask: torch.Tensor,
        mask_slot: MaskBufferSlot,
        mask_ready_ev: EventHandle,
        *,
        urgent: bool,
        wait_events: Sequence[EventHandle],
        preuploaded_blocks: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        assert self.sparse_mover is not None
        self._ensure_partial_h2d(layer_name, plan, wait_events)
        self._launch_full_partition_if_needed(
            layer_name, full_src, full_dst, urgent=urgent, wait_events=wait_events
        )
        ev_sp = self.sparse_mover.launch_sparse_h2d(
            self.layer_views[layer_name],
            sp_src,
            sp_dst,
            state_mask,
            urgent=urgent,
            wait_events=(*wait_events, mask_ready_ev),
            collect_popcount_stats=self.config.collect_sparse_popcount_stats,
            preuploaded_blocks=preuploaded_blocks,
        )
        SparseMaskBufferPool.release_consumer(mask_slot, ev_sp)
        self._prefetched_layers.add(layer_name)
        if ev_sp is not None:
            self._layer_h2d_events.setdefault(layer_name, []).append(ev_sp)

    def _try_defer_or_partition_sparse_h2d(
        self,
        layer_name: str,
        plan: GroupLoadPlan,
        *,
        urgent: bool,
        wait_events: Sequence[EventHandle],
    ) -> bool:
        if (
            not self.config.enable_sparse_load
            or self.sparse_mover is None
            or layer_name not in self.sparse_topology.by_consumer
            or not plan.has_sparse_spans
        ):
            return False
        if (
            self.device is not None
            and self.device.type != "cpu"
            and not self.sparse_mover.can_run_device_sparse_h2d(
                self.layer_views[layer_name]
            )
        ):
            self._hole_unsafe_consumers.add(layer_name)
        if layer_name in self._hole_unsafe_consumers:
            self._launch_dense_remaining_pages(
                layer_name, plan, urgent=urgent, wait_events=wait_events
            )
            return True

        full_src, full_dst, _, _, _ = self._partition_plan_pages(plan)
        self._launch_full_partition_if_needed(
            layer_name, full_src, full_dst, urgent=urgent, wait_events=wait_events
        )
        if (deferred := self._deferred_sparse_loads.pop(layer_name, None)) is not None:
            self._launch_sparse_for_consumer(
                layer_name,
                plan,
                full_src,
                full_dst,
                deferred.src_ddr_blocks,
                deferred.dst_gpu_blocks,
                deferred.state_mask,
                deferred.mask_slot,
                deferred.mask_ready_ev,
                urgent=(urgent or deferred.is_late_bus),
                wait_events=wait_events,
                preuploaded_blocks=deferred.preuploaded_blocks,
            )
            return True
        self._room_ready_waits[layer_name] = tuple(wait_events)
        return True

    def _is_consumer_step_hole_safe(
        self,
        consumer_layer: str,
        attn_metadata: AttentionMetadata | Mapping[str, Any] | list[Any] | None,
    ) -> bool:
        if isinstance(attn_metadata, list):
            if len(attn_metadata) != 1:
                return False
            attn_metadata = attn_metadata[0]
        if not isinstance(attn_metadata, Mapping):
            has_live_ctx = bool(
                getattr(
                    self.vllm_config.compilation_config,
                    "static_forward_context",
                    None,
                )
            )
            return attn_metadata is None and not has_live_ctx
        for reader in (
            consumer_layer,
            *self._consumers_by_target.get(consumer_layer, ()),
        ):
            c_meta = attn_metadata.get(reader)
            if c_meta is None:
                return False
            for meta_obj in (
                c_meta,
                getattr(getattr(c_meta, "shardq", None), "attn_metadata", None),
            ):
                prefill = getattr(meta_obj, "prefill", None) if meta_obj else None
                if prefill is not None:
                    route = getattr(prefill, "route", None)
                    r_val = getattr(route, "value", str(route)) if route else None
                    if r_val != "sparse_mqa":
                        return False
        return True

    def _build_row_to_span_tensor(
        self,
        num_rows: int,
        plan: GroupLoadPlan,
        sparse_spans: Sequence[tuple[RequestLoadSpan, int]],
        consumer_meta: Any | None,
        device: torch.device,
        *,
        kernel_split_ratio: int = 1,
        kernel_block_stride: int = 1,
    ) -> torch.Tensor | None:
        assert self._meta is not None
        split_r, blk_st = (
            max(1, int(kernel_split_ratio)),
            max(1, int(kernel_block_stride)),
        )
        key = (
            plan.gpu_group_idx,
            num_rows,
            id(consumer_meta) if consumer_meta is not None else None,
            split_r,
            blk_st,
        )
        if key in self._step_row_to_span_cache:
            return self._step_row_to_span_cache[key]

        req_id_per_tok = getattr(consumer_meta, "req_id_per_token", None)
        blk_table = getattr(consumer_meta, "block_table", None)
        shardq = getattr(consumer_meta, "shardq", None)
        shardq_rids = getattr(
            getattr(shardq, "attn_metadata", None), "req_id_per_token", None
        )
        eff_rids: torch.Tensor | None = None
        if isinstance(shardq_rids, torch.Tensor) and shardq_rids.ndim == 1:
            n_dec = max(0, int(getattr(shardq, "num_decode_tokens", 0) or 0))
            eff_rids = (
                torch.cat(
                    (
                        req_id_per_tok[:n_dec],
                        shardq_rids.to(req_id_per_tok.device, req_id_per_tok.dtype),
                    ),
                    dim=0,
                )
                if n_dec > 0
                and isinstance(req_id_per_tok, torch.Tensor)
                and req_id_per_tok.shape[0] >= n_dec
                else shardq_rids
            )
        elif isinstance(req_id_per_tok, torch.Tensor) and req_id_per_tok.ndim == 1:
            eff_rids = req_id_per_tok

        if (
            eff_rids is not None
            and eff_rids.numel() > 0
            and isinstance(blk_table, torch.Tensor)
            and blk_table.ndim == 2
            and blk_table.shape[0] > 0
            and all(
                0 <= sp.first_logical_block * split_r < blk_table.shape[1]
                for sp, _ in sparse_spans
            )
        ):
            bt_dev = blk_table.to(device=device, non_blocking=True)
            cols = async_upload_1d_ints(
                [sp.first_logical_block * split_r for sp, _ in sparse_spans],
                dtype=torch.int64,
                device=device,
            )
            exp_blks = async_upload_1d_ints(
                [plan.dst_gpu_blocks[sp.start_page] * blk_st for sp, _ in sparse_spans],
                dtype=bt_dev.dtype,
                device=device,
            )
            eq = bt_dev.index_select(1, cols) == exp_blks.unsqueeze(0)
            span_ids = torch.arange(
                len(sparse_spans), dtype=torch.int32, device=device
            ).unsqueeze(0)
            lut = torch.where(
                eq.sum(dim=1) == 1, torch.where(eq, span_ids, -1).max(dim=1).values, -1
            )
            eff_rows = min(num_rows, int(eff_rids.shape[0]))
            r_ids = eff_rids[:eff_rows].to(device, dtype=torch.int64, non_blocking=True)
            valid_b = (r_ids >= 0) & (r_ids < lut.shape[0])
            head_res = torch.where(valid_b, lut[torch.where(valid_b, r_ids, 0)], -1).to(
                torch.int32
            )
            res = (
                torch.cat(
                    (
                        head_res,
                        torch.full(
                            (num_rows - eff_rows,), -1, dtype=torch.int32, device=device
                        ),
                    ),
                    dim=0,
                )
                if eff_rows < num_rows
                else head_res
            )
            self._step_row_to_span_cache[key] = res
            return res

        if self._step_batch_req_ids:
            ordered_reqs = self._step_batch_req_ids
        elif len(self._meta.scheduled_req_tokens) <= 1:
            ordered_reqs = list(self._meta.scheduled_req_tokens)
        else:
            self._step_row_to_span_cache[key] = None
            return None

        span_by_req = {sp.req_id: idx for idx, (sp, _) in enumerate(sparse_spans)}
        row_map = [-1] * num_rows
        cursor = 0
        for req_id in ordered_reqs:
            if (tok_pair := self._meta.scheduled_req_tokens.get(req_id)) is None:
                continue
            end_c = min(num_rows, cursor + max(0, tok_pair[1]))
            if (sp_i := span_by_req.get(req_id, -1)) >= 0:
                row_map[cursor:end_c] = [sp_i] * (end_c - cursor)
            cursor = end_c
            if cursor >= num_rows:
                break
        res = async_upload_1d_ints(row_map, dtype=torch.int32, device=device)
        self._step_row_to_span_cache[key] = res
        return res

    def _is_room_free_for_consumer(self, c_layer: str) -> bool:
        return (
            c_layer in self._room_ready_waits
            or not self.config.any_layerwise_reuse
            or c_layer not in self.layer_rooms
        )

    def _fallback_consumer_dense(
        self, c_layer: str, plan: GroupLoadPlan, *, is_late: bool
    ) -> None:
        self._hole_unsafe_consumers.add(c_layer)
        if self._is_room_free_for_consumer(c_layer):
            waits = self._room_ready_waits.pop(c_layer, self._initial_step_waits)
            self._launch_dense_remaining_pages(
                c_layer, plan, urgent=is_late, wait_events=waits
            )

    def on_indexer_topk_ready(
        self,
        indexer_layer_name: str,
        topk_indices: torch.Tensor,
        attn_metadata: AttentionMetadata | Mapping[str, Any] | list[Any] | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        if (
            self._kv_unregistered
            or not self.config.enable_sparse_load
            or self._meta is None
            or self.mover is None
            or self.sparse_mover is None
            or self.mask_pool is None
            or self.slot_gate is None
        ):
            return
        bindings = self.sparse_topology.by_producer.get(indexer_layer_name, ())
        if not bindings:
            return
        self._ensure_initial_loads_started()
        compute_stream = self.mover.current_compute_stream()
        unwrapped_md = (
            attn_metadata[0]
            if isinstance(attn_metadata, list) and len(attn_metadata) == 1
            else attn_metadata
        )

        buckets: dict[tuple[Any, ...], list[SparseConsumerBinding]] = {}
        for b in bindings:
            c_layer = b.consumer_layer
            if c_layer not in self.layer_views or c_layer in self._prefetched_layers:
                continue
            grp = self.layer_to_group[c_layer]
            plan = self._meta.group_loads.get(grp.gpu_group_idx)
            if plan is None or not plan.has_sparse_spans:
                continue
            c_view = self.layer_views[c_layer]
            dev_ok = (
                self.device is None
                or self.device.type == "cpu"
                or self.sparse_mover.can_run_device_sparse_h2d(c_view)
            )
            if not dev_ok or not self._is_consumer_step_hole_safe(
                c_layer, attn_metadata
            ):
                self._fallback_consumer_dense(
                    c_layer, plan, is_late=(b.bus_kind == SparseBusKind.SPARSE_LATE)
                )
                continue
            buckets.setdefault(
                (
                    grp.gpu_group_idx,
                    b.semantics,
                    b.sparse_block_size,
                    b.num_kv_heads,
                    int(c_view.kernel_split_ratio),
                    int(c_view.kernel_block_stride),
                    int(c_view.spec.num_heads),
                    int(c_view.spec.num_states),
                    int(c_view.spec.tokens_per_state),
                    bool(c_view.spec.kv_head_major_slots),
                ),
                [],
            ).append(b)

        for key, c_bindings in buckets.items():
            g_id, sem, s_bs, n_kvh, split_r, blk_st = key[:6]
            plan = self._meta.group_loads[g_id]
            full_src, full_dst, sp_src, sp_dst, sp_spans = self._partition_plan_pages(
                plan
            )
            if not sp_src:
                continue
            sample_layer = c_bindings[0].consumer_layer
            spec = self.layer_views[sample_layer].spec
            c_meta = (
                unwrapped_md.get(sample_layer)
                if isinstance(unwrapped_md, Mapping)
                else None
            )
            row_to_span = self._build_row_to_span_tensor(
                int(topk_indices.shape[0]),
                plan,
                sp_spans,
                c_meta,
                self.mask_pool.device,
                kernel_split_ratio=split_r,
                kernel_block_stride=blk_st,
            )
            if row_to_span is None:
                for b in c_bindings:
                    self._fallback_consumer_dense(
                        b.consumer_layer,
                        plan,
                        is_late=(b.bus_kind == SparseBusKind.SPARSE_LATE),
                    )
                continue

            mask_slot, state_mask = self.mask_pool.acquire(
                (len(sp_src), spec.num_heads, cdiv(spec.num_states, 32)),
                compute_stream,
                num_consumers=len(c_bindings),
            )
            preuploaded = self._step_sparse_block_tensors.get(g_id)
            dispatched = 0
            try:
                with compute_stream.activate():
                    if preuploaded is None and state_mask.is_cuda:
                        preuploaded = (
                            async_upload_1d_ints(
                                sp_src, dtype=torch.int64, device=state_mask.device
                            ),
                            async_upload_1d_ints(
                                sp_dst, dtype=torch.int64, device=state_mask.device
                            ),
                        )
                        self._step_sparse_block_tensors[g_id] = preuploaded
                    fill_mandatory_spans_i32(
                        state_mask,
                        sp_spans,
                        num_states=spec.num_states,
                        block_size=spec.block_size,
                        init_blocks=self.config.sparse_init_blocks,
                        local_blocks=self.config.sparse_local_blocks,
                    )
                    scatter_topk_to_bitmap_i32(
                        topk_indices,
                        state_mask,
                        row_to_span=row_to_span,
                        sparse_spans=sp_spans,
                        spec=spec,
                        semantics=cast(TopKIndexSemantics, sem),
                        sparse_block_size=s_bs,
                        num_kv_heads_encoded=n_kvh,
                    )
                mask_ev = compute_stream.record_event(
                    f"mask_ready:{indexer_layer_name}:g{g_id}"
                )
                for b in c_bindings:
                    c_layer = b.consumer_layer
                    is_late = b.bus_kind == SparseBusKind.SPARSE_LATE
                    if self._is_room_free_for_consumer(c_layer):
                        waits = self._room_ready_waits.pop(
                            c_layer, self._initial_step_waits
                        )
                        self._launch_sparse_for_consumer(
                            c_layer,
                            plan,
                            full_src,
                            full_dst,
                            sp_src,
                            sp_dst,
                            state_mask,
                            mask_slot,
                            mask_ev,
                            urgent=is_late,
                            wait_events=waits,
                            preuploaded_blocks=preuploaded,
                        )
                    else:
                        if (
                            old := self._deferred_sparse_loads.pop(c_layer, None)
                        ) is not None:
                            SparseMaskBufferPool.release_consumer(old.mask_slot, None)
                        self._deferred_sparse_loads[c_layer] = _DeferredSparseBundle(
                            list(sp_src),
                            list(sp_dst),
                            state_mask,
                            mask_slot,
                            mask_ev,
                            is_late,
                            preuploaded,
                        )
                    dispatched += 1
            finally:
                for _ in range(len(c_bindings) - dispatched):
                    SparseMaskBufferPool.release_consumer(mask_slot, None)

    def _launch_dense_remaining_pages(
        self,
        layer_name: str,
        plan: GroupLoadPlan,
        *,
        urgent: bool,
        wait_events: Sequence[EventHandle],
    ) -> None:
        assert self.mover is not None
        self._ensure_partial_h2d(layer_name, plan, wait_events)
        if layer_name in self._full_partition_launched:
            _, _, rem_src, rem_dst, _ = self._partition_plan_pages(plan)
        else:
            rem_src, rem_dst = plan.src_ddr_blocks, plan.dst_gpu_blocks
        if rem_src:
            ev = self.mover.launch_blocks_transfer(
                self.layer_views[layer_name],
                rem_src,
                rem_dst,
                is_h2d=True,
                urgent=urgent,
                wait_events=wait_events,
            )
            if ev is not None:
                self._layer_h2d_events.setdefault(layer_name, []).append(ev)
        self._prefetched_layers.add(layer_name)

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
        self._room_ready_waits.pop(target, None)
        if (
            deferred := self._deferred_sparse_loads.pop(target, None)
        ) is not None and self.sparse_mover is not None:
            full_src, full_dst, _, _, _ = self._partition_plan_pages(plan)
            self._launch_sparse_for_consumer(
                target,
                plan,
                full_src,
                full_dst,
                deferred.src_ddr_blocks,
                deferred.dst_gpu_blocks,
                deferred.state_mask,
                deferred.mask_slot,
                deferred.mask_ready_ev,
                urgent=True,
                wait_events=fb_waits,
                preuploaded_blocks=deferred.preuploaded_blocks,
            )
            return
        self._launch_dense_remaining_pages(
            target, plan, urgent=True, wait_events=fb_waits
        )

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
                    zero_unwritten_ddr_suffix=self._nixl_dram_export_bound,
                )
            if (
                p_ranges := self._token_to_state_ranges(
                    view, save_plan.partial_d2h_token_ranges
                )
            ) and (
                ev_p := self.mover.launch_state_range_transfer(
                    view,
                    p_ranges,
                    is_h2d=False,
                    wait_events=d2h_waits,
                    zero_unwritten_ddr_suffix=self._nixl_dram_export_bound,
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
        if self.sparse_mover is not None:
            self.sparse_mover.poll_ready_stats()
        if self._meta is None:
            return
        export_sync = bool(getattr(self._meta, "require_step_d2h_sync", False))
        if (self._meta.has_saves or self._meta.has_loads or export_sync) and (
            self._kv_unregistered
            or (not self._registered_kv_caches and not self._empty_kv_caches_registered)
        ):
            raise RuntimeError("Cannot execute KV transfers while unregistered.")
        shared_active = bool(
            self.arena is not None and self.arena.has_collective_shared_groups
        )
        if not self._meta.has_saves:
            if shared_active and self._meta.has_loads and self.mover is not None:
                with gpu_sync_allowed():
                    self.mover.urgent_h2d_stream.synchronize()
                    self.mover.bg_h2d_stream.synchronize()
            if export_sync:
                self._sync_d2h_and_drain_commits()
            if shared_active and (self._meta.has_loads or export_sync):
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
        if shared_saves or (shared_active and (self._meta.has_loads or export_sync)):
            if self._meta.has_loads:
                with gpu_sync_allowed():
                    self.mover.urgent_h2d_stream.synchronize()
                    self.mover.bg_h2d_stream.synchronize()
            self._sync_d2h_and_drain_commits()
            assert self.arena is not None
            self.arena.sync_shared_step()
            for cid in commit_ids:
                self._completed_commits[cid] = 1
        elif self.config.sync_d2h_on_step_end or export_sync:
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
