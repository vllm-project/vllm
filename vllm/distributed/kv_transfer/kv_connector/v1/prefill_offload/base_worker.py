# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared foundation worker transfer engine for PrefillOffloadConnector."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger

from .base_config import BasePrefillOffloadConfig
from .base_gate import (
    LayerPrefetchAction,
    SlidingWindowSlotGate,
    SlotGate,
    extract_decoder_unit_key,
)
from .ddr_pool import (
    DDRStoragePool,
    OffloadGroupRole,
    OffloadGroupSpec,
    inspect_offload_groups,
    resolve_num_ddr_blocks,
)
from .metadata import GroupLoadPlan, PrefillOffloadMetadata
from .mover import (
    EventHandle,
    GPULayerTransferView,
    RawByteLayerMover,
    StreamHandle,
    build_gpu_layer_view,
)
from .pd_ddr_bridge import DDRLayerRegionDescriptor, RequestDDRExport, WorkerDDRBridge

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)


def _physical_base_key(tensor: torch.Tensor) -> tuple[int, int]:
    """Return `(storage_data_ptr, byte_offset)` identifying physical HBM storage."""
    return (
        int(tensor.untyped_storage().data_ptr()),
        int(tensor.storage_offset() * tensor.element_size()),
    )


class BasePrefillOffloadWorker:
    """Shared foundation worker coordinating H2D/D2H streams, fences, and PD bridge."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        config: BasePrefillOffloadConfig,
    ) -> None:
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.config = config

        self.shared_kv_layers: dict[str, str] = config.resolve_kv_sharing_map(
            vllm_config
        )
        self.offload_groups, _ = inspect_offload_groups(
            kv_cache_config, shared_kv_layers=self.shared_kv_layers
        )
        self.num_ddr_blocks = resolve_num_ddr_blocks(config, self.offload_groups)  # type: ignore[arg-type]

        self.layer_to_group: dict[str, OffloadGroupSpec] = {}
        for group in self.offload_groups:
            for lname in group.layers:
                self.layer_to_group[lname] = group

        self.device: torch.device | None = None
        self.ddr_pool: DDRStoragePool | None = None
        self.pd_bridge: WorkerDDRBridge | None = None
        self.local_worker_id: int = 0
        self.mover: RawByteLayerMover | None = None
        self.layer_views: dict[str, GPULayerTransferView] = {}
        self._tp_barrier: Callable[[], None] | None = None
        self._tp_shared_group_ids: set[int] = set()

        self.indexer_layers: list[str] = []
        self.stream_units: list[list[str]] = []
        self.layer_to_unit_idx: dict[str, int] = {}
        self.shared_consumers_by_target: dict[str, tuple[str, ...]] = {}
        self.slot_gate: SlotGate | None = None

        # Per-step mutable state.
        self._meta: PrefillOffloadMetadata | None = None
        self._step_initialized: bool = False
        self._prefetched_layers: set[str] = set()
        self._early_dense_prefetched_layers: set[str] = set()
        self._partial_prefetched_layers: set[str] = set()
        self._h2d_events: dict[str, EventHandle] = {}
        self._early_dense_h2d_events: dict[str, EventHandle] = {}
        self._partial_h2d_events: dict[str, EventHandle] = {}
        self._pending_room_h2d_waits: dict[str, tuple[EventHandle, ...]] = {}
        self._write_waited_layers: set[str] = set()
        self._waited_layers: set[str] = set()
        self._early_saved_layers: set[str] = set()
        self._saved_layers: set[str] = set()
        self._d2h_events: dict[str, EventHandle] = {}
        self._d2h_gate_notified: set[str] = set()
        self._consumer_attn_done: set[str] = set()
        self._step_request_ids: tuple[str, ...] | None = None
        self._any_d2h_launched: bool = False
        self._tp_shared_inplace_fenced_layers: set[str] = set()
        self._step_group_has_tp_ddr_overlap: dict[int, bool] = {}

        self._init_worker_extensions()

    # ---- Extension hooks overridden by feature module mixins ----

    def _init_worker_extensions(self) -> None:
        pass

    def _create_mover(self) -> RawByteLayerMover:
        assert self.device is not None
        return RawByteLayerMover(
            device=self.device,
            fg_copy_num_blocks=self.config.fg_copy_num_blocks,
            bg_copy_num_blocks=self.config.bg_copy_num_blocks,
            record_diagnostics=self.config.enable_transfer_diagnostics,
        )

    def _should_rotate_indexers(
        self,
        raw_indexer_layers: list[str],
        phys_keys: dict[str, tuple[int, int]],
    ) -> bool:
        del raw_indexer_layers, phys_keys
        return False

    def _intra_unit_role_priority(self, role: OffloadGroupRole) -> int:
        return 0 if role == OffloadGroupRole.INDEXER else 2

    def _setup_worker_extensions_on_register(
        self,
        relevant_tensors: dict[str, torch.Tensor],
        stream_layers_by_region: dict[
            tuple[int, OffloadGroupRole, tuple[int, int, int, bool]], list[str]
        ],
        phys_keys: dict[str, tuple[int, int]],
        reg_orders: dict[str, int],
    ) -> None:
        del relevant_tensors, stream_layers_by_region, phys_keys, reg_orders

    def _registration_summary_extra(self) -> list[str]:
        return []

    def _teardown_worker_extensions(self) -> None:
        pass

    def _reset_extension_step_tracking(self) -> None:
        pass

    def _pre_forward_prepare_extensions(self) -> None:
        pass

    def _apply_single_prefetch_layer(
        self,
        lname: str,
        plan: GroupLoadPlan,
        *,
        foreground: bool,
        first_waits: tuple[EventHandle, ...],
    ) -> tuple[EventHandle, ...]:
        del plan
        ev = self._launch_full_layer_h2d(
            lname, foreground=foreground, wait_events=first_waits
        )
        return () if ev is not None else first_waits

    def _before_layer_write_fence(self, layer_name: str) -> None:
        del layer_name

    def _launch_partial_write_subset(
        self, layer_name: str, wait_event: EventHandle
    ) -> None:
        self._launch_full_layer_h2d(layer_name, foreground=True, wait_event=wait_event)

    def _ensure_fallback_h2d_launched(
        self, layer_name: str, compute_stream: StreamHandle
    ) -> None:
        if layer_name not in self._prefetched_layers:
            mid_fwd_ev = compute_stream.record_event(f"mid_forward_ready:{layer_name}")
            self._launch_full_layer_h2d(
                layer_name,
                foreground=True,
                wait_event=mid_fwd_ev,
                only_remaining_pages=True,
            )

    def _dispatch_gate_actions(
        self, layer_name: str, actions: Sequence[LayerPrefetchAction]
    ) -> None:
        del layer_name
        if actions:
            self._apply_prefetch_actions(actions)

    def _should_record_attn_event(self, layer_name: str) -> bool:
        del layer_name
        return False

    def _flush_extension_before_sync(self) -> None:
        pass

    # ---- Core worker implementation ----

    def _resolve_parallel_ranks(
        self,
    ) -> tuple[
        int,
        int,
        int,
        int,
        Callable[[], None] | None,
        Callable[[bool], bool] | None,
    ]:
        parallel_config = self.vllm_config.parallel_config
        tp_size = max(1, int(getattr(parallel_config, "tensor_parallel_size", 1)))
        pp_size = max(1, int(getattr(parallel_config, "pipeline_parallel_size", 1)))
        dp_rank = int(getattr(parallel_config, "data_parallel_rank", 0))
        tp_rank = 0
        pp_rank = 0
        tp_barrier: Callable[[], None] | None = None
        tp_all_ok: Callable[[bool], bool] | None = None

        if pp_size > 1:
            try:
                from vllm.distributed import get_pp_group

                pp_rank = get_pp_group().rank_in_group
            except Exception:
                pp_rank = 0

        if tp_size > 1:
            try:
                from vllm.distributed import (
                    get_tensor_model_parallel_rank,
                    get_tp_group,
                )

                tp_rank = get_tensor_model_parallel_rank()
                cpu_group = getattr(get_tp_group(), "cpu_group", None)
                if cpu_group is not None:
                    tp_barrier = lambda: torch.distributed.barrier(group=cpu_group)

                    def _all_ok(local_ok: bool) -> bool:
                        flag = torch.tensor(
                            [1 if local_ok else 0], dtype=torch.int32, device="cpu"
                        )
                        torch.distributed.all_reduce(
                            flag,
                            op=torch.distributed.ReduceOp.MIN,
                            group=cpu_group,
                        )
                        return bool(flag.item() > 0)

                    tp_all_ok = _all_ok
            except Exception:
                tp_barrier = None
                tp_all_ok = None

        return tp_rank, tp_size, pp_rank, dp_rank, tp_barrier, tp_all_ok

    def register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor],
        *,
        tp_rank_override: int | None = None,
        tp_size_override: int | None = None,
        pp_rank_override: int | None = None,
        tp_barrier_override: Callable[[], None] | None = None,
        tp_all_ok_override: Callable[[bool], bool] | None = None,
    ) -> None:
        """Bind GPU KV caches, allocate DDR buffers, and initialize module
        extensions.
        """
        self.shared_kv_layers = self.config.resolve_kv_sharing_map(self.vllm_config)

        tp_rank, tp_size, pp_rank, dp_rank, tp_barrier, tp_all_ok = (
            self._resolve_parallel_ranks()
        )
        if tp_rank_override is not None:
            tp_rank = tp_rank_override
        if tp_size_override is not None:
            tp_size = tp_size_override
        if pp_rank_override is not None:
            pp_rank = pp_rank_override
        if tp_barrier_override is not None:
            tp_barrier = tp_barrier_override
        if tp_all_ok_override is not None:
            tp_all_ok = tp_all_ok_override
        self.local_worker_id = int(pp_rank) * max(1, int(tp_size)) + int(tp_rank)

        relevant_tensors: dict[str, torch.Tensor] = {}
        for name, cache in kv_caches.items():
            if name not in self.layer_to_group or name in self.shared_kv_layers:
                continue
            if isinstance(cache, torch.Tensor):
                relevant_tensors[name] = cache

        if not relevant_tensors:
            if self.pd_bridge is None:
                self.pd_bridge = WorkerDDRBridge(
                    None, tp_rank=tp_rank, tp_size=tp_size, pp_rank=pp_rank
                )
            logger.info(
                "PrefillOffloadWorker: no transferable attention layers on this rank."
            )
            return

        first_tensor = next(iter(relevant_tensors.values()))
        self.device = first_tensor.device
        use_pin_memory = self.device.type == "cuda"

        engine_id = (
            getattr(self.vllm_config.kv_transfer_config, "engine_id", None) or "0"
        )

        self.ddr_pool = DDRStoragePool(
            config=self.config,  # type: ignore[arg-type]
            groups=self.offload_groups,
            registered_layer_names=set(relevant_tensors.keys()),
            num_ddr_blocks=self.num_ddr_blocks,
            use_pin_memory=use_pin_memory,
            engine_id=str(engine_id),
            tp_rank=tp_rank,
            tp_size=tp_size,
            pp_rank=pp_rank,
            dp_rank=dp_rank,
            tp_barrier=tp_barrier,
            tp_all_ok=tp_all_ok,
        )
        self.pd_bridge = WorkerDDRBridge(
            self.ddr_pool, tp_rank=tp_rank, tp_size=tp_size, pp_rank=pp_rank
        )
        self._tp_barrier = tp_barrier
        self._tp_shared_group_ids = {
            buf.spec.group_id
            for buf in self.ddr_pool.layer_buffers.values()
            if buf.shared_across_tp
        }
        self.mover = self._create_mover()

        self.layer_views.clear()
        self.indexer_layers.clear()
        self.stream_units.clear()
        self.layer_to_unit_idx.clear()

        grouped_units: dict[tuple[int, int], list[tuple[int, int, str]]] = defaultdict(
            list
        )
        stream_layers_by_region: dict[
            tuple[int, OffloadGroupRole, tuple[int, int, int, bool]], list[str]
        ] = defaultdict(list)
        phys_keys: dict[str, tuple[int, int]] = {}
        reg_orders: dict[str, int] = {}
        raw_indexer_layers: list[str] = []

        for reg_order, (layer_name, gpu_tensor) in enumerate(relevant_tensors.items()):
            ddr_buf = self.ddr_pool.get_layer_buffer(layer_name)
            assert ddr_buf is not None
            self.layer_views[layer_name] = build_gpu_layer_view(gpu_tensor, ddr_buf)
            phys_keys[layer_name] = _physical_base_key(gpu_tensor)
            reg_orders[layer_name] = reg_order
            if ddr_buf.spec.role == OffloadGroupRole.INDEXER:
                raw_indexer_layers.append(layer_name)

        rotate_indexers = self._should_rotate_indexers(raw_indexer_layers, phys_keys)

        for layer_name in relevant_tensors:
            ddr_buf = self.ddr_pool.get_layer_buffer(layer_name)
            assert ddr_buf is not None
            spec = ddr_buf.spec
            role = spec.role
            reg_order = reg_orders[layer_name]
            if role == OffloadGroupRole.INDEXER and not rotate_indexers:
                self.indexer_layers.append(layer_name)
            else:
                unit_key = extract_decoder_unit_key(layer_name, reg_order)
                grouped_units[unit_key].append(
                    (self._intra_unit_role_priority(role), reg_order, layer_name)
                )
                spec_sig = (
                    spec.num_heads,
                    spec.num_states,
                    spec.page_size_bytes,
                    spec.is_circular,
                )
                stream_layers_by_region[(spec.group_id, role, spec_sig)].append(
                    layer_name
                )

        for u_idx, unit_key in enumerate(sorted(grouped_units.keys())):
            ordered_unit = [lname for _, _, lname in sorted(grouped_units[unit_key])]
            self.stream_units.append(ordered_unit)
            for name in ordered_unit:
                self.layer_to_unit_idx[name] = u_idx

        consumers_by_tgt: dict[str, list[str]] = defaultdict(list)
        for c_name, t_name in sorted(self.shared_kv_layers.items()):
            if t_name in self.layer_views:
                consumers_by_tgt[t_name].append(c_name)
        self.shared_consumers_by_target = {
            t_name: tuple(c_list) for t_name, c_list in consumers_by_tgt.items()
        }

        self.slot_gate = None
        self._setup_worker_extensions_on_register(
            relevant_tensors, stream_layers_by_region, phys_keys, reg_orders
        )
        if self.slot_gate is None:
            self.slot_gate = SlidingWindowSlotGate(
                stream_units=self.stream_units,
                prefetch_window_layers=self.config.prefetch_window_layers,
            )
        extra_tags = ", ".join(self._registration_summary_extra())
        extra_suffix = f", {extra_tags}" if extra_tags else ""
        logger.info(
            "PrefillOffloadWorker registered %d layers (%d bulk_indexer, "
            "%d stream units%s) with %d DDR blocks on device=%s.",
            len(self.layer_views),
            len(self.indexer_layers),
            len(self.stream_units),
            extra_suffix,
            self.num_ddr_blocks,
            self.device,
        )

    def unregister_kv_caches(self) -> None:
        # Synchronize both DMA/UVA streams and TP peers BEFORE unpinning or
        # unmapping host DDR regions so in-flight GPU kernels never fault.
        if self.mover is not None:
            self.mover.h2d_stream.synchronize()
            self.mover.d2h_stream.synchronize()
            self._any_d2h_launched = False
        if self._tp_barrier is not None and self._tp_shared_group_ids:
            self._tp_barrier()
        self.layer_views.clear()
        self.indexer_layers.clear()
        self.stream_units.clear()
        self.layer_to_unit_idx.clear()
        self.shared_consumers_by_target.clear()
        self.slot_gate = None
        self._teardown_worker_extensions()
        if self.pd_bridge is not None:
            self.pd_bridge.close()
        self.pd_bridge = None
        self._tp_shared_group_ids.clear()
        self._tp_barrier = None
        if self.ddr_pool is not None:
            self.ddr_pool.shutdown()
            self.ddr_pool = None
        if self.mover is not None:
            self.mover.clear_diagnostics()
        self.mover = None

    @property
    def _prefetched_units(self) -> set[int]:
        return {
            u_idx
            for u_idx, names in enumerate(self.stream_units)
            if names and all(n in self._prefetched_layers for n in names)
        }

    def _reset_step_tracking(self) -> None:
        self._step_initialized = False
        self._prefetched_layers.clear()
        self._early_dense_prefetched_layers.clear()
        self._partial_prefetched_layers.clear()
        self._h2d_events.clear()
        self._early_dense_h2d_events.clear()
        self._partial_h2d_events.clear()
        self._pending_room_h2d_waits.clear()
        self._write_waited_layers.clear()
        self._waited_layers.clear()
        self._early_saved_layers.clear()
        self._saved_layers.clear()
        self._d2h_events.clear()
        self._d2h_gate_notified.clear()
        self._consumer_attn_done.clear()
        self._step_request_ids = None
        self._any_d2h_launched = False
        self._tp_shared_inplace_fenced_layers.clear()
        self._step_group_has_tp_ddr_overlap.clear()
        self._reset_extension_step_tracking()

    def bind_connector_metadata(self, metadata: PrefillOffloadMetadata) -> None:
        self._meta = metadata
        self._reset_step_tracking()
        if self._tp_shared_group_ids:
            for gid in self._tp_shared_group_ids:
                lp = metadata.group_loads.get(gid)
                sp = metadata.group_saves.get(gid)
                if lp is not None and sp is not None:
                    loaded = set(lp.partial_src_ddr_blocks) | set(lp.src_ddr_blocks)
                    saved = set(sp.dst_ddr_blocks) | set(sp.partial_dst_ddr_blocks)
                    self._step_group_has_tp_ddr_overlap[gid] = bool(loaded & saved)
        if self.mover is not None:
            self.mover.clear_diagnostics()

    def clear_connector_metadata(self) -> None:
        self._meta = None
        if self.mover is not None:
            self.mover.clear_step_caches()
        self._reset_step_tracking()

    def export_ddr_layer_regions(self) -> dict[str, DDRLayerRegionDescriptor]:
        if self.pd_bridge is None:
            return {}
        return self.pd_bridge.export_layer_regions()

    def read_request_ddr_states(
        self, layer_name: str, export: RequestDDRExport
    ) -> torch.Tensor:
        if self.pd_bridge is None:
            raise RuntimeError("DDRStoragePool is not initialized on this worker.")
        return self.pd_bridge.read_request_layer_states(layer_name, export)

    def mark_pd_send_completed(
        self, req_id: str, *, covers_tp_group: bool | None = None
    ) -> None:
        if self.pd_bridge is not None:
            self.pd_bridge.mark_pd_send_completed(
                req_id, covers_tp_group=covers_tp_group
            )

    def drain_completed_pd_sends_by_worker(self) -> dict[int, set[str]]:
        if self.pd_bridge is None:
            return {}
        return self.pd_bridge.drain_completed_pd_sends_by_worker()

    def drain_completed_pd_sends(self) -> set[str]:
        if self.pd_bridge is None:
            return set()
        return self.pd_bridge.drain_completed_pd_sends()

    def start_load_kv(
        self, forward_context: ForwardContext | None = None, **kwargs: Any
    ) -> None:
        """Initialize `SlotGate`, bulk-load unrotated Indexer KV, and launch initial
        actions.
        """
        del forward_context
        req_ids_kw = kwargs.get("request_ids")
        if req_ids_kw is not None:
            self._step_request_ids = tuple(str(r) for r in req_ids_kw)
        if self._meta is None or self._step_initialized or self.mover is None:
            return
        self._step_initialized = True
        if not self.layer_views:
            return

        if self.slot_gate is not None:
            self.slot_gate.reset_step()

        if not self._meta.has_loads:
            return

        compute_stream = self.mover.current_compute_stream()
        self._pre_forward_prepare_extensions()
        pre_fwd_event = compute_stream.record_event("pre_forward_ready")
        self.mover.h2d_stream.wait_event(pre_fwd_event)

        last_indexer_ev: EventHandle | None = None
        for layer_name in self.indexer_layers:
            ev = self._launch_full_layer_h2d(layer_name, foreground=True)
            if ev is not None:
                last_indexer_ev = ev
        if last_indexer_ev is not None:
            compute_stream.wait_event(last_indexer_ev)

        if self.slot_gate is not None:
            self._apply_prefetch_actions(self.slot_gate.initial_prefetch_actions())

    def _apply_prefetch_actions(self, actions: Sequence[LayerPrefetchAction]) -> None:
        if self._meta is None or not self._meta.has_loads or self.mover is None:
            return
        for action in actions:
            first_waits: tuple[EventHandle, ...] = tuple(action.h2d_wait_events)
            for lname in action.layer_names:
                if lname in self._prefetched_layers or lname not in self.layer_views:
                    continue
                group = self.layer_to_group[lname]
                plan = self._meta.group_loads.get(group.group_id)
                if plan is None or plan.is_empty:
                    continue
                first_waits = self._apply_single_prefetch_layer(
                    lname,
                    plan,
                    foreground=action.foreground,
                    first_waits=first_waits,
                )

    @staticmethod
    def _partition_unprefetched_pages(
        plan: GroupLoadPlan,
    ) -> tuple[list[int], list[int]]:
        """Return `(rem_src, rem_dst)` excluding `force_full_load=True` spans."""
        rem_src: list[int] = []
        rem_dst: list[int] = []
        covered = 0
        for sp in plan.req_spans:
            if sp.num_pages <= 0:
                continue
            s_off = sp.page_offset
            e_off = min(len(plan.src_ddr_blocks), s_off + sp.num_pages)
            if not sp.force_full_load:
                rem_src.extend(plan.src_ddr_blocks[s_off:e_off])
                rem_dst.extend(plan.dst_gpu_blocks[s_off:e_off])
            covered = max(covered, e_off)
        if covered == 0 and not plan.req_spans:
            return list(plan.src_ddr_blocks), list(plan.dst_gpu_blocks)
        return rem_src, rem_dst

    def _launch_full_layer_h2d(
        self,
        layer_name: str,
        *,
        foreground: bool,
        wait_event: EventHandle | None = None,
        wait_events: Sequence[EventHandle] = (),
        only_remaining_pages: bool = False,
    ) -> EventHandle | None:
        assert self._meta is not None and self.mover is not None
        group = self.layer_to_group[layer_name]
        plan = self._meta.group_loads.get(group.group_id)
        if plan is None or plan.is_empty:
            return None

        room_waits = self._pending_room_h2d_waits.pop(layer_name, ())
        merged_waits = (*room_waits, *wait_events)

        if only_remaining_pages and layer_name in self._early_dense_prefetched_layers:
            src_blks, dst_blks = self._partition_unprefetched_pages(plan)
            p_src: list[int] | None = None
            p_dst: list[int] | None = None
            p_tok: list[int] | None = None
        else:
            src_blks = plan.src_ddr_blocks
            dst_blks = plan.dst_gpu_blocks
            p_src = plan.partial_src_ddr_blocks
            p_dst = plan.partial_dst_gpu_blocks
            p_tok = plan.partial_valid_tokens

        if not src_blks and not p_src:
            self._prefetched_layers.add(layer_name)
            return None

        view = self.layer_views[layer_name]
        ev = self.mover.launch_h2d(
            view,
            src_ddr_blocks=src_blks,
            dst_gpu_blocks=dst_blks,
            partial_src_ddr_blocks=p_src,
            partial_dst_gpu_blocks=p_dst,
            partial_valid_tokens=p_tok,
            foreground=foreground,
            wait_event=wait_event,
            wait_events=merged_waits,
        )
        self._prefetched_layers.add(layer_name)
        if p_src:
            self._early_dense_prefetched_layers.add(layer_name)
            self._partial_prefetched_layers.add(layer_name)
            self._early_dense_h2d_events[layer_name] = ev
            self._partial_h2d_events[layer_name] = ev
        self._h2d_events[layer_name] = ev
        return ev

    def wait_for_layer_write(self, layer_name: str) -> None:
        """Hook ① entry: wait on prior room occupant's D2H + partial boundary H2D."""
        if self._meta is None or self.mover is None:
            return
        if layer_name in self.shared_kv_layers:
            return
        if (
            layer_name not in self.layer_views
            or layer_name in self._write_waited_layers
        ):
            return

        if not self._step_initialized:
            self.start_load_kv(None)

        self._before_layer_write_fence(layer_name)
        self._write_waited_layers.add(layer_name)

        compute_stream = self.mover.current_compute_stream()
        if self.slot_gate is not None:
            for ev in self.slot_gate.consume_write_wait_events(layer_name):
                compute_stream.wait_event(ev)

        if not self._meta.has_loads:
            return

        group = self.layer_to_group[layer_name]
        if group.is_circular:
            self._ensure_layer_h2d_waited(layer_name)
            return
        load_plan = self._meta.group_loads.get(group.group_id)
        if load_plan is None or not load_plan.partial_src_ddr_blocks:
            return

        if (
            layer_name not in self._partial_prefetched_layers
            and layer_name not in self._prefetched_layers
        ):
            mid_ev = compute_stream.record_event(f"partial_write_ready:{layer_name}")
            self._launch_partial_write_subset(layer_name, mid_ev)
        p_ev = self._partial_h2d_events.get(
            layer_name, self._h2d_events.get(layer_name)
        )
        if p_ev is not None:
            compute_stream.wait_event(p_ev)

    def _ensure_layer_h2d_waited(self, layer_name: str) -> None:
        if (
            self._meta is None
            or self.mover is None
            or layer_name not in self.layer_views
            or layer_name in self._waited_layers
        ):
            return
        self._waited_layers.add(layer_name)
        if not self._meta.has_loads:
            return

        if isinstance(self.slot_gate, SlidingWindowSlotGate):
            u_idx = self.layer_to_unit_idx.get(layer_name)
            if u_idx is not None and u_idx > 0:
                prev_target = (u_idx - 1) + self.config.prefetch_window_layers
                self._apply_prefetch_actions(
                    self.slot_gate.advance_up_to_unit(prev_target)
                )

        compute_stream = self.mover.current_compute_stream()
        self._ensure_fallback_h2d_launched(layer_name, compute_stream)

        p_ev = self._partial_h2d_events.get(layer_name)
        e_ev = self._early_dense_h2d_events.get(layer_name)
        ev = self._h2d_events.get(layer_name)
        if p_ev is not None and p_ev is not e_ev and p_ev is not ev:
            compute_stream.wait_event(p_ev)
        if e_ev is not None and e_ev is not ev:
            compute_stream.wait_event(e_ev)
        if ev is not None:
            compute_stream.wait_event(ev)

    def wait_for_layer_load(self, layer_name: str) -> None:
        """Hook ③ entry: ensure `layer_name`'s write fence and H2D load are complete."""
        if self._meta is None or self.mover is None:
            return
        shared_tgt = self.shared_kv_layers.get(layer_name)
        if shared_tgt is not None:
            self.wait_for_layer_load(shared_tgt)
            return
        if layer_name not in self.layer_views:
            return

        if not self._step_initialized:
            self.start_load_kv(None)

        if layer_name not in self._write_waited_layers:
            self.wait_for_layer_write(layer_name)

        self._ensure_layer_h2d_waited(layer_name)

    def _maybe_fence_tp_shared_inplace_overwrite(
        self, layer_name: str, group_id: int
    ) -> None:
        if (
            not self._step_group_has_tp_ddr_overlap.get(group_id, False)
            or layer_name in self._tp_shared_inplace_fenced_layers
            or self._tp_barrier is None
            or self.mover is None
        ):
            return
        self.mover.h2d_stream.synchronize()
        self._tp_barrier()
        self._tp_shared_inplace_fenced_layers.add(layer_name)

    def _notify_layer_d2h_gate(
        self, layer_name: str, d2h_ev: EventHandle | None
    ) -> None:
        if layer_name in self._d2h_gate_notified:
            return
        self._d2h_gate_notified.add(layer_name)
        if d2h_ev is not None:
            self._d2h_events[layer_name] = d2h_ev
        if self.slot_gate is not None:
            actions = self.slot_gate.mark_layer_d2h_done(layer_name, d2h_ev)
            self._dispatch_gate_actions(layer_name, actions)

    def save_kv_layer_write(
        self,
        layer_name: str,
        kv_layer: torch.Tensor | None = None,
        attn_metadata: AttentionMetadata | None = None,
        **kwargs: Any,
    ) -> None:
        """Hook ① exit: immediately stream written pages to DDR before attention."""
        del kv_layer, attn_metadata, kwargs
        if (
            self._meta is None
            or self.mover is None
            or self.ddr_pool is None
            or layer_name in self.shared_kv_layers
            or layer_name not in self.layer_views
            or layer_name in self._early_saved_layers
            or layer_name in self._saved_layers
        ):
            return

        if not self._step_initialized:
            self.start_load_kv(None)
        if layer_name not in self._write_waited_layers:
            self.wait_for_layer_write(layer_name)

        self._early_saved_layers.add(layer_name)

        if not self._meta.has_saves:
            self._notify_layer_d2h_gate(layer_name, None)
            return

        d2h_ev = self._enqueue_full_layer_d2h(layer_name, event_prefix="write_done")
        self._notify_layer_d2h_gate(layer_name, d2h_ev)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor | None = None,
        attn_metadata: AttentionMetadata | None = None,
        **kwargs: Any,
    ) -> None:
        """Hook ③ exit: save if Hook ① did not run, record `attn_done`, and release
        room.
        """
        del kv_layer, attn_metadata, kwargs
        if self._meta is None or self.mover is None or self.ddr_pool is None:
            return

        if layer_name in self.shared_kv_layers:
            if layer_name in self._consumer_attn_done:
                return
            self._consumer_attn_done.add(layer_name)
            attn_ev = (
                self.mover.current_compute_stream().record_event(
                    f"attn_done:{layer_name}"
                )
                if self._should_record_attn_event(layer_name)
                else None
            )
            if self.slot_gate is not None:
                actions = self.slot_gate.mark_layer_attn_done(layer_name, attn_ev)
                self._dispatch_gate_actions(layer_name, actions)
            return

        if layer_name not in self.layer_views or layer_name in self._saved_layers:
            return

        if not self._step_initialized:
            self.start_load_kv(None)

        self._saved_layers.add(layer_name)

        if self._meta.has_saves:
            if layer_name not in self._early_saved_layers:
                d2h_ev = self._enqueue_full_layer_d2h(layer_name)
                self._notify_layer_d2h_gate(layer_name, d2h_ev)
            else:
                self._notify_layer_d2h_gate(
                    layer_name, self._d2h_events.get(layer_name)
                )
        else:
            self._notify_layer_d2h_gate(layer_name, None)

        attn_ev = (
            self.mover.current_compute_stream().record_event(f"attn_done:{layer_name}")
            if self._should_record_attn_event(layer_name)
            else None
        )
        if self.slot_gate is not None:
            actions = self.slot_gate.mark_layer_attn_done(layer_name, attn_ev)
            self._dispatch_gate_actions(layer_name, actions)

    def _enqueue_full_layer_d2h(
        self,
        layer_name: str,
        compute_done_event: EventHandle | None = None,
        *,
        event_prefix: str = "compute_done",
    ) -> EventHandle | None:
        assert (
            self._meta is not None
            and self.mover is not None
            and self.ddr_pool is not None
        )
        group = self.layer_to_group[layer_name]
        self._maybe_fence_tp_shared_inplace_overwrite(layer_name, group.group_id)
        ddr_buf = self.ddr_pool.get_layer_buffer(layer_name)
        if ddr_buf is None or not ddr_buf.is_d2h_writer:
            return None
        plan = self._meta.group_saves.get(group.group_id)
        if plan is None or plan.is_empty:
            return None

        if compute_done_event is None:
            compute_done_event = self.mover.current_compute_stream().record_event(
                f"{event_prefix}:{layer_name}"
            )
        ev = self.mover.launch_d2h(
            self.layer_views[layer_name],
            src_gpu_blocks=plan.src_gpu_blocks,
            dst_ddr_blocks=plan.dst_ddr_blocks,
            partial_src_gpu_blocks=plan.partial_src_gpu_blocks,
            partial_dst_ddr_blocks=plan.partial_dst_ddr_blocks,
            partial_valid_tokens=plan.partial_valid_tokens,
            wait_event=compute_done_event,
        )
        self._any_d2h_launched = True
        return ev

    def wait_for_save(self) -> None:
        """Flush unhooked transferable layers in execution order, sync `d2h_stream`,
        and fence TP `/dev/shm`.
        """
        if self._meta is None or self.mover is None:
            return

        if not self._step_initialized and (
            self._meta.has_loads or self._meta.has_saves
        ):
            self.start_load_kv(None)

        for idx_name in self.indexer_layers:
            if self._meta.has_loads and idx_name not in self._waited_layers:
                self.wait_for_layer_load(idx_name)
            if idx_name not in self._saved_layers:
                self.save_kv_layer(idx_name)

        for unit in self.stream_units:
            for lname in unit:
                if self._meta.has_loads and lname not in self._waited_layers:
                    self.wait_for_layer_load(lname)
                if lname not in self._saved_layers:
                    self.save_kv_layer(lname)
                for c_name in self.shared_consumers_by_target.get(lname, ()):
                    if c_name not in self._consumer_attn_done:
                        self.save_kv_layer(c_name)
        self._flush_extension_before_sync()

        if self._any_d2h_launched:
            self.mover.sync_d2h_stream()
            self._any_d2h_launched = False

        if self._tp_barrier is not None and self._tp_shared_group_ids:
            shared_had_loads = any(
                gid in self._meta.group_loads for gid in self._tp_shared_group_ids
            )
            shared_had_saves = any(
                gid in self._meta.group_saves for gid in self._tp_shared_group_ids
            )
            if shared_had_loads:
                self.mover.h2d_stream.synchronize()
            if shared_had_loads or shared_had_saves:
                self._tp_barrier()

    def shutdown(self) -> None:
        if self.mover is not None and self._any_d2h_launched:
            self.mover.sync_d2h_stream()
            self._any_d2h_launched = False
        self.unregister_kv_caches()
