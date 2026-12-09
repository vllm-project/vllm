# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Module 2 (`PR-2`): On-demand Top-K sparse H2D scheduler & worker mixins."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger

from .ddr_pool import OffloadGroupRole, OffloadGroupSpec
from .metadata import GroupLoadPlan
from .mover import EventHandle, StreamHandle
from .sparse_mask import (
    PreparedGroupSparseContext,
    build_sparse_state_mask,
    prepare_group_sparse_context,
)
from .sparse_mover import SparseByteLayerMover
from .sparse_topology import (
    LayerSparseBinding,
    SparseBusKind,
    SparseTopology,
    _resolve_hf_text_config,
    build_sparse_topology,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backend import AttentionMetadata

    from .base_scheduler import BasePrefillOffloadScheduler, _ReqTrackState
    from .base_worker import BasePrefillOffloadWorker

    _SchedBase = BasePrefillOffloadScheduler
    _WorkBase = BasePrefillOffloadWorker
else:
    _SchedBase = object
    _WorkBase = object

logger = init_logger(__name__)


@dataclass(slots=True)
class StagedTopKHandle:
    """Immutable snapshot reference into `TopKMultiBufferPool`."""

    slot_idx: int
    producer_layer: str
    tensor: torch.Tensor
    head_major: bool
    ready_event: EventHandle


class TopKMultiBufferPool:
    """Ring pool of `num_buffers = max(2, lookahead_delta + 1)` device Top-K buffers.

    Prevents producer layer `l`'s `topk_indices_buffer` from being overwritten on
    `compute_stream` before `h2d_stream` (or lookahead consumer `l + Delta`, such
    as `MiniMax-M4` with `Delta = 2` -> `3` buffers) finishes consuming it.
    """

    def __init__(self, max_lookahead_delta: int, device: torch.device) -> None:
        if max_lookahead_delta < 0:
            raise ValueError(
                f"max_lookahead_delta must be >= 0, got {max_lookahead_delta}"
            )
        self.max_lookahead_delta = max_lookahead_delta
        self.num_buffers = max(2, max_lookahead_delta + 1)
        self.device = device
        self._buffers: list[torch.Tensor | None] = [None] * self.num_buffers
        self._read_done_events: list[list[EventHandle]] = [
            [] for _ in range(self.num_buffers)
        ]
        self._cursor: int = 0
        self._consumer_handles: dict[str, StagedTopKHandle] = {}

    def reset_step(self) -> None:
        self._consumer_handles.clear()

    def stage_producer_topk(
        self,
        producer_layer: str,
        topk_indices: torch.Tensor,
        consumer_layers: tuple[str, ...],
        compute_stream: StreamHandle,
        *,
        head_major: bool = False,
    ) -> StagedTopKHandle:
        """Copy `topk_indices` into the next ring buffer slot on `compute_stream`."""
        slot_idx = self._cursor % self.num_buffers
        self._cursor += 1

        prev_read_evs = self._read_done_events[slot_idx]
        if prev_read_evs:
            for prev_ev in prev_read_evs:
                compute_stream.wait_event(prev_ev)
            prev_read_evs.clear()

        buf = self._buffers[slot_idx]
        req_shape = tuple(topk_indices.shape)
        if (
            buf is None
            or buf.dtype != topk_indices.dtype
            or buf.ndim != topk_indices.ndim
            or any(b < s for b, s in zip(buf.shape, req_shape))
        ):
            alloc_shape = (
                req_shape
                if buf is None or buf.ndim != topk_indices.ndim
                else tuple(max(b, s) for b, s in zip(buf.shape, req_shape))
            )
            buf = torch.empty(
                alloc_shape, dtype=topk_indices.dtype, device=topk_indices.device
            )
            self._buffers[slot_idx] = buf

        dst_view = buf[tuple(slice(0, s) for s in req_shape)]
        with compute_stream.activate():
            dst_view.copy_(topk_indices)

        ready_ev = compute_stream.record_event(
            f"topk_staged:{producer_layer}:slot{slot_idx}"
        )
        handle = StagedTopKHandle(
            slot_idx=slot_idx,
            producer_layer=producer_layer,
            tensor=dst_view,
            head_major=head_major,
            ready_event=ready_ev,
        )
        for c_layer in consumer_layers:
            self._consumer_handles[c_layer] = handle
        return handle

    def mark_slot_consumed(
        self, handle: StagedTopKHandle, h2d_stream: StreamHandle
    ) -> EventHandle:
        """Record on `h2d_stream` that `handle.slot_idx` may be reused on
        wrap-around.
        """
        ev = h2d_stream.record_event(
            f"topk_consumed:{handle.producer_layer}:slot{handle.slot_idx}"
        )
        self._read_done_events[handle.slot_idx].append(ev)
        return ev

    def get_consumer_handle(self, consumer_layer: str) -> StagedTopKHandle | None:
        return self._consumer_handles.get(consumer_layer)


def _infer_default_sparse_min_history_tokens(vllm_config: VllmConfig) -> int:
    """Infer model-aware default `sparse_min_history_tokens` (`>= 256`).

    When sequence history is shorter than the model's `index_topk` capacity
    (e.g. `2048` on `DeepSeek-V3.2`/`GLM-5.2` or `2048 * 4 = 8192` tokens on
    `DeepSeek-V4`), upstream indexers skip scoring (`should_skip_indexer_scoring`)
    and 100% of history states are selected anyway; routing those short hits
    onto `FULL_EARLY` avoids synchronous mid-forward H2D fallbacks.
    """
    hf_cfg = _resolve_hf_text_config(vllm_config)
    if hf_cfg is None:
        return 256

    index_topk = getattr(hf_cfg, "index_topk", None)
    if (
        isinstance(index_topk, int)
        and not isinstance(index_topk, bool)
        and index_topk > 0
    ):
        compress_ratio = 1
        for attr in ("kv_compress_ratio", "compress_ratio"):
            val = getattr(hf_cfg, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                compress_ratio = max(compress_ratio, val)
        if compress_ratio == 1 and getattr(hf_cfg, "model_type", None) == "deepseek_v4":
            compress_ratio = 4
        return max(256, index_topk * compress_ratio)

    topk_blks = getattr(hf_cfg, "index_topk_blocks", None)
    blk_sz = getattr(hf_cfg, "index_block_size", 128)
    if (
        isinstance(topk_blks, int)
        and not isinstance(topk_blks, bool)
        and topk_blks > 0
        and isinstance(blk_sz, int)
        and blk_sz > 0
    ):
        return max(256, topk_blks * blk_sz)

    sparse_cfg = getattr(hf_cfg, "sparse_config", None)
    if sparse_cfg is not None:
        sc_topk = (
            sparse_cfg.get("topk")
            if isinstance(sparse_cfg, dict)
            else getattr(sparse_cfg, "topk", None)
        )
        sc_rbs = (
            sparse_cfg.get("region_block_size", 8)
            if isinstance(sparse_cfg, dict)
            else getattr(sparse_cfg, "region_block_size", 8)
        )
        if (
            isinstance(sc_topk, int)
            and not isinstance(sc_topk, bool)
            and sc_topk > 0
            and isinstance(sc_rbs, int)
            and sc_rbs > 0
        ):
            return max(256, sc_topk * sc_rbs)

    return 256


def _partition_early_and_sparse_pages(
    plan: GroupLoadPlan,
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Split `plan.src_ddr_blocks` into `(early_src, early_dst, rem_src, rem_dst)`."""
    n_total = len(plan.src_ddr_blocks)
    if not n_total or not plan.req_spans:
        return [], [], list(plan.src_ddr_blocks), list(plan.dst_gpu_blocks)

    early_src: list[int] = []
    early_dst: list[int] = []
    rem_src: list[int] = []
    rem_dst: list[int] = []
    covered: list[bool] = [False] * n_total

    for span in plan.req_spans:
        if span.num_pages <= 0:
            continue
        p0 = max(0, span.page_offset)
        p1 = min(n_total, span.page_offset + span.num_pages)
        if p1 <= p0:
            continue
        covered[p0:p1] = [True] * (p1 - p0)
        if span.force_full_load:
            early_src.extend(plan.src_ddr_blocks[p0:p1])
            early_dst.extend(plan.dst_gpu_blocks[p0:p1])
        else:
            rem_src.extend(plan.src_ddr_blocks[p0:p1])
            rem_dst.extend(plan.dst_gpu_blocks[p0:p1])

    for idx, was_cov in enumerate(covered):
        if not was_cov:
            early_src.append(plan.src_ddr_blocks[idx])
            early_dst.append(plan.dst_gpu_blocks[idx])

    return early_src, early_dst, rem_src, rem_dst


class SparseLoadSchedulerMixin(_SchedBase):
    """Scheduler policy overrides for standalone on-demand sparse KV loading."""

    def _should_disable_gpu_caching(self) -> bool:
        return super()._should_disable_gpu_caching() or bool(
            getattr(self.config, "enable_sparse_load", False)
        )

    def _should_decide_request_sparse(
        self, h_toks: int, q_toks: int, group_role: OffloadGroupRole
    ) -> bool:
        del q_toks
        if not getattr(self.config, "enable_sparse_load", False):
            return False
        if group_role != OffloadGroupRole.MAIN:
            return False
        min_hist = int(getattr(self.config, "sparse_min_history_tokens", 256))
        return h_toks > 0 and h_toks >= min_hist

    def _select_req_step_route_tag(self, h_toks: int, q_toks: int) -> str:
        if h_toks <= 0:
            return "none"
        if self._should_decide_request_sparse(h_toks, q_toks, OffloadGroupRole.MAIN):
            return "sparse_auto"
        return "full_early"

    def _plan_extension_chunk_load(
        self,
        state: _ReqTrackState,
        group: OffloadGroupSpec,
        h_toks: int,
        gpu_blocks: list[int],
        req_ddr: dict[int, int],
        load_plan: GroupLoadPlan,
    ) -> tuple[int, int, int] | None:
        g_id = group.group_id
        if g_id not in state.ext_ranges_by_group:
            return super()._plan_extension_chunk_load(
                state, group, h_toks, gpu_blocks, req_ddr, load_plan
            )
        # Standalone `enable_sparse_load=True` (`reload_chunk_history=False`):
        # Chunk 1 populated `[sp_start .. sp_end)` sparsely on GPU while keeping
        # `req_ddr` pinned; scatter Chunk 2+'s new Top-K selections from DDR so
        # attention never reads Chunk 1's uninitialized holes.
        g_bs = group.block_size
        sp_start, sp_end = state.ext_ranges_by_group[g_id]
        eff_end_blk = min(sp_end, h_toks // g_bs, len(gpu_blocks))
        span_first_blk = sp_start
        expected_span_pages = max(0, eff_end_blk - sp_start)
        span_hist_tokens = eff_end_blk * g_bs

        for b in range(sp_start, eff_end_blk):
            gpu_blk = gpu_blocks[b]
            ddr_blk = req_ddr.get(b)
            if gpu_blk != 0 and ddr_blk is not None:
                load_plan.src_ddr_blocks.append(ddr_blk)
                load_plan.dst_gpu_blocks.append(gpu_blk)
        return (span_first_blk, expected_span_pages, span_hist_tokens)

    def _resolve_span_force_full(
        self,
        state: _ReqTrackState,
        group: OffloadGroupSpec,
        h_toks: int,
        q_toks: int,
        span_first_blk: int,
        added_pages: int,
        expected_span_pages: int,
    ) -> bool:
        is_sparse = self._should_decide_request_sparse(h_toks, q_toks, group.role)
        force_full = (not is_sparse) or (added_pages != expected_span_pages)
        if not self.config.reload_chunk_history and group.role == OffloadGroupRole.MAIN:
            g_id = group.group_id
            if state.pending_external_tokens > 0 and added_pages > 0 and not force_full:
                state.ext_ranges_by_group[g_id] = (
                    span_first_blk,
                    span_first_blk + added_pages,
                )
            elif force_full and added_pages > 0:
                state.ext_ranges_by_group.pop(g_id, None)
        return force_full


class SparseLoadWorkerMixin(_WorkBase):
    """Worker Hook ② Top-K mask construction, `TopKMultiBufferPool`, and sparse H2D
    mixin.
    """

    mover: SparseByteLayerMover | None  # type: ignore[assignment]

    def _init_worker_extensions(self) -> None:
        super()._init_worker_extensions()
        self.sparse_topology: SparseTopology = SparseTopology({}, {}, 0)
        self.topk_pool: TopKMultiBufferPool | None = None
        self._sparse_ctx_by_group: dict[
            tuple[int, int | None, tuple[str, ...] | None], PreparedGroupSparseContext
        ] = {}
        self._partition_cache_by_group: dict[
            int, tuple[list[int], list[int], list[int], list[int]]
        ] = {}

    def _create_mover(self) -> SparseByteLayerMover:
        assert self.device is not None
        return SparseByteLayerMover(
            device=self.device,
            fg_copy_num_blocks=self.config.fg_copy_num_blocks,
            bg_copy_num_blocks=self.config.bg_copy_num_blocks,
            record_diagnostics=self.config.enable_transfer_diagnostics,
        )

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
        assert self.device is not None
        self.sparse_topology = build_sparse_topology(
            vllm_config=self.vllm_config,
            offload_groups=self.offload_groups,
            registered_layers=relevant_tensors.keys(),
            config=self.config,  # type: ignore[arg-type]
            shared_kv_target_layers=self.shared_consumers_by_target.keys(),
        )
        if self.sparse_topology.has_sparse_layers:
            self.topk_pool = TopKMultiBufferPool(
                max_lookahead_delta=self.sparse_topology.max_lookahead_delta,
                device=self.device,
            )
        else:
            self.topk_pool = None

    def _registration_summary_extra(self) -> list[str]:
        extra = list(super()._registration_summary_extra())
        extra.append(f"sparse_load={getattr(self.config, 'enable_sparse_load', False)}")
        extra.append(f"max_delta={self.sparse_topology.max_lookahead_delta}")
        return extra

    def _teardown_worker_extensions(self) -> None:
        self.sparse_topology = SparseTopology({}, {}, 0)
        self.topk_pool = None
        self._sparse_ctx_by_group.clear()
        self._partition_cache_by_group.clear()
        super()._teardown_worker_extensions()

    def _reset_extension_step_tracking(self) -> None:
        self._sparse_ctx_by_group.clear()
        self._partition_cache_by_group.clear()
        if self.topk_pool is not None:
            self.topk_pool.reset_step()
        super()._reset_extension_step_tracking()

    def _get_partitioned_pages(
        self, group_id: int, plan: GroupLoadPlan
    ) -> tuple[list[int], list[int], list[int], list[int]]:
        cached = self._partition_cache_by_group.get(group_id)
        if cached is None:
            cached = _partition_early_and_sparse_pages(plan)
            self._partition_cache_by_group[group_id] = cached
        return cached

    def _pre_forward_prepare_extensions(self) -> None:
        super()._pre_forward_prepare_extensions()
        if (
            self._meta is not None
            and getattr(self.config, "enable_sparse_load", False)
            and self.sparse_topology.has_sparse_layers
        ):
            for gid, plan in self._meta.group_loads.items():
                if plan.src_ddr_blocks and plan.req_spans:
                    self._get_prepared_sparse_ctx(gid, plan, None)

    def _should_defer_for_sparse(
        self, layer_name: str, plan: GroupLoadPlan
    ) -> LayerSparseBinding | None:
        """Return `LayerSparseBinding` iff `layer_name` has sparse pages to defer for
        Hook ②.
        """
        if (
            not getattr(self.config, "enable_sparse_load", False)
            or not plan.src_ddr_blocks
        ):
            return None
        binding = self.sparse_topology.get_binding(layer_name)
        if binding is None or binding.bus_kind == SparseBusKind.FULL_EARLY:
            return None
        if not plan.req_spans:
            return None
        if not any(s.num_pages > 0 and not s.force_full_load for s in plan.req_spans):
            return None
        return binding

    def _get_prepared_sparse_ctx(
        self,
        group_id: int,
        plan: GroupLoadPlan,
        attn_metadata: Any = None,
        *,
        stream: StreamHandle | None = None,
    ) -> PreparedGroupSparseContext:
        assert self.device is not None
        reorder_thresh: int | None = None
        if attn_metadata is not None:
            n_dec = int(getattr(attn_metadata, "num_decodes", 0) or 0)
            n_pre = int(getattr(attn_metadata, "num_prefills", 0) or 0)
            n_dec_tok = int(getattr(attn_metadata, "num_decode_tokens", 0) or 0)
            if n_dec > 0 and n_pre > 0:
                reorder_thresh = max(1, n_dec_tok // n_dec)

        key = (group_id, reorder_thresh, self._step_request_ids)
        cached = self._sparse_ctx_by_group.get(key)
        if cached is not None:
            return cached
        ctx = prepare_group_sparse_context(
            plan.req_spans,
            len(plan.src_ddr_blocks),
            self.device,
            decode_first_reorder_threshold=reorder_thresh,
            ordered_req_ids=self._step_request_ids,
            stream=stream,
        )
        self._sparse_ctx_by_group[key] = ctx
        return ctx

    def _launch_early_dense_subset_h2d(
        self,
        layer_name: str,
        *,
        foreground: bool,
        wait_event: EventHandle | None = None,
        wait_events: Sequence[EventHandle] = (),
    ) -> EventHandle | None:
        """Prefetch `partial_src_ddr_blocks` + `force_full_load=True` spans ahead of
        Hook ②.
        """
        assert self._meta is not None and self.mover is not None
        if layer_name in self._early_dense_prefetched_layers:
            return self._early_dense_h2d_events.get(layer_name)
        group = self.layer_to_group[layer_name]
        plan = self._meta.group_loads.get(group.group_id)
        if plan is None or plan.is_empty:
            return None

        early_src, early_dst, _, _ = self._get_partitioned_pages(group.group_id, plan)
        has_partial = bool(plan.partial_src_ddr_blocks)
        if not early_src and not has_partial:
            return None

        room_waits = self._pending_room_h2d_waits.pop(layer_name, ())
        merged_waits = (*room_waits, *wait_events)
        view = self.layer_views[layer_name]

        if has_partial and early_src:
            ev_p = self.mover.launch_h2d(
                view,
                src_ddr_blocks=[],
                dst_gpu_blocks=[],
                partial_src_ddr_blocks=plan.partial_src_ddr_blocks,
                partial_dst_gpu_blocks=plan.partial_dst_gpu_blocks,
                partial_valid_tokens=plan.partial_valid_tokens,
                foreground=True,
                wait_event=wait_event,
                wait_events=merged_waits,
            )
            self._partial_prefetched_layers.add(layer_name)
            self._partial_h2d_events[layer_name] = ev_p

            ev = self.mover.launch_h2d(
                view,
                src_ddr_blocks=early_src,
                dst_gpu_blocks=early_dst,
                foreground=foreground,
            )
            self._early_dense_prefetched_layers.add(layer_name)
            self._early_dense_h2d_events[layer_name] = ev
            return ev

        ev = self.mover.launch_h2d(
            view,
            src_ddr_blocks=early_src,
            dst_gpu_blocks=early_dst,
            partial_src_ddr_blocks=plan.partial_src_ddr_blocks,
            partial_dst_gpu_blocks=plan.partial_dst_gpu_blocks,
            partial_valid_tokens=plan.partial_valid_tokens,
            foreground=(True if has_partial else foreground),
            wait_event=wait_event,
            wait_events=merged_waits,
        )
        if has_partial:
            self._partial_prefetched_layers.add(layer_name)
            self._partial_h2d_events[layer_name] = ev
        self._early_dense_prefetched_layers.add(layer_name)
        self._early_dense_h2d_events[layer_name] = ev
        return ev

    def _apply_single_prefetch_layer(
        self,
        lname: str,
        plan: GroupLoadPlan,
        *,
        foreground: bool,
        first_waits: tuple[EventHandle, ...],
    ) -> tuple[EventHandle, ...]:
        if self._should_defer_for_sparse(lname, plan) is not None:
            ev_early = self._launch_early_dense_subset_h2d(
                lname, foreground=foreground, wait_events=first_waits
            )
            if ev_early is not None:
                return ()
            if first_waits:
                prev_w = self._pending_room_h2d_waits.get(lname, ())
                self._pending_room_h2d_waits[lname] = (*prev_w, *first_waits)
            return first_waits
        return super()._apply_single_prefetch_layer(
            lname, plan, foreground=foreground, first_waits=first_waits
        )

    def _launch_partial_write_subset(
        self, layer_name: str, wait_event: EventHandle
    ) -> None:
        self._launch_early_dense_subset_h2d(
            layer_name, foreground=True, wait_event=wait_event
        )

    def _can_launch_sparse_for_consumer_now(
        self,
        consumer_layer: str,
        state_mask: torch.Tensor,
        is_late_bus: bool,
    ) -> bool:
        del consumer_layer, state_mask, is_late_bus
        return True

    def _on_after_topk_ready_dispatch(self, producer_layer: str) -> None:
        del producer_layer

    def on_indexer_topk_ready(
        self,
        indexer_layer_name: str,
        topk_indices: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
        *,
        head_major: bool = False,
        **kwargs: Any,
    ) -> None:
        """Hook ②: build deduplicated sparse mask and launch `SPARSE_LATE` /
        `SPARSE_EARLY` H2D.
        """
        del kwargs
        if (
            self._meta is None
            or self.mover is None
            or not self._meta.has_loads
            or not getattr(self.config, "enable_sparse_load", False)
            or topk_indices.numel() == 0
        ):
            self._on_after_topk_ready_dispatch(indexer_layer_name)
            return

        if not self._step_initialized:
            self.start_load_kv(None)

        bindings = self.sparse_topology.get_consumers_for_indexer(indexer_layer_name)
        if not bindings:
            self._on_after_topk_ready_dispatch(indexer_layer_name)
            return

        active_bindings: list[tuple[LayerSparseBinding, GroupLoadPlan]] = []
        for b in bindings:
            c_name = b.consumer_layer
            if c_name not in self.layer_views or c_name in self._prefetched_layers:
                continue
            group = self.layer_to_group[c_name]
            plan = self._meta.group_loads.get(group.group_id)
            if plan is None or self._should_defer_for_sparse(c_name, plan) is None:
                continue
            active_bindings.append((b, plan))

        if not active_bindings:
            self._on_after_topk_ready_dispatch(indexer_layer_name)
            return

        shardq_indices: torch.Tensor | None = None
        if attn_metadata is not None:
            prefill_md = getattr(attn_metadata, "prefill", None)
            shardq_indices = getattr(prefill_md, "shardq_gather_indices", None)
            if shardq_indices is None:
                shardq_indices = getattr(attn_metadata, "shardq_gather_indices", None)
        if (
            shardq_indices is not None
            and topk_indices.ndim == 2
            and topk_indices.shape[0] > shardq_indices.shape[0]
        ):
            topk_indices = topk_indices[: shardq_indices.shape[0]]

        compute_stream = self.mover.current_compute_stream()
        consumer_names = tuple(b.consumer_layer for b, _ in active_bindings)
        if self.topk_pool is not None:
            staged = self.topk_pool.stage_producer_topk(
                producer_layer=indexer_layer_name,
                topk_indices=topk_indices,
                consumer_layers=consumer_names,
                compute_stream=compute_stream,
                head_major=head_major,
            )
            topk_src = staged.tensor
            self.mover.h2d_stream.wait_event(staged.ready_event)
        else:
            staged = None
            topk_src = topk_indices
            ready_ev = compute_stream.record_event(f"topk_ready:{indexer_layer_name}")
            self.mover.h2d_stream.wait_event(ready_ev)

        shardq_key = (
            (shardq_indices.data_ptr(), tuple(shardq_indices.shape))
            if shardq_indices is not None
            else None
        )
        mask_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        resolved_consumers: list[
            tuple[LayerSparseBinding, GroupLoadPlan, Any, torch.Tensor]
        ] = []
        for binding, plan in active_bindings:
            c_name = binding.consumer_layer
            view = self.layer_views[c_name]
            spec = view.spec
            ctx = self._get_prepared_sparse_ctx(
                spec.group_id, plan, attn_metadata, stream=self.mover.h2d_stream
            )
            m_key = (
                spec.group_id,
                spec.num_heads,
                spec.num_states,
                spec.tokens_per_state,
                binding.granularity,
                binding.sparse_block_size,
                binding.init_blocks,
                binding.local_blocks,
                binding.indexer_tokens_per_state,
                shardq_key,
            )
            state_mask = mask_cache.get(m_key)
            if state_mask is None:
                state_mask = build_sparse_state_mask(
                    topk_src,
                    ctx,
                    spec,
                    binding,
                    self.mover.h2d_stream,
                    head_major=head_major,
                    shardq_gather_indices=shardq_indices,
                    skip_force_full_spans=True,
                )
                mask_cache[m_key] = state_mask
            resolved_consumers.append((binding, plan, view, state_mask))

        if staged is not None and self.topk_pool is not None:
            self.topk_pool.mark_slot_consumed(staged, self.mover.h2d_stream)

        for binding, plan, view, state_mask in resolved_consumers:
            c_name = binding.consumer_layer
            is_late_bus = binding.bus_kind == SparseBusKind.SPARSE_LATE
            if not self._can_launch_sparse_for_consumer_now(
                c_name, state_mask, is_late_bus
            ):
                continue

            if c_name not in self._early_dense_prefetched_layers:
                self._launch_early_dense_subset_h2d(c_name, foreground=is_late_bus)
            room_waits = self._pending_room_h2d_waits.pop(c_name, ())
            ev = self.mover.launch_sparse_h2d(
                view,
                src_ddr_blocks=plan.src_ddr_blocks,
                dst_gpu_blocks=plan.dst_gpu_blocks,
                state_mask=state_mask,
                foreground=is_late_bus,
                wait_events=room_waits,
            )
            self._prefetched_layers.add(c_name)
            self._h2d_events[c_name] = ev

        self._on_after_topk_ready_dispatch(indexer_layer_name)


__all__ = [
    "SparseLoadSchedulerMixin",
    "SparseLoadWorkerMixin",
    "StagedTopKHandle",
    "TopKMultiBufferPool",
    "_infer_default_sparse_min_history_tokens",
    "_partition_early_and_sparse_pages",
]
