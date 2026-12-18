# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-resident dual-clock execution engine for dynamic-chunking LMs.

`DualClockExecutor` drives any `DualClockModel` across chunked prefills,
multi-group paged KV caches, CUDA 13 conditional `WHILE`/`IF` graphs, and
monolithic periodic macro-graphs on single-GPU, TP, and DP+EP deployments.
"""

import time
from collections.abc import Sequence
from contextlib import contextmanager
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import (
    get_dp_group,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    graph_capture,
)
from vllm.forward_context import is_forward_context_available, set_forward_context
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.fa_utils import (
    flash_attn_varlen_func,
    get_flash_attn_version,
    reshape_and_cache_flash,
)
from vllm.v1.worker.gpu.dynamic_chunk.cond_graph import ConditionalMacroGraph
from vllm.v1.worker.gpu.dynamic_chunk.config import DynamicChunkConfig
from vllm.v1.worker.gpu.dynamic_chunk.ops import (
    age_priority_compact,
    gather_group_kv_metadata,
)
from vllm.v1.worker.gpu.dynamic_chunk.policy import (
    SchedulePlan,
    StageCostCurve,
    effective_stretch_limit,
    select_execution_plan,
    solve_conditional_schedule,
    solve_periodic_schedule,
)
from vllm.v1.worker.gpu.dynamic_chunk.protocol import DualClockModel

WIDTH_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256)
P_ADAPT_BINS: tuple[float, ...] = (0.12, 0.18, 0.24, 0.32, 0.45, 0.60, 0.80)


def _nearest_p_bin(p_val: float) -> float:
    return min(P_ADAPT_BINS, key=lambda b: abs(b - p_val))


def _is_iota_rows(rows: Sequence[int]) -> bool:
    return bool(rows) and int(rows[0]) == 0 and int(rows[-1]) == len(rows) - 1


def _append_emitted_tokens(
    row_mask: torch.Tensor,
    tokens: torch.Tensor,
    eos_mask: torch.Tensor,
    active_slots: torch.Tensor,
    finished_pool: torch.Tensor,
    ignore_eos_pool: torch.Tensor,
    out_tokens: torch.Tensor,
    out_counts: torch.Tensor,
) -> None:
    """Append `tokens[r]` into `out_tokens[r, out_counts[r]]` on GPU."""
    _, max_w = out_tokens.shape
    cols = out_counts.clamp(min=0, max=max_w - 1).unsqueeze(1)
    cur_vals = out_tokens.gather(1, cols).squeeze(1)
    write_vals = torch.where(row_mask, tokens.to(out_tokens.dtype), cur_vals)
    out_tokens.scatter_(1, cols, write_vals.unsqueeze(1))
    out_counts.add_(row_mask.to(torch.int32))

    sink_slot = finished_pool.shape[0] - 1
    safe_slots = torch.where(active_slots >= 0, active_slots.long(), sink_slot)
    valid_eos = (
        row_mask & eos_mask & (~ignore_eos_pool[safe_slots]) & (active_slots >= 0)
    )
    finished_pool[safe_slots] = torch.where(valid_eos, True, finished_pool[safe_slots])


def _scatter_serviced_tokens(
    active_slots: torch.Tensor,
    glob_slots: torch.Tensor,
    glob_tokens: torch.Tensor,
    glob_eos: torch.Tensor,
    finished_pool: torch.Tensor,
    ignore_eos_pool: torch.Tensor,
    out_tokens: torch.Tensor,
    out_counts: torch.Tensor,
) -> None:
    """Map tokens emitted by `glob_slots` back to `active_slots` rows on GPU."""
    match = (active_slots[:, None] >= 0) & (
        active_slots[:, None] == glob_slots[None, :]
    )
    hit_row = match.any(dim=1)
    src_idx = match.to(torch.int32).argmax(dim=1)
    _append_emitted_tokens(
        hit_row,
        glob_tokens[src_idx],
        glob_eos[src_idx],
        active_slots,
        finished_pool,
        ignore_eos_pool,
        out_tokens,
        out_counts,
    )


class DualClockExecutor:
    """GPU-resident dual-clock execution engine driving `DualClockModel`."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: DualClockModel,
        cfg: DynamicChunkConfig,
        max_num_reqs: int,
        max_model_len: int,
        max_out_width: int,
        device: torch.device,
    ) -> None:
        self.vllm_config = vllm_config
        self.model = model
        self.cfg = cfg
        self.max_num_reqs = int(max_num_reqs)
        self.max_model_len = int(max_model_len)
        self.max_out_width = max(1, int(max_out_width))
        self.device = device

        p_cfg = vllm_config.parallel_config
        self.tp_size = int(getattr(p_cfg, "tensor_parallel_size", 1))
        self.dp_size = int(getattr(p_cfg, "data_parallel_size", 1))
        self.dp_rank = int(getattr(p_cfg, "data_parallel_rank", 0))
        self.is_moe_model = bool(hasattr(model, "moe_layers"))
        self.needs_dp_moe_sync = self.is_moe_model and self.dp_size > 1

        self.buckets: tuple[int, ...] = tuple(
            sorted(
                {b for b in WIDTH_BUCKETS if b <= self.max_num_reqs}
                | {1, self.max_num_reqs}
            )
        )

        self.model.allocate_slot_pools(self.max_num_reqs, device)

        self.sink_slot = self.max_num_reqs
        n_pool = self.max_num_reqs + 1
        self.chunk_lens = torch.zeros((n_pool,), device=device, dtype=torch.int32)
        self.stalled = torch.zeros((n_pool,), device=device, dtype=torch.bool)
        self.stage1_stalled = torch.zeros((n_pool,), device=device, dtype=torch.bool)
        self.wait_age = torch.zeros((n_pool,), device=device, dtype=torch.int32)
        self.finished = torch.zeros((n_pool,), device=device, dtype=torch.bool)
        self.slot_ignore_eos = torch.zeros((n_pool,), device=device, dtype=torch.bool)
        self.slot_temps = torch.zeros((n_pool,), device=device, dtype=torch.float32)

        p_init = float(cfg.boundary_prob_hint or model.expected_boundary_prob)
        self.slot_p: list[float] = [p_init] * n_pool
        self.slot_pf_bytes: list[int] = [0] * n_pool
        self.slot_pf_chunks: list[int] = [0] * n_pool

        max_b = self.buckets[-1]
        is_cuda = device.type == "cuda"
        self._is_cuda = is_cuda
        self._live_p_ewma: float = p_init
        self.active_slots_buf = torch.full(
            (max_b,), -1, device=device, dtype=torch.int32
        )
        self.active_temps_buf = torch.zeros(
            (max_b,), device=device, dtype=torch.float32
        )
        self.glob_temps_buf = torch.zeros((max_b,), device=device, dtype=torch.float32)
        self.step_out_tokens = torch.zeros(
            (max_b, self.max_out_width), device=device, dtype=torch.int32
        )
        self.step_out_counts = torch.zeros((max_b,), device=device, dtype=torch.int32)

        self.glob_slots_buf = torch.full((max_b,), -1, device=device, dtype=torch.int32)
        self.glob_pos_buf = torch.zeros((max_b,), device=device, dtype=torch.int32)
        self.glob_seqlens_buf = torch.zeros((max_b,), device=device, dtype=torch.int32)
        self.glob_slot_map_buf = torch.full(
            (max_b,), -1, device=device, dtype=torch.int64
        )
        self.glob_slot_map_bufs: list[torch.Tensor] = [self.glob_slot_map_buf]
        self.glob_out_tokens = torch.zeros((max_b,), device=device, dtype=torch.int32)
        self.glob_out_eos = torch.zeros((max_b,), device=device, dtype=torch.bool)

        self._rows_gpu_i64 = torch.zeros((max_b,), device=device, dtype=torch.long)

        # Pre-allocated pinned staging rings avoid per-step cudaHostAlloc stalls.
        self._stage_ring_depth = 8
        self._stage_i32_idx = 0
        self._stage_i64_idx = 0
        self._stage_ring_i32 = torch.empty(
            (self._stage_ring_depth, max_b),
            dtype=torch.int32,
            device="cpu",
            pin_memory=is_cuda,
        )
        self._stage_ring_i64 = torch.empty(
            (self._stage_ring_depth, max_b),
            dtype=torch.long,
            device="cpu",
            pin_memory=is_cuda,
        )
        self.due_count_gpu = torch.zeros((1,), device=device, dtype=torch.int32)

        self.kv_caches: list[torch.Tensor] = []
        self.attn_layers: list[Any] = []
        self.attn_builders: list[Any] = []
        self.src_block_tables: list[torch.Tensor] = []
        self.group_block_sizes: list[int] = [16]
        self.layer_kv_group_ids: list[int] = []
        self.glob_btable_bufs: list[torch.Tensor] = []
        self.src_block_table: torch.Tensor | None = None
        self.glob_btable_buf: torch.Tensor | None = None
        self.block_size: int = 16
        self.fa_version: int = get_flash_attn_version() or 3
        self._prefill_kv_cache_key: tuple[int, int] | None = None
        self._prefill_kv_group_maps: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        self._decode_meta_by_group_cap: list[dict[int, Any]] = []
        self._local_graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self._global_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._mono_graphs: dict[tuple[int, int, int, bool], torch.cuda.CUDAGraph] = {}
        self._cond_graphs: dict[
            tuple[int, tuple[int, ...], bool, bool], ConditionalMacroGraph
        ] = {}
        self._graph_pool: Any = None
        self._capture_stream: torch.cuda.Stream | None = None
        self._dp_symm_mem_comm: Any = None
        self._graphs_enabled: bool = False

        self.loc_curve: StageCostCurve | None = None
        self.glob_curve: StageCostCurve | None = None
        self._plans_by_batch: dict[int, SchedulePlan] = {}
        self._periodic_plans_by_p_bkt: dict[tuple[float, int], SchedulePlan] = {}
        self._cond_plans_by_p_bkt: dict[tuple[float, int], SchedulePlan] = {}
        self._cond_het_plans_by_p_bkt: dict[tuple[float, int], SchedulePlan] = {}
        self._prev_n_act: int = 0
        self._stable_batch_steps: int = 0

    def smallest_bucket(self, count: int) -> int:
        c = max(1, int(count))
        for b in self.buckets:
            if b >= c:
                return b
        return self.buckets[-1]

    def reset_request_slot(
        self, req_index: int, temperature: float, ignore_eos: bool = False
    ) -> None:
        """Reset all dual-clock state for `req_index` on arrival or removal."""
        self.model.reset_slot(req_index)
        self.chunk_lens[req_index].zero_()
        self.stalled[req_index].fill_(False)
        self.stage1_stalled[req_index].fill_(False)
        self.wait_age[req_index].zero_()
        self.finished[req_index].fill_(False)
        self.slot_ignore_eos[req_index].fill_(bool(ignore_eos))
        self.slot_temps[req_index].fill_(float(max(0.0, temperature)))
        self.slot_p[req_index] = float(
            self.cfg.boundary_prob_hint or self.model.expected_boundary_prob
        )
        self.slot_pf_bytes[req_index] = 0
        self.slot_pf_chunks[req_index] = 0

    def _stage_padded_i32(
        self, seq: Sequence[int], width: int, dst_gpu: torch.Tensor
    ) -> None:
        n = len(seq)
        idx = self._stage_i32_idx
        self._stage_i32_idx = (idx + 1) & (self._stage_ring_depth - 1)
        buf = self._stage_ring_i32[idx, :width]
        arr = buf.numpy()
        if n > 0:
            arr[:n] = seq
        if width > n:
            arr[n:width] = -1
        dst_gpu[:width].copy_(buf, non_blocking=True)

    def _stage_i64(self, seq: Sequence[int], dst_gpu: torch.Tensor) -> torch.Tensor:
        n = len(seq)
        idx = self._stage_i64_idx
        self._stage_i64_idx = (idx + 1) & (self._stage_ring_depth - 1)
        buf = self._stage_ring_i64[idx, :n]
        buf.numpy()[:] = seq
        out = dst_gpu[:n]
        out.copy_(buf, non_blocking=True)
        return out

    def bind_kv_cache(
        self,
        kv_caches: Sequence[torch.Tensor],
        attn_layers: Sequence[Any],
        attn_builders: Sequence[Any],
        src_block_tables: Sequence[torch.Tensor],
        group_block_sizes: Sequence[int],
        layer_kv_group_ids: Sequence[int],
        num_gpu_blocks: int,
    ) -> None:
        """Bind KV cache tensors, multi-group block tables, and attn builders."""
        del num_gpu_blocks
        # Invalidate any previously captured graphs since KV cache views and
        # per-group block-table / slot-mapping buffers are being rebound.
        self._local_graphs.clear()
        self._global_graphs.clear()
        self._mono_graphs.clear()
        self._cond_graphs.clear()
        self._graph_pool = None
        self.kv_caches = list(kv_caches)
        self.attn_layers = list(attn_layers)
        self.attn_builders = list(attn_builders)
        self.group_block_sizes = [int(bs) for bs in group_block_sizes]
        self.block_size = self.group_block_sizes[0]
        self.layer_kv_group_ids = [int(g) for g in layer_kv_group_ids]
        self.src_block_tables = list(src_block_tables)
        self.src_block_table = self.src_block_tables[0]

        max_b = self.buckets[-1]
        num_groups = len(self.src_block_tables)
        self.glob_btable_bufs = [
            torch.zeros(
                (max_b, int(bt.shape[1])), device=self.device, dtype=torch.int32
            )
            for bt in self.src_block_tables
        ]
        self.glob_btable_buf = self.glob_btable_bufs[0]
        self.glob_slot_map_bufs = [self.glob_slot_map_buf] + [
            torch.full((max_b,), -1, device=self.device, dtype=torch.int64)
            for _ in range(1, num_groups)
        ]

        cg_max_splits = max(
            1,
            int(
                getattr(
                    self.vllm_config.attention_config,
                    "flash_attn_max_num_splits_for_cuda_graph",
                    1,
                )
            ),
        )
        self._decode_meta_by_group_cap = [{} for _ in range(num_groups)]
        for gid in range(num_groups):
            builder = self.attn_builders[min(gid, len(self.attn_builders) - 1)]
            for cap in self.buckets:
                q_cpu = torch.arange(cap + 1, dtype=torch.int32)
                q_gpu = q_cpu.to(device=self.device)
                common = CommonAttentionMetadata(
                    query_start_loc=q_gpu,
                    query_start_loc_cpu=q_cpu,
                    seq_lens=self.glob_seqlens_buf[:cap],
                    num_reqs=cap,
                    num_actual_tokens=cap,
                    max_query_len=1,
                    max_seq_len=self.max_model_len,
                    block_table_tensor=self.glob_btable_bufs[gid][:cap],
                    slot_mapping=self.glob_slot_map_bufs[gid][:cap],
                    causal=True,
                )
                meta = builder.build_for_cudagraph_capture(common)
                # Outer CUDA graph mode is NONE because DualClockExecutor manages
                # its own inner CUDA graphs. Ensure FlashAttention never falls
                # back to non-CG-compatible dynamic split-KV heuristics (0).
                if getattr(meta, "max_num_splits", None) == 0:
                    meta.max_num_splits = (
                        1
                        if getattr(meta, "scheduler_metadata", None) is None
                        else cg_max_splits
                    )
                self._decode_meta_by_group_cap[gid][cap] = meta

    @contextmanager
    def _moe_context(
        self,
        num_tokens: int,
        num_tokens_across_dp: torch.Tensor | None = None,
        is_padding: torch.Tensor | None = None,
        cg_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ):
        if not self.is_moe_model and is_forward_context_available():
            yield
            return
        dp_toks = num_tokens_across_dp
        if dp_toks is None and self.dp_size > 1:
            dp_toks = torch.full((self.dp_size,), int(num_tokens), dtype=torch.int32)
        with set_forward_context(
            None,
            self.vllm_config,
            num_tokens=int(num_tokens),
            num_tokens_across_dp=dp_toks,
            cudagraph_runtime_mode=cg_mode,
            is_padding=is_padding,
        ):
            yield

    def _prefill_attn_layer(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        max_seqlen_q: int,
        seqused_k: torch.Tensor,
        max_seqlen_k: int,
        active_sids: torch.Tensor,
        token_sids: torch.Tensor,
        pos_ids: torch.Tensor,
        sliding_window: tuple[int, int] | None,
    ) -> torch.Tensor:
        layer = self.attn_layers[layer_idx]
        kv_cache = self.kv_caches[layer_idx]
        gid = (
            self.layer_kv_group_ids[layer_idx]
            if layer_idx < len(self.layer_kv_group_ids)
            else 0
        )
        cache_key = (id(active_sids), id(pos_ids))
        if self._prefill_kv_cache_key != cache_key:
            self._prefill_kv_cache_key = cache_key
            self._prefill_kv_group_maps.clear()
        kv_pair = self._prefill_kv_group_maps.get(gid)
        if kv_pair is None:
            bt_g = self.src_block_tables[gid]
            bs_g = self.group_block_sizes[gid]
            phys_blks = bt_g[token_sids, pos_ids // bs_g].to(torch.int64)
            slot_mapping = phys_blks * bs_g + (pos_ids % bs_g)
            block_table = bt_g[active_sids]
            kv_pair = (slot_mapping, block_table)
            self._prefill_kv_group_maps[gid] = kv_pair
        slot_mapping, block_table = kv_pair

        head_size = q.shape[-1]
        key_cache, value_cache = kv_cache.transpose(1, 2).split(head_size, dim=-1)
        reshape_and_cache_flash(
            k,
            v,
            key_cache,
            value_cache,
            slot_mapping,
            layer.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )
        out = torch.empty_like(q)
        win = list(sliding_window) if sliding_window is not None else None
        flash_attn_varlen_func(
            q=q.contiguous(),
            k=key_cache,
            v=value_cache,
            out=out,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=int(max_seqlen_q),
            seqused_k=seqused_k,
            max_seqlen_k=int(max_seqlen_k),
            softmax_scale=float(layer.impl.scale),
            causal=True,
            window_size=win,
            block_table=block_table,
            fa_version=self.fa_version,
        )
        return out

    def run_prefill_batch(
        self,
        slot_ids: Sequence[int],
        byte_slices: Sequence[torch.Tensor],
        is_first_slices: Sequence[bool],
        is_last_slices: Sequence[bool],
        temperatures: Sequence[float],
    ) -> tuple[list[int], list[int]]:
        """Execute single- or multi-slice chunked prefill across `slot_ids`."""
        with self._on_exec_stream(), gpu_sync_allowed():
            return self._run_prefill_batch_impl(
                slot_ids, byte_slices, is_first_slices, is_last_slices, temperatures
            )

    def _run_prefill_batch_impl(
        self,
        slot_ids: Sequence[int],
        byte_slices: Sequence[torch.Tensor],
        is_first_slices: Sequence[bool],
        is_last_slices: Sequence[bool],
        temperatures: Sequence[float],
    ) -> tuple[list[int], list[int]]:
        assert self.src_block_table is not None
        self._prefill_kv_cache_key = None
        self._prefill_kv_group_maps.clear()

        if not self.needs_dp_moe_sync:
            if not slot_ids:
                return [], []
            total_b = sum(int(s.numel()) for s in byte_slices)
            with self._moe_context(max(1, total_b)):
                new_chunks, first_toks = self.model.prefill_batch(
                    slot_ids=slot_ids,
                    byte_slices=byte_slices,
                    is_first_slices=is_first_slices,
                    is_last_slices=is_last_slices,
                    temperatures=temperatures,
                    chunk_lens_pool=self.chunk_lens,
                    prefill_attn=self._prefill_attn_layer,
                )
        else:
            vote = torch.zeros((self.dp_size,), dtype=torch.int32)
            vote[self.dp_rank] = len(slot_ids)
            get_dp_group().cpu_all_reduce_(vote)
            if int(vote.sum().item()) == 0:
                return [], []
            new_chunks, first_toks = self.model.prefill_batch(
                slot_ids=slot_ids,
                byte_slices=byte_slices,
                is_first_slices=is_first_slices,
                is_last_slices=is_last_slices,
                temperatures=temperatures,
                chunk_lens_pool=self.chunk_lens,
                prefill_attn=self._prefill_attn_layer,
            )

        for sid, b_slice, is_first, n_ch in zip(
            slot_ids, byte_slices, is_first_slices, new_chunks
        ):
            s = int(sid)
            if 0 <= s < len(self.slot_p):
                if is_first:
                    self.slot_pf_bytes[s] = 0
                    self.slot_pf_chunks[s] = 0
                self.slot_pf_bytes[s] += int(b_slice.numel())
                self.slot_pf_chunks[s] += int(n_ch)
                if self.slot_pf_bytes[s] >= 16:
                    self.slot_p[s] = min(
                        0.95,
                        max(
                            0.04,
                            float(self.slot_pf_chunks[s])
                            / float(self.slot_pf_bytes[s]),
                        ),
                    )
        total_pf_bytes = sum(int(s.numel()) for s in byte_slices)
        if total_pf_bytes >= 16 and new_chunks:
            p_obs = min(0.95, max(0.04, float(sum(new_chunks)) / float(total_pf_bytes)))
            self._live_p_ewma = 0.25 * self._live_p_ewma + 0.75 * p_obs
            if self.tp_size > 1 and get_tensor_model_parallel_world_size() > 1:
                p_sync = torch.tensor([self._live_p_ewma], dtype=torch.float64)
                get_tp_group().cpu_all_reduce_(p_sync)
                self._live_p_ewma = float(p_sync[0].item() / float(self.tp_size))
        if self.needs_dp_moe_sync:
            dp_p = torch.tensor([self._live_p_ewma], dtype=torch.float64)
            get_dp_group().cpu_all_reduce_(dp_p)
            self._live_p_ewma = float(dp_p[0].item() / float(self.dp_size))
        return new_chunks, first_toks

    def _make_decode_attn_runner(self, cap: int):
        metas = [grp_map[cap] for grp_map in self._decode_meta_by_group_cap]
        for gid, meta in enumerate(metas):
            self.attn_builders[
                min(gid, len(self.attn_builders) - 1)
            ].update_draft_decode_metadata(meta)

        def _run(
            layer_idx: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            layer = self.attn_layers[layer_idx]
            kv_cache = self.kv_caches[layer_idx]
            gid = (
                self.layer_kv_group_ids[layer_idx]
                if layer_idx < len(self.layer_kv_group_ids)
                else 0
            )
            meta = metas[gid]
            out = torch.empty_like(q)
            layer.impl.do_kv_cache_update(layer, k, v, kv_cache, meta.slot_mapping)
            layer.impl.forward(layer, q, k, v, kv_cache, meta, output=out)
            return out

        return _run

    def _compact_for_global(
        self, active_slots: torch.Tensor, b_bkt: int, cap: int
    ) -> None:
        assert self.src_block_table is not None and self.glob_btable_buf is not None
        age_priority_compact(
            active_slots,
            b_bkt,
            self.stalled,
            self.wait_age,
            self.chunk_lens,
            self.src_block_table,
            self.block_size,
            cap,
            self.glob_slots_buf[:cap],
            self.glob_pos_buf[:cap],
            self.glob_seqlens_buf[:cap],
            self.glob_slot_map_buf[:cap],
            self.glob_btable_buf[:cap],
            self.due_count_gpu,
            use_age_priority=self.cfg.use_age_priority,
        )
        for gid in range(1, len(self.src_block_tables)):
            gather_group_kv_metadata(
                self.glob_slots_buf[:cap],
                self.glob_pos_buf[:cap],
                self.glob_seqlens_buf[:cap],
                self.src_block_tables[gid],
                self.glob_slot_map_bufs[gid][:cap],
                self.glob_btable_bufs[gid][:cap],
                self.group_block_sizes[gid],
            )

    def _run_local_ticks_eager(self, b_bkt: int, tau: int) -> None:
        active = self.active_slots_buf[:b_bkt]
        temps = self.active_temps_buf[:b_bkt]
        out_toks = self.step_out_tokens[:b_bkt]
        out_cnts = self.step_out_counts[:b_bkt]
        safe = torch.where(active >= 0, active.long(), self.sink_slot)
        temps.copy_(
            torch.where(active >= 0, self.slot_temps[safe], self.glob_temps_buf[:b_bkt])
        )

        for _ in range(tau):
            run_mask = (active >= 0) & (~self.stalled[safe]) & (~self.finished[safe])
            pre_slots = torch.where(run_mask, active, -1)
            hit0 = self.model.local_pre_step(pre_slots)

            if self.model.is_two_stage:
                s0_hit = run_mask & hit0
                hit2 = self.model.stage1_pre_step(torch.where(s0_hit, active, -1))
                only_s1 = s0_hit & (~hit2)
                self.model.stage1_post_step(torch.where(only_s1, active, -1))
                glob_hit = s0_hit & hit2
                self.stalled[safe] = torch.where(glob_hit, True, self.stalled[safe])
                self.stage1_stalled[safe] = torch.where(
                    glob_hit, True, self.stage1_stalled[safe]
                )
                post_mask = run_mask & (~glob_hit)
            else:
                self.stalled[safe] = torch.where(
                    run_mask & hit0, True, self.stalled[safe]
                )
                post_mask = run_mask & (~hit0)

            post_slots = torch.where(post_mask, active, -1)
            toks, eos = self.model.local_post_step(post_slots, temps)
            _append_emitted_tokens(
                post_mask,
                toks,
                eos,
                active,
                self.finished,
                self.slot_ignore_eos,
                out_toks,
                out_cnts,
            )

    def _run_global_only_eager(
        self,
        cap: int,
        dp_tokens: torch.Tensor | None = None,
        cg_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        g_slots = self.glob_slots_buf[:cap]
        g_pos = self.glob_pos_buf[:cap]
        decode_attn = self._make_decode_attn_runner(cap)
        with self._moe_context(
            cap, dp_tokens, is_padding=(g_slots < 0), cg_mode=cg_mode
        ):
            self.model.global_step(g_slots, g_pos, decode_attn)
        g_safe = torch.where(g_slots >= 0, g_slots.long(), self.sink_slot)
        if self.model.is_two_stage:
            self.stage1_stalled[g_safe] = torch.where(
                g_slots >= 0, False, self.stage1_stalled[g_safe]
            )
            self.model.stage1_post_step(g_slots)
        g_temps = torch.where(
            g_slots >= 0, self.slot_temps[g_safe], self.glob_temps_buf[:cap]
        )
        g_toks, g_eos = self.model.local_post_step(g_slots, g_temps)
        self.glob_out_tokens[:cap].copy_(g_toks)
        self.glob_out_eos[:cap].copy_(g_eos)

    def _run_global_and_post_eager(
        self,
        b_bkt: int,
        cap: int,
        dp_tokens: torch.Tensor | None = None,
        cg_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        self._run_global_only_eager(cap, dp_tokens=dp_tokens, cg_mode=cg_mode)
        _scatter_serviced_tokens(
            self.active_slots_buf[:b_bkt],
            self.glob_slots_buf[:cap],
            self.glob_out_tokens[:cap],
            self.glob_out_eos[:cap],
            self.finished,
            self.slot_ignore_eos,
            self.step_out_tokens[:b_bkt],
            self.step_out_counts[:b_bkt],
        )

    def _run_monolithic_macro_eager(
        self,
        b_bkt: int,
        tau: int,
        cap: int,
        cg_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        self.step_out_counts[:b_bkt].zero_()
        self._run_local_ticks_eager(b_bkt, tau)
        self._compact_for_global(self.active_slots_buf[:b_bkt], b_bkt, cap)
        self._run_global_and_post_eager(b_bkt, cap, cg_mode=cg_mode)

    @torch.inference_mode()
    def calibrate_and_capture(
        self, use_cudagraphs: bool, stream: torch.cuda.Stream | None = None
    ) -> None:
        """Profile stage latency curves and capture inner CUDA graphs."""
        with self._on_exec_stream(stream) as exec_s:
            self._calibrate_and_capture_impl(use_cudagraphs, exec_s)

    def _calibrate_and_capture_impl(
        self, use_cudagraphs: bool, stream: torch.cuda.Stream | None = None
    ) -> None:
        assert self.src_block_table is not None and self.glob_btable_buf is not None
        if not self.needs_dp_moe_sync:
            dummy_p = torch.ones((4,), device=self.device, dtype=torch.long)
            self.run_prefill_batch([0], [dummy_p], [True], [True], [0.0])
            self.reset_request_slot(0, 0.0)

        self.active_slots_buf.fill_(-1)
        self.glob_slots_buf.fill_(-1)
        self.glob_seqlens_buf.zero_()
        for sm_buf in self.glob_slot_map_bufs:
            sm_buf.fill_(-1)
        self._compact_for_global(
            self.active_slots_buf[: self.buckets[-1]],
            self.buckets[-1],
            self.buckets[0],
        )

        loc_ms_list: list[float] = []
        glob_ms_list: list[float] = []
        iters = 8
        self._sync_all_ranks()

        for w in self.buckets:
            for _ in range(3):
                self._run_local_ticks_eager(w, 1)
                self._run_global_only_eager(w)
            if self._is_cuda:
                torch.accelerator.synchronize()

            t0 = time.perf_counter()
            for _ in range(iters):
                self._run_local_ticks_eager(w, 1)
            if self._is_cuda:
                torch.accelerator.synchronize()
            loc_ms_list.append(((time.perf_counter() - t0) * 1000.0) / iters)

            t0 = time.perf_counter()
            for _ in range(iters):
                self._run_global_only_eager(w)
            if self._is_cuda:
                torch.accelerator.synchronize()
            glob_ms_list.append(((time.perf_counter() - t0) * 1000.0) / iters)

        loc_ms_list, glob_ms_list = self._reduce_calibration(loc_ms_list, glob_ms_list)

        self._graphs_enabled = bool(use_cudagraphs and self._is_cuda)
        if self._graphs_enabled and self._capture_stream is None:
            self._capture_stream = stream or torch.cuda.Stream(device=self.device)
        cap_base_stream = stream or self._capture_stream
        if self._graphs_enabled:
            assert cap_base_stream is not None
            self._sync_all_ranks()
            with graph_capture(device=self.device, stream=cap_base_stream) as gc_ctx:
                cap_stream = gc_ctx.stream
                for w in self.buckets:
                    self._capture_callable(
                        self._local_graphs,
                        (w, 1),
                        lambda bb=w: self._run_local_ticks_eager(bb, 1),
                        cap_stream,
                    )
                for cap in self.buckets:
                    self._capture_callable(
                        self._global_graphs,
                        cap,
                        lambda cc=cap: self._run_global_only_eager(
                            cc, cg_mode=CUDAGraphMode.FULL
                        ),
                        cap_stream,
                    )
            self._sync_all_ranks()

            cg_loc_ms: list[float] = []
            cg_glob_ms: list[float] = []
            for w in self.buckets:
                lg = self._local_graphs[(w, 1)]
                gg = self._global_graphs[w]
                lg.replay()
                gg.replay()
                torch.accelerator.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    lg.replay()
                torch.accelerator.synchronize()
                cg_loc_ms.append(((time.perf_counter() - t0) * 1000.0) / iters)
                t0 = time.perf_counter()
                for _ in range(iters):
                    gg.replay()
                torch.accelerator.synchronize()
                cg_glob_ms.append(((time.perf_counter() - t0) * 1000.0) / iters)

            loc_ms_list, glob_ms_list = self._reduce_calibration(cg_loc_ms, cg_glob_ms)

        max_b = self.buckets[-1]
        self.loc_curve = StageCostCurve.from_points(
            self.buckets, loc_ms_list, max_b, bucket_step=True
        )
        self.glob_curve = StageCostCurve.from_points(
            self.buckets, glob_ms_list, max_b, bucket_step=True
        )

        p_hint = self.cfg.boundary_prob_hint or self.model.expected_boundary_prob
        self._live_p_ewma = float(p_hint)
        self._plans_by_batch = {
            b_bkt: self._build_plan_for_batch(b_bkt, p_hint) for b_bkt in self.buckets
        }

        self._periodic_plans_by_p_bkt.clear()
        self._cond_plans_by_p_bkt.clear()
        self._cond_het_plans_by_p_bkt.clear()
        tau_lim_cond = min(
            self.cfg.macro_horizon
            if self.cfg.macro_horizon > 0
            else self.max_out_width,
            self.max_out_width,
        )
        for p_bin in P_ADAPT_BINS:
            for b_bkt in self.buckets:
                cands = [c for c in self.buckets if c <= b_bkt]
                loc_ms = self.loc_curve.cost(b_bkt)
                glob_ms = self.glob_curve.cost(b_bkt)
                homog_stretch = effective_stretch_limit(
                    self.cfg.max_stretch, loc_ms, glob_ms, heterogeneous=False
                )
                het_stretch = effective_stretch_limit(
                    self.cfg.max_stretch, loc_ms, glob_ms, heterogeneous=True
                )
                solved = solve_periodic_schedule(
                    batch_size=b_bkt,
                    boundary_prob=p_bin,
                    loc_curve=self.loc_curve,
                    glob_curve=self.glob_curve,
                    candidate_caps=cands,
                    max_tau=min(8, self.max_out_width),
                    max_stretch=homog_stretch,
                    mono_min_batch=(
                        1 if self.needs_dp_moe_sync else self.cfg.mono_min_batch
                    ),
                )
                self._periodic_plans_by_p_bkt[(p_bin, b_bkt)] = SchedulePlan(
                    policy="periodic",
                    tau=min(solved.tau, self.max_out_width),
                    event_cap=self.smallest_bucket(solved.event_cap),
                    threshold_k=0,
                    monolithic=True if self.needs_dp_moe_sync else solved.monolithic,
                    bytes_per_sec=solved.bytes_per_sec,
                    ms_per_byte=solved.ms_per_byte,
                    step_stretch=solved.step_stretch,
                    mean_global_batch=solved.mean_global_batch,
                    global_fire_rate=solved.global_fire_rate,
                )
                c_homog = solve_conditional_schedule(
                    batch_size=b_bkt,
                    boundary_prob=p_bin,
                    loc_curve=self.loc_curve,
                    glob_curve=self.glob_curve,
                    candidate_caps=cands,
                    max_staleness=self.cfg.max_staleness,
                    max_stretch=homog_stretch,
                )
                self._cond_plans_by_p_bkt[(p_bin, b_bkt)] = SchedulePlan(
                    policy="conditional",
                    tau=tau_lim_cond,
                    event_cap=self.smallest_bucket(c_homog.event_cap),
                    threshold_k=c_homog.threshold_k,
                    monolithic=True,
                    bytes_per_sec=c_homog.bytes_per_sec,
                    ms_per_byte=c_homog.ms_per_byte,
                    step_stretch=c_homog.step_stretch,
                    mean_global_batch=c_homog.mean_global_batch,
                    global_fire_rate=c_homog.global_fire_rate,
                )
                c_het = solve_conditional_schedule(
                    batch_size=b_bkt,
                    boundary_prob=p_bin,
                    loc_curve=self.loc_curve,
                    glob_curve=self.glob_curve,
                    candidate_caps=cands,
                    max_staleness=self.cfg.max_staleness,
                    max_stretch=het_stretch,
                )
                self._cond_het_plans_by_p_bkt[(p_bin, b_bkt)] = SchedulePlan(
                    policy="conditional",
                    tau=tau_lim_cond,
                    event_cap=self.smallest_bucket(c_het.event_cap),
                    threshold_k=c_het.threshold_k,
                    monolithic=True,
                    bytes_per_sec=c_het.bytes_per_sec,
                    ms_per_byte=c_het.ms_per_byte,
                    step_stretch=c_het.step_stretch,
                    mean_global_batch=c_het.mean_global_batch,
                    global_fire_rate=c_het.global_fire_rate,
                )

        if not self._graphs_enabled:
            return

        assert cap_base_stream is not None
        needed_local: set[tuple[int, int]] = set()
        needed_mono: set[tuple[int, int, int]] = set()

        if self.cfg.policy in ("periodic", "auto"):
            for (_, b_bkt), m_plan in self._periodic_plans_by_p_bkt.items():
                e_bkt = self.smallest_bucket(min(m_plan.event_cap, b_bkt))
                if m_plan.monolithic:
                    needed_mono.add((b_bkt, m_plan.tau, e_bkt))
                elif (b_bkt, m_plan.tau) not in self._local_graphs:
                    needed_local.add((b_bkt, m_plan.tau))

        for b in self.buckets:
            plan = self._plans_by_batch[b]
            b_bkt = self.smallest_bucket(b)
            e_bkt = self.smallest_bucket(min(plan.event_cap, b_bkt))
            if plan.policy == "periodic":
                if plan.monolithic:
                    needed_mono.add((b_bkt, plan.tau, e_bkt))
                elif (b_bkt, plan.tau) not in self._local_graphs:
                    needed_local.add((b_bkt, plan.tau))

        if self.cfg.macro_horizon > 0:
            t_exp = min(self.cfg.macro_horizon, self.max_out_width)
            for b_bkt in self.buckets:
                e_bkt = self.smallest_bucket(min(self.cfg.event_cap or b_bkt, b_bkt))
                needed_mono.add((b_bkt, t_exp, e_bkt))
                if (b_bkt, t_exp) not in self._local_graphs:
                    needed_local.add((b_bkt, t_exp))

        self._sync_all_ranks()
        with graph_capture(device=self.device, stream=cap_base_stream) as gc_ctx:
            cap_stream = gc_ctx.stream
            for b_bkt, tau in sorted(needed_local):
                self._capture_callable(
                    self._local_graphs,
                    (b_bkt, tau),
                    lambda bb=b_bkt, tt=tau: self._run_local_ticks_eager(bb, tt),
                    cap_stream,
                )
            for b_bkt, tau, cap in sorted(needed_mono):
                self._capture_callable(
                    self._mono_graphs,
                    (b_bkt, tau, cap, bool(self.cfg.use_age_priority)),
                    lambda bb=b_bkt, tt=tau, cc=cap: self._run_monolithic_macro_eager(
                        bb, tt, cc, cg_mode=CUDAGraphMode.FULL
                    ),
                    cap_stream,
                )
            for b_bkt in self.buckets:
                for bcaps, use_w in self._needed_cond_specs_for_policy(b_bkt):
                    self._capture_cond_graph(b_bkt, bcaps, use_w, cap_stream)
        self._sync_all_ranks()

    def _reduce_calibration(
        self, loc_ms: list[float], glob_ms: list[float]
    ) -> tuple[list[float], list[float]]:
        n_b = len(self.buckets)
        if self.tp_size > 1 and get_tensor_model_parallel_world_size() > 1:
            cal_vec = torch.tensor(loc_ms + glob_ms, dtype=torch.float64)
            get_tp_group().cpu_all_reduce_(cal_vec)
            cal_vec /= float(self.tp_size)
            loc_ms = cal_vec[:n_b].tolist()
            glob_ms = cal_vec[n_b:].tolist()
        if self.needs_dp_moe_sync:
            cal_dp = torch.tensor(loc_ms + glob_ms, dtype=torch.float64)
            get_dp_group().cpu_all_reduce_(cal_dp)
            cal_dp /= float(self.dp_size)
            loc_ms = cal_dp[:n_b].tolist()
            glob_ms = cal_dp[n_b:].tolist()
        return loc_ms, glob_ms

    def _compact_branch_caps(self, b_bkt: int, cap_max: int) -> tuple[int, ...]:
        hi = self.smallest_bucket(min(max(1, int(cap_max)), int(b_bkt)))
        if self.is_moe_model:
            if hi <= 8:
                return (hi,)
            if hi <= 32:
                return tuple(sorted({8, hi}))
            return tuple(sorted({16, hi}))
        if hi <= 24:
            return (hi,)
        lo = self.smallest_bucket(max(16, hi // 2))
        return tuple(sorted({lo, hi})) if lo < hi else (hi,)

    def _cond_spec_for_policy(
        self, pol: str, b_bkt: int, e_cap: int
    ) -> tuple[tuple[int, ...], bool]:
        if self.needs_dp_moe_sync or (
            self.tp_size > 1 and pol in ("conditional", "auto")
        ):
            return (self.smallest_bucket(min(e_cap, b_bkt)),), True
        if self.tp_size > 1 and pol == "periodic":
            return self._compact_branch_caps(b_bkt, e_cap), False
        if pol in ("conditional", "auto"):
            return self._compact_branch_caps(b_bkt, e_cap), True
        return (self.smallest_bucket(min(e_cap, b_bkt)),), True

    def _needed_cond_specs_for_policy(
        self, b_bkt: int
    ) -> set[tuple[tuple[int, ...], bool]]:
        plan = self._plans_by_batch.get(b_bkt)
        e_cap = self.smallest_bucket(min(plan.event_cap, b_bkt)) if plan else b_bkt
        pol = self.cfg.policy
        if pol == "periodic" and plan is not None and plan.monolithic:
            return set()
        specs: set[tuple[tuple[int, ...], bool]] = {
            self._cond_spec_for_policy(pol, b_bkt, e_cap)
        }
        if pol in ("conditional", "auto"):
            for tbl in (self._cond_plans_by_p_bkt, self._cond_het_plans_by_p_bkt):
                for (_, bb), cp in tbl.items():
                    if bb == b_bkt:
                        specs.add(
                            self._cond_spec_for_policy(
                                "conditional",
                                b_bkt,
                                self.smallest_bucket(min(cp.event_cap, b_bkt)),
                            )
                        )
        return specs

    def _sync_all_ranks(self) -> None:
        if self._is_cuda:
            torch.accelerator.synchronize()
        if self.tp_size > 1 and get_tensor_model_parallel_world_size() > 1:
            get_tp_group().barrier()
        if self.needs_dp_moe_sync:
            get_dp_group().barrier()

    @contextmanager
    def _on_exec_stream(self, stream: torch.cuda.Stream | None = None):
        """Serialize eager, capture, and replay ops onto one non-default stream."""
        if not self._is_cuda:
            yield None
            return
        if self._capture_stream is None:
            self._capture_stream = stream or torch.cuda.Stream(device=self.device)
        exec_s = self._capture_stream
        caller = torch.cuda.current_stream(self.device)
        if caller == exec_s:
            yield exec_s
            return
        exec_s.wait_stream(caller)
        try:
            with torch.cuda.stream(exec_s):
                yield exec_s
        finally:
            caller.wait_stream(exec_s)

    def _capture_cond_graph(
        self,
        b_bkt: int,
        branch_caps: tuple[int, ...],
        use_while: bool,
        stream: torch.cuda.Stream,
    ) -> ConditionalMacroGraph:
        key = (
            int(b_bkt),
            tuple(branch_caps),
            bool(use_while),
            bool(self.cfg.use_age_priority),
        )
        existing = self._cond_graphs.get(key)
        if existing is not None:
            return existing

        self.active_slots_buf.fill_(-1)
        self.glob_slots_buf.fill_(-1)
        self.glob_seqlens_buf.zero_()
        for sm_buf in self.glob_slot_map_bufs:
            sm_buf.fill_(-1)
        if self._graph_pool is None:
            self._graph_pool = torch.cuda.graph_pool_handle()

        dp_toks_by_cap = (
            {c: torch.full((self.dp_size,), c, dtype=torch.int32) for c in branch_caps}
            if self.needs_dp_moe_sync
            else {}
        )
        sync_pynccl = None
        sync_symm_mem = None
        sync_rank = 0
        if self.needs_dp_moe_sync:
            dp_grp = get_dp_group()
            sync_pynccl = getattr(dp_grp.device_communicator, "pynccl_comm", None)
            if self._dp_symm_mem_comm is None:
                from vllm.distributed.device_communicators.symm_mem import (
                    SymmMemCommunicator,
                )

                self._dp_symm_mem_comm = SymmMemCommunicator(
                    group=dp_grp.cpu_group,
                    device=self.device,
                    max_size_override=4096,
                )
            sync_symm_mem = self._dp_symm_mem_comm
            sync_group = dp_grp.device_group
            sync_world_size = self.dp_size
            sync_rank = self.dp_rank
            sum_across_ranks = True
        else:
            sync_group = None
            sync_world_size = 1
            sum_across_ranks = False

        def _glob_branch(cap: int, bb: int = b_bkt) -> None:
            self._compact_for_global(self.active_slots_buf[:bb], bb, cap)
            self._run_global_and_post_eager(
                bb, cap, dp_tokens=dp_toks_by_cap.get(cap), cg_mode=CUDAGraphMode.FULL
            )

        cg = ConditionalMacroGraph(
            b_bkt=b_bkt,
            branch_caps=branch_caps,
            active_slots_buf=self.active_slots_buf,
            step_out_counts=self.step_out_counts,
            stalled=self.stalled,
            finished=self.finished,
            wait_age=self.wait_age,
            local_tick_fn=lambda bb=b_bkt: self._run_local_ticks_eager(bb, 1),
            global_branch_fn=_glob_branch,
            # Keep conditional WHILE/IF child graphs on a dedicated pool so
            # sibling graphs in `self._graph_pool` cannot alias child-graph
            # temporary allocations.
            graph_pool=None,
            stream=stream,
            use_while=use_while,
            unconditional_global=bool(self.needs_dp_moe_sync),
            sync_pynccl=sync_pynccl,
            sync_symm_mem=sync_symm_mem,
            sync_group=sync_group,
            sync_world_size=sync_world_size,
            sync_rank=sync_rank,
            sum_across_ranks=sum_across_ranks,
            barrier_fn=self._sync_all_ranks,
        )
        self._cond_graphs[key] = cg
        return cg

    def _capture_callable(
        self,
        store: dict[Any, torch.cuda.CUDAGraph],
        key: Any,
        fn: Any,
        stream: torch.cuda.Stream,
    ) -> None:
        self.active_slots_buf.fill_(-1)
        self.glob_slots_buf.fill_(-1)
        self.glob_seqlens_buf.zero_()
        for sm_buf in self.glob_slot_map_bufs:
            sm_buf.fill_(-1)
        with torch.cuda.stream(stream):
            fn()
            fn()
        self._sync_all_ranks()
        if self._graph_pool is None:
            self._graph_pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with (
            torch.cuda.stream(stream),
            torch.cuda.graph(graph, pool=self._graph_pool, stream=stream),
        ):
            fn()
        self._sync_all_ranks()
        store[key] = graph

    def _build_plan_for_batch(
        self, batch_size: int, boundary_prob: float
    ) -> SchedulePlan:
        assert self.loc_curve is not None and self.glob_curve is not None
        pol = self.cfg.policy
        cands = [b for b in self.buckets if b <= batch_size] + [batch_size]
        homog_stretch = effective_stretch_limit(
            self.cfg.max_stretch,
            self.loc_curve.cost(batch_size),
            self.glob_curve.cost(batch_size),
            heterogeneous=False,
        )

        if pol == "periodic":
            if self.cfg.macro_horizon > 0:
                t = min(self.cfg.macro_horizon, self.max_out_width)
                cap = self.smallest_bucket(
                    min(self.cfg.event_cap or batch_size, batch_size)
                )
                mono = batch_size >= self.cfg.mono_min_batch
                return SchedulePlan(
                    "periodic", t, cap, 0, mono, 0.0, 0.0, 1.0, float(cap), 1.0 / t
                )
            solved = solve_periodic_schedule(
                batch_size=batch_size,
                boundary_prob=boundary_prob,
                loc_curve=self.loc_curve,
                glob_curve=self.glob_curve,
                candidate_caps=cands,
                max_tau=min(8, self.max_out_width),
                max_stretch=homog_stretch,
                mono_min_batch=(
                    1 if self.needs_dp_moe_sync else self.cfg.mono_min_batch
                ),
            )
            return SchedulePlan(
                policy="periodic",
                tau=min(solved.tau, self.max_out_width),
                event_cap=self.smallest_bucket(solved.event_cap),
                threshold_k=0,
                monolithic=solved.monolithic,
                bytes_per_sec=solved.bytes_per_sec,
                ms_per_byte=solved.ms_per_byte,
                step_stretch=solved.step_stretch,
                mean_global_batch=solved.mean_global_batch,
                global_fire_rate=solved.global_fire_rate,
            )

        tau_lim = min(
            self.cfg.macro_horizon
            if self.cfg.macro_horizon > 0
            else self.max_out_width,
            self.max_out_width,
        )
        if self.cfg.threshold_k > 0:
            k_val = min(self.cfg.threshold_k, batch_size)
            cap = self.smallest_bucket(
                min(self.cfg.event_cap or batch_size, batch_size)
            )
            return SchedulePlan(
                "conditional",
                tau_lim,
                cap,
                k_val,
                True,
                0.0,
                0.0,
                1.0,
                float(k_val),
                boundary_prob,
            )

        solved_c = solve_conditional_schedule(
            batch_size=batch_size,
            boundary_prob=boundary_prob,
            loc_curve=self.loc_curve,
            glob_curve=self.glob_curve,
            candidate_caps=cands,
            max_staleness=self.cfg.max_staleness,
            max_stretch=homog_stretch,
        )
        cond_p = SchedulePlan(
            policy="conditional",
            tau=tau_lim,
            event_cap=self.smallest_bucket(solved_c.event_cap),
            threshold_k=solved_c.threshold_k,
            monolithic=True,
            bytes_per_sec=solved_c.bytes_per_sec,
            ms_per_byte=solved_c.ms_per_byte,
            step_stretch=solved_c.step_stretch,
            mean_global_batch=solved_c.mean_global_batch,
            global_fire_rate=solved_c.global_fire_rate,
        )
        if pol == "conditional":
            return cond_p

        per_s = solve_periodic_schedule(
            batch_size=batch_size,
            boundary_prob=boundary_prob,
            loc_curve=self.loc_curve,
            glob_curve=self.glob_curve,
            candidate_caps=cands,
            max_tau=min(8, self.max_out_width),
            max_stretch=homog_stretch,
            mono_min_batch=(1 if self.needs_dp_moe_sync else self.cfg.mono_min_batch),
        )
        per_p = SchedulePlan(
            policy="periodic",
            tau=min(per_s.tau, self.max_out_width),
            event_cap=self.smallest_bucket(per_s.event_cap),
            threshold_k=0,
            monolithic=True if self.needs_dp_moe_sync else per_s.monolithic,
            bytes_per_sec=per_s.bytes_per_sec,
            ms_per_byte=per_s.ms_per_byte,
            step_stretch=per_s.step_stretch,
            mean_global_batch=per_s.mean_global_batch,
            global_fire_rate=per_s.global_fire_rate,
        )
        _, chosen = select_execution_plan(
            num_active=batch_size,
            per_plan=per_p,
            cond_plan=cond_p,
            p_mean=boundary_prob,
        )
        return chosen

    def _select_heterogeneous_plan(
        self, b_bkt: int, active_slots: Sequence[int]
    ) -> SchedulePlan | None:
        n_pool = len(self.slot_p)
        ps = [self.slot_p[int(s)] for s in active_slots if 0 <= int(s) < n_pool]
        if not ps:
            return None
        p_mean = sum(ps) / len(ps)
        ps_sorted = sorted(ps)
        p_hi = ps_sorted[min(len(ps_sorted) - 1, int(0.85 * len(ps_sorted)))]
        if (
            (p_hi - p_mean) >= 0.12
            and self.loc_curve is not None
            and self.glob_curve is not None
        ):
            seen: set[tuple[int, int]] = set()
            best_p: SchedulePlan | None = None
            best_score = -1.0
            loc_ms = self.loc_curve.cost(b_bkt)
            for p_g in P_ADAPT_BINS:
                cand = self._periodic_plans_by_p_bkt.get((p_g, b_bkt))
                if cand is None or (cand.tau, cand.event_cap) in seen:
                    continue
                seen.add((cand.tau, cand.event_cap))
                t_c = cand.tau
                tail_vel = (1.0 - (1.0 - p_hi) ** t_c) / p_hi
                if t_c > 1 and (float(t_c) / max(tail_vel, 1e-9)) > 1.45:
                    continue
                het_bytes = sum((1.0 - (1.0 - p_i) ** t_c) / p_i for p_i in ps)
                step_ms = t_c * loc_ms + self.glob_curve.cost(cand.event_cap) + 0.04
                score = het_bytes / max(step_ms, 1e-6)
                if score > best_score:
                    best_score = score
                    best_p = cand
            if best_p is not None:
                return best_p
        return self._periodic_plans_by_p_bkt.get((_nearest_p_bin(p_mean), b_bkt))

    def _slot_hazard_stats(
        self, active_slots: Sequence[int] | None
    ) -> tuple[float, float, float]:
        if not active_slots:
            return self._live_p_ewma, 0.0, 0.0
        n_pool = len(self.slot_p)
        ps = [self.slot_p[int(s)] for s in active_slots if 0 <= int(s) < n_pool]
        if not ps:
            return self._live_p_ewma, 0.0, 0.0
        p_mean = sum(ps) / len(ps)
        ps_sorted = sorted(ps)
        p_lo = ps_sorted[int(0.15 * (len(ps_sorted) - 1))]
        p_hi = ps_sorted[min(len(ps_sorted) - 1, int(0.85 * len(ps_sorted)))]
        return p_mean, max(0.0, p_hi - p_lo), abs(p_mean - self._live_p_ewma)

    def get_plan(
        self,
        num_active: int,
        active_slots: Sequence[int] | None = None,
        *,
        batch_changed: bool = False,
        override_stats: tuple[float, float, float] | None = None,
    ) -> SchedulePlan:
        n = max(1, min(int(num_active), self.buckets[-1]))
        b_bkt = self.smallest_bucket(n)
        pol = self.cfg.policy
        p_mean, het_spread, p_shift = (
            override_stats
            if override_stats is not None
            else self._slot_hazard_stats(active_slots)
        )
        p_bin = _nearest_p_bin(p_mean)

        if (
            pol == "periodic"
            and self.cfg.macro_horizon == 0
            and self._periodic_plans_by_p_bkt
        ):
            if self.cfg.heterogeneous_p and active_slots:
                het = self._select_heterogeneous_plan(b_bkt, active_slots)
                if het is not None:
                    return het
            adap = self._periodic_plans_by_p_bkt.get((p_bin, b_bkt))
            if adap is not None:
                return adap

        if (
            pol == "conditional"
            and self.cfg.threshold_k == 0
            and self._cond_plans_by_p_bkt
        ):
            tbl = (
                self._cond_het_plans_by_p_bkt
                if het_spread >= 0.10
                else self._cond_plans_by_p_bkt
            )
            c_adap = tbl.get((p_bin, b_bkt))
            if c_adap is not None:
                return c_adap

        if pol == "auto" and self.cfg.macro_horizon == 0 and self.cfg.threshold_k == 0:
            per_p = (
                self._select_heterogeneous_plan(b_bkt, active_slots)
                if (self.cfg.heterogeneous_p and active_slots)
                else None
            ) or self._periodic_plans_by_p_bkt.get((p_bin, b_bkt))
            c_tbl = (
                self._cond_het_plans_by_p_bkt
                if het_spread >= 0.10
                else self._cond_plans_by_p_bkt
            )
            cond_p = c_tbl.get((p_bin, b_bkt))
            if per_p is not None and cond_p is not None:
                _, chosen = select_execution_plan(
                    num_active=n,
                    per_plan=per_p,
                    cond_plan=cond_p,
                    p_mean=p_mean,
                    het_spread=het_spread,
                    p_shift=p_shift,
                    batch_changed=batch_changed,
                )
                return chosen

        plan = self._plans_by_batch.get(b_bkt) or self._plans_by_batch.get(n)
        if plan is not None:
            return plan
        return SchedulePlan(
            "conditional" if pol == "auto" else pol,
            max(1, self.cfg.macro_horizon or 4),
            b_bkt,
            1,
            n >= self.cfg.mono_min_batch,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
        )

    def _execute_core_step_into_buffers(
        self, decode_req_indices: Sequence[int]
    ) -> None:
        """Run one zero-sync dual-clock step into `step_out_tokens[:n_act]`."""
        n_act = len(decode_req_indices)
        b_bkt = self.smallest_bucket(n_act) if n_act > 0 else 1

        b_run = b_bkt
        tot_act_dp = n_act
        max_act_dp = n_act
        override_stats: tuple[float, float, float] | None = None
        if self.needs_dp_moe_sync:
            p_loc, het_loc, sh_loc = self._slot_hazard_stats(decode_req_indices)
            act_vec = torch.zeros((self.dp_size + 3,), dtype=torch.int32)
            act_vec[self.dp_rank] = n_act
            act_vec[self.dp_size] = round(p_loc * 10000) if n_act > 0 else 0
            act_vec[self.dp_size + 1] = 1 if het_loc >= 0.10 else 0
            act_vec[self.dp_size + 2] = 1 if sh_loc >= 0.05 else 0
            get_dp_group().cpu_all_reduce_(act_vec)
            rank_acts = act_vec[: self.dp_size]
            max_act_dp = int(rank_acts.max().item())
            tot_act_dp = int(rank_acts.sum().item())
            if max_act_dp == 0:
                return
            n_nonempty = max(1, int((rank_acts > 0).sum().item()))
            p_dp = float(act_vec[self.dp_size].item()) / (10000.0 * n_nonempty)
            het_dp = 0.20 if int(act_vec[self.dp_size + 1].item()) > 0 else 0.0
            sh_dp = 0.10 if int(act_vec[self.dp_size + 2].item()) > 0 else 0.0
            override_stats = (p_dp, het_dp, sh_dp)
            b_run = self.smallest_bucket(max_act_dp)

        if max_act_dp == self._prev_n_act:
            self._stable_batch_steps += 1
        else:
            self._prev_n_act = max_act_dp
            self._stable_batch_steps = 0
        batch_changed = self._stable_batch_steps < 2

        plan = self.get_plan(
            max(1, max_act_dp),
            active_slots=None if self.needs_dp_moe_sync else decode_req_indices,
            batch_changed=batch_changed,
            override_stats=override_stats,
        )
        pol = plan.policy

        self._stage_padded_i32(decode_req_indices, b_run, self.active_slots_buf)
        safe = torch.where(
            self.active_slots_buf[:b_run] >= 0,
            self.active_slots_buf[:b_run].long(),
            self.sink_slot,
        )
        e_cap = self.smallest_bucket(min(plan.event_cap, b_run))
        age_key = bool(self.cfg.use_age_priority)

        if self._graphs_enabled:
            if pol == "periodic" and plan.monolithic:
                tau = min(plan.tau, self.max_out_width)
                if n_act > 0:
                    self.model.prepare_decode_slots(decode_req_indices, extra_steps=tau)
                mono_g = self._mono_graphs.get((b_run, tau, e_cap, age_key))
                if mono_g is not None:
                    mono_g.replay()
                    return

            bcaps, use_w = self._cond_spec_for_policy(pol, b_run, e_cap)
            cond_g = self._cond_graphs.get((b_run, bcaps, use_w, age_key))
            if cond_g is not None:
                if pol == "periodic":
                    tau = min(plan.tau, self.max_out_width)
                    if n_act > 0:
                        self.model.prepare_decode_slots(
                            decode_req_indices, extra_steps=tau
                        )
                    if use_w:
                        k_inf = (
                            b_run * (self.dp_size if self.needs_dp_moe_sync else 1) + 1
                        )
                        cond_g.replay(k_inf, tau, 1_000_000, e_cap, flush_on_tau=True)
                    else:
                        cond_g.replay(1, 1, 1_000_000, e_cap, flush_on_tau=True)
                    return

                tau_lim = min(
                    self.cfg.macro_horizon
                    if self.cfg.macro_horizon > 0
                    else self.max_out_width,
                    self.max_out_width,
                )
                if n_act > 0:
                    self.model.prepare_decode_slots(
                        decode_req_indices, extra_steps=tau_lim
                    )
                k_base = max(1, min(plan.threshold_k, max(1, max_act_dp)))
                k_req = (
                    max(
                        1,
                        min(
                            round(k_base * tot_act_dp / max(1, max_act_dp)),
                            tot_act_dp,
                        ),
                    )
                    if self.needs_dp_moe_sync
                    else k_base
                )
                cond_g.replay(
                    k_req, tau_lim, self.cfg.max_staleness, e_cap, flush_on_tau=False
                )
                return

        # Eager fallback when CUDA graphs are disabled (e.g. enforce_eager or CPU).
        if pol == "periodic":
            tau = min(plan.tau, self.max_out_width)
            if n_act > 0:
                self.model.prepare_decode_slots(decode_req_indices, extra_steps=tau)
            dp_toks = (
                torch.full((self.dp_size,), e_cap, dtype=torch.int32)
                if self.needs_dp_moe_sync
                else None
            )
            self.step_out_counts[:b_run].zero_()
            if n_act > 0:
                self._run_local_ticks_eager(b_run, tau)
            self._compact_for_global(self.active_slots_buf[:b_run], b_run, e_cap)
            self._run_global_and_post_eager(b_run, e_cap, dp_tokens=dp_toks)
            return

        tau_lim = min(
            self.cfg.macro_horizon
            if self.cfg.macro_horizon > 0
            else self.max_out_width,
            self.max_out_width,
        )
        k_req = max(1, min(plan.threshold_k, max(1, n_act)))
        age_lim = self.cfg.max_staleness
        self.step_out_counts[:b_run].zero_()
        active = self.active_slots_buf[:b_run]
        if n_act > 0:
            self.model.prepare_decode_slots(decode_req_indices, extra_steps=tau_lim)
        should_fire = False
        u_observed = 0
        for step_i in range(1, tau_lim + 1):
            if n_act > 0:
                self._run_local_ticks_eager(b_run, 1)
                unfin_mask = (active >= 0) & (~self.finished[safe])
                due_mask = unfin_mask & self.stalled[safe]
                ages = torch.where(
                    due_mask, self.wait_age[safe], torch.zeros_like(self.wait_age[safe])
                )
                u_observed = int(due_mask.to(torch.int32).sum().item())
                max_age = int(ages.max().item()) if b_run > 0 else 0
                unfin = int(unfin_mask.to(torch.int32).sum().item())
            else:
                due_mask = torch.zeros((b_run,), device=self.device, dtype=torch.bool)
                u_observed, max_age, unfin = 0, 0, 0
            should_fire = u_observed > 0 and (
                u_observed >= k_req
                or (unfin > 0 and u_observed >= unfin)
                or max_age >= age_lim
            )
            if not should_fire and n_act > 0:
                self.wait_age[safe] = torch.where(
                    due_mask, self.wait_age[safe] + 1, self.wait_age[safe]
                )
            if should_fire or unfin == 0 or step_i >= tau_lim:
                break
        if should_fire:
            run_cap = self.smallest_bucket(min(max(1, u_observed), e_cap))
            dp_toks = (
                torch.full((self.dp_size,), run_cap, dtype=torch.int32)
                if self.needs_dp_moe_sync
                else None
            )
            self._compact_for_global(active, b_run, run_cap)
            self._run_global_and_post_eager(b_run, run_cap, dp_tokens=dp_toks)

    def execute_decode_batch(
        self,
        decode_req_indices: Sequence[int],
        out_tokens_gpu: torch.Tensor,
        out_counts_gpu: torch.Tensor,
        decode_batch_rows: Sequence[int],
    ) -> None:
        """Run one dual-clock decode macro-step across `decode_req_indices`."""
        with self._on_exec_stream():
            n_act = len(decode_req_indices)
            if n_act == 0 and not self.needs_dp_moe_sync:
                return
            assert self.src_block_table is not None and self.glob_btable_buf is not None
            self._execute_core_step_into_buffers(decode_req_indices)
            if n_act > 0:
                if _is_iota_rows(decode_batch_rows):
                    out_tokens_gpu[:n_act].copy_(self.step_out_tokens[:n_act])
                    out_counts_gpu[:n_act].copy_(self.step_out_counts[:n_act])
                else:
                    row_idx = self._stage_i64(decode_batch_rows, self._rows_gpu_i64)
                    out_tokens_gpu.index_copy_(0, row_idx, self.step_out_tokens[:n_act])
                    out_counts_gpu.index_copy_(0, row_idx, self.step_out_counts[:n_act])
