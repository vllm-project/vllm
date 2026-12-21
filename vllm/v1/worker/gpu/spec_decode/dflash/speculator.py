# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import copy
import inspect
import os
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig, replace
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    get_kv_cache_spec_sliding_window,
)
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cp_utils import cp_local_slot
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager
from vllm.v1.worker.gpu.spec_decode.dflash.utils import (
    load_dflash_model,
    window_context_rows,
)
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    get_eagle3_aux_layers_from_config,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.utils import get_parallel_drafting_token_id
from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)


class DFlashSpeculator(DraftModelSpeculator):
    _speculator_name = "DFlash"  # For logging, so we can share methods with subclasses
    maps_slot_mapping = True
    # Every draft step builds (or updates in its graph) its own attention metadata.
    reads_target_draft_attn_metadata = False

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        parallel_config = vllm_config.parallel_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        vllm_config = copy.copy(vllm_config)
        vllm_config.parallel_config = replace(
            parallel_config,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=(
                parallel_config.decode_context_parallel_size
                if speculative_config.draft_model_config.use_mla
                else 1
            ),
        )
        super().__init__(vllm_config, device)

        self.hidden_states = torch.zeros(
            self.max_num_tokens, self.hidden_size, dtype=self.dtype, device=device
        )

        # Multimodal inputs not currently supported.
        self.supports_mm_inputs = False

        # Each request emits exactly (bonus + N mask) query tokens per step.
        self.num_query_per_req = 1 + self.num_speculative_steps

        self.parallel_drafting_token_id = get_parallel_drafting_token_id(
            self.draft_model_config.hf_config
        )

        from vllm.model_executor.models.qwen3_dflash import dflash_has_any_non_causal

        self.requires_non_causal = dflash_has_any_non_causal(
            self.draft_model_config.hf_config
        )

        # Whether the anchor query position is itself a prediction. DFlash default uses
        # the anchor as the bonus token (only mask tokens predict); DSpark samples from
        # the anchor and the N-1 mask token positions. See _prepare_dflash_inputs_kernel
        dflash_config = (
            getattr(self.draft_model_config.hf_config, "dflash_config", None) or {}
        )
        if dflash_config.get("sample_from_anchor", False):
            raise ValueError(
                "sample_from_anchor=True is not supported for DFlash. "
                "DFlash uses a fixed 1+N query layout where the anchor "
                "is the bonus token."
            )
        self.sample_from_anchor = False

        # Context positions for the K/V precompute, populated by prepare_dflash_inputs.
        self.context_positions = torch.zeros(
            self.max_num_tokens, dtype=torch.int64, device=device
        )

        # Fixed-address inputs of the FULL graph's context step: the target's aux
        # hidden states and, for an anchor that reads them, the rejected counts.
        self._aux_staging: torch.Tensor | None = None
        self._num_rejected: torch.Tensor | None = None
        # The FULL graph's context step on a side stream (``_context_stream``).
        self._context_side_stream: torch.cuda.Stream | None = None
        aux_layers = get_eagle3_aux_layers_from_config(speculative_config)
        cudagraph_mode = vllm_config.compilation_config.cudagraph_mode
        # K31CH_AUX_INPLACE=1: the target's captured decode steps write their aux
        # hidden states straight into these staged rows (the target's
        # set_graph_output_sinks): no graph output copies, no concat. It then covers
        # every target capture size as well.
        self._aux_in_place = os.environ.get("K31CH_AUX_INPLACE", "0") == "1"
        self._combine_in_place = False  # (load_model)
        if aux_layers and cudagraph_mode.decode_mode() == CUDAGraphMode.FULL:
            rows = self._num_graph_context_tokens(self.max_num_reqs)
            if self._aux_in_place:
                capture = vllm_config.compilation_config.max_cudagraph_capture_size
                rows = max(rows, capture or 0)
            self._aux_staging = torch.zeros(
                rows,
                len(aux_layers) * vllm_config.model_config.get_hidden_size(),
                dtype=self.dtype,
                device=device,
            )

        # Per-mask-token sampling buffers. Flattened from (num_reqs, num_spec_tokens).
        max_num_sampled_tokens = self.max_num_reqs * self.num_speculative_steps
        self.sample_indices = torch.zeros(
            max_num_sampled_tokens, dtype=torch.int64, device=device
        )
        self.sample_pos = torch.zeros(
            max_num_sampled_tokens, dtype=torch.int64, device=device
        )
        # -1 marks an inert sampling row. CUDA graph capture can execute the
        # full buffer before a real batch has populated it, so zero would make
        # every padding row scatter into request slot 0.
        self.sample_idx_mapping = torch.full(
            (max_num_sampled_tokens,), -1, dtype=torch.int64, device=device
        )
        # [0, 1, ..., N-1, 0, 1, ..., N-1, ...] -> the per-token column index into
        # draft_logits[req, step, :].
        self.sample_col = torch.arange(
            self.num_speculative_steps, dtype=torch.int32, device=device
        ).repeat(self.max_num_reqs)

        self.query_cudagraph_manager: DFlashCudaGraphManager | None = None
        self.draft_kv_cache_group_id: int = -1

    @property
    def attn_vllm_config(self) -> VllmConfig:
        # The draft's attention differs from the target's in causality.
        config = super().attn_vllm_config
        config.attention_config = replace(
            config.attention_config,
            use_non_causal=self.requires_non_causal,
        )
        return config

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        wants_full = cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
        supports_full = (
            self.attn_cg_support.min_cg_support.value
            >= AttentionCGSupport.UNIFORM_BATCH.value
        )
        if wants_full and not supports_full:
            logger.warning(
                "%s draft attention (%s) does not support full CUDA graphs; "
                "running the draft eagerly.",
                self._speculator_name,
                self.attn_cg_support.min_cg_attn_backend,
            )
        # PIECEWISE cudagraphs are not supported for dflash.
        if wants_full and supports_full:
            cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        else:
            cudagraph_mode = CUDAGraphMode.NONE

        self.query_cudagraph_manager = DFlashCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            decode_query_len=self.num_query_per_req,
        )

    def capture(self) -> None:
        logger.info("Capturing model for %s speculator...", self._speculator_name)
        # Padded sample rows must not scatter into a live request during capture.
        self.sample_indices.zero_()
        self.sample_pos.zero_()
        self.sample_idx_mapping.fill_(-1)
        # Capture must not write context K/V.
        self._context_slot_mappings.fill_(PAD_SLOT_ID)
        assert self.query_cudagraph_manager is not None
        self.query_cudagraph_manager.capture(
            self._generate_draft,
            self.input_buffers,
            self.block_tables,
            self.attn_groups,
            self.kv_cache_config,
            self.max_model_len,
            causal=self._group_causal,
            prepare_forward=self._prepare_graph_forward,
            progress_bar_desc=f"Capturing {self._speculator_name.lower()} CUDA graphs",
        )

    def _prepare_graph_forward(
        self, num_reqs: int, attn_metadata: dict[str, Any] | None
    ) -> None:
        """The FULL graph's context step: combine the staged target hidden
        states, publish the context anchor and store the context K/V."""
        num_context = self._num_graph_context_tokens(num_reqs)
        side = self._context_stream(num_reqs)
        with torch.cuda.stream(side) if side is not None else contextlib.nullcontext():
            if self._aux_staging is not None and self._combine_in_place:
                # (K31CH_AUX_INPLACE) the combined rows land in place: no copy node.
                self.model.combine_hidden_states(
                    self._aux_staging[:num_context],
                    out=self.hidden_states[:num_context],
                )
            elif self._aux_staging is not None:
                self.hidden_states[:num_context].copy_(
                    self.model.combine_hidden_states(self._aux_staging[:num_context])
                )
            self.prepare_context_anchor(
                num_reqs, self.target_input_buffers.query_start_loc, self._num_rejected
            )
            self._precompute_context_kv(0, num_context)
        if side is not None:
            ready = torch.cuda.Event()
            ready.record(side)
            self.model.defer_context_join(ready)
        # Recorded in the FULL graph so replays skip the eager metadata build.
        if attn_metadata is not None and self.supports_decode_metadata_update:
            self._update_draft_decode_metadata(attn_metadata, num_reqs)

    def _context_stream(self, num_reqs: int) -> torch.cuda.Stream | None:
        """A side stream for the FULL graph's context step, when the model takes
        the join (``context_overlap``): the draft forward then overlaps it until
        its first attention core, which waits for the step's event (passed to
        ``defer_context_join``). Invariant: before that join the forward reads
        nothing the context step writes (only the attention reads the context
        K/V), so only speculators whose context anchor publishes nothing (this
        class's no-op ``prepare_context_anchor``) overlap."""
        overlap = getattr(self.model, "context_overlap", None)
        if (
            overlap is None
            or type(self).prepare_context_anchor
            is not DFlashSpeculator.prepare_context_anchor
            or not torch.cuda.is_current_stream_capturing()
            or not overlap(num_reqs)
        ):
            return None
        if self._context_side_stream is None:
            self._context_side_stream = torch.cuda.Stream(device=self.device)
        self._context_side_stream.wait_stream(torch.cuda.current_stream())
        return self._context_side_stream

    def _prepare_graph_replay(
        self,
        input_batch: InputBatch,
        num_graph_reqs: int,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_rejected: torch.Tensor,
        dummy_run: bool,
    ) -> None:
        """Eager work before a FULL replay: stage the inputs _prepare_graph_forward
        reads and store the context rows past the graph's num_context rows."""
        num_reqs = input_batch.num_reqs
        num_target_tokens = input_batch.num_tokens
        num_context = self._num_graph_context_tokens(num_graph_reqs)
        self._store_hidden_states(
            num_target_tokens, last_hidden_states, aux_hidden_states, num_context
        )
        if self._num_rejected is not None:
            self._num_rejected[:num_reqs].copy_(num_rejected[:num_reqs])
        if dummy_run:
            # Dummy block tables are placeholders: write no context K/V.
            self._context_slot_mappings[:, :num_context].fill_(PAD_SLOT_ID)
        elif num_target_tokens <= num_context:
            # Rows past the batch keep stale positions but write no K/V.
            self._context_slot_mappings[:, num_target_tokens:num_context].fill_(
                PAD_SLOT_ID
            )
        else:
            # Prefill context beyond the graph's rows is stored before replay.
            self._precompute_context_kv(num_context, num_target_tokens)

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        return load_dflash_model(target_model, self.vllm_config)

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        target_input_buffers: InputBuffers,
        target_attn_groups: list[list[AttentionGroup]],
    ) -> None:
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
        )

        # FlashAttention's AOT split schedule is wrong for a windowed drafter,
        # and `_get_sliding_window_configs` leaves it on or off depending on
        # whether the target also runs FlashAttention. Decide it here instead.
        for groups in self.attn_groups:
            for group in groups:
                builder = group.get_metadata_builder()
                if getattr(
                    builder, "aot_schedule", False
                ) and get_kv_cache_spec_sliding_window(builder.kv_cache_spec):
                    # `aot_schedule` belongs to FlashAttention's builder, not
                    # to the base class this loop is typed against.
                    builder.aot_schedule = False  # type: ignore[attr-defined]

        self.draft_kv_cache_group_ids = [
            gid for gid, g in enumerate(self.attn_groups) if g
        ]
        assert self.draft_kv_cache_group_ids, "No draft attention groups found."
        self.draft_kv_cache_group_id = self.draft_kv_cache_group_ids[0]

        # Per-group context slot buffers for the precompute (one row per group).
        self._context_slot_mappings = torch.zeros(
            len(self.draft_kv_cache_group_ids),
            self.max_num_tokens,
            dtype=torch.int64,
            device=self.device,
        )
        self._kernel_context_slot_mappings = torch.zeros_like(
            self._context_slot_mappings
        )

        # Widest draft sliding window (None: some draft group attends to its
        # full context): bounds the context rows whose K/V is ever read.
        windows = [
            get_kv_cache_spec_sliding_window(
                kv_cache_config.kv_cache_groups[gid].kv_cache_spec
            )
            for gid in self.draft_kv_cache_group_ids
        ]
        self._context_window: int | None = (
            max(windows) if all(isinstance(w, int) and w > 0 for w in windows) else None
        )
        self._context_stage: tuple | None = None
        # Map each draft decoder layer to the index (within draft_kv_cache_group_ids)
        # of the kv-cache group its cache belongs to. Models that share a single group
        # leave this as None and share one context slot mapping.
        self._layer_group_idx: list[int] | None = None
        # Per-KV-group causal, falling back to whether the drafter is all-causal.
        self._group_causal: dict[int, bool] | bool = not self.requires_non_causal
        if hasattr(self.model, "get_draft_kv_cache_layer_names"):
            layer_names = self.model.get_draft_kv_cache_layer_names()
            name_to_gid = {
                ln: gid
                for gid, group in enumerate(kv_cache_config.kv_cache_groups)
                for ln in group.layer_names
            }
            gid_to_idx = {gid: i for i, gid in enumerate(self.draft_kv_cache_group_ids)}
            self._layer_group_idx = [
                gid_to_idx[name_to_gid[name]] for name in layer_names
            ]
            if hasattr(self.model, "get_draft_attn_causal"):
                self._group_causal = {
                    name_to_gid[name]: layer_causal
                    for name, layer_causal in zip(
                        layer_names, self.model.get_draft_attn_causal()
                    )
                }

    @torch.inference_mode()
    def _run_model(
        self,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> torch.Tensor:
        batch_descriptor = BatchDescriptor(num_tokens=num_tokens)
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            num_tokens_across_dp=num_tokens_across_dp,
            slot_mapping=slot_mappings,
            batch_descriptor=batch_descriptor,
            is_padding=self.input_buffers.is_padding[:num_tokens],
        ):
            last_hidden_states = self.model(
                input_ids=self.input_buffers.input_ids[:num_tokens],
                positions=self.input_buffers.positions[:num_tokens],
                inputs_embeds=None,
            )
        return last_hidden_states

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        last_hidden_states = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        num_sample = num_reqs * self.num_speculative_steps
        sample_hidden_states = last_hidden_states[self.sample_indices[:num_sample]]
        # sample_pos is the predicted token's position P. Sampling keys a draw
        # by the position before the sampled token, P-1.
        draft_tokens = self.sample_draft(
            sample_hidden_states,
            self.sample_pos[:num_sample] - 1,
            self.sample_idx_mapping[:num_sample],
            self.temperature,
            self.seeds,
            self.sample_col[:num_sample],
            self.draft_logits,
            num_steps=self.num_speculative_steps,
        )
        self.draft_tokens[:num_reqs] = draft_tokens.view(
            num_reqs, self.num_speculative_steps
        )

    def _num_graph_context_tokens(self, num_reqs: int) -> int:
        # Context rows a captured draft step stores: one full verify per request.
        return min(num_reqs * (self.num_speculative_steps + 1), self.max_num_tokens)

    def _precompute_context_kv(
        self, start: int, end: int, dummy_run: bool = False
    ) -> None:
        if dummy_run:
            context_slots: torch.Tensor | list[torch.Tensor | None] | None = None
        elif self._layer_group_idx is not None:
            # Layers of one group share its slots: map them once per group.
            group_slots = {
                gidx: self._kernel_context_slots(gidx, start, end)
                for gidx in dict.fromkeys(self._layer_group_idx)
            }
            context_slots = [group_slots[gidx] for gidx in self._layer_group_idx]
        else:
            context_slots = self._kernel_context_slots(0, start, end)
        self.model.precompute_and_store_context_kv(
            self.hidden_states[start:end],
            self.context_positions[start:end],
            context_slots,
        )

    def _kernel_context_slots(self, i: int, start: int, end: int) -> torch.Tensor:
        """Context slots of draft group ``i``, in kernel blocks when its cache is
        a packed token cache split into them. Recorded in FULL graphs as well."""
        slots = self._context_slot_mappings[i][start:end]
        for group in self.attn_groups[self.draft_kv_cache_group_ids[i]]:
            if group.kernel_slot_mapping is not None:
                out = self._kernel_context_slot_mappings[i][start:end]
                return group.map_to_kernel_slot_mapping(slots, out=out)
        return slots

    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)
        # The target may then hand over sequence-shard aux states.
        enable = getattr(target_model, "enable_sp_local_aux", None)
        if enable is not None and hasattr(self.model, "aux_head_rows"):
            enable()
        # The FULL graph's context step writes the combined rows in place when the
        # draft model's combine_hidden_states takes ``out``.
        combine = getattr(self.model, "combine_hidden_states", None)
        self._combine_in_place = (
            self._aux_in_place
            and combine is not None
            and "out" in inspect.signature(combine).parameters
        )
        sinks = getattr(target_model, "set_graph_output_sinks", None)
        if self._aux_in_place and self._aux_staging is not None and sinks is not None:
            sinks(self._aux_staging)

    def _store_hidden_states(
        self,
        num_tokens: int,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_graph_tokens: int = 0,
    ) -> None:
        # A FULL graph combines its first num_graph_tokens rows from the staged
        # aux hidden states; the remaining rows are combined here.
        start = 0
        if num_graph_tokens and self._aux_staging is not None:
            assert aux_hidden_states
            start = min(num_tokens, num_graph_tokens)
            # Sequence-shard aux states (models/kimi_k3/nvidia/ops/sp_local_aux.py).
            head_rows = getattr(self.model, "aux_head_rows", None)
            if self._aux_in_place and _staged_in_place(
                aux_hidden_states, self._aux_staging
            ):
                pass  # the target graph wrote them into the staged rows
            elif head_rows is None or not head_rows(
                aux_hidden_states, start, self._aux_staging[:start]
            ):
                torch.cat(
                    [h[:start] for h in aux_hidden_states],
                    dim=-1,
                    out=self._aux_staging[:start],
                )
        if start == num_tokens:
            return
        combine_aux_rows = getattr(self.model, "combine_aux_rows", None)
        if aux_hidden_states and combine_aux_rows is not None:
            # The draft model combines the rows itself (same math as
            # combine_hidden_states(cat(...)), e.g. without the concat copy or
            # sharded over its TP group), writing them in place.
            combine_aux_rows(
                aux_hidden_states,
                start,
                num_tokens,
                self.hidden_states[start:num_tokens],
            )
            return
        if aux_hidden_states:
            hidden_states = self.model.combine_hidden_states(
                torch.cat([h[start:num_tokens] for h in aux_hidden_states], dim=-1)
            )
        else:
            hidden_states = last_hidden_states[start:num_tokens]
        self.hidden_states[start:num_tokens].copy_(hidden_states)

    def _context_hit_alignment(self) -> int | None:
        """Granularity at which a later request can resume from this step's
        cached draft K/V (prefix caching or a KV connector), or None."""
        cache = self.vllm_config.cache_config
        if not cache.enable_prefix_caching and self.vllm_config.kv_transfer_config is None:
            return None
        units = [
            u
            for u in (
                getattr(cache, "cache_hit_alignment_tokens", None),
                getattr(cache, "hash_block_size", None),
                getattr(cache, "prefix_match_unit", None),
                cache.block_size,
            )
            if isinstance(u, int) and u > 0
        ]
        return min(units) if units else 1

    def _window_context_rows(
        self, input_batch: InputBatch, num_reqs: int
    ) -> np.ndarray | None:
        """The context rows to combine and store (``window_context_rows``), or
        None for all. Only when the context anchor publishes nothing (it would
        index the uncompacted rows)."""
        if (
            self._context_window is None
            or type(self).prepare_context_anchor
            is not DFlashSpeculator.prepare_context_anchor
        ):
            return None
        rows = window_context_rows(
            input_batch.query_start_loc_np[: num_reqs + 1],
            input_batch.seq_lens_cpu_upper_bound[:num_reqs].numpy(),
            self._context_window + self.num_speculative_steps + 1,
            self._context_hit_alignment(),
        )
        if rows is not None:
            logger.info_once(
                "DFlash: context rows outside the draft window skipped "
                "(window %d, hit alignment %s): %d of %d rows kept",
                self._context_window,
                self._context_hit_alignment(),
                rows.size,
                int(input_batch.query_start_loc_np[num_reqs]),
            )
        return rows

    def _combine_sp_local_rows(
        self, aux_hidden_states: list[torch.Tensor], rows: np.ndarray, n: int
    ) -> None:
        """``hidden_states[:n] = combine(cat(aux)[rows])`` from sequence-shard
        aux states (``SpLocalAux``, models/kimi_k3/nvidia/ops/sp_local_aux.py:
        each TP rank holds rows ``[rank * shard, (rank + 1) * shard)``). ``rows``
        is sorted and identical on every rank, so each rank combines the kept
        rows of its own shard, a contiguous run of the output, and the TP group
        all-gathers the runs (padded to the longest)."""
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
            tensor_model_parallel_all_gather,
        )

        shard = aux_hidden_states.shard  # type: ignore[attr-defined]
        tp = get_tensor_model_parallel_world_size()
        bounds = np.searchsorted(rows, np.arange(tp + 1) * shard)
        counts = np.diff(bounds)
        k = int(counts.max())
        rank = get_tensor_model_parallel_rank()
        out = self.hidden_states[:n]
        local = out.new_zeros((k, out.shape[-1]))
        lo, hi = int(bounds[rank]), int(bounds[rank + 1])
        if hi > lo:
            idx = torch.from_numpy(rows[lo:hi] - rank * shard).to(
                self.device, non_blocking=True
            )
            local[: hi - lo] = self.model.combine_hidden_states(
                torch.cat([h.index_select(0, idx) for h in aux_hidden_states], dim=-1)
            )
        gathered = tensor_model_parallel_all_gather(local, dim=0)
        for r in range(tp):
            c = int(counts[r])
            if c:
                b = int(bounds[r])
                out[b : b + c].copy_(gathered[r * k : r * k + c])

    def _stage_context_rows(self, rows: np.ndarray) -> torch.Tensor:
        """``rows`` on device, staged through persistent pinned / device
        buffers (stable addresses, so the copy may also sit in a captured
        graph); reused once the previous step's copy completed."""
        n = int(rows.size)
        stage = self._context_stage
        capturing = torch.cuda.is_current_stream_capturing()
        if stage is None or stage[0].shape[0] < n:
            cap = max(n, self.max_num_tokens)
            stage = (
                torch.empty(cap, dtype=torch.int64, pin_memory=True),
                torch.empty(cap, dtype=torch.int64, device=self.device),
                torch.cuda.Event(),
            )
            self._context_stage = stage
        elif not capturing:
            stage[2].synchronize()
        host, dev, done = stage
        host[:n].numpy()[:] = rows
        dev[:n].copy_(host[:n], non_blocking=True)
        if not capturing:
            done.record()
        return dev[:n]

    def _store_context(
        self,
        input_batch: InputBatch,
        num_reqs: int,
        num_target_tokens: int,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_rejected: torch.Tensor | None,
        dummy_run: bool,
    ) -> None:
        """Combine the target hidden states and store the context K/V, over
        only the rows whose draft K/V can be read (long prefill chunks of a
        sliding-window drafter), else over all rows."""
        rows = (
            None
            if dummy_run or not aux_hidden_states
            else self._window_context_rows(input_batch, num_reqs)
        )
        if rows is None:
            self._store_hidden_states(
                num_target_tokens, last_hidden_states, aux_hidden_states
            )
            self.prepare_context_anchor(
                num_reqs, input_batch.query_start_loc, num_rejected
            )
            self._precompute_context_kv(0, num_target_tokens, dummy_run)
            return
        index = self._stage_context_rows(rows)
        n = int(rows.size)
        if _is_sp_local_aux(aux_hidden_states):
            self._combine_sp_local_rows(aux_hidden_states, rows, n)
        else:
            kept = gather_aux_rows(aux_hidden_states, index)
            combine_aux_rows = getattr(self.model, "combine_aux_rows", None)
            if combine_aux_rows is not None:
                combine_aux_rows(kept, 0, n, self.hidden_states[:n])
            else:
                self.hidden_states[:n].copy_(
                    self.model.combine_hidden_states(torch.cat(kept, dim=-1))
                )
        self.context_positions[:n].copy_(self.context_positions[index])
        for i in range(self._context_slot_mappings.shape[0]):
            self._context_slot_mappings[i, :n].copy_(
                self._context_slot_mappings[i][index]
            )
        self._precompute_context_kv(0, n)

    def prepare_context_anchor(
        self,
        num_reqs: int,
        query_start_loc: torch.Tensor,
        num_rejected: torch.Tensor | None,
    ) -> None:
        """Publish context features required by a draft's candidate head. Runs
        inside the FULL graph, so it must not sync with the host."""

    def supports_batch_sharded_draft_logits(self) -> bool:
        # Every draft logits write goes through sample_draft.
        return True

    @torch.inference_mode()
    def _prepare_inputs(
        self,
        input_batch: Any,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        num_reqs_override: int | None = None,
    ) -> None:
        # Support multiple draft KV cache groups by preparing inputs once for each
        for i, gid in enumerate(self.draft_kv_cache_group_ids):
            prepare_dflash_inputs(
                self.input_buffers,
                self.block_tables.slot_mappings[gid],
                self.context_positions,
                self._context_slot_mappings[i],
                self.sample_indices,
                self.sample_pos,
                self.sample_idx_mapping,
                self.temperature,
                self.seeds,
                input_batch,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                self.block_tables.input_block_tables[gid],
                self.block_tables.block_sizes[gid],
                self.block_tables.cp_rank,
                self.dcp_size,
                self.block_tables.cp_interleave,
                self.parallel_drafting_token_id,
                self.num_query_per_req,
                self.num_speculative_steps,
                self.max_num_reqs,
                self.max_num_tokens,
                self.max_model_len,
                self.sample_from_anchor,
                num_reqs_override,
            )

    @torch.inference_mode()
    def warmup_inputs(
        self,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
    ) -> None:
        """Compile the step's input preparation (``_prepare_dflash_inputs_kernel``)
        before serving, so no request triggers its JIT: every BLOCK_SIZE a step can
        pick (the longest per-request query plus the draft rows, a power of two up to
        256), at 1, 2 and 16 requests (Triton specializes integer arguments equal to
        1 or divisible by 16). It writes only this speculator's own buffers, which
        every step rewrites before reading them."""
        device = self.device
        nq = self.num_query_per_req
        block = triton.next_power_of_2(1 + nq)
        while True:
            block = min(block, 256)
            query = max(1, block - nq)  # max query + nq == block
            for num_reqs in (1, 2, 16):
                if (
                    num_reqs > self.max_num_reqs
                    or num_reqs * query > self.max_num_tokens
                ):
                    continue
                batch = SimpleNamespace(
                    num_reqs=num_reqs,
                    num_scheduled_tokens=np.full(num_reqs, query, dtype=np.int32),
                    positions=torch.zeros(
                        num_reqs * query, dtype=torch.int64, device=device
                    ),
                    query_start_loc=torch.arange(
                        0,
                        (num_reqs + 1) * query,
                        query,
                        dtype=torch.int32,
                        device=device,
                    ),
                    idx_mapping=torch.zeros(num_reqs, dtype=torch.int64, device=device),
                )
                self._prepare_inputs(
                    batch,
                    torch.ones(num_reqs, dtype=torch.int32, device=device),
                    torch.zeros(num_reqs, dtype=torch.int32, device=device),
                    last_sampled,
                    next_prefill_tokens,
                    temperature,
                    seeds,
                )
            if block >= 256:
                break
            block *= 2
        torch.accelerator.synchronize()

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        # [num_tokens, hidden_size]
        last_hidden_states: torch.Tensor,
        # num_layers x [num_tokens, hidden_size]
        aux_hidden_states: list[torch.Tensor] | None,
        # [num_reqs]
        num_sampled: torch.Tensor,
        # [num_reqs]
        num_rejected: torch.Tensor,
        # [max_num_reqs]
        last_sampled: torch.Tensor,
        # [max_num_reqs]
        next_prefill_tokens: torch.Tensor,
        # [max_num_reqs]
        temperature: torch.Tensor,
        # [max_num_reqs]
        seeds: torch.Tensor,
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        if dummy_run and dp_sync_state is not None:
            num_reqs = min(num_reqs, dp_sync_state.num_reqs)
        num_target_tokens = input_batch.num_tokens
        num_query_tokens = num_reqs * self.num_query_per_req
        max_seq_len = input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item()
        self.draft_max_seq_len = min(
            max_seq_len + self.num_query_per_req, self.max_model_len
        )

        # NOTE: To avoid CPU-GPU synchronization without CPU knowing the
        # number of rejected tokens, we maintain the size of input_ids and
        # hidden_states the same as the target model's. This means, we pad each
        # request's query length to include any rejected positions.
        if dummy_run and skip_attn_for_dummy_run:
            # Memory profiling path: block_tables / kv_cache_config are not initialized.
            # Since DFlash needs to build its own attention metadata, we must skip the
            # preparation in this path and run a minimal forward pass.
            self._store_hidden_states(
                num_target_tokens, last_hidden_states, aux_hidden_states
            )
            self.prepare_context_anchor(
                num_reqs, input_batch.query_start_loc, num_rejected
            )
            self.model.precompute_and_store_context_kv(
                self.hidden_states[:num_target_tokens],
                self.context_positions[:num_target_tokens],
            )
            # DFlash processes all speculative tokens in one forward pass,
            # so the real token count is num_query_tokens.
            self._prepare_eplb_forward(num_query_tokens)
            self._generate_draft(
                num_reqs,
                num_query_tokens,
                attn_metadata=None,
                slot_mappings=None,
                num_tokens_across_dp=None,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
            )
            return self.draft_tokens[:num_reqs]

        if self.pcp_manager is not None and not dummy_run:
            self.block_tables.gather_block_tables(
                input_batch.idx_mapping, num_reqs_padded=num_reqs
            )

        # The query slot mapping is written into the shared BlockTables slot_mappings.
        # That buffer's address is what the captured CUDA graph reads from at replay.
        assert self.draft_kv_cache_group_id >= 0
        self._prepare_inputs(
            input_batch,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            num_reqs_override=num_reqs,
        )

        if num_speculative_tokens == 0:
            # No drafts are needed: store the context K/V to keep the drafter in
            # sync, and skip the query pass.
            self._store_context(
                input_batch,
                num_reqs,
                num_target_tokens,
                last_hidden_states,
                aux_hidden_states,
                None,
                dummy_run,
            )
            return self.draft_tokens[:num_reqs]

        batch_sync, num_batch_tokens = (
            self._build_uniform_batch_dp_sync(
                dp_sync_state,
                num_reqs,
                self.num_query_per_req,
            )
            if dp_sync_state is not None
            else (None, num_query_tokens)
        )
        # Every DFlash step has exactly num_query_per_req tokens, so we can use FULL CGs
        batch_desc, batch_sync = dispatch_cg_and_sync_dp(
            self.query_cudagraph_manager,
            num_reqs,
            num_batch_tokens,
            uniform_token_count=self.num_query_per_req,
            dp_size=self.dp_size,
            dp_rank=self.dp_rank,
            need_eager=is_profile,
            dp_sync_state=batch_sync,
        )
        num_tokens_padded = batch_desc.num_tokens
        is_full_cudagraph = batch_desc.cg_mode == CUDAGraphMode.FULL
        # During FULL cudagraph with a model that supports decode metadata updates,
        # the metadata update is captured in the graph, and we can skip the full
        # build below.
        rebuild_metadata = not (
            is_full_cudagraph and self.supports_decode_metadata_update
        )
        if not rebuild_metadata:
            # Packed token caches split into kernel blocks: the query slots the
            # FULL graph reads live in each group's persistent mapped buffer (the
            # metadata build maps them otherwise).
            for gid in self.draft_kv_cache_group_ids:
                for group in self.attn_groups[gid]:
                    group.map_to_kernel_slot_mapping(
                        self.block_tables.slot_mappings[gid, :num_tokens_padded]
                    )
        num_tokens_across_dp = (
            batch_sync.num_tokens_across_dp if batch_sync is not None else None
        )

        if is_full_cudagraph:
            assert batch_desc.num_reqs is not None
            self._prepare_graph_replay(
                input_batch,
                batch_desc.num_reqs,
                last_hidden_states,
                aux_hidden_states,
                num_rejected,
                dummy_run,
            )
        else:
            self._store_context(
                input_batch,
                num_reqs,
                num_target_tokens,
                last_hidden_states,
                aux_hidden_states,
                num_rejected,
                dummy_run,
            )

        if rebuild_metadata:
            draft_attn_metadata = self._build_uniform_attn_metadata(
                num_reqs=num_reqs,
                batch_desc=batch_desc,
                num_query_per_req=self.num_query_per_req,
                seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
                step=self.num_query_per_req,
                causal=self._group_causal,
            )

        # DFlash processes all speculative tokens in one forward pass,
        # so the real token count is num_query_tokens.
        self._prepare_eplb_forward(num_query_tokens)

        if is_full_cudagraph:
            assert self.query_cudagraph_manager is not None
            self.query_cudagraph_manager.run_fullgraph(batch_desc)
        else:
            draft_slot_mappings_by_layer = build_slot_mappings_by_layer(
                self.block_tables.slot_mappings[:, :num_tokens_padded],
                self.kv_cache_config,
                self.attn_groups,
            )
            self._generate_draft(
                num_reqs,
                num_tokens_padded,
                draft_attn_metadata,
                draft_slot_mappings_by_layer,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=batch_desc.cg_mode,
            )

        return self.draft_tokens[:num_reqs]


@triton.jit
def _gather_rows_kernel(
    out_ptr, out_stride, src_ptr, src_stride, index_ptr, width, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    src_row = tl.load(index_ptr + row).to(tl.int64)
    vals = tl.load(src_ptr + src_row * src_stride + cols, mask=mask)
    tl.store(out_ptr + row.to(tl.int64) * out_stride + cols, vals, mask=mask)


def _is_sp_local_aux(aux_hidden_states) -> bool:
    """Sequence-shard aux states of the Kimi K3 target under SP."""
    from vllm.models.kimi_k3.nvidia.ops import sp_local_aux

    return isinstance(aux_hidden_states, sp_local_aux.SpLocalAux)


def _staged_in_place(aux: list[torch.Tensor], staging: torch.Tensor) -> bool:
    """Whether the aux hidden states are the column blocks of ``staging`` (rows
    from 0), i.e. the target wrote them in place."""
    if not isinstance(aux, (list, tuple)) or not aux:
        return False
    width = aux[0].shape[-1]
    step = width * staging.element_size()
    return all(
        h.dim() == 2
        and h.shape[1] == width
        and h.stride() == (staging.stride(0), 1)
        and h.data_ptr() == staging.data_ptr() + i * step
        for i, h in enumerate(aux)
    ) and len(aux) * width == staging.shape[1]


def gather_aux_rows(
    aux_hidden_states: list[torch.Tensor], index: torch.Tensor
) -> list[torch.Tensor]:
    """[h[index] for h in aux_hidden_states] as adjacent column blocks of one
    row-major buffer, so the drafter's fc reads them without a concat."""
    h0 = aux_hidden_states[0]
    n, width, count = index.numel(), h0.shape[-1], len(aux_hidden_states)
    packed = h0.new_empty((n, count * width))
    views = [packed[:, i * width : (i + 1) * width] for i in range(count)]
    if n == 0:
        return views
    # One program per row: whole-row loads in flight (8 warps x 64 B / thread).
    block = min(triton.next_power_of_2(width), 8192)
    grid = (n, triton.cdiv(width, block))
    for h, out in zip(aux_hidden_states, views):
        assert h.dim() == 2 and h.stride(1) == 1 and h.shape[-1] == width
        _gather_rows_kernel[grid](
            out, out.stride(0), h, h.stride(0), index, width, BLOCK=block,
            num_warps=8,
        )
    return views


@triton.jit(do_not_specialize=["num_reqs"])
def _prepare_dflash_inputs_kernel(
    # Outputs
    out_input_ids_ptr,
    out_query_positions_ptr,
    out_is_padding_ptr,
    out_query_start_loc_ptr,
    out_seq_lens_ptr,
    out_query_slot_mapping_ptr,
    out_context_positions_ptr,
    out_context_slot_mapping_ptr,
    out_sample_indices_ptr,
    out_sample_pos_ptr,
    out_sample_idx_mapping_ptr,
    out_temperature_ptr,
    out_seeds_ptr,
    # Inputs from target batch
    target_positions_ptr,
    target_query_start_loc_ptr,
    idx_mapping_ptr,
    last_sampled_ptr,
    next_prefill_tokens_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    # Sampling params
    temperature_ptr,
    seeds_ptr,
    # Block table for slot mapping lookup.
    block_table_ptr,
    block_table_stride,
    # Scalars
    num_reqs,
    parallel_drafting_token_id,
    block_size,
    num_query_per_req,
    num_speculative_steps,
    max_num_reqs,
    max_num_tokens,
    max_model_len,
    cp_rank,
    SAMPLE_FROM_ANCHOR: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
    CP_SIZE: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    PAD_BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr = False,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    req_idx = tl.program_id(0)
    block_idx = tl.program_id(1)
    if req_idx >= num_reqs:
        # Padding programs: query rows past num_reqs * num_query_per_req get PAD
        # slots (no K/V write) so the captured CG replays sizes larger than the
        # current request count safely; one PAD_BLOCK_SIZE chunk per program.
        if block_idx == 0:
            block = (req_idx - num_reqs) * PAD_BLOCK_SIZE + tl.arange(0, PAD_BLOCK_SIZE)
            mask = (block >= num_reqs * num_query_per_req) & (block < max_num_tokens)
            tl.store(out_input_ids_ptr + block, 0, mask=mask)
            tl.store(out_query_positions_ptr + block, 0, mask=mask)
            tl.store(out_is_padding_ptr + block, True, mask=mask)
            tl.store(out_query_slot_mapping_ptr + block, PAD_SLOT_ID, mask=mask)
        return
    req_state_idx = tl.load(idx_mapping_ptr + req_idx)

    ctx_start = tl.load(target_query_start_loc_ptr + req_idx)
    ctx_end = tl.load(target_query_start_loc_ptr + req_idx + 1)
    num_ctx = ctx_end - ctx_start

    num_rejected = tl.load(num_rejected_ptr + req_idx)
    valid_ctx_end = ctx_end - num_rejected
    num_valid_ctx = valid_ctx_end - ctx_start

    num_sampled = tl.load(num_sampled_ptr + req_idx)
    if num_sampled > 0:
        bonus_token = tl.load(last_sampled_ptr + req_state_idx).to(tl.int32)
    else:
        # Chunked prefilling: splice in the next prefill token.
        bonus_token = tl.load(next_prefill_tokens_ptr + req_state_idx).to(tl.int32)

    last_valid_pos = tl.load(target_positions_ptr + valid_ctx_end - 1)
    query_base = req_idx * num_query_per_req

    j = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    is_ctx = j < num_ctx
    is_valid_ctx = j < num_valid_ctx
    is_query = (j >= num_valid_ctx) & (j < num_valid_ctx + num_query_per_req)
    query_off = j - num_valid_ctx

    # --- Context positions / slots ---
    ctx_pos_idx = ctx_start + tl.where(is_ctx, j, 0)
    ctx_pos = tl.load(target_positions_ptr + ctx_pos_idx, mask=is_valid_ctx, other=0)
    ctx_block_num = ctx_pos // (block_size * CP_SIZE)
    ctx_block_num = tl.minimum(ctx_block_num, block_table_stride - 1)
    ctx_block_id = tl.load(
        block_table_ptr + req_idx * block_table_stride + ctx_block_num,
        mask=is_valid_ctx,
        other=0,
    ).to(tl.int64)
    # Block 0 is the null block. Old sliding-window context positions can map
    # to it after eviction; rejected suffix rows are invalid context as well.
    # Neither kind of row may write draft KV into physical block 0.
    ctx_resident = is_valid_ctx & (ctx_block_id != 0)
    local_ctx_slot = cp_local_slot(
        ctx_pos, ctx_block_id, block_size, cp_rank, CP_SIZE, CP_INTERLEAVE, PAD_SLOT_ID
    )
    ctx_slot = tl.where(
        ctx_resident,
        local_ctx_slot,
        PAD_SLOT_ID,
    )
    # Stored over the full [0, num_ctx) span while the loads above are masked to
    # [0, num_valid_ctx): the rejected suffix rows in between get position 0 and
    # PAD_SLOT_ID. That is intentional — those rows write no KV and their
    # positions are never consumed, but the span must stay fully initialized so
    # a replayed graph cannot observe a stale value from an earlier batch.
    tl.store(out_context_positions_ptr + ctx_start + j, ctx_pos, mask=is_ctx)
    tl.store(out_context_slot_mapping_ptr + ctx_start + j, ctx_slot, mask=is_ctx)

    # --- Query positions / input_ids / slots ---
    query_pos = last_valid_pos + 1 + query_off
    query_idx = query_base + query_off
    is_bonus = is_query & (query_off == 0)
    input_id = tl.where(is_bonus, bonus_token, parallel_drafting_token_id)

    q_block_num = query_pos // (block_size * CP_SIZE)
    q_block_num = tl.minimum(q_block_num, block_table_stride - 1)
    q_block_id = tl.load(
        block_table_ptr + req_idx * block_table_stride + q_block_num,
        mask=is_query,
        other=0,
    ).to(tl.int64)
    # A null block is never a writable cache slot. This can occur when a
    # sliding-window block table contains evicted/global padding entries.
    q_resident = is_query & (q_block_id != 0)
    local_q_slot = cp_local_slot(
        query_pos,
        q_block_id,
        block_size,
        cp_rank,
        CP_SIZE,
        CP_INTERLEAVE,
        PAD_SLOT_ID,
    )
    q_slot = tl.where(
        q_resident,
        local_q_slot,
        PAD_SLOT_ID,
    )

    tl.store(out_input_ids_ptr + query_idx, input_id, mask=is_query)
    tl.store(out_is_padding_ptr + query_idx, False, mask=is_query)
    clamped_query_pos = tl.minimum(query_pos, max_model_len - 1)
    tl.store(out_query_positions_ptr + query_idx, clamped_query_pos, mask=is_query)
    tl.store(out_query_slot_mapping_ptr + query_idx, q_slot, mask=is_query)

    # --- Sample indices / positions / idx_mapping ---
    # When SAMPLE_FROM_ANCHOR (DSpark), so we sample at EVERY query position
    # and each position k predicts the NEXT token (sampled position = query_pos + 1).
    # Otherwise (DFlash default) the anchor is the bonus token and only the mask tokens
    # at offsets > 0 are sampled from, each AT its own position.
    sample_off = 0 if SAMPLE_FROM_ANCHOR else 1
    is_sample = is_query & (query_off >= sample_off)
    sample_idx = req_idx * num_speculative_steps + (query_off - sample_off)
    sample_pos = query_pos + 1 if SAMPLE_FROM_ANCHOR else query_pos
    tl.store(out_sample_indices_ptr + sample_idx, query_idx, mask=is_sample)
    tl.store(out_sample_pos_ptr + sample_idx, sample_pos, mask=is_sample)
    tl.store(out_sample_idx_mapping_ptr + sample_idx, req_state_idx, mask=is_sample)

    if block_idx == 0:
        tl.store(out_query_start_loc_ptr + req_idx, query_base)
        # seq_lens is the absolute sequence length the draft attention
        # reads up to (context + query), not just the count of accepted
        # tokens this step.
        tl.store(
            out_seq_lens_ptr + req_idx,
            tl.minimum(last_valid_pos + 1 + num_query_per_req, max_model_len),
        )
        # Copy sampling state.
        tl.store(
            out_temperature_ptr + req_state_idx,
            tl.load(temperature_ptr + req_state_idx),
        )
        tl.store(out_seeds_ptr + req_state_idx, tl.load(seeds_ptr + req_state_idx))
        if req_idx == num_reqs - 1:
            # Pad per-request buffers to max_num_reqs for CUDA graph safety.
            last_query_end = num_reqs * num_query_per_req
            for i in range(num_reqs, max_num_reqs + 1, PAD_BLOCK_SIZE):
                block = i + tl.arange(0, PAD_BLOCK_SIZE)
                mask = block < max_num_reqs + 1
                tl.store(out_query_start_loc_ptr + block, last_query_end, mask=mask)
            for i in range(num_reqs, max_num_reqs, PAD_BLOCK_SIZE):
                block = i + tl.arange(0, PAD_BLOCK_SIZE)
                mask = block < max_num_reqs
                tl.store(out_seq_lens_ptr + block, 0, mask=mask)
            # Padded sample slots point at query index 0 (a valid row in
            # last_hidden_states) so CG replay never reads OOB. Padded
            # sample idx mappings point to -1, which is ignored during
            # sampling to prevent writing stale values to draft logits.
            pad_start = num_reqs * num_speculative_steps
            pad_end = max_num_reqs * num_speculative_steps
            for i in range(pad_start, pad_end, PAD_BLOCK_SIZE):
                block = i + tl.arange(0, PAD_BLOCK_SIZE)
                mask = block < pad_end
                tl.store(out_sample_indices_ptr + block, 0, mask=mask)
                tl.store(out_sample_pos_ptr + block, 0, mask=mask)
                tl.store(out_sample_idx_mapping_ptr + block, -1, mask=mask)


def prepare_dflash_inputs(
    input_buffers: InputBuffers,
    query_slot_mapping: torch.Tensor,
    context_positions: torch.Tensor,
    context_slot_mapping: torch.Tensor,
    sample_indices: torch.Tensor,
    sample_pos: torch.Tensor,
    sample_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    input_batch: InputBatch,
    # [num_reqs]
    num_sampled: torch.Tensor,
    # [num_reqs]
    num_rejected: torch.Tensor,
    # [max_num_reqs]
    last_sampled: torch.Tensor,
    # [max_num_reqs]
    next_prefill_tokens: torch.Tensor,
    # [max_num_reqs]
    input_temperature: torch.Tensor,
    # [max_num_reqs]
    input_seeds: torch.Tensor,
    # [max_num_reqs, max_num_blocks]
    block_table: torch.Tensor,
    block_size: int,
    cp_rank: int,
    cp_size: int,
    cp_interleave: int,
    parallel_drafting_token_id: int,
    num_query_per_req: int,
    num_speculative_steps: int,
    max_num_reqs: int,
    max_num_tokens: int,
    max_model_len: int,
    sample_from_anchor: bool = False,
    num_reqs_override: int | None = None,
) -> None:
    num_reqs = input_batch.num_reqs if num_reqs_override is None else num_reqs_override
    assert num_reqs <= input_batch.num_reqs
    assert num_reqs > 0
    # Cover the longest possible per-request span (ctx + query). Use the max
    # per-request query length, not the total token count across the batch.
    max_target_query_len = int(input_batch.num_scheduled_tokens[:num_reqs].max())
    max_tokens_per_req = max_target_query_len + num_query_per_req
    BLOCK_SIZE = 128
    num_blocks = triton.cdiv(max_tokens_per_req, BLOCK_SIZE)
    # One program per request, then one per PAD_BLOCK_SIZE query rows of padding.
    PAD_BLOCK_SIZE = 1024
    num_pad_programs = triton.cdiv(max_num_tokens, PAD_BLOCK_SIZE)
    _prepare_dflash_inputs_kernel[(num_reqs + num_pad_programs, num_blocks)](
        input_buffers.input_ids,
        input_buffers.positions,
        input_buffers.is_padding,
        input_buffers.query_start_loc,
        input_buffers.seq_lens,
        query_slot_mapping,
        context_positions,
        context_slot_mapping,
        sample_indices,
        sample_pos,
        sample_idx_mapping,
        temperature,
        seeds,
        input_batch.positions,
        input_batch.query_start_loc,
        input_batch.idx_mapping,
        last_sampled,
        next_prefill_tokens,
        num_sampled,
        num_rejected,
        input_temperature,
        input_seeds,
        block_table,
        block_table.stride(0),
        num_reqs,
        parallel_drafting_token_id,
        block_size,
        num_query_per_req,
        num_speculative_steps,
        max_num_reqs,
        max_num_tokens,
        max_model_len,
        cp_rank,
        SAMPLE_FROM_ANCHOR=sample_from_anchor,
        PAD_SLOT_ID=PAD_SLOT_ID,
        CP_SIZE=cp_size,
        CP_INTERLEAVE=cp_interleave,
        BLOCK_SIZE=BLOCK_SIZE,
        PAD_BLOCK_SIZE=PAD_BLOCK_SIZE,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
