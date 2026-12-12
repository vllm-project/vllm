# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import copy
import inspect
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig, get_layers_from_vllm_config, replace
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
)
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.block_table import BlockTables, make_slot_mappings
from vllm.v1.worker.gpu.cp_utils import cp_local_slot
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager
from vllm.v1.worker.gpu.spec_decode.dflash.utils import (
    load_dflash_model,
    window_context_rows,
    with_draft_dtype,
)
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    get_eagle3_aux_layers_from_config,
)
from vllm.v1.worker.gpu.spec_decode.sharded_aux import (
    SequenceShardedAux,
    combine_kept_rows,
)
from vllm.v1.worker.gpu.spec_decode.sharded_aux import (
    combine_rows as sharded_combine_rows,
)
from vllm.v1.worker.gpu.spec_decode.sharded_aux import head_rows as sharded_head_rows
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.utils import get_parallel_drafting_token_id
from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)


class DFlashSpeculator(DraftModelSpeculator):
    # The target's dtype when the draft shares the target's LM head but runs in
    # another dtype (DFlashSpeculatorConfig.resolve_draft_dtype); set by
    # load_draft_model.
    shared_head_dtype: torch.dtype | None = None
    _speculator_name = "DFlash"  # For logging, so we can share methods with subclasses
    # Every draft step builds (or updates in its graph) its own attention metadata.
    reads_target_draft_attn_metadata = False

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        parallel_config = vllm_config.parallel_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        speculator_config = speculative_config.speculator_config
        assert isinstance(speculator_config, DFlashSpeculatorConfig)
        self._replicated_pcp_draft = (
            parallel_config.prefill_context_parallel_size > 1
            and speculator_config.base_method == "dflash"
            and speculator_config.pcp_unsupported_reason(parallel_config) is None
        )
        if (
            self._replicated_pcp_draft
            and parallel_config.enable_eplb
            and parallel_config.tensor_parallel_size == 1
            and parallel_config.data_parallel_size == 1
        ):
            draft_uses_eplb = (
                speculative_config.draft_enable_eplb
                and speculator_config.supports_draft_eplb(
                    speculative_config.draft_model_config
                )
            )
            if not draft_uses_eplb:
                # Apply draft-only settings before validating PCP=1.
                draft_speculative_config = copy.copy(speculative_config)
                draft_speculative_config.draft_enable_eplb = False
                vllm_config = draft_speculative_config.apply_draft_eplb_overrides(
                    vllm_config
                )
        vllm_config = copy.copy(vllm_config)
        vllm_config.parallel_config = replace(
            vllm_config.parallel_config,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=speculative_config.draft_decode_context_parallel_size,
        )
        super().__init__(vllm_config, device)
        # The draft may run in its own dtype (see
        # DFlashSpeculatorConfig.resolve_draft_dtype).
        self.dtype = self.draft_model_config.dtype

        # See SpeculativeConfig.prefill_context_kv_only.
        self.context_kv_only = speculative_config.prefill_context_kv_only
        if self.context_kv_only:
            self.use_draft_logits = False

        self.hidden_states = torch.zeros(
            self.max_num_tokens, self.hidden_size, dtype=self.dtype, device=device
        )

        # Multimodal inputs not currently supported.
        self.supports_mm_inputs = False

        # Fill-in: bonus + N mask queries; anchor-first: N queries, the anchor
        # predicting the first draft token. See _prepare_dflash_inputs_kernel.
        self.sample_from_anchor = speculator_config.sample_from_anchor
        self.num_query_per_req = speculator_config.num_query_tokens

        self.parallel_drafting_token_id = get_parallel_drafting_token_id(
            self.draft_model_config.hf_config
        )

        from vllm.model_executor.models.qwen3_dflash import dflash_has_any_non_causal

        self.requires_non_causal = dflash_has_any_non_causal(
            self.draft_model_config.hf_config
        )

        # Context positions for the K/V precompute, populated by prepare_dflash_inputs.
        self.context_positions = torch.zeros(
            self.max_num_tokens, dtype=torch.int64, device=device
        )

        # Fixed-address inputs of the FULL graph's context step: the target's aux
        # hidden states and, for an anchor that reads them, the rejected counts.
        self._aux_staging: torch.Tensor | None = None
        self._num_rejected: torch.Tensor | None = None
        # The FULL graph's context step on a side stream (`_context_stream`).
        self._context_side_stream: torch.cuda.Stream | None = None
        aux_layers = get_eagle3_aux_layers_from_config(speculative_config)
        cudagraph_mode = vllm_config.compilation_config.cudagraph_mode
        if (
            aux_layers
            and cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
            and not self.context_kv_only
            and not self._replicated_pcp_draft
        ):
            self._aux_staging = torch.zeros(
                self._num_graph_context_tokens(self.max_num_reqs),
                len(aux_layers) * vllm_config.model_config.get_hidden_size(),
                # Holds the target's hidden states, so it takes the target's
                # dtype; combine_hidden_states casts them to the draft's.
                dtype=vllm_config.model_config.dtype,
                device=device,
            )
        # Whether the target's captured steps write their aux hidden states
        # straight into `_aux_staging` (set_attn, when the target's model state
        # takes it as a graph output sink): no output copies, no concat.
        self._aux_in_place = False
        # Whether the draft model's combine_hidden_states writes into `out`
        # (load_model): the FULL graph's context step then has no copy node.
        self._combine_in_place = False
        # Widest draft sliding window when the draft model trims the context rows
        # it never reads (set_attn); None: every context row is combined/stored.
        self._context_window: int | None = None
        # Persistent (pinned host, device, event) staging of the kept row ids.
        self._context_stage: tuple[torch.Tensor, torch.Tensor, torch.Event] | None = (
            None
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
        # Its KV cache is in the draft's dtype, as in load_dflash_model.
        return with_draft_dtype(config, self.dtype)

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        wants_full = (
            cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
            and not self.context_kv_only
            and not self._replicated_pcp_draft
        )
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
            decode_query_lens={self.num_query_per_req: self.max_num_reqs},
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
                # The combined rows land in place: no copy node in the graph.
                # (.to is a no-op when the draft runs in the target's dtype.)
                self.model.combine_hidden_states(
                    self._aux_staging[:num_context].to(self.dtype),
                    out=self.hidden_states[:num_context],
                )
            elif self._aux_staging is not None:
                self.hidden_states[:num_context].copy_(
                    self._combine_target(self._aux_staging[:num_context])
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
        """A side stream for the FULL graph's context step, when the draft model
        takes the join (its optional `context_overlap(num_reqs)` hook): the draft
        forward then overlaps the context step until its first attention core,
        which waits for the step's event (passed to the model's
        `defer_context_join(ready)`). Invariant: before that join the forward reads
        nothing the context step writes (only the attention reads the context
        K/V), so only speculators whose context anchor publishes nothing (this
        class's no-op `prepare_context_anchor`) overlap. Models without the hook
        (every stock drafter) keep the serial context step."""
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
        model = load_dflash_model(target_model, self.vllm_config)
        speculative_config = self.vllm_config.speculative_config
        assert speculative_config is not None
        draft_dtype = speculative_config.draft_model_config.dtype
        target_dtype = self.vllm_config.model_config.dtype
        lm_head = getattr(model, "lm_head", None)
        if (
            target_dtype != draft_dtype
            and lm_head is not None
            and any(m is lm_head for m in target_model.modules())
        ):
            self.shared_head_dtype = target_dtype
        return model

    def free_unused_weights(self, target_model: nn.Module) -> None:
        """With context_kv_only, keep only the weights of the modules that store
        the context K/V and those shared with the target. A draft model without
        `context_kv_modules` keeps all of its weights."""
        if not self.context_kv_only or not hasattr(self.model, "context_kv_modules"):
            return
        keep = {id(p) for m in self.model.context_kv_modules() for p in m.parameters()}
        keep.update(id(p) for p in target_model.parameters())
        freed_bytes = 0
        for param in self.model.parameters():
            if id(param) not in keep:
                freed_bytes += param.nbytes
                param.data = param.data.new_empty(0)
        logger.info(
            "%s drafter only stores its context K/V (prefill_context_kv_only); "
            "freed %.2f GiB of its weights.",
            self._speculator_name,
            freed_bytes / (1 << 30),
        )

    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)
        # A target that can hand over its aux states as sequence shards
        # (`sharded_aux.SequenceShardedAux`) may now do so: the context steps
        # below combine them shard by shard.
        enable = getattr(target_model, "enable_sp_local_aux", None)
        if enable is not None and hasattr(self.model, "combine_hidden_states"):
            enable()
        # The FULL graph's context step writes the combined rows in place when
        # the draft model's combine_hidden_states takes `out`.
        combine = getattr(self.model, "combine_hidden_states", None)
        self._combine_in_place = (
            combine is not None and "out" in inspect.signature(combine).parameters
        )
        if self.dcp_size == 1:
            return
        # The default draft DCP is resolved from config; catch drafts whose built
        # layers disagree instead of failing inside the attention kernel.
        draft_layers = get_layers_from_vllm_config(
            self.vllm_config,
            AttentionLayerBase,  # type: ignore[type-abstract]
            self.draft_attn_layer_names,
        )
        windowed = sorted(
            name
            for name, layer in draft_layers.items()
            if getattr(layer, "sliding_window", None) is not None
        )
        if windowed:
            raise ValueError(
                f"{self._speculator_name} draft layers {windowed} use sliding-window "
                f"attention, which cannot run at decode_context_parallel_size="
                f"{self.dcp_size}. Set draft_decode_context_parallel_size=1."
            )

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        target_input_buffers: InputBuffers,
        target_attn_groups: list[list[AttentionGroup]],
        kernel_block_sizes: list[int],
    ) -> None:
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
            kernel_block_sizes,
        )

        self.draft_kv_cache_group_ids = [
            gid for gid, g in enumerate(self.attn_groups) if g
        ]
        assert self.draft_kv_cache_group_ids, "No draft attention groups found."
        self.draft_kv_cache_group_id = self.draft_kv_cache_group_ids[0]

        # Per-group context slot buffers for the precompute (one row per group).
        self._context_slot_mappings = make_slot_mappings(
            len(self.draft_kv_cache_group_ids), self.max_num_tokens, self.device
        )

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

        self._context_window = self._draft_context_window(kv_cache_config)
        self._bind_aux_staging(model_state)

    def _draft_context_window(self, kv_cache_config: KVCacheConfig) -> int | None:
        """The widest sliding window of the draft KV groups, when the draft model
        trims the context rows no draft query can read
        (`trims_unread_context_rows`) and every draft group is windowed; else
        None (every context row is combined and stored)."""
        if not getattr(self.model, "trims_unread_context_rows", False):
            return None
        windows: list[int] = []
        for gid in self.draft_kv_cache_group_ids:
            params = kv_cache_config.kv_cache_groups[gid].manager_config.params
            if not isinstance(params, SlidingWindowManager.Params):
                return None
            if params.sliding_window <= 0:
                return None
            windows.append(params.sliding_window)
        return max(windows) if windows else None

    def _bind_aux_staging(self, model_state: ModelState) -> None:
        """Offer the staged context rows to the target's model state as the
        sink of its captured steps' aux hidden states
        (`ModelState.set_graph_output_sinks`). A model state that does not
        override the hook keeps the stock output copies and the staging as is."""
        if (
            self._aux_staging is None
            or type(model_state).set_graph_output_sinks
            is ModelState.set_graph_output_sinks
        ):
            return
        # In place, every target capture size writes the staged rows.
        capture = self.vllm_config.compilation_config.max_cudagraph_capture_size or 0
        staging = self._aux_staging
        if capture > staging.shape[0]:
            staging = staging.new_zeros((capture, staging.shape[1]))
        if model_state.set_graph_output_sinks({"aux_hidden_states": staging}):
            self._aux_staging = staging
            self._aux_in_place = True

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
            context_slots = [
                self._context_slot_mappings[gidx][start:end]
                for gidx in self._layer_group_idx
            ]
        else:
            context_slots = self._context_slot_mappings[0][start:end]
        self.model.precompute_and_store_context_kv(
            self.hidden_states[start:end],
            self.context_positions[start:end],
            context_slots,
        )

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
            if isinstance(aux_hidden_states, SequenceShardedAux):
                sharded_head_rows(aux_hidden_states, start, self._aux_staging)
            elif not (
                self._aux_in_place
                and _staged_in_place(aux_hidden_states, self._aux_staging)
            ):
                torch.cat(
                    [h[:start] for h in aux_hidden_states],
                    dim=-1,
                    out=self._aux_staging[:start],
                )
            # Else the target's captured step wrote them into the staged rows.
        if start == num_tokens:
            return
        if isinstance(aux_hidden_states, SequenceShardedAux):
            # Sequence-shard aux states: each rank combines its shard's rows.
            sharded_combine_rows(
                self._combine_target,
                aux_hidden_states,
                start,
                num_tokens,
                self.hidden_states[start:num_tokens],
            )
            return
        combine_aux_rows = self._combine_aux_rows()
        if aux_hidden_states and combine_aux_rows is not None:
            # The draft model combines the rows itself, with the math of
            # combine_hidden_states(cat(...)) (e.g. without the concat copy, or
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
                torch.cat([h[start:num_tokens] for h in aux_hidden_states], dim=-1).to(
                    self.dtype
                )
            )
        else:
            hidden_states = last_hidden_states[start:num_tokens]
        self.hidden_states[start:num_tokens].copy_(hidden_states)

    def _context_hit_alignment(self) -> int | None:
        """Granularity at which a later request can resume from this step's
        cached draft K/V (prefix caching or a KV connector), or None."""
        cache = self.vllm_config.cache_config
        if (
            not cache.enable_prefix_caching
            and self.vllm_config.kv_transfer_config is None
        ):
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

    def _combine_target(self, aux: torch.Tensor) -> torch.Tensor:
        """combine_hidden_states over target-dtype rows, cast to the draft's
        dtype first (a no-op when they match)."""
        return self.model.combine_hidden_states(aux.to(self.dtype))

    def _combine_aux_rows(self):
        """The draft model's in-place `combine_aux_rows`, or None. It reads the
        target's rows as they are, so it is skipped when the draft runs in
        another dtype (DFlashSpeculatorConfig.resolve_draft_dtype): the
        combine_hidden_states path casts them first."""
        if self.dtype != self.vllm_config.model_config.dtype:
            return None
        return getattr(self.model, "combine_aux_rows", None)

    def _window_context_rows(
        self, input_batch: InputBatch, num_reqs: int
    ) -> np.ndarray | None:
        """The context rows to combine and store (`window_context_rows`), or
        None for all. Only when the context anchor publishes nothing (it would
        index the uncompacted rows) and without prefill context parallelism."""
        if (
            self._context_window is None
            or self.pcp_manager is not None
            or type(self).prepare_context_anchor
            is not DFlashSpeculator.prepare_context_anchor
        ):
            return None
        hit_alignment = self._context_hit_alignment()
        rows = window_context_rows(
            input_batch.query_start_loc_np[: num_reqs + 1],
            input_batch.seq_lens_cpu_upper_bound[:num_reqs].numpy(),
            self._context_window + self.num_speculative_steps + 1,
            hit_alignment,
        )
        if rows is not None:
            logger.info_once(
                "%s: context rows outside the draft window skipped "
                "(window %d, hit alignment %s): %d of %d rows kept",
                self._speculator_name,
                self._context_window,
                hit_alignment,
                rows.size,
                int(input_batch.query_start_loc_np[num_reqs]),
            )
        return rows

    def _stage_context_rows(self, rows: np.ndarray) -> torch.Tensor:
        """`rows` on device, through persistent pinned / device buffers (stable
        addresses); a buffer is reused once the previous step's copy is done."""
        n = int(rows.size)
        stage = self._context_stage
        capturing = torch.cuda.is_current_stream_capturing()
        if stage is None or stage[0].shape[0] < n:
            cap = max(n, self.max_num_tokens)
            stage = (
                torch.empty(cap, dtype=torch.int64, pin_memory=True),
                torch.empty(cap, dtype=torch.int64, device=self.device),
                torch.Event(),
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
        """Combine the target hidden states and store the context K/V: over
        only the rows whose draft K/V can be read (long prefill chunks of a
        sliding-window drafter that trims them), else over all rows.
        `num_rejected` None (no query pass follows) publishes no context
        anchor, as the stock no-draft path did."""
        rows = (
            None
            if dummy_run or not aux_hidden_states
            else self._window_context_rows(input_batch, num_reqs)
        )
        if rows is None:
            self._store_hidden_states(
                num_target_tokens, last_hidden_states, aux_hidden_states
            )
            if num_rejected is not None:
                self.prepare_context_anchor(
                    num_reqs, input_batch.query_start_loc, num_rejected
                )
            self._precompute_context_kv(0, num_target_tokens, dummy_run)
            return
        assert aux_hidden_states
        index = self._stage_context_rows(rows)
        n = int(rows.size)
        if isinstance(aux_hidden_states, SequenceShardedAux):
            # Sequence-shard aux states: each rank combines its kept rows.
            combine_kept_rows(
                self._combine_target,
                aux_hidden_states,
                rows,
                self.hidden_states,
            )
        else:
            kept = gather_aux_rows(aux_hidden_states, index)
            combine_aux_rows = self._combine_aux_rows()
            if combine_aux_rows is not None:
                combine_aux_rows(kept, 0, n, self.hidden_states[:n])
            else:
                self.hidden_states[:n].copy_(
                    self._combine_target(torch.cat(kept, dim=-1))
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

    def to_head_dtype(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Cast draft hidden states for the LM head, which a head shared with
        the target takes in the target's dtype."""
        if self.shared_head_dtype is None:
            return hidden_states
        return hidden_states.to(self.shared_head_dtype)

    def compute_draft_logits(
        self, hidden_states: torch.Tensor, spec_step_idx: int
    ) -> torch.Tensor:
        return super().compute_draft_logits(
            self.to_head_dtype(hidden_states), spec_step_idx
        )

    def get_draft_top_tokens(
        self, hidden_states: torch.Tensor, spec_step_idx: int
    ) -> torch.Tensor:
        return super().get_draft_top_tokens(
            self.to_head_dtype(hidden_states), spec_step_idx
        )

    def supports_batch_sharded_draft_logits(self) -> bool:
        # PCP draft synchronization indexes logits by request slot.
        return not self._replicated_pcp_draft

    @torch.inference_mode()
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
        if self.context_kv_only:
            num_speculative_tokens = 0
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
            if num_speculative_tokens == 0:
                return self.draft_tokens[:num_reqs]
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

        if self.pcp_manager is not None:
            if not dummy_run:
                self.block_tables.gather_block_tables(
                    input_batch.idx_mapping, num_reqs_padded=num_reqs
                )
            elif self._replicated_pcp_draft:
                # The target's dummy run only initializes PCP-local tables.
                self.block_tables.get_dummy_block_tables(num_reqs)

        # The query slot mapping is written into the shared BlockTables slot_mappings.
        # That buffer's address is what the captured CUDA graph reads from at replay.
        assert self.draft_kv_cache_group_id >= 0
        # Support multiple draft KV cache groups by preparing inputs once for each
        for i, gid in enumerate(self.draft_kv_cache_group_ids):
            block_stride = self.block_tables.block_sizes[gid]
            group = self.attn_groups[gid][0]
            if group.kernel_block_stride:
                assert group.kernel_block_size is not None
                block_stride = group.kernel_block_stride * group.kernel_block_size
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
                block_stride,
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
                num_reqs,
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
            parallel_config=self.vllm_config.parallel_config,
        )
        num_tokens_padded = batch_desc.num_tokens
        num_tokens_across_dp = (
            batch_sync.num_tokens_across_dp if batch_sync is not None else None
        )

        if batch_desc.cg_mode == CUDAGraphMode.FULL:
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

        is_full_cudagraph = batch_desc.cg_mode == CUDAGraphMode.FULL
        # During FULL cudagraph with a model that supports decode metadata updates,
        # the metadata update is captured in the graph, and we can skip the full
        # build below.
        if not (is_full_cudagraph and self.supports_decode_metadata_update):
            draft_attn_metadata = self._build_uniform_attn_metadata(
                num_reqs=num_reqs,
                batch_desc=batch_desc,
                num_query_per_req=self.num_query_per_req,
                seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
                step=self.num_query_per_req,
                causal=self._group_causal,
            )
        else:
            self._map_kernel_block_tables()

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


def gather_aux_rows(
    aux_hidden_states: list[torch.Tensor], index: torch.Tensor
) -> list[torch.Tensor]:
    """`[h[index] for h in aux_hidden_states]` as adjacent column blocks of
    one row-major buffer, so a draft model's fc can read them without a concat
    (`torch.cat(views, dim=-1)` equals that buffer)."""
    h0 = aux_hidden_states[0]
    n, width, count = index.numel(), h0.shape[-1], len(aux_hidden_states)
    packed = h0.new_empty((n, count * width))
    views = [packed[:, i * width : (i + 1) * width] for i in range(count)]
    if n == 0:
        return views
    # One program per row (and column block): whole-row loads in flight.
    block = min(triton.next_power_of_2(width), 8192)
    grid = (n, triton.cdiv(width, block))
    for h, out in zip(aux_hidden_states, views):
        assert h.dim() == 2 and h.stride(1) == 1 and h.shape[-1] == width
        assert h.dtype == h0.dtype
        _gather_rows_kernel[grid](
            out,
            out.stride(0),
            h,
            h.stride(0),
            index,
            width,
            BLOCK=block,
            num_warps=8,
        )
    return views


def _staged_in_place(aux: list[torch.Tensor], staging: torch.Tensor) -> bool:
    """Whether the aux hidden states are the column blocks of `staging` (rows
    from 0), i.e. the target's captured step wrote them in place."""
    if not isinstance(aux, (list, tuple)) or not aux:
        return False
    width = aux[0].shape[-1]
    step = width * staging.element_size()
    return len(aux) * width == staging.shape[1] and all(
        h.dim() == 2
        and h.shape[1] == width
        and h.dtype == staging.dtype
        and h.stride() == (staging.stride(0), 1)
        and h.data_ptr() == staging.data_ptr() + i * step
        for i, h in enumerate(aux)
    )


# Extra programs that pad the buffers past the batch (up to max_num_tokens).
_NUM_PAD_PROGRAMS = 32


@triton.jit
def _pad_dflash_inputs(
    out_input_ids_ptr,
    out_query_positions_ptr,
    out_is_padding_ptr,
    out_query_start_loc_ptr,
    out_seq_lens_ptr,
    out_query_slot_mapping_ptr,
    out_sample_indices_ptr,
    out_sample_pos_ptr,
    out_sample_idx_mapping_ptr,
    pad_idx,
    num_reqs,
    num_query_per_req,
    num_speculative_steps,
    max_num_reqs,
    max_num_tokens,
    PAD_SLOT_ID: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_PAD_PROGRAMS: tl.constexpr,
):
    # Pad per-request buffers to max_num_reqs for CUDA graph safety, split
    # over NUM_PAD_PROGRAMS programs.
    start = pad_idx * BLOCK_SIZE
    stride = NUM_PAD_PROGRAMS * BLOCK_SIZE
    last_query_end = num_reqs * num_query_per_req
    for i in range(num_reqs + start, max_num_reqs + 1, stride):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < max_num_reqs + 1
        tl.store(out_query_start_loc_ptr + block, last_query_end, mask=mask)
    for i in range(num_reqs + start, max_num_reqs, stride):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < max_num_reqs
        tl.store(out_seq_lens_ptr + block, 0, mask=mask)
    # Padded sample slots point at query index 0 (a valid row in
    # last_hidden_states) so CG replay never reads OOB. Padded
    # sample idx mappings point to -1, which is ignored during
    # sampling to prevent writing stale values to draft logits.
    pad_end = max_num_reqs * num_speculative_steps
    for i in range(num_reqs * num_speculative_steps + start, pad_end, stride):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < pad_end
        tl.store(out_sample_indices_ptr + block, 0, mask=mask)
        tl.store(out_sample_pos_ptr + block, 0, mask=mask)
        tl.store(out_sample_idx_mapping_ptr + block, -1, mask=mask)
    # Pad query slot mappings past num_query_tokens with PAD so the
    # captured CG sees PAD slots (no K/V write) for replay sizes
    # larger than the current request count.
    for i in range(last_query_end + start, max_num_tokens, stride):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < max_num_tokens
        tl.store(out_input_ids_ptr + block, 0, mask=mask)
        tl.store(out_query_positions_ptr + block, 0, mask=mask)
        tl.store(out_is_padding_ptr + block, True, mask=mask)
        tl.store(out_query_slot_mapping_ptr + block, PAD_SLOT_ID, mask=mask)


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
    parallel_drafting_token_id,
    block_size,
    block_stride,
    num_query_per_req,
    num_speculative_steps,
    max_num_reqs,
    max_num_tokens,
    max_model_len,
    cp_rank,
    num_reqs,
    SAMPLE_FROM_ANCHOR: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
    CP_SIZE: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_PAD_PROGRAMS: tl.constexpr,
):
    req_idx = tl.program_id(0)
    block_idx = tl.program_id(1)
    if req_idx >= num_reqs:
        if block_idx == 0:
            _pad_dflash_inputs(
                out_input_ids_ptr,
                out_query_positions_ptr,
                out_is_padding_ptr,
                out_query_start_loc_ptr,
                out_seq_lens_ptr,
                out_query_slot_mapping_ptr,
                out_sample_indices_ptr,
                out_sample_pos_ptr,
                out_sample_idx_mapping_ptr,
                req_idx - num_reqs,
                num_reqs,
                num_query_per_req,
                num_speculative_steps,
                max_num_reqs,
                max_num_tokens,
                PAD_SLOT_ID,
                BLOCK_SIZE,
                NUM_PAD_PROGRAMS,
            )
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
        ctx_pos,
        ctx_block_id,
        block_size,
        block_stride,
        cp_rank,
        CP_SIZE,
        CP_INTERLEAVE,
        PAD_SLOT_ID,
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
    # Neither is a position past the context limit: its clamped block lookup
    # would land on the slot of an earlier position.
    q_resident = is_query & (q_block_id != 0) & (query_pos < max_model_len)
    local_q_slot = cp_local_slot(
        query_pos,
        q_block_id,
        block_size,
        block_stride,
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
    # When SAMPLE_FROM_ANCHOR (anchor-first layout), we sample at EVERY query
    # position and each position k predicts the NEXT token (sampled position =
    # query_pos + 1). Otherwise (fill-in layout) the anchor is the bonus token and
    # only the mask tokens at offsets > 0 are sampled from, each AT its own position.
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
        draft_temp = tl.load(temperature_ptr + req_state_idx)
        tl.store(
            out_temperature_ptr + req_state_idx,
            draft_temp,
        )
        tl.store(out_seeds_ptr + req_state_idx, tl.load(seeds_ptr + req_state_idx))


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
    block_stride: int,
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
    _prepare_dflash_inputs_kernel[(num_reqs + _NUM_PAD_PROGRAMS, num_blocks)](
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
        parallel_drafting_token_id,
        block_size,
        block_stride,
        num_query_per_req,
        num_speculative_steps,
        max_num_reqs,
        max_num_tokens,
        max_model_len,
        cp_rank,
        num_reqs,
        SAMPLE_FROM_ANCHOR=sample_from_anchor,
        PAD_SLOT_ID=PAD_SLOT_ID,
        CP_SIZE=cp_size,
        CP_INTERLEAVE=cp_interleave,
        BLOCK_SIZE=BLOCK_SIZE,
        NUM_PAD_PROGRAMS=_NUM_PAD_PROGRAMS,
    )
