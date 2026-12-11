# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
import os
from typing import Any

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
from vllm.v1.worker.gpu.spec_decode.dflash.utils import load_dflash_model
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    get_eagle3_aux_layers_from_config,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.utils import get_parallel_drafting_token_id
from vllm.v1.worker.utils import AttentionGroup, groups_with_metadata_builders

logger = init_logger(__name__)


def _early_ctx_env() -> int:
    """K31_SE2: 1 (default) the drafter's context step runs on a side stream from
    the end of the target's lm_head, beside the logits gather and verification;
    0 it runs in the drafter's FULL graph after verification."""
    try:
        return min(1, max(0, int(os.environ.get("K31_SE2", "1") or 0)))
    except ValueError:
        return 0


class DFlashSpeculator(DraftModelSpeculator):
    _speculator_name = "DFlash"  # For logging, so we can share methods with subclasses

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        parallel_config = vllm_config.parallel_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        vllm_config = copy.copy(vllm_config)
        vllm_config.parallel_config = replace(
            parallel_config,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=speculative_config.draft_decode_context_parallel_size,
        )
        super().__init__(vllm_config, device)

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
        speculator_config = speculative_config.speculator_config
        assert isinstance(speculator_config, DFlashSpeculatorConfig)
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
        aux_layers = get_eagle3_aux_layers_from_config(speculative_config)
        cudagraph_mode = vllm_config.compilation_config.cudagraph_mode
        if (
            aux_layers
            and cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
            and not self.context_kv_only
        ):
            self._aux_staging = torch.zeros(
                self._num_graph_context_tokens(self.max_num_reqs),
                len(aux_layers) * vllm_config.model_config.get_hidden_size(),
                dtype=self.dtype,
                device=device,
            )

        # Early context step (K31_SE2): the FULL graph's context step (combine +
        # context K/V) moves to its own graph, replayed on a side stream from the
        # end of the target's lm_head, writing every verify row's K/V (block 0
        # still PAD). A rejected row's position is one of the draft block's query
        # positions, whose K/V every draft layer writes into the same slot before
        # its attention reads the block, so the drafts are the same bits. Needs
        # the base (empty) context anchor: the moved step must not read the
        # rejected counts.
        self._early_ctx_mode = 0
        if (
            self._aux_staging is not None
            and type(self).prepare_context_anchor
            is DFlashSpeculator.prepare_context_anchor
        ):
            self._early_ctx_mode = _early_ctx_env()
        self._early_ctx_graphs: dict[int, tuple[torch.cuda.CUDAGraph, int]] = {}
        self._early_ctx_launched = False
        self._early_ctx_stream: torch.cuda.Stream | None = None
        self._early_ctx_lm_head_end: torch.cuda.Event | None = None
        self._early_ctx_done: torch.cuda.Event | None = None
        self._early_ctx_launches = 0
        self._early_ctx_skips = 0
        if self._early_ctx_mode:
            self._early_ctx_stream = torch.cuda.Stream(device)
            self._early_ctx_lm_head_end = torch.cuda.Event()
            self._early_ctx_done = torch.cuda.Event()
            self._early_ctx_positions = torch.zeros(
                self.max_num_tokens, dtype=torch.int64, device=device
            )
            # Sized at capture from self.hidden_states (a subclass may widen it).
            self._early_ctx_hidden: torch.Tensor | None = None
            logger.info(
                "Early drafter context step (K31_SE2=%d): %s context step on a side "
                "stream after the target lm_head",
                self._early_ctx_mode,
                self._speculator_name,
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
        wants_full = (
            cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
            and not self.context_kv_only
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
        if self._early_ctx_mode:
            self._early_ctx_capture()

    def _prepare_graph_forward(
        self, num_reqs: int, attn_metadata: dict[str, Any] | None
    ) -> None:
        """The FULL graph's context step: combine the staged target hidden
        states, publish the context anchor and store the context K/V. With the
        early context step the graph keeps only the anchor (and the metadata
        update): the combine and the context K/V run before the replay
        (`_eager_context_step` or the early context graph)."""
        num_context = self._num_graph_context_tokens(num_reqs)
        if self._aux_staging is not None and not self._early_ctx_mode:
            self.hidden_states[:num_context].copy_(
                self.model.combine_hidden_states(self._aux_staging[:num_context])
            )
        self.prepare_context_anchor(
            num_reqs, self.target_input_buffers.query_start_loc, self._num_rejected
        )
        if not self._early_ctx_mode:
            self._precompute_context_kv(0, num_context)
        # Recorded in the FULL graph so replays skip the eager metadata build.
        if attn_metadata is not None and self.supports_decode_metadata_update:
            self._update_draft_decode_metadata(attn_metadata, num_reqs)

    # ------------------------------------------------------------------------------
    # The early context step, beside the target's logits gather and verification
    # ------------------------------------------------------------------------------

    def _eager_context_step(self, num_graph_reqs: int) -> None:
        """The stock FULL graph's context step, eagerly (the early context graphs
        leave it out): the same calls on the same rows, the verify's rejected rows
        PAD."""
        num_context = self._num_graph_context_tokens(num_graph_reqs)
        assert self._aux_staging is not None
        self.hidden_states[:num_context].copy_(
            self.model.combine_hidden_states(self._aux_staging[:num_context])
        )
        self._precompute_context_kv(0, num_context)

    def _early_ctx_slots(
        self, out_positions, out_slots, positions, query_start_loc, n, rows_per_req
    ):
        """Context positions and slots of every row of `n` requests (block 0 and
        positions this DCP rank does not own: PAD), one row per group in
        `out_slots`; the rows of _prepare_dflash_inputs_kernel's context part
        without the rejected-row mask."""
        grid = (n, triton.cdiv(rows_per_req, _EARLY_CTX_ROWS_PER_REQ))
        for i, gid in enumerate(self.draft_kv_cache_group_ids):
            block_table = self.block_tables.input_block_tables[gid]
            # The same block stride as propose's prepare_dflash_inputs.
            block_stride = self.block_tables.block_sizes[gid]
            group = self.attn_groups[gid][0]
            if group.kernel_block_stride:
                assert group.kernel_block_size is not None
                block_stride = group.kernel_block_stride * group.kernel_block_size
            _early_ctx_slots_kernel[grid](
                out_positions,
                out_slots[i],
                positions,
                query_start_loc,
                block_table,
                block_table.stride(0),
                self.block_tables.block_sizes[gid],
                block_stride,
                self.block_tables.cp_rank,
                PAD_SLOT_ID=PAD_SLOT_ID,
                CP_SIZE=self.dcp_size,
                CP_INTERLEAVE=self.block_tables.cp_interleave,
                BLOCK_SIZE=_EARLY_CTX_ROWS_PER_REQ,
            )

    def _early_ctx_body(self, num_reqs: int, rows: int, warmup: bool) -> None:
        """The early context graph: every verify row's context slots, the combine
        of the staged aux hidden states (staged on the side stream before the
        replay) and the context K/V."""
        assert self._aux_staging is not None and self._early_ctx_hidden is not None
        tib = self.target_input_buffers
        self._early_ctx_slots(
            self._early_ctx_positions,
            self._early_ctx_slot_mappings,
            tib.positions,
            tib.query_start_loc,
            num_reqs,
            rows // num_reqs,
        )
        if warmup:  # dummy block tables: write no K/V
            self._early_ctx_slot_mappings[:, :rows].fill_(PAD_SLOT_ID)
        self._early_ctx_hidden[:rows].copy_(
            self.model.combine_hidden_states(self._aux_staging[:rows])
        )
        slots = self._early_ctx_slot_mappings
        if self._layer_group_idx is not None:
            context_slots: Any = [slots[g][:rows] for g in self._layer_group_idx]
        else:
            context_slots = slots[0][:rows]
        self.model.precompute_and_store_context_kv(
            self._early_ctx_hidden[:rows],
            self._early_ctx_positions[:rows],
            context_slots,
        )

    def _early_ctx_capture(self) -> None:
        """One early context graph per FULL draft graph's request count, in its
        own pool (it replays beside the eager verification, never beside a graph)."""
        assert self.query_cudagraph_manager is not None
        self._early_ctx_graphs = {}
        if self._early_ctx_hidden is None:
            self._early_ctx_hidden = torch.zeros(
                self._num_graph_context_tokens(self.max_num_reqs),
                self.hidden_states.shape[1],
                dtype=self.hidden_states.dtype,
                device=self.device,
            )
        self._early_ctx_slot_mappings.fill_(PAD_SLOT_ID)
        sizes = sorted(
            {
                desc.num_reqs
                for desc in self.query_cudagraph_manager.graphs
                if desc.cg_mode == CUDAGraphMode.FULL and desc.num_reqs
            }
        )
        if not sizes:
            logger.warning(
                "Early drafter context step: no FULL draft graphs; it stays eager"
            )
            return
        from vllm.distributed.parallel_state import graph_capture

        pool = torch.cuda.graph_pool_handle()
        main = torch.cuda.current_stream()
        with graph_capture(self.device) as context:
            stream = context.stream
            for n in sizes:
                rows = self._num_graph_context_tokens(n)
                self._early_ctx_body(n, rows, warmup=True)
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=stream):
                    self._early_ctx_body(n, rows, warmup=False)
                self._early_ctx_graphs[n] = (graph, rows)
        main.wait_stream(stream)
        logger.info("Early drafter context step: graphs for %s requests", sizes)

    def early_ctx_launch(
        self,
        input_batch: InputBatch,
        aux_hidden_states: list[torch.Tensor] | None,
    ) -> bool:
        """At the end of the target's lm_head (current stream): start this step's
        context step on the side stream, if the step qualifies (a uniform verify
        of every request, a captured request count); `propose` joins it."""
        if (
            not self._early_ctx_mode
            or self._early_ctx_launched
            or not aux_hidden_states
        ):
            return False
        n = input_batch.num_reqs
        entry = self._early_ctx_graphs.get(n)
        if entry is None:
            return False
        graph, rows = entry
        tib = self.target_input_buffers
        if (
            input_batch.num_tokens != rows
            or input_batch.positions.data_ptr() != tib.positions.data_ptr()
            or input_batch.query_start_loc.data_ptr() != tib.query_start_loc.data_ptr()
            or not (input_batch.num_scheduled_tokens[:n] == rows // n).all()
        ):
            if self._early_ctx_skips < 3:
                self._early_ctx_skips += 1
                logger.info(
                    "Early drafter context step: step not served (tokens %d, "
                    "rows %d, positions aliased %s, query starts aliased %s)",
                    input_batch.num_tokens,
                    rows,
                    input_batch.positions.data_ptr() == tib.positions.data_ptr(),
                    input_batch.query_start_loc.data_ptr()
                    == tib.query_start_loc.data_ptr(),
                )
            return False
        if self._early_ctx_launches == 0:
            logger.info(
                "Early drafter context step: first side-stream step (%d requests)", n
            )
        self._early_ctx_launches += 1
        assert self._early_ctx_stream is not None
        assert self._early_ctx_done is not None
        assert self._early_ctx_lm_head_end is not None
        assert self._aux_staging is not None
        self._early_ctx_lm_head_end.record()
        side = self._early_ctx_stream
        side.wait_event(self._early_ctx_lm_head_end)
        with torch.cuda.stream(side):
            torch.cat(
                [h[:rows] for h in aux_hidden_states],
                dim=-1,
                out=self._aux_staging[:rows],
            )
            graph.replay()
            self._early_ctx_done.record(side)
        self._early_ctx_launched = True
        return True

    def early_ctx_join(self) -> bool:
        """Order the current stream after this step's early context step; whether
        one was launched."""
        if not self._early_ctx_launched:
            return False
        assert self._early_ctx_done is not None
        torch.cuda.current_stream().wait_event(self._early_ctx_done)
        self._early_ctx_launched = False
        return True

    def _prepare_graph_replay(
        self,
        input_batch: InputBatch,
        num_graph_reqs: int,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_rejected: torch.Tensor,
        dummy_run: bool,
        early_ctx_staged: bool = False,
    ) -> None:
        """Eager work before a FULL replay: stage the inputs _prepare_graph_forward
        reads and store the context rows past the graph's num_context rows."""
        num_reqs = input_batch.num_reqs
        num_target_tokens = input_batch.num_tokens
        num_context = self._num_graph_context_tokens(num_graph_reqs)
        if not early_ctx_staged:  # else the side stream staged and stored them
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

        # FlashAttention's AOT split schedule is wrong for a windowed drafter,
        # and `_get_sliding_window_configs` leaves it on or off depending on
        # whether the target also runs FlashAttention. Decide it here instead.
        for groups in self.attn_groups:
            for group in groups_with_metadata_builders(groups):
                builder = group.get_metadata_builder()
                kv_group = kv_cache_config.kv_cache_groups[group.kv_cache_group_id]
                if getattr(builder, "aot_schedule", False) and issubclass(
                    kv_group.manager_cls, SlidingWindowManager
                ):
                    # `aot_schedule` belongs to FlashAttention's builder, not
                    # to the base class this loop is typed against.
                    builder.aot_schedule = False  # type: ignore[attr-defined]

        self.draft_kv_cache_group_ids = [
            gid for gid, g in enumerate(self.attn_groups) if g
        ]
        assert self.draft_kv_cache_group_ids, "No draft attention groups found."
        self.draft_kv_cache_group_id = self.draft_kv_cache_group_ids[0]

        # Per-group context slot buffers for the precompute (one row per group).
        self._context_slot_mappings = make_slot_mappings(
            len(self.draft_kv_cache_group_ids), self.max_num_tokens, self.device
        )
        if self._early_ctx_mode:
            # The early context step's own context slots (every verify row; block 0
            # PAD), read by its graph while the stock ones above are rewritten.
            self._early_ctx_slot_mappings = torch.full_like(
                self._context_slot_mappings, PAD_SLOT_ID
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
            torch.cat(
                [h[:start] for h in aux_hidden_states],
                dim=-1,
                out=self._aux_staging[:start],
            )
        if start == num_tokens:
            return
        if aux_hidden_states:
            hidden_states = self.model.combine_hidden_states(
                torch.cat([h[start:num_tokens] for h in aux_hidden_states], dim=-1)
            )
        else:
            hidden_states = last_hidden_states[start:num_tokens]
        self.hidden_states[start:num_tokens].copy_(hidden_states)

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

        if self.pcp_manager is not None and not dummy_run:
            self.block_tables.gather_block_tables(
                input_batch.idx_mapping, num_reqs_padded=num_reqs
            )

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
            self.early_ctx_join()
            self._store_hidden_states(
                num_target_tokens, last_hidden_states, aux_hidden_states
            )
            self._precompute_context_kv(0, num_target_tokens, dummy_run)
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

        # This step's context step ran on the side stream (joined here).
        early_ctx_ran = self.early_ctx_join()
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            assert batch_desc.num_reqs is not None
            self._prepare_graph_replay(
                input_batch,
                batch_desc.num_reqs,
                last_hidden_states,
                aux_hidden_states,
                num_rejected,
                dummy_run,
                early_ctx_staged=early_ctx_ran,
            )
            if self._early_ctx_mode and not early_ctx_ran:
                # The graph leaves the context step out: run it here, as the
                # stock graph would (rejected rows PAD).
                self._eager_context_step(batch_desc.num_reqs)
                self._early_ctx_skips += 1
                if self._early_ctx_skips in (1, 10, 100, 1000, 10000):
                    logger.info(
                        "Early drafter context step: %d eager, %d on the side stream",
                        self._early_ctx_skips,
                        self._early_ctx_launches,
                    )
        else:
            self._store_hidden_states(
                num_target_tokens, last_hidden_states, aux_hidden_states
            )
            self.prepare_context_anchor(
                num_reqs, input_batch.query_start_loc, num_rejected
            )
            self._precompute_context_kv(0, num_target_tokens, dummy_run)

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


# Extra programs that pad the buffers past the batch (up to max_num_tokens).
_NUM_PAD_PROGRAMS = 32

# Rows per program of the early context slot kernel (a verify block is k + 1 rows).
_EARLY_CTX_ROWS_PER_REQ = 32


@triton.jit
def _early_ctx_slots_kernel(
    out_positions_ptr,
    out_slot_mapping_ptr,
    positions_ptr,
    query_start_loc_ptr,
    block_table_ptr,
    block_table_stride,
    block_size,
    block_stride,
    cp_rank,
    PAD_SLOT_ID: tl.constexpr,
    CP_SIZE: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # The context part of _prepare_dflash_inputs_kernel with every row valid:
    # positions and slots of all of a request's rows (null block 0 and positions
    # another DCP rank owns: PAD), whatever the verify will reject.
    req_idx = tl.program_id(0)
    block_idx = tl.program_id(1)
    ctx_start = tl.load(query_start_loc_ptr + req_idx)
    ctx_end = tl.load(query_start_loc_ptr + req_idx + 1)
    num_ctx = ctx_end - ctx_start
    j = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    is_ctx = j < num_ctx
    ctx_pos_idx = ctx_start + tl.where(is_ctx, j, 0)
    ctx_pos = tl.load(positions_ptr + ctx_pos_idx, mask=is_ctx, other=0)
    ctx_block_num = ctx_pos // (block_size * CP_SIZE)
    ctx_block_num = tl.minimum(ctx_block_num, block_table_stride - 1)
    ctx_block_id = tl.load(
        block_table_ptr + req_idx * block_table_stride + ctx_block_num,
        mask=is_ctx,
        other=0,
    ).to(tl.int64)
    ctx_resident = is_ctx & (ctx_block_id != 0)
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
    ctx_slot = tl.where(ctx_resident, local_ctx_slot, PAD_SLOT_ID)
    tl.store(out_positions_ptr + ctx_start + j, ctx_pos, mask=is_ctx)
    tl.store(out_slot_mapping_ptr + ctx_start + j, ctx_slot, mask=is_ctx)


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
    q_resident = is_query & (q_block_id != 0)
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
        tl.store(
            out_temperature_ptr + req_state_idx,
            tl.load(temperature_ptr + req_state_idx),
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
