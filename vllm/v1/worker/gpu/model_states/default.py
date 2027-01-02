# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.kv_transfer.kv_connector.utils import (
    get_transferred_mrope_position_delta,
)
from vllm.model_executor.layers.attention import Attention
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.attention.backends.utils import compute_mm_prefix_ranges
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.rope import get_rope_state
from vllm.v1.worker.gpu.model_states.interface import (
    ModelSpecificAttnMetadata,
    ModelState,
)
from vllm.v1.worker.gpu.model_states.mm_pruning import (
    maybe_create_mm_pruner,
    uses_multimodal_pruning,
)
from vllm.v1.worker.gpu.model_states.prompt_embeds import PromptEmbedsState
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup


class DefaultModelState(ModelState):
    supports_prompt_embeds = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ):
        super().__init__(vllm_config, model, encoder_cache, device)

        self.prompt_embeds_state: PromptEmbedsState | None = None
        if self.model_config.enable_prompt_embeds:
            self.prompt_embeds_state = PromptEmbedsState(
                self.max_num_reqs,
                self.inputs_embeds_size,
                self.dtype,
                self.device,
                free_after_prefill=vllm_config.kv_transfer_config is None
                or vllm_config.kv_transfer_config.kv_load_failure_policy == "fail",
            )
            if not self.supports_mm_inputs:
                # Persistent buffer analogous to encoder_runner.inputs_embeds.
                embeds_buffer_size = (self.max_num_tokens, self.inputs_embeds_size)
                self.inputs_embeds = torch.zeros(
                    embeds_buffer_size, dtype=self.dtype, device=self.device
                )

        self.rope_state = get_rope_state(
            self.model_config,
            model,
            max_num_reqs=self.max_num_reqs,
            max_num_tokens=self.max_num_tokens,
            max_model_len=self.max_model_len,
            device=self.device,
        )

        # Pruner is used for multimodal embedding pruning (EVS).
        self.mm_pruner = maybe_create_mm_pruner(
            self.model_config, model, self.rope_state, encoder_cache
        )
        # EVS recomputes M-RoPE positions from the pruned encoder outputs.
        self.positions_depend_on_encoder = (
            self.rope_state is not None
            and uses_multimodal_pruning(self.model_config, model)
        )

        # Per-request bidirectional spans. Not kept in the encoder cache:
        # only the first PP rank has one, but every rank builds attn metadata.
        self.mm_prefix_ranges: dict[str, list[tuple[int, int]]] | None = None
        self.mm_prefix_clamp_sliding_window: bool | None = None
        if (
            self.model_config.supports_multimodal_inputs
            and self.model_config.is_mm_prefix_lm
        ):
            self.mm_prefix_ranges = {}
            self.mm_prefix_clamp_sliding_window = any(
                layer.mm_prefix_clamp_sliding_window
                for layer in get_layers_from_vllm_config(
                    vllm_config, Attention
                ).values()
            )

        # Per-request BlockPool scratch/tail block IDs for quantized KV
        # backends requesting AttentionSpec.extra_blocks_per_req > 0.
        self._req_tail_block_ids: dict[str, list[int]] = {}
        self._tail_blk_cpu_ring: list[torch.Tensor] = []
        self._tail_blk_ring_idx: int = 0
        self._tail_blk_gpu: torch.Tensor | None = None

    def get_mm_prefix_ranges(
        self, new_req_data: NewRequestData
    ) -> list[tuple[int, int]]:
        sliding_window = (
            None
            if self.mm_prefix_clamp_sliding_window
            else self.model_config.get_sliding_window()
        )
        return compute_mm_prefix_ranges(
            new_req_data.mm_features,
            sliding_window=sliding_window,
        )

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        if new_req_data.tail_block_ids is not None:
            self._req_tail_block_ids[new_req_data.req_id] = list(
                new_req_data.tail_block_ids
            )
        if self.mm_prefix_ranges is not None:
            self.mm_prefix_ranges[new_req_data.req_id] = self.get_mm_prefix_ranges(
                new_req_data
            )
        if self.rope_state is not None:
            # `prompt_embeds` is a passthrough modality with no grid info, but
            # M-RoPE assumes per-feature grids. Filter it out.
            mm_features = [
                f for f in new_req_data.mm_features if f.modality != "prompt_embeds"
            ]
            position_delta = None
            if not mm_features:
                position_delta = get_transferred_mrope_position_delta(
                    self.vllm_config, new_req_data.sampling_params
                )
            self.rope_state.init_prefill_positions(
                req_index,
                self.model,
                new_req_data.prefill_token_ids,
                mm_features=mm_features,
                position_delta=position_delta,
            )
        if self.prompt_embeds_state is not None:
            self.prompt_embeds_state.add_request(req_index, new_req_data)

    def get_mrope_position_delta(self, req_index: int) -> int | None:
        if self.rope_state is None:
            return None
        return self.rope_state.get_prefill_delta(req_index)

    def remove_request(self, req_id: str) -> None:
        self._req_tail_block_ids.pop(req_id, None)
        if self.mm_prefix_ranges is not None:
            self.mm_prefix_ranges.pop(req_id, None)
        if self.prompt_embeds_state is not None:
            self.prompt_embeds_state.remove_request(req_id)

    def apply_staged_writes(self) -> None:
        if self.rope_state is not None:
            self.rope_state.apply_staged_writes()
        if self.prompt_embeds_state is not None:
            self.prompt_embeds_state.apply_staged_writes()

    def dummy_inputs_embeds(
        self, num_tokens: int, input_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Pre-allocated inputs_embeds buffer for dummy runs.

        Holds the embeddings of `input_ids` when given; otherwise the contents
        are unused.
        """
        if self.supports_mm_inputs:
            inputs_embeds = self.encoder_runner.inputs_embeds
        else:
            inputs_embeds = self.inputs_embeds
        if input_ids is not None:
            inputs_embeds[: input_ids.shape[0]] = self.model.embed_input_ids(input_ids)
        return inputs_embeds[:num_tokens]

    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor:
        if self.supports_mm_inputs:
            self.execute_mm_encoder(scheduled_encoder_inputs)

        if input_batch.num_tokens == 0:
            # Idle PCP ranks still run the padded forward, but embedding an
            # empty token batch can launch an invalid TP all-reduce kernel.
            return self.dummy_inputs_embeds(
                input_batch.num_tokens_after_padding
            ).zero_()

        # Use unpadded input_ids to match is_mm_embed size (num_tokens).
        # input_batch.input_ids may be padded for CUDA graphs.
        input_ids_unpadded = input_batch.input_ids[: input_batch.num_tokens]

        if self.supports_mm_inputs:
            mm_embeds, is_mm_embed = super().gather_mm_embeddings(input_batch)
            if self.mm_pruner is not None and mm_embeds:
                # EVS: recompute mrope positions for pruned media.
                mm_embeds = self.mm_pruner.recompute(mm_embeds, input_batch, req_states)
                # We must flush the staged rope updates for prepare_inputs() to pick up.
                self.apply_staged_writes()

            inputs_embeds = self.encoder_runner.get_inputs_embeds(
                input_ids_unpadded, mm_embeds, is_mm_embed
            )
        else:
            input_embeddings = self.model.embed_input_ids(input_ids_unpadded)
            self.inputs_embeds[: input_embeddings.shape[0]] = input_embeddings
            inputs_embeds = self.inputs_embeds

        if self.prompt_embeds_state is not None:
            self.prompt_embeds_state.apply(
                input_batch, req_states.num_computed_tokens.gpu, inputs_embeds
            )

        return inputs_embeds[: input_batch.num_tokens_after_padding]

    def gather_mm_embeddings(
        self, input_batch: InputBatch, draft_lookahead: int = 0
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        mm_embeds, is_mm_embed = super().gather_mm_embeddings(
            input_batch, draft_lookahead
        )
        if self.mm_pruner is not None:
            # EVS: strip the appended mrope-position channels.
            mm_embeds = self.mm_pruner.strip(mm_embeds)
        return mm_embeds, is_mm_embed

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        if self.rope_state is None:
            return {}  # Common case (1D positions).

        self.rope_state.prepare_positions(
            input_batch.idx_mapping[: input_batch.num_reqs],
            input_batch.query_start_loc,
            req_states.prefill_len.gpu,
            input_batch.positions,
        )
        positions = self.rope_state.get_positions(input_batch.num_tokens_after_padding)
        return {"positions": positions}

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        if self.rope_state is None:
            return {}
        return {"positions": self.rope_state.get_positions(num_tokens)}

    def _prepare_tail_block_table(
        self, input_batch: InputBatch, num_reqs: int
    ) -> torch.Tensor | None:
        if not self._req_tail_block_ids:
            return None
        max_cols = max((len(v) for v in self._req_tail_block_ids.values()), default=0)
        if max_cols <= 0:
            return None
        if (
            self._tail_blk_gpu is None
            or self._tail_blk_gpu.shape[0] < num_reqs
            or self._tail_blk_gpu.shape[1] < max_cols
        ):
            cap_r = max(self.max_num_reqs + 16, num_reqs + 16)
            pin = is_pin_memory_available()
            self._tail_blk_cpu_ring = [
                torch.zeros((cap_r, max_cols), dtype=torch.int32, pin_memory=pin)
                for _ in range(16)
            ]
            self._tail_blk_ring_idx = 0
            self._tail_blk_gpu = torch.zeros(
                (cap_r, max_cols), dtype=torch.int32, device=self.device
            )
        cpu_buf = self._tail_blk_cpu_ring[self._tail_blk_ring_idx]
        self._tail_blk_ring_idx = (self._tail_blk_ring_idx + 1) & 15
        cpu_view = cpu_buf[:num_reqs, :max_cols]
        cpu_np = cpu_view.numpy()
        cpu_np.fill(0)
        for row_i, req_id in enumerate(input_batch.req_ids):
            if row_i >= num_reqs:
                break
            tids = self._req_tail_block_ids.get(req_id)
            if tids:
                cpu_np[row_i, : len(tids)] = tids
        self._tail_blk_gpu[:num_reqs, :max_cols].copy_(
            cpu_view, non_blocking=cpu_buf.is_pinned()
        )
        return self._tail_blk_gpu[:num_reqs, :max_cols]

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        if cudagraph_mode == CUDAGraphMode.FULL:
            # Use padded sizes - padding is handled by model_runner.prepare_attn.
            num_reqs = input_batch.num_reqs_after_padding
            num_tokens = input_batch.num_tokens_after_padding
        else:
            # For piecewise cudagraphs and eager, use unpadded sizes.
            num_reqs = input_batch.num_reqs
            num_tokens = input_batch.num_tokens
        query_start_loc_cpu = torch.from_numpy(
            input_batch.query_start_loc_np[: num_reqs + 1]
        )
        query_start_loc_gpu = input_batch.query_start_loc[: num_reqs + 1]
        max_query_len = input_batch.max_query_len
        if max_query_len is None:
            max_query_len = input_batch.num_scheduled_tokens.max().item()
        seq_lens_cpu_upper_bound = input_batch.seq_lens_cpu_upper_bound
        if for_capture:
            # Capture with worst-case max_seq_len so the graph is valid at any replay.
            max_seq_len = self.max_model_len
        else:
            max_seq_len = seq_lens_cpu_upper_bound[:num_reqs].max().item()
        req_doc_ranges: dict[int, list[tuple[int, int]]] | None = None
        if self.mm_prefix_ranges is not None:
            req_doc_ranges = {
                i: self.mm_prefix_ranges.get(req_id, [])
                for i, req_id in enumerate(input_batch.req_ids)
            }
        dcp_local_seq_lens_cpu_upper_bound = None
        if input_batch.pcp is not None:
            dcp_local_seq_lens_cpu_upper_bound = (
                input_batch.pcp.dcp_local_seq_lens_cpu_upper_bound
            )
        tail_block_table = self._prepare_tail_block_table(input_batch, num_reqs)
        attn_metadata = build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            query_start_loc_gpu=query_start_loc_gpu,
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=max_query_len,
            seq_lens=input_batch.seq_lens,
            max_seq_len=max_seq_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=input_batch.dcp_local_seq_lens,
            dcp_local_seq_lens_cpu_upper_bound=dcp_local_seq_lens_cpu_upper_bound,
            positions=input_batch.positions,
            is_prefilling=torch.from_numpy(input_batch.is_prefilling_np),
            mm_req_doc_ranges=req_doc_ranges,
            for_cudagraph_capture=for_capture,
            rswa_prefix_lens=input_batch.prompt_lens,
            spec_tree_parents=input_batch.spec_tree_parents,
            req_idx=input_batch.idx_mapping_np,
            pcp_partitioned=input_batch.pcp is not None,
            ubatch_idx=ubatch_idx,
            fast_prefill=input_batch.fast_prefill,
            model_specific_attn_metadata=model_specific_attn_metadata,
            tail_block_table=tail_block_table,
        )
        return attn_metadata
