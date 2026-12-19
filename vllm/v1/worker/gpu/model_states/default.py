# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.kv_transfer.kv_connector.utils import (
    get_transferred_mrope_position_delta,
)
from vllm.model_executor.layers.mrope_position_cache import MRoPEPositionCache
from vllm.v1.attention.backends.utils import compute_mm_prefix_ranges
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
from vllm.v1.worker.gpu.block_table import BlockTables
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
        # The model's cache of M-RoPE positions (EVS only), and the KV cache
        # group and block size its slots are addressed with.
        self.position_cache: MRoPEPositionCache | None = None
        self.position_cache_group_id = 0
        self.position_cache_block_size = 0

        # Per-request bidirectional MM ranges. Not kept in the encoder cache:
        # only the first PP rank has one, but every rank builds attn metadata.
        self.mm_prefix_ranges: dict[str, list[tuple[int, int]]] | None = None
        if (
            self.model_config.supports_multimodal_inputs
            and self.model_config.is_mm_prefix_lm
        ):
            self.mm_prefix_ranges = {}

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        if self.mm_prefix_ranges is not None:
            hf_text_config = self.model_config.hf_text_config
            self.mm_prefix_ranges[new_req_data.req_id] = compute_mm_prefix_ranges(
                [new_req_data.mm_features],
                sliding_window=self.model_config.get_sliding_window(),
                clamp_sliding_window=getattr(
                    self.model, "mm_prefix_clamp_sliding_window", False
                )
                or getattr(hf_text_config, "mm_prefix_clamp_sliding_window", False),
                span_pad=getattr(self.model, "mm_prefix_span_leading_pad_modulus", 0),
            )[0]
        if self.rope_state is not None and not self._restore_cached_positions(
            req_index, new_req_data
        ):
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

    def _restore_cached_positions(
        self, req_index: int, new_req_data: NewRequestData
    ) -> bool:
        """Read the positions of a request's cached prefix from the model's
        position cache, as the pruned media in it may not sit where the model's
        layout puts it. Returns False if the request must lay its positions
        out."""
        num_cached = new_req_data.num_computed_tokens
        if (
            self.position_cache is None
            or num_cached == 0
            or not new_req_data.mm_features
        ):
            return False
        # Media past the prefix is pruned and positioned when it is encoded,
        # starting from the layout the model computes.
        if any(
            f.mm_position.offset + f.mm_position.length > num_cached
            for f in new_req_data.mm_features
        ):
            return False

        assert self.rope_state is not None
        block_ids = new_req_data.block_ids[self.position_cache_group_id]
        prefix = self.position_cache.load(
            block_ids, self.position_cache_block_size, num_cached
        )
        # The rest of the prompt is text, continuing from the last position.
        delta = int(prefix.max()) + 1 - num_cached
        prefill_len = len(new_req_data.prefill_token_ids)
        tail = np.arange(num_cached, prefill_len, dtype=np.int32) + delta
        positions = np.concatenate(
            [prefix, np.broadcast_to(tail, (prefix.shape[0], tail.shape[0]))],
            axis=1,
        )
        self.rope_state.stage_prefill_positions(req_index, positions, delta)
        return True

    def remove_request(self, req_id: str) -> None:
        if self.mm_prefix_ranges is not None:
            self.mm_prefix_ranges.pop(req_id, None)
        if self.prompt_embeds_state is not None:
            self.prompt_embeds_state.remove_request(req_id)

    def apply_staged_writes(self) -> None:
        if self.rope_state is not None:
            self.rope_state.apply_staged_writes()
        if self.prompt_embeds_state is not None:
            self.prompt_embeds_state.apply_staged_writes()

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        self.position_cache = None
        layers = get_layers_from_vllm_config(self.vllm_config, MRoPEPositionCache)
        if not layers:
            return
        ((layer_name, layer),) = layers.items()
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
            if layer_name in group.layer_names:
                self.position_cache = layer
                self.position_cache_group_id = group_id
                self.position_cache_block_size = group.block_size
                return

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
            req_idx=input_batch.idx_mapping_np,
            pcp_partitioned=input_batch.pcp is not None,
            ubatch_idx=ubatch_idx,
            fast_prefill=input_batch.fast_prefill,
            model_specific_attn_metadata=model_specific_attn_metadata,
        )
        return attn_metadata
