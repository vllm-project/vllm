# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.attention import CrossAttention
from vllm.utils.torch_utils import PIN_MEMORY, async_tensor_h2d
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.core.single_type_kv_cache_manager import CrossAttentionManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup
from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.interface import (
    ModelSpecificAttnMetadata,
    ModelState,
)
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup


@dataclass
class EncoderDecoderAttnMetadata(ModelSpecificAttnMetadata):
    encoder_seq_lens: dict[int, tuple[torch.Tensor, np.ndarray]]

    def get_extra_common_attn_kwargs(
        self, kv_cache_group_id: int, num_reqs: int
    ) -> dict[str, Any]:
        encoder_seq_lens = self.encoder_seq_lens.get(kv_cache_group_id)
        if encoder_seq_lens is None:
            return {}
        encoder_seq_lens_gpu, encoder_seq_lens_cpu = encoder_seq_lens
        return {
            "encoder_seq_lens": encoder_seq_lens_gpu[:num_reqs],
            "encoder_seq_lens_cpu": encoder_seq_lens_cpu[:num_reqs],
        }


class EncoderDecoderModelState(ModelState):
    """ModelState for cross-attention encoder-decoder models
    (Whisper, CohereASR, NemotronParse, ...)
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        assert encoder_cache is not None
        if vllm_config.model_config.enable_prompt_embeds:
            raise ValueError(
                "--enable-prompt-embeds is not supported with encoder-decoder models."
            )
        super().__init__(vllm_config, model, encoder_cache, device)

        self.max_encoder_len = getattr(
            self.model_config.hf_config,
            "max_source_positions",
            self.max_model_len,
        )
        self.encoder_seq_lens_gpu = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=self.device
        )
        # Encoder length of each request, by request index; set on add_request.
        self.encoder_seq_lens_by_index = np.zeros(self.max_num_reqs, dtype=np.int32)

        self.encoder_outputs: list[torch.Tensor] = []
        self._precompute_encoder_kv = getattr(model, "precompute_encoder_kv", None)
        if self._precompute_encoder_kv is not None and any(
            isinstance(layer, CrossAttention)
            and not layer.attn_backend.supports_kv_cache_update_bypass
            for layer in model.modules()
        ):
            self._precompute_encoder_kv = None

    @property
    def precomputes_encoder_kv(self) -> bool:
        return (
            self.vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL
            and self._precompute_encoder_kv is not None
        )

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        self.encoder_seq_lens_by_index[req_index] = sum(
            feature.mm_position.get_num_embeds()
            for feature in new_req_data.mm_features or ()
        )

    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> None:
        if not scheduled_encoder_inputs:
            # Decode steps: encoder K/V are in cross-attention KV cache.
            self.encoder_outputs = []
            return None
        # Ensure encoder inputs are ordered consistently with input_batch.req_ids.
        encoder_inputs: dict[str, list[int]] = {}
        for req_id in input_batch.req_ids:
            req_encoder_inputs = scheduled_encoder_inputs.get(req_id, [])
            if req_encoder_inputs:
                encoder_inputs[req_id] = req_encoder_inputs
        _, mm_kwargs = self.encoder_runner.prepare_mm_inputs(encoder_inputs)
        if mm_kwargs:
            # Encoder-decoder models consume encoder outputs through the
            # `encoder_outputs` forward kwarg, not `inputs_embeds`. Single modality
            # so execute_mm_encoder preserves request order; use its return value
            # directly. No need to store in encoder_cache: cross-attention K/V are
            # written to the KV cache on the first step; decode steps use the cache.
            with self.encoder_runner.timed_encoder_operation(encoder_inputs.keys()):
                self.encoder_outputs = self.encoder_runner.execute_mm_encoder(mm_kwargs)
        else:
            # Decode steps: encoder K/V are in cross-attention KV cache.
            self.encoder_outputs = []
        return None

    def prepare_encoder_kv_cache(self, attn_metadata: dict[str, Any]) -> None:
        if self.encoder_outputs:
            assert self._precompute_encoder_kv is not None
            self._precompute_encoder_kv(self.encoder_outputs, attn_metadata)
            self.encoder_outputs = []

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, Any]:
        model_inputs = {"encoder_outputs": self.encoder_outputs}
        self.encoder_outputs = []
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        return {"encoder_outputs": []}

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
    ) -> dict[str, Any]:
        assert ubatch_idx == 0, "DBO is not supported"
        if cudagraph_mode == CUDAGraphMode.FULL:
            num_reqs = input_batch.num_reqs_after_padding
            num_tokens = input_batch.num_tokens_after_padding
        else:
            num_reqs = input_batch.num_reqs
            num_tokens = input_batch.num_tokens
        enc_dec_attn_metadata = EncoderDecoderAttnMetadata(
            self._get_encoder_seq_lens(
                input_batch.idx_mapping_np,
                kv_cache_config.kv_cache_groups,
                for_capture,
                num_reqs,
            )
        )

        query_start_loc_cpu = torch.from_numpy(input_batch.query_start_loc_np)
        seq_lens_cpu_upper_bound = input_batch.seq_lens_cpu_upper_bound
        mixed_full_graph = self.precomputes_encoder_kv and (
            for_capture or cudagraph_mode == CUDAGraphMode.FULL
        )
        if mixed_full_graph:
            # FA3 chooses its scheduler metadata layout from these bounds.
            # Use the graph's bounds even when replaying a decode-only batch.
            max_query_len = min(num_tokens, self.max_model_len)
        else:
            max_query_len = input_batch.num_scheduled_tokens.max().item()
        max_seq_len = (
            self.max_model_len
            if for_capture or mixed_full_graph
            else int(seq_lens_cpu_upper_bound[:num_reqs].max())
        )
        attn_metadata = build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            query_start_loc_gpu=input_batch.query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=max_query_len,
            seq_lens=input_batch.seq_lens,
            max_seq_len=max_seq_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=input_batch.dcp_local_seq_lens,
            model_specific_attn_metadata=enc_dec_attn_metadata,
            for_cudagraph_capture=for_capture,
            rswa_prefix_lens=input_batch.prompt_lens,
        )
        return attn_metadata

    def _get_encoder_seq_lens(
        self,
        idx_mapping_np: np.ndarray,
        kv_cache_groups: list[KVCacheGroup],
        for_capture: bool,
        num_reqs: int,
    ) -> dict[int, tuple[torch.Tensor, np.ndarray]]:
        encoder_seq_lens = torch.zeros(
            num_reqs, dtype=torch.int32, pin_memory=PIN_MEMORY
        )
        encoder_seq_lens_np = encoder_seq_lens.numpy()
        if not for_capture:
            # During normal execution, use actual encoder lengths.
            num_scheduled = len(idx_mapping_np)
            encoder_seq_lens_np[:num_scheduled] = self.encoder_seq_lens_by_index[
                idx_mapping_np
            ]
        else:
            # During CUDA graph capture, use max encoder length so max_seqlen_k
            # is captured with the correct value for cross-attention.
            encoder_seq_lens_np[:] = self.max_encoder_len

        async_tensor_h2d(encoder_seq_lens, out=self.encoder_seq_lens_gpu[:num_reqs])
        self.encoder_seq_lens_gpu[num_reqs:].fill_(0)
        encoder_seq_lens_gpu = self.encoder_seq_lens_gpu[:num_reqs]

        seq_lens_by_group: dict[int, tuple[torch.Tensor, np.ndarray]] = {}
        for kv_cache_group_idx, kv_cache_group in enumerate(kv_cache_groups):
            if issubclass(kv_cache_group.manager_cls, CrossAttentionManager):
                seq_lens_by_group[kv_cache_group_idx] = (
                    encoder_seq_lens_gpu,
                    encoder_seq_lens_np,
                )
        return seq_lens_by_group
