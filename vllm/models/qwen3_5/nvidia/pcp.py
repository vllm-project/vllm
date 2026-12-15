# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eager context parallel layers for text-only Qwen3.5 Dense and MoE."""

from dataclasses import replace
from typing import Any, cast

import torch
from torch import nn

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import get_pcp_group, pcp_as_tp
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_mixer2 import (
    mamba_v2_sharded_weight_loader,
)
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionImpl,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.pcp_manager import PCPManager, PCPRecurrentBatch
from vllm.v1.worker.utils import AttentionGroup

_RECURRENT_BATCH_KEY = "pcp_recurrent_batch"


class Qwen35PCPManager(PCPManager):
    @staticmethod
    def validate_config(vllm_config: VllmConfig, supports_mm_inputs: bool) -> None:
        model = vllm_config.model_config
        parallel = vllm_config.parallel_config
        if vllm_config.lora_config is not None:
            raise NotImplementedError("MRV2 PCP does not support LoRA yet.")
        if (
            supports_mm_inputs
            or model.enable_prompt_embeds
            or not model.enforce_eager
            or model.quantization is not None
            or parallel.tensor_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or vllm_config.speculative_config is not None
            or vllm_config.kv_transfer_config is not None
            or vllm_config.attention_config.backend
            not in (None, AttentionBackendEnum.FLASH_ATTN)
        ):
            raise NotImplementedError(
                "Qwen3.5 hybrid PCP requires text-only NVIDIA eager execution "
                "with FlashAttention, unquantized weights, TP=DCP=1, "
                "and no speculative decoding, prompt embeds, or KV transfer."
            )

    def prepare_attn(
        self, input_batch: InputBatch
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        local = super().prepare_attn(input_batch)
        batch = self.global_batch
        assert input_batch.pcp is not None
        assert self._block_tables is not None
        assert self._global_batch_slot_mappings is not None
        assert (
            self._hidden_restore_idx is not None and self._local_gather_idx is not None
        )
        input_batch.pcp = replace(
            input_batch.pcp,
            recurrent_batch=PCPRecurrentBatch(
                batch=batch,
                restore_indices=self._hidden_restore_idx,
                local_indices=self._local_gather_idx,
                block_tables=self._block_tables.gather_block_tables(
                    batch.idx_mapping, batch.num_reqs_after_padding
                ),
                slot_mappings=self._global_batch_slot_mappings[:, : batch.num_tokens],
            ),
        )
        return local


class Qwen35PCPFlashAttentionImpl(FlashAttentionImpl):
    def do_kv_cache_update(
        self,
        layer: nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        # The PCP manager supplies rank-major slots and masks duplicate and
        # padding rows. Each rank publishes the same complete KV update.
        group = get_pcp_group()
        assert slot_mapping.numel() == group.world_size * key.shape[0]
        key = group.all_gather(key.contiguous(), dim=0)
        value = group.all_gather(value.contiguous(), dim=0)
        super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)


class Qwen35PCPFlashAttentionBackend(FlashAttentionBackend):
    @staticmethod
    def get_impl_cls() -> type[FlashAttentionImpl]:
        return Qwen35PCPFlashAttentionImpl

    @classmethod
    def supports_pcp(cls) -> bool:
        return True


class Qwen35PCPGDNBackend(GDNAttentionBackend):
    @classmethod
    def supports_pcp(cls) -> bool:
        return True


class Qwen35PCPGatedDeltaNetAttention(QwenGatedDeltaNetAttention):
    def __init__(self, *args, reduce_results: bool = True, **kwargs) -> None:
        with pcp_as_tp():
            super().__init__(*args, reduce_results=False, **kwargs)
        # These two loaders otherwise read the TP group at weight-load time.
        load_head_weight = mamba_v2_sharded_weight_loader(
            [(self.num_v_heads, 0, False)], self.tp_size, self.tp_rank
        )
        self.A_log.weight_loader = load_head_weight
        self.dt_bias.weight_loader = load_head_weight

    def get_attn_backend(self) -> type[GDNAttentionBackend]:
        return Qwen35PCPGDNBackend

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        qkvz_input: QuantizedActivation | None = None,
    ) -> torch.Tensor:
        group = get_pcp_group()
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict) or _RECURRENT_BATCH_KEY not in metadata:
            return group.all_reduce(super().forward_cuda(hidden_states, qkvz_input))

        recurrent = cast(PCPRecurrentBatch, metadata[_RECURRENT_BATCH_KEY])
        globally_ordered = group.all_gather(hidden_states.contiguous(), dim=0)
        output = super().forward_cuda(globally_ordered[recurrent.restore_indices])
        output = group.all_reduce(output)
        return output[recurrent.local_indices]


class Qwen35PCPModelState(MambaHybridModelState):
    def preprocess_state(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        recurrent = input_batch.pcp.recurrent_batch if input_batch.pcp else None
        if recurrent is not None:
            input_batch = recurrent.batch
            block_tables = recurrent.block_tables
        super().preprocess_state(
            input_batch, block_tables, kv_cache_config, num_computed_tokens
        )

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
        recurrent = input_batch.pcp.recurrent_batch if input_batch.pcp else None
        # FlashAttention reads local queries. GDN needs contiguous request rows.
        local_groups = attn_groups
        if recurrent is not None:
            local_groups = [
                [g for g in groups if not isinstance(g.kv_cache_spec, MambaSpec)]
                for groups in attn_groups
            ]
        metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            local_groups,
            kv_cache_config,
            for_capture,
            ubatch_idx,
            model_specific_attn_metadata,
        )
        if recurrent is None:
            return metadata
        if input_batch.num_tokens == 0:
            # An idle rank still updates KV. FlashAttention returns zeros
            # without launching the attention kernel when metadata is None.
            metadata = dict.fromkeys(metadata)

        recurrent_groups = [
            [g for g in groups if isinstance(g.kv_cache_spec, MambaSpec)]
            for groups in attn_groups
        ]
        metadata.update(
            super().prepare_attn(
                recurrent.batch,
                cudagraph_mode,
                recurrent.block_tables,
                recurrent.slot_mappings,
                recurrent_groups,
                kv_cache_config,
            )
        )
        metadata[_RECURRENT_BATCH_KEY] = recurrent
        return metadata
