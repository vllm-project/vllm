# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eager context parallel layers for dense, text-only Qwen3.5."""

from typing import cast

import torch
from torch import nn

from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.v1.attention.backend import AttentionLayer
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionImpl,
    FlashAttentionMetadata,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
from vllm.v1.worker.gpu.pcp_manager import (
    PCP_RECURRENT_METADATA_KEY,
    PCPRecurrentBatch,
)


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

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # An idle rank still publishes KV before reaching this local forward.
        if attn_metadata is not None and attn_metadata.num_actual_tokens == 0:
            return output.zero_()
        return super().forward(
            cast(Attention, layer),
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale,
            output_block_scale,
        )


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
    def get_attn_backend(self) -> type[GDNAttentionBackend]:
        return Qwen35PCPGDNBackend

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        qkvz_input: QuantizedActivation | None = None,
    ) -> torch.Tensor:
        group = get_pcp_group()
        metadata = get_forward_context().attn_metadata
        recurrent = (
            metadata.get(PCP_RECURRENT_METADATA_KEY)
            if isinstance(metadata, dict)
            else None
        )
        if not isinstance(recurrent, PCPRecurrentBatch):
            return group.all_reduce(super().forward_cuda(hidden_states, qkvz_input))

        # GDN convolution and recurrence require contiguous per-request rows,
        # including for prefill continuations and decode-state updates.
        assert qkvz_input is None
        globally_ordered = group.all_gather(hidden_states.contiguous(), dim=0)
        output = super().forward_cuda(globally_ordered[recurrent.restore_indices])
        output = group.all_reduce(output)
        return output[recurrent.local_indices]
