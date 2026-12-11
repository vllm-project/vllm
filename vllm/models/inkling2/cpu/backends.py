# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU attention-metadata backends for the Inkling2 cache layers.

The GPU model's attention layers use a FlashAttention-derived builder and the
conv-state owner a Triton `sconv_seq_metadata` kernel; on CPU both are
replaced by builders that only repackage `CommonAttentionMetadata`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch

from vllm.models.inkling.nvidia.sconv_swa_attn import (
    InklingSconvMetadata,
    InklingSconvMetadataBuilder,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)


@dataclass
class Inkling2CPUAttentionMetadata(AttentionMetadata):
    num_actual_tokens: int
    num_reqs: int
    query_start_loc: list[int]  # host copy, length num_reqs + 1
    seq_lens: list[int]  # host copy, length num_reqs
    block_table: torch.Tensor  # (num_reqs, max_blocks)
    slot_mapping: torch.Tensor  # (T,) int64, < 0: skip


class Inkling2CPUAttentionMetadataBuilder(
    AttentionMetadataBuilder[Inkling2CPUAttentionMetadata]
):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.NEVER

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Inkling2CPUAttentionMetadata:
        cm = common_attn_metadata
        num_reqs = cm.num_reqs
        qsl = cm.query_start_loc_cpu[: num_reqs + 1].tolist()
        seq_lens = cm.seq_lens[:num_reqs].cpu().tolist()
        return Inkling2CPUAttentionMetadata(
            num_actual_tokens=int(qsl[-1]),
            num_reqs=num_reqs,
            query_start_loc=qsl,
            seq_lens=seq_lens,
            block_table=cm.block_table_tensor[:num_reqs],
            slot_mapping=cm.slot_mapping.long(),
        )


class Inkling2CPUAttentionBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "INKLING2_CPU_ATTN"

    @staticmethod
    def get_impl_cls():
        raise NotImplementedError("Inkling2 CPU attention runs inside the layer.")

    @staticmethod
    def get_builder_cls() -> type[Inkling2CPUAttentionMetadataBuilder]:
        return Inkling2CPUAttentionMetadataBuilder


class InklingSconvCPUMetadataBuilder(InklingSconvMetadataBuilder):
    """`InklingSconvMetadataBuilder` with the Triton seq-metadata kernel
    replaced by torch: per-token owning request and its first batch row."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.NEVER

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> InklingSconvMetadata:
        cm = common_attn_metadata
        num_reqs = cm.num_reqs
        qsl = cm.query_start_loc_cpu[: num_reqs + 1].long()
        num_actual = int(qsl[-1])
        num_padded = cm.slot_mapping.shape[0]
        seq_idx = torch.zeros(num_padded, dtype=torch.int32)
        query_start = torch.zeros(num_padded, dtype=torch.int32)
        if num_actual:
            lens = qsl.diff()
            reqs = torch.repeat_interleave(torch.arange(num_reqs), lens)
            seq_idx[:num_actual] = reqs.int()
            query_start[:num_actual] = qsl[reqs].int()
        return InklingSconvMetadata(
            block_table=cm.block_table_tensor[:num_reqs],
            slot_mapping=cm.slot_mapping.long(),
            seq_idx=seq_idx,
            query_start=query_start,
        )


class InklingSconvCPUBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "INKLING_SCONV_SWA"

    @staticmethod
    def get_impl_cls():
        raise NotImplementedError("The conv runs out-of-band.")

    @staticmethod
    def get_builder_cls() -> type[InklingSconvCPUMetadataBuilder]:
        return InklingSconvCPUMetadataBuilder
