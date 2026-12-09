# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention backend for Grouped Value Attention (GVA).

The GVA layer (vllm/model_executor/layers/attention/gva_attention.py) runs the
kernels itself; this backend only builds the per-step metadata they need.
"""

from dataclasses import dataclass
from typing import ClassVar

import torch

from vllm.config.cache import CacheDType
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills


class GVAAttentionBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["auto"]

    @staticmethod
    def get_name() -> str:
        return "GVA_ATTN"

    @staticmethod
    def get_builder_cls() -> type["GVAAttentionMetadataBuilder"]:
        return GVAAttentionMetadataBuilder


@dataclass
class GVAAttentionMetadata:
    """One step's batch, shared by all GVA layers. The batch is reordered so
    that the decodes (one new token each) come first."""

    num_decode_tokens: int
    # [num_decodes] int32: tokens in each decode request's cache, the new one
    # included.
    decode_seq_lens: torch.Tensor
    # [num_decodes, max_pages] int32: each decode request's pages, in order.
    decode_block_table: torch.Tensor
    # (start, end) of each prompt's tokens in the batch, after the decodes.
    prompt_ranges: list[tuple[int, int]]


class GVAAttentionMetadataBuilder(AttentionMetadataBuilder[GVAAttentionMetadata]):
    # Decode-only batches can be replayed as full CUDA graphs: the decode kernel
    # reads decode_seq_lens and decode_block_table on the GPU, and both are
    # views of the runner's persistent buffers.
    _cudagraph_support: ClassVar[AttentionCGSupport] = (
        AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(1)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> GVAAttentionMetadata:
        m = common_attn_metadata
        num_decodes, num_prompts, num_decode_tokens, _ = split_decodes_and_prefills(
            m, decode_threshold=1
        )
        starts = m.query_start_loc_cpu.tolist()
        prompt_ranges = [
            (starts[i], starts[i + 1])
            for i in range(num_decodes, num_decodes + num_prompts)
        ]
        # The prefill kernel attends a prompt to itself only, so a prompt must
        # have no cached context (GVAForCausalLMConfig disables chunked prefill
        # and prefix caching).
        seq_lens_cpu = m.seq_lens_cpu_upper_bound  # exact for prefill rows
        if seq_lens_cpu is not None:
            for i, (start, end) in enumerate(prompt_ranges, num_decodes):
                if int(seq_lens_cpu[i]) != end - start:
                    raise NotImplementedError(
                        "GVA attention does not support prompts with cached "
                        "context (chunked prefill or prefix caching)."
                    )
        return GVAAttentionMetadata(
            num_decode_tokens=num_decode_tokens,
            decode_seq_lens=m.seq_lens[:num_decodes],
            decode_block_table=m.block_table_tensor[:num_decodes],
            prompt_ranges=prompt_ranges,
        )
