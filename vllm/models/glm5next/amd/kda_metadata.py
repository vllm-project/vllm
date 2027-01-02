# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm GLM-5.3-Flash KDA attention metadata.

`GDNAttentionMetadataBuilder` plus the chunk schedule of AITER's HIP prefill
conv (`kda_prefill_conv` "aiter"), built once per step on the host for all
layers.
"""

import torch

from vllm.models.glm5next.common.kda import (
    AITER_CONV1D_BLOCK_M,
    AITER_CONV1D_MIN_TOKENS,
)
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import (
    CommonAttentionMetadata,
    build_conv1d_chunk_schedule,
)


class Glm5NextROCmKDAMetadataBuilder(GDNAttentionMetadataBuilder):
    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
    ) -> GDNAttentionMetadata:
        attn_metadata = super().build(
            common_prefix_len,
            common_attn_metadata,
            num_accepted_tokens,
            num_decode_draft_tokens_cpu,
            fast_build,
        )
        if attn_metadata.nums_dict is not None:
            # Same non-spec query_start_loc the base builder schedules over.
            query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
            if attn_metadata.spec_sequence_masks_cpu is not None:
                query_lens_cpu = query_start_loc_cpu.diff()[
                    ~attn_metadata.spec_sequence_masks_cpu
                ]
                query_start_loc_cpu = torch.zeros(
                    query_lens_cpu.numel() + 1, dtype=torch.int32
                )
                torch.cumsum(query_lens_cpu, dim=0, out=query_start_loc_cpu[1:])
            # Shorter steps keep vLLM's conv, which needs no schedule.
            if query_start_loc_cpu[-1] >= AITER_CONV1D_MIN_TOKENS:
                attn_metadata.nums_dict[AITER_CONV1D_BLOCK_M] = (
                    build_conv1d_chunk_schedule(
                        query_start_loc_cpu,
                        AITER_CONV1D_BLOCK_M,
                        common_attn_metadata.query_start_loc.device,
                    )
                )
        return attn_metadata


class Glm5NextROCmKDABackend(GDNAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "GLM5NEXT_KDA_ROCM"

    @staticmethod
    def get_builder_cls() -> type[Glm5NextROCmKDAMetadataBuilder]:
        return Glm5NextROCmKDAMetadataBuilder
