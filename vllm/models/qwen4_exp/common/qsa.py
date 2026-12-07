# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Main-attention step state shared by the QSA platform implementations."""

from typing import Any

from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    CommonAttentionMetadata,
)


class Qwen4ExpQSACommonBackend(AttentionBackend):
    def get_cudagraph_support(self) -> AttentionCGSupport:
        return AttentionCGSupport.UNIFORM_BATCH

    @property
    def supports_draft_decode_update(self) -> bool:
        return True

    def prepare(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        for_cudagraph_capture: bool = False,
        **kwargs: Any,
    ) -> None:
        """Keep cache addresses shared with the current runner batch."""
        self.num_actual_tokens = common_attn_metadata.num_actual_tokens
        self.max_query_len = common_attn_metadata.max_query_len
        self.block_table = common_attn_metadata.block_table_tensor
        self.slot_mapping = common_attn_metadata.slot_mapping

    def update_draft_decode(self) -> None:
        """Decode batch bounds stay fixed and addresses reference runner buffers."""
