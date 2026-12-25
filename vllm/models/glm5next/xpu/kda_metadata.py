# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash KDA metadata for XPU: prefix-cache prefill checkpoints."""

import torch

from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadataBuilder,
)


class Glm5NextKDAMetadataBuilder(GDNAttentionMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.plan_flashinfer_checkpoints = (
            kv_cache_spec.prefill_checkpoint_alignment is not None
        )
        # The checkpoint plan holds no slots and update_block_table()
        # regathers checkpoint.state_indices, so one build serves every group.
        self.supports_update_block_table = self.speculative_config is None
        if self.supports_update_block_table:
            # Opts into MRV2's aligned-index precompute.
            self.mamba_aligned_state_indices: torch.Tensor | None = None


class Glm5NextKDAAttentionBackend(GDNAttentionBackend):
    # Keeps get_name() == "GDN_ATTN": the XPU platform rounds GDN block sizes
    # by that name.

    @staticmethod
    def get_builder_cls() -> type[Glm5NextKDAMetadataBuilder]:
        return Glm5NextKDAMetadataBuilder
