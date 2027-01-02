# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


class MambaAttnHybridSpeculatorConfig(DFlashSpeculatorConfig):
    base_method = "mamba_attn_hybrid"
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.mamba_attn_hybrid.speculator."
        "MambaAttnHybridSpeculator"
    )
    projects_context_kv = False
    uses_separate_workspace_lane = True

    @classmethod
    def adapt_draft_model_config(cls, spec: "SpeculativeConfig") -> None:
        if "MambaAttnHybridDraftModel" not in spec.draft_model_config.architectures:
            raise ValueError("mamba_attn_hybrid requires an H-Spec checkpoint")

    @classmethod
    def resolve_num_speculative_tokens(cls, spec: "SpeculativeConfig") -> None:
        # The first position holds the bonus token.
        width = spec.draft_model_config.hf_config.block_size - 1
        if spec.num_speculative_tokens is None:
            spec.num_speculative_tokens = width
        elif spec.num_speculative_tokens > width:
            raise ValueError(f"H-Spec supports at most {width} speculative tokens")
