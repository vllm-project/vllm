# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING, Any

from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig

# With more verified slots than MTP_DRAFT_STEPS, MTP drafts the first
# MTP_DRAFT_STEPS and prompt lookup fills the rest from n-grams of
# PROMPT_LOOKUP_MIN to PROMPT_LOOKUP_MAX tokens.
MTP_DRAFT_STEPS = 9
PROMPT_LOOKUP_MIN = 1
PROMPT_LOOKUP_MAX = 8


def uses_prompt_lookup(spec: "SpeculativeConfig") -> bool:
    """Whether Gemma 4 MTP extends its drafts with prompt lookup."""
    return spec.use_gemma4_mtp() and spec.num_speculative_tokens > MTP_DRAFT_STEPS


class Gemma4MTPSpeculatorConfig(MTPSpeculatorConfig):
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.gemma4.prompt_lookup."
        "Gemma4PromptLookupSpeculator"
    )
    supported_options = MTPSpeculatorConfig.supported_options | {
        "draft_body_quantization"
    }

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        super().apply_options(spec)
        # draft_lm_head_quantization quantizes the drafter's own head. Drafters
        # with ordered embeddings score centroid-selected rows of its weight
        # directly instead of running the head.
        hf_config = spec.draft_model_config.hf_config
        if spec.draft_lm_head_quantization is not None and getattr(
            hf_config, "use_ordered_embeddings", False
        ):
            raise ValueError(
                "draft_lm_head_quantization is not supported for Gemma 4 MTP "
                "drafters with ordered embeddings."
            )

    def hash_factors(self) -> list[Any]:
        factors = super().hash_factors()
        # The quantized layers run inside the drafter's compiled forward.
        quantization = self.spec_config.draft_body_quantization
        if quantization is not None:
            factors.append(("draft_body_quantization", quantization))
        return factors
