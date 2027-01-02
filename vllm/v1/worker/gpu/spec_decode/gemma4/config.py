# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


class Gemma4MTPSpeculatorConfig(MTPSpeculatorConfig):
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.gemma4.speculator.Gemma4Speculator"
    )
    # Draft early exit needs draft steps that advance their positions.
    supported_options = MTPSpeculatorConfig.supported_options - {"draft_early_exit"}
    # The Q-only drafter reads the target's KV and writes none of its own.
    draft_kv_depends_on_lookahead = False

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        super().apply_options(spec)
        if spec.draft_lm_head_quantization is not None and getattr(
            spec.draft_model_config.hf_config, "use_ordered_embeddings", False
        ):
            raise ValueError(
                "draft_lm_head_quantization is not supported with a Gemma 4 "
                "assistant that uses a centroid lm_head (use_ordered_embeddings)."
            )
