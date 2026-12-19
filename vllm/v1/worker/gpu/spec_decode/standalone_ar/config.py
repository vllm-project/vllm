# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.spec_decode.speculator_config import (
    DraftModelSpeculatorConfig,
)

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig
    from vllm.config.model import HfOverrides


class StandaloneARSpeculatorConfig(DraftModelSpeculatorConfig):
    """A speculator that drafts autoregressively with its own draft model."""

    base_method = "draft_model"
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator.StandaloneARSpeculator"
    )
    draft_has_own_vocab = True
    one_token_draft_decodes = True
    # An independent model with its own positional limit.
    shares_target_positions = False

    @classmethod
    def draft_hf_overrides(cls, spec: "SpeculativeConfig") -> "HfOverrides":
        """A draft model in its own right keeps its architecture, so it only
        gets the target's overrides. The rewrite stays while the method is
        still to be detected, as what a checkpoint is rewritten to is what
        tells an MTP or EAGLE head apart from a standalone draft model.
        """
        from vllm.config import SpeculativeConfig

        return SpeculativeConfig.compose_draft_hf_overrides(
            spec.target_model_config.hf_overrides,
            rewrite_architecture=spec.method is None,
        )

    @property
    def num_lookahead_tokens(self) -> int:
        return self.num_speculative_tokens

    @property
    def max_num_new_slots_for_drafting(self) -> int:
        # The autoregressive draft-model input retains one unsliced token.
        return 1
