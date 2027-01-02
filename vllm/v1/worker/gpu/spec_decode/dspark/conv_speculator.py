# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpec sampling on the standard DSpark proposal and rejection paths."""

from typing import TYPE_CHECKING, ClassVar, cast

import torch

from vllm.config import VllmConfig
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

if TYPE_CHECKING:
    from vllm.model_executor.models.qwen3_dspark_conv import (
        Qwen3DSparkConvForCausalLM,
        Qwen3DSparkConvModel,
    )


class DSparkConvSpeculator(DSparkSpeculator):
    requires_tp_rank_sync: ClassVar[bool] = True

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        super().__init__(vllm_config, device)
        self.markov_skip_first_slot: bool = getattr(
            self.draft_model_config.hf_config, "markov_skip_first_slot", False
        )

    def supports_batch_sharded_draft_logits(self) -> bool:
        # DSpec verifies against a full draft logits cache on every TP rank.
        return False

    def _markov_bias(
        self, embed: torch.Tensor, draft_hidden: torch.Tensor, step: int
    ) -> torch.Tensor | None:
        if step == 0 and self.markov_skip_first_slot:
            return None
        # Only the bias sees the residual. The confidence head was trained on
        # the original predecessor embedding, including at the anchor.
        # This speculator is selected only by Qwen3DSparkConvForCausalLM.
        draft = cast("Qwen3DSparkConvForCausalLM", self.model)
        mlp = cast("Qwen3DSparkConvModel", draft.model).markov_hidden_mlp
        if mlp is not None:
            embed = embed + mlp(draft_hidden, embed)
        return draft.markov_bias(embed)
