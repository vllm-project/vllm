# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Strands Decider: Gemma 4 with an answer-code readout, read under a PrefixLM mask.

The checkpoint is a Gemma 4 model plus `readout.safetensors`, one row per answer
code, and a `decision_config.json` that declares `"interface": "strands-decider"`.
A request sends its state's token count as `prefix_lm_len`. The score of each
code at the question's last token is tanh(W h / c) * c / T, with the soft-cap c
and temperature T from `decision_config.json`. Every layer reads the PrefixLM
blocks, and `StrandsDeciderForSequenceClassificationConfig` builds the
sliding-window layers without their window, as the models were trained.
"""

from typing import TYPE_CHECKING

import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.pooler import DispatchPooler
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.multimodal import MULTIMODAL_REGISTRY

from .adapters import as_seq_cls_model
from .gemma4 import Gemma4Attention
from .gemma4_mm import (
    Gemma4DummyInputsBuilder,
    Gemma4ForConditionalGeneration,
    Gemma4MultiModalProcessor,
    Gemma4ProcessingInfo,
)
from .gemma4_unified import (
    Gemma4UnifiedForConditionalGeneration,
    Gemma4UnifiedProcessingInfo,
)
from .interfaces_base import default_pooling_type
from .prefix_lm_utils import PrefixLMMixin

READOUT_WEIGHTS = "readout.safetensors"


class StrandsDeciderModelState(PrefixLMMixin): ...


if TYPE_CHECKING:
    _StrandsDeciderBase = Gemma4ForConditionalGeneration
else:
    _StrandsDeciderBase = as_seq_cls_model(Gemma4ForConditionalGeneration)


@default_pooling_type(seq_pooling_type="LAST")
@MULTIMODAL_REGISTRY.register_processor(
    Gemma4MultiModalProcessor,
    info=Gemma4ProcessingInfo,
    dummy_inputs=Gemma4DummyInputsBuilder,
)
class StrandsDeciderForSequenceClassification(_StrandsDeciderBase):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        for module in self.modules():
            if isinstance(module, Gemma4Attention):
                module.attn.doc_range_segments = True
                module.attn.use_mm_prefix = True
        model_config = vllm_config.model_config
        decision = model_config.hf_config.decision_config
        self.softcap = decision["final_logit_softcapping"]
        self.temperature = decision["temperature"]
        assert model_config.pooler_config is not None
        self.pooler = DispatchPooler.for_seq_cls(
            model_config.pooler_config, classifier=self.code_scores
        )
        self.secondary_weights = [
            DefaultModelLoader.Source(
                model_or_path=model_config.model,
                revision=model_config.revision,
                prefix="score.",
                allow_patterns_overrides=[READOUT_WEIGHTS],
            )
        ]

    def code_scores(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.score(hidden_states).float()
        return torch.tanh(logits / self.softcap) * (self.softcap / self.temperature)

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        # The readout's only tensor, loaded through `secondary_weights`. A
        # checkpoint without a weight index lists its file with the backbone's.
        return name == "weight"

    @staticmethod
    def get_model_state_cls() -> type[StrandsDeciderModelState]:
        return StrandsDeciderModelState


@MULTIMODAL_REGISTRY.register_processor(
    Gemma4MultiModalProcessor,
    info=Gemma4UnifiedProcessingInfo,
    dummy_inputs=Gemma4DummyInputsBuilder,
)
class StrandsDeciderUnifiedForSequenceClassification(
    StrandsDeciderForSequenceClassification, Gemma4UnifiedForConditionalGeneration
):
    """The 12B, whose base is Gemma 4 Unified."""
