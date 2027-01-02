# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.5 Karpo decisions, read at every question's marker."""

from collections.abc import Iterable, Mapping

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.pooler.tokwise import pooler_for_token_classify
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.multimodal import MULTIMODAL_REGISTRY

from .d3 import D3ProcessingInfo
from .interfaces_base import default_pooling_type
from .qwen3_5 import Qwen3_5ForConditionalGeneration
from .qwen3_vl import Qwen3VLDummyInputsBuilder, Qwen3VLMultiModalProcessor
from .utils import AutoWeightsLoader, StageMissingLayer, WeightsMapper, no_init_weights


class KarpoProcessingInfo(D3ProcessingInfo):
    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None, "video": 0}


@default_pooling_type(tok_pooling_type="STEP")
@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=KarpoProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class KarpoForTokenClassification(Qwen3_5ForConditionalGeneration):
    is_pooling_model = True
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "language_model.": "language_model.model.",
            "mtp.": None,
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        with no_init_weights(
            self,
            lambda mod: StageMissingLayer("output", mod),
            targets=(LogitsProcessor, ParallelLMHead),
        ):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = vllm_config.model_config
        self.score = nn.Linear(
            config.get_hidden_size(),
            len(config.hf_config.decision_config["codes"]),
            bias=False,
            dtype=torch.float32,
        )
        pooler_config = config.pooler_config
        assert pooler_config is not None
        self.pooler = pooler_for_token_classify(pooler_config, classifier=self.score)
        self.secondary_weights = [
            DefaultModelLoader.Source(
                model_or_path=config.model,
                revision=config.revision,
                prefix="score.",
                allow_patterns_overrides=["readout.safetensors"],
            )
        ]

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        return name == "weight"

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )
