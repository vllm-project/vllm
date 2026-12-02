# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLiNER2.5 Decide's trained scalar head over selected DeBERTa-v2 tokens."""

import regex as re
import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.pooler.tokwise import pooler_for_token_classify
from vllm.model_executor.models.deberta import DebertaEncoderMixin
from vllm.model_executor.models.interfaces_base import (
    VllmModelForPooling,
    default_pooling_type,
)
from vllm.model_executor.models.utils import WeightsMapper


@default_pooling_type(seq_pooling_type="CLS", tok_pooling_type="STEP")
class Gliner2ForSchemaExtraction(DebertaEncoderMixin, VllmModelForPooling):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        width = self.text_config.hidden_size
        with torch.device("meta"):
            self.classifier = nn.Sequential(
                nn.Linear(width, 2 * width), nn.ReLU(), nn.Linear(2 * width, 1)
            )
        self.init_parameters(self.classifier, dtype=self.model_config.head_dtype)
        pooler_config = self.model_config.pooler_config
        assert pooler_config is not None
        self.pooler = pooler_for_token_classify(
            pooler_config, classifier=self.classifier.__call__
        )
        self.ignore_unexpected_prefixes.extend(
            ("count_embed.", "count_pred.", "span_rep.")
        )

    def _patch_config(self) -> None:
        # AutoModel builds the nested DeBERTa backbone, not the GLiNER2 head.
        self.config = self.text_config
        super()._patch_config()

    def _create_hf_to_vllm_mapper(self) -> None:
        super()._create_hf_to_vllm_mapper()
        # Map the outer prefix before the backend maps DeBERTa's own encoder.*.
        outer = WeightsMapper(orig_to_new_regex={re.compile(r"^encoder\."): "model."})
        self.hf_to_vllm_mapper = outer | self.hf_to_vllm_mapper
