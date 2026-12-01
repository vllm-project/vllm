# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLiNER2.5 Decide's classification head over the DeBERTa-v2 backbone."""

from functools import cached_property

from torch import nn
from transformers import DebertaV2Config

from vllm.config import VllmConfig
from vllm.model_executor.layers.pooler import SelectedTokenScorePooler
from vllm.model_executor.models.interfaces_base import VllmModelForPooling
from vllm.model_executor.models.transformers.pooling import DebertaEncoderMixin
from vllm.model_executor.models.utils import WeightsMapper


class Gliner2ForSchemaExtraction(DebertaEncoderMixin, VllmModelForPooling):
    """Serve the Decide classifier, not the checkpoint's extraction heads."""

    default_seq_pooling_type = "CLS"

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        width = self.model.config.hidden_size
        classifier = nn.Sequential(
            nn.Linear(width, 2 * width), nn.ReLU(), nn.Linear(2 * width, 1)
        )
        self.pooler = SelectedTokenScorePooler(
            classifier, positions_key="label_positions"
        )

    @cached_property
    def _from_config_kwargs(self) -> dict:
        config = self.config
        if config.architecture != "span" or config.counting_layer != "count_lstm":
            raise ValueError("Only the GLiNER2.5 Decide span checkpoint is supported")
        encoder = config.encoder_config
        if encoder.get("model_type", "deberta-v2") != "deberta-v2":
            raise ValueError("Only GLiNER2 checkpoints with DeBERTa-v2 are supported")
        if getattr(config, "token_pooling", "first") != "first":
            raise ValueError("GLiNER2 requires first-subtoken pooling")
        return {"config": DebertaV2Config(**encoder), "dtype": self.model_config.dtype}

    def _create_hf_to_vllm_mapper(self) -> None:
        self.hf_to_vllm_mapper = WeightsMapper(
            orig_to_new_prefix={
                "encoder.": "model.",
                "classifier.": "pooler.classifier.",
                "count_embed.": None,
                "count_pred.": None,
                "span_rep.": None,
            }
        )
        self._maybe_apply_model_mapping()
