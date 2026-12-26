# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from torch import nn
from transformers import (
    AutoModelForTokenClassification,
    DebertaV2Config,
    DebertaV2Model,
    PreTrainedConfig,
    PreTrainedModel,
)
from transformers.modeling_outputs import TokenClassifierOutput


class GLiNER2Config(PreTrainedConfig):
    model_type = "gliner2"
    attribute_map = {"text_config": "encoder_config"}
    sub_configs = {"encoder_config": DebertaV2Config}
    default_tok_pooling_type = "STEP"

    def __init__(self, encoder_config: dict | None = None, **kwargs):
        self.encoder_config = DebertaV2Config(**(encoder_config or {}))
        super().__init__(**kwargs)
        # The checkpoint requests SDPA, which HF DeBERTa does not implement.
        if self._attn_implementation == "sdpa":
            self._attn_implementation = "eager"
        self.num_labels = 1  # One logit per label marker.
        self.validate_architecture()

    def validate_architecture(self) -> None:
        if getattr(self, "architecture", None) != "span":
            raise ValueError("Only the GLiNER2.5 Decide span checkpoint is supported")
        if getattr(self, "token_pooling", None) not in ("first", "mean"):
            raise ValueError("GLiNER2 Decide requires first or mean subtoken pooling")


class GLiNER2ForTokenClassification(PreTrainedModel):
    config_class = GLiNER2Config
    base_model_prefix = "encoder"
    _keys_to_ignore_on_load_unexpected = [r"^(count_embed|count_pred|span_rep)\."]

    def __init__(self, config: GLiNER2Config):
        config.validate_architecture()  # Recheck after HF overrides.
        super().__init__(config)
        self.encoder = DebertaV2Model(config.encoder_config)
        size = config.encoder_config.hidden_size
        self.classifier = nn.Sequential(
            nn.Linear(size, 2 * size), nn.ReLU(), nn.Linear(2 * size, config.num_labels)
        )
        self.post_init()

    def forward(self, *args, **kwargs) -> TokenClassifierOutput:
        output = self.encoder(*args, **kwargs)
        return TokenClassifierOutput(logits=self.classifier(output[0]))


AutoModelForTokenClassification.register(GLiNER2Config, GLiNER2ForTokenClassification)
