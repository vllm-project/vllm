# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from transformers import DebertaV2Config, PreTrainedConfig


class GLiNER2Config(PreTrainedConfig):
    model_type = "gliner2"
    sub_configs = {"encoder_config": DebertaV2Config}

    def __init__(self, encoder_config: dict | DebertaV2Config | None = None, **kwargs):
        self.encoder_config = (
            encoder_config
            if isinstance(encoder_config, DebertaV2Config)
            else DebertaV2Config(**(encoder_config or {}))
        )
        super().__init__(**kwargs)

    def get_text_config(self, decoder=None, encoder=None) -> DebertaV2Config:
        return self.encoder_config

    def check_decide_layout(self) -> None:
        if (
            getattr(self, "architecture", None) != "span"
            or getattr(self, "counting_layer", None) != "count_lstm"
        ):
            raise ValueError("Only the GLiNER2.5 Decide span checkpoint is supported")
        if getattr(self, "token_pooling", "first") != "first":
            raise ValueError("GLiNER2 requires first-subtoken pooling")
