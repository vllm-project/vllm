# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from transformers import DebertaV2Config, PreTrainedConfig


class GLiNER2Config(PreTrainedConfig):
    model_type = "gliner2"
    attribute_map = {"text_config": "encoder_config"}
    sub_configs = {"encoder_config": DebertaV2Config}

    def __init__(self, encoder_config: dict | None = None, **kwargs):
        self.encoder_config = DebertaV2Config(**(encoder_config or {}))
        super().__init__(**kwargs)
