# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Config definitions for ExtractHiddenStatesModel, to be used with
the extract_hidden_states spec decoding method."""

import os

from transformers import PreTrainedConfig

from vllm.transformers_utils.utils import without_trust_remote_code


class ExtractHiddenStatesConfig(PreTrainedConfig):
    model_type = "extract_hidden_states"

    def __init__(
        self,
        model: PreTrainedConfig | dict | None = None,
        method: str | None = "extract_hidden_states",
        **kwargs,
    ):
        assert method == "extract_hidden_states"

        if isinstance(model, dict):
            model_dict = model
        elif isinstance(model, PreTrainedConfig):
            model_dict = model.to_dict()
        else:
            model_dict = {}

        # Combine: model_dict first, then kwargs override
        combined = {**model_dict, **kwargs}
        # Remove architectures from the base, we'll set it explicitly
        combined = {k: v for k, v in combined.items() if k != "architectures"}

        combined["architectures"] = ["ExtractHiddenStatesModel"]

        if isinstance(model, PreTrainedConfig):
            text_config = model.get_text_config()
            if text_config is not None and text_config is not model:
                # to_dict() serializes nested configs. Restore the typed text
                # config under its original key for get_hf_text_config().
                combined[_find_text_config_key(model, text_config)] = text_config

        layer_ids = combined.get("eagle_aux_hidden_state_layer_ids")
        if isinstance(layer_ids, (list, tuple)):
            # Match EagleModelMixin so cache slots and captured layers agree.
            combined["eagle_aux_hidden_state_layer_ids"] = sorted(set(layer_ids))

        super().__init__(**combined)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike,
        **kwargs,
    ) -> "ExtractHiddenStatesConfig":
        config_dict, kwargs = cls.get_config_dict(
            pretrained_model_name_or_path, **without_trust_remote_code(kwargs)
        )
        return cls.from_dict(config_dict, **kwargs)

    def to_json_string(self, use_diff: bool = True) -> str:
        # we override use_diff to False as initializing
        # ExtractHiddenStatesConfig with default arguments is not supported
        del use_diff
        return super().to_json_string(use_diff=False)


def _find_text_config_key(
    model: PreTrainedConfig, text_config: PreTrainedConfig
) -> str:
    for key in ("text_config", "decoder", "generator", "text_encoder"):
        if getattr(model, key, None) is text_config:
            return key
    return "text_config"
