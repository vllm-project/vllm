# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Config of Cohere ASR v2 checkpoints (`model_type: cohere_asr_v2`).

`config.json` holds the architecture, which the model reads at the top level.
Newer exports nest the decoder settings in `decoder_config`; this class lifts
them to the top level. The audio front end and the decoder prompt live in
`processor_config.json` and the decode length in `generation_config.json`;
Transformers doesn't load either into the config, so this class attaches them.
"""

from transformers import PreTrainedConfig


class CohereAsrV2Config(PreTrainedConfig):
    model_type = "cohere_asr_v2"
    # The config needs the checkpoint's processor_config.json, so Transformers
    # must not build a bare instance to diff against.
    has_no_defaults_at_init = True

    def __init__(self, **kwargs) -> None:
        # Top-level keys win, so model_type stays cohere_asr_v2; the other
        # shared keys (vocab size, special token ids) match in both places.
        for key, value in (kwargs.pop("decoder_config", None) or {}).items():
            kwargs.setdefault(key, value)
        super().__init__(**kwargs)
        from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

        processor_config = get_hf_file_to_dict(
            "processor_config.json", self._name_or_path, revision=None
        )
        if processor_config is None:
            raise ValueError(
                f"Cohere ASR v2 checkpoint {self._name_or_path!r} has no "
                "processor_config.json."
            )
        self.feature_extractor = processor_config["feature_extractor"]
        self.prompt_template = processor_config["prompt_template"]
        self.prompt_slots = processor_config["prompt_slots"]

        generation_config = (
            get_hf_file_to_dict(
                "generation_config.json", self._name_or_path, revision=None
            )
            or {}
        )
        # Caps max_model_len at the decode length the checkpoint was exported
        # for, below the decoder's RoPE range.
        if "max_length" in generation_config:
            self.max_seq_len = generation_config["max_length"]
