# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from functools import wraps

from transformers import PreTrainedTokenizerBase


class InvalidTokenizerConfig(ValueError):
    pass


def _read_tokenizer_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise InvalidTokenizerConfig("Expected an object in tokenizer_config.json")

    # Transformers opens these raw strings outside its resolved repository files.
    if config.pop("init_inputs", []) != []:
        raise InvalidTokenizerConfig("Unexpected init_inputs in tokenizer_config.json")
    for key in (
        "vocab",
        "merges",
        "vocab_file",
        "merges_file",
        "tokenizer_file",
        "gguf_file",
    ):
        if isinstance(config.get(key), str):
            raise InvalidTokenizerConfig(
                f"Unexpected {key} path in tokenizer_config.json"
            )
    config.pop("tokenizer_class", None)
    return config


def patch_tokenizer_loading() -> None:
    """Validate the config resolved by Transformers before constructing a tokenizer."""
    original = PreTrainedTokenizerBase._from_pretrained.__func__
    if getattr(original, "_vllm_checked", False):
        return

    @wraps(original)
    def checked(
        cls,
        resolved_vocab_files,
        pretrained_model_name_or_path,
        init_configuration,
        *args,
        **kwargs,
    ):
        path = resolved_vocab_files.pop("tokenizer_config_file", None)
        if path is not None:
            init_configuration = _read_tokenizer_config(path)
        return original(
            cls,
            resolved_vocab_files,
            pretrained_model_name_or_path,
            init_configuration,
            *args,
            **kwargs,
        )

    vars(checked)["_vllm_checked"] = True
    PreTrainedTokenizerBase._from_pretrained = classmethod(checked)
