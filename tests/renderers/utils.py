# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared offline `ModelConfig` and `VllmConfig` factories for renderer and
entrypoint unit tests."""

from collections.abc import Mapping
from typing import Any

import torch
from transformers import GPT2Config, PreTrainedConfig

from tests.config_utils import create_test_model_config, create_test_vllm_config
from vllm.config import LoadConfig, ModelConfig, VllmConfig
from vllm.config.model import RunnerOption, TokenizerMode, get_served_model_name
from vllm.transformers_utils.utils import maybe_model_redirect

DEFAULT_MODEL_NAME = "openai-community/gpt2"


def _resolve_n_head(hidden_size: int) -> int:
    for candidate in (12, 8, 4, 2):
        if hidden_size >= candidate and hidden_size % candidate == 0:
            return candidate
    return 1


def _build_default_hf_config(
    *,
    hidden_size: int,
    vocab_size: int,
    max_model_len: int,
    num_labels: int | None,
) -> GPT2Config:
    extra_kwargs = {"num_labels": num_labels} if num_labels is not None else {}
    return GPT2Config(
        architectures=["GPT2LMHeadModel"],
        n_embd=hidden_size,
        n_layer=2,
        n_head=_resolve_n_head(hidden_size),
        vocab_size=vocab_size,
        n_positions=max(1024, max_model_len),
        **extra_kwargs,
    )


def create_frontend_model_config(
    model: str = DEFAULT_MODEL_NAME,
    *,
    tokenizer: str | None = None,
    served_model_name: str | list[str] | None = None,
    hf_config: PreTrainedConfig | Mapping[str, Any] | None = None,
    hidden_size: int | None = None,
    vocab_size: int | None = None,
    num_labels: int | None = None,
    max_model_len: int = 100,
    dtype: torch.dtype | str = torch.float32,
    runner: RunnerOption = "auto",
    tokenizer_mode: TokenizerMode = "auto",
    skip_tokenizer_init: bool = False,
    enable_prompt_embeds: bool = False,
    renderer_num_workers: int = 1,
    **kwargs: Any,
) -> ModelConfig:
    """Create a real `ModelConfig` for renderer and serving unit tests without
    contacting Hugging Face Hub during config initialization.

    `model` only sets the frontend model identifier and default `tokenizer` /
    `served_model_name`; it does not resolve or select model architecture from
    Hugging Face Hub. Model architecture comes from a small offline `GPT2Config`
    by default, or from an explicit `hf_config` when architecture-specific
    semantics are needed.
    """
    if "hf_config_path" in kwargs:
        raise ValueError(
            "Use `hf_config` instead of `hf_config_path` "
            "with create_frontend_model_config."
        )
    if hf_config is not None:
        if hidden_size is not None or vocab_size is not None or num_labels is not None:
            raise ValueError(
                "Cannot specify `hidden_size`, `vocab_size`, or `num_labels` "
                "when `hf_config` is provided."
            )
    else:
        hf_config = _build_default_hf_config(
            hidden_size=768 if hidden_size is None else hidden_size,
            vocab_size=50257 if vocab_size is None else vocab_size,
            max_model_len=max_model_len,
            num_labels=num_labels,
        )

    model_config = create_test_model_config(
        hf_config,
        skip_tokenizer_init=skip_tokenizer_init,
        max_model_len=max_model_len,
        dtype=dtype,
        runner=runner,
        tokenizer_mode=tokenizer_mode,
        enable_prompt_embeds=enable_prompt_embeds,
        renderer_num_workers=renderer_num_workers,
        **kwargs,
    )

    local_config_dir = model_config.model
    model_config.hf_config_path = local_config_dir
    model_config.served_model_name = get_served_model_name(model, served_model_name)
    resolved_model = maybe_model_redirect(model)
    model_config.model = resolved_model
    model_config.tokenizer = maybe_model_redirect(
        tokenizer if tokenizer is not None else resolved_model
    )
    return model_config


def create_frontend_vllm_config(
    model: str | None = None,
    *,
    model_config: ModelConfig | None = None,
    model_config_kwargs: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> VllmConfig:
    """Create a real `VllmConfig` for renderer and serving unit tests."""
    if model_config is not None:
        if model is not None or model_config_kwargs is not None:
            raise ValueError(
                "Cannot specify `model` or `model_config_kwargs` when "
                "`model_config` is provided."
            )
    else:
        model_config = create_frontend_model_config(
            DEFAULT_MODEL_NAME if model is None else model,
            **(dict(model_config_kwargs) if model_config_kwargs is not None else {}),
        )

    if "load_config" not in kwargs:
        kwargs["load_config"] = LoadConfig(load_format="dummy")

    return create_test_vllm_config(model_config=model_config, **kwargs)
