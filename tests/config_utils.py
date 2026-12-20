# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline factories for constructing real `ModelConfig` and `VllmConfig` objects
in unit tests without Hugging Face Hub network access or model weights."""

import atexit
import hashlib
import json
import shutil
import tempfile
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from transformers import PreTrainedConfig

from vllm.config import ModelConfig, VllmConfig

_CACHE_LOCK = threading.Lock()
_CACHE_ROOT: Path | None = None
_CACHED_CONFIG_DIRS: dict[str, Path] = {}


def _default_hf_config() -> PreTrainedConfig:
    from transformers import LlamaConfig

    return LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=1024,
        max_position_embeddings=2048,
    )


def _serialize_hf_config(
    hf_config: PreTrainedConfig | Mapping[str, Any] | None,
) -> str:
    if hf_config is None:
        hf_config = _default_hf_config()
    if isinstance(hf_config, PreTrainedConfig):
        return hf_config.to_json_string()
    if isinstance(hf_config, Mapping):
        return json.dumps(dict(hf_config), indent=2, sort_keys=True)
    raise TypeError(
        "`hf_config` must be a `PreTrainedConfig`, `Mapping`, or `None`, "
        f"got {type(hf_config).__name__}."
    )


def _get_cached_config_dir(
    hf_config: PreTrainedConfig | Mapping[str, Any] | None,
) -> str:
    global _CACHE_ROOT
    payload = _serialize_hf_config(hf_config)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    with _CACHE_LOCK:
        if _CACHE_ROOT is None or not _CACHE_ROOT.is_dir():
            _CACHE_ROOT = Path(tempfile.mkdtemp(prefix="vllm_test_configs_"))
            atexit.register(shutil.rmtree, _CACHE_ROOT, True)

        config_dir = _CACHED_CONFIG_DIRS.get(digest)
        if config_dir is None or not (config_dir / "config.json").is_file():
            config_dir = _CACHE_ROOT / digest
            config_dir.mkdir(parents=True, exist_ok=True)
            (config_dir / "config.json").write_text(payload, encoding="utf-8")
            _CACHED_CONFIG_DIRS[digest] = config_dir

        return str(config_dir)


def create_test_model_config(
    hf_config: PreTrainedConfig | Mapping[str, Any] | None = None,
    *,
    skip_tokenizer_init: bool = True,
    **kwargs: Any,
) -> ModelConfig:
    """Create a real `ModelConfig` backed by a cached local `config.json`.

    Runs full `ModelConfig` initialization without contacting Hugging Face Hub.
    Defaults to a minimal `LlamaForCausalLM` configuration (`hidden_size=256`,
    `num_hidden_layers=2`, `num_attention_heads=4`, `head_dim=64`) with
    `skip_tokenizer_init=True`.

    Args:
        hf_config: Optional `PreTrainedConfig` or `config.json` dictionary to
            materialize locally. Defaults to a minimal `LlamaConfig`.
        skip_tokenizer_init: Passed to `ModelConfig` (defaults to `True` so no
            tokenizer files are required).
        **kwargs: Additional keyword arguments forwarded to `ModelConfig`
            (such as `dtype`, `max_model_len`, `quantization`, or
            `hf_overrides`).

    Returns:
        A fully initialized `ModelConfig` instance.

    """
    return ModelConfig(
        model=_get_cached_config_dir(hf_config),
        skip_tokenizer_init=skip_tokenizer_init,
        **kwargs,
    )


def create_test_vllm_config(
    hf_config: PreTrainedConfig | Mapping[str, Any] | None = None,
    *,
    model_config: ModelConfig | None = None,
    model_config_kwargs: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> VllmConfig:
    """Create a real `VllmConfig` with a non-null offline `ModelConfig`.

    Args:
        hf_config: Optional `PreTrainedConfig` or `config.json` dictionary
            forwarded to `create_test_model_config` when `model_config` is not
            explicitly provided.
        model_config: Optional pre-built `ModelConfig` to attach directly.
        model_config_kwargs: Optional keyword arguments forwarded to
            `create_test_model_config`.
        **kwargs: Additional sub-configs and options forwarded to `VllmConfig`
            (such as `cache_config`, `parallel_config`, `scheduler_config`,
            `quant_config`, or `compilation_config`).

    Returns:
        A fully initialized `VllmConfig` instance.

    Raises:
        ValueError: If `model_config` is combined with `hf_config` or
            `model_config_kwargs`.

    """
    if model_config is not None:
        if hf_config is not None or model_config_kwargs is not None:
            raise ValueError(
                "Cannot specify `hf_config` or `model_config_kwargs` when "
                "`model_config` is provided."
            )
    else:
        model_config = create_test_model_config(
            hf_config,
            **(dict(model_config_kwargs) if model_config_kwargs is not None else {}),
        )

    return VllmConfig(model_config=model_config, **kwargs)
