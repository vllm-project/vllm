# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RCCL graph mixing default for CUDA graphs + draft-model speculative decoding."""

import os

import pytest

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm-specific test", allow_module_level=True)

from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig, VllmConfig

ENV = "NCCL_GRAPH_MIXING_SUPPORT"


@pytest.fixture
def tiny_model(tmp_path) -> str:
    from transformers import LlamaConfig

    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    ).save_pretrained(tmp_path)
    return str(tmp_path)


@pytest.fixture
def unset_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # setenv first so monkeypatch restores the original state afterwards.
    monkeypatch.setenv(ENV, "placeholder")
    monkeypatch.delenv(ENV)


def _vllm_config(
    model: str,
    *,
    spec_method: str | None = "draft_model",
    enforce_eager: bool = False,
    tensor_parallel_size: int = 2,
) -> VllmConfig:
    """Build the config like `vllm serve` does; `__post_init__` runs the hook."""
    model_config = ModelConfig(
        model=model,
        skip_tokenizer_init=True,
        dtype="float32",
        max_model_len=128,
        enforce_eager=enforce_eager,
    )
    parallel_config = ParallelConfig(tensor_parallel_size=tensor_parallel_size)
    speculative_config = None
    if spec_method is not None:
        speculative_config = SpeculativeConfig(
            method=spec_method,
            model=model if spec_method == "draft_model" else None,
            num_speculative_tokens=1,
            target_model_config=model_config,
            target_parallel_config=parallel_config,
        )
    return VllmConfig(
        model_config=model_config,
        parallel_config=parallel_config,
        speculative_config=speculative_config,
    )


def test_enabled_for_draft_model_with_graphs_and_collectives(
    unset_env, tiny_model: str
) -> None:
    _vllm_config(tiny_model)
    assert os.environ[ENV] == "1"


@pytest.mark.parametrize(
    ("spec_method", "enforce_eager", "tensor_parallel_size"),
    [
        (None, False, 2),
        ("ngram", False, 2),
        ("draft_model", True, 2),
        ("draft_model", False, 1),
    ],
    ids=["no_spec_decode", "model_free_spec_decode", "no_cudagraphs", "single_rank"],
)
def test_left_unset_otherwise(
    unset_env,
    tiny_model: str,
    spec_method: str | None,
    enforce_eager: bool,
    tensor_parallel_size: int,
) -> None:
    _vllm_config(
        tiny_model,
        spec_method=spec_method,
        enforce_eager=enforce_eager,
        tensor_parallel_size=tensor_parallel_size,
    )
    assert ENV not in os.environ


def test_explicit_user_setting_is_kept(
    monkeypatch: pytest.MonkeyPatch, tiny_model: str
) -> None:
    monkeypatch.setenv(ENV, "0")
    _vllm_config(tiny_model)
    assert os.environ[ENV] == "0"
