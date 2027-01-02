# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Default attention backend for Gemma4 when FA4 is unavailable."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm.model_executor.models import config as models_config
from vllm.model_executor.models.config import Gemma4Config
from vllm.platforms import current_platform
from vllm.utils import flashinfer as flashinfer_utils
from vllm.v1.attention.backends import fa_utils
from vllm.v1.attention.backends.registry import AttentionBackendEnum


class _ArchConfig:
    total_num_hidden_layers = 2

    def __getitem__(self, i: int) -> SimpleNamespace:
        return SimpleNamespace(head_size=(256, 512)[i])


def _vllm_config(
    *,
    architecture: str = "Gemma4ForConditionalGeneration",
    cache_dtype: str = "auto",
    dcp: int = 1,
    softcap: float | None = None,
    backend: AttentionBackendEnum | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architecture=architecture,
            model_arch_config=_ArchConfig(),
            hf_text_config=SimpleNamespace(
                layer_types=["sliding_attention", "full_attention"],
                attn_logit_softcapping=softcap,
            ),
        ),
        attention_config=SimpleNamespace(backend=backend, flash_attn_version=None),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
    )


def _resolve(
    vllm_config: SimpleNamespace,
    *,
    capability_family: int = 80,
    flashinfer: bool = True,
    jit_toolchain: bool = True,
    batch_invariant: bool = False,
) -> AttentionBackendEnum | None:
    with (
        patch.object(current_platform, "is_xpu", return_value=False),
        patch.object(current_platform, "is_cuda", return_value=True),
        patch.object(
            current_platform,
            "is_device_capability_family",
            side_effect=lambda family: family == capability_family,
        ),
        patch.object(fa_utils, "is_fa_version_supported", return_value=False),
        patch.object(flashinfer_utils, "has_flashinfer", return_value=flashinfer),
        patch.object(
            models_config,
            "_flashinfer_jit_toolchain_available",
            return_value=jit_toolchain,
        ),
        patch.object(models_config.envs, "VLLM_BATCH_INVARIANT", batch_invariant),
    ):
        Gemma4Config.verify_and_update_config(vllm_config)
    return vllm_config.attention_config.backend


@pytest.mark.parametrize(
    "architecture", ["Gemma4ForCausalLM", "Gemma4ForConditionalGeneration"]
)
def test_sm8x_defaults_to_flashinfer(architecture: str):
    backend = _resolve(_vllm_config(architecture=architecture))
    assert backend == AttentionBackendEnum.FLASHINFER


@pytest.mark.parametrize(
    ("config_kwargs", "resolve_kwargs"),
    [
        ({}, {"capability_family": 70}),
        ({}, {"capability_family": 120}),
        ({}, {"flashinfer": False}),
        ({}, {"jit_toolchain": False}),
        ({}, {"batch_invariant": True}),
        ({"cache_dtype": "fp8"}, {}),
        ({"dcp": 2}, {}),
        ({"softcap": 50.0}, {}),
        ({"architecture": "EmbeddingGemma2Model"}, {}),
    ],
)
def test_falls_back_to_triton(config_kwargs: dict, resolve_kwargs: dict):
    backend = _resolve(_vllm_config(**config_kwargs), **resolve_kwargs)
    assert backend == AttentionBackendEnum.TRITON_ATTN


def test_explicit_backend_is_kept():
    backend = _resolve(_vllm_config(backend=AttentionBackendEnum.TRITON_ATTN))
    assert backend == AttentionBackendEnum.TRITON_ATTN
