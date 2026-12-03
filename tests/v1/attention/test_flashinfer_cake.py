# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for `--attention-backend CAKE`."""

import pytest

from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip("FlashInfer backend requires a CUDA platform.", allow_module_level=True)

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.attention import AttentionConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.attention.backends.flashinfer import FlashInferImpl
from vllm.v1.attention.backends.registry import AttentionBackendEnum


def test_alias_selects_flashinfer_with_cake():
    config = AttentionConfig(backend=AttentionBackendEnum.CAKE)
    assert config.backend == AttentionBackendEnum.FLASHINFER
    assert config.flashinfer_paged_backend == "cake"


def test_alias_from_attention_backend_argument():
    engine_args = EngineArgs(model="facebook/opt-125m", attention_backend="CAKE")
    config = engine_args.create_engine_config().attention_config
    assert config.backend == AttentionBackendEnum.FLASHINFER
    assert config.flashinfer_paged_backend == "cake"


@pytest.mark.skipif(
    not current_platform.is_cuda() or current_platform.is_device_capability_family(100),
    reason="needs a CUDA GPU outside the SM100 family",
)
def test_rejected_outside_sm100_family():
    attention_config = AttentionConfig(backend=AttentionBackendEnum.CAKE)
    with (
        set_current_vllm_config(VllmConfig(attention_config=attention_config)),
        pytest.raises(ValueError, match="SM100"),
    ):
        FlashInferImpl(
            num_heads=32,
            head_size=128,
            scale=128**-0.5,
            num_kv_heads=8,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
        )
