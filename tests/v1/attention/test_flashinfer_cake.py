# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for `--attention-backend CAKE`."""

import pytest

from tests.v1.attention.utils import create_vllm_config
from vllm.config import set_current_vllm_config
from vllm.config.attention import AttentionConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform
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
    not current_platform.is_device_capability(100), reason="Cake needs SM100"
)
@pytest.mark.parametrize(
    "num_heads, kv_cache_dtype, paged_backend",
    [
        # Nemotron 3.5 Super geometry with an NVFP4 KV cache.
        (32, "nvfp4", "cake"),
        # Other head counts or KV cache dtypes keep trtllm-gen.
        (16, "nvfp4", "trtllm-gen"),
        (32, "fp8", "trtllm-gen"),
    ],
)
def test_layer_paged_backend(num_heads, kv_cache_dtype, paged_backend):
    pytest.importorskip("flashinfer.cake_fmha_super_nvfp4")
    from vllm.v1.attention.backends.flashinfer import FlashInferImpl

    vllm_config = create_vllm_config()
    vllm_config.attention_config.flashinfer_paged_backend = "cake"
    with set_current_vllm_config(vllm_config):
        impl = FlashInferImpl(
            num_heads=num_heads,
            head_size=128,
            scale=128**-0.5,
            num_kv_heads=2,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype=kv_cache_dtype,
        )
    assert impl._paged_backend == paged_backend
