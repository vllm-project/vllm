# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for `--attention-backend CAKE`."""

from vllm.config.attention import AttentionConfig
from vllm.engine.arg_utils import EngineArgs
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

