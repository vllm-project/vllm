# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.v1.attention.backends import triton_attn_uq_dense
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.triton_attn_uq_dense import (
    TritonAttentionUQDenseBackend,
    dense_draft_block,
)
from vllm.v1.kv_cache_interface import AttentionSpec

# Qwen3.8-27B UQ target, K=7: 3136-token manager block, 1088 B/token/layer.
_MANAGER_BLOCK = 3136
_UQ_PAGE = _MANAGER_BLOCK * 4 * 272


def _spec(block_size: int, dtype: torch.dtype) -> AttentionSpec:
    return AttentionSpec(
        block_size=block_size, num_kv_heads=8, head_size=128, dtype=dtype
    )


def _config(page: int | None):
    return SimpleNamespace(cache_config=SimpleNamespace(mamba_page_size_padded=page))


def test_registered():
    assert (
        AttentionBackendEnum.TRITON_ATTN_UQ_DENSE.get_class()
        is TritonAttentionUQDenseBackend
    )


def test_dense_draft_block():
    assert dense_draft_block(_MANAGER_BLOCK, 4096, _UQ_PAGE) == 784
    assert dense_draft_block(_MANAGER_BLOCK, 2048, _UQ_PAGE) == 1568
    assert dense_draft_block(_MANAGER_BLOCK, 10**9, _UQ_PAGE) is None


@pytest.mark.parametrize(
    "dtype,expected", [(torch.bfloat16, 784), (torch.float8_e4m3fn, 1568)]
)
def test_customize_spec_uses_target_page(dtype: torch.dtype, expected: int):
    with patch.object(
        triton_attn_uq_dense,
        "get_current_vllm_config_or_none",
        return_value=_config(_UQ_PAGE),
    ):
        spec = TritonAttentionUQDenseBackend.customize_spec(
            _spec(_MANAGER_BLOCK, dtype)
        )
    assert spec.block_size == expected
    assert spec.page_size_bytes <= _UQ_PAGE


@pytest.mark.parametrize("config", [None, _config(None)])
def test_customize_spec_falls_back_to_cap(config):
    with patch.object(
        triton_attn_uq_dense, "get_current_vllm_config_or_none", return_value=config
    ):
        spec = TritonAttentionUQDenseBackend.customize_spec(
            _spec(_MANAGER_BLOCK, torch.bfloat16)
        )
    assert spec.block_size == 256


def test_small_blocks_unchanged():
    spec = TritonAttentionUQDenseBackend.customize_spec(_spec(64, torch.bfloat16))
    assert spec.block_size == 64
