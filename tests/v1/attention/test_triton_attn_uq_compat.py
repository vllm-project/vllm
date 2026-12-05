# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.triton_attn_uq_compat import (
    TritonAttentionUQCompatBackend,
)
from vllm.v1.kv_cache_interface import AttentionSpec


def _spec(block_size: int) -> AttentionSpec:
    return AttentionSpec(
        block_size=block_size,
        num_kv_heads=8,
        head_size=128,
        dtype=torch.bfloat16,
    )


def test_registered():
    assert (
        AttentionBackendEnum.TRITON_ATTN_UQ_COMPAT.get_class()
        is TritonAttentionUQCompatBackend
    )


@pytest.mark.parametrize("block_size,expected", [(64, 64), (256, 256), (3136, 256)])
def test_draft_page_is_capped(block_size: int, expected: int):
    spec = TritonAttentionUQCompatBackend.customize_spec(_spec(block_size))
    assert spec.block_size == expected
