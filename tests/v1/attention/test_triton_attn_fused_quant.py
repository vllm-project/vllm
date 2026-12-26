# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8StaticTensorSym,
    kNvfp4Dynamic,
)
from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
from vllm.v1.attention.backends.triton_attn_diffkv import TritonAttentionDiffKVImpl


def _make_triton_impl(
    impl_cls: type[TritonAttentionImpl], kv_cache_dtype: str
) -> TritonAttentionImpl:
    return impl_cls(
        num_heads=8,
        head_size=64,
        scale=64**-0.5,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype=kv_cache_dtype,
    )


@pytest.mark.parametrize(
    "kv_cache_dtype,expected",
    [
        ("auto", True),
        ("fp8", True),
        ("int8_per_token_head", True),
        ("fp8_per_token_head", True),
        ("int4_per_token_head", False),
    ],
)
def test_triton_attn_fused_output_quant_supported_static_fp8(
    kv_cache_dtype: str, expected: bool
) -> None:
    impl = _make_triton_impl(TritonAttentionImpl, kv_cache_dtype)
    assert impl.fused_output_quant_supported(kFp8StaticTensorSym) is expected


@pytest.mark.parametrize(
    "kv_cache_dtype",
    ["auto", "fp8", "int8_per_token_head", "int4_per_token_head"],
)
@pytest.mark.parametrize("quant_key", [kNvfp4Dynamic, kFp8Dynamic128Sym])
def test_triton_attn_fused_output_quant_rejects_non_static_fp8(
    kv_cache_dtype: str, quant_key: QuantKey
) -> None:
    impl = _make_triton_impl(TritonAttentionImpl, kv_cache_dtype)
    assert impl.fused_output_quant_supported(quant_key) is False


@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
def test_triton_attn_diffkv_fused_output_quant_supported(
    kv_cache_dtype: str,
) -> None:
    impl = _make_triton_impl(TritonAttentionDiffKVImpl, kv_cache_dtype)
    assert impl.fused_output_quant_supported(kFp8StaticTensorSym) is True
    assert impl.fused_output_quant_supported(kNvfp4Dynamic) is False
