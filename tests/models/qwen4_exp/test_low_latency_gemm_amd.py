# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the AMD Qwen4Exp tuned-shape `tgemm` selection."""

import sys
import types
from unittest.mock import MagicMock

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="AMD Qwen4Exp GEMM selection needs ROCm"
)

TUNED_SHAPE = (512, 2560)
UNTUNED_SHAPE = (64, 128)


@pytest.fixture
def llg():
    from vllm.models.qwen4_exp.amd import low_latency_gemm

    ops = low_latency_gemm.rocm_aiter_ops
    ops.is_tgemm_tuned.cache_clear()
    ops.is_tgemm_shape_tuned.cache_clear()
    yield low_latency_gemm
    ops.is_tgemm_tuned.cache_clear()
    ops.is_tgemm_shape_tuned.cache_clear()


def _fake_aiter(monkeypatch, row_for):
    mm = MagicMock(name="tgemm.mm")
    aiter_tuned_gemm = types.SimpleNamespace(
        get_GEMM_A16W16_tuned_config=lambda M, N, K, *args: row_for(M, N, K),
        tgemm=types.SimpleNamespace(mm=mm),
    )
    monkeypatch.setitem(sys.modules, "aiter.tuned_gemm", aiter_tuned_gemm)
    return mm


@pytest.mark.parametrize(
    ("num_tokens", "row", "skinny", "use_tgemm"),
    [
        (8, {"libtype": "opus"}, False, True),
        (8, {"libtype": "torch"}, False, False),
        (8, None, False, False),
        # The standard path's wvSplitK or LLMM1 kernel serves this call.
        (4, {"libtype": "opus"}, True, False),
        # LM-head-sized weight: the standard path skips skinny at 2-5 tokens.
        (4, {"libtype": "opus"}, False, True),
    ],
)
def test_op_uses_tgemm_only_for_tuned_rows(
    monkeypatch, llg, num_tokens, row, skinny, use_tgemm
):
    mm = _fake_aiter(monkeypatch, lambda M, N, K: row)
    standard = MagicMock(name="rocm_unquantized_gemm_impl")
    monkeypatch.setattr(llg, "rocm_unquantized_gemm_impl", standard)
    monkeypatch.setattr(llg, "rocm_skinny_gemm_serves", lambda x, weight: skinny)
    x = torch.empty(num_tokens, TUNED_SHAPE[1], dtype=torch.bfloat16, device="meta")
    weight = torch.empty(TUNED_SHAPE, dtype=torch.bfloat16, device="meta")

    llg.qwen4_exp_rocm_tgemm(x, weight)

    if use_tgemm:
        mm.assert_called_once_with(x, weight)
        standard.assert_not_called()
    else:
        mm.assert_not_called()
        standard.assert_called_once_with(x, weight)


def _linears():
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    module = torch.nn.Module()
    module.tuned = ReplicatedLinear(
        TUNED_SHAPE[1],
        TUNED_SHAPE[0],
        bias=False,
        params_dtype=torch.bfloat16,
        disable_tp=True,
    )
    module.untuned = ReplicatedLinear(
        UNTUNED_SHAPE[1],
        UNTUNED_SHAPE[0],
        bias=False,
        params_dtype=torch.bfloat16,
        disable_tp=True,
    )
    module.head = ParallelLMHead(
        TUNED_SHAPE[0], TUNED_SHAPE[1], params_dtype=torch.bfloat16
    )
    return module


@pytest.mark.parametrize(
    ("cdna_version", "cu_count", "expect_swap"),
    [(3, 304, True), (3, 80, False), (4, 304, False)],
)
def test_enable_swaps_only_tuned_linears_on_cdna3(
    default_vllm_config,
    dist_init,
    monkeypatch,
    llg,
    cdna_version,
    cu_count,
    expect_swap,
):
    import vllm.platforms.rocm as rocm_platform
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    _fake_aiter(
        monkeypatch,
        lambda M, N, K: {"libtype": "opus"} if (N, K) == TUNED_SHAPE else None,
    )
    monkeypatch.setattr(rocm_platform, "get_cdna_version", lambda: cdna_version)
    monkeypatch.setattr(llg, "num_compute_units", lambda: cu_count)
    monkeypatch.setattr(llg.rocm_aiter_ops, "is_linear_enabled", lambda: True)
    module = _linears()

    llg.enable_qwen4_exp_low_latency_gemm(module, torch.bfloat16)

    expected = llg.Qwen4ExpTgemmLinearMethod if expect_swap else UnquantizedLinearMethod
    assert type(module.tuned.quant_method) is expected
    assert type(module.untuned.quant_method) is UnquantizedLinearMethod
    expected_head = (
        llg.Qwen4ExpTgemmEmbeddingMethod if expect_swap else UnquantizedEmbeddingMethod
    )
    assert type(module.head.quant_method) is expected_head
