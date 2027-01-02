# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression checks for initialization of the additional graph-only plans."""

from types import SimpleNamespace

import pytest
import torch

import vllm.config
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.kernels.linear.cute_dsl import skinny_gemm_plans as plans
from vllm.model_executor.layers.utils import maybe_use_skinny_gemm


@pytest.mark.parametrize("shape", [(37888, 3584), (3584, 18944)])
@pytest.mark.parametrize(
    "mode,expected",
    [
        (CUDAGraphMode.NONE, False),
        (CUDAGraphMode.PIECEWISE, False),
        (CUDAGraphMode.FULL, True),
        (CUDAGraphMode.FULL_AND_PIECEWISE, True),
        (CUDAGraphMode.FULL_DECODE_ONLY, True),
        (None, False),
    ],
)
def test_mlp_graph_guard(monkeypatch, shape, mode, expected):
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=mode, compile_ranges_endpoints=[8192]
        )
    )
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(
        plans,
        "get_skinny_gemm_plan",
        lambda n, k: plans.SM90_SKINNY_GEMM_PLANS.get((n, k)),
    )

    def enabled(shape):
        layer = SimpleNamespace(
            weight=torch.empty(*shape, device="meta", dtype=torch.bfloat16)
        )
        maybe_use_skinny_gemm(layer)
        return getattr(layer, "use_skinny_gemm", False)

    assert enabled(shape) == expected
    assert enabled(shape) == expected  # idempotent for the next layer
    assert config.compilation_config.compile_ranges_endpoints == (
        [4, 8192] if expected else [8192]
    )
    legacy = next(
        k for k in plans.SM90_SKINNY_GEMM_PLANS if k not in plans.SM90_DECODE_MLP_PLANS
    )
    assert enabled(legacy)
    assert not enabled((29, 13))
