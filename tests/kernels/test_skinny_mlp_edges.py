# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Isolation and fallback of the additional SM90 plans."""

from types import SimpleNamespace

import pytest
import torch
from torch import fx

import vllm.config
from vllm.compilation.backends import _specialize_skinny_gemm
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.kernels.linear.cute_dsl import skinny_gemm_plans as plans
from vllm.model_executor.layers.utils import maybe_use_skinny_gemm


def configuration(monkeypatch, endpoints):
    comp = SimpleNamespace(
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        compile_ranges_endpoints=endpoints,
    )
    monkeypatch.setattr(
        vllm.config,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(compilation_config=comp),
    )
    return comp


@pytest.mark.parametrize("cc", [(9, 0), (10, 0), (10, 3), (12, 1), (8, 0), None])
def test_table_isolation(monkeypatch, cc):
    table = plans.SKINNY_GEMM_PLANS_BY_CAPABILITY.get(cc, {})
    monkeypatch.setattr(plans, "get_skinny_gemm_plan", lambda n, k: table.get((n, k)))
    config = configuration(monkeypatch, [16, 8192])
    for shape in plans.SM90_DECODE_MLP_PLANS:
        layer = SimpleNamespace(
            weight=torch.empty(*shape, dtype=torch.bfloat16, device="meta")
        )
        maybe_use_skinny_gemm(layer)
        assert getattr(layer, "use_skinny_gemm", False) == (shape in table)
        selected = table.get(shape)
        assert (selected is plans.SM90_DECODE_MLP_PLANS[shape]) == (cc == (9, 0))
    assert config.compile_ranges_endpoints == (
        [4, 16, 8192] if cc == (9, 0) else [16, 8192]
    )


@pytest.mark.parametrize("mode", ["bias", "fp16", "unrelated", "invariant"])
def test_skip(monkeypatch, mode):
    from vllm import envs

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", mode == "invariant")
    monkeypatch.setattr(
        plans,
        "get_skinny_gemm_plan",
        lambda n, k: plans.SM90_SKINNY_GEMM_PLANS.get((n, k)),
    )
    config = configuration(monkeypatch, [8192])
    shape = (1024, 8192) if mode == "unrelated" else (3584, 18944)
    layer = SimpleNamespace(
        weight=torch.empty(
            *shape,
            dtype=torch.float16 if mode == "fp16" else torch.bfloat16,
            device="meta",
        ),
        bias=1 if mode == "bias" else None,
    )
    maybe_use_skinny_gemm(layer)
    assert not getattr(layer, "use_skinny_gemm", False)
    assert config.compile_ranges_endpoints == [8192]


@pytest.mark.parametrize(
    ("ends", "expected"),
    [
        (None, None),
        ([], []),
        ([3], [3]),
        ([5, 1024], [4, 5, 1024]),
        ([1, 2, 4, 8192], [1, 2, 4, 8192]),
    ],
)
def test_custom_ranges(monkeypatch, ends, expected):
    monkeypatch.setattr(
        plans,
        "get_skinny_gemm_plan",
        lambda n, k: plans.SM90_SKINNY_GEMM_PLANS.get((n, k)),
    )
    original = None if ends is None else list(ends)
    for _ in range(2):
        local = configuration(monkeypatch, ends)
        for shape in plans.SM90_DECODE_MLP_PLANS:
            layer = SimpleNamespace(
                weight=torch.empty(*shape, dtype=torch.bfloat16, device="meta")
            )
            maybe_use_skinny_gemm(layer)
            assert layer.use_skinny_gemm
        assert local.compile_ranges_endpoints == expected
        assert ends == original


def test_standalone(monkeypatch):
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr(
        plans,
        "get_skinny_gemm_plan",
        lambda n, k: plans.SM90_SKINNY_GEMM_PLANS.get((n, k)),
    )
    layer = SimpleNamespace(
        weight=torch.empty(3584, 18944, dtype=torch.bfloat16, device="meta")
    )
    maybe_use_skinny_gemm(layer)
    assert layer.use_skinny_gemm


def test_dynamic_weight_is_not_specialized():
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    shape = ShapeEnv().create_unbacked_symint()
    g = fx.Graph()
    x, w = g.placeholder("x"), g.placeholder("w")
    w.meta["example_value"] = SimpleNamespace(shape=(shape, 18944))
    g.output(
        g.call_function(torch.ops.vllm.cuda_skinny_unquantized_gemm.default, (x, w))
    )
    graph = fx.GraphModule({}, g)
    assert _specialize_skinny_gemm(graph, 5) is graph
