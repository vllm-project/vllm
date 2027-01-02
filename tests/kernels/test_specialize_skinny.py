# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
import torch.fx as fx

from vllm.compilation.backends import _specialize_skinny_gemm
from vllm.model_executor.kernels.linear.cute_dsl import skinny_gemm_plans as plans
from vllm.model_executor.layers import utils  # noqa: F401


@pytest.mark.parametrize("cc", [(9, 0), (10, 0), (10, 3), (12, 1), (8, 0), None])
@pytest.mark.parametrize("overload", [True, False])
@pytest.mark.parametrize(
    "shape,lower,changed",
    [
        ((3584, 18944), 1, False),
        ((3584, 18944), 4, False),
        ((3584, 18944), 5, True),
        ((37888, 3584), 2, False),
        ((37888, 3584), 5, True),
        ((2048, 6144), 4, False),
        ((2048, 6144), 5, True),
        ((2048, 6144), 8, True),
        ((12288, 2048), 1, False),
        ((12288, 2048), 2, True),
        ((12288, 2048), 5, True),
        ((12288, 2048), 8, True),
        ((2048, 2048), 4, True),
        ((2048, 2048), 5, True),
        ((2048, 2048), 8, True),
        ((4096, 1024), 16, False),
        (None, 64, False),
    ],
)
def test_specialize_skinny(shape, lower, changed, overload, cc, monkeypatch):
    table = plans.SKINNY_GEMM_PLANS_BY_CAPABILITY.get(cc, {})
    monkeypatch.setattr(plans, "get_skinny_gemm_plan", lambda n, k: table.get((n, k)))
    changed = changed and cc == (9, 0)
    graph = fx.Graph()
    x = graph.placeholder("x")
    w = graph.placeholder("w")
    if shape is not None:
        w.meta["example_value"] = torch.empty(*shape, device="meta")
    packet = torch.ops.vllm.cuda_skinny_unquantized_gemm
    target = packet.default if overload else packet
    graph.output(graph.call_function(target, (x, w)))
    original = fx.GraphModule({}, graph)
    specialized = _specialize_skinny_gemm(original, lower)
    specialized.graph.lint()

    def targets(mod):
        return [n.target for n in mod.graph.nodes if n.op == "call_function"]

    assert targets(original) == [target]
    assert (specialized is not original) == changed
    if changed:
        assert targets(specialized) == [torch.nn.functional.linear]
        a = torch.empty(lower, shape[1], device="meta")
        y = specialized(a, w.meta["example_value"])
        assert y.shape == (lower, shape[0])
    assert _specialize_skinny_gemm(original, 1) is original
