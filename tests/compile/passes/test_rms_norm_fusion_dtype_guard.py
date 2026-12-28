# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""The RMSNorm fusion patterns must not match norms whose input, residual and
weight dtypes differ: the fused kernels require a single dtype."""

import pytest
import torch
import torch._inductor.pattern_matcher as pm
import torch.fx as fx

from vllm.compilation.passes.fusion.rms_quant_fusion import (
    _rms_input_weight_dtype_match,
)


def _norm_match(
    x_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    residual_dtype: torch.dtype | None,
) -> pm.Match:
    """A real inductor `Match` over one RMSNorm node with the given arg dtypes.

    Built the way the pattern matcher builds one: a real `fx.Graph` whose
    `call_function` node targets the vLLM IR op with `meta["val"]` set to the
    propagated tensors, converted to a real `PatternExpr` and matched against
    its own node, so `match.nodes` is populated by the matcher itself.
    """
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty(4, dtype=x_dtype)
    weight = graph.placeholder("weight")
    weight.meta["val"] = torch.empty(4, dtype=weight_dtype)
    if residual_dtype is None:
        node = graph.call_function(torch.ops.vllm_ir.rms_norm.default, args=(x, weight))
    else:
        residual = graph.placeholder("residual")
        residual.meta["val"] = torch.empty(4, dtype=residual_dtype)
        node = graph.call_function(
            torch.ops.vllm_ir.fused_add_rms_norm.default,
            args=(x, residual, weight),
        )
    node.meta["val"] = torch.empty(4, dtype=x_dtype)
    graph.output(node)
    pattern = pm.fx_to_pattern(fx.GraphModule({}, graph))
    match = pattern.match(node)
    assert isinstance(match, pm.Match), f"pattern did not match: {match}"
    return match


@pytest.mark.parametrize(
    ("x_dtype", "residual_dtype", "weight_dtype", "expected"),
    [
        # FP32 residual stream over BF16 input: must not fuse.
        (torch.bfloat16, torch.float32, torch.bfloat16, False),
        # Matching dtypes: fusion allowed.
        (torch.bfloat16, torch.bfloat16, torch.bfloat16, True),
        # FP32 weight gamma (e.g. Gemma `weight.float() + 1`): must not fuse.
        (torch.bfloat16, torch.bfloat16, torch.float32, False),
        # Plain rms_norm without residual, matching dtypes: fusion allowed.
        (torch.bfloat16, None, torch.bfloat16, True),
        # Plain rms_norm with FP32 weight: must not fuse.
        (torch.bfloat16, None, torch.float32, False),
    ],
)
def test_norm_fusion_dtype_guard(
    x_dtype: torch.dtype,
    residual_dtype: torch.dtype | None,
    weight_dtype: torch.dtype,
    expected: bool,
) -> None:
    match = _norm_match(x_dtype, weight_dtype, residual_dtype)
    assert _rms_input_weight_dtype_match(match) is expected
