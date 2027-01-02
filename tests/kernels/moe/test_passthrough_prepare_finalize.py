# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.prepare_finalize.passthrough import (
    PassThroughPrepareAndFinalize,
)


@pytest.mark.parametrize("weight_inputs", [False, True], ids=["output", "input"])
def test_passthrough_prepares_input_weighting_without_mutating_caller(
    weight_inputs: bool,
) -> None:
    inputs = torch.tensor([[2.0, 6.0], [2.0, 6.0]], dtype=torch.bfloat16, device="cpu")
    weights = torch.tensor([[0.5], [1.0]], dtype=torch.float32, device="cpu")
    ids = torch.tensor([[0], [1]], dtype=torch.int32, device="cpu")
    original_inputs, original_weights = inputs.clone(), weights.clone()
    prepared, _, _, _, override = PassThroughPrepareAndFinalize().prepare(
        inputs,
        weights,
        ids,
        2,
        None,
        weight_inputs,
        FusedMoEQuantConfig.make("nvfp4"),
        defer_input_quant=True,
    )
    if weight_inputs:
        expected = torch.tensor(
            [[1.0, 3.0], [2.0, 6.0]], dtype=inputs.dtype, device="cpu"
        )
        torch.testing.assert_close(prepared, expected, atol=0, rtol=0)
        torch.testing.assert_close(override, torch.ones_like(weights), atol=0, rtol=0)
    else:
        torch.testing.assert_close(prepared, original_inputs, atol=0, rtol=0)
        assert override is None
    torch.testing.assert_close(inputs, original_inputs, atol=0, rtol=0)
    torch.testing.assert_close(weights, original_weights, atol=0, rtol=0)
