# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GLM-5.x indexer's head gate must keep FP32 precision on every path: split-K
on gfx1250 when the hidden size divides into the splits, one FP32 GEMM otherwise."""

import pytest
import torch

from vllm.models.glm5next.common.attention import Glm5NextIndexerWkWeightsLinear
from vllm.platforms import current_platform

HEAD_DIM, HEADS, TOKENS = 128, 32, 7


@pytest.mark.parametrize("hidden", [4096, 4104])
def test_head_gate_matches_fp64(default_vllm_config, dist_init, hidden):
    torch.manual_seed(0)
    with torch.device(current_platform.device_type), torch.inference_mode():
        layer = Glm5NextIndexerWkWeightsLinear(
            hidden,
            [HEAD_DIM, HEADS],
            bias=False,
            disable_tp=True,
            params_dtype=torch.bfloat16,
        )
        layer.weight.copy_(torch.randn_like(layer.weight) / hidden**0.5)
        layer.process_weights_after_loading()
        x = torch.randn(TOKENS, hidden, dtype=torch.bfloat16)
        _, gate = layer(x)

    w = layer.weight.data[HEAD_DIM:].t()
    assert gate.dtype == torch.float32
    torch.testing.assert_close(gate, (x.double() @ w.double()).float())
