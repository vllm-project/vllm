# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-shard NVFP4 weight global scales folded into the FP8 block scales.

The same through `LLM`: test_modelopt.py::test_nvfp4_global_scale_per_fused_shard.
"""

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
    fold_nvfp4_shard_global_scales,
)

E4M3 = torch.float8_e4m3fn


@pytest.mark.parametrize("divisor", [True, False])
def test_fold_keeps_per_shard_dequantization(divisor):
    """Within one more E4M3 rounding (relative error <= 2**-4)."""
    torch.manual_seed(0)
    # Kimi-Linear in_proj_qkvgfab at TP=1 (q, k, v, b, f_a)
    sizes = [4096, 4096, 4096, 32, 128]
    global_scales = torch.tensor([5152.0, 5344.0, 4640.0, 1944.0, 2288.0])
    if not divisor:  # ModelOpt / Quark store multipliers (amax / 2688)
        global_scales = 1 / global_scales
    block = (torch.rand(sum(sizes), 8) * 400 + 1).to(E4M3)
    folded = block.clone()
    common = fold_nvfp4_shard_global_scales(
        folded, global_scales, sizes, divisor=divisor
    )

    assert common == (global_scales.min() if divisor else global_scales.max())
    per_row = global_scales.repeat_interleave(torch.tensor(sizes))[:, None]
    if divisor:
        got, expected = folded.float() / common, block.float() / per_row
    else:
        got, expected = folded.float() * common, block.float() * per_row
    torch.testing.assert_close(got, expected, rtol=2**-4, atol=0)


@pytest.mark.parametrize(
    "global_scales, sizes",
    [
        pytest.param([3000.0, 3000.0], [32, 32], id="equal_scales"),
        pytest.param([3000.0, 1500.0], [32, 16], id="unknown_layout"),
    ],
)
def test_block_scales_are_left_alone(global_scales, sizes):
    block = (torch.rand(64, 4) * 400 + 1).to(E4M3)
    folded = block.clone()
    common = fold_nvfp4_shard_global_scales(
        folded, torch.tensor(global_scales), sizes, divisor=True
    )
    assert common.item() == 3000.0
    assert torch.equal(folded.view(torch.uint8), block.view(torch.uint8))
