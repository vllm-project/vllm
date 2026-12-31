# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise each staged WMMA path independently of the measured shape tables."""

import pytest
import torch

from vllm.model_executor.kernels.linear.fractional_q4.amd.dispatch import (
    prepare,
    resolve_arch,
)
from vllm.model_executor.kernels.linear.fractional_q4.amd.rdna3.dispatch import run
from vllm.model_executor.kernels.linear.fractional_q4.amd.rdna3.types import (
    W4A16WmmaConfig,
)
from vllm.model_executor.kernels.linear.fractional_q4.amd.types import Layout


@pytest.mark.parametrize(
    "groups, config",
    [
        (5, W4A16WmmaConfig(waves_n=7, weight_load="bulk")),
        (6, W4A16WmmaConfig(waves_n=4, weight_load="bulk")),
        (5, W4A16WmmaConfig(waves_n=4, stage_k=128, tiles_m=2, weight_load="bulk")),
        (5, W4A16WmmaConfig(waves_n=7, prefetch_depth=3)),
        (5, W4A16WmmaConfig(waves_n=4, stage_k=128, tiles_m=2)),
        (5, W4A16WmmaConfig(waves_n=4, waves_m=2, stage_k=64, tiles_m=2, tiles_n=2)),
    ],
)
def test_staged_wmma(groups, config):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires ROCm")
    arch = resolve_arch(torch.cuda.get_device_properties(0).gcnArchName)
    if arch not in ("gfx1100", "gfx1151"):
        pytest.skip("requires RDNA 3 or 3.5 and FlyDSL")

    # Partial M and N tiles, uneven segments and exactly representable operands.
    m, n, k = config.bm + 1, 160, groups * 256
    gen = torch.Generator().manual_seed(17)
    x = torch.randint(-2, 3, (m, k), generator=gen).bfloat16()
    packed = torch.randint(256, (n, k // 2), dtype=torch.uint8, generator=gen)
    scales = torch.randint(1, 5, (n, groups), generator=gen).half() / 8
    offsets = torch.randint(-10, -3, (n, groups), generator=gen).half()
    weights = prepare(Layout.CENTERED, packed.cuda(), scales.cuda(), offsets.cuda())
    actual = run(config, x.cuda(), weights, None, is_strix=arch == "gfx1151")

    codes = torch.stack((packed % 16, packed // 16), -1).reshape(n, groups, 256)
    w = (codes.float() + offsets[..., None]) * scales[..., None]
    # Compare to FP32 before BF16 rounding. WMMA accumulation can move a
    # midpoint to either adjacent BF16 value, or leave a small residual at zero.
    expected = x.float() @ w.flatten(1).T
    torch.testing.assert_close(actual.cpu().float(), expected, atol=1e-4, rtol=2**-8)
