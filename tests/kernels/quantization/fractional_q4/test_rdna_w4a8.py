# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the IU4 and IU8 W4A8 kernels independently of the measured shape tables."""

import pytest
import torch

from vllm.model_executor.kernels.linear.fractional_q4.amd.dispatch import (
    prepare,
    resolve_arch,
)
from vllm.model_executor.kernels.linear.fractional_q4.amd.rdna3.dispatch import (
    run as run_rdna3,
)
from vllm.model_executor.kernels.linear.fractional_q4.amd.rdna3.types import (
    Iu4Config,
    Iu8ActivationConfig,
    Iu8WeightLdsConfig,
)
from vllm.model_executor.kernels.linear.fractional_q4.amd.rdna4.dispatch import (
    run as run_rdna4,
)
from vllm.model_executor.kernels.linear.fractional_q4.amd.rdna4.types import (
    DecodeWmmaConfig,
)
from vllm.model_executor.kernels.linear.fractional_q4.amd.types import Layout


@pytest.mark.parametrize(
    "config",
    [
        Iu4Config(tiles_m=2, waves_n=4, lead=1),
        Iu4Config(tiles_m=4, waves_n=4, lead=2),
        Iu4Config(tiles_m=3, waves_n=8, lead=2, packed_metadata=True),
        Iu4Config(tiles_m=4, waves_n=4, lead=2, packed_metadata=True),
        Iu8ActivationConfig(tiles_m=1, waves_n=2),
        Iu8ActivationConfig(tiles_m=2, waves_n=1),
        Iu8ActivationConfig(tiles_m=1, waves_n=8, stage_x=True),
        Iu8ActivationConfig(tiles_m=2, waves_n=8, stage_x=True),
        Iu8ActivationConfig(tiles_m=1, waves_n=4, stage_x=True, weight_load="bulk"),
        Iu8ActivationConfig(
            tiles_m=2,
            waves_n=8,
            stage_x=True,
            weight_load="bulk",
            w_hint=2,
            lds_cap_kb=48,
        ),
        Iu8WeightLdsConfig(bm=64, bn=32, waves_m=2, waves_n=2, k_stage=64, group_n=2),
        Iu8WeightLdsConfig(
            bm=128,
            bn=64,
            waves_m=2,
            waves_n=2,
            k_stage=128,
            group_n=8,
            single_segment=True,
        ),
        DecodeWmmaConfig(waves_n=2),
        DecodeWmmaConfig(waves_n=4, stage_x=True, prefetch_depth=2),
        DecodeWmmaConfig(waves_n=8, stage_x=True, prefetch_depth=3),
    ],
)
def test_w4a8_wmma(config):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires ROCm")
    arch = resolve_arch(torch.cuda.get_device_properties(0).gcnArchName)
    if isinstance(config, DecodeWmmaConfig):
        if arch != "gfx1201":
            pytest.skip("requires RDNA 4 and FlyDSL")
        m, groups = 13, 16 if config.stage_x else 5
    else:
        if arch not in ("gfx1100", "gfx1151"):
            pytest.skip("requires RDNA 3 or 3.5 and FlyDSL")
        m, groups = 131, 5

    # Partial tiles and uneven segments. A peak of 127 makes the INT8 scale one.
    n = 160
    k = groups * 256
    gen = torch.Generator().manual_seed(17)
    x = torch.randint(-127, 128, (m, k), generator=gen).bfloat16()
    x[:, 0] = 127
    packed = torch.randint(256, (n, k // 2), dtype=torch.uint8, generator=gen)
    scales = torch.randint(1, 5, (n, groups), generator=gen).half() / 8
    offsets = torch.randint(-10, -3, (n, groups), generator=gen).half()
    weights = prepare(Layout.RDNA, packed.cuda(), scales.cuda(), offsets.cuda())
    if isinstance(config, DecodeWmmaConfig):
        actual = run_rdna4(config, x.cuda(), weights)
    else:
        actual = run_rdna3(config, x.cuda(), weights, None, is_strix=arch == "gfx1151")

    codes = torch.stack((packed % 16, packed // 16), -1).reshape(n, groups, 256)
    w = (codes.double() + offsets[..., None]) * scales[..., None]
    expected = (x.double() @ w.flatten(1).T).bfloat16()
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
