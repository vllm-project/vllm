# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fractional INT4 projection accuracy on RDNA 4."""

import pytest

from tests.kernels.quantization.fractional_q4.utils import (
    check_projection,
    projection_inputs,
    requires_rdna4,
)
from vllm.model_executor.kernels.linear.fractional_q4.amd.rdna4.dispatch import run
from vllm.model_executor.kernels.linear.fractional_q4.amd.rdna4.types import (
    DecodeDotConfig,
    DecodeWmmaConfig,
    StagedConfig,
    StreamConfig,
    W4A16Config,
    WeightLdsConfig,
)
from vllm.model_executor.kernels.linear.fractional_q4.amd.types import Layout

pytestmark = requires_rdna4


@pytest.mark.parametrize(
    "m, groups, config",
    [
        (2, 16, DecodeDotConfig(rows=2)),
        (13, 5, DecodeWmmaConfig(waves_n=2)),
        (13, 16, DecodeWmmaConfig(waves_n=4, stage_x=True, prefetch_depth=2)),
        (13, 16, DecodeWmmaConfig(waves_n=8, stage_x=True, prefetch_depth=3)),
        (13, 16, StreamConfig(rows=16, tiles=2, waves=2, hint=1)),
        (65, 5, StagedConfig(tiles=4)),
        (129, 5, WeightLdsConfig(bm=128, bn=128, waves_m=8, waves_n=2)),
        (
            96,
            16,
            WeightLdsConfig(
                bm=96, bn=144, waves_m=6, waves_n=3, k_stage=128, mode="iu4", group_n=4
            ),
        ),
    ],
)
def test_w4a8(m, groups, config):
    x, weights, expected = projection_inputs(m, groups, bits=8, layout=Layout.RDNA)
    check_projection(run(config, x, weights), expected, bits=8)


def test_w4a16():
    x, weights, expected = projection_inputs(17, 5, bits=16, layout=Layout.RDNA)
    check_projection(run(W4A16Config(), x, weights), expected, bits=16)
