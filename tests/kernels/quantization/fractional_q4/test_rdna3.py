# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fractional INT4 projection accuracy on RDNA 3 and 3.5."""

import pytest

from tests.kernels.quantization.fractional_q4.utils import (
    ARCH,
    check_projection,
    projection_inputs,
    requires_rdna3,
)
from vllm.model_executor.kernels.linear.fractional_q4.amd.rdna3.dispatch import run
from vllm.model_executor.kernels.linear.fractional_q4.amd.rdna3.types import (
    DotConfig,
    Iu4Config,
    Iu4LdsConfig,
    Iu8ActivationConfig,
    Iu8KSplitConfig,
    Iu8WeightLdsConfig,
    OnePassW4A16Config,
    PersistentPanelConfig,
    W4A16WmmaConfig,
    WmmaConfig,
)
from vllm.model_executor.kernels.linear.fractional_q4.amd.types import Layout

pytestmark = requires_rdna3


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
        Iu4LdsConfig(bm=64, bn=128, waves_m=2, waves_n=4),
        Iu8KSplitConfig(tiles_m=2, tiles_n=1, waves_m=1, waves_n=4, split_k=4),
        WmmaConfig(tiles_m=2, split=4, waves_n=2),
    ],
)
def test_w4a8_prefill(config):
    x, weights, expected = projection_inputs(131, 5, bits=8, layout=Layout.RDNA)
    actual = run(config, x, weights, None, is_strix=ARCH == "gfx1151")
    check_projection(actual, expected, bits=8)


@pytest.mark.parametrize(
    "config", [DotConfig(rows=4, split=4), PersistentPanelConfig()]
)
def test_w4a8_decode(config):
    x, weights, expected = projection_inputs(3, 5, bits=8, layout=Layout.RDNA)
    actual = run(config, x, weights, None, is_strix=ARCH == "gfx1151")
    check_projection(actual, expected, bits=8)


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
def test_w4a16_staged(groups, config):
    x, weights, expected = projection_inputs(
        config.bm + 1, groups, bits=16, layout=Layout.CENTERED
    )
    actual = run(config, x, weights, None, is_strix=ARCH == "gfx1151")
    check_projection(actual, expected, bits=16)


@pytest.mark.parametrize(
    "config",
    [
        OnePassW4A16Config(waves_m=1, waves_n=1, kw=5, w_hint=0),
        WmmaConfig(tiles_m=1, split=4, waves_n=1, bits=16),
    ],
)
def test_w4a16_decode(config):
    x, weights, expected = projection_inputs(13, 5, bits=16, layout=Layout.CENTERED)
    actual = run(config, x, weights, None, is_strix=ARCH == "gfx1151")
    check_projection(actual, expected, bits=16)
