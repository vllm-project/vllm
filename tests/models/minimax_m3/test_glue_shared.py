# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MiniMax-M3.1 decode glue's fused shared expert against the installed AITER.

AITER's A16W4 stage wrappers drop keyword arguments they do not know, so the
glue has to use their argument names both to detect the dense shared expert and
to pass its weights: a name they lack turns the fusion off, or loses the shared
expert, without an error.
"""

import inspect
from types import SimpleNamespace

import pytest
import torch

fm = pytest.importorskip("aiter.fused_moe")

from vllm.models.minimax_m3.amd.glue import shared  # noqa: E402

HIDDEN, INTER = 6144, 768  # MiniMax-M3.1 at TP4


@pytest.fixture
def stage_params():
    p1 = inspect.signature(fm._flydsl_stage1_wrapper).parameters
    p2 = inspect.signature(fm._flydsl_stage2_wrapper).parameters
    if not any("shared_w1" in name for name in p1):
        pytest.skip("AITER without the A16W4 dense shared expert")
    return p1, p2


def _linear(rows: int, cols: int) -> SimpleNamespace:
    gen = torch.Generator().manual_seed(rows)
    return SimpleNamespace(
        weight=torch.randint(0, 256, (rows, cols), generator=gen, dtype=torch.uint8),
        weight_scale=torch.full((rows, cols // 32), 127, dtype=torch.uint8),
    )


def test_installed_aiter_shared_expert_is_detected(stage_params):
    shared.aiter_fused_shared_format.cache_clear()
    assert shared.aiter_fused_shared_format() == "mxfp8"


def test_fused_weights_use_the_stage_wrappers_arguments(stage_params):
    p1, p2 = stage_params
    mlp = SimpleNamespace(
        gate_up_proj=_linear(2 * INTER, HIDDEN), down_proj=_linear(HIDDEN, INTER)
    )

    sw = shared.build_shared_weights(mlp, True, False, None, fused="mxfp8")

    assert sw.fused1 is not None and sw.fused2 is not None
    assert sw.fused1.keys() <= p1.keys()
    assert sw.fused2.keys() <= p2.keys()
    w1, w1_scale = (sw.fused1[name] for name in shared.FUSED_STAGE1_ARGS)
    w2, w2_scale = (sw.fused2[name] for name in shared.FUSED_STAGE2_ARGS)
    assert w1.dtype == w2.dtype == torch.float8_e4m3fn
    assert w1.shape == (2 * INTER, HIDDEN) and w2.shape == (HIDDEN, INTER)
    assert w1_scale.shape[1] == HIDDEN // 32 and w2_scale.shape[1] == INTER // 32
    # the separate GEMMs' copies are not built as well
    assert sw.gu is None and sw.dn is None
