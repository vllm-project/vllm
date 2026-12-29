# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MegaMoEGfx942 `a8w8_ptpc` reads the AITER FP8 experts in place (CDNA3)."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.muse_spark.amd.mega_moe import ptpc_mega_weights

EXPERTS, HIDDEN, INTER = 4, 256, 128


def _param(tensor, shuffled):
    param = torch.nn.Parameter(tensor, requires_grad=False)
    param.is_shuffled = shuffled
    return param


def _layer(
    w13_dtype=torch.float8_e4m3fnuz,
    w2_shape=(EXPERTS, HIDDEN, INTER),
    shuffled=True,
):
    return SimpleNamespace(
        w13_weight=_param(
            torch.zeros(EXPERTS, 2 * INTER, HIDDEN).to(w13_dtype), shuffled
        ),
        w13_weight_scale=torch.nn.Parameter(torch.ones(EXPERTS, 2 * INTER, 1)),
        w2_weight=_param(torch.zeros(w2_shape).to(torch.float8_e4m3fnuz), shuffled),
        w2_weight_scale=torch.nn.Parameter(torch.ones(EXPERTS, HIDDEN, 1)),
    )


def test_ptpc_mega_weights_alias_the_experts():
    layer = _layer()
    w1, s1, w2, s2 = ptpc_mega_weights(layer)
    assert s1.shape == (EXPERTS, 2 * INTER) and s2.shape == (EXPERTS, HIDDEN)
    for view, param in zip(
        (w1, s1, w2, s2),
        (
            layer.w13_weight,
            layer.w13_weight_scale,
            layer.w2_weight,
            layer.w2_weight_scale,
        ),
    ):
        assert view.data_ptr() == param.data_ptr()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"w13_dtype": torch.float8_e4m3fn},
        {"w2_shape": (EXPERTS, HIDDEN, 2 * INTER)},
        {"shuffled": False},
    ],
    ids=["ocp_fp8", "w2_shape", "row_major"],
)
def test_ptpc_mega_weights_refuses_other_layouts(kwargs):
    with pytest.raises(ValueError, match="unexpected PTPC FP8 expert tensors"):
        ptpc_mega_weights(_layer(**kwargs))
