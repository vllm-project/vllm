# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""rocm_unquantized_gemm_impl skips the skinny GEMM on RDNA4 by default.

wvSplitK splits K across waves, which suits CDMA at wave size 64. RDNA4 uses
wave size 32, and disabling it measured 5.1x decode on gfx1201. These tests call
the real function and check whether it reaches ops.wvSplitK.
"""

import contextlib
import os
from unittest import mock

import pytest
import torch

from vllm import envs
from vllm.model_executor.layers import utils
from vllm.platforms import rocm


@pytest.fixture(autouse=True)
def _clear_envs_cache():
    """Reset the env cache, which holds resolved values from an earlier read."""
    envs.disable_envs_cache()
    yield
    envs.disable_envs_cache()
    os.environ.pop("VLLM_ROCM_USE_SKINNY_GEMM", None)


def _uses_wvsplitk(is_rdna4, value):
    """True when the real GEMM entry point calls the skinny kernel.

    Shapes are chosen to satisfy the branch: n == 1, k a multiple of 8 and over
    512, m a multiple of 4, fp16 activations, contiguous operands.
    """
    if value is None:
        os.environ.pop("VLLM_ROCM_USE_SKINNY_GEMM", None)
    else:
        os.environ["VLLM_ROCM_USE_SKINNY_GEMM"] = value

    x = torch.zeros(1, 1024, dtype=torch.float16)
    weight = torch.zeros(64, 1024, dtype=torch.float16)
    with (
        mock.patch.object(rocm, "on_rdna4", return_value=is_rdna4),
        mock.patch.object(rocm, "on_gfx1x", return_value=True),
        mock.patch.object(rocm, "on_gfx9", return_value=False),
        mock.patch.object(rocm, "on_gfx11", return_value=False),
        mock.patch.object(utils, "num_compute_units", return_value=64),
        mock.patch.object(
            utils.ops, "wvSplitK", side_effect=lambda w, xv, cu, b: xv @ w.T
        ) as skinny,
    ):
        # A later branch may reject these shapes. What matters is whether the
        # skinny kernel was reached before that.
        with contextlib.suppress(Exception):
            utils.rocm_unquantized_gemm_impl(x, weight)
        return skinny.called


@pytest.mark.parametrize("is_rdna4,want", [(True, False), (False, True)])
def test_unset_default_follows_the_architecture(is_rdna4, want):
    assert _uses_wvsplitk(is_rdna4, None) is want


@pytest.mark.parametrize(
    "is_rdna4,value,want",
    [(True, "1", True), (True, "0", False), (False, "1", True), (False, "0", False)],
)
def test_explicit_setting_always_wins(is_rdna4, value, want):
    assert _uses_wvsplitk(is_rdna4, value) is want
