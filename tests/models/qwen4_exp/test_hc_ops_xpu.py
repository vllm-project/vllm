# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the XPU Qwen4Exp hyper-connection kernels.

The XPU ops share their signatures and references with the AMD ones, so the
AMD test bodies run here against the XPU ops on an XPU device.
"""

import pytest
import torch

from tests.models.qwen4_exp import test_hc_ops_amd as hc_tests
from tests.models.qwen4_exp.test_hc_ops_amd import shape  # noqa: F401 (fixture)
from vllm.models.qwen4_exp.xpu.ops import hc as xpu_hc
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu() or not HAS_TRITON,
    reason="XPU HC kernels require XPU and Triton",
)

_OPS = (
    "grouped_gemma_rmsnorm",
    "hc_combine",
    "hc_combine_norm",
    "hc_gate_mix",
    "hc_silu",
)


@pytest.fixture(autouse=True)
def _xpu_hc_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _OPS:
        monkeypatch.setattr(hc_tests, name, getattr(xpu_hc, name))
    monkeypatch.setattr(
        hc_tests,
        "_randn",
        lambda *size: torch.randn(*size, dtype=torch.bfloat16, device="xpu"),
    )


test_grouped_gemma_rmsnorm = hc_tests.test_grouped_gemma_rmsnorm
test_hc_silu = hc_tests.test_hc_silu
test_hc_gate_mix = hc_tests.test_hc_gate_mix
test_hc_combine = hc_tests.test_hc_combine
test_hc_combine_norm = hc_tests.test_hc_combine_norm
