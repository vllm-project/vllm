# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared experts on the aux stream leave vLLM's current stream as they found
it, also when the shared expert enters a `torch.cuda.stream` context itself
(AITER's split-K GEMM does). A stale current stream would put the fork and the
join of the overlap on the wrong stream."""

import pytest
import torch
import torch.nn as nn

from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts
from vllm.platforms import current_platform
from vllm.utils.torch_utils import aux_stream, current_stream

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Requires CUDA or ROCm"
)


class _EntersStreamContext(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert current_stream() == torch.cuda.current_stream() == aux_stream()
        with torch.cuda.stream(torch.cuda.current_stream()):
            return x * 2


def test_aux_stream_keeps_current_stream():
    shared = SharedExperts(
        _EntersStreamContext(),
        make_dummy_moe_config(),
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: False,
    )
    main_stream = current_stream()
    x = torch.randn(4, 64, device="cuda")

    assert shared.maybe_forward_async(x)
    assert current_stream() == torch.cuda.current_stream() == main_stream
    shared.wait()
    torch.testing.assert_close(shared.output, x * 2)
