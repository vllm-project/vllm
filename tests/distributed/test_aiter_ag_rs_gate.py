# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""When the ROCm AITER custom all-gather / reduce-scatter may run on the DP group:
equal token counts on every rank, inside the capture of a FULL CUDA graph for a
uniform batch. CPU only: the communicator and forward context are stand-ins."""

from types import SimpleNamespace

import pytest

import vllm.forward_context as forward_context
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator


def _comm(enabled: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        use_aiter_ag_rs=enabled,
        aiter_ar_comm=SimpleNamespace(disabled=False),
        unique_name="dp:0",
    )


@pytest.mark.parametrize(
    ("mode", "uniform", "sizes", "expected"),
    [
        (CUDAGraphMode.FULL, True, None, True),
        (CUDAGraphMode.FULL, False, None, False),  # mixed-batch FULL graph
        (CUDAGraphMode.FULL, True, [3, 4], False),  # unequal per-rank sizes
        (CUDAGraphMode.PIECEWISE, True, None, False),
        (CUDAGraphMode.NONE, True, None, False),  # eager / warmup
    ],
)
def test_gate(monkeypatch, mode, uniform, sizes, expected):
    monkeypatch.setattr(
        forward_context,
        "get_forward_context",
        lambda: SimpleNamespace(cudagraph_runtime_mode=mode),
    )
    with forward_context.full_cudagraph_capture(uniform=uniform):
        assert CudaCommunicator._can_use_aiter_ag_rs(_comm(), sizes) is expected
    assert not forward_context.capturing_uniform_full_cudagraph()


def test_gate_off_without_aiter(monkeypatch):
    monkeypatch.setattr(
        forward_context,
        "get_forward_context",
        lambda: SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL),
    )
    with forward_context.full_cudagraph_capture(uniform=True):
        assert (
            CudaCommunicator._can_use_aiter_ag_rs(_comm(enabled=False), None) is False
        )
