# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side empty-input guards for DeepEP-v2 globalize metadata dispatch."""

import sys
import types

import pytest
import torch

try:
    import deep_ep  # noqa: F401
except Exception:
    _stub = types.ModuleType("deep_ep")
    for _name in ("ElasticBuffer", "EventOverlap", "EPHandle"):
        setattr(_stub, _name, type(_name, (), {}))
    sys.modules["deep_ep"] = _stub
    _using_stub = True
else:
    _using_stub = False

from vllm.model_executor.layers.fused_moe.prepare_finalize import (  # noqa: E402
    deepep_v2,
)

if _using_stub:
    sys.modules.pop("deep_ep", None)


class _RecordingKernel:
    """Rejects launches with a zero grid or an empty tensor argument."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            assert all(dim > 0 for dim in grid), f"zero-sized grid: {grid}"
            empty = [a for a in args if isinstance(a, torch.Tensor) and a.numel() == 0]
            assert not empty, "empty tensor argument reached kernel launch"
            self.launches.append((grid, args, kwargs))

        return launch


@pytest.fixture
def kernel(monkeypatch):
    recording = _RecordingKernel()
    monkeypatch.setattr(deepep_v2, "_globalize_recv_topk_idx_kernel", recording)
    return recording


@pytest.mark.parametrize("shape", [(0, 8), (4, 0)])
def test_empty_recv_topk_idx_skips_launch(kernel, shape):
    recv_topk_idx = torch.empty(shape, dtype=torch.int64)
    psum = torch.zeros(4, dtype=torch.int32)
    out = deepep_v2._globalize_recv_topk_idx(recv_topk_idx, psum, 0, 32)
    assert out is recv_topk_idx
    assert kernel.launches == []


def test_empty_psum_marks_routes_invalid_without_launch(kernel):
    recv_topk_idx = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
    psum = torch.empty((0,), dtype=torch.int32)
    out = deepep_v2._globalize_recv_topk_idx(recv_topk_idx, psum, 0, 32)
    assert out is recv_topk_idx
    assert torch.equal(recv_topk_idx, torch.full_like(recv_topk_idx, -1))
    assert kernel.launches == []


def test_nonempty_input_launches_kernel(kernel):
    recv_topk_idx = torch.tensor([[0, -1, 2, 3]], dtype=torch.int64)
    psum = torch.tensor([0, 0, 0, 1], dtype=torch.int32)
    out = deepep_v2._globalize_recv_topk_idx(recv_topk_idx, psum, 0, 32)
    assert out is recv_topk_idx
    assert len(kernel.launches) == 1
    grid, args, kwargs = kernel.launches[0]
    assert grid == (1,)
    assert args[0] is recv_topk_idx
    assert args[1] is psum
    assert args[2] == 4
    assert args[3] == 0
    assert args[4] == 32
    assert args[5] == 4
    assert kwargs == {"topk": 4, "BLOCK": 1024}
