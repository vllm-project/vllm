# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch guards for chunk_local_cumsum_vector with zero-element inputs."""

import pytest
import torch

import vllm.third_party.flash_linear_attention.ops.cumsum as cumsum
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.cumsum import (
    chunk_local_cumsum_vector,
)

_TENSOR_ARGS = ("s", "o", "cu_seqlens", "chunk_indices")


class _LaunchGuard:
    """Reject non-empty launches that would read a zero-element tensor."""

    def __init__(self):
        self.grids = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            if callable(grid):
                meta = dict(kwargs)
                meta.setdefault("BS", 32)
                resolved = grid(meta)
            else:
                resolved = grid
            resolved = tuple(int(dim) for dim in resolved)
            self.grids.append(resolved)
            # Triton does not run the kernel when any grid dimension is zero.
            if any(dim == 0 for dim in resolved):
                return
            for index, name in enumerate(_TENSOR_ARGS):
                value = args[index] if index < len(args) else kwargs.get(name)
                if isinstance(value, torch.Tensor):
                    assert value.numel() > 0, (
                        f"launched with empty {name} on grid {resolved}"
                    )

        return launch


def _inputs(device="cpu"):
    g = torch.randn(1, 64, 2, 8, device=device)
    cu_seqlens = torch.tensor([0, 64], dtype=torch.int32, device=device)
    chunk_indices = torch.tensor([[0, 0]], dtype=torch.int32, device=device)
    return g, cu_seqlens, chunk_indices


def _empty_cases(device="cpu"):
    g, cu_seqlens, chunk_indices = _inputs(device)
    return [
        ("empty_batch", dict(g=g[:0])),
        ("empty_time", dict(g=g[:, :0])),
        ("empty_heads", dict(g=g[:, :, :0])),
        ("empty_width", dict(g=g[..., :0])),
        (
            "empty_chunk_indices",
            dict(g=g, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices[:0]),
        ),
        (
            "empty_time_with_schedule",
            dict(
                g=g[:, :0],
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            ),
        ),
        (
            "empty_cu_seqlens_with_schedule",
            dict(
                g=g,
                cu_seqlens=cu_seqlens[:0],
                chunk_indices=chunk_indices,
            ),
        ),
        ("empty_cu_seqlens", dict(g=g, cu_seqlens=cu_seqlens[:0])),
    ]


def test_chunk_local_cumsum_vector_empty_inputs_return_early(monkeypatch):
    guard = _LaunchGuard()
    monkeypatch.setattr(cumsum, "chunk_local_cumsum_vector_kernel", guard)
    for name, kwargs in _empty_cases():
        out = chunk_local_cumsum_vector(chunk_size=64, **kwargs)
        assert out.shape == kwargs["g"].shape, name
        assert out.dtype == torch.float32, name
    assert guard.grids == []


def test_chunk_local_cumsum_vector_valid_inputs_launch(monkeypatch):
    g, cu_seqlens, chunk_indices = _inputs()
    guard = _LaunchGuard()
    monkeypatch.setattr(cumsum, "chunk_local_cumsum_vector_kernel", guard)
    dense = chunk_local_cumsum_vector(g, 64)
    packed = chunk_local_cumsum_vector(
        g, 64, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
    )
    assert dense.shape == packed.shape == g.shape
    assert guard.grids == [(1, 1, 2), (1, 1, 2)]


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="needs a GPU",
)
@torch.inference_mode()
def test_chunk_local_cumsum_vector_empty_inputs_on_device():
    device = current_platform.device_type
    for name, kwargs in _empty_cases(device):
        out = chunk_local_cumsum_vector(chunk_size=64, **kwargs)
        assert out.shape == kwargs["g"].shape, name
        assert torch.count_nonzero(out) == 0, name
    # Make sure a zero-grid or empty-argument launch did not poison the stream.
    torch.randn((4, 4), device=device)
    torch.accelerator.synchronize()
