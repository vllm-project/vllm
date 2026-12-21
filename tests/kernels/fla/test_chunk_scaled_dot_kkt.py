# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch guards for chunk_scaled_dot_kkt_fwd with zero-element inputs."""

import pytest
import torch

import vllm.third_party.flash_linear_attention.ops.chunk_scaled_dot_kkt as kkt
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.chunk_scaled_dot_kkt import (
    chunk_scaled_dot_kkt_fwd,
)

_TENSOR_ARGS = ("k", "g", "beta", "cu_seqlens", "chunk_indices")


class _LaunchGuard:
    """Reject kernel launches that would read a zero-element tensor or grid."""

    def __init__(self):
        self.grids = []

    def __getitem__(self, grid):
        def launch(**kwargs):
            self.grids.append(grid)
            assert all(int(dim) > 0 for dim in grid), f"zero-sized grid: {grid}"
            for name in _TENSOR_ARGS:
                value = kwargs.get(name)
                if isinstance(value, torch.Tensor):
                    assert value.numel() > 0, f"launched with empty {name}"

        return launch


def _inputs(device="cpu"):
    k = torch.randn(1, 64, 2, 64, device=device)
    g = torch.randn(1, 64, 2, device=device)
    beta = torch.rand(1, 64, 2, device=device)
    cu_seqlens = torch.tensor([0, 64], dtype=torch.int32, device=device)
    chunk_indices = torch.tensor([[0, 0]], dtype=torch.int32, device=device)
    return k, g, beta, cu_seqlens, chunk_indices


def _empty_cases(device="cpu"):
    k, g, beta, cu_seqlens, chunk_indices = _inputs(device)
    return [
        ("empty_g", dict(k=k, g=g[:, :0], beta=beta), (1, 64, 2, 64)),
        ("empty_beta", dict(k=k, g=g, beta=beta[:, :0]), (1, 64, 2, 64)),
        ("empty_k_t", dict(k=k[:, :0], g=g, beta=beta), (1, 0, 2, 64)),
        ("empty_k_b", dict(k=k[:0], g=g, beta=beta), (0, 64, 2, 64)),
        ("empty_k_d", dict(k=k[..., :0], g=g, beta=beta), (1, 64, 2, 64)),
        (
            "empty_g_varlen",
            dict(
                k=k,
                g=g[:, :0],
                beta=beta,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            ),
            (1, 64, 2, 64),
        ),
        (
            "empty_cu_seqlens",
            dict(
                k=k,
                g=g,
                beta=beta,
                cu_seqlens=cu_seqlens[:0],
                chunk_indices=chunk_indices,
            ),
            (1, 64, 2, 64),
        ),
        (
            "empty_cu_seqlens_derived",
            dict(k=k, g=g, beta=beta, cu_seqlens=cu_seqlens[:0]),
            (1, 64, 2, 64),
        ),
        (
            "empty_chunk_indices",
            dict(
                k=k,
                g=g,
                beta=beta,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices[:0],
            ),
            (1, 64, 2, 64),
        ),
    ]


def test_chunk_scaled_dot_kkt_empty_inputs_return_early(monkeypatch):
    guard = _LaunchGuard()
    monkeypatch.setattr(kkt, "chunk_scaled_dot_kkt_fwd_kernel", guard)
    for name, kwargs, shape in _empty_cases():
        out = chunk_scaled_dot_kkt_fwd(**kwargs)
        assert out.shape == shape, name
        assert out.dtype == torch.float32, name
    assert guard.grids == []
    k, g, beta, _, _ = _inputs()
    out = chunk_scaled_dot_kkt_fwd(k[..., :0], g=g, beta=beta)
    assert torch.count_nonzero(out) == 0


def test_chunk_scaled_dot_kkt_zero_chunks_returns_early(monkeypatch):
    k, g, beta, cu_seqlens, _ = _inputs()
    guard = _LaunchGuard()
    monkeypatch.setattr(kkt, "chunk_scaled_dot_kkt_fwd_kernel", guard)
    monkeypatch.setattr(
        kkt,
        "prepare_chunk_indices",
        lambda cu_seqlens, chunk_size: torch.empty((0, 2), dtype=torch.int32),
    )
    out = chunk_scaled_dot_kkt_fwd(k, g=g, beta=beta, cu_seqlens=cu_seqlens)
    assert out.shape == (1, 64, 2, 64)
    assert guard.grids == []


def test_chunk_scaled_dot_kkt_valid_inputs_launch(monkeypatch):
    k, g, beta, cu_seqlens, chunk_indices = _inputs()
    guard = _LaunchGuard()
    monkeypatch.setattr(kkt, "chunk_scaled_dot_kkt_fwd_kernel", guard)
    dense = chunk_scaled_dot_kkt_fwd(k, g=g, beta=beta)
    packed = chunk_scaled_dot_kkt_fwd(
        k, g=g, beta=beta, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
    )
    assert dense.shape == packed.shape == (1, 64, 2, 64)
    assert guard.grids == [(1, 2), (1, 2)]


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="needs a GPU",
)
@torch.inference_mode()
def test_chunk_scaled_dot_kkt_empty_inputs_on_device():
    device = current_platform.device_type
    for name, kwargs, shape in _empty_cases(device):
        out = chunk_scaled_dot_kkt_fwd(**kwargs)
        assert out.shape == shape, name
        assert out.dtype == torch.float32, name
    k, g, beta, _, _ = _inputs(device)
    out = chunk_scaled_dot_kkt_fwd(k[..., :0], g=g, beta=beta)
    assert torch.count_nonzero(out) == 0
    # Make sure a zero-grid or empty-argument launch did not poison the stream.
    torch.randn((4, 4), device=device)
    torch.accelerator.synchronize()
