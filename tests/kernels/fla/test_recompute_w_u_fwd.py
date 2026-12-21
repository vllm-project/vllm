# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch guards for recompute_w_u_fwd with zero-element inputs."""

import pytest
import torch

import vllm.third_party.flash_linear_attention.ops.wy_fast as wy_fast
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.wy_fast import recompute_w_u_fwd

_TENSOR_ARGS = ("k", "v", "beta", "g", "A", "cu_seqlens", "chunk_indices", "w", "u")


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
    v = torch.randn(1, 64, 2, 64, device=device)
    beta = torch.rand(1, 64, 2, device=device)
    g = torch.randn(1, 64, 2, device=device)
    A = torch.randn(1, 64, 2, 64, device=device)
    cu_seqlens = torch.tensor([0, 64], dtype=torch.int32, device=device)
    chunk_indices = torch.tensor([[0, 0]], dtype=torch.int32, device=device)
    return k, v, beta, g, A, cu_seqlens, chunk_indices


def _empty_cases(device="cpu"):
    k, v, beta, g, A, cu_seqlens, chunk_indices = _inputs(device)
    base = dict(k=k, v=v, beta=beta, g_cumsum=g, A=A, cu_seqlens=None)
    cases = [
        ("empty_k_b", {**base, "k": k[:0]}),
        ("empty_k_t", {**base, "k": k[:, :0]}),
        ("empty_k_d", {**base, "k": k[..., :0]}),
        ("empty_v_b", {**base, "v": v[:0]}),
        ("empty_v_t", {**base, "v": v[:, :0]}),
        ("empty_v_d", {**base, "v": v[..., :0]}),
        ("empty_beta_t", {**base, "beta": beta[:, :0]}),
        ("empty_beta_h", {**base, "beta": beta[..., :0]}),
        ("empty_g_t", {**base, "g_cumsum": g[:, :0]}),
        ("empty_g_h", {**base, "g_cumsum": g[..., :0]}),
        ("empty_a_t", {**base, "A": A[:, :0]}),
        ("empty_a_bt", {**base, "A": A[..., :0]}),
        (
            "empty_cu_seqlens",
            {**base, "cu_seqlens": cu_seqlens[:0], "chunk_indices": chunk_indices},
        ),
        ("empty_cu_seqlens_derived", {**base, "cu_seqlens": cu_seqlens[:0]}),
        (
            "empty_chunk_indices",
            {**base, "cu_seqlens": cu_seqlens, "chunk_indices": chunk_indices[:0]},
        ),
    ]
    return cases


def _expected_shapes(kwargs):
    k, v, A = kwargs["k"], kwargs["v"], kwargs["A"]
    B, T, _, K = k.shape
    H = v.shape[-2]
    return (B, T, H, K), tuple(v.shape)


def test_recompute_w_u_fwd_empty_inputs_return_early(monkeypatch):
    guard = _LaunchGuard()
    monkeypatch.setattr(wy_fast, "recompute_w_u_fwd_kernel", guard)
    monkeypatch.setattr(wy_fast, "use_cdna3_launchers", False)
    for name, kwargs in _empty_cases():
        w, u = recompute_w_u_fwd(**kwargs)
        w_shape, u_shape = _expected_shapes(kwargs)
        assert w.shape == w_shape, name
        assert u.shape == u_shape, name
        assert w.dtype == kwargs["k"].dtype, name
        assert u.dtype == kwargs["v"].dtype, name
        assert torch.count_nonzero(w) == 0, name
        assert torch.count_nonzero(u) == 0, name
    assert guard.grids == []


def test_recompute_w_u_fwd_zero_chunks_returns_early(monkeypatch):
    k, v, beta, g, A, cu_seqlens, _ = _inputs()
    guard = _LaunchGuard()
    monkeypatch.setattr(wy_fast, "recompute_w_u_fwd_kernel", guard)
    monkeypatch.setattr(wy_fast, "use_cdna3_launchers", False)
    monkeypatch.setattr(
        wy_fast,
        "prepare_chunk_indices",
        lambda cu_seqlens, chunk_size: torch.empty((0, 2), dtype=torch.int32),
    )
    w, u = recompute_w_u_fwd(
        k, v=v, beta=beta, g_cumsum=g, A=A, cu_seqlens=cu_seqlens
    )
    assert w.shape == (1, 64, 2, 64)
    assert u.shape == (1, 64, 2, 64)
    assert guard.grids == []


def test_recompute_w_u_fwd_valid_inputs_launch(monkeypatch):
    k, v, beta, g, A, cu_seqlens, chunk_indices = _inputs()
    guard = _LaunchGuard()
    monkeypatch.setattr(wy_fast, "recompute_w_u_fwd_kernel", guard)
    monkeypatch.setattr(wy_fast, "use_cdna3_launchers", False)
    dense = recompute_w_u_fwd(k, v=v, beta=beta, g_cumsum=g, A=A, cu_seqlens=None)
    packed = recompute_w_u_fwd(
        k,
        v=v,
        beta=beta,
        g_cumsum=g,
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    assert dense[0].shape == packed[0].shape == (1, 64, 2, 64)
    assert dense[1].shape == packed[1].shape == (1, 64, 2, 64)
    assert guard.grids == [(1, 2), (1, 2)]


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="needs a GPU",
)
@torch.inference_mode()
def test_recompute_w_u_fwd_empty_inputs_on_device():
    device = current_platform.device_type
    for name, kwargs in _empty_cases(device):
        w, u = recompute_w_u_fwd(**kwargs)
        w_shape, u_shape = _expected_shapes(kwargs)
        assert w.shape == w_shape, name
        assert u.shape == u_shape, name
        assert torch.count_nonzero(w) == 0, name
        assert torch.count_nonzero(u) == 0, name
    # Make sure a zero-grid or empty-argument launch did not poison the stream.
    torch.randn((4, 4), device=device)
    torch.accelerator.synchronize()
