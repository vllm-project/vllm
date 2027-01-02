# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the AITER norm support predicates and in-place strided writeback.

The AITER norm wrappers flatten >2-D activations with `Tensor.reshape`, which
silently copies when the flattened shape is not expressible with the input's
strides. The support predicates must reject those inputs (and any 1-D/2-D
inputs with non-unit last-dim strides), and the in-place custom op must still
write back into `x` and `residual` when given non-contiguous views.
"""

import sys
import types

import pytest
import torch

from vllm.kernels.aiter_ops import (
    _rocm_aiter_rmsnorm2d_fwd_with_add_inplace_impl,
    flatten_to_2d_is_free,
)


def _qkv_slice_by_head(num_tokens, num_q_heads, num_kv_heads, head_dim):
    """Q viewed per-head from a fused QKV projection, as Qwen3-style QK-norm does."""
    q_size, kv_size = num_q_heads * head_dim, num_kv_heads * head_dim
    qkv = torch.empty(num_tokens, q_size + 2 * kv_size)
    q = qkv.split([q_size, kv_size, kv_size], dim=-1)[0]
    return q.view(*q.shape[:-1], num_q_heads, head_dim)


@pytest.mark.parametrize(
    "x",
    [
        torch.empty(8, 16),
        torch.empty(16),
        # 2-D slice with row stride > hidden_size still has unit-stride rows.
        torch.empty(8, 32)[:, :16],
        torch.empty(8, 2)[:, :1],
        torch.empty(2, 4, 16),
        torch.empty(2, 1, 16),
        # A contiguous tensor stays flattenable after a leading-dim slice.
        torch.empty(8, 4, 16)[2:6],
    ],
)
def test_flattenable(x):
    assert flatten_to_2d_is_free(x)
    flat = x.reshape(-1, x.shape[-1])
    assert flat.data_ptr() == x.data_ptr()
    assert flat.size(-1) <= 1 or flat.stride(-1) == 1


@pytest.mark.parametrize(
    "x",
    [
        _qkv_slice_by_head(8, 32, 8, 128),
        # Non-unit last-dim stride (1-D, 2-D, and 3-D).
        torch.empty(32)[::2],
        torch.empty(8, 32).transpose(-1, -2),
        torch.empty(4, 8, 32).transpose(-1, -2),
        # Leading dims cannot be merged: a slice along the middle dim.
        torch.empty(4, 8, 32)[:, :4],
    ],
)
def test_not_flattenable(x):
    assert not flatten_to_2d_is_free(x)


@pytest.mark.parametrize(
    ("make_views", "expect_contiguous"),
    [
        pytest.param(
            lambda dt: (
                torch.randn(2, 4, 16, dtype=dt),
                torch.randn(2, 4, 16, dtype=dt),
            ),
            (True, True),
            id="contiguous-3d",
        ),
        pytest.param(
            lambda dt: (
                torch.randn(6, 32, dtype=dt)[:, :16],
                torch.randn(6, 32, dtype=dt)[:, :16],
            ),
            (False, False),
            id="strided-2d-row-slice",
        ),
        pytest.param(
            lambda dt: (
                torch.randn(2, 8, 16, dtype=dt)[:, :4, :],
                torch.randn(2, 8, 16, dtype=dt)[:, :4, :],
            ),
            (False, False),
            id="strided-3d-middle-slice",
        ),
        pytest.param(
            lambda dt: (
                torch.randn(5, 48, dtype=dt)
                .split([32, 8, 8], dim=-1)[0]
                .view(5, 2, 16),
                torch.randn(5, 48, dtype=dt)
                .split([32, 8, 8], dim=-1)[0]
                .view(5, 2, 16),
            ),
            (False, False),
            id="strided-qkv-head-view",
        ),
        pytest.param(
            lambda dt: (
                torch.randn(2, 4, 16, dtype=dt),
                torch.randn(2, 8, 16, dtype=dt)[:, :4, :],
            ),
            (True, False),
            id="mixed-contiguous-and-strided-3d",
        ),
    ],
)
def test_inplace_add_rmsnorm_updates_strided_inputs(
    monkeypatch: pytest.MonkeyPatch, make_views, expect_contiguous
):
    fake_aiter = types.SimpleNamespace()

    def ref_add_rmsnorm(inp, residual, weight, epsilon):
        added = (inp.float() + residual.float()).to(residual.dtype)
        rms = torch.rsqrt(added.float().pow(2).mean(dim=-1, keepdim=True) + epsilon)
        normed = (added.float() * rms * weight.float()).to(inp.dtype)
        return normed, added

    def fake_rmsnorm2d_fwd_with_add(
        out, inp, residual, residual_out, weight, epsilon, *, gemma_norm
    ):
        assert out.is_contiguous() and residual_out.is_contiguous()
        assert inp.is_contiguous() and residual.is_contiguous()
        normed, added = ref_add_rmsnorm(inp, residual, weight, epsilon)
        residual_out.copy_(added)
        out.copy_(normed)

    fake_aiter.rmsnorm2d_fwd_with_add = fake_rmsnorm2d_fwd_with_add
    monkeypatch.setitem(sys.modules, "aiter", fake_aiter)

    torch.manual_seed(0)
    dtype = torch.bfloat16
    x, residual = make_views(dtype)
    assert (x.is_contiguous(), residual.is_contiguous()) == expect_contiguous

    weight = torch.linspace(0.5, 1.5, x.shape[-1], dtype=dtype)
    eps = 1e-5
    expected_out, expected_res = ref_add_rmsnorm(
        x.contiguous(), residual.contiguous(), weight, eps
    )

    x_ptr = x.data_ptr()
    res_ptr = residual.data_ptr()
    _rocm_aiter_rmsnorm2d_fwd_with_add_inplace_impl(x, residual, weight, eps)

    assert x.data_ptr() == x_ptr
    assert residual.data_ptr() == res_ptr
    torch.testing.assert_close(residual, expected_res, rtol=0.0, atol=0.0)
    torch.testing.assert_close(x, expected_out, rtol=0.0, atol=0.0)
