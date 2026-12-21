# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU dispatch-contract tests for non-contiguous GDN-path FLA operands.

The vendored flash-linear-attention kernels address operands with raw flat
offsets (``row * D``, ``bos * H + i_h``, ``V * K`` ...). A strided input view
or a strided ``cu_seqlens`` therefore reaches the device as wrong addresses
unless the host wrapper materializes it first. These tests run the real
wrappers against a recording fake launcher on CPU: they assert every tensor
operand that reaches the launcher is contiguous, without requiring a GPU.
"""

import pytest
import torch

from vllm.third_party.flash_linear_attention.ops import (
    chunk_delta_h,
    chunk_o,
    chunk_scaled_dot_kkt,
    cumsum,
    fused_norm_gate,
    fused_recurrent,
    kda,
    l2norm,
    solve_tril,
    wy_fast,
)


class _Recorder:
    """Drop-in replacement for a ``kernel[grid](**kwargs)`` Triton launcher."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


def _strided(t: torch.Tensor) -> torch.Tensor:
    """Return a same-values view whose last dim has stride 2."""
    big = torch.zeros(*t.shape[:-1], t.shape[-1] * 2, dtype=t.dtype)
    view = big[..., ::2]
    assert not view.is_contiguous()
    return view


def _tensor_leaves(call):
    grid, args, kwargs = call
    out = []
    for i, arg in enumerate(args):
        if isinstance(arg, torch.Tensor):
            out.append((f"arg{i}", arg))
    for name, value in kwargs.items():
        if isinstance(value, torch.Tensor):
            out.append((name, value))
    return out


def _assert_all_contiguous(recorder: _Recorder):
    assert len(recorder.calls) == 1, f"expected one launch, got {len(recorder.calls)}"
    bad = [
        (name, tuple(t.shape), tuple(t.stride()))
        for name, t in _tensor_leaves(recorder.calls[0])
        if t.numel() > 0 and not t.is_contiguous()
    ]
    assert not bad, f"non-contiguous operands reached the launcher: {bad}"


# --- l2norm ---------------------------------------------------------------

def test_l2norm_fwd_materializes_strided_input_and_matches_reference(monkeypatch):
    captured = {}

    def fake_block(x, y, eps, block_dim):
        captured["x_contiguous"] = x.is_contiguous()
        captured["x"] = x.clone()
        ref = x.float() / torch.sqrt((x.float() ** 2).sum(-1, keepdim=True) + eps)
        y.copy_(ref.to(y.dtype))

    monkeypatch.setattr(l2norm, "l2norm_fwd_block", fake_block)
    x = torch.randn(8, 128)
    xs = _strided(x)
    out = l2norm.l2norm_fwd(xs, eps=1e-6)
    assert captured["x_contiguous"]
    ref = xs.float() / torch.sqrt((xs.float() ** 2).sum(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(out, ref.to(out.dtype))


# --- wrappers whose kernels flat-address inputs and cu_seqlens -----------

def test_chunk_fwd_o_materializes_strided_operands_and_cu_seqlens(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(chunk_o, "chunk_fwd_kernel_o", rec)
    monkeypatch.setattr(chunk_o, "use_cdna3_launchers", False)
    q = _strided(torch.randn(1, 64, 2, 16))
    k = _strided(torch.randn(1, 64, 2, 16))
    v = _strided(torch.randn(1, 64, 2, 16))
    h = _strided(torch.randn(1, 2, 2, 16, 16))
    g = _strided(torch.rand(1, 64, 2))
    cu = torch.tensor([0, 0, 32, 32, 64, 64], dtype=torch.int32)[::2]
    ci = torch.tensor([[0, 0], [1, 0]], dtype=torch.int32)
    chunk_o.chunk_fwd_o(q, k, v, h, g, scale=0.5, cu_seqlens=cu,
                        chunk_indices=ci, chunk_size=64)
    _assert_all_contiguous(rec)


def test_chunk_fwd_o_rejects_strided_core_attn_out(monkeypatch):
    monkeypatch.setattr(chunk_o, "chunk_fwd_kernel_o", _Recorder())
    monkeypatch.setattr(chunk_o, "use_cdna3_launchers", False)
    q = torch.randn(1, 64, 2, 16)
    k = torch.randn(1, 64, 2, 16)
    v = torch.randn(1, 64, 2, 16)
    h = torch.randn(1, 1, 2, 16, 16)
    core = _strided(torch.zeros(1, 64, 2, 16))
    with pytest.raises(ValueError, match="core_attn_out must be contiguous"):
        chunk_o.chunk_fwd_o(q, k, v, h, core_attn_out=core, chunk_size=64)


def test_recompute_w_u_fwd_materializes_strided_operands_and_cu_seqlens(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(wy_fast, "recompute_w_u_fwd_kernel", rec)
    monkeypatch.setattr(wy_fast, "use_cdna3_launchers", False)
    k = _strided(torch.randn(1, 64, 2, 16))
    v = _strided(torch.randn(1, 64, 2, 16))
    beta = _strided(torch.rand(1, 64, 2))
    g = _strided(torch.rand(1, 64, 2))
    a = _strided(torch.randn(1, 64, 2, 64))
    cu = torch.tensor([0, 0, 32, 32, 64, 64], dtype=torch.int32)[::2]
    ci = torch.tensor([[0, 0], [1, 0]], dtype=torch.int32)
    wy_fast.recompute_w_u_fwd(k, v, beta, g, a, cu_seqlens=cu,
                              chunk_indices=ci)
    _assert_all_contiguous(rec)


def test_chunk_scaled_dot_kkt_fwd_materializes_strided_operands_and_cu_seqlens(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(chunk_scaled_dot_kkt, "chunk_scaled_dot_kkt_fwd_kernel", rec)
    k = _strided(torch.randn(1, 64, 2, 16))
    g = _strided(torch.rand(1, 64, 2))
    beta = _strided(torch.rand(1, 64, 2))
    cu = torch.tensor([0, 0, 32, 32, 64, 64], dtype=torch.int32)[::2]
    ci = torch.tensor([[0, 0], [1, 0]], dtype=torch.int32)
    chunk_scaled_dot_kkt.chunk_scaled_dot_kkt_fwd(
        k, g=g, beta=beta, cu_seqlens=cu, chunk_indices=ci, chunk_size=64
    )
    _assert_all_contiguous(rec)


def test_chunk_local_cumsum_materializes_strided_operands_and_cu_seqlens(monkeypatch):
    cu = torch.tensor([0, 0, 32, 32, 64, 64], dtype=torch.int32)[::2]
    ci = torch.tensor([[0, 0], [1, 0]], dtype=torch.int32)

    rec_s = _Recorder()
    monkeypatch.setattr(cumsum, "chunk_local_cumsum_scalar_kernel", rec_s)
    g3 = _strided(torch.randn(1, 64, 2))
    cumsum.chunk_local_cumsum_scalar(
        g3, chunk_size=64, cu_seqlens=cu, chunk_indices=ci
    )
    _assert_all_contiguous(rec_s)

    rec_v = _Recorder()
    monkeypatch.setattr(cumsum, "chunk_local_cumsum_vector_kernel", rec_v)
    g4 = _strided(torch.randn(1, 64, 2, 16))
    cumsum.chunk_local_cumsum_vector(
        g4, chunk_size=64, cu_seqlens=cu, chunk_indices=ci
    )
    _assert_all_contiguous(rec_v)


def test_chunk_gated_delta_rule_fwd_h_materializes_state_and_cu_seqlens(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(
        chunk_delta_h, "chunk_gated_delta_rule_fwd_kernel_h_blockdim64", rec
    )
    monkeypatch.setattr(chunk_delta_h, "use_cdna3_launchers", False)
    k = _strided(torch.randn(1, 64, 2, 16))
    w = _strided(torch.randn(1, 64, 2, 16))
    u = _strided(torch.randn(1, 64, 2, 16))
    g = _strided(torch.rand(1, 64, 2))
    h0 = _strided(torch.randn(1, 2, 16, 16))
    cu = torch.tensor([0, 0, 32, 32, 64, 64], dtype=torch.int32)[::2]
    ci = torch.tensor([[0, 0], [1, 0]], dtype=torch.int32)
    chunk_delta_h.chunk_gated_delta_rule_fwd_h(
        k, w, u, g=g, initial_state=h0, cu_seqlens=cu, chunk_indices=ci,
        chunk_size=64,
    )
    _assert_all_contiguous(rec)


def test_solve_tril_materializes_strided_operands_and_cu_seqlens(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(solve_tril, "solve_tril_16x16_kernel", rec)
    a = _strided(torch.randn(1, 64, 2, 16))
    cu = torch.tensor([0, 0, 32, 32, 64, 64], dtype=torch.int32)[::2]
    ci = torch.tensor([[0, 0], [1, 0]], dtype=torch.int32)
    solve_tril.solve_tril(a, cu_seqlens=cu, chunk_indices=ci)
    _assert_all_contiguous(rec)


def test_fused_recurrent_materializes_strided_operands_and_cu_seqlens(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(
        fused_recurrent, "fused_recurrent_gated_delta_rule_fwd_kernel", rec
    )
    q = _strided(torch.randn(1, 64, 2, 16))
    k = _strided(torch.randn(1, 64, 2, 16))
    v = _strided(torch.randn(1, 64, 2, 16))
    g = _strided(torch.rand(1, 64, 2))
    beta = _strided(torch.rand(1, 64, 2))
    h0 = torch.randn(1, 2, 16, 16)
    cu = torch.tensor([0, 0, 32, 32, 64, 64], dtype=torch.int32)[::2]
    fused_recurrent.fused_recurrent_gated_delta_rule(
        q, k, v, g, beta, scale=0.5, initial_state=h0, cu_seqlens=cu
    )
    _assert_all_contiguous(rec)


# --- gated RMSNorm weight/bias flat loads --------------------------------

@pytest.mark.parametrize("module", [fused_norm_gate, kda])
def test_rms_norm_gated_materializes_strided_weight_and_bias(monkeypatch, module):
    rec = _Recorder()
    monkeypatch.setattr(module, "layer_norm_gated_fwd_kernel", rec)
    T, D = 8, 256
    x = torch.randn(T, D)
    g = torch.randn(T, D)
    w = _strided(torch.randn(D))
    b = _strided(torch.randn(D))
    module.rms_norm_gated(x, g, w, b)
    _assert_all_contiguous(rec)
    leaves = dict(_tensor_leaves(rec.calls[0]))
    torch.testing.assert_close(leaves["w"], w.contiguous())
    torch.testing.assert_close(leaves["b"], b.contiguous())
