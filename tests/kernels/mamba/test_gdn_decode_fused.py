# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity and latency benchmark tests for Single-CTA Fused GDN Decode + RMSNormGated."""

import math
import pytest
import torch
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fla.ops import (
    RMSNormGated,
    fused_sigmoid_gating_delta_rule_update,
)


def _reference_gdn_decode_rmsnorm(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    z: torch.Tensor | None,
    norm_w: torch.Tensor | None,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    T: int,
    eps: float = 1e-6,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 reference for GDN decode + optional RMSNormGated."""
    B = state_indices.shape[0]
    H_k, D = q.shape[1], q.shape[2]
    H_v = v.shape[1]
    scale = D ** -0.5

    q_f = q.float().view(B, T, H_k, D)
    k_f = k.float().view(B, T, H_k, D)
    v_f = v.float().view(B, T, H_v, D)
    a_f = a.float().view(B, T, H_v)
    b_f = b.float().view(B, T, H_v)
    A_f = -torch.exp(A_log.float())
    dt_f = dt_bias.float()

    if use_qk_l2norm:
        q_f = q_f * torch.rsqrt((q_f * q_f).sum(dim=-1, keepdim=True) + 1e-6) * scale
        k_f = k_f * torch.rsqrt((k_f * k_f).sum(dim=-1, keepdim=True) + 1e-6)
    else:
        q_f = q_f * scale

    state_ref = ssm_state.clone()
    outs = torch.empty((B, T, H_v, D), dtype=torch.bfloat16, device=q.device)

    for seq in range(B):
        slot = int(state_indices[seq].item())
        S = state_ref[slot].float()  # [H_v, D, D] (v_row, k_col)
        for t in range(T):
            g = torch.exp(A_f * F.softplus(a_f[seq, t] + dt_f))  # [H_v]
            beta = torch.sigmoid(b_f[seq, t])                    # [H_v]
            for hv in range(H_v):
                hk = hv // (H_v // H_k)
                S[hv] = S[hv] * g[hv]
                kv_mem = torch.matmul(S[hv], k_f[seq, t, hk])    # [D]
                delta = (v_f[seq, t, hv] - kv_mem) * beta[hv]    # [D]
                S[hv] = S[hv] + torch.outer(delta, k_f[seq, t, hk])
                o = torch.matmul(S[hv], q_f[seq, t, hk])         # [D]
                if z is not None and norm_w is not None:
                    inv_rms = torch.rsqrt((o * o).mean() + eps)
                    zv = z[seq * T + t, hv].float()
                    o = o * inv_rms * norm_w.float() * F.silu(zv)
                outs[seq, t, hv] = o.to(torch.bfloat16)
        state_ref[slot] = S.to(ssm_state.dtype)

    return outs.view(B * T, H_v, D), state_ref


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("B", [1, 16, 64])
@pytest.mark.parametrize("T", [1, 4])
@pytest.mark.parametrize("H_k,H_v", [(16, 16), (8, 16)])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("fuse_norm", [False, True])
def test_gdn_decode_fused_rmsnorm_parity(B, T, H_k, H_v, state_dtype, fuse_norm):
    torch.manual_seed(42)
    device = "cuda"
    D = 128
    num_slots = B + 4

    q = torch.randn(B * T, H_k, D, device=device, dtype=torch.bfloat16) * 0.5
    k = torch.randn(B * T, H_k, D, device=device, dtype=torch.bfloat16) * 0.5
    v = torch.randn(B * T, H_v, D, device=device, dtype=torch.bfloat16) * 0.5
    A_log = torch.randn(H_v, device=device, dtype=torch.float32) * 0.3 - 1.0
    a = torch.randn(B * T, H_v, device=device, dtype=torch.bfloat16) * 0.5
    b = torch.randn(B * T, H_v, device=device, dtype=torch.bfloat16) * 0.5
    dt_bias = torch.randn(H_v, device=device, dtype=torch.bfloat16) * 0.2
    z = torch.randn(B * T, H_v, D, device=device, dtype=torch.bfloat16) if fuse_norm else None
    norm_w = torch.randn(D, device=device, dtype=torch.bfloat16) if fuse_norm else None
    ssm_state = torch.randn(num_slots, H_v, D, D, device=device, dtype=state_dtype) * 0.1
    # Reserve slot 0 as null_block_id (matching vLLM PAD_SLOT_ID=0)
    state_indices = torch.randperm(num_slots - 1, device=device, dtype=torch.int32)[:B] + 1

    ref_out, ref_state = _reference_gdn_decode_rmsnorm(
        q, k, v, A_log, a, b, dt_bias, z, norm_w, ssm_state, state_indices, T
    )

    got_state = ssm_state.clone()
    got_out = torch.empty_like(ref_out)
    ops.gdn_decode_fused_rmsnorm(
        q, k, v, A_log, a, b, dt_bias, z, norm_w,
        got_state, state_indices, got_out,
        num_tokens_per_seq=T,
        null_block_id=0,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(got_out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        got_state[state_indices], ref_state[state_indices], atol=2e-2, rtol=2e-2
    )
    # Null block 0 must remain untouched
    torch.testing.assert_close(got_state[0], ssm_state[0], atol=0.0, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gdn_decode_fused_rmsnorm_strided_pages_and_null_block():
    """Verify non-contiguous MambaSpec.split_states page strides and null block 0 skip."""
    torch.manual_seed(7)
    device = "cuda"
    B, T, H_k, H_v, D = 8, 1, 16, 32, 128
    num_slots = B + 2
    # Simulate MambaSpec.split_states: conv_state padding precedes ssm_state in each page
    conv_pad_elems = 24576
    ssm_elems = H_v * D * D
    page_stride = conv_pad_elems + ssm_elems
    backing = torch.randn(num_slots, page_stride, device=device, dtype=torch.bfloat16) * 0.1
    conv_prefix_before = backing[:, :conv_pad_elems].clone()
    ssm_state = torch.as_strided(
        backing[:, conv_pad_elems:],
        size=(num_slots, H_v, D, D),
        stride=(page_stride, D * D, D, 1),
    )
    assert not ssm_state.is_contiguous()

    q = torch.randn(B, H_k, D, device=device, dtype=torch.bfloat16) * 0.5
    k = torch.randn(B, H_k, D, device=device, dtype=torch.bfloat16) * 0.5
    v = torch.randn(B, H_v, D, device=device, dtype=torch.bfloat16) * 0.5
    A_log = torch.randn(H_v, device=device, dtype=torch.float32) * 0.3 - 1.0
    a = torch.randn(B, H_v, device=device, dtype=torch.bfloat16) * 0.5
    b = torch.randn(B, H_v, device=device, dtype=torch.bfloat16) * 0.5
    dt_bias = torch.randn(H_v, device=device, dtype=torch.bfloat16) * 0.2
    # Include slot 0 (null block) in batch to verify it is skipped without writing
    state_indices = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], device=device, dtype=torch.int32)
    null_slot_before = ssm_state[0].clone()

    ref_out, ref_state = _reference_gdn_decode_rmsnorm(
        q[1:], k[1:], v[1:], A_log, a[1:], b[1:], dt_bias, None, None,
        ssm_state.clone(), state_indices[1:], T,
    )
    got_out = torch.zeros(B, H_v, D, device=device, dtype=torch.bfloat16)
    ops.gdn_decode_fused_rmsnorm(
        q, k, v, A_log, a, b, dt_bias, None, None,
        ssm_state, state_indices, got_out,
        num_tokens_per_seq=T,
        null_block_id=0,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(got_out[1:], ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(ssm_state[1:8], ref_state[1:8], atol=2e-2, rtol=2e-2)
    # Conv prefix in every page and null block 0 must be completely untouched!
    torch.testing.assert_close(backing[:, :conv_pad_elems], conv_prefix_before, atol=0.0, rtol=0.0)
    torch.testing.assert_close(ssm_state[0], null_slot_before, atol=0.0, rtol=0.0)
