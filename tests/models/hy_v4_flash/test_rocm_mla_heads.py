# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash ROCm fused MLA head projections against the unfused chain."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("HYV4 Flash ROCm MLA head kernels", allow_module_level=True)

from vllm.kernels.triton.fused_sigmoid_gate_mul import fused_sigmoid_gate_mul
from vllm.models.hy_v4_flash.amd.mla_heads import absorb_q_cat, v_up_gate

DEVICE = "cuda"
P, L, R, V = 192, 512, 64, 256


def _weights(num_heads):
    # The layouts MLAAttention.process_weights_after_loading leaves behind:
    # W_UK_T (N, P, L) and W_UV (N, L, V) as strided views of kv_b_proj.T.
    weight = torch.randn(num_heads * (P + V), L, device=DEVICE) * L**-0.5
    kv_b = weight.bfloat16().T.view(L, num_heads, P + V)
    w_uk, w_uv = kv_b.split([P, V], dim=-1)
    return w_uk.permute(1, 2, 0), w_uv.transpose(0, 1)


@pytest.mark.parametrize("num_heads", [8, 16])
@pytest.mark.parametrize("num_tokens", [1, 5, 16, 37])
def test_absorb_q_cat_matches_bmm_and_concat(num_heads, num_tokens):
    torch.manual_seed(num_tokens)
    w_uk_t, _ = _weights(num_heads)
    # q_b output rows: [nope | rope] per head, read through strided views.
    q = torch.randn(num_tokens, num_heads, P + R, device=DEVICE).bfloat16()
    q_nope, q_pe = q[..., :P], q[..., P:]

    out = absorb_q_cat(q_nope, w_uk_t, q_pe)

    ql_nope = q.new_empty(num_tokens, num_heads, L)
    torch.bmm(q_nope.transpose(0, 1), w_uk_t, out=ql_nope.transpose(0, 1))
    assert out.shape == (num_tokens, num_heads, L + R)
    torch.testing.assert_close(out[..., :L], ql_nope, rtol=1.6e-2, atol=1e-2)
    torch.testing.assert_close(out[..., L:], q_pe, rtol=0, atol=0)
    reference = torch.einsum("thp,hpl->thl", q_nope.float(), w_uk_t.float())
    torch.testing.assert_close(out[..., :L].float(), reference, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("num_heads", [8, 16])
@pytest.mark.parametrize("num_tokens", [1, 5, 16, 37])
def test_v_up_gate_matches_bmm_and_gate(gated, num_heads, num_tokens):
    torch.manual_seed(num_tokens)
    _, w_uv = _weights(num_heads)
    x = torch.randn(num_tokens, num_heads, L, device=DEVICE).bfloat16()
    gate = torch.randn(num_tokens, num_heads * V, device=DEVICE).bfloat16() * 3
    out = torch.full((num_tokens, num_heads * V), 7.0, device=DEVICE).bfloat16()

    v_up_gate(x, w_uv, out, gate if gated else None)

    expected = torch.empty_like(out)
    torch.bmm(
        x.transpose(0, 1),
        w_uv,
        out=expected.view(num_tokens, num_heads, V).transpose(0, 1),
    )
    if gated:
        expected, _ = fused_sigmoid_gate_mul(expected, gate)
    torch.testing.assert_close(out, expected, rtol=1.6e-2, atol=1e-2)
    reference = torch.einsum("thl,hlv->thv", x.float(), w_uv.float()).flatten(1)
    if gated:
        reference = reference * torch.sigmoid(gate.float())
    torch.testing.assert_close(out.float(), reference, rtol=2e-2, atol=2e-2)
