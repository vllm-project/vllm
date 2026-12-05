# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The CDNA3 (gfx942) W4A16 MoE kernel matches a dequantized fp32 reference
for symmetric and zero-point checkpoints, at token counts that cover the
one-pair-per-block decode, the 16-row decode and the LDS-tiled GEMM."""

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.fused_moe.experts.cdna_w4a16_moe import (
    _block_size_m,
    _identity_routing,
    cdna_w4a16_moe_kernel_available,
    w4_cdna_pack,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)

pytestmark = pytest.mark.skipif(
    not cdna_w4a16_moe_kernel_available(),
    reason="Requires gfx942 with the moe_w4_gemm_cdna op",
)

GROUP = 32


def _quantized(E, N, K, asym, g):
    """Compressed-tensors W4 g32 weights and their dequantized fp32 values."""
    q = torch.randint(0, 16, (E, N, K), generator=g, device="cuda")
    z = (
        torch.randint(0, 16, (E, N, K // GROUP), generator=g, device="cuda")
        if asym
        else torch.full((E, N, K // GROUP), 8, device="cuda")
    )
    s = (torch.rand(E, N, K // GROUP, generator=g, device="cuda") * 0.01 + 0.005).half()
    w_ref = (q - z.repeat_interleave(GROUP, -1)) * s.float().repeat_interleave(
        GROUP, -1
    )
    shifts = torch.arange(0, 32, 4, device="cuda")
    w = (q.view(E, N, K // 8, 8) << shifts).sum(-1).to(torch.int32)
    zp = None
    if asym:
        zt = z.view(E, N // 8, 8, K // GROUP).transpose(2, 3)
        zp = (zt << shifts).sum(-1).to(torch.int32)
    return w, s, zp, w_ref


@pytest.mark.parametrize("num_tokens", [1, 5, 16, 17, 200, 600])
@pytest.mark.parametrize("asym", [False, True])
def test_cdna_moe_w4a16_matches_reference(num_tokens: int, asym: bool):
    E, K, N, top_k = 16, 2048, 512, 8
    g = torch.Generator(device="cuda").manual_seed(num_tokens)
    w13, s13, z13, w13_ref = _quantized(E, 2 * N, K, asym, g)
    w2, s2, z2, w2_ref = _quantized(E, K, N, asym, g)
    w13_q, w13_sz = w4_cdna_pack(w13, s13, z13, interleave=True)
    w2_q, w2_sz = w4_cdna_pack(w2, s2, z2, interleave=False)

    x = torch.randn(num_tokens, K, generator=g, device="cuda").half()
    logits = torch.randn(num_tokens, E, generator=g, device="cuda")
    topk_w, topk_ids = torch.softmax(logits, -1).topk(top_k, -1)
    topk_ids = topk_ids.to(torch.int32)
    rows = num_tokens * top_k

    block_size_m = _block_size_m(num_tokens)
    if block_size_m == 1:
        sorted_ids, num_post = _identity_routing(rows, x.device)
        expert_ids = topk_ids.reshape(-1)
    else:
        sorted_ids, expert_ids, num_post = moe_align_block_size(
            topk_ids, block_size_m, E, None
        )
    act = torch.empty(rows, N, device="cuda", dtype=torch.half)
    out = torch.zeros(num_tokens, K, device="cuda", dtype=torch.half)
    no_weights = torch.empty(0, device="cuda")
    ops = torch.ops._rocm_C
    ops.moe_w4_gemm_cdna(
        x, act, w13_q, w13_sz, no_weights, sorted_ids, expert_ids, num_post,
        top_k, 0, block_size_m, True,
    )  # fmt: skip
    ops.moe_w4_gemm_cdna(
        act, out, w2_q, w2_sz, topk_w.reshape(-1).float(), sorted_ids,
        expert_ids, num_post, 1, top_k, block_size_m, False,
    )  # fmt: skip

    act_ref = torch.empty(num_tokens, top_k, N, device="cuda")
    ref = torch.zeros(num_tokens, K, device="cuda")
    for e in range(E):
        m, t = (topk_ids == e).nonzero(as_tuple=True)
        gate, up = (x[m].float() @ w13_ref[e].T).half().float().chunk(2, dim=-1)
        a = (F.silu(gate) * up).half().float()
        act_ref[m, t] = a
        ref.index_add_(0, m, (a @ w2_ref[e].T) * topk_w[m, t, None])
    torch.testing.assert_close(
        act.view(num_tokens, top_k, N).float(), act_ref, atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
