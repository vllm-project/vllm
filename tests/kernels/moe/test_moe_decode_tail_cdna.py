# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The CDNA3 MoE decode tail matches softmax top-k routing and the unfused
gated shared expert, for 256 and 512 experts."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm()
    or not hasattr(torch.ops._rocm_C, "moe_decode_tail_cdna"),
    reason="ROCm MoE decode tail kernel",
)


@pytest.mark.parametrize("num_experts", [256, 512])
@pytest.mark.parametrize("num_tokens", [1, 3, 8, 32])
@pytest.mark.parametrize("renormalize", [True, False])
def test_moe_decode_tail_matches_unfused(
    num_experts: int, num_tokens: int, renormalize: bool
):
    hidden, inter, top_k = 2048, 512, 8
    g = torch.Generator(device="cuda").manual_seed(num_tokens)

    def randn(*shape, scale=1.0):
        return scale * torch.randn(
            *shape, generator=g, device="cuda", dtype=torch.float16
        )

    # Distinct logits, so the top-k has no ties to break.
    perm = torch.stack(
        [
            torch.randperm(num_experts, generator=g, device="cuda")
            for _ in range(num_tokens)
        ]
    )
    logits = (perm.float() / 32).half()
    x = randn(num_tokens, hidden, scale=0.5)
    w_gate = randn(1, hidden, scale=0.02)
    # [gate | up | gate logit | padding], as the fused router GEMM writes it.
    gate_up = torch.cat(
        [randn(num_tokens, 2 * inter), x @ w_gate.T, randn(num_tokens, 15)], dim=1
    )
    w_down = randn(hidden, inter, scale=0.05)
    out = torch.empty(num_tokens, hidden, device="cuda", dtype=torch.float16)
    topk_w = torch.empty(num_tokens, top_k, device="cuda")
    topk_ids = torch.empty(num_tokens, top_k, device="cuda", dtype=torch.int32)

    torch.ops._rocm_C.moe_decode_tail_cdna(
        logits, gate_up, w_down, out, topk_w, topk_ids, renormalize
    )

    probs = torch.softmax(logits.float(), dim=-1)
    ref_w, ref_ids = probs.topk(top_k, dim=-1)
    if renormalize:
        ref_w = ref_w / ref_w.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(topk_ids.long(), ref_ids, atol=0, rtol=0)
    torch.testing.assert_close(topk_w, ref_w, atol=1e-5, rtol=1e-5)

    gate, up = gate_up[:, : 2 * inter].float().chunk(2, dim=-1)
    act = (torch.nn.functional.silu(gate) * up).half().float()
    shared = (act @ w_down.float().T).half().float()
    scale = torch.sigmoid(gate_up[:, 2 * inter :][:, :1].float()).half()
    expected = (shared * scale.float()).half()
    torch.testing.assert_close(out, expected, atol=2e-3, rtol=2e-3)
