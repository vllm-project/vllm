# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The RDNA3 MoE decode tail matches softmax top-k routing and the unfused
gated shared expert, for 256 and 384 experts and fp16 or fp32 output."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm()
    or not hasattr(torch.ops._rocm_C, "moe_decode_tail_rdna3"),
    reason="ROCm MoE decode tail kernel",
)


@pytest.mark.parametrize("num_experts", [256, 384])
@pytest.mark.parametrize("num_tokens", [1, 3, 8, 24])
@pytest.mark.parametrize("out_dtype", [torch.float16, torch.float32])
def test_moe_decode_tail_matches_unfused(
    num_experts: int, num_tokens: int, out_dtype: torch.dtype
):
    hidden, inter, top_k = 2048, 128, 8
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
    gate_up = randn(num_tokens, 2 * inter)
    w_gate = randn(1, hidden, scale=0.02)
    w_down = randn(hidden, inter, scale=0.05)
    out = torch.empty(num_tokens, hidden, device="cuda", dtype=out_dtype)
    topk_w = torch.empty(num_tokens, top_k, device="cuda")
    topk_ids = torch.empty(num_tokens, top_k, device="cuda", dtype=torch.int32)
    zero_buf = randn(num_tokens * top_k, 2 * inter)

    torch.ops._rocm_C.moe_decode_tail_rdna3(
        logits, gate_up, x, w_gate, w_down, out, topk_w, topk_ids, zero_buf, True
    )

    probs = torch.softmax(logits.float(), dim=-1)
    ref_w, ref_ids = probs.topk(top_k, dim=-1)
    ref_w = ref_w / ref_w.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(topk_ids.long(), ref_ids, atol=0, rtol=0)
    torch.testing.assert_close(topk_w, ref_w, atol=1e-5, rtol=1e-5)

    gate, up = gate_up.float().chunk(2, dim=-1)
    act = (torch.nn.functional.silu(gate) * up).half().float()
    shared = (act @ w_down.float().T).half().float()
    scale = torch.sigmoid((x.float() @ w_gate.float().T).half().float()).half()
    expected = (shared * scale.float()).half().to(out_dtype)
    torch.testing.assert_close(out, expected, atol=2e-3, rtol=2e-3)
    assert not zero_buf.any()
