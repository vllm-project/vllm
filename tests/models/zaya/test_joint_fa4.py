# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA's joint FA4 pass: the plan built once per forward gives the same
output as FA4 planning per call."""

import pytest
import torch

from vllm.platforms import current_platform

HQ, HKV, D, PAGE, ROWS, MAX_LEN = 8, 2, 128, 32, 16, 8192


def _joint_call(canvas, inputs, num_reqs, layers=2):
    """`layers` joint-pass calls of one forward, as `_joint_attention` makes them."""
    from vllm.models.zaya.nvidia.single_forward_attention import _joint_fa4

    canvas.fa4_args = None
    outs = []
    for _ in range(layers):
        outs.append(
            _joint_fa4(
                canvas,
                inputs["q"],
                inputs["k"],
                inputs["v"],
                num_reqs=num_reqs,
                cu_seqlens_q=inputs["cu"],
                max_seqlen_q=inputs["max_q"],
                seq_lens=inputs["seq_lens"],
                block_table=inputs["block_table"],
                softmax_scale=D**-0.5,
                descales={},
                num_q_heads=HQ,
                num_kv_heads=HKV,
                head_dim=D,
            )
        )
    return outs


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="the joint pass's FA4 path is Blackwell-only",
)
@pytest.mark.parametrize("num_reqs", [1, 4, 8, 31])
@torch.inference_mode()
def test_plan_once_matches_per_call_plan(num_reqs):
    from vllm.models.zaya.nvidia.canvas import ZayaCanvas
    from vllm.models.zaya.nvidia.single_forward_attention import _JOINT_MAX_SPLITS
    from vllm.vllm_flash_attn import (
        fa_version_unsupported_reason,
        is_fa_version_supported,
    )

    if not is_fa_version_supported(4):
        pytest.skip(f'FA4 unsupported: "{fa_version_unsupported_reason(4)}"')
    device = "cuda"
    g = torch.Generator(device=device).manual_seed(num_reqs)
    query_lens = torch.randint(1, 9, (num_reqs,), generator=g, device=device)
    rows = query_lens + ROWS
    cu = torch.zeros(num_reqs + 1, dtype=torch.int32, device=device)
    cu[1:] = rows.cumsum(0)
    seq_lens = torch.randint(
        int(rows.max()), MAX_LEN, (num_reqs,), generator=g, device=device
    ).to(torch.int32)
    pages = MAX_LEN // PAGE
    # ZAYA's cache layout: [blocks, KV heads, page, key | value]
    kv_cache = torch.randn(
        num_reqs * pages, HKV, PAGE, 2 * D, generator=g, device=device
    ).to(torch.bfloat16)
    k, v = kv_cache.transpose(1, 2).split(D, dim=-1)
    inputs = dict(
        q=torch.randn(int(cu[-1]), HQ, D, generator=g, device=device).to(
            torch.bfloat16
        ),
        k=k,
        v=v,
        cu=cu,
        max_q=int(rows.max()),
        seq_lens=seq_lens,
        block_table=torch.randperm(num_reqs * pages, generator=g, device=device)
        .to(torch.int32)
        .view(num_reqs, pages),
    )

    results = {}
    for plan_once, split_policy in ((True, True), (False, True), (True, False)):
        canvas = ZayaCanvas(ROWS, 0, MAX_LEN, 8)
        canvas.fa4_plan_once, canvas.fa4_split_policy = plan_once, split_policy
        outs = _joint_call(canvas, inputs, num_reqs)
        # every layer of the forward gets the same arguments
        assert canvas.fa4_args is not None
        if split_policy:
            assert canvas.fa4_args["num_splits"] == _JOINT_MAX_SPLITS
        assert ("scheduler_metadata" in canvas.fa4_args) == (plan_once and split_policy)
        for out, lse in outs:
            assert torch.isfinite(out).all() and torch.isfinite(lse).all()
            torch.testing.assert_close(out, outs[0][0], rtol=0, atol=0)
            torch.testing.assert_close(lse, outs[0][1], rtol=0, atol=0)
        results[plan_once, split_policy] = outs[0]

    # the reused plan is FA4's own: bitwise equal to FA4 planning per call
    planned, per_call = results[True, True], results[False, True]
    torch.testing.assert_close(planned[0], per_call[0], rtol=0, atol=0)
    torch.testing.assert_close(planned[1], per_call[1], rtol=0, atol=0)
    # FA4's default split count changes only the reduction order
    default = results[True, False]
    torch.testing.assert_close(planned[0], default[0], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(planned[1], default[1], rtol=1e-3, atol=1e-3)
