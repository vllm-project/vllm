# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One launch for the model runner's per-step draft counts.

`GPUModelRunner._get_num_drafted_and_verified` computes them with 7 torch ops
(an index gather, `!= -1`, a sum, `diff`, a subtraction, `minimum`); this
kernel gives the same two tensors (int64, like the torch ops) in one.
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _num_drafted_verified_kernel(
    drafted_ptr,
    verified_ptr,
    draft_tokens_ptr,
    draft_stride,
    idx_mapping_ptr,
    cu_num_logits_ptr,
    num_bonus,
    NUM_DRAFT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    state = tl.load(idx_mapping_ptr + req).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    tokens = tl.load(
        draft_tokens_ptr + state * draft_stride + cols, mask=cols < NUM_DRAFT, other=-1
    )
    drafted = tl.sum((tokens != -1).to(tl.int64), axis=0)
    in_forward = (
        tl.load(cu_num_logits_ptr + req + 1) - tl.load(cu_num_logits_ptr + req)
    ).to(tl.int64) - num_bonus
    tl.store(drafted_ptr + req, drafted)
    tl.store(verified_ptr + req, tl.minimum(in_forward, drafted))


def num_drafted_and_verified(
    draft_tokens: torch.Tensor,
    idx_mapping: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_bonus_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per request: the draft tokens held (not -1) and how many of them this
    step's forward verifies."""
    num_reqs = idx_mapping.shape[0]
    num_draft = draft_tokens.shape[1]
    drafted = torch.empty(num_reqs, dtype=torch.int64, device=draft_tokens.device)
    verified = torch.empty_like(drafted)
    _num_drafted_verified_kernel[(num_reqs,)](
        drafted,
        verified,
        draft_tokens,
        draft_tokens.stride(0),
        idx_mapping,
        cu_num_logits,
        num_bonus_tokens,
        NUM_DRAFT=num_draft,
        BLOCK=triton.next_power_of_2(num_draft),
        num_warps=1,
    )
    return drafted, verified
