# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Draw-informed candidate selection for chains (arXiv:2611.27891, App. L.2)."""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample


def sample_dice_draft(
    logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    draft_temperature: torch.Tensor,
    seeds: torch.Tensor,
    source_positions: torch.Tensor,
    *,
    use_fp64: bool,
    noise_token_ids: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Use the target stream without a draft salt or cache-dependent step seed.

    With draft temperature T/alpha this selects argmax(alpha * logits + T * G).
    The tree score's common positive denominator cannot affect a single argmax.
    With a reduced vocabulary, noise_token_ids maps columns to target IDs for
    both the shared draw and the returned token.
    """
    return gumbel_sample(
        logits,
        idx_mapping,
        draft_temperature,
        seeds,
        source_positions,
        apply_temperature=True,
        is_drafting=False,
        use_fp64=use_fp64,
        noise_token_ids=noise_token_ids,
        bias=bias,
    )


# Platform overrides may still return draft-vocabulary indices.
sample_dice_draft.returns_target_ids = True  # type: ignore[attr-defined]


@triton.jit
def _match_dice_kernel(
    target_ptr,
    draft_ptr,
    cu_num_logits_ptr,
    sampled_ptr,
    num_sampled_ptr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    start = tl.load(cu_num_logits_ptr + req)
    length = tl.load(cu_num_logits_ptr + req + 1) - start
    i = tl.arange(0, BLOCK)
    target = tl.load(target_ptr + start + i, mask=i < length, other=-1)
    # Row i predicts the input of row i+1. The last row supplies the bonus.
    draft = tl.load(draft_ptr + start + i + 1, mask=i + 1 < length, other=-1)
    count = tl.min(tl.where((i < length) & (draft != target), i + 1, length), 0)
    tl.store(num_sampled_ptr + req, count)
    tl.store(
        sampled_ptr + req * WIDTH + i, tl.where(i < count, target, -1), mask=i < WIDTH
    )


def verify_dice(
    target_logits: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    num_speculative_steps: int,
    use_fp64: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match each chain against draws from the already processed target logits."""
    target = gumbel_sample(
        target_logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=False,
        is_drafting=False,
        use_fp64=use_fp64,
    )
    num_reqs = cu_num_logits.shape[0] - 1
    width = num_speculative_steps + 1
    sampled = target.new_empty(num_reqs, width)
    num_sampled = target.new_empty(num_reqs, dtype=torch.int32)
    _match_dice_kernel[(num_reqs,)](
        target,
        draft_sampled.contiguous(),
        cu_num_logits,
        sampled,
        num_sampled,
        WIDTH=width,
        BLOCK=triton.next_power_of_2(width),
        num_warps=1,
    )
    return sampled, num_sampled
