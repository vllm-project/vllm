# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Carry: seed the next draft block with the verifier's own predictions.

Verification scores every draft position, including the ones past the first
rejection. Those rows already predict the tokens the next block has to draft,
so each draft row starts from the verifier's top-k distribution for its
position, as a probability-weighted embedding, rather than from a mask token.

`TopKCarry` takes that top k (`torch.topk`) from the target's logits when
the model state computes them (`compute_sample_logits`), before the sampler's
token masks or a grammar change them in place. It keeps the top k of every
logits row; the next draft block reads the rows it carries. Nothing here
depends on a drafter: SoloSpec uses it today.
"""

from collections.abc import Callable

import torch


class TopKCarry:
    """An add-on of a model state: the verifier's top k of each logits row
    of the current step, for the carry rows of the next draft block. A *carry
    row* is a draft row whose input is such a distribution; the others are
    *mask rows*. Its top-k tensors are made once, for at most `max_num_reqs`
    requests of `1 + num_steps` logits rows and at most `max_num_tokens`
    logits rows in all."""

    def __init__(
        self,
        top_k: int,
        mask_token_id: int,
        carry_last_verify_row: bool,
        max_num_reqs: int,
        num_steps: int,
        max_num_tokens: int,
        device: torch.device,
    ) -> None:
        assert top_k > 0
        self.mask_token_id = mask_token_id
        self.carry_last_verify_row = carry_last_verify_row
        max_num_rows = min(max_num_reqs * (1 + num_steps), max_num_tokens)
        # The top k of each logits row.
        self.token_ids = torch.zeros(
            max_num_rows, top_k, dtype=torch.int64, device=device
        )
        self.probs = torch.zeros(
            max_num_rows, top_k, dtype=torch.float32, device=device
        )
        self.steps = torch.arange(num_steps, device=device)
        # The weights of a mask row: all on its first slot.
        self.first_slot = torch.zeros(top_k, dtype=torch.float32, device=device)
        self.first_slot[0] = 1.0
        # The logits rows of the current step.
        self.num_rows = 0

    def observe(self, logits: torch.Tensor) -> None:
        """Takes the top k of each row of the target's logits of this step,
        one row for each entry of `input_batch.cu_num_logits`, and their
        softmax probabilities without the mask token, whose probability is 0:
        the drafter must not be told to predict a mask. Called before anything
        changes the logits in place."""
        self.num_rows = n = logits.shape[0]
        assert n <= self.token_ids.shape[0]
        values, token_ids = torch.topk(logits, self.token_ids.shape[1], dim=-1)
        is_mask = token_ids == self.mask_token_id
        values = values.float().masked_fill(is_mask, -torch.inf)
        # A row without a candidate other than the mask (top_k=1, or every
        # other logit is -inf) stays a mask row: the mask token with weight 1.
        no_candidate = values.isneginf().all(dim=-1, keepdim=True)
        self.token_ids[:n] = token_ids.masked_fill(no_candidate, self.mask_token_id)
        self.probs[:n] = torch.where(
            no_candidate, self.first_slot, torch.softmax(values, dim=-1)
        )

    def block_rows(
        self,
        # [num_reqs]: one past each request's last logits row
        row_ends: torch.Tensor,
        # [num_reqs]
        num_rejected: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The carry of each draft row of the next blocks: token ids and
        probabilities `[num_reqs, num_steps, top_k]`, and whether the row is a
        carry row `[num_reqs, num_steps]`.

        If verification rejected `n` drafts of a request, its last `n` logits
        rows score positions past the new pending token: draft row `r`
        (1-based) reads the `r`-th of them, for `r <= n`. Without
        `carry_last_verify_row`, the last of them is not carried. Every other
        draft row reads a row clamped to the rows of the step, and is not a
        carry row."""
        num_rejected = num_rejected.long()[:, None]
        rows = row_ends.long()[:, None] - num_rejected + self.steps
        rows = rows.clamp(0, max(self.num_rows - 1, 0))
        num_carried = num_rejected if self.carry_last_verify_row else num_rejected - 1
        return self.token_ids[rows], self.probs[rows], self.steps < num_carried


def blend_carry(
    # [num_reqs, 1 + num_steps, hidden_size], updated in place
    block_embeds: torch.Tensor,
    embed: Callable[[torch.Tensor], torch.Tensor],
    # [num_reqs, num_steps, top_k]
    token_ids: torch.Tensor,
    probs: torch.Tensor,
    # [num_reqs, num_steps]
    is_carry: torch.Tensor,
) -> None:
    """Replace the carry rows of each block with the probability-weighted
    embedding of their carried tokens. Row 0, the pending token, is kept."""
    candidates = embed(token_ids)
    soft = (candidates * probs.to(candidates.dtype).unsqueeze(-1)).sum(dim=-2)
    draft_rows = block_embeds[:, 1:]
    draft_rows.copy_(torch.where(is_carry.unsqueeze(-1), soft, draft_rows))
