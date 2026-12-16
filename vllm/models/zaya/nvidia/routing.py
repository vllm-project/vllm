# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routing handed from the ZAYA router to the experts."""

import torch


def _new_routing(hidden_states: torch.Tensor, top_k: int) -> torch.Tensor:
    """Routing `[num_tokens, 2 * top_k]`: weights, then expert ids as int32 bits,
    column-major so that with top-1 both halves are contiguous as they are."""
    num_tokens = hidden_states.shape[0]
    return hidden_states.new_empty(2 * top_k, num_tokens, dtype=torch.float32).T


def _precomputed_routing(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Flattened, so that a size-1 top-k dim gets unit stride as well
    weights = gating_output[:, :topk].contiguous().flatten().view(-1, topk)
    ids = gating_output[:, topk:].view(torch.int32).contiguous()
    return weights, ids.flatten().view(-1, topk)
