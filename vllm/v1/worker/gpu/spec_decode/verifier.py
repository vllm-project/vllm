# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`SpecDecodeVerifier`: an explicit model capability to verify speculative tokens
without materializing full-vocabulary logits.

The rejection sampler may hand a verify step to the target model when the model
opts in by subclassing `SpecDecodeVerifier` (or setting
`supports_spec_decode_verifier = True` and implementing the methods). Having a
method of the same name is not enough: several models define `get_top_tokens`
for their drafters (DeepSeek V3.2 MTP, GLM5-next MTP, Qwen3.5 MTP, Gemma4 MTP),
and they must keep the stock verify path.

Each method returns None when it does not cover the batch (nothing launched); the
caller then runs the stock path. A model that opts in must be exact: greedy
verification must equal `compute_logits(...).argmax(-1)` (lowest index among ties)
and sampled verification must draw from the same distribution as the stock
rejection sampler (probabilistic acceptance, temperature > 0 supported).
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch


class SpecDecodeVerifier:
    """Mixin for target models that verify draft tokens themselves."""

    supports_spec_decode_verifier: ClassVar[bool] = True

    def verify_greedy(
        self, hidden_states: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor | None:
        """Target argmax token id of each logits row of `hidden_states`, or None.

        Called only when every request of the batch is greedy and nothing else
        reads the logits; `hidden_states` holds the batch's logits rows."""
        return None

    def verify_sampled(
        self, hidden_states: torch.Tensor, num_speculative_steps: int, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """`(sampled, num_sampled, num_rejected)` of a decode verify step, or None.

        Called by `RejectionSampler.verify_sharded` for a decode batch (every
        request carries `num_speculative_steps` drafts) with keyword arguments
        `input_ids`, `positions`, `logits_indices`, `expanded_local_pos`,
        `idx_mapping`, `seq_lens`, `prefill_len`, `temperature`, `seeds`,
        `draft_logits` (the draft-logits cache as the drafter left it, None
        for greedy drafts; `prepare_draft_logits` has not run, so a draft model
        that `shards_draft_logits` holds only this rank's vocabulary columns),
        `synthetic_rates` (conditional synthetic acceptance rates or None) and
        `block_verification`. The outputs have the shapes and dtypes
        of the stock rejection sampler's (`sampled` int64 `[num_reqs,
        num_speculative_steps + 1]`, the counts int32 `[num_reqs]`)."""
        return None


def get_spec_decode_verifier(model: Any) -> SpecDecodeVerifier | None:
    """`model` as a verifier if it explicitly opted in, else None (stock verify)."""
    if model is None:
        return None
    if getattr(type(model), "supports_spec_decode_verifier", False) is not True:
        return None
    return model  # type: ignore[return-value]
