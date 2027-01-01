# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Acceptance-rate cap for dynamic speculative decoding."""

from bisect import bisect_right

from vllm.config.speculative import build_dynamic_sd_acceptance_caps

# Per-draft-observation EMA decay (half-life of 32 draft observations).
DEFAULT_ACCEPTANCE_EMA_DECAY = 0.5 ** (1.0 / 32.0)
# Wait for enough first-draft observations before lowering K from the highest cap.
DEFAULT_ACCEPTANCE_MIN_DRAFTS = 16


class DynamicSDAcceptanceCap:
    """Tracks recent first-draft acceptance rate and caps dynamic SD's K.

    Only the first draft position is tracked because every K >= 1 drafts it,
    so position zero stays observable for every K >= 1. This avoids feedback
    from sampling later positions less often as K falls; ordinary variation
    in acceptance can still cross thresholds.
    """

    def __init__(
        self,
        num_speculative_tokens_per_draft_acceptance_rate: object,
        *,
        vllm_num_speculative_tokens: int,
        decay: float = DEFAULT_ACCEPTANCE_EMA_DECAY,
        min_drafts: int = DEFAULT_ACCEPTANCE_MIN_DRAFTS,
    ) -> None:
        if not (0.0 < decay < 1.0):
            raise ValueError(f"decay must be in (0, 1), got {decay}.")
        if min_drafts < 1:
            raise ValueError(f"min_drafts must be >= 1, got {min_drafts}.")

        parsed = build_dynamic_sd_acceptance_caps(
            num_speculative_tokens_per_draft_acceptance_rate,
            vllm_num_speculative_tokens=vllm_num_speculative_tokens,
        )
        self._thresholds = tuple(rate for rate, _ in parsed)
        self._caps = tuple(max_k for _, max_k in parsed)
        # During cold start use the highest configured cap so K stays within
        # the captured CUDA graph widths without prematurely throttling.
        self._cold_start_cap = max(self._caps)
        self._decay = decay
        self._min_drafts = min_drafts

        self._rate: float | None = None
        self._weight: float = 0.0
        self._num_drafts: int = 0

    @property
    def acceptance_rate(self) -> float | None:
        return self._rate

    @property
    def num_drafts(self) -> int:
        return self._num_drafts

    @property
    def current_cap(self) -> int:
        if self._rate is None or self._num_drafts < self._min_drafts:
            return self._cold_start_cap
        idx = bisect_right(self._thresholds, self._rate) - 1
        return self._caps[idx]

    def observe(self, num_drafts: int, num_accepted_first: int) -> None:
        """Update the first-draft acceptance estimate from a completed step."""
        if num_drafts <= 0:
            return
        accepted = max(0, min(num_accepted_first, num_drafts))
        batch_rate = accepted / num_drafts
        decay = self._decay**num_drafts
        one_minus_decay = 1.0 - decay
        if self._rate is None:
            self._rate = batch_rate
            self._weight = one_minus_decay
        else:
            new_weight = self._weight * decay + one_minus_decay
            self._rate += (one_minus_decay / new_weight) * (batch_rate - self._rate)
            self._weight = new_weight
        self._num_drafts += num_drafts

    def cap(self, num_spec_tokens: int) -> int:
        """Cap a scheduled K by the current acceptance-rate tier."""
        return min(num_spec_tokens, self.current_cap)
