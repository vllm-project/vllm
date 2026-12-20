# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

from vllm.config.watermarking import WatermarkContextScope
from vllm.logger import init_logger
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

logger = init_logger(__name__)


@dataclass(frozen=True, slots=True)
class WatermarkSample:
    token_ids: torch.Tensor
    logits: torch.Tensor


@dataclass(frozen=True)
class RandomSampler:
    expanded_idx_mapping: torch.Tensor
    temperatures: torch.Tensor
    seeds: torch.Tensor
    positions: torch.Tensor
    use_fp64: bool = False
    is_drafting: bool = False
    logits_cache: torch.Tensor | None = None
    logits_cache_col: torch.Tensor | None = None
    logits_cache_source: torch.Tensor | None = None

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        return gumbel_sample(
            logits,
            self.expanded_idx_mapping,
            self.temperatures,
            self.seeds,
            self.positions,
            apply_temperature=False,
            is_drafting=self.is_drafting,
            logits_cache=self.logits_cache,
            logits_cache_col=self.logits_cache_col,
            logits_cache_source=self.logits_cache_source,
            use_fp64=self.use_fp64,
        )


@dataclass(slots=True)
class DraftContextState:
    contexts: torch.Tensor
    enabled: torch.Tensor
    prior_contexts: torch.Tensor
    prompt_lens: torch.Tensor
    deduplicate_contexts: WatermarkContextScope
    deduplicate_contexts_max_history: int | None
    all_token_ids: torch.Tensor | None = None
    total_lens: torch.Tensor | None = None


class Watermarker(ABC):
    @property
    @abstractmethod
    def context_width(self) -> int:
        raise NotImplementedError

    @property
    def supports_greedy(self) -> bool:
        """Whether this watermarker can be applied to greedy (temperature=0) requests.

        Logit-bias watermarkers (e.g. SBW) can watermark greedy decoding: the
        bias shifts the argmax toward green tokens. Noise-based watermarkers
        (e.g. Gumbel) cannot. Defaults to False (safe).
        """
        return False

    def bias(
        self,
        logits: torch.Tensor,
        contexts: torch.Tensor,
        enabled_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Bias raw logits before top-k/top-p processing and sampling.

        Called by the samplers before sampling-param processing for requests
        with watermarking enabled when `supports_greedy` is True. Biasing
        before top-k/top-p lets the bias promote a green token just outside
        the candidate set.

        Samplers pass `enabled_mask=False` for partial contexts (-1 padded)
        and contexts repeated within the configured dedup scope. The detector
        also skips partial contexts and can deduplicate within the supplied
        tokens; it does not reproduce the sampler's prompt or history window.

        Args:
            logits: (B, V) raw logit tensor.
            contexts: (B, context_width) PRF context per row (-1 padded).
            enabled_mask: (B,) bool tensor, True for rows to watermark.

        Returns:
            The (possibly new) logits tensor; rows with enabled_mask False
            must be left unchanged.

        """
        raise NotImplementedError(
            "bias() must be implemented when supports_greedy is True"
        )

    def sample(
        self,
        logits: torch.Tensor,
        contexts: torch.Tensor,
        random_sampler: RandomSampler | None = None,
        skip_mask: torch.Tensor | None = None,
    ) -> WatermarkSample:
        if skip_mask is not None:
            if random_sampler is None:
                raise ValueError("skip_mask requires a random sampler")
            mixed = self._try_sample_mixed(logits, contexts, skip_mask, random_sampler)
            if mixed is not None:
                return mixed

        watermarked = self._sample_watermarked(logits, contexts)
        if skip_mask is None:
            return watermarked

        assert random_sampler is not None
        token_ids = torch.where(
            skip_mask, random_sampler(logits), watermarked.token_ids
        )
        output_logits = watermarked.logits
        if output_logits is not logits:
            output_logits = torch.where(skip_mask.unsqueeze(-1), logits, output_logits)
        return WatermarkSample(token_ids, output_logits)

    @abstractmethod
    def _sample_watermarked(
        self,
        logits: torch.Tensor,
        contexts: torch.Tensor,
    ) -> WatermarkSample:
        raise NotImplementedError

    def _try_sample_mixed(
        self,
        logits: torch.Tensor,
        contexts: torch.Tensor,
        skip_mask: torch.Tensor,
        random_sampler: RandomSampler,
    ) -> WatermarkSample | None:
        return None

    def _try_sample_block(
        self,
        logits: torch.Tensor,
        num_steps: int,
        random_sampler: RandomSampler,
        state: DraftContextState,
    ) -> torch.Tensor | None:
        """Sample a (request, step) draft block in one fused pass.

        Returns None when there is no fused implementation, in which case the
        caller samples the block one step at a time.
        """
        return None


@runtime_checkable
class SupportsSpeculativeDecoding(Protocol):
    """A watermarker compatible with standard speculative rejection sampling."""

    draft_watermarker: Watermarker
    target_watermarker: Watermarker


def warn_greedy_not_watermarked() -> None:
    """Emit the once-per-process greedy-decoding warning for noise-based
    watermarkers, shared by the CPU and GPU samplers."""
    logger.warning_once(
        "Watermarking is enabled, but greedy decoding "
        "(temperature=0) is not supported by this watermarker. "
        "This request will use ordinary greedy sampling."
    )


def resolve_watermark_context_starts(
    context_starts: torch.Tensor, prompt_lens: torch.Tensor
) -> torch.Tensor:
    """Resolve per-request watermark context boundaries.

    Beam-search requests carry the index where their generated tokens begin
    inside the submitted prompt (>= 0); every other request uses the prompt
    length. Shared by the CPU and GPU samplers, which must agree exactly.
    """
    return torch.where(context_starts >= 0, context_starts, prompt_lens)
