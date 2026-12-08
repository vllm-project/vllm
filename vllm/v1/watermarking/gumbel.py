# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Gumbel-max watermark generation and detection primitives."""

import math
import warnings
from functools import cache

import numpy as np
import torch

from vllm.config.watermarking import WatermarkPRFName, derive_watermark_key
from vllm.v1.watermarking.detector import (
    WatermarkDetector,
)
from vllm.v1.watermarking.prfs import PhiloxPRF, WatermarkPRF, create_prf
from vllm.v1.watermarking.watermarker import (
    DraftContextState,
    RandomSampler,
    SupportsSpeculativeDecoding,
    Watermarker,
    WatermarkSample,
)


def _gamma_survival_integer_shape(score: float, shape: int) -> float:
    """Return the survival probability of a Gamma(shape, 1) variable."""
    if shape <= 0 or score <= 0:
        return 1.0
    log_score = math.log(score)
    log_term = 0.0
    max_log_term = 0.0
    log_terms = [log_term]
    for index in range(1, shape):
        log_term += log_score - math.log(index)
        log_terms.append(log_term)
        max_log_term = max(max_log_term, log_term)
    log_sum = max_log_term + math.log(
        sum(math.exp(term - max_log_term) for term in log_terms)
    )
    return min(1.0, math.exp(min(0.0, -score + log_sum)))


@cache
def _dual_key_quadrature() -> tuple[torch.Tensor, torch.Tensor]:
    # Four Gauss-Legendre panels resolve the beta density and its tails.
    nodes, weights = np.polynomial.legendre.leggauss(96)
    nodes = (nodes + np.array([-3, -1, 1, 3])[:, None]) / 4
    return torch.from_numpy(nodes.ravel()), torch.from_numpy(np.tile(weights, 4))


_SMALL_GAMMA_TAIL = 1e-300


def _gamma_quadrature_log_tail(
    shape: int,
    scaled_scores: torch.Tensor,
    log_weights: torch.Tensor,
    survival: torch.Tensor,
) -> float:
    log_survival = survival.log()
    # gammaincc can underflow before its final tail probability would round to zero.
    tiny = (survival < _SMALL_GAMMA_TAIL) & scaled_scores.isfinite()
    scores = scaled_scores[tiny]
    if scores.numel():
        power = shape - 1
        ratios = power / scores
        log_leading_term = power * scores.log() - scores - math.lgamma(shape)
        # The descending terms of the integer-shape Gamma tail decay at least
        # geometrically. Bound the sum to skip tails that round to zero.
        log_survival[tiny] = log_leading_term - torch.log1p(-ratios)
        if torch.logsumexp(log_weights + log_survival, dim=0).item() < -746:
            return 0.0
        count = min(power, math.ceil(math.log(1e-16) / math.log(ratios.max().item())))
        powers = torch.arange(
            power, power - count, -1, dtype=scores.dtype, device=scores.device
        )
        terms = (powers[:, None] / scores).cumprod(dim=0)
        log_survival[tiny] = log_leading_term + torch.log1p(terms.sum(dim=0))
    return math.exp(torch.logsumexp(log_weights + log_survival, dim=0).item())


class GumbelWatermarker(Watermarker):
    def __init__(
        self,
        key: int,
        context_width: int = 4,
        prf: WatermarkPRF | WatermarkPRFName = "philox",
    ) -> None:
        prf = create_prf(prf, key) if isinstance(prf, str) else prf
        _validate_context_width(context_width)
        self.prf = prf
        self._context_width = context_width

    @property
    def context_width(self) -> int:
        return self._context_width

    def _sample_watermarked(
        self,
        logits: torch.Tensor,
        contexts: torch.Tensor,
    ) -> WatermarkSample:
        if type(self.prf) is PhiloxPRF and logits.device.type == "cuda":
            from vllm.v1.worker.gpu.sample.watermark import philox_gumbel_sample

            return WatermarkSample(
                philox_gumbel_sample(logits, contexts, self.prf.key), logits
            )
        vocabulary = torch.arange(logits.shape[-1], device=logits.device)
        uniforms = self.prf.uniform(contexts, vocabulary)
        uniforms = uniforms.clamp_min(torch.finfo(torch.float32).tiny)
        noise = -torch.log(-torch.log(uniforms))
        return WatermarkSample(torch.argmax(logits + noise, dim=-1), logits)

    def _try_sample_mixed(
        self,
        logits: torch.Tensor,
        contexts: torch.Tensor,
        skip_mask: torch.Tensor,
        random_sampler: RandomSampler,
    ) -> WatermarkSample | None:
        if type(self.prf) is not PhiloxPRF or logits.device.type != "cuda":
            return None

        from vllm.v1.worker.gpu.sample.watermark import philox_gumbel_sample

        token_ids = philox_gumbel_sample(
            logits,
            contexts,
            self.prf.key,
            skip_mask=skip_mask,
            expanded_idx_mapping=random_sampler.expanded_idx_mapping,
            temperatures=random_sampler.temperatures,
            seeds=random_sampler.seeds,
            positions=random_sampler.positions,
            use_fp64=random_sampler.use_fp64,
            is_drafting=random_sampler.is_drafting,
            logits_cache=random_sampler.logits_cache,
            logits_cache_col=random_sampler.logits_cache_col,
            logits_cache_source=random_sampler.logits_cache_source,
        )
        return WatermarkSample(token_ids, logits)

    def _try_sample_block(
        self,
        logits: torch.Tensor,
        num_steps: int,
        random_sampler: RandomSampler,
        state: DraftContextState,
    ) -> torch.Tensor | None:
        if type(self.prf) is not PhiloxPRF or logits.device.type != "cuda":
            return None

        from vllm.v1.worker.gpu.sample.watermark import draft_philox_gumbel_sample

        assert random_sampler.logits_cache is not None
        assert random_sampler.logits_cache_col is not None
        return draft_philox_gumbel_sample(
            logits,
            state.contexts,
            self.prf.key,
            num_steps=num_steps,
            expanded_idx_mapping=random_sampler.expanded_idx_mapping,
            temperatures=random_sampler.temperatures,
            seeds=random_sampler.seeds,
            positions=random_sampler.positions,
            enabled=state.enabled,
            logits_cache=random_sampler.logits_cache,
            logits_cache_col=random_sampler.logits_cache_col,
            use_fp64=random_sampler.use_fp64,
            prior_contexts=state.prior_contexts,
            all_token_ids=state.all_token_ids,
            prompt_lens=state.prompt_lens,
            total_lens=state.total_lens,
            deduplicate=state.deduplicate_contexts != "none",
            max_history=state.deduplicate_contexts_max_history,
            include_prompt=state.deduplicate_contexts == "all",
        )


class DualKeyGumbelWatermarker(Watermarker, SupportsSpeculativeDecoding):
    def __init__(
        self,
        key: int,
        context_width: int = 4,
        prf: WatermarkPRFName = "philox",
        alpha: float = 0.1,
    ) -> None:
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha = alpha
        self.draft_watermarker = GumbelWatermarker(
            derive_watermark_key(key, b"key_a"), context_width, prf
        )
        self.target_watermarker = GumbelWatermarker(
            derive_watermark_key(key, b"key_b"), context_width, prf
        )
        self._routing_logits_cache: dict[torch.device, torch.Tensor] = {}

    def _routing_logits(self, device: torch.device) -> torch.Tensor:
        # Building this tensor on every CUDA call stages a pageable H2D copy and
        # synchronizes the stream.
        cached = self._routing_logits_cache.get(device)
        if cached is None:
            cached = torch.tensor(
                [1 - self.alpha, self.alpha],
                dtype=torch.float32,
                device=device,
            ).log()
            self._routing_logits_cache[device] = cached
        return cached

    @property
    def context_width(self) -> int:
        return self.draft_watermarker.context_width

    def sample(
        self,
        logits: torch.Tensor,
        contexts: torch.Tensor,
        random_sampler: RandomSampler | None = None,
        skip_mask: torch.Tensor | None = None,
    ) -> WatermarkSample:
        if self.alpha == 0:
            return self.draft_watermarker.sample(
                logits, contexts, random_sampler, skip_mask
            )
        if self.alpha == 1:
            return self.target_watermarker.sample(
                logits, contexts, random_sampler, skip_mask
            )
        if random_sampler is None:
            raise ValueError("dual-key Gumbel routing requires a random sampler")

        key_a_sample = self.draft_watermarker.sample(
            logits, contexts, random_sampler, skip_mask
        )
        key_b_sample = self.target_watermarker.sample(
            logits, contexts, random_sampler, skip_mask
        )
        routing_logits = self._routing_logits(logits.device).expand(logits.shape[0], -1)
        use_key_a = random_sampler(routing_logits) == 0
        return WatermarkSample(
            torch.where(
                use_key_a,
                key_a_sample.token_ids,
                key_b_sample.token_ids,
            ),
            logits,
        )

    def _sample_watermarked(
        self,
        logits: torch.Tensor,
        contexts: torch.Tensor,
    ) -> WatermarkSample:
        raise ValueError("dual-key Gumbel routing requires a random sampler")


class GumbelWatermarkDetector(WatermarkDetector):
    def __init__(
        self,
        key: int,
        context_width: int = 4,
        p_value_threshold: float = 0.01,
        prf: WatermarkPRF | WatermarkPRFName = "philox",
        deduplicate_contexts: bool = True,
    ) -> None:
        prf = create_prf(prf, key) if isinstance(prf, str) else prf
        _validate_context_width(context_width)
        super().__init__(context_width, p_value_threshold, deduplicate_contexts)
        self.prf = prf

    def _score_tokens(
        self, contexts: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        uniforms = self.prf.uniform(contexts, targets.unsqueeze(-1)).squeeze(-1)
        return -torch.log1p(-uniforms.to(torch.float64))

    def _get_p_value(self, score: float, num_scored_tokens: int) -> float:
        return _gamma_survival_integer_shape(score, num_scored_tokens)

    def _aggregate_scores(self, token_scores: torch.Tensor) -> float:
        return token_scores.sum().item()


class DualKeyGumbelWatermarkDetector(GumbelWatermarkDetector):
    """Detect a dual-key watermark with weighted early fusion.

    `alpha` is the weight assigned to key B; key A receives `1 - alpha`.
    """

    def __init__(
        self,
        key: int,
        context_width: int = 4,
        p_value_threshold: float = 0.01,
        prf: WatermarkPRFName = "philox",
        deduplicate_contexts: bool = True,
        alpha: float = 0.1,
    ) -> None:
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        super().__init__(
            derive_watermark_key(key, b"key_a"),
            context_width,
            p_value_threshold,
            prf,
            deduplicate_contexts,
        )
        self.key_b_prf = create_prf(prf, derive_watermark_key(key, b"key_b"))
        self.alpha = alpha

    def _score_tokens(
        self, contexts: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        scores = torch.stack(
            [
                -torch.log1p(
                    -prf.uniform(contexts, targets.unsqueeze(-1))
                    .squeeze(-1)
                    .to(torch.float64)
                )
                for prf in (self.prf, self.key_b_prf)
            ],
            dim=-1,
        )
        weights = scores.new_tensor([1 - self.alpha, self.alpha])
        return scores @ weights

    def _get_p_value(self, score: float, num_scored_tokens: int) -> float:
        if num_scored_tokens <= 0 or score <= 0:
            return 1.0
        if self.alpha in (0, 1):
            return _gamma_survival_integer_shape(score, num_scored_tokens)
        if self.alpha == 0.5:
            return _gamma_survival_integer_shape(2 * score, 2 * num_scored_tokens)

        small_weight = min(self.alpha, 1 - self.alpha)
        weight_difference = 1 - 2 * small_weight
        if num_scored_tokens == 1:
            # Factor the survival function of the sum of two exponentials.
            scaled_score = score / (1 - small_weight)
            correction = (small_weight / weight_difference) * -math.expm1(
                -scaled_score * weight_difference / small_weight
            )
            return math.exp(math.log1p(correction) - scaled_score)

        # X + Y is Gamma(2n, 1) and independent of U = (X - Y) / (X + Y).
        # Conditional on U, the weighted sum is Gamma(2n, (1 + delta * U) / 2).
        nodes, quadrature_weights = _dual_key_quadrature()
        power = num_scored_tokens - 1
        # The density of U is proportional to (1 - U**2)**(n - 1).
        # Beyond this radius the unnormalized density is below exp(-784).
        nodes = nodes * min(1.0, 28.0 / math.sqrt(power))
        log_density = power * torch.log1p(-nodes.square())
        weights = quadrature_weights * log_density.exp()
        weight_sum = weights.sum()
        scales = 0.5 + (0.5 * weight_difference) * nodes
        shape = 2 * num_scored_tokens
        scaled_scores = score / scales
        survival = torch.special.gammaincc(scales.new_tensor(shape), scaled_scores)
        p_value = torch.dot(weights / weight_sum, survival).item()
        if p_value < _SMALL_GAMMA_TAIL:
            log_weights = quadrature_weights.log() + log_density - weight_sum.log()
            return _gamma_quadrature_log_tail(
                shape, scaled_scores, log_weights, survival
            )
        return min(1.0, p_value)


def _validate_context_width(context_width: int) -> None:
    if context_width < 1:
        raise ValueError("context_width must be positive")
    if context_width > 16:
        warnings.warn(
            "context_width values greater than 16 reduce robustness to edits because "
            "each changed token affects more subsequent watermark contexts",
            stacklevel=3,
        )
