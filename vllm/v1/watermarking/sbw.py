# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Stateless Bernoulli Watermarking (SBW) generation and detection primitives.

SBW replaces vocabulary permutation (KGW) or tournament reweighting (SynthID)
with independent per-token Bernoulli trials via a counter-based RNG (Philox
4x32-10).  Per-token greenness is O(1): CBRNG(v, seed_t) < gamma, enabling a
single fused kernel with zero intermediate allocations.

Reference
---------
Ceppi & Sanchez, "Flip, Don't Shuffle: Watermarking LLMs at the Speed of
Inference", EMNLP 2026. https://aclanthology.org/2026.emnlp-main.2124/

Two seeding schemes are supported
----------------------------------
lefthash (default)
    Additive PRF.  Seed per context row:
        seed = key * sum(context)

selfhash
    Anchored minhash PRF.  Seed per (context, v):
        seed = min(
            min_i( key * h(context[i]) * h(v) ),   # prefix minhash
            key * h(v) * h(v),                       # self-term (anchor)
        )
"""

import math

import torch

from vllm.config.watermarking import _SBW_DEFAULT_CONTEXT_WIDTH, SBWScheme
from vllm.logger import init_logger
from vllm.v1.watermarking.detector import WatermarkDetector
from vllm.v1.watermarking.watermarker import (
    RandomSampler,
    Watermarker,
    WatermarkSample,
)

logger = init_logger(__name__)

# ---------------------------------------------------------------------------
# Philox 4x32-10 constants (SBW convention; different key derivation from
# the Gumbel PhiloxPRF which uses domain-separation constants _CONTEXT_DOMAIN /
# _TOKEN_DOMAIN.  Do NOT unify: the two algorithms use incompatible calling
# conventions.)
# ---------------------------------------------------------------------------
_PHILOX_M0: int = 0xD2511F53
_PHILOX_M1: int = 0xCD9E8D57
_PHILOX_W0: int = 0x9E3779B9
_PHILOX_W1: int = 0xBB67AE85
_MASK32: int = 0xFFFFFFFF
_INT31_MAX: int = 0x7FFFFFFF


# ---------------------------------------------------------------------------
# Bob Jenkins integer hash (GPU-native, avoids permutation table)
# ---------------------------------------------------------------------------


def _sbw_hashint(x: torch.Tensor) -> torch.Tensor:
    """Bob Jenkins integer hash. +1 avoids hash(0) == 0."""
    i = (x + 1).to(torch.int32)
    i = i - (i << 6)
    i = i ^ (i >> 17)
    i = i - (i << 9)
    i = i ^ (i << 4)
    i = i - (i << 3)
    i = i ^ (i << 10)
    i = i ^ (i >> 15)
    return i.to(torch.long)


# ---------------------------------------------------------------------------
# Philox 4x32-10 on int32 tensors (Triton-fusible via torch.compile)
# ---------------------------------------------------------------------------


def _sbw_philox4x32_10_i32(
    c0: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    c3: torch.Tensor,
    k0: torch.Tensor,
    k1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    for _ in range(10):
        prod0 = (c0.long() & _MASK32) * _PHILOX_M0
        prod2 = (c2.long() & _MASK32) * _PHILOX_M1
        hi0 = (prod0 >> 32).to(torch.int32)
        lo0 = prod0.to(torch.int32)
        hi1 = (prod2 >> 32).to(torch.int32)
        lo1 = prod2.to(torch.int32)
        c0 = hi1 ^ c1 ^ k0
        c1 = lo1
        c2 = hi0 ^ c3 ^ k1
        c3 = lo0
        k0 = (k0.long() + _PHILOX_W0).to(torch.int32)
        k1 = (k1.long() + _PHILOX_W1).to(torch.int32)
    return c0, c1, c2, c3


_sbw_philox_compiled = torch.compile(
    _sbw_philox4x32_10_i32, mode="max-autotune-no-cudagraphs"
)


# ---------------------------------------------------------------------------
# Shared kernel tail: Philox per (row, token) + green-list bias
# ---------------------------------------------------------------------------


def _sbw_bias_from_seeds(
    seeds: torch.Tensor,  # (B, V) int64
    logits: torch.Tensor,  # (B, V) float
    gamma_int: torch.Tensor,  # () int64 scalar
    delta: torch.Tensor,  # (B,) float, per-row bias (0.0 for non-watermarked)
) -> torch.Tensor:
    """Shared kernel tail: Philox per (row, token) + green-list bias.

    Row r, token v is green when CBRNG(v, seeds[r, v]) < gamma, evaluated
    with one Philox call per token position; green logits gain +delta.  The
    input logits are left unchanged; the biased logits are returned.
    """
    B, V = logits.shape
    device = logits.device
    positions = torch.arange(V, device=device, dtype=torch.long)
    call_idx = (positions // 4).to(torch.int32)
    word_idx = (positions % 4).to(torch.int32)
    k0 = (seeds & _MASK32).to(torch.int32)
    k1 = ((seeds >> 32) & _MASK32).to(torch.int32)
    zeros = torch.zeros(B, V, device=device, dtype=torch.int32)
    r0, r1, r2, r3 = _sbw_philox_compiled(
        call_idx.unsqueeze(0).expand(B, -1),
        zeros,
        zeros.clone(),
        zeros.clone(),
        k0,
        k1,
    )
    sel = torch.where(
        word_idx == 0,
        r0,
        torch.where(word_idx == 1, r1, torch.where(word_idx == 2, r2, r3)),
    )
    return logits + (
        ((sel & _INT31_MAX) < gamma_int).to(logits.dtype) * delta.unsqueeze(-1)
    )


def _sbw_key_tensors(
    key: int, gamma_int: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the (hash_key, gamma_int) scalar tensors for one device.

    The key is an unsigned 64-bit value. Use its signed int64 equivalent
    to preserve the bit pattern and keep the existing signed arithmetic.
    """
    return (
        torch.tensor(
            key - 2**64 if key >= 2**63 else key, dtype=torch.int64, device=device
        ),
        torch.tensor(gamma_int, dtype=torch.int64, device=device),
    )


# ---------------------------------------------------------------------------
# Seed calculation shared by generation and detection
# ---------------------------------------------------------------------------


def _sbw_selfhash_seeds(
    contexts: torch.Tensor, candidates: torch.Tensor, hash_key: torch.Tensor
) -> torch.Tensor:
    """Compute one seed per context and candidate.

    Candidate IDs are shaped (1, V) in generation and (B, 1) in detection.
    """
    hashed_candidates = _sbw_hashint(candidates)
    anchor = hash_key * hashed_candidates * hashed_candidates
    prefix = contexts[:, 1:]
    if prefix.shape[1] == 0:
        # Width 1 has only the anchor; avoid an empty reduction in Inductor.
        return anchor.expand(contexts.shape[0], -1)
    hashed_prefix = _sbw_hashint(prefix)
    prefix_terms = hashed_prefix.unsqueeze(-1) * hashed_candidates.unsqueeze(1)
    prefix_min = (hash_key * prefix_terms).min(dim=1).values
    return torch.minimum(prefix_min, anchor)


def _sbw_lefthash_seeds(contexts: torch.Tensor, hash_key: torch.Tensor) -> torch.Tensor:
    """Compute one candidate-independent seed per context."""
    return hash_key * contexts.sum(dim=1)


# ---------------------------------------------------------------------------
# Fused kernel: selfhash
# ---------------------------------------------------------------------------


def _sbw_selfhash_inner(
    context: torch.Tensor,  # (B, context_width) int64
    logits: torch.Tensor,  # (B, V) float
    gamma_int: torch.Tensor,  # () int64 scalar
    delta: torch.Tensor,  # (B,) float, per-row bias (0.0 for non-watermarked)
    hash_key: torch.Tensor,  # () int64 scalar
) -> torch.Tensor:
    """Selfhash: anchored minhash PRF + Philox + green-list bias."""
    positions = torch.arange(logits.shape[1], device=logits.device, dtype=torch.long)
    seeds = _sbw_selfhash_seeds(context, positions.unsqueeze(0), hash_key)
    return _sbw_bias_from_seeds(seeds, logits, gamma_int, delta)


_sbw_selfhash_compiled = torch.compile(
    _sbw_selfhash_inner, mode="max-autotune-no-cudagraphs"
)


# ---------------------------------------------------------------------------
# Fused kernel: lefthash
# ---------------------------------------------------------------------------


def _sbw_lefthash_inner(
    context: torch.Tensor,
    logits: torch.Tensor,
    gamma_int: torch.Tensor,
    delta: torch.Tensor,  # (B,) float, per-row bias (0.0 for non-watermarked)
    hash_key: torch.Tensor,
) -> torch.Tensor:
    """Lefthash: additive PRF (one seed per row) + Philox + green-list bias."""
    seeds = _sbw_lefthash_seeds(context, hash_key)
    return _sbw_bias_from_seeds(
        seeds.unsqueeze(1).expand(-1, logits.shape[1]), logits, gamma_int, delta
    )


_sbw_lefthash_compiled = torch.compile(
    _sbw_lefthash_inner, mode="max-autotune-no-cudagraphs"
)


# ---------------------------------------------------------------------------
# SBWWatermarker
# ---------------------------------------------------------------------------


class SBWWatermarker(Watermarker):
    """Stateless Bernoulli Watermarker.

    Adds a logit bias of +delta to green tokens determined by an independent
    Bernoulli trial per token (fraction gamma), seeded by the prior context
    via selfhash (anchored minhash PRF) or lefthash (additive PRF).  Normal
    sampling then runs on the biased logits.

    Args:
        key: 64-bit integer secret key.
        context_width: Number of prior tokens used as PRF context.
            Defaults: selfhash → 4, lefthash → 1 (matching the sbw library).
        scheme: "lefthash" (default) or "selfhash".
        gamma: Green-list fraction in (0, 1).  Default 0.5.
        delta: Logit bias added to green tokens.  Default 2.0.

    """

    def __init__(
        self,
        key: int,
        context_width: int | None = None,
        scheme: SBWScheme = "lefthash",
        gamma: float = 0.5,
        delta: float = 2.0,
    ) -> None:
        if not 0 <= key <= 2**64 - 1:
            raise ValueError("SBW key must fit in 64 bits")
        if scheme not in ("selfhash", "lefthash"):
            raise ValueError(
                f"SBW scheme must be 'selfhash' or 'lefthash', got {scheme!r}"
            )
        if scheme == "selfhash":
            logger.warning_once(
                "SBW selfhash anchors each token's seed to its own hash, so a "
                "token's green/red verdict is one fixed value per key wherever "
                "the anchor wins the minhash. On repetitive natural text a key "
                "whose frequent-token verdicts skew green over-flags "
                "unwatermarked text (and red-skewing keys under-detect). "
                "Assess the deployed key on held-out unwatermarked text, or "
                "use the calibrated lefthash default."
            )
        if not 0.0 < gamma < 1.0:
            raise ValueError(f"gamma must be in (0, 1), got {gamma}")
        if delta < 0.0:
            raise ValueError(f"delta must be >= 0, got {delta}")
        if context_width is None:
            context_width = _SBW_DEFAULT_CONTEXT_WIDTH[scheme]
        if context_width < 1:
            raise ValueError(f"context_width must be >= 1, got {context_width}")

        self.scheme = scheme
        self.gamma = gamma
        self.delta = delta
        self._context_width = context_width
        # Precompute int31 threshold for Philox comparison.
        self._gamma_int = int(gamma * _INT31_MAX)
        # Store key as a tensor so torch.compile sees a stable input.
        self._key = key  # kept for repr / detection
        # Cached device tensors, created lazily on first sample() call and
        # reused every subsequent step.  torch.tensor(..., device="cuda") on
        # the hot path blocks until the GPU is idle, adding ~14ms per step.
        self._hash_key_t: torch.Tensor | None = None
        self._gamma_int_t: torch.Tensor | None = None

    @property
    def context_width(self) -> int:
        return self._context_width

    @property
    def supports_greedy(self) -> bool:
        # Bias-based: +delta shifts the argmax toward green tokens. Mirrored by
        # WatermarkConfig.supports_greedy, which the config layer checks before
        # a watermarker exists.
        return True

    def __repr__(self) -> str:
        return (
            f"SBWWatermarker(key=<redacted>, scheme={self.scheme!r}, "
            f"context_width={self._context_width}, "
            f"gamma={self.gamma}, delta={self.delta})"
        )

    def _ensure_key_tensors(self, device: torch.device) -> None:
        """Lazily create cached scalar tensors on the target device."""
        if self._hash_key_t is None or self._hash_key_t.device != device:
            self._hash_key_t, self._gamma_int_t = _sbw_key_tensors(
                self._key, self._gamma_int, device
            )

    def bias(
        self,
        logits: torch.Tensor,
        contexts: torch.Tensor,
        enabled_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply per-row SBW green-list bias to raw logits.

        Args:
            logits: (B, V) logit tensor. May be fp16/bf16; bias is applied
                in the tensor's native dtype.
            contexts: (B, context_width) int64 context tensor.
            enabled_mask: (B,) bool tensor, True for rows to watermark. Rows
                with False get a zero bias so they are unaffected.

        Returns:
            Biased logits tensor (same shape and dtype as input).

        """
        self._ensure_key_tensors(logits.device)
        assert self._gamma_int_t is not None
        assert self._hash_key_t is not None
        # Per-row bias: delta for watermarked rows, 0.0 for the others.
        delta_vec = enabled_mask.to(logits.dtype) * self.delta
        if self.scheme == "selfhash":
            return _sbw_selfhash_compiled(
                contexts, logits, self._gamma_int_t, delta_vec, self._hash_key_t
            )
        else:
            return _sbw_lefthash_compiled(
                contexts, logits, self._gamma_int_t, delta_vec, self._hash_key_t
            )

    def sample(
        self,
        logits: torch.Tensor,
        contexts: torch.Tensor,
        random_sampler: RandomSampler | None = None,
        skip_mask: torch.Tensor | None = None,
    ) -> WatermarkSample:
        """Bias logits toward the green list then delegate to random_sampler.

        In the serving path, bias is applied upstream (before top-k/top-p)
        via bias(). This method is retained for CPU-only unit tests where
        top-k/top-p is not applied.
        """
        B = logits.shape[0]
        device = logits.device
        skip_mask_bool: torch.Tensor | None = None
        if skip_mask is not None:
            # bias() expects True for rows to watermark.
            skip_mask_bool = ~skip_mask
        else:
            skip_mask_bool = torch.ones(B, dtype=torch.bool, device=device)

        biased = self.bias(logits, contexts, skip_mask_bool)

        if random_sampler is not None:
            token_ids = random_sampler(biased)
        else:
            token_ids = biased.argmax(dim=-1)

        return WatermarkSample(token_ids=token_ids, logits=biased)

    def _sample_watermarked(
        self,
        logits: torch.Tensor,
        contexts: torch.Tensor,
    ) -> WatermarkSample:
        # SBW overrides sample() directly so this path is never reached via
        # the base class. Implemented only to satisfy the ABC.
        return self.sample(logits, contexts, random_sampler=None, skip_mask=None)


# ---------------------------------------------------------------------------
# SBWWatermarkDetector
# ---------------------------------------------------------------------------


class SBWWatermarkDetector(WatermarkDetector):
    """Detects SBW watermarks using the standard KGW z-score test.

    For each token at position t, checks whether it belongs to the green list
    defined by (context_t, scheme, key, gamma).  Counts green tokens W over T
    scored positions and computes:

        z = (W - T * gamma) / sqrt(T * gamma * (1 - gamma))

    which is N(0,1) under the null (unwatermarked text).

    Args:
        key: Same 64-bit integer key used during generation.
        context_width: Same context_width used during generation.
        scheme: Same scheme ("selfhash" or "lefthash") used during generation.
        gamma: Same gamma used during generation.
        p_value_threshold: Reject H0 (no watermark) when p-value < threshold.
        deduplicate_contexts: Skip tokens whose PRF context was already scored
            (reduces false positives from repeated contexts).

    """

    def __init__(
        self,
        key: int,
        context_width: int | None = None,
        scheme: SBWScheme = "lefthash",
        gamma: float = 0.5,
        p_value_threshold: float = 0.01,
        deduplicate_contexts: bool = True,
    ) -> None:
        if context_width is None:
            context_width = _SBW_DEFAULT_CONTEXT_WIDTH[scheme]
        super().__init__(context_width, p_value_threshold, deduplicate_contexts)
        if scheme not in ("selfhash", "lefthash"):
            raise ValueError(
                f"SBW scheme must be 'selfhash' or 'lefthash', got {scheme!r}"
            )
        if not 0.0 < gamma < 1.0:
            raise ValueError(f"gamma must be in (0, 1), got {gamma}")
        self.scheme = scheme
        self.gamma = gamma
        self._key = key
        self._gamma_int = int(gamma * _INT31_MAX)
        # Cached scalar tensors, same rationale as SBWWatermarker.
        self._hash_key_t: torch.Tensor | None = None
        self._gamma_int_t: torch.Tensor | None = None

    def _get_key_tensors(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._hash_key_t is None or self._hash_key_t.device != device:
            self._hash_key_t, self._gamma_int_t = _sbw_key_tensors(
                self._key, self._gamma_int, device
            )
        assert self._gamma_int_t is not None
        return self._hash_key_t, self._gamma_int_t

    def _compute_seeds(
        self, contexts: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Use the generation seed calculation for each observed token."""
        hash_key, _ = self._get_key_tensors(contexts.device)
        if self.scheme == "selfhash":
            return _sbw_selfhash_seeds(contexts, targets.unsqueeze(1), hash_key)[:, 0]
        return _sbw_lefthash_seeds(contexts, hash_key)

    def _deduplicate_draws(
        self, contexts: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Count each (seed, target) Philox evaluation once.

        A scored position's evidence is the PRF output at
        (key = seed, counter = target); two positions with the same pair are
        one draw replayed, perfectly correlated, and must not both count
        towards the z-test. Distinct contexts can collide on the seed - the
        selfhash minimum is a many-to-one map over the context - so the
        context rule above cannot see these duplicates. Same seed with a
        different target is a distinct counter and stays independent
        evidence. This applies always, independently of the
        `deduplicate_contexts` scope knob: it is accounting, not the
        generation mirror.
        """
        if targets.shape[0] <= 1:
            return contexts, targets
        seeds = self._compute_seeds(contexts, targets)
        draws = torch.stack((seeds, targets), dim=1)
        _, first_occurrence = torch.unique(draws, dim=0, return_inverse=True)
        # unique() sorts; keep the first position at which each draw appears
        # so the scored order follows the token order.
        keep: list[int] = []
        seen: set[int] = set()
        for index in range(targets.shape[0]):
            row = int(first_occurrence[index])
            if row not in seen:
                seen.add(row)
                keep.append(index)
        return contexts[keep], targets[keep]

    def _score_tokens(
        self, contexts: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Return 1.0 for each green token, 0.0 for red.

        Exploits the counter-based nature of Philox: evaluates the PRF exactly
        once per (context_i, target_i) pair at counter=target_i, without
        computing the full (B, V) green list.  O(B) Philox evaluations instead
        of O(B * V).
        """
        if len(targets) == 0:
            return torch.zeros(0, dtype=torch.float64)

        device = contexts.device
        hash_key, gamma_int = self._get_key_tensors(device)
        targets = targets.to(device=device, dtype=torch.long)
        B = contexts.shape[0]

        # --- compute one seed per row ---
        seeds = self._compute_seeds(contexts, targets)

        # --- evaluate Philox at counter = target_i ---
        call_idx = (targets // 4).to(torch.int32)  # (B,)
        word_idx = targets % 4  # (B,) int64
        k0 = (seeds & _MASK32).to(torch.int32)  # (B,)
        k1 = ((seeds >> 32) & _MASK32).to(torch.int32)  # (B,)
        zeros = torch.zeros(B, dtype=torch.int32, device=device)
        r0, r1, r2, r3 = _sbw_philox_compiled(
            call_idx, zeros, zeros.clone(), zeros.clone(), k0, k1
        )
        # Select the right word for each row based on target % 4
        raw = torch.where(
            word_idx == 0,
            r0,
            torch.where(word_idx == 1, r1, torch.where(word_idx == 2, r2, r3)),
        )  # (B,) int32

        green = ((raw & _INT31_MAX) < gamma_int).to(torch.float64)
        return green

    def _aggregate_scores(self, token_scores: torch.Tensor) -> float:
        return token_scores.sum().item()

    def _get_p_value(self, score: float, num_scored_tokens: int) -> float:
        """One-sided z-test p-value: P(Z >= z) under N(0,1)."""
        T = num_scored_tokens
        if T == 0:
            return 1.0
        W = score
        z = (W - T * self.gamma) / math.sqrt(T * self.gamma * (1 - self.gamma))
        # P(Z >= z) via complementary error function
        return 0.5 * math.erfc(z / math.sqrt(2))
