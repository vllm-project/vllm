# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.config.watermarking import WatermarkConfig
from vllm.platforms import current_platform
from vllm.v1.watermarking import (
    DualKeyGumbelWatermarkDetector,
    DualKeyGumbelWatermarker,
    GumbelWatermarkDetector,
    GumbelWatermarker,
    derive_watermark_key,
)
from vllm.v1.watermarking.gumbel import _gamma_survival_integer_shape
from vllm.v1.watermarking.watermarker import RandomSampler
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.sample.watermark import philox_gumbel_sample

DEVICE = current_platform.device_type


def test_gamma_survival_integer_shape():
    assert _gamma_survival_integer_shape(0.0, 4) == 1.0
    assert _gamma_survival_integer_shape(2.0, 1) == pytest.approx(0.1353352832)


def test_detector_skips_partial_context_then_deduplicates_by_default():
    """The first context_width positions are partial (-1 padded) and are not
    scored; after that, repeated contexts deduplicate (same as SBW detector).
    """
    detection = GumbelWatermarkDetector(key=42, context_width=1).detect([1, 1, 1, 1, 1])

    assert detection.num_scored_tokens == 1


def test_detector_can_score_full_contexts_without_deduplication():
    """With dedup off, every position with a full context scores: the first
    position is still partial and stays excluded."""
    detection = GumbelWatermarkDetector(
        key=42, context_width=1, deduplicate_contexts=False
    ).detect([1, 1, 1, 1, 1])

    assert detection.num_scored_tokens == 4


def test_detector_deduplicates_context_even_when_target_differs():
    """Position 0 is partial; positions 1-2 score; position 3 repeats the
    context of position 1 and deduplicates away."""
    detection = GumbelWatermarkDetector(key=42, context_width=1).detect([1, 2, 1, 3])

    assert detection.num_scored_tokens == 2


def test_watermarker_respects_filtered_token_support():
    logits = torch.full((2, 8), -torch.inf)
    logits[0, 3] = 0
    logits[1, 6] = 0
    contexts = torch.tensor([[1, 2, 3, 4], [4, 5, 6, 7]])

    token_ids = (
        GumbelWatermarker(key=42)
        .sample(logits, contexts, lambda values: None)
        .token_ids
    )

    assert torch.equal(token_ids, torch.tensor([3, 6]))


def test_dual_key_detector_scores_each_token_against_both_keys():
    token_ids = [1, 2, 3, 4, 5]
    key_a_detector = GumbelWatermarkDetector(
        key=derive_watermark_key(42, b"key_a"),
        context_width=1,
        deduplicate_contexts=False,
    )
    key_b_detector = GumbelWatermarkDetector(
        key=derive_watermark_key(42, b"key_b"),
        context_width=1,
        deduplicate_contexts=False,
    )
    detector = DualKeyGumbelWatermarkDetector(
        key=42,
        context_width=1,
        deduplicate_contexts=False,
        alpha=0.5,
    )

    key_a = key_a_detector.detect(token_ids)
    key_b = key_b_detector.detect(token_ids)
    dual = detector.detect(token_ids)

    assert dual.score == pytest.approx((key_a.score + key_b.score) / 2)
    assert dual.p_value == pytest.approx(
        _gamma_survival_integer_shape(dual.score * 2, dual.num_scored_tokens * 2)
    )


@pytest.mark.parametrize("alpha", [0.2, 0.7])
def test_dual_key_detector_weights_and_recalibrates_scores(alpha: float):
    token_ids = [1, 2, 3, 4, 5]
    key_a = GumbelWatermarkDetector(
        key=derive_watermark_key(42, b"key_a"), deduplicate_contexts=False
    ).detect(token_ids)
    key_b = GumbelWatermarkDetector(
        key=derive_watermark_key(42, b"key_b"), deduplicate_contexts=False
    ).detect(token_ids)
    dual = DualKeyGumbelWatermarkDetector(
        key=42, deduplicate_contexts=False, alpha=alpha
    ).detect(token_ids)

    variance = (1 - alpha) ** 2 + alpha**2
    expected_p_value = torch.special.gammaincc(
        torch.tensor(dual.num_scored_tokens / variance, dtype=torch.float64),
        torch.tensor(dual.score / variance, dtype=torch.float64),
    ).item()

    assert dual.score == pytest.approx((1 - alpha) * key_a.score + alpha * key_b.score)
    assert dual.p_value == pytest.approx(expected_p_value)


def test_dual_key_detector_rejects_invalid_alpha():
    with pytest.raises(ValueError, match="alpha must be between 0 and 1"):
        DualKeyGumbelWatermarkDetector(key=42, alpha=1.1)


def test_dual_key_alpha_defaults_match():
    config = WatermarkConfig(algorithm="dual_key_gumbel", key=42)
    watermarker = DualKeyGumbelWatermarker(key=42)
    detector = DualKeyGumbelWatermarkDetector(key=42)

    assert detector.alpha == watermarker.alpha == config.alpha


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="requires a CUDA-like or XPU accelerator",
)
@pytest.mark.parametrize("key", [1, 2**32, 42, 15726070495360670683])
@pytest.mark.parametrize("context_width", [1, 4, 16])
def test_fused_watermarker_matches_cpu(key: int, context_width: int):
    torch.manual_seed(0)
    contexts = torch.randint(0, 248320, (32, context_width), dtype=torch.int64)
    logits = torch.randn(32, 8193)
    watermarker = GumbelWatermarker(key, context_width)

    expected = watermarker.sample(logits, contexts).token_ids
    actual = watermarker.sample(logits.to(DEVICE), contexts.to(DEVICE)).token_ids.cpu()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="requires a CUDA-like or XPU accelerator",
)
def test_fused_watermarker_handles_nan_logits():
    contexts = torch.zeros((2, 4), dtype=torch.int64, device=DEVICE)
    logits = torch.full((2, 1025), float("nan"), device=DEVICE)
    watermarker = GumbelWatermarker(key=42, context_width=4)

    token_ids = watermarker.sample(logits, contexts).token_ids

    assert torch.all((token_ids >= 0) & (token_ids < logits.shape[-1]))


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="requires a CUDA-like or XPU accelerator",
)
def test_fused_watermarker_handles_noncontiguous_inputs():
    contexts = torch.randint(0, 248320, (8, 8), dtype=torch.int64, device=DEVICE)[
        :, ::2
    ]
    logits = torch.randn(8, 2050, device=DEVICE)[:, ::2]
    watermarker = GumbelWatermarker(key=42, context_width=4)

    expected = watermarker.sample(logits.contiguous(), contexts.contiguous()).token_ids
    actual = watermarker.sample(logits, contexts).token_ids

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="requires a CUDA-like or XPU accelerator",
)
@pytest.mark.parametrize("use_fp64", [False, True])
def test_philox_gumbel_sample_skip_mask_matches_separate_samplers(use_fp64: bool):
    torch.manual_seed(0)
    logits = torch.randn(8, 8193, device=DEVICE)
    context_storage = torch.randint(0, 248320, (8, 8), dtype=torch.int64, device=DEVICE)
    contexts = context_storage[:, ::2]
    repeated_mask = torch.tensor(
        [False, False, False, True, False, False, True, False], device=DEVICE
    )
    watermarking = torch.tensor(
        [True, False, True, True, False, True, True, False], device=DEVICE
    )
    req_indices = torch.tensor([3, 1, 7, 0, 4, 2, 6, 5], device=DEVICE)
    temperatures = torch.ones(8, dtype=torch.float32, device=DEVICE)
    temperatures[2] = 0
    seeds = torch.arange(8, dtype=torch.int64, device=DEVICE) + 1000
    positions = torch.arange(8, dtype=torch.int64, device=DEVICE) + 100
    watermark_mask = (
        watermarking[req_indices] & (temperatures[req_indices] != 0) & ~repeated_mask
    )

    watermarked = philox_gumbel_sample(logits, contexts, 42)
    ordinary = gumbel_sample(
        logits,
        req_indices,
        temperatures,
        seeds,
        positions,
        apply_temperature=False,
        is_drafting=False,
        use_fp64=use_fp64,
    )
    expected = torch.where(watermark_mask, watermarked, ordinary)
    actual = philox_gumbel_sample(
        logits,
        contexts,
        42,
        skip_mask=~watermark_mask,
        expanded_idx_mapping=req_indices,
        temperatures=temperatures,
        seeds=seeds,
        positions=positions,
        use_fp64=use_fp64,
    )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="requires a CUDA-like or XPU accelerator",
)
def test_philox_mixed_draft_sampling_caches_unprocessed_logits():
    torch.manual_seed(0)
    num_rows, vocab_size, num_steps = 5, 4099, 3
    logits = torch.randn(num_rows, vocab_size, device=DEVICE, dtype=torch.float16)
    temperatures = torch.tensor([0.0, 0.3, 0.5, 1.0, 2.0], device=DEVICE)
    processed_logits = logits / torch.where(
        temperatures == 0, 1, temperatures
    ).unsqueeze(-1)
    contexts = torch.randint(0, vocab_size, (num_rows, 4), device=DEVICE)
    idx_mapping = torch.arange(num_rows, dtype=torch.int32, device=DEVICE)
    seeds = torch.arange(num_rows, dtype=torch.int64, device=DEVICE) + 10
    positions = torch.arange(num_rows, dtype=torch.int64, device=DEVICE) + 20
    # The skipped rows must divide by a temperature other than 1, or the
    # unprocessed logits the cache stores are the logits the sampler sees.
    # Row 0 keeps a greedy row in the skipped set.
    skip_mask = torch.tensor([True, True, False, False, True], device=DEVICE)
    cols = torch.arange(num_rows, dtype=torch.int32, device=DEVICE) % num_steps
    cache = torch.zeros(
        num_rows, num_steps, vocab_size + 1, dtype=logits.dtype, device=DEVICE
    )

    ordinary = gumbel_sample(
        logits,
        idx_mapping,
        temperatures,
        seeds,
        positions,
        apply_temperature=True,
        is_drafting=True,
        logits_cache=cache,
        logits_cache_col=cols,
    )
    watermarked = philox_gumbel_sample(processed_logits, contexts, 42)
    expected = torch.where(skip_mask, ordinary, watermarked)
    actual = (
        GumbelWatermarker(key=42, context_width=4)
        .sample(
            processed_logits,
            contexts,
            random_sampler=RandomSampler(
                expanded_idx_mapping=idx_mapping,
                temperatures=temperatures,
                seeds=seeds,
                positions=positions,
                is_drafting=True,
                logits_cache=cache,
                logits_cache_col=cols,
                logits_cache_source=logits,
            ),
            skip_mask=skip_mask,
        )
        .token_ids
    )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    stored = cache[torch.arange(num_rows, device=DEVICE), cols.long(), :vocab_size]
    assert torch.equal(stored.view(torch.int16), logits.view(torch.int16))
    assert not cache[:, :, -1].any()
