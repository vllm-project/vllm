# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Model Runner V2 Gumbel-max sampling kernel.

Accuracy: define a target categorical distribution as a non-negative int64
count tensor summing to N, turn it into logits (= log(count)), sample many
times with `gumbel_sample`, and check the empirical distribution matches.

The count tensor is deliberately heavy-tailed (one dominant token, the rest
~18 logits below). That tail is the sensitive part: the fp32 Gumbel noise must
reach ~18 to ever sample it. A flat distribution would keep every token within
a few logits of the top and would not exercise the noise tail at all.
"""

import math

import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip("CUDA required for Gumbel sampler tests", allow_module_level=True)

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
from vllm.v1.worker.gpu.sample.gumbel import (
    _uniform64_from_random53,
    gumbel_sample,
    murmur3_hash32,
)

DEVICE = current_platform.device_type
VOCAB_SIZE = 200_000
NUM_SAMPLES = 500_000
# Dominant token is exp(HEAD_LOG_GAP)x larger than the unit-count tail, so the
# tail sits ~HEAD_LOG_GAP logits below the top.
HEAD_LOG_GAP = 18.0
# 10-sigma band: a correct sampler effectively never trips it.
Z_TOLERANCE = 10.0


@triton.jit
def _murmur3_known_answer_kernel(
    seeds_ptr,
    positions_ptr,
    offsets_ptr,
    hashes_ptr,
    domain_hashes_ptr,
    numel: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    idx = tl.arange(0, BLOCK_SIZE)
    mask = idx < numel
    seed = tl.load(seeds_ptr + idx, mask=mask)
    pos = tl.load(positions_ptr + idx, mask=mask)
    offset = tl.load(offsets_ptr + idx, mask=mask)
    hash32 = murmur3_hash32(seed, pos, offset).to(tl.int64)
    domain_hash32 = murmur3_hash32(seed, pos, offset, domain=0x9E3779B9).to(tl.int64)
    tl.store(hashes_ptr + idx, hash32, mask=mask)
    tl.store(domain_hashes_ptr + idx, domain_hash32, mask=mask)


@triton.jit
def _uniform64_endpoint_kernel(
    random53_ptr,
    uniform_ptr,
    numel: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    idx = tl.arange(0, BLOCK_SIZE)
    mask = idx < numel
    random53 = tl.load(random53_ptr + idx, mask=mask).to(tl.uint64)
    tl.store(uniform_ptr + idx, _uniform64_from_random53(random53), mask=mask)


def test_murmur3_known_answers():
    seeds = torch.tensor(
        [0, 1, -1, 0x123456789ABCDEF, -(1 << 63), (1 << 63) - 1],
        dtype=torch.int64,
        device=DEVICE,
    )
    positions = torch.tensor(
        [0, 2, 17, 123456789, 1 << 30, (1 << 30) + 7],
        dtype=torch.int64,
        device=DEVICE,
    )
    offsets = torch.tensor(
        [0, 3, 1023, 199999, 4096, 0xFFFFFFFF],
        dtype=torch.int64,
        device=DEVICE,
    )
    hashes = torch.empty_like(seeds)
    domain_hashes = torch.empty_like(seeds)

    _murmur3_known_answer_kernel[(1,)](
        seeds,
        positions,
        offsets,
        hashes,
        domain_hashes,
        numel=seeds.numel(),
        BLOCK_SIZE=8,
    )

    assert hashes.tolist() == [
        0x8134CDF8,
        0x23B53F91,
        0xC8C13C14,
        0x5DDE974F,
        0xF1A9355B,
        0xD952F9AA,
    ]
    assert domain_hashes.tolist() == [
        0xD28AD962,
        0xE3AAF818,
        0xD223C51C,
        0x0547D2FE,
        0x3AED160F,
        0x49E8EA7F,
    ]


def test_uniform64_excludes_endpoints():
    random53 = torch.tensor([0, (1 << 53) - 1], dtype=torch.int64, device=DEVICE)
    uniform = torch.empty(2, dtype=torch.float64, device=DEVICE)

    _uniform64_endpoint_kernel[(1,)](
        random53,
        uniform,
        numel=random53.numel(),
        BLOCK_SIZE=2,
    )

    assert torch.isfinite(uniform).all()
    assert ((uniform > 0.0) & (uniform < 1.0)).all()
    assert uniform.tolist() == [2.0**-54, 1.0 - 2.0**-53]


def _make_heavy_tailed_counts(seed: int = 1234) -> torch.Tensor:
    """Non-negative int64 counts of shape [VOCAB_SIZE]; target prob = counts/N."""
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    counts = torch.randint(
        1, 4, (VOCAB_SIZE,), generator=gen, dtype=torch.int64, device=DEVICE
    )
    counts[0] = round(math.exp(HEAD_LOG_GAP))  # dominant token
    return counts


def _counts_to_logits(counts: torch.Tensor) -> torch.Tensor:
    # softmax(log(count)) == count / sum(count); count 0 -> logit -inf -> prob 0.
    return counts.double().log().to(torch.float32)


def _sample(
    logits_1d: torch.Tensor,
    num_samples: int,
    *,
    use_fp64: bool = False,
    temperature: float = 1.0,
    is_drafting: bool = False,
) -> torch.Tensor:
    """Sample `num_samples` tokens from one logit vector.

    Fixed seed with a distinct `pos` per sample gives independent draws; the
    logits are broadcast with a 0-stride view to avoid materializing
    [num_samples, vocab_size].
    """
    vocab_size = logits_1d.shape[0]
    logits = logits_1d.unsqueeze(0).expand(num_samples, vocab_size)
    idx_mapping = torch.zeros(num_samples, dtype=torch.int32, device=DEVICE)
    temp = torch.tensor([temperature], dtype=torch.float32, device=DEVICE)
    seed = torch.tensor([0xABCD], dtype=torch.int64, device=DEVICE)
    pos = torch.arange(num_samples, dtype=torch.int64, device=DEVICE)
    return gumbel_sample(
        logits,
        idx_mapping,
        temp,
        seed,
        pos,
        apply_temperature=True,
        is_drafting=is_drafting,
        use_fp64=use_fp64,
    )


def _z_score(observed: int, expected: float, num_trials: int) -> float:
    p = expected / num_trials
    return (observed - expected) / math.sqrt(num_trials * p * (1 - p))


def _sample_histogram(
    logits_1d: torch.Tensor,
    num_samples: int,
    *,
    chunk: int = 1_000_000,
    is_drafting: bool = False,
) -> torch.Tensor:
    """Histogram of `num_samples` draws, accumulated in chunks.

    Chunking keeps the kernel's per-sample scratch ([chunk, num_blocks]) bounded
    so a large sample count does not blow up memory.
    """
    vocab_size = logits_1d.shape[0]
    hist = torch.zeros(vocab_size, dtype=torch.float64, device=DEVICE)
    for start in range(0, num_samples, chunk):
        size = min(chunk, num_samples - start)
        logits = logits_1d.unsqueeze(0).expand(size, vocab_size)
        idx_mapping = torch.zeros(size, dtype=torch.int32, device=DEVICE)
        temp = torch.tensor([1.0], dtype=torch.float32, device=DEVICE)
        seed = torch.tensor([0xABCD], dtype=torch.int64, device=DEVICE)
        pos = torch.arange(start, start + size, dtype=torch.int64, device=DEVICE)
        out = gumbel_sample(
            logits,
            idx_mapping,
            temp,
            seed,
            pos,
            apply_temperature=True,
            is_drafting=is_drafting,
        )
        hist += torch.bincount(out, minlength=vocab_size).double()
    return hist


# ----------------------------- Accuracy ------------------------------------


@pytest.mark.parametrize("use_fp64", [False, True])
def test_sampling_matches_target_distribution(use_fp64: bool):
    counts = _make_heavy_tailed_counts()
    total = counts.sum().item()
    logits = _counts_to_logits(counts)

    sampled = _sample(logits, NUM_SAMPLES, use_fp64=use_fp64)
    assert sampled.min() >= 0 and sampled.max() < VOCAB_SIZE

    # The dominant token (index 0) and the aggregate tail are the two
    # statistically resolvable bins (individual tail tokens are far below the
    # ~5/N detectability floor). The tail mass is small but well above noise,
    # and it lives beyond the fp32 Gumbel cap -- the regime sensitive to noise
    # precision -- so matching it is the meaningful check.
    tail_prob = (total - counts[0].item()) / total
    tail_count = (sampled != 0).sum().item()
    z = _z_score(tail_count, NUM_SAMPLES * tail_prob, NUM_SAMPLES)
    assert abs(z) < Z_TOLERANCE, (
        f"sampled tail mass {tail_count / NUM_SAMPLES:.3e} != target "
        f"{tail_prob:.3e} (z={z:.2f})"
    )


def test_full_vocab_distribution_fidelity():
    """The sampled distribution matches the target across the WHOLE vocab.

    A near-flat count tensor makes every one of the 200K bins individually
    measurable. With ~20 samples/bin, a goodness-of-fit over all bins checks
    that no part of the vocab is over- or under-represented (the heavy-tailed
    test above only resolves head vs aggregate tail). Empirically the fp32
    sampler is as faithful here as torch.multinomial; the residual error is the
    multinomial sampling-noise floor, not the kernel.
    """
    gen = torch.Generator(device=DEVICE).manual_seed(2024)
    counts = torch.randint(
        500, 1500, (VOCAB_SIZE,), generator=gen, dtype=torch.int64, device=DEVICE
    )
    total = counts.sum().item()
    logits = _counts_to_logits(counts)

    num_samples = 4_000_000
    hist = _sample_histogram(logits, num_samples)

    # Diversity: essentially every token must be reachable (no starved region).
    coverage = (hist > 0).sum().item() / VOCAB_SIZE
    assert coverage > 0.99, f"only {coverage:.4f} of the vocab was ever sampled"

    # Goodness-of-fit across all bins (each has expected count >= ~10).
    expected = (counts.double() / total) * num_samples
    chi2 = (((hist - expected) ** 2) / expected).sum().item()
    df = VOCAB_SIZE - 1
    assert chi2 < df + 10 * math.sqrt(2 * df), f"chi2={chi2:.0f}, df={df}"


# --------------------------- Noise streams ---------------------------------


def test_drafting_uses_a_separate_noise_stream():
    """is_drafting salts the RNG position: same inputs, different draws.

    The draft proposal and the residual resample after a rejection must be
    independent. They key noise by the same (seed, pos), so only the salt keeps
    them apart -- without it the resample inherits the very noise vector that
    picked the rejected proposal. See test_stochastic_rejection_sample in
    tests/v1/spec_decode/test_rejection_sampler_utils.py for the distributional
    consequence.

    Salting the position must not distort the draw either, so both streams are
    checked against the target's far-tail mass, which sits HEAD_LOG_GAP logits
    below the head -- the regime where fp32 Gumbel precision matters.
    """
    counts = _make_heavy_tailed_counts()
    total = counts.sum().item()
    logits = _counts_to_logits(counts)
    tail_prob = (total - counts[0].item()) / total

    target = _sample(logits, NUM_SAMPLES, is_drafting=False)
    draft = _sample(logits, NUM_SAMPLES, is_drafting=True)

    # The head dominates, so the streams agree on most draws by construction.
    # Compare instead which draws leave the head: shared noise makes that
    # identical, independent noise makes them differ on ~2p(1-p) of draws.
    target_tail = target != 0
    draft_tail = draft != 0
    disagree = (target_tail != draft_tail).double().mean().item()
    assert disagree > tail_prob, (
        f"streams leave the head on the same draws ({disagree:.3e} disagreement "
        f"vs tail mass {tail_prob:.3e}); the draft salt is not taking effect"
    )

    # Both streams must still reproduce the target's tail mass.
    for name, tail in (("target", target_tail), ("draft", draft_tail)):
        tail_count = tail.sum().item()
        z = _z_score(tail_count, NUM_SAMPLES * tail_prob, NUM_SAMPLES)
        assert abs(z) < Z_TOLERANCE, (
            f"{name} tail mass {tail_count / NUM_SAMPLES:.3e} != "
            f"{tail_prob:.3e} (z={z:.2f})"
        )

    # The draft stream is reproducible.
    assert torch.equal(draft, _sample(logits, NUM_SAMPLES, is_drafting=True))


# ----------------------------- Edge cases ----------------------------------


def test_greedy_temperature_zero_returns_argmax():
    """Temperature == 0 skips Gumbel noise and returns the exact argmax."""
    torch.manual_seed(0)
    num_reqs = 128
    logits = torch.randn(num_reqs, VOCAB_SIZE, device=DEVICE, dtype=torch.float32)
    idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device=DEVICE)
    temp = torch.zeros(num_reqs, dtype=torch.float32, device=DEVICE)
    seed = torch.arange(num_reqs, dtype=torch.int64, device=DEVICE)
    pos = torch.arange(num_reqs, dtype=torch.int64, device=DEVICE)

    sampled = gumbel_sample(
        logits, idx_mapping, temp, seed, pos, apply_temperature=True, is_drafting=False
    )
    assert torch.equal(sampled, logits.argmax(dim=-1))


def test_zero_count_tokens_are_never_sampled():
    """Count 0 -> -inf logit -> probability 0; must never be selected."""
    counts = _make_heavy_tailed_counts(seed=7)
    zeroed = torch.arange(1, VOCAB_SIZE, 2, device=DEVICE)  # odd indices (not head)
    counts[zeroed] = 0
    logits = _counts_to_logits(counts)

    sampled = _sample(logits, NUM_SAMPLES)
    assert sampled.min() >= 0 and sampled.max() < VOCAB_SIZE
    assert not torch.isin(sampled, zeroed).any(), "sampled a zero-probability token"


def test_single_nonzero_token_is_always_sampled():
    """A lone finite logit must win every draw, regardless of its index."""
    counts = torch.zeros(VOCAB_SIZE, dtype=torch.int64, device=DEVICE)
    counts[123_456] = 1000
    logits = _counts_to_logits(counts)

    sampled = _sample(logits, 10_000)
    assert (sampled == 123_456).all()


@pytest.mark.parametrize("vocab_size", [1, 999, 1024, 4097])
def test_vocab_size_not_multiple_of_block(vocab_size: int):
    """Per-block tail masking for non-block-aligned vocab; all bins measurable."""
    gen = torch.Generator(device=DEVICE).manual_seed(vocab_size)
    counts = torch.randint(
        20, 200, (vocab_size,), generator=gen, dtype=torch.int64, device=DEVICE
    )
    total = counts.sum().item()
    logits = _counts_to_logits(counts)
    num_samples = max(40 * vocab_size, 50_000)

    sampled = _sample(logits, num_samples)
    assert sampled.min() >= 0 and sampled.max() < vocab_size

    observed = torch.bincount(sampled, minlength=vocab_size).double()
    expected = (counts.double() / total) * num_samples
    chi2 = (((observed - expected) ** 2) / expected).sum().item()
    df = vocab_size - 1
    if df >= 1:
        assert chi2 < df + 10 * math.sqrt(2 * df), f"chi2={chi2:.1f}, df={df}"


# ----------------------------- Logits cache --------------------------------


def _float_bits(t: torch.Tensor) -> torch.Tensor:
    """Reinterpret floats as same-width ints, so equality is truly bitwise."""
    int_dtype = torch.int32 if t.dtype == torch.float32 else torch.int16
    return t.view(int_dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("per_token_col", [False, True])
def test_logits_cache_stores_input_logits_bitwise(
    dtype: torch.dtype, per_token_col: bool
):
    """`logits_cache` must receive the input logits, pre-temperature and bit-exact.

    The cache is kept in the head's dtype, which is only lossless because the
    stored value is the input logit itself. Storing `logit / temp` instead would
    generally not be representable there, and the rejection sampler -- which
    divides by the same temperature on load -- would then verify against a `q`
    the draft never sampled from. Temperatures 0.0 and 1.0 are included because
    both make the divide a no-op and would mask such a bug.

    Both column-addressing modes are covered: a 0-d column (one draft step per
    call, as MTP/EAGLE do) and a [num_tokens] column (as DFlash does, sampling
    every step in one call).
    """
    torch.manual_seed(0)
    num_reqs, vocab_size, num_steps = 8, 4099, 3
    logits = torch.randn(num_reqs, vocab_size, device=DEVICE, dtype=dtype)
    idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device=DEVICE)
    temp = torch.tensor(
        [0.0, 0.1, 0.5, 1.0, 1.5, 2.0, 0.7, 1.0], dtype=torch.float32, device=DEVICE
    )
    seed = torch.arange(num_reqs, dtype=torch.int64, device=DEVICE)
    pos = torch.arange(num_reqs, dtype=torch.int64, device=DEVICE)

    cache = torch.zeros(num_reqs, num_steps, vocab_size, device=DEVICE, dtype=dtype)
    if per_token_col:
        # Each token lands in its own column, cycling through the steps.
        cols = torch.arange(num_reqs, dtype=torch.int32, device=DEVICE) % num_steps
    else:
        cols = torch.tensor(1, dtype=torch.int32, device=DEVICE)

    gumbel_sample(
        logits,
        idx_mapping,
        temp,
        seed,
        pos,
        apply_temperature=True,
        is_drafting=True,
        logits_cache=cache,
        logits_cache_col=cols,
    )

    if per_token_col:
        stored = cache[torch.arange(num_reqs, device=DEVICE), cols.long()]
    else:
        stored = cache[:, 1]
        # Untouched columns must stay untouched.
        assert not cache[:, 0].any() and not cache[:, 2].any()
    assert torch.equal(_float_bits(stored), _float_bits(logits)), (
        "cached logits differ from the input logits"
    )


@pytest.mark.parametrize("extra_cache_cols", [0, 1])
def test_logits_cache_columns_stay_separate_across_steps(extra_cache_cols: int):
    """Each drafting step must land in its own cache column.

    `extra_cache_cols=1` is the shape a draft produces when it adds an
    input-only mask/noise row to its embedding table but keeps a full-width
    output head: N-wide logits cached into N+1-wide rows. Striding cache
    columns by the logits width instead of the cache's own row width leaves
    step 0 correct and silently misaligns every step after it.
    """
    torch.manual_seed(0)
    num_reqs, vocab_size, num_steps = 4, 1031, 3
    idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device=DEVICE)
    temp = torch.ones(num_reqs, dtype=torch.float32, device=DEVICE)
    seed = torch.arange(num_reqs, dtype=torch.int64, device=DEVICE)
    pos = torch.arange(num_reqs, dtype=torch.int64, device=DEVICE)

    cache = torch.zeros(
        num_reqs, num_steps, vocab_size + extra_cache_cols, device=DEVICE
    )
    cols = torch.arange(num_steps, dtype=torch.int32, device=DEVICE)
    per_step = [
        torch.randn(num_reqs, vocab_size, device=DEVICE) for _ in range(num_steps)
    ]

    for step, logits in enumerate(per_step):
        gumbel_sample(
            logits,
            idx_mapping,
            temp,
            seed,
            pos,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=cache,
            logits_cache_col=cols[step],
        )

    for step, logits in enumerate(per_step):
        stored = cache[:, step, :vocab_size]
        assert torch.equal(_float_bits(stored), _float_bits(logits)), (
            f"step {step} was overwritten by a later step"
        )
    # Columns past the sampled width belong to no step and stay untouched.
    assert not cache[:, :, vocab_size:].any()


def test_logits_cache_narrower_than_logits_is_rejected():
    """A cache too narrow to hold a step would silently drop its tail."""
    num_reqs, vocab_size, num_steps = 2, 64, 3
    logits = torch.randn(num_reqs, vocab_size, device=DEVICE)
    idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device=DEVICE)
    temp = torch.ones(num_reqs, dtype=torch.float32, device=DEVICE)
    seed = torch.zeros(num_reqs, dtype=torch.int64, device=DEVICE)
    pos = torch.arange(num_reqs, dtype=torch.int64, device=DEVICE)
    cache = torch.zeros(num_reqs, num_steps, vocab_size - 1, device=DEVICE)

    with pytest.raises(AssertionError, match="narrower"):
        gumbel_sample(
            logits,
            idx_mapping,
            temp,
            seed,
            pos,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=cache,
            logits_cache_col=torch.tensor(0, dtype=torch.int32, device=DEVICE),
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("use_fp64", [False, True], ids=["fp32", "fp64"])
@pytest.mark.parametrize("sharded_cache", [False, True])
@pytest.mark.parametrize("per_token_col", [False, True])
def test_reduced_vocab_matches_dense_sampling_and_cache(
    dtype: torch.dtype, use_fp64: bool, sharded_cache: bool, per_token_col: bool
):
    """Mapping preserves target-keyed noise, ties, and verifier-cache contents."""
    torch.manual_seed(42)
    num_tokens, draft_vocab, target_vocab = 8, 1031, 4099
    # Unordered, excludes target id zero, and crosses sampler block boundaries.
    mapping = torch.randperm(target_vocab - 1, device=DEVICE)[:draft_vocab] + 1
    logits = torch.randn(num_tokens, draft_vocab + 1, device=DEVICE, dtype=dtype)[:, 1:]
    logits[0].zero_()
    logits[1].fill_(float("-inf"))
    logits[2, 0] = logits[2, -1] = float("nan")
    logits[3].zero_()
    logits[4, 0] = logits[4, -1] = float("inf")
    idx_mapping = torch.tensor([7, 2, -1, 5, 0, 4, 6, 1], device=DEVICE)
    temperature = torch.tensor([0.7, 1.0, 0.0, 1.5, 0.5, 0.0, 2.0, 0.0], device=DEVICE)
    seeds = torch.arange(8, device=DEVICE, dtype=torch.int64) + 2026
    positions = torch.arange(num_tokens, device=DEVICE, dtype=torch.int64) + 17
    row_mapping = None
    num_rows = 8
    if sharded_cache:
        row_mapping = torch.tensor([2, -1, 0, 3, -1, 1, -1, 4], device=DEVICE)
        num_rows = 5
    cache = torch.full(
        (num_rows, 3, target_vocab), float("-inf"), device=DEVICE, dtype=dtype
    )
    dense_cache = cache.clone()
    dense_logits = torch.full(
        (num_tokens, target_vocab), float("-inf"), device=DEVICE, dtype=dtype
    )
    dense_logits.index_copy_(1, mapping, logits)
    cols = torch.tensor(1, dtype=torch.int32, device=DEVICE)
    if per_token_col:
        cols = torch.arange(num_tokens, dtype=torch.int32, device=DEVICE) % 3
    kwargs = dict(
        apply_temperature=True,
        is_drafting=True,
        logits_cache_col=cols,
        logits_cache_row_mapping=row_mapping,
        use_fp64=use_fp64,
    )
    expected = gumbel_sample(
        dense_logits,
        idx_mapping,
        temperature,
        seeds,
        positions,
        logits_cache=dense_cache,
        **kwargs,
    )
    sampled = gumbel_sample(
        logits,
        idx_mapping,
        temperature,
        seeds,
        positions,
        logits_cache=cache,
        vocab_mapping=mapping,
        **kwargs,
    )
    assert torch.equal(sampled, expected)
    assert torch.equal(_float_bits(cache), _float_bits(dense_cache))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("vocab", [1000, 4096, 4097, 129280])
def test_greedy_argmax_matches_torch(dtype, vocab):
    """Random rows, cross-block ties, NaN/inf, masked tails and strided rows."""
    logits = torch.randn(64, vocab + 1, device=DEVICE, dtype=dtype)[:, 1:]
    logits[0].zero_()
    logits[1].fill_(float("-inf"))
    logits[2, [5, -1]] = float("inf")
    logits[3, [5, -1]] = float("nan")
    logits[4].fill_(float("-inf"))
    logits[4, -1] = 1
    logits[5].round_().clamp_(max=2)
    logits[5, :4096].clamp_(max=1)
    # NaN is treated as -inf, as in the rejection sampler.
    expected = logits.masked_fill(logits.isnan(), float("-inf")).argmax(-1)
    torch.testing.assert_close(greedy_argmax(logits), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gumbel_combine_preserves_first_nan_and_maximum(dtype):
    """Combining block partials preserves argmax/gather's tie and NaN ordering."""
    from vllm.v1.worker.gpu.sample.gumbel import _gumbel_combine_kernel

    # Padded rows exercise strides; 197 blocks exercise the masked reduction tail.
    maxima = torch.randn(6, 211, dtype=dtype, device=DEVICE)[:, :197]
    maxima[0].fill_(-torch.inf)
    maxima[1].fill_(1)
    maxima[2, 7] = maxima[2, 9] = torch.nan
    maxima[3, 5] = maxima[3, 6] = torch.inf
    maxima[4].fill_(-torch.inf)
    maxima[4, 196] = 0
    token_ids = torch.arange(197, dtype=torch.int64, device=DEVICE).expand(6, -1)
    sampled = torch.empty(6, dtype=torch.int64, device=DEVICE)

    _gumbel_combine_kernel[(6,)](
        token_ids,
        token_ids.stride(0),
        maxima,
        maxima.stride(0),
        sampled,
        197,
        PADDED_NUM_BLOCKS=256,
    )

    expected = token_ids.gather(1, maxima.argmax(-1, keepdim=True)).view(-1)
    assert torch.equal(sampled, expected)
