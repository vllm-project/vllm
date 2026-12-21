# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for request-slot strides and bounds in the Gumbel sampler."""

import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip(
        "CUDA required for Gumbel sampler validation tests", allow_module_level=True
    )

from vllm.v1.worker.gpu.sample.gumbel import (  # noqa: E402
    apply_temperature,
    gumbel_sample,
)

DEVICE = current_platform.device_type
NUM_TOKENS = 8
VOCAB_SIZE = 1024
NUM_REQS = 4


def _make_inputs():
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    logits = torch.randn(
        NUM_TOKENS, VOCAB_SIZE, device=DEVICE, dtype=torch.float32, generator=generator
    )
    expanded_idx_mapping = torch.tensor(
        [0, 1, 2, 3, 0, 1, 2, 3], device=DEVICE, dtype=torch.int64
    )
    temperature = torch.tensor(
        [0.7, 1.3, 0.0, 2.0], device=DEVICE, dtype=torch.float32
    )
    seed = torch.tensor([11, 22, 33, 44], device=DEVICE, dtype=torch.int64)
    pos = torch.arange(NUM_TOKENS, device=DEVICE, dtype=torch.int64)
    return logits, expanded_idx_mapping, temperature, seed, pos


def test_apply_temperature_accepts_strided_temperature():
    """A strided temperature view with the same values must scale like a copy."""
    logits, expanded_idx_mapping, temperature, _, _ = _make_inputs()
    backing = torch.tensor(
        [0.7, -99.0, 1.3, -99.0, 0.0, -99.0, 2.0, -99.0],
        device=DEVICE,
        dtype=torch.float32,
    )
    strided = backing[::2]
    assert not strided.is_contiguous()

    strided_logits = logits.clone()
    apply_temperature(strided_logits, expanded_idx_mapping, strided)
    contiguous_logits = logits.clone()
    apply_temperature(contiguous_logits, expanded_idx_mapping, temperature)

    assert torch.equal(strided_logits, contiguous_logits)


def test_gumbel_sample_accepts_strided_temperature():
    """Tokens must not change when temperature is a non-contiguous view."""
    logits, expanded_idx_mapping, temperature, seed, pos = _make_inputs()
    backing = torch.tensor(
        [0.7, -99.0, 1.3, -99.0, 0.0, -99.0, 2.0, -99.0],
        device=DEVICE,
        dtype=torch.float32,
    )
    strided = backing[::2]

    strided_tokens = gumbel_sample(
        logits, expanded_idx_mapping, strided, seed, pos, True, False
    )
    contiguous_tokens = gumbel_sample(
        logits.clone(), expanded_idx_mapping, temperature, seed, pos, True, False
    )

    assert torch.equal(strided_tokens, contiguous_tokens)


def test_gumbel_sample_accepts_strided_seed():
    """The noise stream must not change when seed is a non-contiguous view."""
    logits, expanded_idx_mapping, temperature, seed, pos = _make_inputs()
    backing = torch.tensor(
        [11, -1, 22, -1, 33, -1, 44, -1], device=DEVICE, dtype=torch.int64
    )
    strided = backing[::2]
    assert not strided.is_contiguous()

    strided_tokens = gumbel_sample(
        logits, expanded_idx_mapping, temperature, strided, pos, True, False
    )
    contiguous_tokens = gumbel_sample(
        logits.clone(), expanded_idx_mapping, temperature, seed, pos, True, False
    )

    assert torch.equal(strided_tokens, contiguous_tokens)


def test_apply_temperature_rejects_out_of_range_slot():
    """An expanded_idx_mapping value past the request-state arrays is rejected."""
    logits, expanded_idx_mapping, temperature, _, _ = _make_inputs()
    # Slots only hold NUM_REQS entries; slot 4 currently reads past temperature.
    backing = torch.tensor(
        [0.7, 1.3, 0.0, 2.0, 3.0], device=DEVICE, dtype=torch.float32
    )
    temperature = backing[:NUM_REQS]
    out_of_range = expanded_idx_mapping.clone()
    out_of_range[3] = NUM_REQS

    before = logits.clone()
    with pytest.raises(ValueError, match="expanded_idx_mapping"):
        apply_temperature(logits, out_of_range, temperature)
    assert torch.equal(logits, before)

    negative = expanded_idx_mapping.clone()
    negative[3] = -1
    with pytest.raises(ValueError, match="expanded_idx_mapping"):
        apply_temperature(logits, negative, temperature)


def test_apply_temperature_rejects_mapping_length_mismatch():
    logits, expanded_idx_mapping, temperature, _, _ = _make_inputs()
    with pytest.raises(ValueError, match="expanded_idx_mapping"):
        apply_temperature(logits, expanded_idx_mapping[:-1], temperature)


def test_gumbel_sample_rejects_out_of_range_slot():
    """Slot 4 is outside temperature/seed and must fail before the kernel runs."""
    logits, _, temperature, seed, pos = _make_inputs()
    out_of_range = torch.tensor(
        [0, 1, 2, NUM_REQS, 0, 1, 2, 3], device=DEVICE, dtype=torch.int64
    )
    with pytest.raises(ValueError, match="expanded_idx_mapping"):
        gumbel_sample(
            logits, out_of_range, temperature, seed, pos, True, False
        )

    # temperature is longer than seed: slot 4 must still be rejected.
    with pytest.raises(ValueError, match="expanded_idx_mapping"):
        gumbel_sample(
            logits,
            out_of_range,
            torch.ones(NUM_REQS + 1, device=DEVICE),
            seed,
            pos,
            True,
            False,
        )


def test_gumbel_sample_allows_invalid_negative_slot():
    """-1 marks tokens without a live request and must return the row argmax."""
    logits, expanded_idx_mapping, temperature, seed, pos = _make_inputs()
    invalid = expanded_idx_mapping.clone()
    invalid[3] = -1
    tokens = gumbel_sample(logits, invalid, temperature, seed, pos, True, False)
    assert int(tokens[3]) == int(torch.argmax(logits[3]))


def test_gumbel_sample_rejects_mapping_and_pos_length_mismatch():
    logits, expanded_idx_mapping, temperature, seed, pos = _make_inputs()
    with pytest.raises(ValueError, match="expanded_idx_mapping"):
        gumbel_sample(
            logits, expanded_idx_mapping[:-1], temperature, seed, pos, True, False
        )
    with pytest.raises(ValueError, match="pos"):
        gumbel_sample(
            logits, expanded_idx_mapping, temperature, seed, pos[:-1], True, False
        )


def test_gumbel_sample_rejects_bad_cache_col():
    """A short, out-of-range, or missing logits_cache_col must be rejected."""
    logits, expanded_idx_mapping, temperature, seed, pos = _make_inputs()
    cache = torch.zeros(NUM_REQS, 2, VOCAB_SIZE, device=DEVICE, dtype=torch.float32)

    with pytest.raises(ValueError, match="logits_cache_col"):
        gumbel_sample(
            logits,
            expanded_idx_mapping,
            temperature,
            seed,
            pos,
            True,
            False,
            logits_cache=cache,
            logits_cache_col=torch.zeros(1, device=DEVICE, dtype=torch.int32),
        )

    with pytest.raises(ValueError, match="logits_cache_col"):
        gumbel_sample(
            logits,
            expanded_idx_mapping,
            temperature,
            seed,
            pos,
            True,
            False,
            logits_cache=cache,
            logits_cache_col=torch.full(
                (NUM_TOKENS,), 2, device=DEVICE, dtype=torch.int32
            ),
        )

    with pytest.raises(ValueError, match="logits_cache_col"):
        gumbel_sample(
            logits,
            expanded_idx_mapping,
            temperature,
            seed,
            pos,
            True,
            False,
            logits_cache=cache,
        )


def test_gumbel_sample_rejects_cache_row_out_of_range():
    """A cache slot past the cache row count (or mapping) must be rejected."""
    logits, expanded_idx_mapping, temperature, seed, pos = _make_inputs()
    cache = torch.zeros(NUM_REQS, 2, VOCAB_SIZE, device=DEVICE, dtype=torch.float32)
    scalar_col = torch.tensor(0, device=DEVICE, dtype=torch.int32)

    out_of_range = expanded_idx_mapping.clone()
    out_of_range[3] = NUM_REQS
    with pytest.raises(ValueError, match="expanded_idx_mapping"):
        gumbel_sample(
            logits,
            out_of_range,
            temperature,
            seed,
            pos,
            True,
            False,
            logits_cache=cache,
            logits_cache_col=scalar_col,
        )

    short_mapping = torch.zeros(NUM_REQS - 2, device=DEVICE, dtype=torch.int64)
    with pytest.raises(ValueError, match="expanded_idx_mapping"):
        gumbel_sample(
            logits,
            expanded_idx_mapping,
            temperature,
            seed,
            pos,
            True,
            False,
            logits_cache=cache,
            logits_cache_col=scalar_col,
            logits_cache_row_mapping=short_mapping,
        )

    bad_mapping = torch.tensor([0, 1, 2, NUM_REQS], device=DEVICE, dtype=torch.int64)
    with pytest.raises(ValueError, match="logits_cache_row_mapping"):
        gumbel_sample(
            logits,
            expanded_idx_mapping,
            temperature,
            seed,
            pos,
            True,
            False,
            logits_cache=cache,
            logits_cache_col=scalar_col,
            logits_cache_row_mapping=bad_mapping,
        )
