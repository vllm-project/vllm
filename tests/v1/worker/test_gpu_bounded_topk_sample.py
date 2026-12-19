# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not current_platform.is_rocm():
    pytest.skip("ROCm AITER topk_select required", allow_module_level=True)

from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.sample.topk_sample import (
    bounded_topk_available,
    bounded_topk_sample,
)
from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton

if not bounded_topk_available():
    pytest.skip("AITER topk_select unavailable", allow_module_level=True)

DEVICE = current_platform.device_type
VOCAB_SIZE = 257


def _inputs(num_rows: int, vocab_size: int = VOCAB_SIZE):
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    logits = torch.randn(num_rows, vocab_size, device=DEVICE, generator=generator) * 3
    mapping = torch.arange(num_rows, device=DEVICE, dtype=torch.int32)
    seeds = torch.full((num_rows,), -123456789, device=DEVICE, dtype=torch.int64)
    pos = torch.arange(num_rows, device=DEVICE, dtype=torch.int64) + 100
    return logits, mapping, seeds, pos


def _reference_sample(logits, mapping, top_k, top_p, temperature, seeds, pos):
    scaled = logits.clone()
    expanded_temperature = temperature[mapping]
    scale = (expanded_temperature != 0.0) & (expanded_temperature != 1.0)
    scaled[scale] /= expanded_temperature[scale, None]
    expanded_top_p = top_p[mapping]
    masked = apply_top_k_top_p_triton(
        scaled,
        top_k[mapping],
        expanded_top_p if torch.any(expanded_top_p != 1.0) else None,
    )
    return gumbel_sample(
        masked,
        mapping,
        temperature,
        seeds,
        pos,
        apply_temperature=False,
        is_drafting=False,
    )


def _bounded_sample(logits, mapping, top_k, top_p, temperature, seeds, pos):
    return bounded_topk_sample(
        logits,
        int(top_k.max()),
        mapping,
        top_k,
        top_p if torch.any(top_p != 1.0) else None,
        temperature,
        seeds,
        pos,
        scale_logits=bool(torch.any((temperature != 0.0) & (temperature != 1.0))),
    )


@pytest.mark.parametrize("top_k,top_p", [(1, 0.2), (3, 0.5), (64, 1.0), (128, 0.9)])
@pytest.mark.parametrize("temperature", [0.0, 0.7, 1.0])
def test_matches_existing_sampler(top_k, top_p, temperature):
    logits, mapping, seeds, pos = _inputs(64)
    k = torch.full((64,), top_k, device=DEVICE, dtype=torch.int32)
    p = torch.full((64,), top_p, device=DEVICE)
    t = torch.full((64,), temperature, device=DEVICE)

    expected = _reference_sample(logits, mapping, k, p, t, seeds, pos)
    actual = _bounded_sample(logits, mapping, k, p, t, seeds, pos)

    assert torch.equal(actual, expected)


def test_mixed_requests_and_tied_logits_match_existing_sampler():
    logits, _, seeds, pos = _inputs(64, vocab_size=64)
    logits[:, [12, 3, 7, 1]] = 4.0
    mapping = (torch.arange(64, device=DEVICE, dtype=torch.int32) % 4).contiguous()
    seeds = seeds[:4].contiguous()
    k = torch.tensor([1, 4, 8, 16], device=DEVICE, dtype=torch.int32)
    p = torch.tensor([1.0, 0.5, 0.01, 0.8], device=DEVICE)
    t = torch.tensor([0.0, 1.0, 0.7, 1.0], device=DEVICE)

    expected = _reference_sample(logits, mapping, k, p, t, seeds, pos)
    actual = _bounded_sample(logits, mapping, k, p, t, seeds, pos)

    assert torch.equal(actual, expected)


def test_temperature_applies_before_top_k_tie_break():
    logits = torch.tensor([[0.104900114, 0.10490012, -1.0, -2.0]], device=DEVICE)
    mapping = torch.zeros(1, device=DEVICE, dtype=torch.int32)
    k = torch.ones(1, device=DEVICE, dtype=torch.int32)
    p = torch.ones(1, device=DEVICE)
    t = torch.full((1,), 0.7, device=DEVICE)
    seeds = torch.zeros(1, device=DEVICE, dtype=torch.int64)
    pos = torch.zeros(1, device=DEVICE, dtype=torch.int64)

    expected = _reference_sample(logits, mapping, k, p, t, seeds, pos)
    actual = _bounded_sample(logits, mapping, k, p, t, seeds, pos)

    assert expected.item() == 0
    assert torch.equal(actual, expected)


def test_exceptional_logits_match_existing_sampler():
    logits = torch.tensor(
        [
            [float("nan"), 1.0, 2.0, 3.0],
            [float("nan"), 1.0, 2.0, 3.0],
            [float("-inf"), float("-inf"), float("-inf"), float("-inf")],
            [float("inf"), 2.0, float("inf"), 1.0],
        ],
        device=DEVICE,
    )
    mapping = torch.arange(4, device=DEVICE, dtype=torch.int32)
    k = torch.tensor([1, 4, 4, 4], device=DEVICE, dtype=torch.int32)
    p = torch.tensor([1.0, 0.9, 0.9, 0.9], device=DEVICE)
    t = torch.tensor([0.0, 1.0, 1.0, 1.0], device=DEVICE)
    seeds = torch.zeros(4, device=DEVICE, dtype=torch.int64)
    pos = torch.arange(4, device=DEVICE)

    expected = _reference_sample(logits, mapping, k, p, t, seeds, pos)
    actual = _bounded_sample(logits, mapping, k, p, t, seeds, pos)

    assert torch.equal(actual, expected)


def test_empirical_distribution_matches_existing_sampler():
    num_draws = 32768
    logits = torch.tensor(
        [3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0], device=DEVICE
    ).repeat(num_draws, 1)
    mapping = torch.zeros(num_draws, device=DEVICE, dtype=torch.int32)
    k = torch.tensor([4], device=DEVICE, dtype=torch.int32)
    p = torch.tensor([0.9], device=DEVICE)
    t = torch.tensor([0.7], device=DEVICE)
    seeds = torch.tensor([987654321], device=DEVICE)
    pos = torch.arange(num_draws, device=DEVICE)

    scaled = logits[:1] / t
    masked = apply_top_k_top_p_triton(scaled, k, p)
    expected = masked.softmax(dim=-1)[0]
    sampled = _bounded_sample(logits, mapping, k, p, t, seeds, pos)
    empirical = torch.bincount(sampled, minlength=logits.shape[-1]) / num_draws

    torch.testing.assert_close(empirical, expected, atol=0.01, rtol=0.0)
