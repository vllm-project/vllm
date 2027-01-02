# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not current_platform.is_cuda_alike():
    pytest.skip("CUDA required for the SynthID-Text kernel", allow_module_level=True)

from tests.model_executor.test_watermark_sample_warmup import make_warmup_worker
from vllm.config.watermarking import WatermarkConfig
from vllm.model_executor.warmup.watermark_sample_warmup import watermark_sample_warmup
from vllm.v1.watermarking.prfs import PhiloxPRF
from vllm.v1.watermarking.synthid_text import synthid_text_logits
from vllm.v1.watermarking.watermarker import RandomSampler
from vllm.v1.worker.gpu.sample.gumbel import _gumbel_combine_kernel, gumbel_sample
from vllm.v1.worker.gpu.sample.synthid_text import (
    _log_multiplier_kernel,
    _row_max_kernel,
    _synthid_text_kernel,
    synthid_text_sample,
)

DEVICE = current_platform.device_type
KEY = 0x0123_4567_89AB_CDEF
NUM_ROWS = 8


def _batch(vocab_size: int, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    logits = torch.randn(NUM_ROWS, vocab_size, device=DEVICE) * 4
    for row in (2, 5):
        kth = logits[row].topk(20).values[-1]
        logits[row] = logits[row].masked_fill(logits[row] < kth, float("-inf"))
    temperatures = torch.ones(NUM_ROWS, device=DEVICE)
    temperatures[6] = 0
    return {
        "logits": logits.to(dtype),
        "contexts": torch.randint(0, vocab_size, (NUM_ROWS, 4), device=DEVICE),
        "skip_mask": torch.tensor(
            [False, True, False, False, True, False, True, False], device=DEVICE
        ),
        "expanded_idx_mapping": torch.tensor([3, 1, 7, 0, 4, 2, 6, 5], device=DEVICE),
        "temperatures": temperatures,
        "seeds": torch.arange(NUM_ROWS, device=DEVICE) + 1000,
        "positions": torch.arange(NUM_ROWS, device=DEVICE) + 100,
    }


def _sample(batch: dict[str, torch.Tensor], depth: int, use_fp64: bool = False):
    return synthid_text_sample(key=KEY, depth=depth, use_fp64=use_fp64, **batch)


@pytest.mark.parametrize("vocab_size", [1000, 151936])
@pytest.mark.parametrize("depth", [1, 30])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_fp64", [False, True])
def test_matches_reference_tournament_and_gumbel_sample(
    vocab_size: int, depth: int, dtype: torch.dtype, use_fp64: bool
):
    batch = _batch(vocab_size, dtype)
    logits = batch["logits"]
    watermarked = synthid_text_logits(logits, batch["contexts"], PhiloxPRF(KEY), depth)
    expected = gumbel_sample(
        torch.where(batch["skip_mask"].unsqueeze(-1), logits.float(), watermarked),
        batch["expanded_idx_mapping"],
        batch["temperatures"],
        batch["seeds"],
        batch["positions"],
        apply_temperature=False,
        is_drafting=False,
        use_fp64=use_fp64,
    )

    assert torch.equal(_sample(batch, depth, use_fp64), expected)


def test_rows_sample_the_same_token_in_any_batch():
    batch = _batch(151936, torch.float32)
    full = _sample(batch, 30)

    for row in range(NUM_ROWS):
        alone = {name: value[row : row + 1] for name, value in batch.items()}
        alone["temperatures"] = batch["temperatures"]
        alone["seeds"] = batch["seeds"]
        assert _sample(alone, 30).item() == full[row].item()


def test_nonfinite_rows_use_raw_logits():
    batch = _batch(1000, torch.float32)
    logits = batch["logits"]
    logits[1:3] = -torch.inf
    logits[3, 5] = torch.inf
    normal = {name: value[:1] for name, value in batch.items()}
    normal.update(temperatures=batch["temperatures"], seeds=batch["seeds"])
    sampled = _sample(batch, 30)
    assert sampled[0] == _sample(normal, 30)[0]

    sampler = RandomSampler(
        batch["expanded_idx_mapping"],
        batch["temperatures"],
        batch["seeds"],
        batch["positions"],
    )
    assert torch.equal(sampled[1:4], sampler(logits)[1:4])
    reference = synthid_text_logits(logits, batch["contexts"], PhiloxPRF(KEY), 30)
    assert torch.equal(reference[1:4], logits[1:4])


def test_peaked_top_k_rows_match_reference():
    num_rows, vocab_size = 64, 151936
    torch.manual_seed(0)
    rows = torch.arange(num_rows, device=DEVICE)
    logits = torch.randn(num_rows, vocab_size, device=DEVICE) * 4
    logits[rows, rows * 997] += torch.linspace(10, 30, num_rows, device=DEVICE)
    kth = logits.topk(40).values[:, -1:]
    logits = logits.masked_fill(logits < kth, float("-inf")).to(torch.bfloat16)
    contexts = torch.randint(0, vocab_size, (num_rows, 4), device=DEVICE)
    temperatures = torch.ones(num_rows, device=DEVICE)
    watermarked = synthid_text_logits(logits, contexts, PhiloxPRF(KEY), 30)
    expected = gumbel_sample(watermarked, rows, temperatures, rows, rows, False, False)

    tokens = synthid_text_sample(
        logits,
        contexts,
        KEY,
        30,
        torch.zeros(num_rows, dtype=torch.bool, device=DEVICE),
        rows,
        temperatures,
        rows,
        rows,
    )

    assert logits[rows, tokens].isfinite().all()
    assert not watermarked.isnan().any()
    assert torch.equal(tokens, expected)


@pytest.mark.parametrize(("use_fp64", "seed"), [(False, 11), (True, 51)])
def test_tournament_is_invariant_to_logit_offset(use_fp64, seed):
    logits = torch.full((1, 16385), -torch.inf, device=DEVICE)
    logits[:, :32] = 0
    logits[:, :32:7] = -torch.inf
    contexts = torch.arange(4, device=DEVICE).reshape(1, 4)
    zero = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    state = (zero, torch.ones(1, device=DEVICE), zero + seed, zero)
    skip_mask = torch.zeros_like(zero, dtype=torch.bool)
    watermarked = synthid_text_logits(logits, contexts, PhiloxPRF(KEY), 12)
    expected = gumbel_sample(
        watermarked,
        *state,
        apply_temperature=False,
        is_drafting=False,
        use_fp64=use_fp64,
    )

    for offset in (2**24, -(2**24)):
        sampled = synthid_text_sample(
            logits + offset, contexts, KEY, 12, skip_mask, *state, use_fp64=use_fp64
        )
        assert torch.equal(sampled, expected)


def test_skipped_row_preserves_gumbel_rounding():
    logits = torch.full((1, 2), 10000.0, device=DEVICE)
    contexts = torch.zeros(1, 4, dtype=torch.int32, device=DEVICE)
    zero = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    state = (zero, torch.ones(1, device=DEVICE), zero + 405, zero)

    sampled = synthid_text_sample(
        logits, contexts, KEY, 1, torch.ones_like(zero, dtype=torch.bool), *state
    )
    expected = gumbel_sample(logits, *state, apply_temperature=False, is_drafting=False)

    assert torch.equal(sampled, expected)


def test_warmup_reuses_synthid_specializations(monkeypatch):
    worker = make_warmup_worker(
        WatermarkConfig(key=KEY, algorithm="synthid_text"), device=DEVICE
    )
    kernels = (
        _row_max_kernel,
        _log_multiplier_kernel,
        _synthid_text_kernel,
        _gumbel_combine_kernel,
    )
    device = torch.accelerator.current_device_index()
    for kernel in kernels:
        monkeypatch.delitem(kernel.device_caches, device, raising=False)

    watermark_sample_warmup(worker)
    warmed = [set(kernel.device_caches[device][0]) for kernel in kernels]
    assert all(warmed)

    rows = torch.arange(2, device=DEVICE)
    sampler = RandomSampler(rows, torch.ones(2, device=DEVICE), rows + 42, rows)
    contexts = torch.arange(8, dtype=torch.int32, device=DEVICE).reshape(2, 4)
    skip_mask = torch.tensor([False, True], device=DEVICE)
    for dtype in (torch.bfloat16, torch.float32):
        logits = torch.zeros(2, 128, dtype=dtype, device=DEVICE)
        worker.model_runner.sampler.watermarker.sample(
            logits, contexts, sampler, skip_mask
        )

    assert [set(kernel.device_caches[device][0]) for kernel in kernels] == warmed
