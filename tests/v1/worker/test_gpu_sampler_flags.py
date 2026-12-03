# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip("CUDA or XPU required for sampler flag tests", allow_module_level=True)

import vllm.envs as envs
from vllm.sampling_params import SamplingParams
from vllm.v1.sample.ops.topk_topp_sampler import (
    FLASHINFER_RNG_OFFSET_STRIDE,
    flashinfer_sample,
    flashinfer_sampler_supported,
)
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcessor,
)
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.states import RequestState

DEVICE = torch.device(current_platform.device_type)
VOCAB_SIZE = 128


class MockReasoningConfig:
    reasoning_start_token_ids = [90]
    reasoning_end_token_ids = [91]
    natural_reasoning_end_token_ids = [91]


def _make_sampler(custom_logits_processors: Sequence[LogitsProcessor] = ()) -> Sampler:
    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=16,
        num_speculative_steps=1,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
    )
    return Sampler(
        vllm_config=SimpleNamespace(reasoning_config=MockReasoningConfig()),
        max_num_reqs=4,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
        req_states=req_states,
        custom_logits_processors=custom_logits_processors,
    )


@pytest.mark.parametrize(
    ("sampling_params", "expected", "may_mask"),
    [
        pytest.param(SamplingParams(), False, False, id="defaults"),
        pytest.param(SamplingParams(temperature=0.0), False, False, id="greedy"),
        pytest.param(
            SamplingParams(thinking_token_budget=3), True, True, id="thinking-budget"
        ),
        pytest.param(SamplingParams(logit_bias={1: 1.0}), True, True, id="logit-bias"),
        pytest.param(SamplingParams(frequency_penalty=0.1), True, True, id="penalty"),
        pytest.param(
            SamplingParams(_bad_words_token_ids=[[1]]), True, True, id="bad-words"
        ),
        pytest.param(SamplingParams(temperature=0.7), True, False, id="temperature"),
        pytest.param(SamplingParams(min_p=0.1), True, True, id="min-p"),
        pytest.param(SamplingParams(top_k=10), True, True, id="top-k"),
        pytest.param(SamplingParams(top_p=0.9), True, True, id="top-p"),
        pytest.param(
            SamplingParams.for_sampler_warmup(), True, True, id="all-logits-processors"
        ),
    ],
)
def test_logits_processing_cache_matches_request_features(
    sampling_params: SamplingParams, expected: bool, may_mask: bool
):
    sampler = _make_sampler()
    sampler.add_request(3, sampling_params=sampling_params)

    assert sampler.needs_logits_processing[3] == expected
    # Temperature alone only scales the logits, so it never leaves -inf behind.
    assert sampler.may_mask_logits[3] == may_mask


def test_logits_processing_cache_is_overwritten_when_slot_is_reused():
    sampler = _make_sampler()
    sampler.add_request(3, SamplingParams.for_sampler_warmup())
    sampler.add_request(3, SamplingParams())

    assert not sampler.needs_logits_processing[3]


class _GateProcessor(LogitsProcessor):
    """Reports a fixed admission decision from add_request()."""

    def __init__(self, admitted: bool):
        self.admitted = admitted

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        return self.admitted

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        raise AssertionError("the pipeline never runs in this test")


@pytest.mark.parametrize("admitted", [True, False])
def test_custom_processor_add_request_gates_pipeline_flag(admitted: bool):
    """A custom processor's add_request() return value is OR-ed into the
    per-request needs_logits_processing flag."""
    sampler = _make_sampler(custom_logits_processors=[_GateProcessor(admitted)])
    sampler.add_request(3, SamplingParams())

    assert sampler.needs_logits_processing[3] == admitted


def test_has_topp_only_rows():
    """A row is top-p-only when it has top-p and no effective top-k; top_k
    of 0 (the default) or at least the logits width disables top-k."""
    sampler = _make_sampler()
    sampler.add_request(0, SamplingParams(top_k=10, top_p=0.9))
    sampler.add_request(1, SamplingParams(top_k=10))
    sampler.add_request(2, SamplingParams(top_p=0.9))
    sampler.add_request(3, SamplingParams(top_k=VOCAB_SIZE + 1, top_p=0.9))
    states = sampler.sampling_states
    states.apply_staged_writes()

    def has_topp_only_rows(idx: list[int], vocab_size: int = VOCAB_SIZE) -> bool:
        idx_np = np.array(idx, dtype=np.int32)
        idx_gpu = torch.from_numpy(idx_np).to(DEVICE)
        return states.get_top_k_top_p(idx_gpu, idx_np, vocab_size)[2]

    assert not has_topp_only_rows([0, 1])
    assert has_topp_only_rows([0, 2])
    assert has_topp_only_rows([3])
    # The kernel compares top_k against the logits width, so a top_k at or
    # above a narrower logits width counts as no top-k.
    assert has_topp_only_rows([0], vocab_size=10)


def test_logits_processing_cache_only_checks_active_requests():
    sampler = _make_sampler()
    sampler.add_request(0, SamplingParams(temperature=0.0))
    sampler.add_request(2, SamplingParams.for_sampler_warmup())

    sampling_only = np.array([0], dtype=np.int32)
    with_processing = np.array([0, 2], dtype=np.int32)

    assert not np.any(sampler.needs_logits_processing[sampling_only])
    assert np.any(sampler.needs_logits_processing[with_processing])


@pytest.mark.parametrize("batch_invariant", [False, True], ids=["default", "batch-inv"])
def test_seeded_request_batch_position_invariance(monkeypatch, batch_invariant):
    """FlashInfer keys a seeded draw on the row index, so in default mode a
    seeded request's token depends on its row in the batch. Under
    VLLM_BATCH_INVARIANT=1 seeded batches take the native (seed, pos) path,
    where it does not."""
    if not flashinfer_sampler_supported():
        pytest.skip("FlashInfer sampler not available on this GPU")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", batch_invariant)
    sampler = _make_sampler()
    for req_idx, seed in enumerate([11, 12, 13, 14]):
        sampler.add_request(
            req_idx, SamplingParams(temperature=1.0, top_k=4, seed=seed)
        )
    sampler.apply_staged_writes()
    # Near-uniform over the top-4 tokens, so a different RNG stream lands on
    # the same token with probability 1/4 per draw.
    logits = torch.full((4, VOCAB_SIZE), -1.0e4, device=DEVICE)
    logits[:, :4] = 0.0

    def tokens_by_row(order: list[int], pos: int) -> list[int]:
        idx = torch.tensor(order, dtype=torch.int64, device=DEVICE)
        sampled, _ = sampler.sample(
            logits[order],
            idx,
            idx,
            idx.cpu().numpy(),
            torch.full((4,), pos, dtype=torch.int64, device=DEVICE),
            torch.zeros(4, dtype=torch.int32, device=DEVICE),
            torch.zeros(4, dtype=torch.int32, device=DEVICE),
            np.full(4, pos + 1, dtype=np.int64),
        )
        return sampled.tolist()

    invariant = all(
        tokens_by_row([0, 1, 2, 3], pos) == tokens_by_row([3, 2, 1, 0], pos)[::-1]
        for pos in range(4)
    )
    assert invariant is batch_invariant


def test_seeded_offset_advances_by_flashinfer_reservation():
    """FlashInfer draws one uniform per rejection round from
    Philox(seed, row, offset), so successive positions must advance the
    offset by FlashInfer's per-call reservation; advancing by 1 let a second
    round at position p reuse position p+1's first uniform. Position p
    therefore starts at offset 32 * p."""
    if not flashinfer_sampler_supported():
        pytest.skip("FlashInfer sampler not available on this GPU")
    sampler = _make_sampler()
    sampler.add_request(0, SamplingParams(temperature=1.0, top_k=64, seed=11))
    sampler.apply_staged_writes()
    # All mass flat over the top-64: round 1 is always accepted and the token
    # is floor(64 * u), so it reveals which uniform a draw consumed.
    logits = torch.full((1, VOCAB_SIZE), -30.0, device=DEVICE)
    logits[:, :64] = 0.0
    idx = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    k = torch.full((1,), 64, dtype=torch.int32, device=DEVICE)
    seed = torch.tensor([11], dtype=torch.int64, device=DEVICE)

    def token_at_offset(offset: int) -> int:
        return flashinfer_sample(
            logits,
            k,
            None,
            seed=seed,
            offset=torch.full((1,), offset, dtype=torch.int64, device=DEVICE),
        )[0].item()

    for pos in (1, 2, 5, 9):
        sampled, _ = sampler.sample(
            logits,
            idx,
            idx,
            idx.cpu().numpy(),
            torch.full((1,), pos, dtype=torch.int64, device=DEVICE),
            torch.zeros(1, dtype=torch.int32, device=DEVICE),
            torch.zeros(1, dtype=torch.int32, device=DEVICE),
            np.full(1, pos + 1, dtype=np.int64),
        )
        assert sampled[0].item() == token_at_offset(pos * FLASHINFER_RNG_OFFSET_STRIDE)
