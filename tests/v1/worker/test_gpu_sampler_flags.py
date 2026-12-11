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

from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcessor,
)
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.states import SamplingStates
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
        vllm_config=SimpleNamespace(
            reasoning_config=MockReasoningConfig(), speculative_config=None
        ),
        max_num_reqs=4,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
        req_states=req_states,
        custom_logits_processors=custom_logits_processors,
    )


@pytest.mark.parametrize(
    ("scale", "draft_temperatures", "reused_draft_temperatures"),
    [
        (None, (0.0, 1.5), (0.5, 1.5)),
        (0.0, (0.0, 0.0), (0.0, 0.0)),
        (0.5, (0.0, 0.75), (0.25, 0.75)),
        (1.0, (0.0, 1.5), (0.5, 1.5)),
        (1.5, (0.0, 2.25), (0.75, 2.25)),
        (0.01, (0.0, 0.015), (0.01, 0.015)),
        pytest.param(1e-40, (0.0, 0.01), (0.01, 0.01), id="tiny-scale"),
        pytest.param(5e-324, (0.0, 0.01), (0.01, 0.01), id="subnormal-scale"),
    ],
)
def test_draft_temperature_scale_preserves_target_and_reused_slots(
    tmp_path, scale, draft_temperatures, reused_draft_temperatures
):
    """Scaling changes only draft temperatures, including when a slot is reused."""
    from transformers import LlamaConfig

    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    ).save_pretrained(tmp_path)
    target = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="float32",
        max_model_len=128,
    )
    spec = SpeculativeConfig(
        method="draft_model",
        model=str(tmp_path),
        num_speculative_tokens=1,
        target_model_config=target,
        target_parallel_config=ParallelConfig(),
        draft_sample_method="probabilistic",
        draft_temperature_scale=scale,
    )
    states = SamplingStates(2, VOCAB_SIZE, spec)
    effective_scale = 1.0 if scale is None else scale
    assert (states.draft_temperature is states.temperature) == (effective_scale == 1.0)
    for index, temperature in enumerate((0.0, 1.5)):
        states.add_request(index, SamplingParams(temperature=temperature, seed=42))
    states.apply_staged_writes()
    torch.testing.assert_close(
        states.temperature.gpu, torch.tensor([0.0, 1.5], device=DEVICE), rtol=0, atol=0
    )
    torch.testing.assert_close(
        states.draft_temperature.gpu,
        torch.tensor(draft_temperatures, device=DEVICE),
        rtol=0,
        atol=0,
    )
    states.add_request(0, SamplingParams(temperature=0.5, seed=42))
    states.apply_staged_writes()
    torch.testing.assert_close(
        states.temperature.gpu, torch.tensor([0.5, 1.5], device=DEVICE), rtol=0, atol=0
    )
    torch.testing.assert_close(
        states.draft_temperature.gpu,
        torch.tensor(reused_draft_temperatures, device=DEVICE),
        rtol=0,
        atol=0,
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
    assert not sampler.runs_logits_processors[3]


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
    assert sampler.runs_logits_processors[3] == admitted


def test_logits_processing_cache_only_checks_active_requests():
    sampler = _make_sampler()
    sampler.add_request(0, SamplingParams(temperature=0.0))
    sampler.add_request(2, SamplingParams.for_sampler_warmup())

    sampling_only = np.array([0], dtype=np.int32)
    with_processing = np.array([0, 2], dtype=np.int32)

    assert not np.any(sampler.needs_logits_processing[sampling_only])
    assert np.any(sampler.needs_logits_processing[with_processing])


@pytest.mark.parametrize("with_logit_bias", [False, True])
def test_temperature_matches_unfused_order(with_logit_bias: bool):
    """Temperature is fused into the FP32 copy only when no logits processor
    runs; either way the logits match bias-then-temperature exactly."""
    sampler = _make_sampler()
    params = [
        SamplingParams(temperature=0.7, top_p=0.9),
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=1.0, top_p=0.9),
        SamplingParams(temperature=1.3, top_k=5),
    ]
    if with_logit_bias:
        params[3] = SamplingParams(temperature=1.3, top_k=5, logit_bias={7: 2.5})
    for i, p in enumerate(params):
        sampler.add_request(i, p)
    sampler.apply_staged_writes()
    idx_mapping_np = np.arange(len(params), dtype=np.int32)
    assert np.any(sampler.runs_logits_processors[idx_mapping_np]) == with_logit_bias

    idx_mapping = torch.arange(len(params), dtype=torch.int64, device=DEVICE)
    logits = torch.randn(len(params), VOCAB_SIZE, device=DEVICE).to(torch.bfloat16)
    out = sampler.apply_sampling_params(
        logits,
        idx_mapping,
        idx_mapping,
        idx_mapping_np,
        torch.zeros(len(params), dtype=torch.int64, device=DEVICE),
        torch.zeros(len(params), dtype=torch.int32, device=DEVICE),
        torch.zeros(len(params), dtype=torch.int32, device=DEVICE),
        np.ones(len(params), dtype=np.int32),
        skip_top_k_top_p=True,
    )

    expected = logits.float()
    if with_logit_bias:
        expected[3, 7] += 2.5
    expected[0] /= 0.7
    expected[3] /= 1.3
    assert out.dtype == torch.float32
    assert torch.equal(out, expected)


def test_fused_copy_only_when_all_temperatures_are_unit():
    """Temperature=1.0 with top_p still copies logits to FP32 without mutating input."""
    sampler = _make_sampler()
    sampler.add_request(0, SamplingParams(temperature=1.0, top_p=0.9))
    sampler.add_request(1, SamplingParams(temperature=0.0))
    sampler.apply_staged_writes()
    idx_mapping_np = np.array([0, 1], dtype=np.int32)
    idx_mapping = torch.tensor([0, 1], dtype=torch.int64, device=DEVICE)
    logits = torch.randn(2, VOCAB_SIZE, device=DEVICE).to(torch.bfloat16)
    orig = logits.clone()
    out = sampler.apply_sampling_params(
        logits,
        idx_mapping,
        idx_mapping,
        idx_mapping_np,
        torch.zeros(2, dtype=torch.int64, device=DEVICE),
        torch.zeros(2, dtype=torch.int32, device=DEVICE),
        torch.zeros(2, dtype=torch.int32, device=DEVICE),
        np.ones(2, dtype=np.int32),
        skip_top_k_top_p=True,
    )
    assert out.dtype == torch.float32
    assert torch.equal(out, orig.float())
    assert torch.equal(logits, orig)
