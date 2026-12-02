# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Without chunked prefill, a prompt must fit in one scheduling step."""

import threading
from types import SimpleNamespace
from typing import cast

import pytest

from vllm.config.scheduler import SchedulerConfig
from vllm.config.speculative import SpeculativeConfig
from vllm.exceptions import VLLMValidationError

SPECULATIVE_CONFIG = cast(
    SpeculativeConfig, SimpleNamespace(max_num_new_slots_for_drafting=6)
)


@pytest.mark.cpu_test
def test_max_unchunked_prompt_len():
    config = SchedulerConfig(
        max_model_len=2048, is_encoder_decoder=False, max_num_batched_tokens=256
    )
    # Prompts may be split across steps.
    assert config.enable_chunked_prefill
    assert config.max_unchunked_prompt_len(SPECULATIVE_CONFIG) is None
    config.enable_chunked_prefill = False
    assert config.max_unchunked_prompt_len() == 256
    assert config.max_unchunked_prompt_len(SPECULATIVE_CONFIG) == 250
    config.max_num_scheduled_tokens = 200
    assert config.max_unchunked_prompt_len(SPECULATIVE_CONFIG) == 200
    # Multimodal encoder-only requests are not held back by the budget.
    assert config.max_unchunked_prompt_len(is_mm_encoder_only=True) is None


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "budget",
    [
        {"max_num_batched_tokens": 256},
        {"max_num_batched_tokens": 2048, "max_num_scheduled_tokens": 256},
    ],
)
def test_config_rejects_step_smaller_than_max_model_len(budget):
    kwargs = dict(max_model_len=2048, is_encoder_decoder=False, max_num_seqs=8)
    SchedulerConfig(**kwargs, **budget)
    with pytest.raises(ValueError, match="fits only 256 prompt tokens"):
        SchedulerConfig(**kwargs, **budget, enable_chunked_prefill=False)


@pytest.mark.cpu_test
def test_config_reserves_draft_slots_in_the_step():
    config = SchedulerConfig(
        max_model_len=2048,
        is_encoder_decoder=False,
        max_num_batched_tokens=2048,
        enable_chunked_prefill=False,
    )
    with pytest.raises(ValueError, match="fits only 2042 prompt tokens"):
        config.verify_unchunked_prefill(2048, SPECULATIVE_CONFIG)
    config.verify_unchunked_prefill(2048, SPECULATIVE_CONFIG, is_mm_encoder_only=True)
    config.max_num_batched_tokens = 2054
    config.verify_unchunked_prefill(2048, SPECULATIVE_CONFIG)


@pytest.mark.cpu_test
def test_hrm_text_config_raises_budget_with_chunked_prefill_off():
    """HRM-Text's config hook turns chunked prefill off after the token budget
    was validated. Like EngineArgs, it raises the budget to max_model_len, so
    every prompt up to max_model_len can be scheduled."""
    from vllm.model_executor.models.config import HrmTextForCausalLMConfig

    scheduler_config = SchedulerConfig(
        max_model_len=2048,
        is_encoder_decoder=False,
        max_num_batched_tokens=256,
        max_num_seqs=8,
    )
    vllm_config = SimpleNamespace(
        scheduler_config=scheduler_config,
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        model_config=SimpleNamespace(max_model_len=2048),
    )
    HrmTextForCausalLMConfig.verify_and_update_config(vllm_config)
    assert not scheduler_config.enable_chunked_prefill
    assert not vllm_config.cache_config.enable_prefix_caching
    scheduler_config.verify_unchunked_prefill(2048)


def test_bidirectional_decoder_rejects_unschedulable_prompt():
    """The engine turns chunked prefill off for a decoder without KV cache and
    fits max_model_len to the step, so an over-budget prompt is rejected and
    the next short prompt is served."""
    from vllm import LLM, SamplingParams

    llm = LLM(
        model="hmellor/tiny-random-LlamaForCausalLM",
        hf_overrides={"is_causal": False},
        max_model_len=1024,
        max_num_batched_tokens=128,
        max_num_seqs=4,
        enforce_eager=True,
        gpu_memory_utilization=0.2,
    )
    vllm_config = llm.llm_engine.vllm_config
    assert not vllm_config.scheduler_config.enable_chunked_prefill
    assert vllm_config.model_config.max_model_len == 128
    params = SamplingParams(max_tokens=1, temperature=0.0)

    result: dict = {}

    def generate_long():
        try:
            llm.generate({"prompt_token_ids": [1] * 300}, params, use_tqdm=False)
        except Exception as exc:  # recorded for the assertion below
            result["error"] = exc

    thread = threading.Thread(target=generate_long, daemon=True)
    thread.start()
    thread.join(timeout=120)
    assert not thread.is_alive(), "an unschedulable prompt hung the engine"
    assert isinstance(result.get("error"), VLLMValidationError)
    assert "maximum model length of 128" in str(result["error"])

    # The engine stays usable for prompts that fit.
    outputs = llm.generate({"prompt_token_ids": [1] * 100}, params, use_tqdm=False)
    assert len(outputs[0].outputs[0].token_ids) == 1
