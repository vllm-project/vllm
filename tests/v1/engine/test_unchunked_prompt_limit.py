# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Without chunked prefill, a prompt must fit in one scheduling step."""

import pytest
from transformers import HrmTextConfig, LlamaConfig

from vllm.config.scheduler import SchedulerConfig
from vllm.config.utils import replace
from vllm.engine.arg_utils import EngineArgs
from vllm.exceptions import VLLMValidationError


@pytest.fixture
def llama_model(tmp_path):
    LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(tmp_path)
    return str(tmp_path)


@pytest.mark.cpu_test
def test_max_unchunked_prompt_len():
    config = SchedulerConfig(
        max_model_len=2048, is_encoder_decoder=False, max_num_batched_tokens=256
    )
    assert config.max_unchunked_prompt_len() is None
    config.enable_chunked_prefill = False
    assert config.max_unchunked_prompt_len() == 256
    config.max_num_scheduled_tokens = 200
    assert config.max_unchunked_prompt_len() == 200
    assert config.max_unchunked_prompt_len(is_mm_encoder_only=True) is None


@pytest.mark.cpu_test
def test_generate_config_reserves_one_output_token(llama_model):
    args = EngineArgs(
        model=llama_model,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_scheduled_tokens=1023,
        enable_chunked_prefill=False,
    )
    config = args.create_engine_config()
    assert config.model_config.max_model_len == 1024
    assert config.scheduler_config.max_unchunked_prompt_len() == 1023

    args.max_num_scheduled_tokens = 1022
    with pytest.raises(ValueError, match="one step fits only 1022 prompt tokens"):
        args.create_engine_config()


@pytest.mark.cpu_test
def test_generate_config_reserves_draft_slot(llama_model):
    config = EngineArgs(
        model=llama_model,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        enable_chunked_prefill=False,
        speculative_config={
            "model": llama_model,
            "method": "draft_model",
            "num_speculative_tokens": 4,
        },
        async_scheduling=False,
    ).create_engine_config()
    assert config.speculative_config is not None
    assert config.speculative_config.max_num_new_slots_for_drafting == 1
    assert (
        config.scheduler_config.max_unchunked_prompt_len(config.speculative_config)
        == 1023
    )
    # Draft model configs built via replace() have runner_type="draft" and
    # share the target's unchunked prefill budget (e.g. standalone AR drafter).
    draft_config = replace(
        config.speculative_config.apply_draft_overrides(config),
        model_config=config.speculative_config.draft_model_config,
        quant_config=None,
    )
    assert draft_config.model_config.runner_type == "draft"


@pytest.mark.cpu_test
def test_hrm_text_config_raises_budget_with_chunked_prefill_off(tmp_path):
    HrmTextConfig(architectures=["HrmTextForCausalLM"]).save_pretrained(tmp_path)
    config = EngineArgs(
        model=str(tmp_path),
        max_model_len=2048,
        max_num_batched_tokens=256,
        max_num_seqs=8,
        enable_chunked_prefill=True,
    ).create_engine_config()
    assert not config.scheduler_config.enable_chunked_prefill
    assert not config.cache_config.enable_prefix_caching
    assert config.scheduler_config.max_unchunked_prompt_len() == 2048


@pytest.mark.cpu_test
def test_empty_kv_cache_resolves_prefill_and_prefix_caching(llama_model):
    config = EngineArgs(
        model=llama_model,
        hf_overrides={"is_causal": False},
        max_model_len=1024,
        max_num_batched_tokens=128,
        max_num_seqs=4,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
    ).create_engine_config()
    config.resolve_unchunked_prefill(no_kv_cache=True)
    assert not config.scheduler_config.enable_chunked_prefill
    assert not config.cache_config.enable_prefix_caching
    assert config.model_config.max_model_len == 129


def test_bidirectional_decoder_fits_full_prefill_step(vllm_runner):
    from vllm import SamplingParams

    with vllm_runner(
        "vllm/tiny-random-LlamaForCausalLM",
        hf_overrides={"is_causal": False},
        max_model_len=1024,
        max_num_batched_tokens=128,
        max_num_seqs=4,
        enable_chunked_prefill=True,
        enforce_eager=True,
        gpu_memory_utilization=0.2,
    ) as runner:
        engine = runner.llm.llm_engine
        assert engine.vllm_config.model_config.max_model_len == 129
        for prompt_len in (129, 130):
            with pytest.raises(
                VLLMValidationError, match="maximum model length of 129"
            ):
                engine.input_processor.process_inputs(
                    "check-length",
                    {"type": "token", "prompt_token_ids": [1] * prompt_len},
                    SamplingParams(max_tokens=1, temperature=0.0),
                    ("generate",),
                )
        outputs = runner.llm.generate(
            {"prompt_token_ids": [1] * 128},
            SamplingParams(max_tokens=1, temperature=0.0),
            use_tqdm=False,
        )
        assert len(outputs[0].outputs[0].token_ids) == 1
