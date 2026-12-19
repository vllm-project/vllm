# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm import LLM, SamplingParams, TokensPrompt

MODEL = "vllm/tiny-random-LlamaForCausalLM"
PROMPT = "Hello my name is Robert and I"


def test_reserve_running_prefills_avoids_preemption(vllm_runner):
    """Four long prompts arrive together on a KV cache that holds one of them.
    Each waits until it fits, so none is preempted mid-prefill."""
    with vllm_runner(
        MODEL,
        enforce_eager=True,
        disable_log_stats=False,
        enable_chunked_prefill=True,
        max_num_batched_tokens=512,
        long_prefill_token_threshold=128,
        block_size=32,
        # 50 usable blocks: one 30-block prompt fits, two do not.
        num_gpu_blocks_override=51,
        scheduler_reserve_running_prefills=True,
    ) as runner:
        llm = runner.get_llm()
        # A different token per prompt, so the prompts share no cached prefix.
        prompts = [TokensPrompt(prompt_token_ids=[100 + i] * 960) for i in range(4)]
        params = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
        outputs = llm.generate(prompts, params)

        assert [len(output.outputs[0].token_ids) for output in outputs] == [8] * 4
        metrics = {metric.name: metric for metric in llm.get_metrics()}
        assert metrics["vllm:num_preemptions"].value == 0


@pytest.fixture(scope="module")
def llm() -> LLM:
    return LLM(
        MODEL,
        enforce_eager=True,
        enable_prefix_caching=True,
        long_prefill_token_threshold=2,
        max_num_batched_tokens=6,
        max_num_seqs=3,
        block_size=16,
    )


def test_concurrent_partial_prefill(llm):
    outputs = llm.generate([PROMPT] * 3)
    assert len(outputs) == 3
    for output in outputs:
        assert len(output.outputs) == 1


def test_prefix_cache_stats_is_recorded(llm):
    # 17 tokens will make sure first 16 tokens are cached in a block
    input_tokens = {"prompt_token_ids": [101] * 17}
    _ = llm.generate([input_tokens])
    outputs = llm.generate([input_tokens])
    assert outputs[0].num_cached_tokens == 16
