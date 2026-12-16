# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm import LLM, SamplingParams, TokensPrompt
from vllm.v1.metrics.reader import Counter

MODEL = "vllm/tiny-random-LlamaForCausalLM"
PROMPT = "Hello my name is Robert and I"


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


@pytest.mark.cpu_test
def test_prefix_cache_reuses_decoded_block(monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    llm = LLM(
        MODEL,
        worker_cls="tests.v1.worker.kv_cache_sim.KVCacheSimWorker",
        skip_tokenizer_init=True,
        enforce_eager=True,
        enable_prefix_caching=True,
        disable_log_stats=False,
        kv_cache_memory_bytes=1 << 20,
        max_model_len=128,
        max_num_batched_tokens=32,
        max_num_seqs=1,
        block_size=32,
    )
    params = SamplingParams(max_tokens=2, temperature=0, detokenize=False)
    # The first decoded token completes the second block.
    prompt = [101] * 63
    (first,) = llm.generate(TokensPrompt(prompt_token_ids=prompt), params)
    history = prompt + list(first.outputs[0].token_ids) + [102]
    (second,) = llm.generate(TokensPrompt(prompt_token_ids=history), params)

    assert first.num_cached_tokens == 0
    assert second.num_cached_tokens == 64
    counters = {m.name: m.value for m in llm.get_metrics() if isinstance(m, Counter)}
    assert counters["vllm:prefix_cache_queries"] == 63 + 66
    assert counters["vllm:prefix_cache_hits"] == 64
    assert counters["vllm:generation_tokens"] == 4
