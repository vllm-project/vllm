# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Admission of async KV loads, end to end. Kept apart from
test_scheduler_e2e.py, whose module-scoped engine holds most of the GPU."""

import time

import pytest

from vllm import SamplingParams, TokensPrompt
from vllm.config import KVTransferConfig
from vllm.v1.metrics.reader import Counter

MODEL = "vllm/tiny-random-LlamaForCausalLM"


@pytest.mark.timeout(300)
def test_offloaded_load_admitted_when_decode_step_is_capped(vllm_runner):
    """A CPU-offloaded load whose prompt fills the KV cache finishes: its spec
    decode step, capped at max_model_len, needs no extra block."""
    with vllm_runner(
        MODEL,
        skip_tokenizer_init=True,
        enforce_eager=True,
        gpu_memory_utilization=0.3,
        max_model_len=240,
        max_num_batched_tokens=64,
        enable_chunked_prefill=True,
        max_num_seqs=2,
        block_size=16,
        num_gpu_blocks_override=16,  # 15 usable: exactly one max_model_len.
        enable_prefix_caching=True,
        disable_log_stats=False,
        speculative_config={
            "method": "ngram",
            "num_speculative_tokens": 16,
            "prompt_lookup_max": 4,
            "prompt_lookup_min": 2,
        },
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"cpu_bytes_to_use": 64 << 20},
        ),
    ) as runner:
        llm = runner.get_llm()
        # 14 full blocks are offloaded; the last 8 tokens are recomputed.
        prompt = TokensPrompt(prompt_token_ids=list(range(100, 332)))
        params = SamplingParams(
            temperature=0, max_tokens=4, ignore_eos=True, detokenize=False
        )
        llm.generate(prompt, params, use_tqdm=False)
        deadline = time.monotonic() + 30
        while not llm.reset_prefix_cache():
            assert time.monotonic() < deadline, "CPU offloads did not finish"
            llm.llm_engine.step()

        def external_tokens() -> float:
            return sum(
                metric.value
                for metric in llm.get_metrics()
                if isinstance(metric, Counter)
                and metric.name == "vllm:prompt_tokens_by_source"
                and metric.labels.get("source") == "external_kv_transfer"
            )

        before = external_tokens()
        [output] = llm.generate(prompt, params, use_tqdm=False)
        assert len(output.outputs[0].token_ids) == 4
        assert external_tokens() - before == 224
