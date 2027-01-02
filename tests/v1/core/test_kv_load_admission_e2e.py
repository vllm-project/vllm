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


@pytest.mark.timeout(300)
def test_hybrid_mamba_admission_waits_for_steady_state_blocks(vllm_runner, monkeypatch):
    """Full-sequence admission on a hybrid Mamba model reserves both live
    recurrent state blocks plus any detached prefill checkpoint, so a
    multi-chunk prompt waits for a running decode instead of self-preempting."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    block_size = 576
    with vllm_runner(
        "Qwen/Qwen3.5-0.8B",
        load_format="dummy",
        language_model_only=True,
        hf_overrides={
            "text_config": {
                "num_hidden_layers": 2,
                "layer_types": ["linear_attention", "full_attention"],
            }
        },
        skip_tokenizer_init=True,
        enforce_eager=True,
        async_scheduling=False,
        gpu_memory_utilization=0.3,
        max_model_len=block_size * 5,
        max_num_batched_tokens=block_size * 2 + 16,
        enable_chunked_prefill=True,
        max_num_seqs=2,
        block_size=block_size,
        num_gpu_blocks_override=9,  # 8 usable: d0 holds 2 (6 free); v needs 4+3=7.
        enable_prefix_caching=True,
        disable_log_stats=False,
    ) as runner:
        llm = runner.get_llm()
        engine = llm.llm_engine
        engine.add_request(
            "d0",
            TokensPrompt(prompt_token_ids=list(range(100, 100 + block_size - 16))),
            SamplingParams(
                temperature=0, max_tokens=6, ignore_eos=True, detokenize=False
            ),
        )
        engine.step()

        engine.add_request(
            "v",
            TokensPrompt(
                prompt_token_ids=list(range(2000, 2000 + block_size * 4 - 16))
            ),
            SamplingParams(
                temperature=0, max_tokens=2, ignore_eos=True, detokenize=False
            ),
        )
        finished: dict[str, int] = {}
        for _ in range(40):
            if not engine.has_unfinished_requests():
                break
            for out in engine.step():
                if out.finished:
                    finished[out.request_id] = len(out.outputs[0].token_ids)

        assert finished == {"d0": 6, "v": 2}
        preemptions = sum(
            metric.value
            for metric in llm.get_metrics()
            if isinstance(metric, Counter) and metric.name == "vllm:num_preemptions"
        )
        assert preemptions == 0
