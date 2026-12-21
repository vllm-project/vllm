# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime CUDA graph capture must not change what the model generates."""

import json
from pathlib import Path

import pytest

from tests.models.utils import check_logprobs_close
from vllm import SamplingParams
from vllm.compilation.counter import compilation_counter
from vllm.lora.request import LoRARequest
from vllm.platforms import current_platform
from vllm.transformers_utils.repo_utils import hf_api

MODEL = "facebook/opt-125m"
# Five concurrent requests of equal length decode as a batch of 5, which the
# startup grid pads to 8; runtime capture adds an exact graph for 5.
PROMPTS = [
    "The capital of France is",
    "In a distant galaxy, a small robot",
    "The best way to learn a language is",
    "Once upon a time, in a quiet village,",
    "The three laws of thermodynamics state",
]
GRID = [1, 2, 4, 8]


def _generate(vllm_runner, runtime: dict | None):
    compilation_config = {
        "cudagraph_mode": "FULL_AND_PIECEWISE",
        "cudagraph_capture_sizes": GRID,
    }
    if runtime is not None:
        compilation_config["runtime_cudagraph_config"] = runtime
    before = compilation_counter.num_cudagraph_captured
    with vllm_runner(
        MODEL,
        max_num_seqs=8,
        gpu_memory_utilization=0.3,
        compilation_config=compilation_config,
    ) as runner:
        startup = compilation_counter.num_cudagraph_captured - before
        outputs = runner.generate_greedy_logprobs(
            PROMPTS, max_tokens=32, num_logprobs=5
        )
        runtime_graphs = compilation_counter.num_cudagraph_captured - before - startup
    return outputs, runtime_graphs


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA graphs")
@pytest.mark.parametrize("policy", ["cap", "frequency"])
def test_runtime_graphs_match_padded_graphs(vllm_runner, monkeypatch, policy):
    # The capture counter lives in the engine process.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    padded, none_captured = _generate(vllm_runner, None)
    runtime, captured = _generate(
        vllm_runner,
        {"enabled": True, "policy": policy, "policy_kwargs": {"min_misses": 1}},
    )

    assert none_captured == 0
    assert captured > 0, "runtime capture never fired; the test checks nothing"
    check_logprobs_close(
        outputs_0_lst=padded,
        outputs_1_lst=runtime,
        name_0="padded",
        name_1="runtime",
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA graphs")
def test_evicting_runtime_graphs_keeps_live_graphs_valid(vllm_runner, monkeypatch):
    """Evicting a runtime graph frees its private pool; graphs captured after it
    must not use memory from that pool (e.g. a cached cuBLAS workspace)."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    runtime = {
        "enabled": True,
        "policy": "frequency",
        "max_graphs": 2,
        # No eviction interval: this test needs churn.
        "policy_kwargs": {"min_misses": 1, "decay_steps": 16, "evict_interval": 0},
    }
    # Staggered lengths make the decode batch shrink through many sizes.
    prompts = [f"Count to {i}:" for i in range(64)]
    sampling = [
        SamplingParams(
            temperature=0, max_tokens=4 * (i + 1), ignore_eos=True, logprobs=5
        )
        for i in range(64)
    ]

    def generate(runtime_config: dict | None):
        compilation_config = {
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64],
        }
        if runtime_config is not None:
            compilation_config["runtime_cudagraph_config"] = runtime_config
        before = compilation_counter.num_cudagraph_captured
        with vllm_runner(
            MODEL,
            max_num_seqs=64,
            gpu_memory_utilization=0.3,
            compilation_config=compilation_config,
        ) as runner:
            startup = compilation_counter.num_cudagraph_captured - before
            outputs = [
                runner._final_steps_generate_w_logprobs(
                    runner.llm.generate(prompts, sampling, use_tqdm=False)
                )
                for _ in range(2)
            ]
            captured = compilation_counter.num_cudagraph_captured - before - startup
        return outputs, captured

    padded, _ = generate(None)
    outputs, runtime_graphs = generate(runtime)
    # More captures than slots means graphs were evicted and replaced.
    assert runtime_graphs > 2 * runtime["max_graphs"]
    for i in range(2):
        check_logprobs_close(
            outputs_0_lst=padded[i],
            outputs_1_lst=outputs[i],
            name_0="padded",
            name_1="runtime",
        )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA graphs")
def test_runtime_lora_graph_captured_with_empty_slots(vllm_runner, monkeypatch):
    """A runtime LoRA graph captured while most adapter slots are empty must
    stay correct once adapters fill them."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    meow = hf_api().snapshot_download(repo_id="vllm/Qwen3-0.6B-Meow-LoRA")
    woof = hf_api().snapshot_download(repo_id="vllm/Qwen3-0.6B-Woof-LoRA")
    paths = [meow, woof, meow, woof]
    four = [LoRARequest(f"a{i % 4}", i % 4 + 1, paths[i % 4]) for i in range(5)]
    one = four[:1] * len(PROMPTS)

    def generate(runtime: bool):
        before = compilation_counter.num_cudagraph_captured
        cc = {"cudagraph_capture_sizes": GRID}
        if runtime:
            cc["runtime_cudagraph_config"] = {
                "enabled": True,
                "policy_kwargs": {"min_misses": 1},
            }
        with vllm_runner(
            "Qwen/Qwen3-0.6B",
            enable_lora=True,
            max_loras=4,
            max_lora_rank=8,
            max_num_seqs=8,
            max_model_len=1024,
            gpu_memory_utilization=0.3,
            compilation_config=cc,
        ) as runner:
            startup = compilation_counter.num_cudagraph_captured - before
            outs = [
                runner.generate_greedy_logprobs(
                    PROMPTS, max_tokens=32, num_logprobs=5, lora_request=one
                )
            ]
            captured = compilation_counter.num_cudagraph_captured - before - startup
            resident = runner.llm.llm_engine.list_loras()
            outs.append(
                runner.generate_greedy_logprobs(
                    PROMPTS, max_tokens=32, num_logprobs=5, lora_request=four
                )
            )
        return outs, captured, resident

    padded, _, _ = generate(runtime=False)
    runtime, captured, resident = generate(runtime=True)

    assert captured > 0, "no runtime graph captured with 1 of 4 slots filled"
    assert resident == {1}, "placeholder adapters leaked into the adapter cache"
    for name, ref, out in zip(("one adapter", "four adapters"), padded, runtime):
        check_logprobs_close(
            outputs_0_lst=ref, outputs_1_lst=out, name_0="padded", name_1=name
        )


def _kv_sizing(worker) -> tuple[int, int | None]:
    """The runtime graph reserve and the KV cache memory a startup plan set."""
    reserve = worker._runtime_cudagraph_reserve()
    return reserve, worker.cache_config.kv_cache_memory_bytes


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA graphs")
@pytest.mark.parametrize("extensible", [True, False])
def test_runtime_graph_reserve_comes_out_of_kv_cache(
    vllm_runner, monkeypatch, fresh_vllm_cache, extensible
):
    """The reserve comes out of the KV cache and, once, out of the startup plan
    saved from the suggested --kv-cache-memory (without the extensible cache,
    via the CUDA graph memory estimate); a plan saved without runtime capture
    is not reused with it."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_ENABLE_STARTUP_PLAN", "1")
    plan_dir = Path(fresh_vllm_cache) / "startup_plan"

    def boot(runtime: bool):
        compilation_config = {
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "cudagraph_capture_sizes": GRID,
        }
        if runtime:
            compilation_config["runtime_cudagraph_config"] = {"enabled": True}
        saved = set(plan_dir.glob("*.json"))
        with vllm_runner(
            MODEL,
            max_num_seqs=64,
            gpu_memory_utilization=0.3,
            enable_extensible_kv_cache=extensible,
            compilation_config=compilation_config,
        ) as runner:
            engine = runner.llm.llm_engine
            ((reserve, applied),) = engine.collective_rpc(_kv_sizing)
            blocks = engine.vllm_config.cache_config.num_gpu_blocks
        new = set(plan_dir.glob("*.json")) - saved
        kv_bytes = [json.loads(p.read_text())["kv_cache_memory_bytes"] for p in new]
        return reserve, applied, blocks, kv_bytes

    _, _, padded_blocks, (padded_kv,) = boot(runtime=False)
    reserve, applied, blocks, saved = boot(runtime=True)
    assert applied is None and len(saved) == 1, (
        "reused the plan saved without runtime capture"
    )
    assert reserve > 0
    # The reserve reaches KV sizing.
    assert blocks < padded_blocks
    # Boots differ by a few MiB of one-time allocations.
    assert padded_kv - saved[0] == pytest.approx(reserve, rel=0.5)
    reserve, applied, _, _ = boot(runtime=True)
    assert reserve > 0
    assert applied == saved[0], "did not apply the plan saved with runtime capture"
