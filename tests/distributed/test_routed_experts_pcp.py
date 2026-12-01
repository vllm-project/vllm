# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed experts returned under PCP match a TP-only run of the same model.

PCP shards each prefill across ranks, and the MoE routes either the gathered
rows of every PCP rank or, with EP all2all kernels, only this rank's rows. The
capturer keeps this rank's rows and PCP rank 0 restores the global batch order
after the forward.

Each engine computes prompts cold in one batch that mixes chunked prefills with
decodes, serves one again from the GPU prefix cache, evicts it from the GPU
and serves it from SimpleCPUOffloadConnector. Cached rows must equal the cold
rows exactly, and the cold PCP rows must match the TP-only rows.
"""

import time

import numpy as np
import pytest

import vllm.envs as envs
from vllm import SamplingParams, TokensPrompt
from vllm.config import KVTransferConfig
from vllm.platforms import current_platform
from vllm.v1.metrics.reader import Counter, Gauge
from vllm.v1.simple_kv_offload.metrics import MetricName

from ..models.registry import HF_EXAMPLE_MODELS
from ..utils import multi_gpu_marks

# MLA MoE: 64 routed experts, top-6, the first layer is dense.
MODEL = "deepseek-ai/DeepSeek-V2-Lite-Chat"
NUM_EXPERTS = 64
FIRST_MOE_LAYER = 1

MAX_TOKENS = 8
# Prefills longer than the token budget are chunked; the short prompt decodes
# while the long one still prefills.
PROMPT_TOKENS = (1000, 40)
MAX_NUM_BATCHED_TOKENS = 256
FILLER_TOKENS = 1024


def _random_prompt(rng: np.random.Generator, num_tokens: int) -> TokensPrompt:
    # Skip the low IDs that hold special tokens.
    return TokensPrompt(prompt_token_ids=rng.integers(1000, 30000, num_tokens).tolist())


def _offload_metric(llm, name: str, metric_type: type[Counter | Gauge]) -> float:
    return sum(
        metric.value
        for metric in llm.get_metrics()
        if isinstance(metric, metric_type) and metric.name == name
    )


def _loaded_cpu_blocks(llm) -> float:
    return _offload_metric(llm, MetricName.LOAD_BLOCKS.removesuffix("_total"), Counter)


def _topk_overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fraction of each row's top-k experts selected by both runs."""
    shared = (a[..., :, None] == b[..., None, :]).any(axis=-1).sum(axis=-1)
    return shared / a.shape[-1]


def _collect_rows(
    vllm_runner, tp_size: int, pcp_size: int, enable_ep: bool
) -> list[tuple[np.ndarray, list[int]]]:
    """Return the cold rows and sampled tokens of each prompt after checking
    prefix-cache and CPU-reload rows."""
    model_info = HF_EXAMPLE_MODELS.find_hf_info(MODEL)
    params = SamplingParams(temperature=0, max_tokens=MAX_TOKENS, ignore_eos=True)
    rng = np.random.default_rng(0)
    prompts = [_random_prompt(rng, num_tokens) for num_tokens in PROMPT_TOKENS]
    with vllm_runner(
        MODEL,
        trust_remote_code=model_info.trust_remote_code,
        dtype="bfloat16",
        max_model_len=2048,
        block_size=64,
        tensor_parallel_size=tp_size,
        prefill_context_parallel_size=pcp_size,
        enable_expert_parallel=enable_ep,
        # Decodes replay FULL CUDA graphs; prefills run PIECEWISE.
        enforce_eager=False,
        compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE"},
        enable_chunked_prefill=True,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        enable_prefix_caching=True,
        enable_return_routed_experts=True,
        num_gpu_blocks_override=64,
        disable_log_stats=False,
        kv_transfer_config=KVTransferConfig(
            kv_connector="SimpleCPUOffloadConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"cpu_bytes_to_use": 4 << 30},
        ),
    ) as runner:
        llm = runner.get_llm()

        def generate(
            prompts: list[TokensPrompt],
        ) -> list[tuple[np.ndarray, list[int], int]]:
            outputs = llm.generate(prompts, params, use_tqdm=False)
            rows = []
            for prompt, output in zip(prompts, outputs, strict=True):
                prompt_rows = output.outputs[0].routed_experts
                assert prompt_rows is not None
                assert prompt_rows.dtype == np.uint8
                num_tokens = len(prompt["prompt_token_ids"]) + MAX_TOKENS - 1
                assert prompt_rows.shape[0] == num_tokens
                assert prompt_rows.max() < NUM_EXPERTS
                assert not prompt_rows[:, :FIRST_MOE_LAYER].any()
                token_ids = list(output.outputs[0].token_ids)
                rows.append((prompt_rows, token_ids, output.num_cached_tokens or 0))
            return rows

        cold = [(rows, token_ids) for rows, token_ids, _ in generate(prompts)]
        cold_rows = cold[0][0]

        ((gpu_rows, _, num_cached),) = generate(prompts[:1])
        assert num_cached > 0, "Expected a GPU prefix-cache hit"
        np.testing.assert_array_equal(
            gpu_rows[:num_cached],
            cold_rows[:num_cached],
            err_msg=f"Rows changed within the {num_cached}-token GPU hit",
        )

        # The AuxOutput connector retains rows for twice the GPU block count
        # with a KV connector: 1.5x the GPU cache evicts the prompt from the
        # GPU and keeps its rows. Prefix-cache resets would drop the rows.
        cache_config = llm.llm_engine.vllm_config.cache_config
        assert cache_config.num_gpu_blocks is not None
        gpu_tokens = cache_config.num_gpu_blocks * cache_config.block_size
        num_fillers = -(-int(gpu_tokens * 1.5) // FILLER_TOKENS)
        llm.generate(
            [_random_prompt(rng, FILLER_TOKENS) for _ in range(num_fillers)],
            SamplingParams(max_tokens=1),
            use_tqdm=False,
        )
        deadline = time.monotonic() + 30
        while _offload_metric(llm, MetricName.PENDING_STORE_BLOCKS, Gauge):
            assert time.monotonic() < deadline, "CPU stores did not finish"
            llm.generate(
                [TokensPrompt(prompt_token_ids=[1000])], params, use_tqdm=False
            )

        loaded_before = _loaded_cpu_blocks(llm)
        ((cpu_rows, _, num_cached),) = generate(prompts[:1])
        assert _loaded_cpu_blocks(llm) > loaded_before, "Expected a CPU KV reload"
        assert num_cached > 0
        np.testing.assert_array_equal(
            cpu_rows[:num_cached],
            cold_rows[:num_cached],
            err_msg=f"Rows changed within the {num_cached}-token CPU reload",
        )
    return cold


@pytest.mark.parametrize("enable_ep", [False, True], ids=["no-ep", "ep"])
@pytest.mark.parametrize(
    "tp_size",
    [
        pytest.param(1, marks=multi_gpu_marks(num_gpus=2)),
        pytest.param(2, marks=multi_gpu_marks(num_gpus=4)),
    ],
)
def test_pcp_routed_experts_match_tp(vllm_runner, tp_size, enable_ep, monkeypatch):
    if not (current_platform.is_cuda() and current_platform.has_device_capability(90)):
        pytest.skip("MLA+PCP requires CUDA compute capability 9.0 or higher")
    HF_EXAMPLE_MODELS.find_hf_info(MODEL).check_available_online(on_fail="skip")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    envs.disable_envs_cache()

    pcp_size = 2
    tp_rows = _collect_rows(
        vllm_runner, tp_size=tp_size * pcp_size, pcp_size=1, enable_ep=enable_ep
    )
    pcp_rows = _collect_rows(
        vllm_runner, tp_size=tp_size, pcp_size=pcp_size, enable_ep=enable_ep
    )

    # PCP changes the attention reduction order, so a near-tied expert may
    # flip, and a near-tied greedy token may too. Compare rows up to the first
    # sampled token that differs: later rows route a different context. A row
    # shifted by one token shares far fewer experts.
    for (tp_prompt_rows, tp_tokens), (pcp_prompt_rows, pcp_tokens), prompt_len in zip(
        tp_rows, pcp_rows, PROMPT_TOKENS, strict=True
    ):
        num_same_tokens = next(
            (i for i, (a, b) in enumerate(zip(tp_tokens, pcp_tokens)) if a != b),
            MAX_TOKENS,
        )
        # The row of sampled token i routes the next forward, so rows up to
        # the first differing token share the same context.
        num_rows = prompt_len + num_same_tokens
        tp_moe = tp_prompt_rows[:num_rows, FIRST_MOE_LAYER:]
        pcp_moe = pcp_prompt_rows[:num_rows, FIRST_MOE_LAYER:]
        overlap = _topk_overlap(pcp_moe, tp_moe)
        shifted = _topk_overlap(pcp_moe[1:], tp_moe[:-1])
        assert overlap.mean() >= 0.9, f"{overlap.mean()=}"
        assert overlap.mean(axis=-1).min() >= 0.5, f"{overlap.mean(axis=-1).min()=}"
        assert shifted.mean() < 0.8 * overlap.mean(), f"{shifted.mean()=}"
