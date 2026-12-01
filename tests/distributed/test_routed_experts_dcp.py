# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed experts returned under DCP match a TP-only run of the same model.

Each engine computes one prompt cold, serves it again from the GPU prefix cache,
evicts it from the GPU and serves it from SimpleCPUOffloadConnector. Rows of
the cached prefix must equal the cold rows exactly in both engines, and the
cold DCP rows must match the TP-only rows.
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

MAX_TOKENS = 4
PROMPT_TOKENS = 1000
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


def _collect_rows(vllm_runner, tp_size: int, dcp_size: int) -> np.ndarray:
    """Return the cold rows after checking prefix-cache and CPU-reload rows."""
    model_info = HF_EXAMPLE_MODELS.find_hf_info(MODEL)
    params = SamplingParams(temperature=0, max_tokens=MAX_TOKENS, ignore_eos=True)
    rng = np.random.default_rng(0)
    prompt = _random_prompt(rng, PROMPT_TOKENS)
    with vllm_runner(
        MODEL,
        trust_remote_code=model_info.trust_remote_code,
        dtype="bfloat16",
        max_model_len=2048,
        block_size=64,
        tensor_parallel_size=tp_size,
        decode_context_parallel_size=dcp_size,
        enforce_eager=True,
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

        def generate(prompts: list[TokensPrompt]) -> list[np.ndarray]:
            outputs = llm.generate(prompts, params, use_tqdm=False)
            for output in outputs:
                rows = output.outputs[0].routed_experts
                assert rows is not None
                assert rows.dtype == np.uint8
                assert rows.shape[0] == PROMPT_TOKENS + MAX_TOKENS - 1
                assert rows.max() < NUM_EXPERTS
                assert not rows[:, :FIRST_MOE_LAYER].any()
            return outputs

        cold = generate([prompt])[0]
        cold_rows = cold.outputs[0].routed_experts

        gpu_hit = generate([prompt])[0]
        num_cached = gpu_hit.num_cached_tokens or 0
        assert num_cached > 0, "Expected a GPU prefix-cache hit"
        np.testing.assert_array_equal(
            gpu_hit.outputs[0].routed_experts[:num_cached],
            cold_rows[:num_cached],
            err_msg=f"Rows changed within the {num_cached}-token GPU hit",
        )

        # The AuxOutput connector retains rows for twice the GPU block count
        # with a KV connector: 1.5x the GPU cache evicts the prompt from the
        # GPU and keeps its rows. Prefix-cache resets would drop the rows.
        cache_config = llm.llm_engine.vllm_config.cache_config
        assert cache_config.num_gpu_blocks is not None
        # Each DCP rank holds block_size tokens of a scheduler block.
        gpu_tokens = cache_config.num_gpu_blocks * cache_config.block_size * dcp_size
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
        cpu_hit = generate([prompt])[0]
        assert _loaded_cpu_blocks(llm) > loaded_before, "Expected a CPU KV reload"
        num_cached = cpu_hit.num_cached_tokens or 0
        assert num_cached > 0
        np.testing.assert_array_equal(
            cpu_hit.outputs[0].routed_experts[:num_cached],
            cold_rows[:num_cached],
            err_msg=f"Rows changed within the {num_cached}-token CPU reload",
        )
    return cold_rows


@pytest.mark.parametrize(
    "dcp_size",
    [
        pytest.param(2, marks=multi_gpu_marks(num_gpus=2)),
        pytest.param(4, marks=multi_gpu_marks(num_gpus=4)),
    ],
)
def test_dcp_routed_experts_match_tp(vllm_runner, dcp_size: int, monkeypatch):
    if not (current_platform.is_cuda() and current_platform.has_device_capability(90)):
        pytest.skip("MLA+DCP requires CUDA compute capability 9.0 or higher")
    HF_EXAMPLE_MODELS.find_hf_info(MODEL).check_available_online(on_fail="skip")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    envs.disable_envs_cache()

    tp_rows = _collect_rows(vllm_runner, tp_size=dcp_size, dcp_size=1)
    dcp_rows = _collect_rows(vllm_runner, tp_size=dcp_size, dcp_size=dcp_size)

    # DCP changes the attention reduction order, so a near-tied expert may
    # flip. A row shifted by one token shares far fewer experts.
    tp_moe = tp_rows[:, FIRST_MOE_LAYER:]
    dcp_moe = dcp_rows[:, FIRST_MOE_LAYER:]
    overlap = _topk_overlap(dcp_moe, tp_moe)
    shifted = _topk_overlap(dcp_moe[1:], tp_moe[:-1])
    assert overlap.mean() >= 0.9, f"{overlap.mean()=}"
    assert overlap.mean(axis=-1).min() >= 0.5, f"{overlap.mean(axis=-1).min()=}"
    assert shifted.mean() < 0.8 * overlap.mean(), f"{shifted.mean()=}"
