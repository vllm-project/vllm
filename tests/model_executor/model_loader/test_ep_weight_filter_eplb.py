# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Loading MoE checkpoints with EPLB, end to end on real checkpoints."""

import logging

import pytest

from tests.models.utils import check_logprobs_close
from tests.utils import multi_gpu_marks
from vllm.config import CompilationConfig
from vllm.platforms import current_platform

# Already used by other CI tests. Its 72 routed experts are stored per expert;
# with EP2 and 2 redundant experts each rank holds 37 slots, and rank 1's
# redundant slots replicate experts 0 and 1 from rank 0's plain EP shard.
MODEL = "luccafong/deepseek_mtp_main_random"
PROMPTS = [
    "The capital of France is",
    "The future of AI is",
    "1 + 1 =",
    "def fibonacci(n):",
]
MAX_TOKENS = 16
FILTER_LOG = "EP weight filter: ep_size=2, ep_rank=0, loading 37/72 experts"

# GraniteMoe passes no EPLB settings to its MoE layers and stores its 32 experts
# stacked, one tensor per layer. 32 redundant experts give every expert a copy, so
# about half of the routed tokens go to copies.
STACKED_MOE_MODEL = "ibm-granite/granite-3.1-1b-a400m-instruct"
EPLB_LOG = "EPLB is enabled for MoE part of model"

pytestmark = [
    *multi_gpu_marks(num_gpus=2),
    pytest.mark.skipif(
        not current_platform.is_cuda_alike(),
        reason="Needs a CUDA or ROCm GPU.",
    ),
]


def _eplb_runner(vllm_runner, model, num_redundant_experts, **kwargs):
    return vllm_runner(
        model,
        tensor_parallel_size=2,
        enable_expert_parallel=True,
        enable_eplb=True,
        # A small window and interval make EPLB rebalance mid-generation;
        # synchronous torch_nccl keeps the test independent of NIXL.
        eplb_config={
            "num_redundant_experts": num_redundant_experts,
            "window_size": 2,
            "step_interval": 4,
            "use_async": False,
            "communicator": "torch_nccl",
        },
        max_model_len=2048,
        block_size=None,
        enable_chunked_prefill=None,
        enable_prefix_caching=False,
        enforce_eager=True,
        compilation_config=CompilationConfig(),
        **kwargs,
    )


def test_ep_weight_filter_matches_unfiltered_with_eplb(
    vllm_runner, caplog_mp_spawn, monkeypatch: pytest.MonkeyPatch
):
    # Batch invariance makes the two runs comparable token for token, and
    # spawned workers let caplog_mp_spawn read their logs.
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "0")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    outputs = {}
    for enable_ep_weight_filter in (False, True):
        with (
            caplog_mp_spawn(logging.INFO) as log_holder,
            _eplb_runner(
                vllm_runner,
                MODEL,
                2,
                enable_ep_weight_filter=enable_ep_weight_filter,
            ) as runner,
        ):
            outputs[enable_ep_weight_filter] = runner.generate_greedy(
                PROMPTS, MAX_TOKENS
            )
        assert (FILTER_LOG in log_holder.text) == enable_ep_weight_filter, (
            f"expected the filter {'on' if enable_ep_weight_filter else 'off'}"
        )

    assert outputs[True] == outputs[False]


def test_eplb_redundant_experts_on_stacked_moe_without_eplb_plumbing(
    vllm_runner, caplog_mp_spawn, monkeypatch: pytest.MonkeyPatch
):
    """EPLB reaches a model that doesn't pass it to its MoE layers, and redundant
    experts are filled from the model's stacked checkpoint."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "0")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    outputs = {}
    for num_redundant_experts in (0, 32):
        with (
            caplog_mp_spawn(logging.INFO) as log_holder,
            _eplb_runner(
                vllm_runner, STACKED_MOE_MODEL, num_redundant_experts
            ) as runner,
        ):
            outputs[num_redundant_experts] = runner.generate_greedy_logprobs(
                PROMPTS, MAX_TOKENS, num_logprobs=5
            )
        assert EPLB_LOG in log_holder.text

    # Expert placement differs between the runs, which changes the order of the
    # EP reduction, so compare logprobs rather than exact tokens.
    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[32],
        name_0="no_redundant_experts",
        name_1="redundant_experts",
    )
