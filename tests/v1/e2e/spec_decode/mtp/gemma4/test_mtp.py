# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import check_logprobs_close
from tests.utils import single_gpu_only
from vllm import SamplingParams
from vllm.platforms import current_platform
from vllm.v1.metrics.reader import Vector

from .._correctness import check_mtp_correctness


@pytest.mark.parametrize(
    ["model_setup", "mm_enabled", "expected_accuracy_threshold"],
    [
        (
            ("mtp", "google/gemma-4-E4B-it", 1, "google/gemma-4-E4B-it-assistant"),
            False,
            0.50,
        ),  # gemma4 MTP with assistant model, ref: ~62%
    ],
    ids=["gemma4-e4b"],
)
@single_gpu_only
def test_mtp_correctness(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    model_setup: tuple[str, str, int, str | None],
    mm_enabled: bool,
    expected_accuracy_threshold: float,
    vllm_runner,
):
    check_mtp_correctness(
        monkeypatch,
        sampling_config,
        model_setup,
        mm_enabled,
        expected_accuracy_threshold,
        vllm_runner,
    )


@single_gpu_only
def test_gemma4_mtp_draft_early_exit(vllm_runner):
    """Fixed-position draft steps must preserve greedy target outputs."""
    prompts = ["The first ten prime numbers are", "def binary_search(arr, target):\n"]
    adaptive = {"enable_adaptive_verification": True}
    # Only CUDA can stop drafting with a graph WHILE node.
    if current_platform.is_cuda():
        modes = ({**adaptive, "draft_early_exit": True}, adaptive)
    else:
        modes = ({}, adaptive)

    outputs = []
    for options in modes:
        with vllm_runner(
            "google/gemma-4-E4B-it",
            language_model_only=True,
            block_size=None,
            enable_chunked_prefill=None,
            max_model_len=512,
            max_num_seqs=len(prompts),
            disable_log_stats=False,
            compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
            speculative_config={
                "method": "mtp",
                "model": "google/gemma-4-E4B-it-assistant",
                "num_speculative_tokens": 7,
                **options,
            },
        ) as runner:
            outputs.append(runner.generate_greedy_logprobs(prompts, 32, 5))
            # The first draft token comes from prefill, before the decode loop.
            assert any(
                isinstance(m, Vector)
                and m.name == "vllm:spec_decode_num_accepted_tokens_per_pos"
                and m.values[1] > 0
                for m in runner.llm.get_metrics()
            )

    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0=str(modes[0]),
        name_1=str(modes[1]),
    )
