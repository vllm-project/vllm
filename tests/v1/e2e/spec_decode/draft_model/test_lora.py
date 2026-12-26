# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""This script contains:
1. test lora with speculative decoding for batch inference
"""

import pytest
import torch

import vllm.envs as envs
from vllm import SamplingParams
from vllm.config import CompilationConfig
from vllm.lora.request import LoRARequest
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

from ..utils import assert_request_outputs_match

LORA_TEST_PROMPT_MAP: dict[str, str] = {}

LORA_TEST_PROMPT_MAP["vllm/qwen-linear-algebra-coder"] = """
### INSTRUCTION:
You are an AI assistant that generates Python code to solve linear
algebra problems.

### PROBLEM:
Find the eigenvalues and eigenvectors of the following 3x3 matrix:
[[3, 2, 0],
 [2, 3, 0],
 [0, 0, 2]]

### OUTPUT FORMAT (STRICT):
Numbers should be represented as integers only.

### PYTHON SOLUTION:
"""

SEED = 42


@pytest.mark.parametrize(
    "model_setup",
    [
        (
            "eagle3",
            "Qwen/Qwen3-1.7B",
            "AngelSlim/Qwen3-1.7B_eagle3",
            "vllm/qwen-linear-algebra-coder",
            1,
        )
    ],
)
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Requires CUDA or ROCm"
)
def test_batch_inference_correctness(
    monkeypatch: pytest.MonkeyPatch,
    model_setup: tuple[str, str, str, str, int],
    vllm_runner,
):
    """Compare the outputs of a LLM with only Lora and a LLM with both SD and Lora.
    Should be the same and no failure when doing batch inference.
    model_setup: (method, model_name, spec_model_name, lora_path, tp_size)
    """
    with monkeypatch.context() as m:
        m.setenv("VLLM_BATCH_INVARIANT", "1")
        m.setattr(envs, "VLLM_BATCH_INVARIANT", True)
        set_random_seed(SEED)
        m.setattr(torch.backends.cudnn, "benchmark", False)
        m.setattr(torch.backends.cudnn, "deterministic", True)

        method, model_name, spec_model_name, lora_path, tp_size = model_setup

        prompts = [LORA_TEST_PROMPT_MAP[lora_path]] * 100
        lora_request = LoRARequest("adapter", 1, lora_path)
        sampling_params = SamplingParams(
            temperature=0.0, top_p=1.0, top_k=-1, seed=SEED, max_tokens=128
        )

        # without speculative decoding
        with vllm_runner(
            model_name,
            block_size=None,
            tensor_parallel_size=tp_size,
            max_model_len=2048,
            max_num_seqs=4,
            enable_lora=True,
            max_loras=1,
            max_cpu_loras=1,
            max_lora_rank=16,
            enable_chunked_prefill=None,
            compilation_config=CompilationConfig(),
        ) as ref_runner:
            ref_outputs = ref_runner.llm.generate(
                prompts, sampling_params, lora_request=lora_request
            )

        with vllm_runner(
            model_name,
            block_size=None,
            tensor_parallel_size=tp_size,
            speculative_config={
                "method": method,
                "model": spec_model_name,
                "num_speculative_tokens": 3,
                "max_model_len": 2048,
            },
            max_model_len=2048,
            max_num_seqs=4,
            enable_lora=True,
            max_loras=1,
            max_cpu_loras=1,
            max_lora_rank=16,
            enable_chunked_prefill=None,
            compilation_config=CompilationConfig(),
        ) as spec_runner:
            lora_spec_outputs = spec_runner.llm.generate(
                prompts, sampling_params, lora_request=lora_request
            )

        # Under greedy verification, the spec-decode output should equal the
        # non-spec output (modulo FP noise from the target's verify-path matmul
        # running at seqlen num_speculative_tokens+1 vs 1). 90% leaves slack.
        assert_request_outputs_match(
            ref_outputs,
            lora_spec_outputs,
            required_matches=int(0.90 * len(ref_outputs)) + 1,
            context=(
                f"LoRA + {method}: target={model_name}, draft={spec_model_name}, "
                f"adapter={lora_path}"
            ),
        )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Requires CUDA or ROCm"
)
def test_mixed_lora_batch_adaptive_verification(
    monkeypatch: pytest.MonkeyPatch, vllm_runner
):
    """Adaptive verification sets each request's draft count on the device, so
    LoRA and base requests sharing a batch must keep their own adapters: the
    output must match the same batch verified in full."""
    lora_path = "vllm/qwen-linear-algebra-coder"
    prompts = [LORA_TEST_PROMPT_MAP[lora_path]] * 64
    lora_request = LoRARequest("adapter", 1, lora_path)
    lora_requests = [lora_request if i % 2 else None for i in range(len(prompts))]
    sampling_params = SamplingParams(temperature=0.0, seed=SEED, max_tokens=128)
    outputs = []
    with monkeypatch.context() as m:
        m.setenv("VLLM_BATCH_INVARIANT", "1")
        m.setattr(envs, "VLLM_BATCH_INVARIANT", True)
        for adaptive in (False, True):
            set_random_seed(SEED)
            with vllm_runner(
                "Qwen/Qwen3-1.7B",
                speculative_config={
                    "method": "eagle3",
                    "model": "AngelSlim/Qwen3-1.7B_eagle3",
                    "num_speculative_tokens": 3,
                    "enable_adaptive_verification": adaptive,
                },
                max_model_len=2048,
                max_num_seqs=16,
                enable_lora=True,
                max_loras=1,
                max_lora_rank=16,
            ) as runner:
                outputs.append(
                    runner.llm.generate(
                        prompts, sampling_params, lora_request=lora_requests
                    )
                )

    assert_request_outputs_match(
        outputs[0],
        outputs[1],
        required_matches=int(0.90 * len(prompts)) + 1,
        context="LoRA + eagle3 with and without adaptive verification",
    )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Requires CUDA or ROCm"
)
def test_mixed_lora_batch_adaptive_verification_trimmed_budget(
    monkeypatch: pytest.MonkeyPatch, vllm_runner
):
    """Same check as above with a larger batch of varied prompts, where the
    draft budget regularly falls below the scheduled drafts and adaptive
    verification trims requests of both kinds within a step."""
    lora_path = "vllm/qwen-linear-algebra-coder"
    topics = [
        "the French revolution",
        "photosynthesis",
        "a haiku about rain",
        "how to sort a list in python",
        "quantum tunnelling",
        "a recipe for pho",
        "the history of Rome",
        "TCP congestion control",
    ]
    prompts = [
        f"Write about {topics[i % len(topics)]}, variant {i}." for i in range(128)
    ]
    lora_request = LoRARequest("adapter", 1, lora_path)
    lora_requests = [lora_request if i % 2 else None for i in range(len(prompts))]
    sampling_params = SamplingParams(temperature=0.0, seed=SEED, max_tokens=128)
    outputs = []
    with monkeypatch.context() as m:
        m.setenv("VLLM_BATCH_INVARIANT", "1")
        m.setattr(envs, "VLLM_BATCH_INVARIANT", True)
        for adaptive in (False, True):
            set_random_seed(SEED)
            with vllm_runner(
                "Qwen/Qwen3-1.7B",
                speculative_config={
                    "method": "eagle3",
                    "model": "AngelSlim/Qwen3-1.7B_eagle3",
                    "num_speculative_tokens": 3,
                    "enable_adaptive_verification": adaptive,
                },
                max_model_len=2048,
                max_num_seqs=64,
                enable_lora=True,
                max_loras=1,
                max_lora_rank=16,
            ) as runner:
                outputs.append(
                    runner.llm.generate(
                        prompts, sampling_params, lora_request=lora_requests
                    )
                )

    assert_request_outputs_match(
        outputs[0],
        outputs[1],
        required_matches=int(0.90 * len(prompts)) + 1,
        context="LoRA + eagle3 with and without adaptive verification, trimmed",
    )
