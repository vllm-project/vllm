# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""This script contains:
1. test lora with speculative decoding for batch inference
2. test lora adapters of the draft model
"""

import json
from pathlib import Path

import pytest
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file

import vllm.envs as envs
from vllm import SamplingParams
from vllm.config import CompilationConfig
from vllm.lora.request import LoRARequest
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

from ..utils import assert_request_outputs_match, compute_acceptance_rate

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


def _write_random_draft_adapter(path: Path, draft_model_name: str) -> None:
    """A rank-8 adapter on the drafter's MLP output with random weights, which
    wrecks the drafter's predictions."""
    config = json.loads(
        Path(hf_hub_download(draft_model_name, "config.json")).read_text()
    )
    hidden_size, intermediate_size = config["hidden_size"], config["intermediate_size"]
    generator = torch.Generator().manual_seed(SEED)
    prefix = "base_model.model.layers.0.mlp.down_proj"
    save_file(
        {
            f"{prefix}.lora_A.weight": torch.randn(
                8, intermediate_size, generator=generator
            ),
            f"{prefix}.lora_B.weight": torch.randn(hidden_size, 8, generator=generator),
        },
        path / "adapter_model.safetensors",
    )
    (path / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 8,
                "lora_alpha": 8,
                "target_modules": ["down_proj"],
                "bias": "none",
            }
        )
    )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Requires CUDA or ROCm"
)
def test_draft_lora_changes_only_its_requests_drafts(
    monkeypatch: pytest.MonkeyPatch, vllm_runner, tmp_path: Path
):
    """A draft adapter changes how well its requests draft, never what they
    generate: a random one lowers the acceptance of the requests that select
    it and leaves their outputs, and the other requests, unchanged."""
    model_name, draft_model_name = "Qwen/Qwen3-1.7B", "AngelSlim/Qwen3-1.7B_eagle3"
    _write_random_draft_adapter(tmp_path, draft_model_name)
    draft_only = LoRARequest("random-draft", 1, draft_lora_path=str(tmp_path))
    prompts = [LORA_TEST_PROMPT_MAP["vllm/qwen-linear-algebra-coder"]] * 16
    sampling_params = SamplingParams(temperature=0.0, max_tokens=128)

    with monkeypatch.context() as m:
        m.setenv("VLLM_BATCH_INVARIANT", "1")
        m.setattr(envs, "VLLM_BATCH_INVARIANT", True)
        with vllm_runner(
            model_name,
            block_size=None,
            speculative_config={
                "method": "eagle3",
                "model": draft_model_name,
                "num_speculative_tokens": 3,
                "max_model_len": 2048,
            },
            max_model_len=2048,
            max_num_seqs=8,
            enable_draft_lora=True,
            max_loras=1,
            max_lora_rank=8,
            enable_chunked_prefill=None,
            disable_log_stats=False,
            compilation_config=CompilationConfig(),
        ) as runner:
            llm = runner.llm
            start = llm.get_metrics()
            base_outputs = llm.generate(prompts, sampling_params)
            after_base = llm.get_metrics()
            adapter_outputs = llm.generate(
                prompts, sampling_params, lora_request=draft_only
            )
            after_adapter = llm.get_metrics()
            mixed_outputs = llm.generate(
                prompts, sampling_params, lora_request=[None, draft_only] * 8
            )

    base_rate = compute_acceptance_rate(after_base, start)
    adapter_rate = compute_acceptance_rate(after_adapter, after_base)
    assert base_rate > 0
    assert adapter_rate < 0.5 * base_rate
    for outputs in (adapter_outputs, mixed_outputs):
        assert_request_outputs_match(
            base_outputs,
            outputs,
            required_matches=int(0.90 * len(base_outputs)) + 1,
            context="draft-only LoRA adapter on eagle3",
        )
