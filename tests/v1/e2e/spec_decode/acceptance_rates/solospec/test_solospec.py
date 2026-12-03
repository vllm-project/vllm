# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import pytest

from tests.evals.gsm8k.gsm8k_eval import evaluate_gsm8k_offline
from tests.utils import single_gpu_only
from vllm.config import CompilationConfig

from ...utils import compute_acceptance_len


@dataclass(frozen=True)
class SoloSpecCorrectnessConfig:
    model: str
    adapter: str
    num_speculative_tokens: int
    expected_accuracy: float
    expected_acceptance_len: float
    # SoloSpec refuses prefix caching on a hybrid target.
    enable_prefix_caching: bool = True


QWEN3_SOLOSPEC = SoloSpecCorrectnessConfig(
    model="Qwen/Qwen3-8B",
    adapter="nvidia/qwen3-8b-solospec-draft",
    num_speculative_tokens=15,
    expected_accuracy=0.86,  # 0.889 without speculation (GB200)
    expected_acceptance_len=6.47 * 0.9,
)

LIGHTNING_SOLOSPEC_NVFP4 = SoloSpecCorrectnessConfig(
    model="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
    adapter="nvidia/nemotron-3.5-lightning-solospec-draft",
    num_speculative_tokens=11,
    expected_accuracy=0.81,  # 0.843 without speculation (GB200)
    expected_acceptance_len=7.27 * 0.9,
    enable_prefix_caching=False,
)


@single_gpu_only
@pytest.mark.parametrize(
    "config",
    [
        pytest.param(QWEN3_SOLOSPEC, id="qwen3"),
        pytest.param(LIGHTNING_SOLOSPEC_NVFP4, id="lightning-nvfp4"),
    ],
)
def test_solospec_correctness(config: SoloSpecCorrectnessConfig, vllm_runner):
    """Guard GSM8K accuracy and batched acceptance length for SoloSpec."""
    with vllm_runner(
        config.model,
        speculative_config={
            "method": "solospec",
            "num_speculative_tokens": config.num_speculative_tokens,
            "speculator_options": {"adapter_path": config.adapter},
        },
        max_model_len=4096,
        max_num_seqs=32,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=config.enable_prefix_caching,
        disable_log_stats=False,
        enable_chunked_prefill=None,
        compilation_config=CompilationConfig(),
    ) as spec_runner:
        spec_llm = spec_runner.llm
        accuracy = evaluate_gsm8k_offline(spec_llm)["accuracy"]
        acceptance_len = compute_acceptance_len(spec_llm.get_metrics())
        context = f"SoloSpec target={config.model}, adapter={config.adapter}"
        print(
            f"{context}: GSM8K accuracy={accuracy:.3f}, "
            f"acceptance_len={acceptance_len:.2f}"
        )

        assert accuracy >= config.expected_accuracy, (
            f"{context}: GSM8K accuracy {accuracy:.3f} is below "
            f"{config.expected_accuracy:.3f}; acceptance_len={acceptance_len:.3f}"
        )
        assert acceptance_len >= config.expected_acceptance_len, (
            f"{context}: acceptance_len {acceptance_len:.3f} is below "
            f"{config.expected_acceptance_len:.3f}; accuracy={accuracy:.3f}"
        )
