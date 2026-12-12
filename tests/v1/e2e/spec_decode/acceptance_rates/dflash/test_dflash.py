# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, replace

import pytest

from tests.evals.gsm8k.gsm8k_eval import evaluate_gsm8k_offline
from tests.utils import single_gpu_only
from vllm import SamplingParams
from vllm.config import CompilationConfig
from vllm.platforms import current_platform

from ...utils import (
    assert_request_outputs_match,
    compute_acceptance_len,
    get_test_prompts,
)
from ..utils import run_acceptance_length_eval


@dataclass(frozen=True, slots=True)
class DFlashCorrectnessConfig:
    model: str
    draft_model: str
    expected_accuracy: float
    expected_acceptance_len: float
    num_speculative_tokens: int = 16
    max_model_len: int = 4096
    max_num_seqs: int = 128
    num_questions: int = 1319
    use_chat_completions: bool = False
    enforce_eager: bool = False
    disable_flashinfer_sampler: bool = False
    language_model_only: bool = False
    chat_template_kwargs: dict[str, object] | None = None
    dtype: str = "auto"


QWEN3_DFLASH = DFlashCorrectnessConfig(
    model="Qwen/Qwen3-8B",
    draft_model="z-lab/Qwen3-8B-DFlash-b16",
    expected_accuracy=0.8,
    expected_acceptance_len=3.5,
)

QWEN3_8_DFLASH2_NVFP4 = DFlashCorrectnessConfig(
    model="nvidia/Qwen3.8-27B-NVFP4",
    draft_model="z-lab/Qwen3.8-27B-DFlash2",
    expected_accuracy=0.90,
    expected_acceptance_len=6.14 * 0.95,
    num_speculative_tokens=7,
    max_num_seqs=32,
    use_chat_completions=True,
    language_model_only=True,
    chat_template_kwargs={"enable_thinking": False},
)

# Anchor-first DFlash2 draft (`sample_from_anchor: true`): K queries per request.
QWEN3_8_DFLASH2_ANCHOR = DFlashCorrectnessConfig(
    model="Qwen/Qwen3.8-27B",
    draft_model="DaoCloud/Qwen3.8-27B-DFlash2-Exp",
    expected_accuracy=0.90,
    expected_acceptance_len=6.03 * 0.95,
    num_speculative_tokens=7,
    max_num_seqs=32,
    use_chat_completions=True,
    language_model_only=True,
    chat_template_kwargs={"enable_thinking": False},
)

QWEN3_8_DSPINE = DFlashCorrectnessConfig(
    model="Qwen/Qwen3.8-27B",
    draft_model="tencent/Qwen3.8-27B-DSpine-b16",
    expected_accuracy=0.90,
    expected_acceptance_len=7.87 * 0.95,
    num_speculative_tokens=15,
    max_num_seqs=32,
    use_chat_completions=True,
    language_model_only=True,
    chat_template_kwargs={"enable_thinking": False},
)

QWEN3_5_4B_DFLASH2 = DFlashCorrectnessConfig(
    model="Qwen/Qwen3.5-4B",
    draft_model="vllm/Qwen3.5-4B-DFlash2",
    expected_accuracy=0.8,
    expected_acceptance_len=4.55 * 0.9,
    num_speculative_tokens=15,
    max_num_seqs=32,
    use_chat_completions=True,
    language_model_only=True,
    chat_template_kwargs={"enable_thinking": False},
)

# A float16 target with its bfloat16-trained draft, which keeps bfloat16: cast
# to float16, it overflows and never gets a draft accepted.
QWEN3_5_4B_DFLASH2_FP16_TARGET = replace(QWEN3_5_4B_DFLASH2, dtype="float16")

LAGUNA_DFLASH_NVFP4 = DFlashCorrectnessConfig(
    model="poolside/Laguna-XS-2.1-NVFP4",
    draft_model="poolside/Laguna-XS-2.1-DFlash-NVFP4",
    expected_accuracy=0.7,  # Standard GSM8K sanity floor.
    expected_acceptance_len=3.05 * 0.9,
    num_speculative_tokens=15,
    max_model_len=8192,
    max_num_seqs=32,
    num_questions=200,
    use_chat_completions=True,
    enforce_eager=True,
    disable_flashinfer_sampler=True,
)


def test_dflash_reference_acceptance_lengths(vllm_runner):
    run_acceptance_length_eval(
        vllm_runner,
        spec_config={
            "model": QWEN3_DFLASH.model,
            "speculative_config": {
                "method": "dflash",
                "model": QWEN3_DFLASH.draft_model,
                "num_speculative_tokens": QWEN3_DFLASH.num_speculative_tokens,
                "max_model_len": 32768,
            },
            "max_model_len": 32768,
            "max_num_seqs": 128,
            "enforce_eager": False,
            "disable_log_stats": False,
        },
        # Table 1 in https://arxiv.org/pdf/2602.06036.
        expected_acceptance_lengths={
            "mt-bench": 4.24,
            "humaneval": 6.50,
            "gsm8k": 6.54 * 0.975,
        },
        chat_template_kwargs={"enable_thinking": False},
    )


@single_gpu_only
@pytest.mark.parametrize(
    "config",
    [
        pytest.param(QWEN3_DFLASH, id="qwen3"),
        pytest.param(LAGUNA_DFLASH_NVFP4, id="laguna-nvfp4"),
        pytest.param(QWEN3_8_DFLASH2_NVFP4, id="qwen3.8-dflash2-nvfp4"),
        pytest.param(QWEN3_8_DFLASH2_ANCHOR, id="qwen3.8-dflash2-anchor"),
        pytest.param(QWEN3_8_DSPINE, id="qwen3.8-dspine"),
        pytest.param(QWEN3_5_4B_DFLASH2, id="qwen3.5-4b-dflash2"),
        pytest.param(
            QWEN3_5_4B_DFLASH2_FP16_TARGET, id="qwen3.5-4b-dflash2-fp16-target"
        ),
    ],
)
def test_dflash_correctness(
    monkeypatch: pytest.MonkeyPatch,
    config: DFlashCorrectnessConfig,
    vllm_runner,
):
    """Guard GSM8K accuracy and batched acceptance length for DFlash models."""
    if config.disable_flashinfer_sampler:
        monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "0")

    with vllm_runner(
        config.model,
        dtype=config.dtype,
        block_size=None,
        speculative_config={
            "method": "dflash",
            "model": config.draft_model,
            "num_speculative_tokens": config.num_speculative_tokens,
            "max_model_len": config.max_model_len,
        },
        max_model_len=config.max_model_len,
        max_num_seqs=config.max_num_seqs,
        enforce_eager=config.enforce_eager,
        disable_log_stats=False,
        enable_chunked_prefill=None,
        compilation_config=CompilationConfig(),
        language_model_only=config.language_model_only,
    ) as spec_runner:
        spec_llm = spec_runner.llm
        results = evaluate_gsm8k_offline(
            spec_llm,
            num_questions=config.num_questions,
            use_chat_completions=config.use_chat_completions,
            chat_template_kwargs=config.chat_template_kwargs,
        )
        accuracy = results["accuracy"]
        acceptance_len = compute_acceptance_len(spec_llm.get_metrics())
        context = f"DFlash target={config.model}, draft={config.draft_model}"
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


@single_gpu_only
def test_dflash2_draft_lm_head_quantization(
    sampling_config: SamplingParams,
    vllm_runner,
):
    """A quantized draft copy of the shared lm_head only changes drafting:
    greedy outputs match stock DFlash2 and acceptance stays within 10%."""
    config = QWEN3_5_4B_DFLASH2
    prompts = get_test_prompts(mm_enabled=False)
    results = {}
    # NVFP4 needs a CUDA W4A16 kernel.
    quants = (None, "fp8", "nvfp4") if current_platform.is_cuda() else (None, "fp8")
    for quant in quants:
        with vllm_runner(
            config.model,
            block_size=None,
            enable_chunked_prefill=None,
            max_model_len=2048,
            gpu_memory_utilization=0.8,
            language_model_only=config.language_model_only,
            speculative_config={
                "method": "dflash",
                "model": config.draft_model,
                "num_speculative_tokens": config.num_speculative_tokens,
                "draft_lm_head_quantization": quant,
                "attention_backend": "FLASHINFER",
            },
            attention_config={"backend": "FLASHINFER"},
            disable_log_stats=False,
        ) as runner:
            outputs = runner.llm.chat(
                prompts,
                sampling_config,
                chat_template_kwargs=config.chat_template_kwargs,
            )
            results[quant] = (outputs, compute_acceptance_len(runner.llm.get_metrics()))

    ref_outputs, ref_al = results.pop(None)
    for quant, (outputs, al) in results.items():
        assert_request_outputs_match(
            ref_outputs,
            outputs,
            # Not bit-exact: a different acceptance length changes the target's
            # verify batch shapes, which can flip a near-tied greedy token.
            required_matches=int(0.8 * len(ref_outputs)) + 1,
            context=f"draft_lm_head_quantization={quant}",
        )
        assert al >= 0.9 * ref_al, (
            f"{quant}: acceptance length {al:.3f} vs {ref_al:.3f}"
        )
