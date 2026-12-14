# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import pytest

from tests.models.utils import check_logprobs_close
from tests.utils import single_gpu_only
from vllm import SamplingParams, TokensPrompt
from vllm.config import CompilationConfig, CUDAGraphMode
from vllm.model_executor.layers.mamba.abstract import get_mamba_num_speculative_blocks
from vllm.platforms import current_platform

from ...utils import get_spec_decode_metric_value

PLACEHOLDER_REGRESSION_MODEL = "Qwen/Qwen3.5-0.8B-Base"
PLACEHOLDER_REGRESSION_PROMPT = "The capital of France is"
PLACEHOLDER_REGRESSION_MAX_TOKENS = 16
PLACEHOLDER_REGRESSION_ALLOWED_TOKEN_ID = 42
PLACEHOLDER_REGRESSION_NUM_SPEC_TOKENS = 3


@single_gpu_only
def test_mtp_prefill_only_single_token_prefix_hit(vllm_runner):
    """A repeated prompt can use its cached Mamba state with zero draft slots."""
    with vllm_runner(
        "Qwen/Qwen3.5-0.8B",
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": 3,
            "prefill_skip_draft_verification": True,
        },
        kv_transfer_config={
            "kv_connector": "SimpleCPUOffloadConnector",
            "kv_role": "kv_producer",
            "kv_connector_extra_config": {"num_cpu_blocks": 1, "lazy_offload": True},
        },
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_model_len=2048,
        max_num_seqs=1,
        block_size=None,
        limit_mm_per_prompt={"image": 0, "video": 0},
        compilation_config=CompilationConfig(
            prefill_cudagraph_capture_token_sizes=[1],
            decode_cudagraph_capture_request_sizes=[1],
        ),
    ) as runner:
        config = runner.llm.llm_engine.vllm_config
        assert config.num_speculative_tokens == 3
        assert get_mamba_num_speculative_blocks(config) == 0
        block_size = config.cache_config.mamba_block_size
        assert block_size is not None
        text = "Paris, France. " * block_size + PLACEHOLDER_REGRESSION_PROMPT
        token_ids = runner.llm.get_tokenizer().encode(text)
        prompt = TokensPrompt(prompt_token_ids=token_ids[-(block_size + 1) :])
        params = SamplingParams(temperature=0, max_tokens=1)
        (cold,) = runner.llm.generate([prompt], params)
        (hit,) = runner.llm.generate([prompt], params)
        assert hit.num_cached_tokens == block_size
        assert hit.outputs[0].token_ids == cold.outputs[0].token_ids


@single_gpu_only
def test_mtp_one_token_prompt_behind_decode_matches_alone(vllm_runner):
    """A 1-token prompt admitted while another request decodes must match its
    output when run alone: placeholder drafts in its first (prefill) step would
    be folded into the GDN state.
    """
    params = SamplingParams(temperature=0, max_tokens=16, logprobs=5)
    with vllm_runner(
        "Qwen/Qwen3.5-0.8B",
        speculative_config={"method": "mtp", "num_speculative_tokens": 2},
        max_model_len=256,
        limit_mm_per_prompt={"image": 0, "video": 0},
        disable_log_stats=False,
    ) as runner:
        tokenizer = runner.llm.get_tokenizer()
        prompt = TokensPrompt(prompt_token_ids=tokenizer.encode("My"))
        assert len(prompt["prompt_token_ids"]) == 1
        (alone,) = runner.llm.generate([prompt], params)

        engine = runner.llm.llm_engine
        long_ids = tokenizer.encode("Write a long story about a lighthouse keeper.")
        engine.add_request(
            "long",
            TokensPrompt(prompt_token_ids=long_ids),
            SamplingParams(temperature=0, max_tokens=64, ignore_eos=True),
        )
        num_decoded = 0
        while num_decoded < 4:
            for out in engine.step():
                if out.request_id == "long":
                    num_decoded = len(out.outputs[0].token_ids)
        engine.add_request("short", prompt, params)
        behind = None
        while behind is None:
            for out in engine.step():
                if out.request_id == "short" and out.finished:
                    behind = out
        num_drafts = get_spec_decode_metric_value(
            runner.llm.get_metrics(), "vllm:spec_decode_num_drafts"
        )

    assert num_drafts > 0, "MTP drafter did not run"
    a, b = alone.outputs[0], behind.outputs[0]
    check_logprobs_close(
        outputs_0_lst=[(list(a.token_ids), a.text, a.logprobs)],
        outputs_1_lst=[(list(b.token_ids), b.text, b.logprobs)],
        name_0="alone",
        name_1="behind_decode",
    )


@pytest.mark.parametrize(
    "cudagraph_mode",
    [CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_AND_PIECEWISE],
    ids=["piecewise", "full-and-piecewise"],
)
@single_gpu_only
def test_mtp_rejected_placeholders_match_greedy_token_ids(
    cudagraph_mode: CUDAGraphMode,
    vllm_runner,
):
    """Rejected MTP padding must not alter the non-speculative token stream."""
    common_kwargs: dict[str, Any] = {
        "block_size": None,
        "max_model_len": 256,
        "max_num_seqs": 1,
        "enable_chunked_prefill": None,
        "limit_mm_per_prompt": {"image": 0, "video": 0},
        "attention_backend": ("TRITON_ATTN" if current_platform.is_rocm() else "auto"),
    }
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=PLACEHOLDER_REGRESSION_MAX_TOKENS,
        ignore_eos=True,
        allowed_token_ids=[PLACEHOLDER_REGRESSION_ALLOWED_TOKEN_ID],
        logprobs=1,
    )

    def generate_token_ids(runner) -> tuple[int, ...]:
        outputs = runner.llm.generate([PLACEHOLDER_REGRESSION_PROMPT], sampling_params)
        assert outputs and outputs[0].outputs, "Expected one completion"
        token_ids = tuple(outputs[0].outputs[0].token_ids)
        assert len(token_ids) == PLACEHOLDER_REGRESSION_MAX_TOKENS
        return token_ids

    def compilation_config() -> CompilationConfig:
        return CompilationConfig(
            cudagraph_mode=cudagraph_mode,
            cudagraph_capture_sizes=[1, PLACEHOLDER_REGRESSION_NUM_SPEC_TOKENS + 1],
        )

    with vllm_runner(
        PLACEHOLDER_REGRESSION_MODEL,
        compilation_config=compilation_config(),
        **common_kwargs,
    ) as ref_runner:
        ref_mode = (
            ref_runner.llm.llm_engine.vllm_config.compilation_config.cudagraph_mode
        )
        assert ref_mode == cudagraph_mode
        ref_token_ids = generate_token_ids(ref_runner)
        expected_token_ids = (PLACEHOLDER_REGRESSION_ALLOWED_TOKEN_ID,) * (
            PLACEHOLDER_REGRESSION_MAX_TOKENS
        )
        assert ref_token_ids == expected_token_ids

    with vllm_runner(
        PLACEHOLDER_REGRESSION_MODEL,
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": PLACEHOLDER_REGRESSION_NUM_SPEC_TOKENS,
            "max_model_len": 256,
            "rejection_sample_method": "synthetic",
            "synthetic_acceptance_rates": [0.0]
            * PLACEHOLDER_REGRESSION_NUM_SPEC_TOKENS,
        },
        disable_log_stats=False,
        compilation_config=compilation_config(),
        **common_kwargs,
    ) as spec_runner:
        spec_mode = (
            spec_runner.llm.llm_engine.vllm_config.compilation_config.cudagraph_mode
        )
        assert spec_mode == cudagraph_mode
        spec_token_ids = generate_token_ids(spec_runner)
        metrics = spec_runner.llm.get_metrics()
        num_drafts = get_spec_decode_metric_value(
            metrics, "vllm:spec_decode_num_drafts"
        )
        num_draft_tokens = get_spec_decode_metric_value(
            metrics, "vllm:spec_decode_num_draft_tokens"
        )
        num_accepted_tokens = get_spec_decode_metric_value(
            metrics, "vllm:spec_decode_num_accepted_tokens"
        )

    assert num_drafts > 0, "MTP drafter did not run"
    assert num_draft_tokens > 0, "MTP drafter did not produce draft tokens"
    assert num_accepted_tokens == 0, "Synthetic sampler accepted a draft token"
    assert spec_token_ids == ref_token_ids, (
        f"MTP changed greedy token ids under {cudagraph_mode.name}:\n"
        f"  reference={ref_token_ids}\n"
        f"  speculative={spec_token_ids}"
    )
