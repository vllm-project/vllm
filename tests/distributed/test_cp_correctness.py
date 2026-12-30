# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two-GPU generation checks across TP, PCP, and DCP layouts."""

import math

import pytest
import torch

from tests.models.utils import (
    TokensTextLogprobs,
    check_logprobs_close,
    check_logprobs_shift,
)
from tests.utils import multi_gpu_test
from vllm import LLM, SamplingParams, TokensPrompt
from vllm.config import CUDAGraphMode
from vllm.platforms import current_platform

from .test_context_parallel import _set_flashinfer_test_scales

_SM90 = pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(90),
    reason="Dense FlashMLA requires SM90",
)
_SM100 = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(100),
    reason="Sparse FlashMLA PCP requires SM100",
)
_GLM53_SMALL = "inference-optimization/GLM-5.3-3.5B-A3.3B-small"


def _generate(
    llm: LLM, prompts: list[TokensPrompt] | list[str], *, cached: int | None = None
) -> list[TokensTextLogprobs]:
    params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=8, logprobs=5)
    results = llm.generate(prompts, params, use_tqdm=False)
    outputs = []
    for prompt, result in zip(prompts, results, strict=True):
        if isinstance(prompt, dict):
            assert result.prompt_token_ids == prompt["prompt_token_ids"]
        if cached is not None:
            assert result.num_cached_tokens == cached
        (output,) = result.outputs
        assert len(output.token_ids) == params.max_tokens
        assert output.logprobs is not None
        for token, step in zip(output.token_ids, output.logprobs, strict=True):
            assert token in step and len(step) >= 5
            assert all(math.isfinite(lp.logprob) for lp in step.values())
        outputs.append((list(output.token_ids), output.text, output.logprobs))
    return outputs


def _compare(
    reference: list[TokensTextLogprobs],
    actual: list[TokensTextLogprobs],
    *,
    name_0: str = "TP",
    name_1: str = "CP",
):
    check_logprobs_close(
        outputs_0_lst=reference, outputs_1_lst=actual, name_0=name_0, name_1=name_1
    )
    # Initial bounds for BF16 reduction order and FP8 KV rounding. Check the
    # reported mean and worst shared-context shifts on the first H100 runs.
    check_logprobs_shift(
        outputs_0_lst=reference,
        outputs_1_lst=actual,
        name_0=name_0,
        name_1=name_1,
        num_logprobs=5,
        max_mean_shift=0.1,
        max_shift=0.5,
    )


def _lite_runner(vllm_runner, mode: CUDAGraphMode, **parallel):
    return vllm_runner(
        "deepseek-ai/DeepSeek-V2-Lite-Chat",
        seed=0,
        dtype="bfloat16",
        distributed_executor_backend="mp",
        attention_config={"backend": "FLASHMLA"},
        enable_flashinfer_autotune=False,
        block_size=64,
        max_num_batched_tokens=256,
        max_model_len=2048,
        max_num_seqs=4,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        compilation_config={"cudagraph_mode": mode},
        **parallel,
    )


def _passage_builder(model_id: str):
    """Build exact-length natural-text passages so BF16 logits stay peaked."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    places = [
        "Willow Park",
        "River Street",
        "Holly Hill",
        "Cedar Lane",
        "Oak Meadow",
        "Spring Garden",
        "North Point",
        "Mill Road",
    ]
    times = [
        "Monday morning",
        "Tuesday evening",
        "Wednesday afternoon",
        "Thursday morning",
        "Friday afternoon",
        "Saturday evening",
    ]

    def readings(subject: str, start: int) -> str:
        parts = []
        for i in range(48):
            location = places[(start + i) % len(places)]
            when = times[(i // len(places) + i) % len(times)]
            parts.append(
                f"On {when}, our team visited {location} to study {subject}. "
                f"We took notes at {i + 2} locations and compared the results "
                "with the observations made during our previous visit. "
            )
        return "".join(parts)

    def passage(
        intro: str, subject: str, start: int, num_tokens: int, ending: str = ""
    ) -> list[int]:
        text = intro + " " + readings(subject, start)
        tail = encode(ending) if ending else []
        assert len(tail) <= num_tokens
        ids = encode(text)[: num_tokens - len(tail)] + tail
        assert len(ids) == num_tokens
        return ids

    return encode, passage


def _natural_pcp_prompts(
    model_id: str = "deepseek-ai/DeepSeek-V2-Lite-Chat",
) -> tuple[TokensPrompt, list[TokensPrompt], TokensPrompt, TokensPrompt]:
    """Build exact-length natural-text prompts so BF16 logits stay peaked."""
    encode, passage = _passage_builder(model_id)

    single = TokensPrompt(
        prompt_token_ids=passage(
            "The city library is studying how children choose books.",
            "the use of the reading room",
            1,
            257,
            "…\n\nThe purpose of this report is to explain how children choose",
        )
    )
    batch = [
        TokensPrompt(
            prompt_token_ids=passage(
                "A lighthouse stands at the entrance to the harbor. Every night "
                "the keeper lights the lamp to guide ships safely home.",
                "the visibility of the lighthouse",
                2,
                63,
                "…\n\nThe lamp helps ships find their way back to the",
            )
        ),
        TokensPrompt(
            prompt_token_ids=passage(
                "A community garden is a place where neighbors grow vegetables "
                "together.",
                "the growth of tomatoes",
                3,
                257,
                "…\n\nIn the community garden, neighbors work together to grow",
            )
        ),
        TokensPrompt(
            prompt_token_ids=passage(
                "Each spring the bird club records the return of migrating birds.",
                "the arrival of swallows",
                4,
                769,
                "…\n\nEach spring the bird club records the return of migrating",
            )
        ),
    ]
    prefix = passage(
        "The water department publishes a monthly report on drinking water quality.",
        "the quality of drinking water",
        5,
        512,
        "…\n\nThe following section describes the results of the survey.",
    )
    cold_suffix = encode(
        " We began by collecting samples of drinking water from the public "
        "wells and fountains in the town center before sunrise."
    )[:17]
    hot_suffix = encode(
        " Our next step was to send the samples to the laboratory for analysis. "
        "The scientists measured the temperature and acidity of each sample and "
        "then compared the results with those from the previous month."
    )[:33]
    assert len(cold_suffix) == 17 and len(hot_suffix) == 33
    cold = TokensPrompt(prompt_token_ids=prefix + cold_suffix)
    hot = TokensPrompt(prompt_token_ids=prefix + hot_suffix)
    return single, batch, cold, hot


def _natural_dcp_prompts(
    model_id: str = "deepseek-ai/DeepSeek-V2-Lite-Chat",
) -> list[TokensPrompt]:
    """Build exact-length natural-text prompts across DCP interleave boundaries."""
    _, passage = _passage_builder(model_id)
    specs = (
        (
            1,
            "Once upon a time, a traveler arrived at the village inn.",
            "the history of the old bridge",
            0,
            "",
        ),
        (
            63,
            "A lighthouse guides ships safely into the harbor every night.",
            "the visibility of the harbor lamp",
            1,
            "…\n\nA lighthouse guides ships safely",
        ),
        (
            64,
            "The city library opens early so students can read in quiet.",
            "the use of the reading room",
            2,
            "…\n\nThe city library opens early so",
        ),
        (
            65,
            "A community garden gives neighbors a sunny plot for tomatoes.",
            "the growth of garden tomatoes",
            3,
            "…\n\nA community garden gives neighbors a",
        ),
        (
            127,
            "Each spring the bird club records migrating swallows returning.",
            "the arrival of migrating swallows",
            4,
            "…\n\nEach spring the bird club records",
        ),
        (
            128,
            "The town bakery fires its brick ovens before dawn for bread.",
            "the temperature of the brick ovens",
            5,
            "…\n\nThe town bakery fires its brick",
        ),
        (
            129,
            "A mountain station measures wind speed across the snowy ridge.",
            "the depth of winter snowfall",
            6,
            "…\n\nA mountain station measures wind speed",
        ),
        (
            769,
            "The water department publishes a monthly report on well water.",
            "the quality of drinking water",
            7,
            "…\n\nThe water department publishes a monthly",
        ),
    )
    prompts = []
    for n, intro, subject, start, ending in specs:
        ids = passage(intro, subject, start, n, ending)
        assert len(ids) == n
        prompts.append(TokensPrompt(prompt_token_ids=ids))
    return prompts


@_SM90
@multi_gpu_test(num_gpus=2)
def test_lite_pcp_owner_and_cache(vllm_runner, monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    single, batch, cold, hot = _natural_pcp_prompts()
    outputs = []
    for pcp in (1, 2):
        with _lite_runner(
            vllm_runner,
            CUDAGraphMode.FULL_AND_PIECEWISE,
            prefill_context_parallel_size=pcp,
        ) as runner:
            llm = runner.get_llm()
            # One idle decode rank, then staggered prefills and rotated owners.
            results = _generate(llm, [single])
            results.extend(_generate(llm, batch))
            results.extend(_generate(llm, batch[1:] + batch[:1]))
            results.extend(_generate(llm, [cold], cached=0))
            results.extend(_generate(llm, [hot], cached=512))
            outputs.append(results)
    _compare(*outputs)


def _glm53_sparse_runner(vllm_runner, *, tp_size: int, pcp_size: int, dcp_size: int):
    # PCP expands the worker world by pcp_size. Keep TP=1 in the PCP leg so
    # both comparison legs use two GPUs.
    return vllm_runner(
        _GLM53_SMALL,
        seed=0,
        dtype="bfloat16",
        distributed_executor_backend="mp",
        tensor_parallel_size=tp_size,
        prefill_context_parallel_size=pcp_size,
        decode_context_parallel_size=dcp_size,
        dcp_comm_backend="ag_rs",
        additional_config={"decode_backend": "stock"},
        attention_config={"backend": "FLASHMLA_SPARSE"},
        kv_cache_dtype="fp8_ds_mla",
        block_size=64,
        cp_kv_cache_interleave_size=1,
        max_num_batched_tokens=1024,
        max_model_len=2048,
        max_num_seqs=4,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        enforce_eager=True,
    )


@_SM100
@multi_gpu_test(num_gpus=2)
def test_glm53_sparse_pcp_dcp(vllm_runner):
    """GLM-5.3 sparse MLA matches between TP2 and PCP2-DCP2."""
    single, batch, cold, hot = _natural_pcp_prompts(_GLM53_SMALL)
    outputs = []
    for tp_size, pcp_size, dcp_size in ((2, 1, 1), (1, 2, 2)):
        with _glm53_sparse_runner(
            vllm_runner, tp_size=tp_size, pcp_size=pcp_size, dcp_size=dcp_size
        ) as runner:
            llm = runner.get_llm()
            results = _generate(llm, [single])
            results.extend(_generate(llm, batch))
            results.extend(_generate(llm, batch[1:] + batch[:1]))
            results.extend(_generate(llm, [cold], cached=0))
            # A single uncached token leaves PCP rank 1 with only KV to gather.
            one = TokensPrompt(prompt_token_ids=hot["prompt_token_ids"][:513])
            results.extend(_generate(llm, [one], cached=512))
            results.extend(_generate(llm, [hot], cached=512))
            # Rank 1 has both an empty row and real prefill queries.
            results.extend(_generate(llm, [one, hot], cached=512))
            # Two one-token suffixes run on different PCP ranks.
            other = TokensPrompt(prompt_token_ids=cold["prompt_token_ids"][:513])
            results.extend(_generate(llm, [one, other], cached=512))
            # Fill the first step's token budget. The next step pairs a
            # decode with a KV-only prefill on rank 1.
            tokens = [t for prompt in batch for t in prompt["prompt_token_ids"]]
            full = TokensPrompt(prompt_token_ids=tokens[:1024])
            results.extend(_generate(llm, [full, one]))
            outputs.append(results)
    _compare(outputs[0], outputs[1], name_0="TP2", name_1="PCP2-DCP2")


@_SM90
@multi_gpu_test(num_gpus=2)
def test_lite_dcp_interleave(vllm_runner, monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_USE_DIRECT_DCP_A2A", "0")
    prompts = _natural_dcp_prompts()
    outputs = []
    for dcp in (1, 2):
        with _lite_runner(
            vllm_runner,
            CUDAGraphMode.FULL_DECODE_ONLY,
            tensor_parallel_size=2,
            decode_context_parallel_size=dcp,
            cp_kv_cache_interleave_size=64,
            dcp_comm_backend="a2a",
        ) as runner:
            llm = runner.get_llm()
            if dcp == 2:
                parallel = llm.llm_engine.vllm_config.parallel_config
                assert parallel.cp_kv_cache_interleave_size == 64
                assert parallel.dcp_comm_backend == "a2a"
            outputs.append(_generate(llm, prompts))
    _compare(*outputs)


def _check_native_scales(model: torch.nn.Module) -> None:
    from vllm.model_executor.layers.attention import Attention

    for layer in model.modules():
        if isinstance(layer, Attention):
            assert layer._q_scale_float == 0.25
            assert not layer.impl.supports_xqa_or_trtllm_gen_decode


@pytest.mark.skipif(not current_platform.is_cuda(), reason="FlashInfer requires CUDA")
@pytest.mark.usefixtures("enable_pickle")
@multi_gpu_test(num_gpus=2)
def test_flashinfer_fp8_native_interleave(vllm_runner):
    prompts = [
        "def add(a, b):\n    return a + b\n\n" * 16 + "def subtract(a, b):\n    ",
        "def fibonacci(n):\n    ",
    ]
    outputs = []
    for dcp in (1, 2):
        with vllm_runner(
            "bigcode/tiny_starcoder_py",
            seed=0,
            dtype="bfloat16",
            tensor_parallel_size=2,
            decode_context_parallel_size=dcp,
            distributed_executor_backend="mp",
            dcp_comm_backend="ag_rs",
            cp_kv_cache_interleave_size=16,
            block_size=16,
            kv_cache_dtype="fp8",
            attention_config={
                "backend": "FLASHINFER",
                "use_trtllm_attention": False,
                "disable_flashinfer_q_quantization": dcp == 1,
            },
            max_model_len=512,
            max_num_seqs=2,
            max_num_batched_tokens=64,
            kv_cache_memory_bytes=128 * 1024 * 1024,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            enforce_eager=True,
            disable_custom_all_reduce=True,
        ) as runner:
            llm = runner.get_llm()
            parallel = llm.llm_engine.vllm_config.parallel_config
            assert parallel.cp_kv_cache_interleave_size == 16
            runner.apply_model(_set_flashinfer_test_scales)
            outputs.append(_generate(llm, prompts))
            runner.apply_model(_check_native_scales)
    _compare(*outputs)
