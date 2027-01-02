# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine-level parity: ReplaySSM standard decode vs the baseline SSM kernel."""

import os
import statistics
import time
from collections import defaultdict
from inspect import signature

import pytest
import torch

import vllm.envs as envs
from vllm import SamplingParams, TokensPrompt
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer import get_kv_transfer_group
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    SimpleCPUOffloadConnector,
)
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.protocol import StreamingInput
from vllm.platforms import current_platform
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.metrics.reader import Counter

from ...models.utils import check_logprobs_close
from ...utils import large_gpu_mark, multi_gpu_marks, multi_gpu_test

try:
    from flashinfer.mamba.checkpointing_ssu import (  # noqa: F401
        CheckpointingSSURunner,
        allocate_checkpointing_ssu_scratch,
    )

    HAS_FLASHINFER_CHECKPOINTING_SSU = True
except ImportError:
    HAS_FLASHINFER_CHECKPOINTING_SSU = False

try:
    from flashinfer.mamba.replayssm_materialize import replayssm_materialize

    HAS_FLASHINFER_REPLAYSSM_MATERIALIZE = (
        "active_request_indices" in signature(replayssm_materialize).parameters
    )
except ImportError:
    HAS_FLASHINFER_REPLAYSSM_MATERIALIZE = False

if os.environ.get("VLLM_TEST_REQUIRE_REPLAYSSM") == "1":
    if not (HAS_FLASHINFER_CHECKPOINTING_SSU and HAS_FLASHINFER_REPLAYSSM_MATERIALIZE):
        raise RuntimeError(
            "Dedicated ReplaySSM CI requires FlashInfer 0.7.0 checkpointing and "
            "materialization APIs, including active_request_indices"
        )
    required_gpus = int(os.environ.get("VLLM_TEST_REPLAYSSM_NUM_GPUS", "2"))
    if (
        not current_platform.is_cuda()
        or current_platform.device_count() < required_gpus
        or any(
            current_platform.get_device_total_memory(device) < 24_000_000_000
            for device in range(required_gpus)
        )
    ):
        raise RuntimeError(
            f"Dedicated ReplaySSM CI requires {required_gpus} CUDA GPU(s) "
            "with at least 24 GB each"
        )

# Mamba2 (Nemotron) and GDN (Qwen3.5, Qwen4Exp) hybrids.
MAMBA2_MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
MAMBA2_MTP_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"
GDN_MODEL = "Qwen/Qwen3.5-4B"
# Qwen4Exp adds PLE short-conv layers, QSA attention and hyper-connections.
QWEN4_EXP_MODEL = "nvidia/Qwen3.8-Flash-Next-NVFP4"
MODEL_KWARGS = {QWEN4_EXP_MODEL: {"language_model_only": True}}
requires_flashinfer = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="FlashInfer Mamba SSU is CUDA-only"
)
qwen4_exp_marks = [
    large_gpu_mark(min_gb=160),
    pytest.mark.skipif(
        not current_platform.has_device_capability(100),
        reason="The NVFP4 checkpoint needs Blackwell",
    ),
]
FLASHINFER_MODELS = [
    pytest.param(
        MAMBA2_MTP_MODEL, marks=[large_gpu_mark(min_gb=24), requires_flashinfer]
    )
]
MODELS = [
    pytest.param(MAMBA2_MODEL, marks=large_gpu_mark(min_gb=24)),
]
GDN_MODELS = [
    pytest.param(GDN_MODEL, marks=large_gpu_mark(min_gb=24)),
    pytest.param(QWEN4_EXP_MODEL, marks=qwen4_exp_marks),
]

PROMPTS = [
    "The capital of France is",
    "Once upon a time, in a small village,",
]
# The NVFP4 model is not reproducible across engine instances; these prompts
# avoid near-ties and decode confidently past the replay window.
FLASHINFER_PROMPTS = [
    "The capital of France is",
    "It was the best of times, it was the worst of times,",
]

requires_flashinfer_replayssm_materialization = pytest.mark.skipif(
    not (HAS_FLASHINFER_CHECKPOINTING_SSU and HAS_FLASHINFER_REPLAYSSM_MATERIALIZE),
    reason="FlashInfer ReplaySSM materialization APIs not available",
)


def _check_replayssm_parity(
    vllm_runner,
    model_name,
    *,
    tensor_parallel_size=1,
    mamba_backend: str = "triton",
    prompts: list[str] = PROMPTS,
    name_1: str = "replayssm",
    speculative_config: dict | None = None,
    **kwargs,
):
    # Compare logprobs, not greedy ids: ReplaySSM's fp arithmetic can flip a
    # near-tie. Baseline and ReplaySSM run at the same TP, so TP numerics are
    # common-mode and only ReplaySSM varies.
    common = dict(
        max_model_len=1024,
        enable_prefix_caching=False,
        tensor_parallel_size=tensor_parallel_size,
        mamba_backend=mamba_backend,
        speculative_config=speculative_config,
        disable_log_stats=speculative_config is None,
        gdn_prefill_backend="triton",
        **MODEL_KWARGS.get(model_name, {}),
        **kwargs,
    )
    with vllm_runner(model_name, **common) as llm:
        baseline = llm.generate_greedy_logprobs(prompts, max_tokens=32, num_logprobs=5)
    with vllm_runner(
        model_name, use_replayssm=True, replayssm_buffer_len=16, **common
    ) as llm:
        replay = llm.generate_greedy_logprobs(prompts, max_tokens=32, num_logprobs=5)
        if speculative_config is not None:
            accepted = _metric_counts(llm.llm)["vllm:spec_decode_num_accepted_tokens"]
            assert accepted > 0

    check_logprobs_close(
        outputs_0_lst=baseline,
        outputs_1_lst=replay,
        name_0="baseline",
        name_1=name_1,
    )


@pytest.mark.parametrize("model_name", MODELS)
@pytest.mark.parametrize(
    ("speculative_config", "prompts"),
    [
        pytest.param(None, PROMPTS, id="stp"),
        pytest.param(
            {"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 3},
            # The repetitive prompt gets some ngram drafts accepted.
            [PROMPTS[0], "a b c d e f g a b c d e f g a b c d e f g a b c"],
            id="ngram",
        ),
    ],
)
def test_replayssm_decode_matches_baseline(
    vllm_runner, model_name, speculative_config, prompts
):
    _check_replayssm_parity(
        vllm_runner, model_name, prompts=prompts, speculative_config=speculative_config
    )


@pytest.mark.parametrize("model_name", GDN_MODELS)
def test_replayssm_gdn_decode_matches_baseline(vllm_runner, model_name):
    _check_replayssm_parity(vllm_runner, model_name)


@large_gpu_mark(min_gb=24)
@pytest.mark.asyncio
@pytest.mark.parametrize("enable_prefix_caching", [False, True])
async def test_replayssm_gdn_streaming_input_resume_matches_fresh_prefill(
    enable_prefix_caching,
):
    """The next turn of a streaming-input session prefills from the state its
    decode steps left, so it must match a fresh request with the same context,
    whatever the ring holds when the previous turn stops."""

    def params(max_tokens: int) -> SamplingParams:
        return SamplingParams(
            max_tokens=max_tokens,
            ignore_eos=True,
            temperature=0.0,
            logprobs=5,
            output_kind=RequestOutputKind.DELTA,
        )

    async def session(prompt: str, turn_1_tokens: int):
        yield StreamingInput(prompt=prompt, sampling_params=params(turn_1_tokens))
        yield StreamingInput(
            prompt=" Continue in one sentence, then explain why:",
            sampling_params=params(16),
        )

    async def turns(stream):
        """Each finished turn's context and (token ids, text, logprobs)."""
        finished, token_ids, logprobs = [], [], []
        async for out in stream:
            completion = out.outputs[0]
            token_ids += completion.token_ids
            logprobs += completion.logprobs or []
            if completion.finish_reason is not None:
                finished.append((out.prompt_token_ids, (token_ids, "", logprobs)))
                token_ids, logprobs = [], []
        return finished

    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=GDN_MODEL,
            max_model_len=1024,
            enable_prefix_caching=enable_prefix_caching,
            use_replayssm=True,
            replayssm_buffer_len=16,
        )
    )
    streamed, fresh = [], []
    try:
        for i, prompt in enumerate(PROMPTS):
            # Turn 1 stops with 3, 7, 11 and 15 rows in the 16-row ring.
            for n in (4, 8, 12, 16):
                [_, (context, turn_2)] = await turns(
                    engine.generate(session(prompt, n), params(n), f"{i}-{n}")
                )
                [(_, reference)] = await turns(
                    engine.generate(
                        TokensPrompt(prompt_token_ids=list(context)),
                        params(16),
                        f"{i}-{n}-fresh",
                    )
                )
                streamed.append(turn_2)
                fresh.append(reference)
    finally:
        engine.shutdown()
    check_logprobs_close(
        outputs_0_lst=fresh,
        outputs_1_lst=streamed,
        name_0="fresh",
        name_1="streamed",
    )
    # A wrong state shifts the logprobs of the whole turn but rarely flips a
    # greedy token: average the shift of the fresh request's tokens up to the
    # first mismatch (1.0 for one outside the top 5).
    shifts = []
    for (fresh_ids, _, fresh_lps), (ids, _, lps) in zip(fresh, streamed):
        per_token = []
        for fresh_token, token, fresh_lp, lp in zip(fresh_ids, ids, fresh_lps, lps):
            if fresh_token not in lp:
                per_token.append(1.0)
                break
            per_token.append(
                abs(fresh_lp[fresh_token].logprob - lp[fresh_token].logprob)
            )
            if token != fresh_token:
                break
        shifts.append(statistics.mean(per_token))
    assert statistics.mean(shifts) < 0.015, shifts


_GDN_SUBJECTS = [
    "a lighthouse keeper",
    "a retired pilot",
    "a young chemist",
    "a street musician",
    "an old librarian",
    "a mountain guide",
    "a ship's cook",
    "a night-shift nurse",
]
_GDN_TASKS = [
    "Write the opening paragraph of a story about {}.",
    "Describe a typical morning of {} in detail.",
    "List three surprising facts about the work of {}.",
    "Explain to a child what {} does all day.",
    "Write a short letter from {} to a friend.",
    "Summarize the biggest challenge faced by {}.",
]
# 48 rows of 4 tokens reach the launch configs of larger batches, including
# the fp32 verify kernel with an fp32 state; PROMPTS' 2 rows use small-batch
# configs.
GDN_BATCH_PROMPTS = [t.format(s) for t in _GDN_TASKS for s in _GDN_SUBJECTS]


@large_gpu_mark(min_gb=24)
@pytest.mark.parametrize("num_speculative_tokens", [3, 7], ids=["mtp3", "mtp7"])
def test_replayssm_gdn_spec_decode_matches_baseline(
    vllm_runner, num_speculative_tokens
):
    _check_replayssm_parity(
        vllm_runner,
        GDN_MODEL,
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": num_speculative_tokens,
        },
    )


@large_gpu_mark(min_gb=24)
@pytest.mark.parametrize("state_dtype", ["float32", "bfloat16"])
def test_replayssm_gdn_spec_decode_batch48_matches_baseline(vllm_runner, state_dtype):
    _check_replayssm_parity(
        vllm_runner,
        GDN_MODEL,
        prompts=GDN_BATCH_PROMPTS,
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
        mamba_ssm_cache_dtype=state_dtype,
    )


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize(
    ("model_name", "kwargs"),
    [
        pytest.param(MAMBA2_MODEL, {}, id=MAMBA2_MODEL),
        pytest.param(GDN_MODEL, {}, id=GDN_MODEL),
        # Hyper-connection sequence parallelism shards the residual stream;
        # the GDN layers still decode the gathered rows in batch order.
        pytest.param(
            QWEN4_EXP_MODEL,
            {"enable_hc_sp": True},
            id=f"{QWEN4_EXP_MODEL}-hc-sp",
            marks=qwen4_exp_marks,
        ),
    ],
)
def test_replayssm_decode_matches_baseline_tp2(vllm_runner, model_name, kwargs):
    envs.disable_envs_cache()
    # Tensor-parallel correctness: ReplaySSM's caches and checkpoint state are
    # sharded per rank, so TP2 decode must still match the baseline at TP2.
    _check_replayssm_parity(vllm_runner, model_name, tensor_parallel_size=2, **kwargs)


@pytest.mark.parametrize("model_name", FLASHINFER_MODELS)
def test_replayssm_flashinfer_decode_matches_baseline(vllm_runner, model_name):
    _check_replayssm_parity(
        vllm_runner,
        model_name,
        mamba_backend="flashinfer",
        prompts=FLASHINFER_PROMPTS,
        name_1="replayssm_flashinfer",
    )


@pytest.mark.parametrize("model_name", FLASHINFER_MODELS)
@pytest.mark.parametrize(
    ("speculative_method", "tensor_parallel_size"),
    [
        pytest.param("ngram", 1, id="ngram"),
        pytest.param("mtp", 2, id="mtp-fp16-tp2", marks=multi_gpu_marks(num_gpus=2)),
    ],
)
def test_replayssm_flashinfer_spec_decode_matches_baseline(
    vllm_runner,
    model_name,
    speculative_method,
    tensor_parallel_size,
):
    speculative_config = {"method": speculative_method, "num_speculative_tokens": 3}
    if speculative_method == "ngram":
        speculative_config["prompt_lookup_max"] = 3
    common = dict(
        max_model_len=1024,
        enable_prefix_caching=False,
        mamba_backend="flashinfer",
        tensor_parallel_size=tensor_parallel_size,
        speculative_config=speculative_config,
    )
    if speculative_method == "mtp":
        common.update(
            dtype="bfloat16",
            mamba_ssm_cache_dtype="float16",
            enable_mamba_cache_stochastic_rounding=True,
            mamba_cache_philox_rounds=5,
            disable_log_stats=False,
        )
    outputs = []
    for use_replayssm in (False, True):
        with vllm_runner(
            model_name,
            use_replayssm=use_replayssm,
            replayssm_buffer_len=16,
            **common,
        ) as llm:
            if speculative_method == "mtp":
                before = _metric_counts(llm.llm)
            output = llm.generate_greedy_logprobs(
                FLASHINFER_PROMPTS, max_tokens=32, num_logprobs=5
            )
            outputs.append(output)
            if speculative_method == "mtp":
                after = _metric_counts(llm.llm)
                accepted = after["vllm:spec_decode_num_accepted_tokens"] - before.get(
                    "vllm:spec_decode_num_accepted_tokens", 0
                )
                drafted = after["vllm:spec_decode_num_draft_tokens"] - before.get(
                    "vllm:spec_decode_num_draft_tokens", 0
                )
                assert 0 < accepted < drafted, (accepted, drafted)
                assert any(len(item[0]) > 16 for item in output)
                assert _prefix_cache_hits(llm) == 0

    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="baseline_spec",
        name_1="replayssm_flashinfer_spec",
    )


# Prefix exceeds the FP32 FlashInfer ReplaySSM block at TP1.
# Prefix caching only reuses full blocks.
_PC_SENTENCE = (
    "In a detailed survey of state space models, the authors compared many "
    "architectures across a wide range of long-context language tasks and "
    "measured their throughput, memory use, and accuracy in careful detail. "
)
_PC_PREFIX = _PC_SENTENCE * 160
PREFIX_CACHING_PROMPTS = [
    _PC_PREFIX + "The most important conclusion was that",
    _PC_PREFIX + "Surprisingly, the experiments showed that",
    _PC_PREFIX + "The most important conclusion was that",
]
# MTP prefix caching uses a longer prefix so a hit still spans at least two full
# state blocks.
_PC_MTP_PREFIX = _PC_SENTENCE * 240
MTP_PREFIX_CACHING_PROMPTS = [
    _PC_MTP_PREFIX + prompt.removeprefix(_PC_PREFIX)
    for prompt in PREFIX_CACHING_PROMPTS
]


def _prefix_cache_hits(llm) -> int:
    return sum(
        m.value
        for m in llm.llm.get_metrics()
        if isinstance(m, Counter) and m.name == "vllm:prefix_cache_hits"
    )


def _prompts_ending_before_block_boundary(
    llm, prompts: list[str], block_size: int, margin: int = 8
) -> list[list[int]]:
    """Trim the shared prefix so every prompt ends `margin` tokens before a
    Mamba block boundary: decode then completes that block (forced flush) and
    starts the next one (ring restart)."""
    tokenizer = llm.llm.get_tokenizer()
    prefix_ids = tokenizer(_PC_PREFIX).input_ids
    trimmed = []
    for prompt in prompts:
        suffix_ids = tokenizer(prompt.removeprefix(_PC_PREFIX)).input_ids
        length = (len(prefix_ids) + len(suffix_ids)) // block_size * block_size
        assert length >= 2 * block_size, (length, block_size)
        trimmed.append(prefix_ids[: length - margin - len(suffix_ids)] + suffix_ids)
    return trimmed


def _check_replayssm_prefix_caching(
    vllm_runner,
    model_name,
    *,
    speculative_method: str | None = None,
    mamba_backend: str = "flashinfer",
    tensor_parallel_size: int = 1,
    cross_block_boundary: bool = False,
    ssm_dtype: str | None = None,
):
    common = dict(
        max_model_len=8192,
        enable_chunked_prefill=True,
        mamba_backend=mamba_backend,
        disable_log_stats=False,  # required for llm.get_metrics()
        tensor_parallel_size=tensor_parallel_size,
        # GDN prefill JIT-compiles under FlashInfer; the backend is irrelevant
        # to the decode parity measured here and Triton avoids the JIT.
        gdn_prefill_backend="triton",
        **MODEL_KWARGS.get(model_name, {}),
    )
    prompts: list[str] | list[list[int]] = PREFIX_CACHING_PROMPTS
    if speculative_method is not None:
        speculative_config = {
            "method": speculative_method,
            "num_speculative_tokens": 3,
        }
        if speculative_method == "ngram":
            speculative_config["prompt_lookup_max"] = 3
        common["speculative_config"] = speculative_config
    if speculative_method == "mtp":
        prompts = MTP_PREFIX_CACHING_PROMPTS
        common.update(
            max_model_len=12288,
            max_num_seqs=4,
            dtype="bfloat16",
            mamba_ssm_cache_dtype="float16",
            enable_mamba_cache_stochastic_rounding=True,
            mamba_cache_philox_rounds=5,
        )
    if ssm_dtype is not None:
        common.update(dtype="bfloat16", mamba_cache_dtype="bfloat16")
    outputs: dict[bool, list] = {}
    # Boundary-crossing prompts depend on the ReplaySSM engine's block size.
    for use_replayssm in (True, False) if cross_block_boundary else (False, True):
        with vllm_runner(
            model_name,
            use_replayssm=use_replayssm,
            replayssm_buffer_len=16,
            # The baseline keeps floating-point state; ReplaySSM uses ssm_dtype.
            **(
                {"mamba_ssm_cache_dtype": ssm_dtype}
                if use_replayssm and ssm_dtype is not None
                else {}
            ),
            # Shared prompts must not populate the baseline's cache.
            enable_prefix_caching=use_replayssm,
            **common,
        ) as llm:
            if use_replayssm and cross_block_boundary:
                block_sizes = set(llm.collective_rpc(_stress_mamba_block_size))
                assert len(block_sizes) == 1, block_sizes
                prompts = _prompts_ending_before_block_boundary(
                    llm, PREFIX_CACHING_PROMPTS, block_sizes.pop()
                )
            first_pass = llm.generate_greedy_logprobs(
                prompts, max_tokens=32, num_logprobs=5
            )
            if not use_replayssm:
                assert _prefix_cache_hits(llm) == 0
                outputs[use_replayssm] = first_pass
                continue
            hits_before = _prefix_cache_hits(llm)
            before = _metric_counts(llm.llm)
            cached = llm.generate_greedy_logprobs(
                prompts, max_tokens=32, num_logprobs=5
            )
            assert _prefix_cache_hits(llm) > hits_before, (
                f"No prefix-cache hits with use_replayssm={use_replayssm}"
            )
            outputs[use_replayssm] = cached
            if speculative_method is not None:
                after = _metric_counts(llm.llm)
                accepted = (
                    after["vllm:spec_decode_num_accepted_tokens"]
                    - before["vllm:spec_decode_num_accepted_tokens"]
                )
                drafted = (
                    after["vllm:spec_decode_num_draft_tokens"]
                    - before["vllm:spec_decode_num_draft_tokens"]
                )
                assert 0 < accepted < drafted, (accepted, drafted)

    name = f"{mamba_backend}_align_{speculative_method or 'stp'}"
    check_logprobs_close(
        outputs_0_lst=outputs[False],
        outputs_1_lst=outputs[True],
        name_0=f"baseline_{name}_uncached",
        name_1=f"replayssm_{name}_cached",
    )
    if speculative_method == "mtp":
        check_logprobs_close(
            outputs_0_lst=first_pass,
            outputs_1_lst=cached,
            name_0=f"replayssm_{name}_first_pass",
            name_1=f"replayssm_{name}_cached",
        )


@requires_flashinfer_replayssm_materialization
@pytest.mark.parametrize("model_name", FLASHINFER_MODELS)
@pytest.mark.parametrize(
    ("use_ngram", "ssm_dtype"),
    [
        pytest.param(True, None, id="align-ngram-t4"),
        pytest.param(False, None, id="align-stp"),
        pytest.param(False, "fp8", id="align-fp8"),
        pytest.param(False, "int8", id="align-int8"),
    ],
)
def test_flashinfer_replayssm_prefix_cache_tp1(
    vllm_runner,
    model_name,
    use_ngram: bool,
    ssm_dtype: str | None,
):
    _check_replayssm_prefix_caching(
        vllm_runner,
        model_name,
        speculative_method="ngram" if use_ngram else None,
        ssm_dtype=ssm_dtype,
    )


@requires_flashinfer_replayssm_materialization
@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("model_name", FLASHINFER_MODELS)
def test_flashinfer_replayssm_prefix_cache_tp2(vllm_runner, model_name):
    envs.disable_envs_cache()
    _check_replayssm_prefix_caching(
        vllm_runner,
        model_name,
        tensor_parallel_size=2,
    )


@pytest.mark.parametrize("model_name", MODELS)
@pytest.mark.parametrize("speculative_method", [None, "ngram"], ids=["stp", "ngram"])
def test_triton_replayssm_align_prefix_cache_matches_baseline(
    vllm_runner, model_name, speculative_method: str | None
):
    _check_replayssm_prefix_caching(
        vllm_runner,
        model_name,
        speculative_method=speculative_method,
        mamba_backend="triton",
    )


@pytest.mark.parametrize("model_name", GDN_MODELS)
@pytest.mark.parametrize(
    "tensor_parallel_size",
    [1, pytest.param(2, marks=multi_gpu_marks(num_gpus=2))],
)
@pytest.mark.usefixtures("enable_pickle")
def test_triton_replayssm_gdn_align_prefix_cache_matches_baseline(
    vllm_runner, model_name, tensor_parallel_size: int, monkeypatch
):
    # Collection can initialize CUDA before the tensor-parallel workers start.
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    envs.disable_envs_cache()
    _check_replayssm_prefix_caching(
        vllm_runner,
        model_name,
        mamba_backend="triton",
        tensor_parallel_size=tensor_parallel_size,
        cross_block_boundary=True,
    )


def _leave_rings_mid_way(worker) -> None:
    """Leave every ReplaySSM ring as a request that stopped mid-ring would:
    the cursor half way, the rings full of its inputs. The rings overlay other
    groups' pages, so this is safe only while no block holds data."""
    from vllm.config import get_layers_from_vllm_config
    from vllm.model_executor.layers.mamba.abstract import MambaBase

    vllm_config = worker.vllm_config
    layers = get_layers_from_vllm_config(vllm_config, MambaBase)  # type: ignore[type-abstract]
    for layer in layers.values():
        if layer.use_replayssm:
            layer._replayssm_ring_start.fill_(
                vllm_config.cache_config.replayssm_buffer_len // 2
            )
            for ring in layer.kv_cache[2:5]:
                ring.normal_()


@pytest.mark.parametrize("model_name", [*MODELS, *GDN_MODELS])
@pytest.mark.usefixtures("enable_pickle")
def test_triton_replayssm_prefix_hit_inside_block_matches_baseline(
    vllm_runner, model_name
):
    """A prefix-cache hit on a prefix-match-unit boundary inside a Mamba block
    resumes a request whose last prompt token runs as a one-token decode, in a
    copied state block whose ring cursor an earlier request left behind."""
    unit = 16
    sampling = SamplingParams(temperature=0.0, max_tokens=32, logprobs=5)
    outputs: dict[bool, list] = {}
    for use_replayssm in (False, True):
        with vllm_runner(
            model_name,
            use_replayssm=use_replayssm,
            replayssm_buffer_len=16,
            max_model_len=4096,
            enable_prefix_caching=True,
            prefix_match_unit=unit,
            gdn_prefill_backend="triton",
            **MODEL_KWARGS.get(model_name, {}),
        ) as runner:
            llm = runner.get_llm()
            if use_replayssm:
                runner.collective_rpc(_leave_rings_mid_way)
            (block_size,) = set(runner.collective_rpc(_stress_mamba_block_size))
            # On the prefill checkpoint grid of both Mamba2 and GDN.
            hit = next(n for n in range(1280, 2560, 256) if n % block_size)
            ids = llm.get_tokenizer()(_PC_PREFIX).input_ids
            # Caches the Mamba state at `hit`, its last prompt hash boundary.
            # The copy of that block keeps its ring region.
            llm.generate(
                [{"prompt_token_ids": ids[: hit + 5]}],
                SamplingParams(temperature=0.0, max_tokens=1),
                use_tqdm=False,
            )
            (output,) = llm.generate(
                [{"prompt_token_ids": ids[:hit] + ids[hit + 7 : hit + 8]}],
                sampling,
                use_tqdm=False,
            )
            assert output.num_cached_tokens == hit, (output.num_cached_tokens, hit)
            outputs[use_replayssm] = [
                o[:3] for o in runner._final_steps_generate_w_logprobs([output])
            ]
    check_logprobs_close(
        outputs_0_lst=outputs[False],
        outputs_1_lst=outputs[True],
        name_0="baseline_hit_inside_block",
        name_1="replayssm_hit_inside_block",
    )


@requires_flashinfer
@requires_flashinfer_replayssm_materialization
@large_gpu_mark(min_gb=24)
def test_flashinfer_replayssm_prefix_cache_mtp(vllm_runner):
    _check_replayssm_prefix_caching(
        vllm_runner,
        MAMBA2_MTP_MODEL,
        speculative_method="mtp",
    )


def _metric_counts(llm) -> dict[str, int]:
    return {
        metric.name: metric.value
        for metric in llm.get_metrics()
        if isinstance(metric, Counter)
    }


def _stress_mamba_block_size(worker) -> int:
    from vllm.v1.core.kv_cache_utils import is_mamba_group

    sizes = {
        group.block_size
        for group in worker.model_runner.kv_cache_config.kv_cache_groups
        if is_mamba_group(group)
    }
    assert len(sizes) == 1, sizes
    return sizes.pop()


def _generate_with_preemption(llm, block_size: int):
    """Preempt active requests, then complete decode across three cache blocks."""
    engine = llm.llm_engine
    # Cross at least three block boundaries during decode, with a margin.
    max_tokens = 4 * block_size + 64
    requests = {
        "short": ("The capital of France is", 256),
        "long": (
            "Write a detailed history of mathematics, starting in antiquity.",
            max_tokens,
        ),
    }
    prompt_length = len(llm.get_tokenizer().encode(requests["long"][0]))
    assert (
        prompt_length + max_tokens + 8 <= engine.vllm_config.model_config.max_model_len
    )
    before = _metric_counts(llm)
    # Queue both requests before scheduling either engine's initial batch.
    llm.sleep(level=0, mode="keep")
    try:
        for request_id, (prompt, length) in requests.items():
            engine.add_request(
                request_id,
                prompt,
                SamplingParams(temperature=0.0, max_tokens=length, ignore_eos=True),
            )
    finally:
        llm.wake_up(tags=["scheduling"])
    latest = {}
    preempted = False
    observed_turnover = False
    for _ in range(max_tokens + 1024):
        for output in engine.step():
            latest[output.request_id] = output
        if len(latest) != len(requests):
            continue
        short, long = latest["short"], latest["long"]
        if not preempted and len(long.outputs[0].token_ids) >= 32:
            assert not short.finished and not long.finished
            assert llm.reset_prefix_cache(reset_running_requests=True)
            preempted = True
        observed_turnover |= short.finished and not long.finished
        if all(output.finished for output in latest.values()):
            break
    assert preempted and observed_turnover
    assert all(output.finished for output in latest.values())
    after = _metric_counts(llm)
    assert after["vllm:num_preemptions"] - before["vllm:num_preemptions"] >= 2
    for request_id, (_, length) in requests.items():
        output = latest[request_id]
        completion = output.outputs[0]
        assert len(completion.token_ids) == length
        assert completion.finish_reason == "length"
        if request_id == "long":
            prompt_len = len(output.prompt_token_ids)
            crossed = (prompt_len + length - 1) // block_size - prompt_len // block_size
            assert crossed >= 3, (prompt_len, length, block_size, crossed)
            print(
                f"ReplaySSM stress: block_size={block_size}, crossings={crossed}, "
                "preemptions="
                f"{after['vllm:num_preemptions'] - before['vllm:num_preemptions']}"
            )
    long = latest["long"]
    assert long.prompt_token_ids is not None
    history = long.prompt_token_ids + list(long.outputs[0].token_ids)
    accepted = after["vllm:spec_decode_num_accepted_tokens"] - before.get(
        "vllm:spec_decode_num_accepted_tokens", 0
    )
    drafted = after["vllm:spec_decode_num_draft_tokens"] - before.get(
        "vllm:spec_decode_num_draft_tokens", 0
    )
    assert 0 < accepted < drafted, (accepted, drafted)
    return history


@requires_flashinfer
@requires_flashinfer_replayssm_materialization
@large_gpu_mark(min_gb=24)
@pytest.mark.usefixtures("enable_pickle")
def test_flashinfer_replayssm_mtp_preemption_and_boundary_reuse(vllm_runner):
    """Compare accepted history after preemption with a fresh uncached reference."""
    boundary_outputs = {}
    probe_history = None
    # Retain the accepted ON history for the fresh OFF reference.
    for use_replayssm in (True, False):
        with vllm_runner(
            MAMBA2_MTP_MODEL,
            max_model_len=32_768,
            max_num_seqs=4,
            max_num_batched_tokens=2048,
            tensor_parallel_size=1,
            dtype="bfloat16",
            mamba_backend="flashinfer",
            mamba_ssm_cache_dtype="float16",
            enable_prefix_caching=True,
            # Retain decode checkpoints for the same-history probe.
            prefix_cache_retention_interval=None,
            enable_chunked_prefill=True,
            enable_mamba_cache_stochastic_rounding=True,
            mamba_cache_philox_rounds=5,
            async_scheduling=True,
            disable_log_stats=False,
            speculative_config={"method": "mtp", "num_speculative_tokens": 3},
            use_replayssm=use_replayssm,
            replayssm_buffer_len=16,
        ) as runner:
            llm = runner.get_llm()
            config = llm.llm_engine.vllm_config
            assert config.scheduler_config.async_scheduling
            assert config.cache_config.prefix_cache_retention_interval is None
            if use_replayssm:
                (block_size,) = runner.collective_rpc(_stress_mamba_block_size)
                probe_history = _generate_with_preemption(llm, block_size)
            assert probe_history is not None
            before_probe = _metric_counts(llm)
            (probe,) = llm.generate(
                [{"prompt_token_ids": probe_history}],
                SamplingParams(
                    temperature=0.0,
                    max_tokens=8,
                    ignore_eos=True,
                    logprobs=5,
                ),
            )
            after_probe = _metric_counts(llm)
            assert probe.finished and len(probe.outputs[0].token_ids) == 8
            assert probe.prompt_token_ids == probe_history
            if use_replayssm:
                assert probe.num_cached_tokens is not None
                assert probe.num_cached_tokens >= 3 * block_size
                assert (
                    after_probe["vllm:prefix_cache_hits"]
                    > before_probe["vllm:prefix_cache_hits"]
                )
            else:
                assert probe.num_cached_tokens == 0
            completion = probe.outputs[0]
            boundary_outputs[use_replayssm] = [
                (completion.token_ids, completion.text, completion.logprobs)
            ]
            print(
                f"ReplaySSM={use_replayssm}: boundary probe "
                f"history_tokens={len(probe_history)}, "
                f"cached_tokens={probe.num_cached_tokens}, "
                f"token_ids={completion.token_ids}, "
                f"logprobs={completion.logprobs}"
            )

    check_logprobs_close(
        outputs_0_lst=boundary_outputs[False],
        outputs_1_lst=boundary_outputs[True],
        name_0="baseline_fresh_accepted_history",
        name_1="replayssm_cached_accepted_history",
    )


@large_gpu_mark(min_gb=24)
@pytest.mark.usefixtures("enable_pickle")
def test_triton_replayssm_gdn_mtp_prefix_cache_boundary_reuse(vllm_runner):
    """GDN MTP3 decode crossing a Mamba block boundary publishes a canonical
    state via `gdn_replayssm_materialize` that a follow-up request reuses."""
    boundary_outputs = {}
    probe_history: list[int] | None = None
    crossed_boundary: int | None = None
    margin = 8
    for use_replayssm in (True, False):
        with vllm_runner(
            GDN_MODEL,
            max_model_len=8192,
            enable_chunked_prefill=True,
            mamba_backend="triton",
            gdn_prefill_backend="triton",
            mamba_ssm_cache_dtype="bfloat16",
            enable_prefix_caching=use_replayssm,
            prefix_cache_retention_interval=None,
            disable_log_stats=False,
            speculative_config={"method": "mtp", "num_speculative_tokens": 3},
            use_replayssm=use_replayssm,
            replayssm_buffer_len=16,
        ) as runner:
            llm = runner.get_llm()
            if use_replayssm:
                assert llm.llm_engine.vllm_config.use_replayssm_trackers
                (block_size,) = set(runner.collective_rpc(_stress_mamba_block_size))
                (prompt_ids,) = _prompts_ending_before_block_boundary(
                    runner, [PREFIX_CACHING_PROMPTS[0]], block_size, margin=margin
                )
                crossed_boundary = len(prompt_ids) + margin
                assert crossed_boundary % block_size == 0
                before_pub = _metric_counts(llm)
                (pub,) = llm.generate(
                    [{"prompt_token_ids": prompt_ids}],
                    SamplingParams(temperature=0.0, max_tokens=24, ignore_eos=True),
                    use_tqdm=False,
                )
                after_pub = _metric_counts(llm)
                assert pub.finished and len(pub.outputs[0].token_ids) == 24
                assert (
                    after_pub["vllm:spec_decode_num_accepted_tokens"]
                    > before_pub["vllm:spec_decode_num_accepted_tokens"]
                )
                # Extends 4 tokens past the newly materialized block boundary.
                probe_history = prompt_ids + list(pub.outputs[0].token_ids[:12])
            assert probe_history is not None and crossed_boundary is not None
            before_probe = _metric_counts(llm)
            (probe,) = llm.generate(
                [{"prompt_token_ids": probe_history}],
                SamplingParams(
                    temperature=0.0,
                    max_tokens=16,
                    ignore_eos=True,
                    logprobs=5,
                ),
                use_tqdm=False,
            )
            after_probe = _metric_counts(llm)
            assert probe.finished and len(probe.outputs[0].token_ids) == 16
            if use_replayssm:
                assert probe.num_cached_tokens is not None
                assert probe.num_cached_tokens >= crossed_boundary, (
                    probe.num_cached_tokens,
                    crossed_boundary,
                )
                assert (
                    after_probe["vllm:prefix_cache_hits"]
                    > before_probe["vllm:prefix_cache_hits"]
                )
            else:
                assert probe.num_cached_tokens == 0
            completion = probe.outputs[0]
            boundary_outputs[use_replayssm] = [
                (completion.token_ids, completion.text, completion.logprobs)
            ]

    check_logprobs_close(
        outputs_0_lst=boundary_outputs[False],
        outputs_1_lst=boundary_outputs[True],
        name_0="baseline_gdn_mtp_uncached",
        name_1="replayssm_gdn_mtp_cached_boundary",
    )


def _simple_cpu_offload_config(lazy_offload: bool) -> KVTransferConfig:
    return KVTransferConfig(
        kv_connector="SimpleCPUOffloadConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": 8 << 30,
            "lazy_offload": lazy_offload,
        },
    )


def _generate_tokens(llm, tokens: list[int], max_tokens: int, read_cache: bool = True):
    params = SamplingParams(
        temperature=0, max_tokens=max_tokens, ignore_eos=True, logprobs=5
    )
    params.skip_reading_prefix_cache = not read_cache
    prompt = TokensPrompt(prompt_token_ids=tokens)
    return llm.generate(prompt, params, use_tqdm=False)[0]


def _reset_gpu_prefix_cache(llm) -> None:
    """Drop the GPU prefix cache but keep the CPU tier, once stores finished."""
    deadline = time.monotonic() + 60
    while not llm.reset_prefix_cache(reset_connector=False):
        assert time.monotonic() < deadline, "CPU stores did not finish"
        llm.llm_engine.step()


def _record_loaded_blocks(llm, monkeypatch) -> list[int]:
    """Collect the GPU blocks the connector loads from CPU. `num_cached_tokens`
    also counts CPU hits, so it cannot tell which tier served a hit."""
    connector = llm.llm_engine.engine_core.engine_core.scheduler.connector
    build_connector_meta = connector.build_connector_meta
    loaded_blocks: list[int] = []

    def record_loads(scheduler_output):
        meta = build_connector_meta(scheduler_output)
        loaded_blocks.extend(meta.load_gpu_blocks)
        return meta

    monkeypatch.setattr(connector, "build_connector_meta", record_loads)
    return loaded_blocks


def _as_logprobs(output):
    completion = output.outputs[0]
    return [(list(completion.token_ids), "", completion.logprobs)]


@large_gpu_mark(min_gb=24)
def test_replayssm_simple_cpu_offload_hit_matches_gpu_hit(vllm_runner, monkeypatch):
    """A Mamba block restored from the SimpleCPUOffloadConnector CPU tier
    resumes ReplaySSM like a hit on the original GPU block, including the block
    that decode completed.

    A cold run is no reference: near-tied tokens can swap between it and a hit
    even without a connector."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    envs.disable_envs_cache()
    with vllm_runner(
        GDN_MODEL,
        use_replayssm=True,
        replayssm_buffer_len=16,
        mamba_backend="triton",
        gdn_prefill_backend="triton",
        max_model_len=8192,
        max_num_seqs=1,
        num_gpu_blocks_override=32,
        enable_prefix_caching=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
        disable_log_stats=False,  # required for llm.get_metrics()
        kv_transfer_config=_simple_cpu_offload_config(lazy_offload=True),
    ) as runner:
        llm = runner.get_llm()
        block = llm.llm_engine.vllm_config.cache_config.mamba_block_size
        assert block is not None and 2 * block + 64 <= 8192
        loaded_blocks = _record_loaded_blocks(llm, monkeypatch)

        # Decode crosses the second block end, so decode, not the prefill
        # checkpoint exporter, produces the block the next turn hits.
        prompt = [100 + (7 * i) % 1000 for i in range(2 * block - 8)]
        first = _generate_tokens(llm, prompt, 32)
        next_turn = prompt + list(first.outputs[0].token_ids) + [11, 12, 13, 14]
        gpu_hit = _generate_tokens(llm, next_turn, 32)
        assert gpu_hit.num_cached_tokens == 2 * block
        assert not loaded_blocks, loaded_blocks
        # Unique requests walk the first turn's blocks out of the GPU pool; lazy
        # offload copies them to CPU on the way.
        for seed in range(12):
            _generate_tokens(llm, [2000 + seed] * (block + 1), 1)
        _reset_gpu_prefix_cache(llm)

        before = _metric_counts(llm)
        loaded_blocks.clear()
        warm = _generate_tokens(llm, next_turn, 32)
        # The block decode completed was stored on GPU eviction, so the CPU hit
        # resumes at the second block.
        assert warm.num_cached_tokens == 2 * block
        assert loaded_blocks
        after = _metric_counts(llm)
        accepted = after["vllm:spec_decode_num_accepted_tokens"] - before.get(
            "vllm:spec_decode_num_accepted_tokens", 0
        )
        assert accepted > 0, accepted

    check_logprobs_close(
        outputs_0_lst=_as_logprobs(gpu_hit),
        outputs_1_lst=_as_logprobs(warm),
        name_0="gpu_hit",
        name_1="cpu_hit",
    )


@requires_flashinfer_replayssm_materialization
@pytest.mark.parametrize("model_name", FLASHINFER_MODELS)
def test_flashinfer_replayssm_simple_cpu_offload_one_token_tail(
    vllm_runner, monkeypatch, model_name: str
):
    """The CPU copy of a page holds what postprocess wrote to it, and a one-token
    tail after a CPU hit, which runs as decode straight from the restored page,
    matches the same tail on the original GPU page and a cold run.

    The page comes from the decode step that completes a block."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    envs.disable_envs_cache()
    with vllm_runner(
        model_name,
        dtype="bfloat16",
        use_replayssm=True,
        replayssm_buffer_len=16,
        mamba_backend="flashinfer",
        max_model_len=16384,
        max_num_seqs=1,
        num_gpu_blocks_override=32,
        enable_prefix_caching=True,
        # Known token ids and dense retention hand a completed block to the
        # connector in the step that writes it.
        async_scheduling=False,
        prefix_cache_retention_interval=None,
        kv_transfer_config=_simple_cpu_offload_config(lazy_offload=False),
    ) as runner:
        llm = runner.get_llm()
        block = llm.llm_engine.vllm_config.cache_config.mamba_block_size
        assert block is not None and 2 * block + 64 <= 16384
        scheduler = llm.llm_engine.engine_core.engine_core.scheduler
        connector = scheduler.connector
        worker_connector = get_kv_transfer_group()
        assert isinstance(worker_connector, SimpleCPUOffloadConnector)
        worker = worker_connector.worker_handler
        assert worker is not None
        assert worker.gpu_kv_caches is not None and worker.cpu_kv_caches is not None
        loaded_blocks = _record_loaded_blocks(llm, monkeypatch)
        build_connector_meta = connector.build_connector_meta
        # Block end in tokens -> (GPU block, CPU block) pairs.
        handed_off = defaultdict[int, list[tuple[int, int]]](list)

        def record_handoffs(scheduler_output):
            meta = build_connector_meta(scheduler_output)
            store_pairs = dict(
                zip(meta.store_gpu_blocks, meta.store_cpu_blocks, strict=True)
            )
            block_state = scheduler_output.kv_connector_block_state
            for req_id, entries in block_state.boundary_state_offloads.items():
                if req_id in scheduler.requests:  # not finished yet
                    # Only blocks whose store starts in this very step.
                    for _, block_id, tokens in entries:
                        if block_id in store_pairs:
                            handed_off[tokens].append((block_id, store_pairs[block_id]))
            return meta

        monkeypatch.setattr(connector, "build_connector_meta", record_handoffs)

        # Decode crosses the second block end.
        boundary = 2 * block
        prompt = [100 + (7 * i) % 1000 for i in range(boundary - 8)]
        first = _generate_tokens(llm, prompt, 32)
        probe = (prompt + list(first.outputs[0].token_ids))[: boundary + 1]
        assert len(probe) == boundary + 1
        assert boundary in handed_off, handed_off

        # The pages are final now, and stay in the GPU prefix cache until the reset.
        gpu_blocks = scheduler.kv_cache_manager.block_pool.blocks
        torch.accelerator.synchronize()
        expected_pages = {}
        for gpu_block, cpu_block in handed_off[boundary]:
            assert gpu_blocks[gpu_block].block_hash is not None
            expected_pages[cpu_block] = {
                name: cache[gpu_block].cpu()
                for name, cache in worker.gpu_kv_caches.items()
            }

        gpu_hit = _generate_tokens(llm, probe, 32)
        assert gpu_hit.num_cached_tokens == boundary
        assert not loaded_blocks, loaded_blocks
        _reset_gpu_prefix_cache(llm)

        # Exact, unlike logprobs, which vary between runs with some kernels. A
        # copy taken before postprocess misses its writes.
        for cpu_block, segments in expected_pages.items():
            for name, expected in segments.items():
                assert torch.equal(worker.cpu_kv_caches[name][cpu_block], expected), (
                    f"CPU copy mismatch: CPU block {cpu_block}, segment {name}"
                )

        warm = _generate_tokens(llm, probe, 32)
        assert warm.num_cached_tokens == boundary
        assert loaded_blocks
        cold = _generate_tokens(llm, probe, 32, read_cache=False)
        assert cold.num_cached_tokens == 0

    for name, output in (("gpu_hit", gpu_hit), ("cold", cold)):
        check_logprobs_close(
            outputs_0_lst=_as_logprobs(output),
            outputs_1_lst=_as_logprobs(warm),
            name_0=name,
            name_1="cpu_hit",
        )
