# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""WARNING: This test runs in both single-node (4 GPUs) and multi-node
(2 node with 2 GPUs each) modes. If the test only uses 2 GPUs, it is
important to set the distributed backend to "mp" to avoid Ray scheduling
all workers in a node other than the head node, which can cause the test
to fail.
"""

import json
import math
import os
import random
import socket
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

import lm_eval
import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import Gemma2Config

import vllm.envs as envs
from tests.distributed.aux_output_connector.utils import FileObjectStore
from tests.models.deepseek_v32.test_shardq_sequence_parallel import (
    shardq_checkpoint as shardq_checkpoint,
)
from tests.models.deepseek_v32.test_shardq_sequence_parallel import (
    shardq_mtp_checkpoint as shardq_mtp_checkpoint,
)
from tests.models.utils import (
    TokensTextLogprobs,
    check_logprobs_close,
    check_logprobs_shift,
)
from tests.utils import (
    RemoteOpenAIServer,
    create_new_process_for_each_test,
    large_gpu_mark,
    multi_gpu_marks,
    multi_gpu_only,
    multi_gpu_test,
)
from vllm import LLM, SamplingParams, TextPrompt, TokensPrompt
from vllm.config import ECTransferConfig, KVTransferConfig
from vllm.config.model import RunnerOption
from vllm.distributed.aux_output_connector.object_store import read_aux_rows
from vllm.inputs import MultiModalDataDict
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer_dcp_a2a_lse_reduce
from vllm.v1.metrics.reader import Counter, Gauge
from vllm.v1.simple_kv_offload.metrics import MetricName

from ..models.registry import HF_EXAMPLE_MODELS

logger = init_logger("test_context_parallel")

VLLM_MULTI_NODE = os.getenv("VLLM_MULTI_NODE", "0") == "1"

CP_TEST_MODELS = [
    # TODO support other models
    # [LANGUAGE GENERATION]
    "deepseek-ai/DeepSeek-V2-Lite-Chat",
    "Qwen/Qwen2.5-1.5B-Instruct",
]

# GSM8K eval configuration
NUM_SHOTS = 5  # Few-shot examples
TASK = "gsm8k"
FILTER = "exact_match,strict-match"
NUM_CONCURRENT = 128
# tp accuracy with 2% buffer
MIN_ACCURACY = {
    # .buildkite/lm-eval-harness/configs/DeepSeek-V2-Lite-Chat.yaml
    "deepseek-ai/DeepSeek-V2-Lite-Chat": 0.64,
    # .buildkite/lm-eval-harness/configs/Qwen2.5-1.5B-Instruct.yaml
    "Qwen/Qwen2.5-1.5B-Instruct": 0.52,
}


# DeepSeek-V2-Lite-Chat is an MLA MoE with a dense first layer.
ROUTED_EXPERTS_MODEL = "deepseek-ai/DeepSeek-V2-Lite-Chat"
NUM_ROUTED_EXPERTS = 64
FIRST_MOE_LAYER = 1
ROUTED_EXPERTS_FILLER_TOKENS = 1024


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


class ParallelSetup(NamedTuple):
    tp_size: int
    pp_size: int
    dcp_size: int
    cp_kv_cache_interleave_size: int
    eager_mode: bool
    chunked_prefill: bool


class CPTestOptions(NamedTuple):
    multi_node_only: bool
    attn_backend: str | None = None
    dcp_comm_backend: str | None = None


@dataclass(slots=True)
class CPTestSettings:
    parallel_setups: list[ParallelSetup]
    distributed_backends: list[str]
    runner: RunnerOption
    test_options: CPTestOptions

    @staticmethod
    def detailed(
        *,
        tp_base: int = 4,
        pp_base: int = 1,
        dcp_multipliers: list[float] | None = None,
        cp_kv_cache_interleave_size: int = 1,
        multi_node_only: bool = False,
        runner: RunnerOption = "auto",
        attn_backend: str | None = None,
        dcp_comm_backend: str | None = None,
    ):
        parallel_setups = []
        if dcp_multipliers is None:
            dcp_multipliers = [
                0.5,
            ]
        for eager_mode_val in [False]:
            for pp_multiplier in [1]:
                for dcp_multiplier in dcp_multipliers:
                    for chunked_prefill_val in [True]:
                        parallel_setups.append(
                            ParallelSetup(
                                tp_size=tp_base,
                                pp_size=pp_multiplier * pp_base,
                                dcp_size=int(dcp_multiplier * tp_base),
                                cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
                                eager_mode=eager_mode_val,
                                chunked_prefill=chunked_prefill_val,
                            )
                        )
        return CPTestSettings(
            parallel_setups=parallel_setups,
            distributed_backends=["mp"],
            runner=runner,
            test_options=CPTestOptions(
                multi_node_only=multi_node_only,
                attn_backend=attn_backend,
                dcp_comm_backend=dcp_comm_backend,
            ),
        )

    def iter_params(self, model_id: str):
        opts = self.test_options

        for parallel_setup in self.parallel_setups:
            for backend in self.distributed_backends:
                yield (
                    model_id,
                    parallel_setup,
                    backend,
                    self.runner,
                    opts,
                )


CUDA_CP_GENERATION_MODELS: dict[str, list[CPTestSettings]] = {}
if current_platform.is_rocm():
    CP_TEXT_GENERATION_MODELS = {
        "deepseek-ai/DeepSeek-V2-Lite-Chat": [
            CPTestSettings.detailed(dcp_multipliers=[1]),
        ],
        "Qwen/Qwen2.5-1.5B-Instruct": [
            CPTestSettings.detailed(dcp_multipliers=[1]),
        ],
    }
elif current_platform.is_xpu():
    CP_TEXT_GENERATION_MODELS = {
        "deepseek-ai/DeepSeek-V2-Lite-Chat": [
            CPTestSettings.detailed(dcp_multipliers=[1]),
        ],
    }
else:
    CP_TEXT_GENERATION_MODELS = {}
    CUDA_CP_GENERATION_MODELS = {
        "deepseek-ai/DeepSeek-V2-Lite-Chat": [
            CPTestSettings.detailed(
                dcp_multipliers=[0.5],
                cp_kv_cache_interleave_size=64,
                attn_backend="FLASHMLA",
            ),
            CPTestSettings.detailed(
                dcp_multipliers=[1],
                attn_backend="FLASHMLA",
                dcp_comm_backend="flashinfer_a2a_fused",
            ),
        ],
        "Qwen/Qwen2.5-1.5B-Instruct": [
            CPTestSettings.detailed(
                cp_kv_cache_interleave_size=16, attn_backend="FLASH_ATTN"
            ),
            CPTestSettings.detailed(
                cp_kv_cache_interleave_size=16, attn_backend="FLASHINFER"
            ),
        ],
        "Qwen/Qwen3.5-0.8B": [
            CPTestSettings.detailed(
                cp_kv_cache_interleave_size=16,
                attn_backend="FLASH_ATTN",
            ),
        ],
    }


def _test_cp_gsm8k(
    model_id: str,
    parallel_setup: ParallelSetup,
    distributed_backend: str,
    runner: RunnerOption,
    test_options: CPTestOptions,
    num_gpus_available: int,
    *,
    method: Literal["generate"],
    is_multimodal: bool,
):
    (
        tp_size,
        pp_size,
        dcp_size,
        cp_kv_cache_interleave_size,
        eager_mode,
        chunked_prefill,
    ) = parallel_setup

    model_info = HF_EXAMPLE_MODELS.find_hf_info(model_id)
    model_info.check_transformers_version(on_fail="skip")

    trust_remote_code = model_info.trust_remote_code
    tokenizer_mode = model_info.tokenizer_mode
    hf_overrides = model_info.hf_overrides

    model_info.check_available_online(on_fail="skip")

    if num_gpus_available < tp_size * pp_size:
        pytest.skip(f"Need at least {tp_size} x {pp_size} GPUs")
    if VLLM_MULTI_NODE and distributed_backend == "mp":
        pytest.skip(
            "Skipping multi-node pipeline parallel test for "
            "multiprocessing distributed backend"
        )
    if test_options.multi_node_only and not VLLM_MULTI_NODE:
        pytest.skip("Not in multi-node setting")

    server_args = [
        # use half precision for speed and memory savings in CI environment
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        "64",
        "--gpu-memory-utilization",
        "0.9",
    ]
    if chunked_prefill:
        server_args.append("--enable-chunked-prefill")
    if eager_mode:
        server_args.append("--enforce-eager")
    if runner != "auto":
        server_args.extend(["--runner", runner])
    if trust_remote_code:
        server_args.append("--trust-remote-code")
    if tokenizer_mode:
        server_args.extend(["--tokenizer-mode", tokenizer_mode])
    if hf_overrides:
        server_args.extend(["--hf-overrides", json.dumps(hf_overrides)])

    server_args.extend(
        [
            "--tensor-parallel-size",
            str(tp_size),
            "--pipeline-parallel-size",
            str(pp_size),
            "--decode-context-parallel-size",
            str(dcp_size),
            "--cp-kv-cache-interleave-size",
            str(cp_kv_cache_interleave_size),
            "--distributed-executor-backend",
            distributed_backend,
        ]
    )

    with RemoteOpenAIServer(
        model_id,
        server_args,
        max_wait_seconds=720,
    ) as remote_server:
        url = f"{remote_server.url_for('v1')}/completions"

        model_args = (
            f"model={model_id},"
            f"base_url={url},"
            f"num_concurrent={NUM_CONCURRENT},tokenized_requests=False"
        )

        results = lm_eval.simple_evaluate(
            model="local-completions",
            model_args=model_args,
            tasks=TASK,
            num_fewshot=NUM_SHOTS,
        )

        # Validate accuracy is reasonable
        accuracy = results["results"][TASK][FILTER]
        min_accuracy = MIN_ACCURACY[model_id]
        assert accuracy >= min_accuracy, (
            f"TP+DCP accuracy too low: {accuracy:.3f} < {min_accuracy:.3f}"
        )


if CP_TEXT_GENERATION_MODELS:

    @pytest.mark.parametrize(
        (
            "model_id",
            "parallel_setup",
            "distributed_backend",
            "runner",
            "test_options",
        ),
        [
            params
            for model_id, settings in CP_TEXT_GENERATION_MODELS.items()
            for setting in settings
            for params in setting.iter_params(model_id)
            if model_id in CP_TEST_MODELS
        ],
    )
    @create_new_process_for_each_test()
    def test_cp_generation(
        model_id: str,
        parallel_setup: ParallelSetup,
        distributed_backend: str,
        runner: RunnerOption,
        test_options: CPTestOptions,
        num_gpus_available,
    ):
        if current_platform.is_xpu():
            pass
        elif (
            model_id == "deepseek-ai/DeepSeek-V2-Lite-Chat"
            and torch.cuda.get_device_capability() < (9, 0)
        ):
            pytest.skip(reason="MLA+DCP requires compute capability of 9.0 or higher")
        elif (
            model_id == "Qwen/Qwen2.5-1.5B-Instruct"
            and torch.cuda.get_device_capability() != (9, 0)
        ):
            pytest.skip(reason="GQA+DCP currently requires compute capability of 9.0")

        _test_cp_gsm8k(
            model_id,
            parallel_setup,
            distributed_backend,
            runner,
            test_options,
            num_gpus_available,
            method="generate",
            is_multimodal=False,
        )


def _cp_generate(
    llm: LLM, prompts: list[TokensPrompt], *, cached: int | None = None
) -> list[TokensTextLogprobs]:
    params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, logprobs=5)
    results = llm.generate(prompts, params, use_tqdm=False)
    outputs = []
    for prompt, result in zip(prompts, results, strict=True):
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


def _compare_cp_outputs(
    reference: list[TokensTextLogprobs], actual: list[TokensTextLogprobs], dcp_size: int
):
    name = f"DCP={dcp_size}"
    check_logprobs_close(
        outputs_0_lst=reference, outputs_1_lst=actual, name_0="DCP=1", name_1=name
    )
    # Bound drift over shared contexts separately for each request.
    for ref, out in zip(reference, actual, strict=True):
        check_logprobs_shift(
            outputs_0_lst=[ref],
            outputs_1_lst=[out],
            name_0="DCP=1",
            name_1=name,
            num_logprobs=5,
            max_mean_shift=0.1,
            max_shift=0.5,
        )


def _natural_cp_prompts(model_id: str, lengths: tuple[int, ...]) -> list[TokensPrompt]:
    """Build exact-length natural-text prompts so BF16 logits stay peaked."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    places = (
        "Willow Park",
        "River Street",
        "Holly Hill",
        "Cedar Lane",
        "Oak Meadow",
        "Spring Garden",
        "North Point",
        "Mill Road",
    )
    times = (
        "Monday morning",
        "Tuesday evening",
        "Wednesday afternoon",
        "Thursday morning",
        "Friday afternoon",
        "Saturday evening",
    )
    specs = (
        (
            "Once a harbor lamp guided ships home.",
            "the visibility of the harbor lamp",
            1,
            "…\n\nOnce a harbor",
        ),
        (
            "Long ago, the library opened early.",
            "the use of the reading room",
            2,
            "…\n\nLong ago, the",
        ),
        (
            "The water department checks well water monthly.",
            "the quality of drinking water",
            3,
            "…\n\nThe water department",
        ),
    )
    prompts = []
    for num_tokens, (intro, subject, start, ending) in zip(lengths, specs, strict=True):
        parts = [intro, " "]
        for i in range(48):
            location = places[(start + i) % len(places)]
            when = times[(i // len(places) + i) % len(times)]
            parts.append(
                f"On {when}, our team visited {location} to study {subject}. "
                f"We took notes at {i + 2} locations and compared the results "
                "with the observations made during our previous visit. "
            )
        body = encode("".join(parts))
        tail = encode(ending)
        use_tail = tail if len(encode(intro)) + len(tail) <= num_tokens else []
        ids = body[: num_tokens - len(use_tail)] + use_tail
        assert len(ids) == num_tokens
        prompts.append(TokensPrompt(prompt_token_ids=ids))
    return prompts


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(90),
    reason="Four-GPU GQA and MLA comparison on Hopper",
)
@pytest.mark.parametrize(
    "model_id,setup,options",
    [
        pytest.param(
            model_id,
            setup,
            opts,
            id=f"{model_id}-{opts.attn_backend}-dcp{setup.dcp_size}",
        )
        for model_id, settings in CUDA_CP_GENERATION_MODELS.items()
        for setting in settings
        for _, setup, _, _, opts in setting.iter_params(model_id)
    ],
)
@multi_gpu_test(num_gpus=4)
def test_cuda_cp_generation_short(
    vllm_runner,
    monkeypatch,
    model_id: str,
    setup: ParallelSetup,
    options: CPTestOptions,
):
    """Compare CUDA backends with the same TP layout and DCP off."""
    if (
        options.dcp_comm_backend == "flashinfer_a2a_fused"
        and not has_flashinfer_dcp_a2a_lse_reduce()
    ):
        pytest.skip("Needs FlashInfer >= 0.7.6.")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    interleave = setup.cp_kv_cache_interleave_size
    prompts = _natural_cp_prompts(
        model_id, (max(1, interleave - 1), interleave + 1, 513)
    )
    outputs = []
    for dcp_size in (1, setup.dcp_size):
        with vllm_runner(
            model_id,
            dtype="bfloat16",
            tensor_parallel_size=setup.tp_size,
            decode_context_parallel_size=dcp_size,
            cp_kv_cache_interleave_size=interleave,
            block_size=64 if options.attn_backend == "FLASHMLA" else 16,
            attention_config={"backend": options.attn_backend},
            enable_flashinfer_autotune=False,
            dcp_comm_backend=options.dcp_comm_backend,
            distributed_executor_backend="mp",
            enforce_eager=True,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            max_num_batched_tokens=256,
            max_num_seqs=4,
            max_model_len=1024,
        ) as runner:
            parallel = runner.llm.llm_engine.vllm_config.parallel_config
            assert parallel.decode_context_parallel_size == dcp_size
            assert parallel.cp_kv_cache_interleave_size == interleave
            outputs.append(_cp_generate(runner.llm, prompts))
    _compare_cp_outputs(outputs[0], outputs[1], setup.dcp_size)


PCP_ROUTED_EXPERTS_MAX_TOKENS = 8
# The short prompt decodes while the long prompt is still prefilling.
PCP_ROUTED_EXPERTS_PROMPT_TOKENS = (1000, 40)


def _collect_pcp_routing_rows(
    vllm_runner, tp_size: int, pcp_size: int, enable_ep: bool
) -> list[tuple[np.ndarray, list[int]]]:
    """Return the cold rows and sampled tokens of each prompt after checking
    prefix-cache and CPU-reload rows."""
    model_info = HF_EXAMPLE_MODELS.find_hf_info(ROUTED_EXPERTS_MODEL)
    params = SamplingParams(
        temperature=0, max_tokens=PCP_ROUTED_EXPERTS_MAX_TOKENS, ignore_eos=True
    )
    rng = np.random.default_rng(0)
    prompts = [
        _random_prompt(rng, num_tokens)
        for num_tokens in PCP_ROUTED_EXPERTS_PROMPT_TOKENS
    ]
    with vllm_runner(
        ROUTED_EXPERTS_MODEL,
        trust_remote_code=model_info.trust_remote_code,
        dtype="bfloat16",
        max_model_len=2048,
        block_size=64,
        tensor_parallel_size=tp_size,
        distributed_executor_backend="mp",
        prefill_context_parallel_size=pcp_size,
        enable_expert_parallel=enable_ep,
        # Decodes replay FULL CUDA graphs; prefills run PIECEWISE.
        enforce_eager=False,
        compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE"},
        enable_chunked_prefill=True,
        max_num_batched_tokens=256,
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

        def generate(
            prompts: list[TokensPrompt],
        ) -> list[tuple[np.ndarray, list[int], int]]:
            outputs = llm.generate(prompts, params, use_tqdm=False)
            rows = []
            for prompt, output in zip(prompts, outputs, strict=True):
                prompt_rows = output.outputs[0].routed_experts
                assert prompt_rows is not None
                assert prompt_rows.dtype == np.uint8
                num_tokens = (
                    len(prompt["prompt_token_ids"]) + PCP_ROUTED_EXPERTS_MAX_TOKENS - 1
                )
                assert prompt_rows.shape[0] == num_tokens
                assert prompt_rows.max() < NUM_ROUTED_EXPERTS
                assert not prompt_rows[:, :FIRST_MOE_LAYER].any()
                token_ids = list(output.outputs[0].token_ids)
                rows.append((prompt_rows, token_ids, output.num_cached_tokens or 0))
            return rows

        cold = [(rows, token_ids) for rows, token_ids, _ in generate(prompts)]
        cold_rows = cold[0][0]

        ((gpu_rows, _, num_cached),) = generate(prompts[:1])
        assert num_cached > 0, "Expected a GPU prefix-cache hit"
        np.testing.assert_array_equal(
            gpu_rows[:num_cached],
            cold_rows[:num_cached],
            err_msg=f"Rows changed within the {num_cached}-token GPU hit",
        )

        # The AuxOutput connector retains rows for twice the GPU block count
        # with a KV connector: 1.5x the GPU cache evicts the prompt from the
        # GPU and keeps its rows. Prefix-cache resets would drop the rows.
        cache_config = llm.llm_engine.vllm_config.cache_config
        assert cache_config.num_gpu_blocks is not None
        gpu_tokens = cache_config.num_gpu_blocks * cache_config.block_size
        num_fillers = -(-int(gpu_tokens * 1.5) // ROUTED_EXPERTS_FILLER_TOKENS)
        llm.generate(
            [
                _random_prompt(rng, ROUTED_EXPERTS_FILLER_TOKENS)
                for _ in range(num_fillers)
            ],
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
        ((cpu_rows, _, num_cached),) = generate(prompts[:1])
        assert _loaded_cpu_blocks(llm) > loaded_before, "Expected a CPU KV reload"
        assert num_cached > 0
        np.testing.assert_array_equal(
            cpu_rows[:num_cached],
            cold_rows[:num_cached],
            err_msg=f"Rows changed within the {num_cached}-token CPU reload",
        )
    return cold


@pytest.mark.skipif(
    VLLM_MULTI_NODE, reason="Routed-expert replay uses a single-node engine"
)
@pytest.mark.parametrize("enable_ep", [False, True], ids=["no-ep", "ep"])
@pytest.mark.parametrize(
    "tp_size",
    [
        pytest.param(1, marks=multi_gpu_marks(num_gpus=2)),
        pytest.param(2, marks=multi_gpu_marks(num_gpus=4)),
    ],
)
def test_pcp_routed_experts_match_tp(vllm_runner, tp_size, enable_ep, monkeypatch):
    """Match cached routing rows and compare cold rows under PCP."""
    if not (current_platform.is_cuda() and current_platform.has_device_capability(90)):
        pytest.skip("MLA+PCP requires CUDA compute capability 9.0 or higher")
    HF_EXAMPLE_MODELS.find_hf_info(ROUTED_EXPERTS_MODEL).check_available_online(
        on_fail="skip"
    )
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    envs.disable_envs_cache()

    pcp_size = 2
    tp_rows = _collect_pcp_routing_rows(
        vllm_runner, tp_size=tp_size * pcp_size, pcp_size=1, enable_ep=enable_ep
    )
    pcp_rows = _collect_pcp_routing_rows(
        vllm_runner, tp_size=tp_size, pcp_size=pcp_size, enable_ep=enable_ep
    )

    # PCP changes the attention reduction order, so a near-tied expert may
    # flip, and a near-tied greedy token may too. Compare rows up to the first
    # sampled token that differs: later rows route a different context. A row
    # shifted by one token shares far fewer experts.
    for (tp_prompt_rows, tp_tokens), (pcp_prompt_rows, pcp_tokens), prompt_len in zip(
        tp_rows, pcp_rows, PCP_ROUTED_EXPERTS_PROMPT_TOKENS, strict=True
    ):
        num_same_tokens = next(
            (i for i, (a, b) in enumerate(zip(tp_tokens, pcp_tokens)) if a != b),
            PCP_ROUTED_EXPERTS_MAX_TOKENS,
        )
        # The row of sampled token i routes the next forward, so rows up to
        # the first differing token share the same context.
        num_rows = prompt_len + num_same_tokens
        tp_moe = tp_prompt_rows[:num_rows, FIRST_MOE_LAYER:]
        pcp_moe = pcp_prompt_rows[:num_rows, FIRST_MOE_LAYER:]
        overlap = _topk_overlap(pcp_moe, tp_moe)
        shifted = _topk_overlap(pcp_moe[1:], tp_moe[:-1])
        assert overlap.mean() >= 0.9, f"{overlap.mean()=}"
        assert overlap.mean(axis=-1).min() >= 0.5, f"{overlap.mean(axis=-1).min()=}"
        assert shifted.mean() < 0.8 * overlap.mean(), f"{shifted.mean()=}"


@pytest.fixture
def sparse_pcp_args(monkeypatch):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    envs.disable_envs_cache()
    return dict(
        prefill_context_parallel_size=2,
        distributed_executor_backend="mp",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        enable_return_routed_experts=True,
        disable_log_stats=False,
        max_model_len=1536,
        max_num_batched_tokens=256,
        max_num_seqs=8,
        block_size=64,
        num_gpu_blocks_override=32,
        kv_cache_dtype="fp8_ds_mla",
        attention_config={"backend": "FLASHMLA_SPARSE"},
        kernel_config={
            "enable_jit_warmup": False,
            "enable_flashinfer_autotune": False,
        },
    )


@pytest.mark.skipif(
    VLLM_MULTI_NODE or not current_platform.is_device_capability_family(100),
    reason="The sparse MLA replay fixture uses single-node Blackwell GPUs.",
)
@multi_gpu_test(num_gpus=2)
def test_pcp_dcp_routed_expert_objects_with_cpu_offloading(
    vllm_runner, shardq_checkpoint, sparse_pcp_args, tmp_path, monkeypatch
):
    """Read exact PCP+DCP routing rows from objects after both cache paths."""
    monkeypatch.setenv("VLLM_USE_SIMPLE_KV_OFFLOAD", "0")
    rng = np.random.default_rng(0)

    def prompt(length):
        return TokensPrompt(prompt_token_ids=rng.integers(2, 1024, length).tolist())

    prompts = [prompt(1025), prompt(33)]
    params = SamplingParams(
        temperature=0, max_tokens=4, ignore_eos=True, detokenize=False
    )
    store = FileObjectStore.create(str(tmp_path))
    with vllm_runner(
        shardq_checkpoint,
        **sparse_pcp_args,
        decode_context_parallel_size=2,
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "decode_cudagraph_capture_request_sizes": [1, 2, 4, 8],
        },
        kv_offloading_size=0.25,
        aux_output_config={
            "object_key_prefix": "pcp-replay",
            "object_store": f"{FileObjectStore.__module__}.FileObjectStore",
            "object_store_extra_config": {"directory": str(tmp_path)},
        },
    ) as runner:
        llm = runner.get_llm()
        kv_transfer = llm.llm_engine.vllm_config.kv_transfer_config
        assert kv_transfer.kv_connector == "OffloadingConnector"

        def generate(requests):
            results = []
            for request, output in zip(
                requests, llm.generate(requests, params, use_tqdm=False), strict=True
            ):
                completion = output.outputs[0]
                assert completion.aux_objects
                parts = []
                position = 0
                for key, start, end in completion.aux_objects:
                    assert start == position
                    part = read_aux_rows(store, [key], "routed_experts", timeout_s=30)
                    assert len(part) >= end - start > 0
                    parts.append(part[: end - start])
                    position = end
                rows = np.concatenate(parts)
                assert rows.shape == (len(request["prompt_token_ids"]) + 3, 2, 2)
                assert rows.dtype == np.uint8
                assert rows.max() < 4
                assert not rows[:, 0].any()
                results.append((rows, output.num_cached_tokens or 0))
            return results

        cold, _ = generate(prompts)[0]
        external_hit_metric = "vllm:external_prefix_cache_hits"
        external_before = _offload_metric(llm, external_hit_metric, Counter)
        ((gpu_rows, cached),) = generate(prompts[:1])
        assert cached > 0
        assert _offload_metric(llm, external_hit_metric, Counter) == external_before
        np.testing.assert_array_equal(gpu_rows[:cached], cold[:cached])

        llm.generate(
            [prompt(1024) for _ in range(8)],
            SamplingParams(max_tokens=1, detokenize=False),
            use_tqdm=False,
        )
        deadline = time.monotonic() + 30
        while not _offload_metric(llm, "vllm:kv_offload_store_bytes", Counter):
            assert time.monotonic() < deadline, "CPU stores did not finish"
            llm.generate([prompt(33)], params, use_tqdm=False)

        load_metric = "vllm:kv_offload_load_bytes"
        loaded_before = _offload_metric(llm, load_metric, Counter)
        ((cpu_rows, cached),) = generate(prompts[:1])
        assert cached > 0
        assert _offload_metric(llm, external_hit_metric, Counter) > external_before
        assert _offload_metric(llm, load_metric, Counter) > loaded_before
        np.testing.assert_array_equal(cpu_rows[:cached], cold[:cached])


@pytest.fixture
def pcp_mtp_checkpoint(shardq_mtp_checkpoint, tmp_path):
    # Give both heads the same greedy prediction while keeping the seeded MoE
    # weights, so this test exercises accepted drafts on every run.
    source = Path(shardq_mtp_checkpoint)
    weights = load_file(source / "model.safetensors")
    for name in ("lm_head.weight", "model.layers.2.shared_head.head.weight"):
        weights[name] = torch.zeros_like(weights[name])
    save_file(weights, tmp_path / "model.safetensors", metadata={"format": "pt"})
    (tmp_path / "config.json").write_bytes((source / "config.json").read_bytes())
    return str(tmp_path)


@pytest.mark.skipif(
    VLLM_MULTI_NODE or not current_platform.is_device_capability_family(100),
    reason="The sparse MLA replay fixture uses single-node Blackwell GPUs.",
)
@multi_gpu_test(num_gpus=2)
def test_pcp_routed_expert_replay_with_mtp(
    vllm_runner, pcp_mtp_checkpoint, sparse_pcp_args
):
    """Keep PCP routing rows aligned with accepted MTP tokens on replay."""
    prompt = TokensPrompt(prompt_token_ids=[2 + i % 997 for i in range(1025)])
    params = SamplingParams(
        temperature=0, max_tokens=16, ignore_eos=True, detokenize=False
    )
    with vllm_runner(
        pcp_mtp_checkpoint,
        **sparse_pcp_args,
        enforce_eager=True,
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": 3,
            "index_share_for_mtp_iteration": True,
        },
    ) as runner:
        llm = runner.get_llm()
        accepted_metric = "vllm:spec_decode_num_accepted_tokens"
        accepted_before = _offload_metric(llm, accepted_metric, Counter)
        (cold,) = llm.generate([prompt], params, use_tqdm=False)
        accepted = _offload_metric(llm, accepted_metric, Counter) - accepted_before
        drafts = _offload_metric(llm, "vllm:spec_decode_num_draft_tokens", Counter)
        assert accepted > 0, f"MTP accepted no tokens from {drafts} drafts"
        cold_rows = cold.outputs[0].routed_experts
        assert cold_rows is not None
        assert cold_rows.shape == (1025 + 16 - 1, 2, 2)
        assert cold_rows.dtype == np.uint8 and cold_rows.max() < 4

        (replay,) = llm.generate([prompt], params, use_tqdm=False)
        replay_rows = replay.outputs[0].routed_experts
        assert replay_rows is not None and replay_rows.shape == cold_rows.shape
        cached = replay.num_cached_tokens or 0
        assert cached > 0
        np.testing.assert_array_equal(replay_rows[:cached], cold_rows[:cached])


def _mooncake_control_port() -> int:
    # Keep both ports out of the range used by Mooncake's bind(0) event sockets.
    with open("/proc/sys/net/ipv4/ip_local_port_range") as f:
        ephemeral_start = int(f.read().split()[0])
    ports = range(1024, ephemeral_start - 1)
    for port in random.sample(ports, min(100, len(ports))):
        with socket.socket() as first, socket.socket() as second:
            try:
                first.bind(("127.0.0.1", port))
                second.bind(("127.0.0.1", port + 1))
            except OSError:
                continue
            return port
    raise RuntimeError("Could not find two consecutive Mooncake control ports")


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Mooncake PCP requires CUDA")
@multi_gpu_test(num_gpus=2)
def test_mooncake_consumer_starts_with_two_pcp_shards(vllm_runner, monkeypatch):
    from vllm.distributed.ec_transfer.ec_connector.mooncake.control import ControlClient

    monkeypatch.setenv("MC_FORCE_TCP", "1")
    port = _mooncake_control_port()
    config = ECTransferConfig(
        ec_connector="ECMooncakeConnector",
        ec_role="ec_consumer",
        ec_ip="127.0.0.1",
        ec_port=port,
        ec_buffer_device="cpu",
        ec_buffer_size=1 << 20,
        ec_connector_extra_config={"mooncake_protocol": "tcp"},
    )
    with (
        vllm_runner(
            "vllm/tiny-random-DeepseekV2ForCausalLM",
            revision="c0146ef3550ef77c6520211184cf41184b92346a",
            prefill_context_parallel_size=2,
            distributed_executor_backend="mp",
            dtype="bfloat16",
            enforce_eager=True,
            max_model_len=128,
            max_num_batched_tokens=128,
            max_num_seqs=1,
            enable_prefix_caching=False,
            ec_transfer_config=config,
        ),
        closing(ControlClient(2000)) as client,
    ):
        addresses = [f"tcp://127.0.0.1:{port + rank}" for rank in range(2)]
        for addr in addresses:
            assert client.discover_shards(addr) == addresses


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Kimi multimodal PCP requires CUDA"
)
@pytest.mark.parametrize(
    "architecture",
    [
        pytest.param(
            "KimiVLForConditionalGeneration",
            marks=large_gpu_mark(min_gb=48),
            id="kimi-vl",
        ),
        pytest.param("KimiK25ForConditionalGeneration", id="kimi-k2.5"),
    ],
)
@multi_gpu_test(num_gpus=2)
def test_kimi_image_pcp_matches_unpartitioned(vllm_runner, image_assets, architecture):
    """Check chunked image prefill across PCP sizes and prefix reuse for Kimi-VL."""
    model = HF_EXAMPLE_MODELS.get_hf_info(architecture).default
    use_apc = architecture == "KimiVLForConditionalGeneration"
    # With Kimi-VL, 500 image tokens and shared text span the 512-token boundary.
    image = image_assets[0].pil_image.resize((560, 700) if use_apc else (560, 560))
    mm_data: MultiModalDataDict
    model_kwargs = {}
    if architecture == "KimiK25ForConditionalGeneration":
        media_start = "<|media_begin|>"
        mm_data = {"vision_chunk": [{"type": "image", "image": image, "uuid": None}]}
        model_kwargs = {
            "load_format": "dummy",
            "hf_overrides": {
                "text_config": {"num_hidden_layers": 1, "quantization_config": None},
                "vision_config": {"num_hidden_layers": 1, "vt_num_hidden_layers": 1},
            },
        }
    else:
        media_start = "<|media_start|>"
        mm_data = {"image": image}

    prefix = (
        "<|im_user|>user<|im_middle|>"
        f"{media_start}image<|media_content|><|media_pad|><|media_end|>"
    )
    if use_apc:
        prefix += "Look closely at the sign in the image. "

    def make_prompt(question: str) -> TextPrompt:
        return TextPrompt(
            prompt=f"{prefix}{question}<|im_end|><|im_assistant|>assistant<|im_middle|>",
            multi_modal_data=mm_data,
        )

    prompt = make_prompt("What text is on the sign?")
    sampling = SamplingParams(
        temperature=0, max_tokens=8, logprobs=5, ignore_eos=use_apc
    )
    max_num_batched_tokens = 128
    results: list[list[TokensTextLogprobs]] = []
    for pcp_size in (1, 2):
        with vllm_runner(
            model,
            trust_remote_code=True,
            dtype="bfloat16",
            prefill_context_parallel_size=pcp_size,
            distributed_executor_backend="mp",
            enforce_eager=True,
            enable_chunked_prefill=True,
            enable_prefix_caching=use_apc,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=1,
            **model_kwargs,
        ) as runner:
            warmup = None
            if use_apc:
                warmup = runner.llm.generate(
                    make_prompt("Which colors are visible?"),
                    SamplingParams(temperature=0, max_tokens=1),
                )[0]
            output = runner.llm.generate(prompt, sampling)[0]
            media_token_id = runner.llm.get_tokenizer().convert_tokens_to_ids(
                "<|media_pad|>"
            )
            assert isinstance(media_token_id, int)
            assert output.prompt_token_ids is not None
            assert (
                output.prompt_token_ids.count(media_token_id) > max_num_batched_tokens
            )
            completion = output.outputs[0]
            assert completion.token_ids
            result: TokensTextLogprobs = (
                list(completion.token_ids),
                completion.text,
                completion.logprobs,
            )
            pcp_results = [result]
            results.append(pcp_results)
            if warmup is None:
                continue

            assert warmup.prompt_token_ids is not None
            cached = output.num_cached_tokens
            assert cached is not None and 0 < cached < len(output.prompt_token_ids)
            assert output.prompt_token_ids[:cached] == warmup.prompt_token_ids[:cached]
            assert media_token_id not in output.prompt_token_ids[cached:]

            assert runner.llm.reset_prefix_cache()
            cold = runner.llm.generate(prompt, sampling)[0]
            assert cold.num_cached_tokens == 0
            assert cold.prompt_token_ids == output.prompt_token_ids
            uncached = cold.outputs[0]
            assert len(completion.token_ids) == sampling.max_tokens
            assert len(uncached.token_ids) == sampling.max_tokens
            cold_result: TokensTextLogprobs = (
                list(uncached.token_ids),
                uncached.text,
                uncached.logprobs,
            )
            check_logprobs_close(
                outputs_0_lst=[cold_result],
                outputs_1_lst=[result],
                name_0=f"PCP{pcp_size} cold",
                name_1=f"PCP{pcp_size} warm",
            )
            pcp_results.append(cold_result)

    check_logprobs_close(
        outputs_0_lst=results[0],
        outputs_1_lst=results[1],
        name_0="PCP1",
        name_1="PCP2",
    )


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or not (
        current_platform.is_device_capability_family(90)
        or current_platform.is_device_capability_family(100)
    ),
    reason="This test uses FA3 on SM90 or FA4 on SM100-family GPUs",
)
@pytest.mark.parametrize("case", ["diffkv", "helix", "fa2", "draft"])
@multi_gpu_test(num_gpus=2)
def test_flash_attention_dcp_matches_tp(vllm_runner, tmp_path, case):
    """DCP matches TP whether the model uses a separate Q projection group or not."""
    from transformers import AutoModelForCausalLM, MiMoV2FlashConfig, Qwen3Config

    common = dict(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=2 if case == "fa2" else 4,
        max_position_embeddings=128,
    )
    backend = "FLASH_ATTN"
    speculative_config = None
    if case in ("helix", "fa2"):
        config = Qwen3Config(**common, num_key_value_heads=2, head_dim=64)
    elif case == "draft":
        config = Qwen3Config(**common, num_key_value_heads=1, head_dim=64)
        speculative_config = {
            "method": "draft_model",
            "model": str(tmp_path),
            "num_speculative_tokens": 2,
            "draft_decode_context_parallel_size": 1,
        }
    else:
        config = MiMoV2FlashConfig(
            **common,
            num_key_value_heads=1,
            head_dim=192,
            v_head_dim=128,
            layer_types=["full_attention"],
            mlp_layer_types=["dense"],
            hybrid_layer_pattern=[0],
            moe_layer_freq=[0],
            layernorm_epsilon=1e-5,
        )
        backend = "FLASH_ATTN_DIFFKV"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        AutoModelForCausalLM.from_config(config).save_pretrained(tmp_path)

    # The short prompts start while another request is decoding.
    prompts = [
        TokensPrompt(prompt_token_ids=list(range(3, 3 + length)))
        for length in (8, 80, *[4] * 8)
    ]
    sampling_params = SamplingParams(
        temperature=0, max_tokens=4, ignore_eos=True, logprobs=5
    )
    results = []
    for dcp_size in (1, 2):
        tp_groups = {"q_proj": 1} if case != "diffkv" and dcp_size == 2 else {}
        with vllm_runner(
            str(tmp_path),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            tensor_parallel_size=2,
            tensor_parallel_group_sizes=tp_groups,
            decode_context_parallel_size=dcp_size,
            speculative_config=speculative_config,
            distributed_executor_backend="mp",
            attention_config={
                "backend": backend,
                "flash_attn_version": 2 if case == "fa2" else None,
            },
            max_model_len=128,
            max_num_seqs=2,
            max_num_batched_tokens=32,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            enforce_eager=True,
            kv_cache_memory_bytes=64 * 1024 * 1024,
        ) as runner:
            outputs = runner.llm.generate(prompts, sampling_params, use_tqdm=False)

        completions = [output.outputs[0] for output in outputs]
        assert len(completions) == len(prompts)
        for completion in completions:
            assert len(completion.token_ids) == sampling_params.max_tokens
            assert completion.logprobs is not None
            assert all(
                math.isfinite(logprob.logprob)
                for step in completion.logprobs
                for logprob in step.values()
            )
        results.append(
            [
                (list(output.token_ids), output.text, output.logprobs)
                for output in completions
            ]
        )

    check_logprobs_close(
        outputs_0_lst=results[0],
        outputs_1_lst=results[1],
        name_0="TP",
        name_1="TP+DCP",
    )
    for (tokens, _, tp_logprobs), (_, _, dcp_logprobs) in zip(*results):
        expected = tp_logprobs[0][tokens[0]].logprob
        assert dcp_logprobs[0][tokens[0]].logprob == pytest.approx(expected, abs=0.02)


@pytest.mark.skipif(
    current_platform.is_rocm(),
    reason="No ROCm attention backend supports DCP for non-MLA models",
)
@pytest.mark.parametrize(
    "error, sizes",
    [
        (
            "-tp.q_proj is not supported by this model",
            {"tensor_parallel_group_sizes": {"q_proj": 1}},
        ),
        (
            "No layer uses -dcp.indexer 1.",
            {"decode_context_parallel_group_sizes": {"indexer": 1}},
        ),
        # The default has this size too, but may go unused.
        (
            "No layer uses -pcp.attention 2.",
            {"prefill_context_parallel_group_sizes": {"attention": 2}},
        ),
    ],
)
@multi_gpu_only(num_gpus=2)
def test_unused_parallel_group_fails(vllm_runner, tmp_path, capfd, error, sizes):
    """A model without layers in a group rejects a size for it."""
    Gemma2Config(
        architectures=["Gemma2ForCausalLM"],
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        layer_types=["full_attention"],
        max_position_embeddings=128,
    ).save_pretrained(tmp_path)
    with (
        pytest.raises(RuntimeError, match="initialization failed"),
        vllm_runner(
            str(tmp_path),
            skip_tokenizer_init=True,
            load_format="dummy",
            tensor_parallel_size=2,
            decode_context_parallel_size=2,
            distributed_executor_backend="mp",
            max_model_len=128,
            **sizes,
        ),
    ):
        pass
    assert error in "".join(capfd.readouterr())


def _qwen35_completion(output, params: SamplingParams) -> TokensTextLogprobs:
    completion = output.outputs[0]
    assert len(completion.token_ids) == params.max_tokens
    assert completion.logprobs is not None
    return list(completion.token_ids), completion.text, completion.logprobs


def _qwen35_chunked_outputs(llm, low: int, high: int) -> list[TokensTextLogprobs]:
    rng = np.random.default_rng(42)
    params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, logprobs=5)
    outputs = []
    for lengths in ((1,), (7, 181, 93)):
        prompts = [
            TokensPrompt(prompt_token_ids=rng.integers(low, high, length).tolist())
            for length in lengths
        ]
        outputs.extend(
            _qwen35_completion(output, params)
            for output in llm.generate(prompts, params, use_tqdm=False)
        )
    return outputs


def _qwen35_gdn_shard(model: torch.nn.Module) -> tuple[int, int, int, int]:
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    gdn = next(m for m in model.modules() if isinstance(m, QwenGatedDeltaNetAttention))
    return (
        gdn.tp_rank,
        gdn.conv1d.weight.shape[0],
        gdn.A_log.numel(),
        gdn.kv_cache[1].shape[1],
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Qwen3.5 PCP uses CUDA")
@pytest.mark.usefixtures("enable_pickle")
@multi_gpu_test(num_gpus=2)
def test_qwen35_hybrid_pcp_chunked_prefill(vllm_runner):
    """Check rank-local GDN shards and generation across PCP chunks."""
    model = HF_EXAMPLE_MODELS.get_hf_info("Qwen3_5ForConditionalGeneration").default
    results = []
    layouts = []
    for pcp_size in (1, 2):
        with vllm_runner(
            model,
            language_model_only=True,
            attention_config={"backend": "FLASH_ATTN"},
            prefill_context_parallel_size=pcp_size,
            distributed_executor_backend="mp",
            dtype="bfloat16",
            max_model_len=512,
            max_num_seqs=3,
            max_num_batched_tokens=64,
            kv_cache_memory_bytes=128 * 1024 * 1024,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            enforce_eager=True,
        ) as runner:
            layouts.append(runner.llm.apply_model(_qwen35_gdn_shard))
            results.append(_qwen35_chunked_outputs(runner.llm, 100, 25000))

    [(rank, conv_channels, value_heads, state_heads)] = layouts[0]
    assert rank == 0
    assert state_heads == value_heads
    assert sorted(layouts[1]) == [
        (rank, conv_channels // 2, value_heads // 2, state_heads // 2)
        for rank in range(2)
    ]
    check_logprobs_close(
        outputs_0_lst=results[0],
        outputs_1_lst=results[1],
        name_0="PCP1",
        name_1="PCP2",
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Qwen3.5 PCP uses CUDA")
@multi_gpu_test(num_gpus=2)
def test_qwen35_hybrid_pcp_prefix_cache(vllm_runner):
    """A warm shared prefix must resume the same GDN state with and without PCP."""
    model = HF_EXAMPLE_MODELS.get_hf_info("Qwen3_5ForConditionalGeneration").default
    block_size = 640
    prefix = np.random.default_rng(42).integers(100, 25000, 2 * block_size).tolist()
    seed_prompt = TokensPrompt(prompt_token_ids=[*prefix, 100])
    # A one-token continuation can leave a PCP rank without local query rows.
    probe = TokensPrompt(prompt_token_ids=[*prefix, 101])
    params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, logprobs=5)
    results = []
    for pcp_size in (1, 2):
        with vllm_runner(
            model,
            language_model_only=True,
            attention_config={"backend": "FLASH_ATTN"},
            prefill_context_parallel_size=pcp_size,
            distributed_executor_backend="mp",
            dtype="bfloat16",
            block_size=block_size,
            max_model_len=2048,
            max_num_seqs=2,
            max_num_batched_tokens=block_size,
            kv_cache_memory_bytes=256 * 1024 * 1024,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            enforce_eager=True,
        ) as runner:
            llm = runner.llm
            cold = llm.generate([probe], params, use_tqdm=False)[0]
            assert cold.num_cached_tokens == 0
            assert llm.reset_prefix_cache()
            llm.generate([seed_prompt], params, use_tqdm=False)
            warm = llm.generate([probe], params, use_tqdm=False)[0]
            assert warm.num_cached_tokens == len(prefix)

            completions = [_qwen35_completion(o, params) for o in (cold, warm)]
            check_logprobs_close(
                outputs_0_lst=completions[:1],
                outputs_1_lst=completions[1:],
                name_0=f"PCP{pcp_size} cold",
                name_1=f"PCP{pcp_size} warm",
            )
            results.append(completions[1])

    check_logprobs_close(
        outputs_0_lst=results[:1],
        outputs_1_lst=results[1:],
        name_0="PCP1 warm",
        name_1="PCP2 warm",
    )


def _qwen35_expert_shard(model: torch.nn.Module) -> tuple[int, int, int]:
    from vllm.model_executor.models.qwen3_next import Qwen3NextSparseMoeBlock

    moe = next(m for m in model.modules() if isinstance(m, Qwen3NextSparseMoeBlock))
    config = moe.experts.moe_config
    return config.ep_rank, config.ep_size, config.num_local_experts


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Qwen3.5 PCP uses CUDA")
@pytest.mark.usefixtures("enable_pickle")
@multi_gpu_test(num_gpus=2)
def test_qwen35_moe_pcp_expert_parallel(vllm_runner, tmp_path):
    """Check that PCP preserves MoE generation with either expert layout."""
    from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

    # Save once so both parallel layouts load the same weights.
    config = Qwen3_5MoeTextConfig(
        vocab_size=256,
        hidden_size=256,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        Qwen3_5MoeForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path)

    results = []
    for pcp_size, use_ep in ((1, False), (2, False), (2, True)):
        with vllm_runner(
            str(tmp_path),
            skip_tokenizer_init=True,
            attention_config={"backend": "FLASH_ATTN"},
            prefill_context_parallel_size=pcp_size,
            enable_expert_parallel=use_ep,
            all2all_backend="allgather_reducescatter",
            distributed_executor_backend="mp",
            dtype="bfloat16",
            max_model_len=512,
            max_num_seqs=3,
            max_num_batched_tokens=64,
            kv_cache_memory_bytes=64 * 1024 * 1024,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            enforce_eager=True,
        ) as runner:
            if use_ep:
                assert sorted(runner.llm.apply_model(_qwen35_expert_shard)) == [
                    (0, 2, 4),
                    (1, 2, 4),
                ]
            results.append(_qwen35_chunked_outputs(runner.llm, 3, 256))

    for name, actual in zip(("PCP2", "PCP2+EP"), results[1:], strict=True):
        check_logprobs_close(
            outputs_0_lst=results[0],
            outputs_1_lst=actual,
            name_0="PCP1",
            name_1=name,
        )


def _collect_dcp_routing_rows(vllm_runner, tp_size: int, dcp_size: int) -> np.ndarray:
    """Return the cold rows after checking prefix-cache and CPU-reload rows."""
    max_tokens = 4
    prompt_tokens = 1000
    model_info = HF_EXAMPLE_MODELS.find_hf_info(ROUTED_EXPERTS_MODEL)
    decode_token = 1000
    params = SamplingParams(
        temperature=0,
        max_tokens=max_tokens,
        ignore_eos=True,
        # Compare routing for identical decode inputs across TP and DCP.
        allowed_token_ids=[decode_token],
    )
    rng = np.random.default_rng(0)
    prompt = _random_prompt(rng, prompt_tokens)
    with vllm_runner(
        ROUTED_EXPERTS_MODEL,
        trust_remote_code=model_info.trust_remote_code,
        dtype="bfloat16",
        max_model_len=2048,
        block_size=64,
        tensor_parallel_size=tp_size,
        distributed_executor_backend="mp",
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

        def generate(prompts: list[TokensPrompt]) -> list[tuple[np.ndarray, int]]:
            outputs = llm.generate(prompts, params, use_tqdm=False)
            routed = []
            for output in outputs:
                assert list(output.outputs[0].token_ids) == [decode_token] * max_tokens
                rows = output.outputs[0].routed_experts
                assert rows is not None
                assert rows.dtype == np.uint8
                assert rows.shape[0] == prompt_tokens + max_tokens - 1
                assert rows.max() < NUM_ROUTED_EXPERTS
                assert not rows[:, :FIRST_MOE_LAYER].any()
                routed.append((rows, output.num_cached_tokens or 0))
            return routed

        ((cold_rows, _),) = generate([prompt])

        ((gpu_rows, num_cached),) = generate([prompt])
        assert num_cached > 0, "Expected a GPU prefix-cache hit"
        np.testing.assert_array_equal(
            gpu_rows[:num_cached],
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
        num_fillers = -(-int(gpu_tokens * 1.5) // ROUTED_EXPERTS_FILLER_TOKENS)
        llm.generate(
            [
                _random_prompt(rng, ROUTED_EXPERTS_FILLER_TOKENS)
                for _ in range(num_fillers)
            ],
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
        ((cpu_rows, num_cached),) = generate([prompt])
        assert _loaded_cpu_blocks(llm) > loaded_before, "Expected a CPU KV reload"
        assert num_cached > 0
        np.testing.assert_array_equal(
            cpu_rows[:num_cached],
            cold_rows[:num_cached],
            err_msg=f"Rows changed within the {num_cached}-token CPU reload",
        )
    return cold_rows


@pytest.mark.skipif(
    VLLM_MULTI_NODE, reason="Routed-expert replay uses a single-node engine"
)
@pytest.mark.parametrize(
    "dcp_size",
    [
        pytest.param(2, marks=multi_gpu_marks(num_gpus=2)),
        pytest.param(4, marks=multi_gpu_marks(num_gpus=4)),
    ],
)
def test_dcp_routed_experts_match_tp(vllm_runner, dcp_size: int, monkeypatch):
    """Match cached routing rows and compare cold rows under DCP."""
    if not (current_platform.is_cuda() and current_platform.has_device_capability(90)):
        pytest.skip("MLA+DCP requires CUDA compute capability 9.0 or higher")
    HF_EXAMPLE_MODELS.find_hf_info(ROUTED_EXPERTS_MODEL).check_available_online(
        on_fail="skip"
    )
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    envs.disable_envs_cache()

    tp_rows = _collect_dcp_routing_rows(vllm_runner, tp_size=dcp_size, dcp_size=1)
    dcp_rows = _collect_dcp_routing_rows(
        vllm_runner, tp_size=dcp_size, dcp_size=dcp_size
    )

    # DCP changes the attention reduction order, so a near-tied expert may
    # flip. A row shifted by one token shares far fewer experts.
    tp_moe = tp_rows[:, FIRST_MOE_LAYER:]
    dcp_moe = dcp_rows[:, FIRST_MOE_LAYER:]
    overlap = _topk_overlap(dcp_moe, tp_moe)
    shifted = _topk_overlap(dcp_moe[1:], tp_moe[:-1])
    assert overlap.mean() >= 0.9, f"{overlap.mean()=}"
    assert overlap.mean(axis=-1).min() >= 0.5, f"{overlap.mean(axis=-1).min()=}"
    assert shifted.mean() < 0.8 * overlap.mean(), f"{shifted.mean()=}"


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(90),
    reason="FlashAttention 3 requires Hopper",
)
@pytest.mark.parametrize("has_sinks", [False, True])
@pytest.mark.parametrize("chunked_prefill", [False, True])
@create_new_process_for_each_test()
def test_flash_attention_dcp_sinks(
    vllm_runner, tmp_path, num_gpus_available, has_sinks, chunked_prefill
):
    """DCP must preserve sink logits in prefill, context extension and decode."""
    from safetensors.torch import save_file
    from transformers import GraniteConfig, GraniteForCausalLM

    if num_gpus_available < 2:
        pytest.skip("DCP requires two GPUs")

    config = GraniteConfig(
        architectures=["GraniteForCausalLM"],
        vocab_size=256,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=1,
        max_position_embeddings=128,
        attention_multiplier=128**-0.5,
        embedding_multiplier=1.0,
        residual_multiplier=1.0,
        logits_scaling=1.0,
        attention_sinks=has_sinks,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = GraniteForCausalLM(config)
    weights = model.state_dict()
    if has_sinks:
        # Distinct per-head logits expose missing or misaligned sink contributions.
        weights["model.layers.0.self_attn.sinks"] = torch.tensor([1.0, 2.0, 3.0, 4.0])
    config.save_pretrained(tmp_path)
    save_file(weights, tmp_path / "model.safetensors")

    prompts = [TokensPrompt(prompt_token_ids=list(range(3, 3 + n))) for n in (8, 80)]
    outputs = []
    for dcp_size in (1, 2):
        with vllm_runner(
            str(tmp_path),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            tensor_parallel_size=2,
            decode_context_parallel_size=dcp_size,
            distributed_executor_backend="mp",
            attention_config={"backend": "FLASH_ATTN", "flash_attn_version": 3},
            max_model_len=128,
            max_logprobs=config.vocab_size,
            logprobs_mode="raw_logprobs",
            max_num_seqs=2,
            max_num_batched_tokens=32 if chunked_prefill else 128,
            enable_chunked_prefill=chunked_prefill,
            enable_prefix_caching=False,
            enforce_eager=True,
            kv_cache_memory_bytes=64 * 1024 * 1024,
        ) as runner:
            results = runner.llm.generate(
                prompts,
                SamplingParams(
                    temperature=0,
                    max_tokens=4,
                    ignore_eos=True,
                    allowed_token_ids=[1],
                    logprobs=config.vocab_size,
                ),
                use_tqdm=False,
            )
        # Fix the decode trajectory while comparing the unmasked model logprobs.
        outputs.append(
            torch.tensor(
                [
                    [
                        [
                            step[token_id].logprob
                            for token_id in range(config.vocab_size)
                        ]
                        for step in result.outputs[0].logprobs
                    ]
                    for result in results
                ]
            )
        )
    torch.testing.assert_close(outputs[0], outputs[1], atol=0.02, rtol=0)


def _set_flashinfer_test_scales(model: torch.nn.Module) -> None:
    from vllm.model_executor.layers.attention import Attention
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8StaticTensorSym,
        kNvfp4Dynamic,
    )
    from vllm.v1.attention.backends.flashinfer import FlashInferImpl

    layers = [layer for layer in model.modules() if isinstance(layer, Attention)]
    assert layers
    for layer in layers:
        # A unit scale cannot detect a decode kernel using the BF16 prefill scale.
        layer._q_scale.fill_(0.25)
        layer._q_scale_float = 0.25
        assert isinstance(layer.impl, FlashInferImpl)
        if layer.impl.dcp_world_size > 1:
            for quant_key in (kFp8StaticTensorSym, kNvfp4Dynamic):
                assert not layer.impl.fused_output_quant_supported(quant_key)


def _check_sm100_query_prequantization(model: torch.nn.Module) -> None:
    from vllm.model_executor.layers.attention import Attention
    from vllm.v1.attention.backends.flashinfer import FlashInferImpl

    for layer in model.modules():
        if isinstance(layer, Attention):
            assert isinstance(layer.impl, FlashInferImpl)
            assert layer.query_quant is not None
            assert layer.impl.requires_unquantized_query


@pytest.mark.skipif(not current_platform.is_cuda(), reason="FlashInfer requires CUDA")
@pytest.mark.usefixtures("enable_pickle")
@create_new_process_for_each_test()
def test_flashinfer_dcp_fp8_kv_cache(vllm_runner, num_gpus_available):
    """DCP with FP8 KV must generate correctly across prefill chunks."""
    if num_gpus_available < 2:
        pytest.skip("DCP requires two GPUs")

    prompts = [
        "def add(a, b):\n    return a + b\n\n" * 16 + "def subtract(a, b):\n    ",
        "def fibonacci(n):\n    ",
    ]
    outputs = {}
    for name, dcp_size, use_trtllm_attention in (
        ("tp", 1, None),
        ("dcp", 2, None),
        ("dcp_native", 2, False),
    ):
        with vllm_runner(
            "bigcode/tiny_starcoder_py",
            dtype="bfloat16",
            tensor_parallel_size=2,
            decode_context_parallel_size=dcp_size,
            distributed_executor_backend="mp",
            kv_cache_dtype="fp8",
            attention_config={
                "backend": "FLASHINFER",
                "use_trtllm_attention": use_trtllm_attention,
                "disable_flashinfer_q_quantization": dcp_size == 1,
            },
            max_model_len=512,
            max_num_seqs=2,
            max_num_batched_tokens=64,
            kv_cache_memory_bytes=128 * 1024 * 1024,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            enforce_eager=True,
            disable_custom_all_reduce=True,
        ) as model:
            model.apply_model(_set_flashinfer_test_scales)
            result = model.generate_greedy_logprobs(
                prompts, max_tokens=8, num_logprobs=5
            )
            for token_ids, _, logprobs in result:
                assert token_ids
                assert all(
                    math.isfinite(logprob.logprob)
                    for token_logprobs in logprobs
                    for logprob in token_logprobs.values()
                )
            if name == "dcp" and current_platform.is_device_capability_family(100):
                model.apply_model(_check_sm100_query_prequantization)
            outputs[name] = result

    for name in ("dcp", "dcp_native"):
        check_logprobs_close(
            outputs_0_lst=outputs["tp"],
            outputs_1_lst=outputs[name],
            name_0="tp",
            name_1=name,
        )


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="Canonical DCP secondary-tier KV offload test requires CUDA",
)
@pytest.mark.parametrize("family", ["gqa", "mla"])
@create_new_process_for_each_test()
def test_canonical_dcp_secondary_tier_cross_topology_reuse(
    vllm_runner,
    tmp_path,
    num_gpus_available,
    family: Literal["gqa", "mla"],
):
    """Persist canonical KV under (TP=2, DCP=2) and reload across topologies."""
    from safetensors.torch import save_file
    from transformers import (
        DeepseekV2Config,
        DeepseekV2ForCausalLM,
        LlamaConfig,
        LlamaForCausalLM,
    )

    if num_gpus_available < 2:
        pytest.skip("DCP requires two GPUs")

    model_dir = tmp_path / f"{family}_model"
    model_dir.mkdir()
    vocab_size = 256
    if family == "gqa":
        config = LlamaConfig(
            architectures=["LlamaForCausalLM"],
            vocab_size=vocab_size,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=64,
            max_position_embeddings=1024,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            hf_model = LlamaForCausalLM(config).to(torch.bfloat16)
        writer_topo = (2, 2, 16, 2)  # (tp, dcp, block_size, interleave) -> 32 logical
        reader_topo = (1, 1, 32, 1)  # cross-TP, cross-DCP, and cross-interleave
    else:
        config = DeepseekV2Config(
            architectures=["DeepseekV2ForCausalLM"],
            vocab_size=vocab_size,
            hidden_size=512,
            intermediate_size=1024,
            moe_intermediate_size=256,
            num_hidden_layers=2,
            first_k_dense_replace=2,
            n_routed_experts=8,
            num_experts_per_tok=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            kv_lora_rank=512,
            q_lora_rank=None,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            max_position_embeddings=2048,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            hf_model = DeepseekV2ForCausalLM(config).to(torch.bfloat16)
        writer_topo = (2, 2, 64, 1)  # replicated_layout=False -> 128 logical
        reader_topo = (2, 1, 128, 1)  # replicated_layout=True on mp -> 128 logical

    config.save_pretrained(model_dir)
    save_file(hf_model.state_dict(), model_dir / "model.safetensors")
    del hf_model

    logical_block_size = writer_topo[2] * writer_topo[1]
    assert logical_block_size == reader_topo[2] * reader_topo[1]
    num_prefix_chunks = 3
    rng = np.random.default_rng(74558)
    prefix = rng.integers(
        16, vocab_size, size=num_prefix_chunks * logical_block_size
    ).tolist()
    tail = [9, 11, 13]
    prompt = TokensPrompt(prompt_token_ids=prefix + tail)
    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=6,
        ignore_eos=True,
        logprobs=vocab_size,
    )

    def _transfer_config(root_dir) -> KVTransferConfig:
        return KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "cpu_bytes_to_use": 64 << 20,
                "spec_name": "TieringOffloadingSpec",
                "canonical_layout": True,
                "secondary_tiers": [{"type": "fs", "root_dir": str(root_dir)}],
            },
        )

    def _extract_tokens_and_logprobs(req_output) -> tuple[list[int], torch.Tensor]:
        out = req_output.outputs[0]
        assert out.logprobs is not None
        vec = torch.tensor(
            [[step[tok].logprob for tok in range(vocab_size)] for step in out.logprobs],
            dtype=torch.float32,
        )
        return list(out.token_ids), vec

    def _run_once(
        topo: tuple[int, int, int, int],
        fs_root,
        *,
        wait_for_fs_chunks: int = 0,
    ) -> tuple[int, float, list[int], torch.Tensor]:
        tp_size, dcp_size, block_size, interleave = topo
        with vllm_runner(
            str(model_dir),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            tensor_parallel_size=tp_size,
            decode_context_parallel_size=dcp_size,
            cp_kv_cache_interleave_size=interleave,
            distributed_executor_backend="mp",
            block_size=block_size,
            max_model_len=1024,
            max_logprobs=vocab_size,
            logprobs_mode="raw_logprobs",
            max_num_seqs=2,
            max_num_batched_tokens=1024,
            kv_cache_memory_bytes=64 << 20,
            enable_prefix_caching=True,
            enforce_eager=True,
            disable_log_stats=False,
            kv_transfer_config=_transfer_config(fs_root),
        ) as runner:
            llm = runner.llm
            before_ext = _offload_metric(
                llm, "vllm:external_prefix_cache_hits", Counter
            )
            [res] = llm.generate([prompt], sampling_params, use_tqdm=False)
            ext_hits = (
                _offload_metric(llm, "vllm:external_prefix_cache_hits", Counter)
                - before_ext
            )
            if wait_for_fs_chunks > 0:
                dummy_prompt = [TokensPrompt(prompt_token_ids=[5])]
                dummy_params = SamplingParams(max_tokens=1)
                deadline = time.monotonic() + 30.0
                while sum(1 for _ in fs_root.rglob("*.bin")) < wait_for_fs_chunks:
                    if time.monotonic() > deadline:
                        raise TimeoutError(
                            f"Timed out waiting for {wait_for_fs_chunks} FS chunks "
                            f"in {fs_root}"
                        )
                    llm.generate(dummy_prompt, dummy_params, use_tqdm=False)
                    time.sleep(0.05)
            toks, lps = _extract_tokens_and_logprobs(res)
            assert res.num_cached_tokens is not None
            return res.num_cached_tokens, ext_hits, toks, lps

    # 1. Cold reader baseline on an isolated empty directory.
    cold_cached, cold_ext, cold_tokens, cold_logprobs = _run_once(
        reader_topo, tmp_path / "cold_fs"
    )
    assert cold_cached == 0
    assert cold_ext == 0

    # 2. Writer persists canonical v3 chunks under (TP=2, DCP=2).
    shared_fs = tmp_path / "shared_fs"
    writer_cached, _, _, _ = _run_once(
        writer_topo, shared_fs, wait_for_fs_chunks=num_prefix_chunks
    )
    assert writer_cached == 0
    bin_files = sorted(shared_fs.rglob("*.bin"))
    assert len(bin_files) == num_prefix_chunks
    config_files = sorted(shared_fs.rglob("config.json"))
    assert len(config_files) == 1
    persisted_cfg = json.loads(config_files[0].read_text())
    assert str(persisted_cfg["canonical_format"]).startswith("v3-")
    assert persisted_cfg["tp_size"] == 1
    assert persisted_cfg["dcp_size"] == 1

    # 3. Cross-topology reader hits the persisted secondary-tier chunks.
    warm_cached, warm_ext, warm_tokens, warm_logprobs = _run_once(
        reader_topo, shared_fs
    )
    assert warm_cached == len(prefix)
    assert warm_ext == len(prefix)
    assert warm_tokens == cold_tokens
    torch.testing.assert_close(warm_logprobs, cold_logprobs, atol=5e-2, rtol=5e-2)

    # 4. Fault injection: corrupt persisted KV bytes in place (keeping exact
    # file sizes so short-read unlinking does not trigger) and confirm a fresh
    # reader consumes the corrupted disk KV rather than recomputing prefill.
    pattern = b"\x00\x41\x00\xc1"  # finite BF16 (+8.0, -8.0)
    for bin_path in bin_files:
        raw = bytearray(bin_path.read_bytes())
        start = (len(raw) // 4) & ~3
        end = ((3 * len(raw)) // 4) & ~3
        span = end - start
        assert span >= len(pattern)
        raw[start:end] = (pattern * (span // len(pattern) + 1))[:span]
        bin_path.write_bytes(raw)

    corrupt_cached, corrupt_ext, _, corrupt_logprobs = _run_once(reader_topo, shared_fs)
    assert corrupt_cached == len(prefix)
    assert corrupt_ext == len(prefix)
    max_logprob_shift = (corrupt_logprobs - warm_logprobs).abs().max().item()
    assert max_logprob_shift > 0.1, (
        "Expected corrupted disk KV to perturb reader logprobs, "
        f"got {max_logprob_shift}"
    )
