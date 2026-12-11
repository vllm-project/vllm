# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""WARNING: This test runs in both single-node (4 GPUs) and multi-node
(2 node with 2 GPUs each) modes. If the test only uses 2 GPUs, it is
important to set the distributed backend to "mp" to avoid Ray scheduling
all workers in a node other than the head node, which can cause the test
to fail.
"""

import json
import os
from dataclasses import dataclass
from typing import Literal, NamedTuple

import pytest

from vllm.config.model import _FLOAT16_NOT_SUPPORTED_MODELS, RunnerOption
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.transformers_utils.config import get_config

from ..models.registry import HF_EXAMPLE_MODELS
from ..models.utils import check_logprobs_close
from ..utils import (
    compare_two_settings,
    create_new_process_for_each_test,
    multi_gpu_only,
)

logger = init_logger("test_pipeline_parallel")


def _layered_captured_groups(worker):
    manager = worker.model_runner.cudagraph_manager
    groups = {"FULL": sorted({repr(desc.layer_group_idx) for desc in manager.graphs})}
    if manager.breakable_cg_runner is not None:
        groups["PIECEWISE"] = sorted(
            {repr(desc.layer_group_idx) for desc in manager.breakable_cg_runner.entries}
        )
    return groups


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="CUDA or ROCm required"
)
@pytest.mark.parametrize(
    "model,tp,pp,ep,enforce_eager",
    [
        ("Qwen/Qwen3-0.6B", 1, 1, False, False),
        ("Qwen/Qwen3-0.6B", 1, 2, False, True),
        ("Qwen/Qwen3-0.6B", 1, 2, False, False),
        ("Qwen/Qwen3-0.6B", 2, 1, False, False),
        ("meta-llama/Llama-3.2-1B-Instruct", 1, 2, False, False),
        ("deepseek-ai/DeepSeek-V2-Lite", 1, 2, False, False),
        ("deepseek-ai/DeepSeek-V2-Lite", 2, 1, True, False),
        ("unsloth/gpt-oss-20b-BF16", 1, 2, False, False),
        ("Qwen/Qwen3-30B-A3B", 2, 1, True, False),
        ("Qwen/Qwen3-30B-A3B", 2, 2, True, False),
        # One hybrid (linear-attention) representative: the mechanism is shared,
        # so this covers the class rather than certifying a family.
        ("Qwen/Qwen3.5-0.8B", 1, 2, False, False),
    ],
)
def test_layered_prefill_matches_full_depth(
    vllm_runner, model, tp, pp, ep, enforce_eager, num_gpus_available, monkeypatch
):
    """Layer groups must preserve generation across architectures and placements."""
    if num_gpus_available < tp * pp:
        pytest.skip(f"Requires {tp * pp} GPUs")
    _compare_layered_prefill(vllm_runner, model, tp, pp, ep, enforce_eager, monkeypatch)


@create_new_process_for_each_test()
def _compare_layered_prefill(
    vllm_runner, model, tp, pp, ep, enforce_eager, monkeypatch
):
    from tests.models.utils import check_logprobs_close

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
    # collective_rpc sends _layered_captured_groups to the workers.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    prompts = [
        "The capital of France is",
        "Explain why the sky is blue in one sentence.",
        "Write a Python function to add two numbers.",
    ]
    results = []
    for groups in (1, 2):
        with vllm_runner(
            model,
            tensor_parallel_size=tp,
            pipeline_parallel_size=pp,
            enable_expert_parallel=ep,
            distributed_executor_backend="mp",
            enforce_eager=True if groups == 1 else enforce_eager,
            compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32]},
            async_scheduling=False,
            num_layer_groups=groups,
            max_model_len=256,
            max_num_batched_tokens=32,
            max_num_seqs=4,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            gpu_memory_utilization=0.1 if model == "Qwen/Qwen3-0.6B" else 0.5,
            kv_cache_memory_bytes=256 * 1024**2,
        ) as runner:
            if groups > 1 and not enforce_eager:
                for captures in runner.collective_rpc(_layered_captured_groups):
                    assert set(captures["PIECEWISE"]) == {repr(x) for x in (None, 0, 1)}
                    assert set(captures["FULL"]) == {
                        repr(x) for x in (None, ("lower", 1), ("upper", 0))
                    }
            results.append(runner.generate_greedy_logprobs(prompts, 8, 5))
            # Reuse completed prefixes after the pipeline has drained.
            repeated = runner.generate_greedy_logprobs(prompts, 8, 5)
            check_logprobs_close(
                outputs_0_lst=results[-1],
                outputs_1_lst=repeated,
                name_0="cold",
                name_1="prefix cache hit",
                always_check_logprobs=True,
            )
    check_logprobs_close(
        outputs_0_lst=results[0],
        outputs_1_lst=results[1],
        name_0="full depth",
        name_1="layered prefill",
        always_check_logprobs=True,
    )


VLLM_MULTI_NODE = os.getenv("VLLM_MULTI_NODE", "0") == "1"


class ParallelSetup(NamedTuple):
    tp_size: int
    pp_size: int
    eager_mode: bool


class PPTestOptions(NamedTuple):
    multi_node_only: bool
    load_format: str | None = None


@dataclass(slots=True)
class PPTestSettings:
    parallel_setups: list[ParallelSetup]
    distributed_backends: list[str]
    runner: RunnerOption
    test_options: PPTestOptions

    @staticmethod
    def detailed(
        *,
        tp_base: int = 1,
        pp_base: int = 2,
        multi_node_only: bool = False,
        runner: RunnerOption = "auto",
        load_format: str | None = None,
    ):
        return PPTestSettings(
            parallel_setups=[
                ParallelSetup(tp_size=tp_base, pp_size=pp_base, eager_mode=False),
                ParallelSetup(tp_size=tp_base, pp_size=2 * pp_base, eager_mode=False),
                ParallelSetup(tp_size=tp_base, pp_size=2 * pp_base, eager_mode=True),
                ParallelSetup(tp_size=2 * tp_base, pp_size=pp_base, eager_mode=False),
                ParallelSetup(tp_size=2 * tp_base, pp_size=pp_base, eager_mode=True),
            ],
            distributed_backends=["mp", "ray"],
            runner=runner,
            test_options=PPTestOptions(
                multi_node_only=multi_node_only, load_format=load_format
            ),
        )

    @staticmethod
    def fast(
        *,
        tp_base: int = 1,
        pp_base: int = 2,
        runner: RunnerOption = "auto",
        multi_node_only: bool = False,
        load_format: str | None = None,
    ):
        return PPTestSettings(
            parallel_setups=[
                ParallelSetup(tp_size=tp_base, pp_size=pp_base, eager_mode=True),
            ],
            distributed_backends=["mp"],
            runner=runner,
            test_options=PPTestOptions(
                multi_node_only=multi_node_only, load_format=load_format
            ),
        )

    def iter_params(self, model_id: str):
        opts = self.test_options
        # Skip at collection: each case runs in a fresh process, which costs
        # seconds to start even when the case only skips.
        marks = pytest.mark.skipif(
            opts.multi_node_only and not VLLM_MULTI_NODE,
            reason="Not in multi-node setting",
        )

        for parallel_setup in self.parallel_setups:
            for backend in self.distributed_backends:
                yield pytest.param(
                    model_id, parallel_setup, backend, self.runner, opts, marks=marks
                )


# NOTE: You can adjust tp_base and/or pp_base locally to fit the model in GPU
# The values displayed here are only a rough indicator of the size of the model

TEXT_GENERATION_MODELS = {
    # [Decoder-only]
    "bigscience/bloomz-1b1": PPTestSettings.fast(),
    "zai-org/chatglm3-6b": PPTestSettings.fast(),
    "CohereLabs/c4ai-command-r-v01": PPTestSettings.fast(load_format="dummy"),
    "Deci/DeciLM-7B-instruct": PPTestSettings.fast(),
    "deepseek-ai/deepseek-llm-7b-chat": PPTestSettings.fast(),
    "deepseek-ai/DeepSeek-V2-Lite-Chat": PPTestSettings.fast(tp_base=2),
    "LGAI-EXAONE/EXAONE-3.0-7.8B-Instruct": PPTestSettings.fast(),
    "tiiuae/falcon-7b": PPTestSettings.fast(),
    "google/gemma-1.1-2b-it": PPTestSettings.fast(),
    "google/gemma-2-9b": PPTestSettings.fast(),
    "openai-community/gpt2": PPTestSettings.fast(),
    "EleutherAI/gpt-j-6b": PPTestSettings.fast(),
    "EleutherAI/pythia-1.4b": PPTestSettings.fast(),
    "ibm/PowerLM-3b": PPTestSettings.fast(),
    "ibm/PowerMoE-3b": PPTestSettings.fast(),
    "internlm/internlm2-chat-7b": PPTestSettings.fast(),
    "pfnet/plamo-3-nict-2b-base": PPTestSettings.fast(),
    "meta-llama/Llama-3.2-1B-Instruct": PPTestSettings.detailed(),
    # Tests TransformersForCausalLM
    "vllm/Ilama-3.2-1B": PPTestSettings.fast(),
    "openbmb/MiniCPM-2B-sft-bf16": PPTestSettings.fast(),
    "openbmb/MiniCPM3-4B": PPTestSettings.fast(),
    # Uses Llama
    # "mistralai/Mistral-7B-Instruct-v0.1": PPTestSettings.fast(),
    "mistralai/Mixtral-8x7B-Instruct-v0.1": PPTestSettings.fast(load_format="dummy"),
    "nvidia/Minitron-8B-Base": PPTestSettings.fast(),
    "allenai/OLMo-1B-hf": PPTestSettings.fast(),
    "allenai/OLMo-2-0425-1B": PPTestSettings.fast(),
    "allenai/OLMoE-1B-7B-0924-Instruct": PPTestSettings.fast(),
    "facebook/opt-iml-max-1.3b": PPTestSettings.fast(),
    "OrionStarAI/Orion-14B-Chat": PPTestSettings.fast(),
    "microsoft/phi-2": PPTestSettings.fast(),
    "microsoft/Phi-3-small-8k-instruct": PPTestSettings.fast(),
    "microsoft/Phi-3.5-MoE-instruct": PPTestSettings.detailed(
        multi_node_only=True, load_format="dummy"
    ),
    "Qwen/Qwen2.5-0.5B-Instruct": PPTestSettings.fast(),
    "Qwen/Qwen1.5-MoE-A2.7B-Chat": PPTestSettings.fast(),
    "stabilityai/stablelm-3b-4e1t": PPTestSettings.fast(),
    "bigcode/starcoder2-3b": PPTestSettings.fast(),
    "upstage/solar-pro-preview-instruct": PPTestSettings.fast(load_format="dummy"),
    # [Encoder-only]
    # TODO: Implement PP
    # "facebook/bart-base": PPTestSettings.fast(),
}

EMBEDDING_MODELS = {
    # [Text-only]
    "vllm/e5-mistral-7b-instruct": PPTestSettings.fast(runner="pooling"),
    "BAAI/bge-multilingual-gemma2": PPTestSettings.fast(runner="pooling"),
    "Qwen/Qwen2.5-Math-RM-72B": PPTestSettings.fast(
        load_format="dummy", runner="pooling"
    ),
}

MULTIMODAL_MODELS = {
    # [Decoder-only]
    "Salesforce/blip2-opt-6.7b": PPTestSettings.fast(),
    "zai-org/glm-4v-9b": PPTestSettings.fast(),
    "OpenGVLab/InternVL3-1B": PPTestSettings.fast(),
    "llava-hf/llava-1.5-7b-hf": PPTestSettings.fast(),
    "llava-hf/llava-v1.6-mistral-7b-hf": PPTestSettings.fast(),
    "llava-hf/LLaVA-NeXT-Video-7B-hf": PPTestSettings.fast(),
    "llava-hf/llava-onevision-qwen2-0.5b-ov-hf": PPTestSettings.fast(),
    "openbmb/MiniCPM-Llama3-V-2_5": PPTestSettings.fast(),
    "allenai/Molmo-7B-D-0924": PPTestSettings.fast(),
    "AIDC-AI/Ovis2-1B": PPTestSettings.fast(),
    "AIDC-AI/Ovis2.5-2B": PPTestSettings.fast(),
    "microsoft/Phi-3.5-vision-instruct": PPTestSettings.fast(),
    "mistralai/Pixtral-12B-2409": PPTestSettings.fast(load_format="dummy"),
    "Qwen/Qwen2-Audio-7B-Instruct": PPTestSettings.fast(),
    "Qwen/Qwen2-VL-2B-Instruct": PPTestSettings.fast(),
    "fixie-ai/ultravox-v0_5-llama-3_2-1b": PPTestSettings.fast(),
}

# NOTE: You can update this on your local machine to run specific tests
TEST_MODELS = [
    # [LANGUAGE GENERATION]
    "microsoft/Phi-3.5-MoE-instruct",
    "meta-llama/Llama-3.2-1B-Instruct",
    "vllm/Ilama-3.2-1B",
    "ibm/PowerLM-3b",
    "deepseek-ai/DeepSeek-V2-Lite-Chat",
    # [LANGUAGE EMBEDDING]
    "vllm/e5-mistral-7b-instruct",
    "BAAI/bge-multilingual-gemma2",
    # [MULTIMODAL GENERATION]
    "OpenGVLab/InternVL3-1B",
    "microsoft/Phi-3.5-vision-instruct",
    "fixie-ai/ultravox-v0_5-llama-3_2-1b",
]


def _compare_tp(
    model_id: str,
    parallel_setup: ParallelSetup,
    distributed_backend: str,
    runner: RunnerOption,
    test_options: PPTestOptions,
    num_gpus_available: int,
    *,
    method: Literal["generate", "encode"],
    is_multimodal: bool,
):
    (
        tp_size,
        pp_size,
        eager_mode,
    ) = parallel_setup

    multi_node_only, load_format = test_options

    model_info = HF_EXAMPLE_MODELS.find_hf_info(model_id)
    model_info.check_transformers_version(on_fail="skip")

    trust_remote_code = model_info.trust_remote_code
    tokenizer_mode = model_info.tokenizer_mode
    hf_overrides = model_info.hf_overrides
    hf_config = get_config(model_id, trust_remote_code)
    require_embed_inputs = model_info.require_embed_inputs
    max_num_seqs = model_info.max_num_seqs
    enable_prefix_caching = model_info.enable_prefix_caching

    dtype = "float16"
    if hf_config.model_type in _FLOAT16_NOT_SUPPORTED_MODELS:
        dtype = "bfloat16"

    if load_format == "dummy":
        # Avoid OOM
        text_overrides = {
            "num_hidden_layers": 4,
            "hidden_size": 512,
            "intermediate_size": 800,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
        }

        if is_multimodal:
            hf_overrides.update({"text_config": text_overrides})
        else:
            hf_overrides.update(text_overrides)
    else:
        model_info.check_available_online(on_fail="skip")

    if num_gpus_available < tp_size * pp_size:
        pytest.skip(f"Need at least {tp_size} x {pp_size} GPUs")
    if VLLM_MULTI_NODE and distributed_backend == "mp":
        pytest.skip(
            "Skipping multi-node pipeline parallel test for "
            "multiprocessing distributed backend"
        )
    if multi_node_only and not VLLM_MULTI_NODE:
        pytest.skip("Not in multi-node setting")

    common_args = [
        # use half precision for speed and memory savings in CI environment
        "--dtype",
        dtype,
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "8",
    ]
    if eager_mode:
        common_args.append("--enforce-eager")
    if runner != "auto":
        common_args.extend(["--runner", runner])
    if trust_remote_code:
        common_args.append("--trust-remote-code")
    if tokenizer_mode:
        common_args.extend(["--tokenizer-mode", tokenizer_mode])
    if load_format:
        common_args.extend(["--load-format", load_format])
    if hf_overrides:
        common_args.extend(["--hf-overrides", json.dumps(hf_overrides)])
    if not enable_prefix_caching:
        common_args.append("--no-enable-prefix-caching")
    if require_embed_inputs:
        common_args.extend(
            [
                "--skip-tokenizer-init",
                "--enable-prompt-embeds",
                "--enable-mm-embeds",
            ]
        )
    if max_num_seqs:
        common_args.extend(["--max-num-seqs", f"{max_num_seqs}"])

    pp_env = None
    tp_env = None

    pp_args = [
        *common_args,
        "--pipeline-parallel-size",
        str(pp_size),
        "--tensor-parallel-size",
        str(tp_size),
        "--distributed-executor-backend",
        distributed_backend,
    ]

    # compare without pipeline parallelism
    # NOTE: use mp backend for TP
    # PP tests might involve multiple nodes, and ray might
    #  schedule all workers in a node other than the head node,
    #  which can cause the test to fail.
    tp_args = [
        *common_args,
        "--tensor-parallel-size",
        str(tp_size),
        "--distributed-executor-backend",
        "mp",
    ]

    compare_two_settings(
        model_id,
        pp_args,
        tp_args,
        pp_env,
        tp_env,
        method=method,
    )


@pytest.mark.parametrize(
    ("model_id", "parallel_setup", "distributed_backend", "runner", "test_options"),
    [
        params
        for model_id, settings in TEXT_GENERATION_MODELS.items()
        for params in settings.iter_params(model_id)
        if model_id in TEST_MODELS
    ],
)
@create_new_process_for_each_test()
def test_tp_language_generation(
    model_id: str,
    parallel_setup: ParallelSetup,
    distributed_backend: str,
    runner: RunnerOption,
    test_options: PPTestOptions,
    num_gpus_available,
):
    _compare_tp(
        model_id,
        parallel_setup,
        distributed_backend,
        runner,
        test_options,
        num_gpus_available,
        method="generate",
        is_multimodal=False,
    )


@pytest.mark.parametrize(
    ("model_id", "parallel_setup", "distributed_backend", "runner", "test_options"),
    [
        params
        for model_id, settings in EMBEDDING_MODELS.items()
        for params in settings.iter_params(model_id)
        if model_id in TEST_MODELS
    ],
)
@create_new_process_for_each_test()
def test_tp_language_embedding(
    model_id: str,
    parallel_setup: ParallelSetup,
    distributed_backend: str,
    runner: RunnerOption,
    test_options: PPTestOptions,
    num_gpus_available,
):
    _compare_tp(
        model_id,
        parallel_setup,
        distributed_backend,
        runner,
        test_options,
        num_gpus_available,
        method="encode",
        is_multimodal=False,
    )


@pytest.mark.parametrize(
    ("model_id", "parallel_setup", "distributed_backend", "runner", "test_options"),
    [
        params
        for model_id, settings in MULTIMODAL_MODELS.items()
        for params in settings.iter_params(model_id)
        if model_id in TEST_MODELS
    ],
)
@create_new_process_for_each_test()
def test_tp_multimodal_generation(
    model_id: str,
    parallel_setup: ParallelSetup,
    distributed_backend: str,
    runner: RunnerOption,
    test_options: PPTestOptions,
    num_gpus_available,
):
    _compare_tp(
        model_id,
        parallel_setup,
        distributed_backend,
        runner,
        test_options,
        num_gpus_available,
        method="generate",
        is_multimodal=True,
    )


@create_new_process_for_each_test()
def test_pp_mixed_precision_kv_cache():
    """A mixed first PP stage must not send zeroing work to an unprepared stage."""
    common_args = [
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "fp8",
        "--kv-cache-dtype-skip-layers",
        "0",
        "--load-format",
        "safetensors",
        "--max-model-len",
        "512",
        "--max-num-seqs",
        "8",
        "--kv-cache-memory-bytes",
        "64M",
        "--enforce-eager",
        "--distributed-executor-backend",
        "mp",
    ]
    compare_two_settings(
        "Qwen/Qwen3-0.6B",
        [*common_args, "--pipeline-parallel-size", "2"],
        common_args,
        method="generate_close",
    )


@create_new_process_for_each_test()
def test_pp_granite4_vision_deepstack(num_gpus_available):
    """A later PP stage must receive the deepstack features of its layers."""
    if num_gpus_available < 2:
        pytest.skip("Need at least 2 GPUs")
    # With 4 layers, deepstack layers 0 and 3 land on different PP stages.
    text_config = {
        "num_hidden_layers": 4,
        "hidden_size": 512,
        "intermediate_size": 800,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
    }
    common_args = [
        "--dtype",
        "bfloat16",
        "--load-format",
        "dummy",
        "--hf-overrides",
        json.dumps({"text_config": text_config}),
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        "4",
        "--enforce-eager",
        "--distributed-executor-backend",
        "mp",
    ]
    compare_two_settings(
        "ibm-granite/granite-vision-4.1-4b",
        [*common_args, "--pipeline-parallel-size", "2"],
        common_args,
        method="generate_with_image",
    )


@multi_gpu_only(num_gpus=2)
@pytest.mark.parametrize(
    ("model_id", "model_kwargs"),
    [
        pytest.param("tiiuae/Falcon-H1-Tiny-90M-Instruct", {}, id="falcon_h1"),
        pytest.param("Qwen/Qwen3.5-0.8B", {}, id="qwen3_5"),
        pytest.param("google/gemma-3-1b-it", {}, id="gemma3"),
        pytest.param(
            "ibm-granite/granite-4.0-h-350m",
            {"hf_overrides": {"head_dtype": "float32"}},
            id="granite4_h",
        ),
        # Startup check only: dummy weights give near-uniform logits.
        pytest.param(
            "baidu/ERNIE-4.5-21B-A3B-PT",
            {
                "load_format": "dummy",
                "hf_overrides": {
                    "num_hidden_layers": 2,
                    "hidden_size": 512,
                    "intermediate_size": 1024,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 1,
                    "moe_num_experts": 4,
                    "moe_k": 2,
                    "moe_intermediate_size": 256,
                    "moe_num_shared_experts": 1,
                },
            },
            id="ernie45_moe",
        ),
    ],
)
@create_new_process_for_each_test()
def test_pp_tied_word_embeddings(
    vllm_runner, example_prompts, model_id: str, model_kwargs: dict
):
    """The last PP stage needs its own embedding to tie lm_head to it."""
    outputs = {}
    for pp_size in (1, 2):
        with vllm_runner(
            model_id,
            max_model_len=512,
            enable_chunked_prefill=True,
            enforce_eager=True,
            pipeline_parallel_size=pp_size,
            distributed_executor_backend="mp",
            **model_kwargs,
        ) as vllm_model:
            outputs[pp_size] = vllm_model.generate_greedy_logprobs(
                example_prompts, max_tokens=8, num_logprobs=5
            )

    check_logprobs_close(
        outputs_0_lst=outputs[1],
        outputs_1_lst=outputs[2],
        name_0="pp1",
        name_1="pp2",
    )
