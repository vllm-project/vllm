# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# flake8: noqa
"""Tests Model Optimizer nvfp4 models against ground truth generation
Note: these tests will only pass on B200
"""

import os
from typing import List
from unittest.mock import Mock

import pytest
from transformers import AutoTokenizer

from tests.quantization.utils import is_quant_method_supported
from vllm import LLM, SamplingParams
from vllm.model_executor.kernels.linear import (
    HummingHadamardNvFp4LinearKernel,
    NvFp4LinearLayerConfig,
)

from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsW4A4Fp4,
)
from vllm.model_executor.layers.quantization.compressed_tensors.transform.linear import (  # noqa: E501
    CompressedTensorsLinearTransformMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.transform.schemes import (  # noqa: E501
    linear_humming_nvfp4,
)
from vllm.model_executor.layers.quantization.compressed_tensors.transform.schemes.linear_humming_nvfp4 import (  # noqa: E501
    HummingNvFP4HadamardLinearMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic
from vllm.platforms import current_platform

os.environ["TOKENIZERS_PARALLELISM"] = "true"

MAX_MODEL_LEN = 1024

MODELS = ["nvidia/Llama-3.3-70B-Instruct-FP4"]

EXPECTED_STRS_MAP = {
    "nvidia/Llama-3.3-70B-Instruct-FP4": [
        "vLLM (Vectorized Large Language Model) is indeed a high-throughput and memory-efficient inference",
        "Here are the major milestones in the development of artificial intelligence (AI) from 1950 to ",
        "Artificial intelligence (AI) and human intelligence (HI) are two distinct forms of intelligence that process",
        "A neural network is a type of machine learning model inspired by the structure and function of the human brain",
        "In the heart of a cutting-edge robotics lab, a team of engineers had been working tirelessly to push",
        "The COVID-19 pandemic has had a profound impact on global economic structures and future business models, leading",
        "The Mona Lisa, painted by Leonardo da Vinci in the early 16th century, is one of",
        "Here are the translations:\n\n* Japanese: (Sasuga no tori ga miwa o ts",
    ]
}


# This test compares against golden strings for exact match since
# there is no baseline implementation to compare against
# and is unstable w.r.t specifics of the fp4 implementation or
# the hardware being run on.
# Disabled to prevent it from breaking the build
@pytest.mark.skip(
    reason="Prevent unstable test based on golden strings from breaking the build "
    " and test input model being too large and hanging the system."
)
@pytest.mark.skipif(
    not is_quant_method_supported("modelopt_fp4"),
    reason="modelopt_fp4 is not supported on this GPU type.",
)
@pytest.mark.parametrize("model_name", MODELS)
def test_models(example_prompts, model_name) -> None:
    llm = LLM(
        model=model_name,
        max_model_len=MAX_MODEL_LEN,
        enforce_eager=True,
        quantization="modelopt_fp4",
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    formatted_prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in example_prompts
    ]
    params = SamplingParams(max_tokens=20, temperature=0)
    generations: List[str] = []
    # Note: these need to be run 1 at a time due to numerical precision,
    # since the expected strs were generated this way.
    for prompt in formatted_prompts:
        outputs = llm.generate(prompt, params)
        generations.append(outputs[0].outputs[0].text)
    del llm

    print(model_name, generations)
    expected_strs = EXPECTED_STRS_MAP[model_name]
    for i in range(len(example_prompts)):
        generated_str = generations[i]
        expected_str = expected_strs[i]
        assert expected_str == generated_str, (
            f"Test{i}:\nExpected: {expected_str!r}\nvLLM: {generated_str!r}"
        )


EAGER = [True, False]

SM_100_NVFP4_BACKENDS = [
    "flashinfer_cutedsl",
    "flashinfer_cudnn",
    "flashinfer_trtllm",
    "flashinfer_cutlass",
    "torch",
    "cutlass",
]

SM_10X_ONLY_NVFP4_BACKENDS = ["flashinfer_cutedsl", "flashinfer_trtllm", "torch"]


@pytest.mark.parametrize("model", ["nvidia/Llama-3.1-8B-Instruct-NVFP4"])
@pytest.mark.parametrize("eager", EAGER)
@pytest.mark.parametrize(
    "backend",
    [
        "emulation",
        "flashinfer_cutedsl",
        "flashinfer_cudnn",
        "flashinfer_trtllm",  # the small seq_len ensures trtllm_8x4_layout backend is used
        "flashinfer_cutlass",
        "torch",
        "cutlass",
    ],
)
def test_nvfp4(vllm_runner, model, eager, backend):
    if backend in SM_10X_ONLY_NVFP4_BACKENDS and not (
        current_platform.is_device_capability_family(100)
    ):
        pytest.skip(f"The {backend} backend is only supported on SM10x")

    if (
        not current_platform.has_device_capability(100)
        and backend in SM_100_NVFP4_BACKENDS
    ):
        pytest.skip(
            f"The backend {backend} is not supported with current_platform.has_device_capability(100) == False"
        )

    with vllm_runner(model, enforce_eager=eager, linear_backend=backend) as llm:
        output = llm.generate_greedy(["1 2 3 4 5"], max_tokens=2)
    assert output[0][1] == "1 2 3 4 5 6"


@pytest.mark.skipif(
    not is_quant_method_supported("modelopt_fp4"),
    reason="modelopt_fp4 is not supported on this GPU type.",
)
def test_nvfp4_confidential_compute(vllm_runner, monkeypatch):
    """NVFP4 weight processing calls `.cuda()`, which CC mode patches."""
    monkeypatch.setenv("VLLM_CONFIDENTIAL_COMPUTE", "1")
    with vllm_runner("nvidia/Llama-3.1-8B-Instruct-NVFP4", enforce_eager=True) as llm:
        output = llm.generate_greedy(["1 2 3 4 5"], max_tokens=2)
    assert output[0][1] == "1 2 3 4 5 6"


@pytest.mark.parametrize(
    "model",
    [
        "nvidia/Qwen3-30B-A3B-NVFP4",
        "RedHatAI/Qwen3-30B-A3B-NVFP4",
    ],
)
@pytest.mark.parametrize("backend", ["emulation"])
@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="NVFP4 MOE emulation is only useful on AMD Instinct MI3xx",
)
def test_nvfp4_moe(vllm_runner, model, backend):
    with vllm_runner(
        model,
        moe_backend=backend,
        linear_backend=backend,
        load_format="dummy",
        hf_overrides={"num_hidden_layers": 2},
        kernel_config={"enable_jit_warmup": True},
    ) as llm:
        _ = llm.generate_greedy(["1 2 3 4 5"], max_tokens=2)


@pytest.mark.skipif(
    not current_platform.has_device_capability(100),
    reason="FP4 activations with a Hadamard input transform need SM100+.",
)
def test_quip_nvfp4_runs_checkpoint_activation_through_humming(
    vllm_runner, monkeypatch
):
    """A checkpoint declaring FP4 activations keeps them, compiled, end to end.

    The Hadamard must also see the raw activation: a fused producer that hands
    this layer a pre-quantized input would fail in torch.compile.
    """

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    def check_model(model):
        down_proj = model.model.layers[0].mlp.down_proj
        assert isinstance(down_proj.scheme.kernel, HummingHadamardNvFp4LinearKernel)
        assert down_proj.requires_unquantized_input
        humming = down_proj.scheme.kernel.humming
        assert humming.hadamard_block_size == 16
        assert humming.layer_config.input_quant_mode.should_quantize

    with vllm_runner("nm-testing/Llama-3.2-1B-Instruct-quipv16-nvfp4") as llm:
        llm.apply_model(check_model)
        perplexity = llm.generate_prompt_perplexity(
            ["Flat is better than nested.\nSparse is better than dense."]
        )[0]
    assert perplexity <= 150.0


def _transform_tuple(head_dim=16, scheme_type="hadamard"):
    return Mock(scheme=Mock(head_dim=head_dim, type=scheme_type))


@pytest.mark.parametrize(
    "use_a16,input_tfm,output_tfms,linear_backend,expect_humming",
    [
        (False, _transform_tuple(), {}, "auto", True),
        (False, _transform_tuple(128), {}, "humming", True),
        (True, _transform_tuple(), {}, "auto", False),
        (False, _transform_tuple(scheme_type="random-matrix"), {}, "auto", False),
        (False, _transform_tuple(head_dim=8), {}, "auto", False),
        (False, _transform_tuple(), {0: _transform_tuple()}, "auto", False),
        (False, _transform_tuple(), {}, "flashinfer_cutedsl", False),
    ],
    ids=["auto", "humming", "a16", "dense", "small", "output", "other_backend"],
)
def test_hadamard_fp4_routing(
    monkeypatch, use_a16, input_tfm, output_tfms, linear_backend, expect_humming
):
    """Only the transforms Humming computes natively may skip the checkpoint matrix."""
    monkeypatch.setattr(
        HummingHadamardNvFp4LinearKernel,
        "is_supported",
        classmethod(lambda cls, compute_capability=None: (True, None)),
    )
    monkeypatch.setattr(
        linear_humming_nvfp4,
        "_get_linear_backend",
        lambda quantization: linear_backend,
    )
    config = NvFp4LinearLayerConfig(
        activation_quant_key=None if use_a16 else kNvfp4Dynamic
    )
    scheme = Mock(
        spec=CompressedTensorsW4A4Fp4, use_a16=use_a16, kernel=Mock(config=config)
    )
    method = CompressedTensorsLinearTransformMethod.from_schemes(
        Mock(), scheme, {0: input_tfm}, output_tfms
    )
    assert isinstance(method, HummingNvFP4HadamardLinearMethod) is expect_humming


def test_marlin_input_routing(vllm_runner, monkeypatch):
    """A trained expert must apply input routing weights exactly once."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    def check_routing(model):
        import torch

        from vllm.model_executor.layers.fused_moe import RoutedExperts
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
            MarlinExperts,
        )

        layers = [
            layer for layer in model.modules() if isinstance(layer, RoutedExperts)
        ]
        assert len(layers) == 48
        assert all(not parameter.is_meta for parameter in model.parameters())
        layer = layers[0]
        assert layer.apply_router_weight_on_input
        assert isinstance(layer.quant_method.moe_kernel.fused_experts, MarlinExperts)
        errors = []
        for tokens in (1, 17):
            x = (
                (
                    torch.randn(
                        (tokens, layer.hidden_size),
                        generator=torch.Generator(device="cpu").manual_seed(20261209),
                        device="cpu",
                        dtype=torch.float32,
                    )
                    * 0.3
                )
                .to(torch.bfloat16)
                .to(layer.w13_weight.device)
            )
            ids = (
                torch.arange(tokens, device=x.device) % layer.local_num_experts
            ).int()
            ids = ids.view(-1, 1)
            weights = torch.full((tokens, 1), 0.5, device=x.device, dtype=torch.float32)
            actual = layer.forward_modular(x.clone(), weights, ids).clone()
            expected = layer.forward_modular(
                x * 0.5, torch.ones_like(weights), ids
            ).clone()
            assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
            norm = expected.float().norm()
            assert norm > 0
            errors.append(float((actual.float() - expected.float()).norm() / norm))
        return errors

    with vllm_runner(
        "RedHatAI/Llama-4-Scout-17B-16E-Instruct-NVFP4",
        revision="cab2ae98491335d52625f92fc6c72649292f5c9d",
        dtype="bfloat16",
        load_format="safetensors",
        tensor_parallel_size=1,
        enforce_eager=True,
        max_model_len=128,
        max_num_seqs=1,
        max_num_batched_tokens=128,
        kv_cache_memory_bytes=256 << 20,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        limit_mm_per_prompt={"image": 0},
        seed=20261207,
        kernel_config={"moe_backend": "marlin", "linear_backend": "marlin"},
    ) as llm:
        errors = llm.apply_model(check_routing)
        assert len(errors) == 1
        assert all(error <= 0.001 for error in errors[0]), errors
