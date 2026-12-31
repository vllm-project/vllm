# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
from typing import Any

import pytest

from tests.utils import RemoteOpenAIServer
from vllm.platforms import current_platform

if not current_platform.is_device_capability_family(100):
    pytest.skip(
        "This test only runs on Blackwell GPUs (SM10x).", allow_module_level=True
    )


@pytest.fixture(scope="module", autouse=True)
def set_test_environment():
    """Sets environment variables required for this test module."""
    # Make sure TRTLLM attention is available
    os.environ["VLLM_HAS_FLASHINFER_CUBIN"] = "1"
    # Set compilation threads to 16 to speed up startup
    os.environ["FLASHINFER_NVCC_THREADS"] = "16"


# Override the backbone layers to 4 for faster startup
HF_OVERRIDE_TEXT = {
    "num_layers": 4,
    "num_hidden_layers": 4,
}
HF_OVERRIDE_MM = {
    "text_config": {"num_layers": 4, "num_hidden_layers": 4},
}


def can_initialize(
    model: str,
    hf_overrides: dict[str, Any] | None = None,
    extra_args: list[str] | None = None,
):
    # Server arguments
    extra_args = extra_args if extra_args is not None else []
    server_args = [
        "--max-model-len",
        "2048",
        "--max-num-batched-tokens",
        "256",
        "--load-format",
        "dummy",
        "--limit-mm-per-prompt",
        json.dumps({"image": 0}),
        *extra_args,
    ]

    # Launch server and make a simple request
    with RemoteOpenAIServer(
        model,
        server_args,
        max_wait_seconds=1500,  # Due to FlashInfer compile
        override_hf_configs=hf_overrides,
    ) as server:
        client = server.get_client()
        # Make a simple request to verify the server works
        completion = client.completions.create(
            model=model,
            prompt=["Hello, World!"],
            temperature=0,
            max_tokens=2,
        )
        print(completion)
        assert completion.choices[0].text is not None


## Llama4 ##


@pytest.mark.skip(
    reason=(
        "RuntimeError: run_moe() Expected a value of type "
        "'Optional[List[Tensor]]' for argument '_9' but instead found type "
        "'list'."
    )
)
def test_llama4_fp8_tensor_moe_flashinfer_cutlass(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "nvidia/Llama-4-Scout-17B-16E-Instruct-FP8",
        hf_overrides=HF_OVERRIDE_MM,
        extra_args=["--moe-backend=flashinfer_cutlass", "--trust-remote-code"],
    )


def test_llama4_fp8_tensor_moe_flashinfer_trtllm(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "nvidia/Llama-4-Scout-17B-16E-Instruct-FP8",
        hf_overrides=HF_OVERRIDE_MM,
        extra_args=["--moe-backend=flashinfer_trtllm", "--trust-remote-code"],
    )


def test_llama4_nvfp4_moe_flashinfer_cutlass(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "nvidia/Llama-4-Scout-17B-16E-Instruct-FP4",
        hf_overrides=HF_OVERRIDE_MM,
        extra_args=["--moe-backend=flashinfer_cutlass", "--trust-remote-code"],
    )


def test_llama4_nvfp4_moe_flashinfer_trtllm(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "nvidia/Llama-4-Scout-17B-16E-Instruct-FP4",
        hf_overrides=HF_OVERRIDE_MM,
        extra_args=["--moe-backend=flashinfer_trtllm", "--trust-remote-code"],
    )


## DeepSeekV3 ##


def test_deepseek_fp8_block_moe_deep_gemm(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "deepseek-ai/DeepSeek-V3.1",
        hf_overrides=HF_OVERRIDE_TEXT,
        extra_args=["--moe-backend=deep_gemm"],
    )


def test_deepseek_fp8_block_moe_vllm_triton(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "deepseek-ai/DeepSeek-V3.1",
        hf_overrides=HF_OVERRIDE_TEXT,
        extra_args=["--moe-backend=triton"],
    )


@pytest.mark.skip(
    reason=(
        "Known issue: lack of kernel support. "
        "Expected failure: assert self.block_quant is None"
    )
)
def test_deepseek_fp8_block_moe_flashinfer_cutlass(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "deepseek-ai/DeepSeek-V3.1",
        hf_overrides=HF_OVERRIDE_TEXT,
        extra_args=["--moe-backend=flashinfer_cutlass"],
    )


def test_deepseek_fp8_block_moe_flashinfer_trtllm(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "deepseek-ai/DeepSeek-V3.1",
        hf_overrides=HF_OVERRIDE_TEXT,
        extra_args=["--moe-backend=flashinfer_trtllm"],
    )


def test_deepseek_nvfp4_moe_flashinfer_vllm(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "nvidia/DeepSeek-R1-0528-FP4-v2",
        hf_overrides=HF_OVERRIDE_TEXT,
        extra_args=["--moe-backend=cutlass"],
    )


def test_deepseek_nvfp4_moe_flashinfer_cutlass(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "nvidia/DeepSeek-R1-0528-FP4-v2",
        hf_overrides=HF_OVERRIDE_TEXT,
        extra_args=["--moe-backend=flashinfer_cutlass"],
    )


def test_deepseek_nvfp4_moe_flashinfer_trtllm(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "nvidia/DeepSeek-R1-0528-FP4-v2",
        hf_overrides=HF_OVERRIDE_TEXT,
        extra_args=["--moe-backend=flashinfer_trtllm"],
    )


## GPT-OSS ##


def test_gptoss_mxfp4bf16_moe_flashinfer(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "openai/gpt-oss-20b",
        hf_overrides=HF_OVERRIDE_TEXT,
        extra_args=["--moe-backend=flashinfer_trtllm"],
    )


def test_gptoss_mxfp4mxfp8_moe_flashinfer_cutlass(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "openai/gpt-oss-20b",
        hf_overrides=HF_OVERRIDE_TEXT,
        extra_args=[
            "--moe-backend",
            "flashinfer_cutlass",
            "--quantization-config.moe.activation",
            "mxfp8",
        ],
    )


def test_gptoss_mxfp4mxfp8_moe_flashinfer_trtllm(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "openai/gpt-oss-20b",
        hf_overrides=HF_OVERRIDE_TEXT,
        extra_args=[
            "--quantization-config.moe.activation",
            "mxfp8",
        ],
    )


def test_gptoss_eager(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "openai/gpt-oss-20b",
        hf_overrides=HF_OVERRIDE_TEXT,
        extra_args=["--enforce-eager"],
    )


## Qwen3 Next ##


@pytest.mark.skip(
    reason=(
        "FLASHINFER TRTLLM MoE has a bug with all negative router logits "
        "for models with RENORMALIZE. This will be re-enabled once the "
        "issue is fixed in flashinfer."
    )
)
def test_qwen3_next_bf16_moe_flashinfer_trtllm(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "Qwen/Qwen3-Next-80B-A3B-Instruct",
        hf_overrides=HF_OVERRIDE_TEXT,
        extra_args=["--moe-backend=flashinfer_trtllm"],
    )


## NemoTron ##


def test_nemotron_fp8_moe_flashinfer_throughput(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8",
        hf_overrides=HF_OVERRIDE_TEXT,
        extra_args=["--moe-backend=flashinfer_cutlass"],
    )


@pytest.mark.skip(
    reason=(
        "FP8 MoE backend FLASHINFER_TRTLLM does not support the "
        "deployment configuration since kernel does not support "
        "no act_and_mul MLP layer."
    )
)
def test_nemotron_fp8_moe_flashinfer_latency(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8",
        hf_overrides=HF_OVERRIDE_TEXT,
        extra_args=["--moe-backend=flashinfer_trtllm"],
    )


@pytest.mark.skip(
    reason=(
        "FP8 MoE backend TRITON does not support the "
        "deployment configuration since kernel does not support "
        "no act_and_mul MLP layer."
    )
)
def test_nemotron_fp8_moe_vllm_triton(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8",
        hf_overrides=HF_OVERRIDE_TEXT,
        extra_args=["--moe-backend=triton"],
    )


def test_nemotron_fp4_moe_flashinfer_cutlass(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
        hf_overrides=HF_OVERRIDE_TEXT,
        extra_args=["--moe-backend=flashinfer_cutlass"],
    )


def test_nemotron_fp4_moe_flashinfer_trtllm(monkeypatch: pytest.MonkeyPatch):
    can_initialize(
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
        hf_overrides=HF_OVERRIDE_TEXT,
        extra_args=["--moe-backend=flashinfer_trtllm"],
    )


def test_nemotron_nvfp4_per_token_moe_flashinfer_trtllm(
    monkeypatch: pytest.MonkeyPatch,
):
    can_initialize(
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
        hf_overrides=HF_OVERRIDE_TEXT,
        extra_args=[
            "--moe-backend=flashinfer_trtllm",
            "--quantization-config.moe.activation=nvfp4_per_token",
        ],
    )


def test_modelopt_nvfp4_dummy_scales(tmp_path, monkeypatch, vllm_runner):
    """Dummy NVFP4 MoE weights load with valid scales and produce finite logits."""
    import math

    import torch
    from transformers import Qwen3MoeConfig

    from vllm import SamplingParams
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptNvFp4FusedMoE,
    )

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    config = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=512,
        intermediate_size=512,
        moe_intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=8,
        num_key_value_heads=8,
        head_dim=64,
        num_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=64,
    )
    config.architectures = ["Qwen3MoeForCausalLM"]
    config.quantization_config = {
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
        "group_size": 16,
        "kv_cache_quant_algo": None,
        "exclude_modules": ["lm_head", "model.layers.*.self_attn.*"],
    }
    config.save_pretrained(tmp_path)

    def check_scales(model):
        experts = [m for m in model.modules() if isinstance(m, RoutedExperts)]
        assert len(experts) == 1
        layer = experts[0]
        assert isinstance(layer.quant_method, ModelOptNvFp4FusedMoE)
        assert layer.moe_config.moe_backend == "flashinfer_trtllm"
        for name, param in layer.named_parameters():
            if "scale" in name:
                values = param.float()
                assert torch.isfinite(values).all(), name
                assert (values > 0).all(), name

    with vllm_runner(
        str(tmp_path),
        dtype="bfloat16",
        load_format="dummy",
        moe_backend="flashinfer_trtllm",
        skip_tokenizer_init=True,
        enforce_eager=True,
        enable_flashinfer_autotune=False,
        max_model_len=32,
        max_num_seqs=1,
        max_num_batched_tokens=32,
        kv_cache_memory_bytes=16 << 20,
    ) as llm:
        llm.apply_model(check_scales)
        outputs = llm.get_llm().generate(
            [{"prompt_token_ids": [1, 2, 3]}],
            SamplingParams(temperature=0, max_tokens=2, ignore_eos=True, logprobs=1),
        )
        completion = outputs[0].outputs[0]
        assert len(completion.token_ids) == 2
        assert len(completion.logprobs) == 2
        assert all(
            math.isfinite(value.logprob)
            for step in completion.logprobs
            for value in step.values()
        )


@pytest.mark.parametrize("nvfp4", [False, True])
def test_muse_megamoe_dummy_loading(tmp_path, monkeypatch, vllm_runner, nvfp4):
    """Dummy-loaded Muse experts generate finite outputs in both weight formats."""
    import math

    from vllm import SamplingParams
    from vllm.model_executor.models import ModelRegistry

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    ModelRegistry.register_model(
        "MuseSparkForCausalLM",
        "vllm.models.muse_spark.nvidia.model:MuseSparkForCausalLM",
    )
    config = dict(
        architectures=["MuseSparkForCausalLM"],
        model_type="muse_spark_text",
        vocab_size=128,
        hidden_size=512,
        intermediate_size=512,
        moe_hidden_size=512,
        moe_intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=8,
        num_key_value_heads=8,
        head_dim=64,
        num_local_experts=8,
        num_experts_per_tok=2,
        num_shared_experts=0,
        max_position_embeddings=64,
        hidden_act="silu",
        attention_bias=False,
        layer_types=["full_attention"],
        mlp_layer_types=["sparse"],
        layer_rope_theta=[10000.0],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        residual_gate_temperature=0.3,
        final_logit_softcapping=None,
        output_multiplier=0.5,
        routed_scaling_factor=1.0,
        qk_scale_factor=1.0,
        tie_word_embeddings=False,
        torch_dtype="bfloat16",
    )
    if nvfp4:
        config["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "group_size": 16,
            "kv_cache_quant_algo": None,
            "exclude_modules": ["lm_head", "model.layers.*.self_attn.*"],
        }
    (tmp_path / "config.json").write_text(json.dumps(config))

    with vllm_runner(
        str(tmp_path),
        dtype="bfloat16",
        load_format="dummy",
        moe_backend="deep_gemm_mega_moe",
        enable_expert_parallel=True,
        skip_tokenizer_init=True,
        enforce_eager=True,
        enable_flashinfer_autotune=False,
        kernel_config={"enable_jit_warmup": False, "enable_cutedsl_warmup": False},
        max_model_len=32,
        max_num_seqs=1,
        max_num_batched_tokens=32,
        kv_cache_memory_bytes=16 << 20,
    ) as llm:
        outputs = llm.get_llm().generate(
            [{"prompt_token_ids": [1, 2, 3]}],
            SamplingParams(temperature=0, max_tokens=2, ignore_eos=True, logprobs=1),
        )
        completion = outputs[0].outputs[0]
        assert len(completion.token_ids) == 2
        assert all(
            math.isfinite(value.logprob)
            for step in completion.logprobs
            for value in step.values()
        )


def _make_sm100_moe_config(moe_backend: str, hidden_dim: int = 512):
    import torch

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )

    return FusedMoEConfig(
        num_experts=8,
        experts_per_token=2,
        hidden_dim=hidden_dim,
        intermediate_size=hidden_dim,
        num_local_experts=8,
        num_logical_experts=8,
        activation=MoEActivation.SILU,
        device=torch.device("cuda:0"),
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
        moe_backend=moe_backend,
    )


@pytest.mark.parametrize(
    ("quant", "moe_backend", "expected_supported"),
    [
        ("nvfp4", "cutlass", True),
        ("nvfp4", "flashinfer_trtllm", True),
        ("nvfp4", "flashinfer_cutlass", True),
        ("nvfp4", "flashinfer_cutedsl", True),
        ("nvfp4", "marlin", False),
        ("mxfp4", "auto", True),
        ("mxfp4", "marlin", True),
        ("mxfp4", "flashinfer_trtllm", False),
    ],
)
def test_moe_supports_pre_processed_weights_by_backend(
    quant: str, moe_backend: str, expected_supported: bool
):
    """NVFP4/MXFP4 MoE methods report pre-processed support per backend."""
    import torch

    from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptNvFp4Config,
        ModelOptNvFp4FusedMoE,
    )
    from vllm.model_executor.layers.quantization.mxfp4 import (
        Mxfp4MoEMethod,
        PackedMxfp4MoEMethod,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )
    from vllm.preload.protocol import (
        UnsupportedQuantForIPCError,
        check_ipc_quant_support,
    )

    def assert_support(method, expected: bool) -> None:
        assert method.supports_pre_processed_weights is expected
        layer = torch.nn.Module()
        layer.quant_method = method
        if expected:
            check_ipc_quant_support(layer)
        else:
            with pytest.raises(UnsupportedQuantForIPCError):
                check_ipc_quant_support(layer)

    vllm_cfg = VllmConfig(kernel_config=KernelConfig(moe_backend=moe_backend))
    moe_cfg = _make_sm100_moe_config(moe_backend, hidden_dim=256)
    with set_current_vllm_config(vllm_cfg):
        if quant == "nvfp4":
            quant_cfg = ModelOptNvFp4Config(
                is_checkpoint_nvfp4_serialized=True,
                kv_cache_quant_algo=None,
                exclude_modules=[],
            )
            assert_support(
                ModelOptNvFp4FusedMoE(quant_cfg, moe_cfg), expected_supported
            )
        else:
            assert_support(
                Mxfp4MoEMethod(moe_cfg, activation_key=kMxfp8Dynamic),
                expected_supported,
            )
            assert_support(
                PackedMxfp4MoEMethod(moe_cfg, activation_key=kMxfp8Dynamic), False
            )


@pytest.mark.parametrize(
    ("quant", "moe_backend"),
    [
        ("nvfp4", "flashinfer_trtllm"),
        ("nvfp4", "flashinfer_cutlass"),
        ("nvfp4", "flashinfer_cutedsl"),
        ("mxfp4", "marlin"),
    ],
)
def test_moe_reprocess_from_pre_processed_weights(quant: str, moe_backend: str):
    """Rebuilding MoE state under weights_already_processed() preserves scales
    and outputs even when routed-expert views hold stale data during rebuild."""
    import torch

    from tests.single_rank_group import SingleRankGroup, override_parallel_groups
    from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.fused_moe.expert_map_manager import (
        ExpertMapManager,
    )
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
    from vllm.model_executor.model_loader.weight_utils import (
        initialize_single_dummy_weight,
    )
    from vllm.model_executor.utils import weights_already_processed
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.device("cuda:0"))

    vllm_cfg = VllmConfig(
        kernel_config=KernelConfig(
            moe_backend=moe_backend, enable_flashinfer_autotune=False
        )
    )
    moe_cfg = _make_sm100_moe_config(moe_backend, hidden_dim=512)
    quant_cfg = (
        ModelOptNvFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            kv_cache_quant_algo=None,
            exclude_modules=[],
        )
        if quant == "nvfp4"
        else Mxfp4Config()
    )
    expert_map_manager = ExpertMapManager(
        max_num_batched_tokens=moe_cfg.max_num_tokens,
        top_k=moe_cfg.experts_per_token,
        global_num_experts=moe_cfg.num_experts,
        num_redundant_experts=0,
        num_expert_group=None,
        moe_parallel_config=moe_cfg.moe_parallel_config,
        placement_strategy="linear",
        enable_eplb=False,
    )

    def snapshot(layer: RoutedExperts) -> dict[str, torch.Tensor]:
        tensors = {n: p.clone() for n, p in layer.named_parameters()}
        tensors.update({n: b.clone() for n, b in layer.named_buffers()})
        for name in ("_a1_gscale", "_a2_gscale"):
            if hasattr(layer, name):
                tensors[name] = getattr(layer, name).clone()
        return tensors

    with (
        override_parallel_groups(SingleRankGroup()),
        set_current_vllm_config(vllm_cfg),
        torch.device("cuda:0"),
    ):
        layer = RoutedExperts(
            "model.layers.0.mlp.experts",
            torch.bfloat16,
            moe_cfg,
            quant_cfg,
            expert_map_manager,
        )
        with torch.no_grad():
            for name, param in layer.named_parameters():
                initialize_single_dummy_weight(param, name=name)
            layer.quant_method.process_weights_after_loading(layer)

        assert layer.quant_method.supports_pre_processed_weights is True
        before = snapshot(layer)

        gen = torch.Generator(device="cuda:0").manual_seed(0)
        x = torch.randn((4, 512), dtype=torch.bfloat16, device="cuda:0", generator=gen)
        router_logits = torch.randn(
            (4, 8), dtype=torch.bfloat16, device="cuda:0", generator=gen
        )
        probs = torch.softmax(router_logits.float(), dim=-1)
        topk_weights, topk_ids = torch.topk(probs, k=2, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        topk_ids = topk_ids.to(torch.int32)

        def run_layer() -> torch.Tensor:
            with set_forward_context(None, vllm_cfg), torch.no_grad():
                if layer.quant_method.is_monolithic:
                    return layer.forward_monolithic(x, router_logits)
                return layer.forward_modular(x, topk_weights, topk_ids)

        expected_out = run_layer()
        assert torch.isfinite(expected_out).all()
        assert expected_out.abs().sum() > 0

        # Poison expert views before rebuild, then restore them in place
        # (matches elastic EP scale-up where EPLB populates views after rebuild).
        views = list(layer.get_expert_weights())
        real = [v.clone() for v in views]
        with torch.no_grad():
            for view in views:
                if view.element_size() == 1:
                    raw = view.view(torch.uint8)
                    raw.copy_(raw ^ 0x11)
                else:
                    view.mul_(2)
            with weights_already_processed():
                layer.quant_method.process_weights_after_loading(layer)
            for view, value in zip(views, real):
                view.copy_(value)

        after = snapshot(layer)
        changed = [n for n in before if not torch.equal(after[n], before[n])]
        assert changed == [], f"Unexpectedly modified tensors: {changed}"
        actual_out = run_layer()
        assert torch.isfinite(actual_out).all()
        torch.testing.assert_close(actual_out, expected_out, rtol=1e-2, atol=1e-2)
