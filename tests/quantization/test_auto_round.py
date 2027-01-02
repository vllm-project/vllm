# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test model set-up and inference for quantized HF models supported
on the AutoRound.

Validating the configuration and printing results for manual checking.

Run `pytest tests/quantization/test_auto_round.py`.
"""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.config.model import HfOverrides
from vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    MoEActivation,
    RoutedExperts,
    RoutingMethodType,
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQConfig
from vllm.model_executor.layers.quantization.inc import INCConfig
from vllm.model_executor.layers.quantization.inc.config_parser import INCLayerConfig
from vllm.model_executor.layers.quantization.inc.inc_linear import INCLinearMethod
from vllm.model_executor.layers.quantization.inc.schemes import (
    INCFp8Scheme,
    INCMxfp4Scheme,
    INCMxfp8Scheme,
    INCWna16Scheme,
    inc_wna16_moe,
    resolve_scheme,
)
from vllm.model_executor.layers.quantization.inc.schemes.inc_fp8_linear import (
    INCFp8LinearScheme,
)
from vllm.model_executor.layers.quantization.inc.schemes.inc_mxfp8_linear import (
    INCMxfp8LinearScheme,
)
from vllm.model_executor.layers.quantization.inc.schemes.inc_scheme import (
    INCLinearScheme,
)
from vllm.model_executor.layers.quantization.inc.schemes.inc_w4a8_linear import (
    INCXPUW4A8LinearMethod,
)
from vllm.model_executor.layers.quantization.inc.schemes.inc_wna16_linear import (
    INCARKLinearMethod,
    INCWNA16LinearScheme,
    INCXPULinearMethod,
)
from vllm.model_executor.layers.quantization.online.requantization import (
    skip_checkpoint_backend_selection,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.utils import WeightsMapper
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming, has_quark

MODELS = [
    pytest.param(
        "OPEA/Qwen2.5-0.5B-Instruct-int4-sym-inc",
        id="auto_round:auto_gptq",
    ),
    pytest.param(
        "Intel/Qwen2-0.5B-Instruct-int4-sym-AutoRound",
        marks=pytest.mark.skipif(
            not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
            reason="AWQ AutoRound model only supports CUDA/ROCm/XPU backend for now.",
        ),
        id="auto_round:auto_awq",
    ),
    pytest.param(
        "Intel/Qwen3-8B-w2g64-for-ut",
        marks=pytest.mark.skipif(
            not (current_platform.is_xpu()),
            reason="INC int2 on XPU requires the ARK backend.",
        ),
        id="auto_round:auto_gptq_int2_tp2",
    ),
    pytest.param(
        "vllm/Qwen3-8B-MXFP8-AR",
        marks=pytest.mark.skipif(
            not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
            reason="MXFP8 AutoRound model only supports CUDA/ROCm/XPU backend for now.",
        ),
        id="auto_round:llm_compressor_mxfp8",
    ),
    pytest.param(
        "vllm/Qwen3-8B-fp-w8g128x128-for-ut",
        marks=pytest.mark.skipif(
            not (current_platform.is_cuda_alike()),
            reason="Block-wise AutoRound model only supports CUDA/ROCm for now.",
        ),
        id="auto_round:block_wise_fp8_on_cuda",
    ),
]

QWEN3_AUTOROUND_MODELS = [
    pytest.param(
        "INCModel/Qwen3-1.7B-AutoRound-MXFP4-W4A4",
        marks=pytest.mark.skipif(
            not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
            reason="Qwen3-1.7B MXFP4 AutoRound model requires CUDA/ROCm/XPU.",
        ),
        id="auto_round:mxfp4:qwen3-1p7b",
    ),
    pytest.param(
        "INCModel/Qwen3-30B-A3B-12L-W4A16-test",
        marks=pytest.mark.skipif(
            not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
            reason="Qwen3-30B-A3B W4A16 AutoRound model requires CUDA/ROCm/XPU.",
        ),
        id="auto_round:w4a16:qwen3-30b-a3b",
    ),
    pytest.param(
        "INCModel/Qwen3-30B-A3B-12L-MXFP4-test",
        marks=pytest.mark.skipif(
            not (current_platform.is_cuda() or current_platform.is_xpu()),
            reason="Qwen3-30B-A3B MXFP4 AutoRound model requires CUDA/XPU.",
        ),
        id="auto_round:mxfp4:qwen3-30b-a3b",
    ),
    pytest.param(
        "INCModel/Qwen3-30B-A3B-12L-MXFP8-test",
        marks=pytest.mark.skipif(
            not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
            reason="Qwen3-30B-A3B MXFP8 AutoRound model requires CUDA/ROCm/XPU.",
        ),
        id="auto_round:mxfp8:qwen3-30b-a3b",
    ),
]

MODEL_RUNNER_KWARGS: dict[str, dict[str, Any]] = {
    "INCModel/Qwen3-1.7B-AutoRound-MXFP4-W4A4": {"enforce_eager": True},
    "INCModel/Qwen3-30B-A3B-12L-MXFP4-test": {"enforce_eager": True},
    "INCModel/Qwen3-30B-A3B-12L-MXFP8-test": {"enforce_eager": True},
    "Intel/Qwen3-8B-w2g64-for-ut": {
        "block_size": 64,
        "gpu_memory_utilization": 0.8,
        "max_model_len": 512,
    },
    "vllm/Qwen3-8B-MXFP8-AR": {
        "block_size": 64,
        "gpu_memory_utilization": 0.8,
        "max_model_len": 512,
    },
    "vllm/Qwen3-8B-fp-w8g128x128-for-ut": {
        "gpu_memory_utilization": 0.8,
        "max_model_len": 512,
    },
}


@pytest.mark.skipif(
    not (
        current_platform.is_cpu()
        or current_platform.is_xpu()
        or current_platform.is_cuda_alike()
    ),
    reason="Only supports CPU/XPU/CUDA/ROCm backend.",
)
@pytest.mark.parametrize("model", MODELS + QWEN3_AUTOROUND_MODELS)
def test_auto_round_model(vllm_runner, model, monkeypatch):
    is_mxfp4_moe = model == "INCModel/Qwen3-30B-A3B-12L-MXFP4-test"
    check_xpu_mxfp4_moe = is_mxfp4_moe and current_platform.is_xpu()
    check_hopper_mxfp4_moe = (
        is_mxfp4_moe
        and current_platform.is_cuda()
        and current_platform.is_device_capability(90)
        and has_quark()
        and not has_humming()
    )
    if check_xpu_mxfp4_moe or check_hopper_mxfp4_moe:
        monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    if check_hopper_mxfp4_moe:
        monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "0")

    def check_mxfp4_activations(model):
        from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
        from vllm.model_executor.layers.quantization.inc.schemes.inc_mxfp4_moe import (
            INCMxfp4MoEMethod,
        )

        if check_xpu_mxfp4_moe:
            expected_backends = {Mxfp4MoeBackend.XPU}
        else:
            expected_backends = {
                Mxfp4MoeBackend.MARLIN,
                Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_BF16,
            }
        methods = [
            layer.quant_method
            for layer in model.modules()
            if isinstance(layer, RoutedExperts)
            and isinstance(layer.quant_method, INCMxfp4MoEMethod)
        ]
        assert methods
        for method in methods:
            assert method.mxfp4_backend in expected_backends
            config = method.moe_quant_config
            assert config is not None and config.weight_quant_dtype == "mxfp4"
            assert config.quant_dtype == expected_dtype

    with vllm_runner(model, **MODEL_RUNNER_KWARGS.get(model, {})) as llm:
        if check_xpu_mxfp4_moe or check_hopper_mxfp4_moe:
            expected_dtype = None
            if check_xpu_mxfp4_moe and not (
                torch.ops._xpu_C.is_xe2_arch() or torch.ops._xpu_C.is_xe3_arch()
            ):
                expected_dtype = "mxfp4"
            llm.apply_model(check_mxfp4_activations)
        output = llm.generate_greedy(["The capital of France is"], max_tokens=8)

    assert output
    print(output[0][1])


# ---------------------------------------------------------------------------
# Unit tests for INCConfig and related classes
# ---------------------------------------------------------------------------


class DummyLayer:
    pass


def make_routed_experts(
    layer_name: str = "model.layers.0.mlp.experts",
    *,
    num_experts: int = 4,
    num_redundant_experts: int = 0,
    ckpt_gate_proj_name: str = "gate_proj",
    ckpt_down_proj_name: str = "down_proj",
    ckpt_up_proj_name: str | None = "up_proj",
    activation: MoEActivation = MoEActivation.SILU,
) -> RoutedExperts:
    vllm_cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    moe_par = FusedMoEParallelConfig.make_no_parallel()
    total_experts = num_experts + num_redundant_experts
    moe_cfg = FusedMoEConfig(
        num_experts=total_experts,
        experts_per_token=2,
        hidden_dim=64,
        intermediate_size=128,
        num_local_experts=total_experts,
        num_logical_experts=num_experts,
        activation=activation,
        device="cpu",
        routing_method=RoutingMethodType.Default,
        moe_parallel_config=moe_par,
        in_dtype=torch.bfloat16,
        max_num_tokens=16,
    )
    expert_map_manager = ExpertMapManager(
        max_num_batched_tokens=16,
        top_k=2,
        global_num_experts=num_experts,
        num_redundant_experts=num_redundant_experts,
        num_expert_group=None,
        moe_parallel_config=moe_par,
        placement_strategy="linear",
        enable_eplb=False,
    )
    with set_current_vllm_config(vllm_cfg), skip_checkpoint_backend_selection():
        return RoutedExperts(
            layer_name=layer_name,
            params_dtype=torch.bfloat16,
            moe_config=moe_cfg,
            quant_config=None,
            expert_map_manager=expert_map_manager,
            ckpt_gate_proj_name=ckpt_gate_proj_name,
            ckpt_down_proj_name=ckpt_down_proj_name,
            ckpt_up_proj_name=ckpt_up_proj_name,
        )


def make_config(**overrides) -> INCConfig:
    kwargs: dict[str, Any] = {
        "weight_bits": 4,
        "group_size": 128,
        "sym": True,
        "packing_format": "auto_round:auto_gptq",
        "block_name_to_quantize": None,
        "extra_config": None,
        "data_type": "int",
        "backend": "auto",
    }
    kwargs.update(overrides)
    return INCConfig(**kwargs)


def make_layer_config(**overrides) -> INCLayerConfig:
    kwargs: dict[str, Any] = {
        "bits": 4,
        "group_size": 128,
        "sym": True,
        "packing_format": "auto_round:auto_gptq",
        "backend": "auto",
        "data_type": "int",
        "quantized": True,
    }
    kwargs.update(overrides)
    return INCLayerConfig(**kwargs)


def make_block_fp8_raw_config(**overrides) -> dict[str, object]:
    kwargs = {
        "bits": 8,
        "group_size": [128, 128],
        "sym": True,
        "packing_format": "auto_round:fp8",
        "quant_method": "auto-round",
        "data_type": "fp",
        "act_bits": 8,
        "act_data_type": "fp",
        "act_group_size": 128,
        "act_sym": True,
        "act_dynamic": True,
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "weight_block_size": [128, 128],
    }
    kwargs.update(overrides)
    return kwargs


def make_qwen3_autoround_config(kind: str) -> INCConfig:
    configs = {
        "qwen3_1p7b_mxfp4": {
            "quant_method": "auto-round",
            "bits": 4,
            "group_size": 32,
            "sym": True,
            "packing_format": "auto_round:llm_compressor",
            "data_type": "mx_fp",
            "extra_config": {
                "model.layers.0.self_attn.q_proj": {
                    "bits": 16,
                    "data_type": "float",
                },
            },
        },
        "qwen3_30b_a3b_w4a16": {
            "quant_method": "auto-round",
            "bits": 4,
            "group_size": 32,
            "sym": True,
            "packing_format": "auto_round:auto_gptq",
            "data_type": "int",
            "extra_config": {
                "model.layers.0.mlp.gate": {
                    "bits": 16,
                    "data_type": "float",
                },
            },
        },
        "qwen3_30b_a3b_mxfp4": {
            "quant_method": "auto-round",
            "bits": 4,
            "group_size": 32,
            "sym": True,
            "packing_format": "auto_round:llm_compressor",
            "data_type": "mx_fp",
            "act_bits": 4,
            "act_group_size": 32,
            "act_data_type": "mx_fp",
            "extra_config": {
                "model.layers.0.mlp.gate": {
                    "bits": 16,
                    "data_type": "float",
                },
                "model.layers.0.self_attn.q_proj": {
                    "bits": 16,
                    "data_type": "float",
                },
            },
        },
        "qwen3_30b_a3b_mxfp8": {
            "quant_method": "auto-round",
            "bits": 8,
            "group_size": 32,
            "sym": True,
            "packing_format": "auto_round:llm_compressor",
            "data_type": "mx_fp",
            "act_bits": 8,
            "act_group_size": 32,
            "act_data_type": "mx_fp",
            "extra_config": {
                "model.layers.0.mlp.gate": {
                    "bits": 16,
                    "data_type": "float",
                },
            },
        },
    }
    try:
        config = configs[kind]
    except KeyError as err:
        raise AssertionError(f"unknown qwen3 autoround config: {kind}") from err
    return INCConfig.from_config(config)


def test_inc_config_parser_exact_match() -> None:
    config = make_config(
        extra_config={
            "layers.0.self_attn.q_proj": {
                "bits": 8,
                "group_size": 64,
                "sym": False,
            }
        }
    )

    layer_config = config.config_parser.resolve(
        DummyLayer(), "layers.0.self_attn.q_proj"
    )

    assert layer_config.bits == 8
    assert layer_config.group_size == 64
    assert layer_config.sym is False
    assert layer_config.quantized is True


def test_inc_model_prefix_early_exit() -> None:
    """extra_config keys with model. prefix trigger early unquantized return."""
    config = make_config(
        extra_config={
            "model.layers.1.mlp.gate_proj": {
                "bits": 16,
            },
        }
    )
    layer = object.__new__(LinearBase)

    # get_quant_method checks model. prefix for unquantized early-exit
    result = config.get_quant_method(layer, "layers.1.mlp.gate_proj")
    assert isinstance(result, UnquantizedLinearMethod)


def test_inc_get_quant_method_unquantized_parallel_lm_head_returns_unquantized() -> (
    None
):
    """ParallelLMHead with bits >= 16 returns UnquantizedLinearMethod via the
    early-exit path (parallel_lm_head is explicitly handled alongside LinearBase).
    """
    config = make_config(extra_config={"lm_head": {"bits": 16}})
    layer = object.__new__(ParallelLMHead)

    method = config.get_quant_method(layer, "lm_head")

    assert isinstance(method, UnquantizedLinearMethod)


def test_inc_get_quant_method_unquantized_unknown_layer_returns_none() -> None:
    """Regression test: non-Linear/non-MoE layers with bits >= 16 must return
    None from the early-exit path instead of being misclassified as linear.
    """
    config = make_config(extra_config={"layer": {"bits": 16}})

    method = config.get_quant_method(DummyLayer(), "layer")

    assert method is None


@pytest.mark.parametrize(
    "layer_factory",
    [
        pytest.param(
            lambda: object.__new__(LinearBase),
            id="LinearBase",
        ),
        pytest.param(
            lambda: object.__new__(ParallelLMHead),
            id="ParallelLMHead",
        ),
    ],
)
def test_inc_get_quant_method_unquantized_layer_with_model_prefix(
    layer_factory,
) -> None:
    """`model.`-prefixed extra_config entries trigger early exit for both
    LinearBase and ParallelLMHead layers."""
    config = make_config(extra_config={"model.layer": {"bits": 16}})
    layer = layer_factory()

    method = config.get_quant_method(layer, "layer")

    assert isinstance(method, UnquantizedLinearMethod)


def test_inc_get_quant_method_unquantized_routed_experts_with_model_prefix(
    monkeypatch,
) -> None:
    """`model.`-prefixed extra_config entries trigger early exit for
    RoutedExperts layers, returning UnquantizedFusedMoEMethod."""

    class DummyUnquantizedFusedMoEMethod:
        def __init__(self, moe_config) -> None:
            self.moe_config = moe_config

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.inc.UnquantizedFusedMoEMethod",
        DummyUnquantizedFusedMoEMethod,
    )

    config = make_config(extra_config={"model.moe_layer": {"bits": 16}})
    layer = object.__new__(RoutedExperts)
    layer.moe_config = None

    method = config.get_quant_method(layer, "moe_layer")

    assert isinstance(method, DummyUnquantizedFusedMoEMethod)
    assert method.moe_config is None


def test_inc_get_quant_method_unknown_layer_with_model_prefix_returns_none() -> None:
    """`model.`-prefixed extra_config entries return None for unhandled
    layer types (non-Linear, non-MoE)."""
    config = make_config(extra_config={"model.unknown": {"bits": 16}})

    method = config.get_quant_method(DummyLayer(), "unknown")

    assert method is None


def _patch_safetensors_metadata(monkeypatch, metadata) -> None:
    def fake_metadata(model_name, revision=None):
        if isinstance(metadata, Exception):
            raise metadata
        return metadata

    monkeypatch.setattr(
        "vllm.transformers_utils.config.get_safetensors_params_metadata",
        fake_metadata,
    )


def test_inc_maybe_update_config_detects_unquantized_checkpoint_modules(
    monkeypatch,
) -> None:
    """A linear module stored as a float `weight` resolves to
    UnquantizedLinearMethod even inside a quantized block, while a module
    stored as `qweight` keeps the INC path."""
    _patch_safetensors_metadata(
        monkeypatch,
        {
            "model.layers.0.mlp.gate.weight": {"dtype": "BF16"},
            "model.layers.1.mlp.gate.qweight": {"dtype": "I32"},
            "model.layers.1.mlp.gate.qzeros": {"dtype": "I32"},
            "model.layers.1.mlp.gate.scales": {"dtype": "F16"},
            "model.norm.weight": {"dtype": "BF16"},
        },
    )
    config = make_config(block_name_to_quantize="model.layers")
    config.maybe_update_config("dummy-model")

    assert config.checkpoint_unquantized_modules == {
        "model.layers.0.mlp.gate",
        "model.norm",
    }
    layer = object.__new__(LinearBase)
    method = config.get_quant_method(layer, "model.layers.0.mlp.gate")
    assert isinstance(method, UnquantizedLinearMethod)
    assert not config._is_checkpoint_unquantized("model.layers.1.mlp.gate")


def test_inc_checkpoint_unquantized_modules_follow_vllm_mapper(monkeypatch) -> None:
    _patch_safetensors_metadata(
        monkeypatch,
        {"model.language_model.layers.0.mlp.gate.weight": {"dtype": "BF16"}},
    )
    config = make_config()
    config.maybe_update_config("dummy-model")
    config.apply_vllm_mapper(
        WeightsMapper(
            orig_to_new_prefix={"model.language_model.": "language_model.model."}
        )
    )

    layer = object.__new__(LinearBase)
    method = config.get_quant_method(layer, "language_model.model.layers.0.mlp.gate")
    assert isinstance(method, UnquantizedLinearMethod)


def test_inc_maybe_update_config_ignores_unreadable_metadata(monkeypatch) -> None:
    _patch_safetensors_metadata(monkeypatch, OSError("no safetensors"))
    config = make_config()
    config.maybe_update_config("dummy-model")

    assert config.checkpoint_unquantized_modules == set()


def test_inc_config_parser_regex_match() -> None:
    config = make_config(
        extra_config={
            r"layers\.\d+\.self_attn\.(q|k|v)_proj": {
                "bits": 8,
                "group_size": 64,
                "sym": False,
            }
        }
    )

    layer_config = config.config_parser.resolve(
        DummyLayer(), "layers.3.self_attn.q_proj"
    )

    assert layer_config.bits == 8
    assert layer_config.group_size == 64
    assert layer_config.sym is False


def test_inc_config_parser_invalid_regex_ignored() -> None:
    config = make_config(
        extra_config={
            "[invalid": {
                "bits": 8,
                "group_size": 64,
                "sym": False,
            }
        }
    )

    layer_config = config.config_parser.resolve(
        DummyLayer(), "layers.0.self_attn.q_proj"
    )

    assert layer_config.bits == 4
    assert layer_config.group_size == 128
    assert layer_config.sym is True


def test_inc_config_parser_block_name_to_quantize_marks_unquantized() -> None:
    config = make_config(block_name_to_quantize=["layers.1"])

    layer_config = config.config_parser.resolve(
        DummyLayer(), "layers.0.self_attn.q_proj"
    )

    assert layer_config.bits == 16
    assert layer_config.group_size == -1
    assert layer_config.sym is True
    assert layer_config.quantized is False


def test_inc_config_parser_parallel_lm_head_defaults_to_unquantized() -> None:
    layer = object.__new__(ParallelLMHead)
    config = make_config()

    layer_config = config.config_parser.resolve(layer, "lm_head")

    assert layer_config.quantized is False
    assert layer_config.bits == 16


def test_inc_config_parser_suffix_match_for_lm_head() -> None:
    """Short extra_config key should match fully-qualified lm_head layer name."""
    layer = object.__new__(ParallelLMHead)
    config = make_config(
        extra_config={
            "lm_head": {
                "bits": 4,
                "group_size": 128,
                "sym": True,
            }
        }
    )

    layer_config = config.config_parser.resolve(layer, "model.language_model.lm_head")

    assert layer_config.quantized is True
    assert layer_config.bits == 4
    assert layer_config.group_size == 128
    assert layer_config.sym is True


def test_inc_config_parser_fused_moe_requires_consistent_configs() -> None:
    prefix = "layers.0.block_sparse_moe.experts"
    layer = make_routed_experts(
        prefix,
        ckpt_gate_proj_name="w1",
        ckpt_down_proj_name="w2",
        ckpt_up_proj_name="w3",
    )
    config = make_config(
        extra_config={
            f"{prefix}.0.w1": {
                "bits": 4,
                "group_size": 128,
                "sym": True,
            },
            f"{prefix}.0.w2": {
                "bits": 8,
                "group_size": 128,
                "sym": True,
            },
        }
    )

    with pytest.raises(ValueError, match="requires consistent quant config"):
        config.config_parser.resolve(layer, prefix)


def test_inc_config_parser_routed_experts_uniform_per_expert_override() -> None:
    prefix = "model.layers.0.mlp.experts"
    layer = make_routed_experts(prefix, num_experts=4, num_redundant_experts=2)
    projs = ("gate_proj", "up_proj", "down_proj")

    # Logical expert overrides (0..3) apply even when redundant EPLB slots exist.
    config = make_config(
        extra_config={
            f"{prefix}.{i}.{proj}": {
                "bits": 8,
                "group_size": 64,
                "sym": False,
            }
            for i in range(4)
            for proj in projs
        }
    )
    resolved = config.config_parser.resolve(layer, prefix)
    assert resolved.bits == 8
    assert resolved.group_size == 64
    assert resolved.sym is False
    assert resolved.quantized is True

    # Scheme-switching override (global WNA16 int4 -> per-expert block FP8).
    fp8_config = make_config(
        extra_config={
            f"{prefix}.{i}.{proj}": make_block_fp8_raw_config()
            for i in range(4)
            for proj in projs
        }
    )
    fp8_resolved = fp8_config.config_parser.resolve(layer, prefix)
    assert fp8_resolved.is_fp8_block is True


def test_inc_config_parser_routed_experts_unquantized_mixed_metadata() -> None:
    prefix = "mtp.layers.0.mlp.experts"
    layer = make_routed_experts(prefix, num_experts=4)
    projs = ("gate_proj", "up_proj", "down_proj")

    # All-unquantized per-expert entries with differing unquantized metadata
    # ("fp" vs "float") resolve cleanly to quantized=False.
    extra_config = {
        f"{prefix}.{i}.{proj}": {
            "bits": 16,
            "data_type": "fp" if i == 0 and proj == "down_proj" else "float",
        }
        for i in range(4)
        for proj in projs
    }
    config = make_config(extra_config=extra_config)
    resolved = config.config_parser.resolve(layer, prefix)
    assert resolved.quantized is False
    assert resolved.bits == 16
    vllm_cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    with set_current_vllm_config(vllm_cfg), skip_checkpoint_backend_selection():
        method = config.get_quant_method(layer, prefix)
    assert isinstance(method, UnquantizedFusedMoEMethod)

    # Broad unquantized regex combined with a literal unquantized expert entry
    # with different data_type metadata must also resolve as unquantized.
    regex_mixed = make_config(
        extra_config={
            r".*mtp.*": {"bits": 16, "data_type": "float"},
            f"{prefix}.0.down_proj": {"bits": 16, "data_type": "fp"},
        }
    )
    resolved_regex = regex_mixed.config_parser.resolve(layer, prefix)
    assert resolved_regex.quantized is False

    # Layer excluded via block_name_to_quantize plus a partial unquantized
    # literal entry with differing data_type still resolves as unquantized.
    excluded_mixed = make_config(
        block_name_to_quantize=["model.layers"],
        extra_config={f"{prefix}.0.down_proj": {"bits": 16, "data_type": "fp"}},
    )
    assert excluded_mixed.config_parser.resolve(layer, prefix).quantized is False


@pytest.mark.parametrize(
    "prefix,extra_config",
    [
        pytest.param(
            "model.layers.0.mlp.experts",
            {
                f"model.layers.0.mlp.experts.0.{proj}": {
                    "bits": 8,
                    "group_size": 64,
                }
                for proj in ("gate_proj", "up_proj", "down_proj")
            },
            id="partial_expert_quantized",
        ),
        pytest.param(
            "model.layers.0.mlp.experts",
            {
                f"model.layers.0.mlp.experts.0.{proj}": {"bits": 16}
                for proj in ("gate_proj", "up_proj", "down_proj")
            },
            id="partial_expert_unquantized",
        ),
        pytest.param(
            "model.layers.0.mlp.experts",
            {
                "model.layers.0.mlp.experts.0.gate_proj": {"bits": 4},
                "model.layers.0.mlp.experts.0.down_proj": {"bits": 8},
            },
            id="conflicting_projection_bits",
        ),
        pytest.param(
            "model.layers.0.mlp.experts",
            {r"model\.layers\.0\.mlp\.experts\.\d+\.down_proj": {"bits": 8}},
            id="partial_projection_regex",
        ),
        pytest.param(
            "mtp.layers.0.mlp.experts",
            {
                r".*mtp.*": {"bits": 16, "data_type": "float"},
                "mtp.layers.0.mlp.experts.0.down_proj": {"bits": 4},
            },
            id="broad_unquantized_regex_with_quantized_literal",
        ),
        pytest.param(
            "model.layers.0.mlp.experts",
            {"model.layers.0.mlp.experts.0.custom_proj": {"bits": 8}},
            id="partial_unknown_child_key",
        ),
    ],
)
def test_inc_config_parser_routed_experts_inconsistent_raises(
    prefix: str, extra_config: dict[str, Any]
) -> None:
    layer = make_routed_experts(prefix, num_experts=4)
    config = make_config(extra_config=extra_config)

    with pytest.raises(ValueError, match="requires consistent quant config"):
        config.config_parser.resolve(layer, prefix)


def test_inc_config_parser_routed_experts_regex_override() -> None:
    prefix = "model.layers.0.mlp.experts"
    layer = make_routed_experts(prefix, num_experts=4)
    for pattern in (
        r"model\.layers\.0\.mlp\.experts\.\d+\.(gate|up|down)_proj",
        r"model.layers.0.mlp.experts.\d+\.(gate|up|down)_proj",
    ):
        config = make_config(extra_config={pattern: {"bits": 8, "group_size": 64}})
        resolved = config.config_parser.resolve(layer, prefix)
        assert resolved.bits == 8
        assert resolved.group_size == 64
        assert resolved.quantized is True


@pytest.mark.parametrize(
    "extra_config,expected_bits,expected_group_size",
    [
        pytest.param(
            {
                **{
                    f"model.layers.0.mlp.experts.{i}.{proj}": {
                        "bits": 8,
                        "group_size": 64,
                    }
                    for i in range(4)
                    for proj in ("gate_proj", "up_proj", "down_proj")
                },
                r"model.layers.0.mlp.experts.*": {"bits": 16},
            },
            8,
            64,
            id="fallback_regex_with_literal_children",
        ),
        pytest.param(
            {r"model.layers.0.mlp.experts.\d+\.w1": {"bits": 8}},
            4,
            32,
            id="non_matching_regex_key",
        ),
    ],
)
def test_inc_config_parser_routed_experts_unescaped_dot_regex_keys(
    extra_config: dict[str, Any],
    expected_bits: int,
    expected_group_size: int,
) -> None:
    prefix = "model.layers.0.mlp.experts"
    layer = make_routed_experts(prefix, num_experts=4)
    config = make_config(weight_bits=4, group_size=32, extra_config=extra_config)

    resolved = config.config_parser.resolve(layer, prefix)
    assert resolved.bits == expected_bits
    assert resolved.group_size == expected_group_size
    assert resolved.quantized is True


def test_inc_config_parser_routed_experts_unescaped_dot_fallback_partial_raises() -> (
    None
):
    prefix = "model.layers.0.mlp.experts"
    layer = make_routed_experts(prefix, num_experts=4)
    extra_config: dict[str, Any] = {
        f"{prefix}.{i}.{proj}": {"bits": 8, "group_size": 64}
        for i in range(4)
        for proj in ("gate_proj", "up_proj", "down_proj")
        if not (i == 3 and proj == "down_proj")
    }
    extra_config[r"model.layers.0.mlp.experts.*"] = {"bits": 16}
    config = make_config(weight_bits=4, group_size=32, extra_config=extra_config)

    with pytest.raises(ValueError, match="requires consistent quant config"):
        config.config_parser.resolve(layer, prefix)


def test_inc_config_parser_routed_experts_stacked_and_per_expert_fused() -> None:
    prefix = "model.layers.0.mlp.experts"
    layer = make_routed_experts(prefix, num_experts=4)

    # Stacked 3D keys (gate_up_proj + down_proj).
    stacked_uniform = make_config(
        extra_config={
            f"{prefix}.gate_up_proj": {"bits": 8, "group_size": 64},
            f"{prefix}.down_proj": {"bits": 8, "group_size": 64},
        }
    )
    resolved = stacked_uniform.config_parser.resolve(layer, prefix)
    assert resolved.bits == 8
    assert resolved.group_size == 64

    stacked_partial = make_config(
        extra_config={f"{prefix}.down_proj": {"bits": 8, "group_size": 64}}
    )
    with pytest.raises(ValueError, match="requires consistent quant config"):
        stacked_partial.config_parser.resolve(layer, prefix)

    # Stacked 3D regex keys.
    stacked_regex = make_config(
        extra_config={
            r"model\.layers\.0\.mlp\.experts\.(gate_up|down)_proj": {
                "bits": 8,
                "group_size": 64,
            }
        }
    )
    assert stacked_regex.config_parser.resolve(layer, prefix).bits == 8

    stacked_regex_partial = make_config(
        extra_config={r"model\.layers\.0\.mlp\.experts\.down_proj": {"bits": 8}}
    )
    with pytest.raises(ValueError, match="requires consistent quant config"):
        stacked_regex_partial.config_parser.resolve(layer, prefix)

    # Per-expert fused gate_up_proj + down_proj keys.
    per_expert_fused = make_config(
        extra_config={
            f"{prefix}.{i}.{proj}": {"bits": 8, "group_size": 64}
            for i in range(4)
            for proj in ("gate_up_proj", "down_proj")
        }
    )
    resolved_fused = per_expert_fused.config_parser.resolve(layer, prefix)
    assert resolved_fused.bits == 8
    assert resolved_fused.group_size == 64

    per_expert_fused_partial = make_config(
        extra_config={
            f"{prefix}.0.gate_up_proj": {"bits": 8, "group_size": 64},
            f"{prefix}.0.down_proj": {"bits": 8, "group_size": 64},
        }
    )
    with pytest.raises(ValueError, match="requires consistent quant config"):
        per_expert_fused_partial.config_parser.resolve(layer, prefix)


def test_inc_config_parser_routed_experts_non_gated(monkeypatch) -> None:
    if not (
        current_platform.is_cuda_alike()
        or current_platform.is_xpu()
        or current_platform.is_cpu()
    ):
        monkeypatch.setattr(current_platform, "is_cpu", lambda: True)

    prefix = "model.layers.0.mlp.experts"
    layer = make_routed_experts(
        prefix,
        num_experts=4,
        ckpt_gate_proj_name="up_proj",
        ckpt_down_proj_name="down_proj",
        ckpt_up_proj_name=None,
        activation=MoEActivation.RELU2_NO_MUL,
    )

    unfused_cfg = make_config(
        extra_config={
            f"{prefix}.{i}.{proj}": {"bits": 8, "group_size": 64}
            for i in range(4)
            for proj in ("up_proj", "down_proj")
        }
    )
    resolved = unfused_cfg.config_parser.resolve(layer, prefix)
    assert resolved.bits == 8
    assert resolved.group_size == 64

    stacked_cfg = make_config(
        extra_config={
            f"{prefix}.up_proj": {"bits": 8, "group_size": 64},
            f"{prefix}.down_proj": {"bits": 8, "group_size": 64},
        }
    )
    resolved_stacked = stacked_cfg.config_parser.resolve(layer, prefix)
    assert resolved_stacked.bits == 8
    assert resolved_stacked.group_size == 64

    partial_cfg = make_config(
        extra_config={f"{prefix}.up_proj": {"bits": 8, "group_size": 64}}
    )
    with pytest.raises(ValueError, match="requires consistent quant config"):
        partial_cfg.config_parser.resolve(layer, prefix)


def test_inc_config_parser_routed_experts_prefix_boundary_isolation() -> None:
    prefix = "model.layers.0.mlp.text_experts"
    layer = make_routed_experts(prefix, num_experts=4)
    config = make_config(
        extra_config={
            "model.layers.0.mlp.text_experts_gate": {
                "bits": 16,
                "data_type": "float",
            }
        }
    )

    resolved = config.config_parser.resolve(layer, prefix)
    assert resolved.bits == 4
    assert resolved.group_size == 128
    assert resolved.quantized is True

    # Empty layer_name must not match arbitrary keys.
    empty_resolved = config.config_parser.resolve(layer, "")
    assert empty_resolved.bits == 4
    assert empty_resolved.quantized is True


def test_inc_config_parser_fused_module_requires_consistent_configs() -> None:
    config = make_config(
        extra_config={
            "layers.0.self_attn.q_proj": {
                "bits": 4,
                "group_size": 128,
                "sym": True,
            },
            "layers.0.self_attn.k_proj": {
                "bits": 8,
                "group_size": 128,
                "sym": True,
            },
            "layers.0.self_attn.v_proj": {
                "bits": 4,
                "group_size": 128,
                "sym": True,
            },
        }
    )
    config.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    with pytest.raises(ValueError, match="requires consistent quant config"):
        config.config_parser.resolve(DummyLayer(), "layers.0.self_attn.qkv_proj")


@pytest.mark.parametrize(
    "pattern,layer_name",
    [
        ("model.layers.0.q_proj", "model.layers.0.q_proj"),
        (r"model\.layers\.0\..*", "model.layers.0.q_proj"),
        ("head", "nested.head"),
    ],
)
def test_inc_config_parser_mixed_fp8_override(pattern, layer_name) -> None:
    config = make_config(
        extra_config={pattern: make_block_fp8_raw_config(data_type="fp8")}
    )
    layer = DummyLayer()

    resolved = config.config_parser.resolve(layer, layer_name)

    assert resolved.is_fp8_block
    assert resolved.data_type == "fp"
    assert config.get_layer_config(layer, layer_name) == (8, (128, 128), True)
    assert config.config_parser.resolve(layer, "model.layers.1.q_proj").is_wna16_int


@pytest.mark.parametrize(
    "field,value",
    [
        (None, None),
        ("data_type", "int"),
        ("packing_format", "auto_round:auto_gptq"),
        ("backend", "different-backend"),
    ],
)
def test_inc_config_parser_mixed_fp8_fused_formats(field, value) -> None:
    overrides = {
        f"model.{name}": make_block_fp8_raw_config()
        for name in ("q_proj", "k_proj", "v_proj")
    }
    if field is not None:
        overrides["model.k_proj"][field] = value
    config = make_config(extra_config=overrides)
    config.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    if field is None:
        assert config.config_parser.resolve(DummyLayer(), "model.qkv_proj").is_fp8_block
    else:
        with pytest.raises(ValueError, match="requires consistent quant config"):
            config.config_parser.resolve(DummyLayer(), "model.qkv_proj")


def test_inc_mxfp8() -> None:
    config = make_config(
        weight_bits=8,
        group_size=32,
        sym=True,
        packing_format="auto_round:llm_compressor",
        data_type="mx_fp",
    )

    assert config.weight_bits == 8
    assert config.group_size == 32
    assert config.data_type == "mx_fp"
    assert config.packing_format == "auto_round:llm_compressor"


def test_inc_config_rejects_invalid_mxfp8_activation_config() -> None:
    with pytest.raises(AssertionError, match="act_dynamic=True"):
        INCConfig.from_config(
            {
                "bits": 8,
                "group_size": 32,
                "sym": True,
                "packing_format": "auto_round:llm_compressor",
                "data_type": "mx_fp",
                "act_bits": 8,
                "act_data_type": "mx_fp",
                "act_group_size": 32,
                "act_sym": True,
                "act_dynamic": False,
            }
        )


def test_inc_layer_config_mx_fp_helpers() -> None:
    layer_config = INCLayerConfig(
        bits=4,
        group_size=32,
        sym=True,
        packing_format="",
        backend="",
        data_type="mx_fp",
        quantized=True,
    )

    assert layer_config.is_mxfp4 is True
    assert layer_config.is_mxfp8 is False


def test_inc_config_accepts_block_fp8() -> None:
    config = INCConfig.from_config(make_block_fp8_raw_config())

    assert config.weight_bits == 8
    assert config.group_size == (128, 128)
    assert config.sym is True
    assert config.data_type == "fp"
    assert config.packing_format == "auto_round:fp8"


def test_inc_config_rejects_invalid_block_fp8_activation_config() -> None:
    with pytest.raises(AssertionError, match="act_dynamic=True"):
        INCConfig.from_config(make_block_fp8_raw_config(act_dynamic=False))


def test_inc_layer_config_fp8_block_helper() -> None:
    layer_config = INCLayerConfig(
        bits=8,
        group_size=(128, 128),
        sym=True,
        packing_format="auto_round:fp8",
        backend="auto",
        data_type="fp",
        quantized=True,
    )

    assert layer_config.is_fp8_block is True
    assert layer_config.is_wna16_int is False


def test_inc_resolve_scheme_selects_fp8_block() -> None:
    layer_config = INCLayerConfig(
        bits=8,
        group_size=(128, 128),
        sym=True,
        packing_format="auto_round:fp8",
        backend="auto",
        data_type="fp",
        quantized=True,
    )

    scheme = resolve_scheme(layer_config)

    assert isinstance(scheme, INCFp8Scheme)


def test_inc_resolve_scheme_selects_wna16() -> None:
    layer_config = INCLayerConfig(
        bits=4,
        group_size=128,
        sym=True,
        packing_format="auto_round:auto_gptq",
        backend="auto",
        data_type="int",
        quantized=True,
    )

    scheme = resolve_scheme(layer_config)

    assert isinstance(scheme, INCWna16Scheme)


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize(
    "packing_format", ["auto_round:auto_gptq", "auto_round:auto_awq"]
)
def test_wna16_cuda_low_bit_linear_routes_to_humming(
    monkeypatch, bits, packing_format
) -> None:
    expected_method = object()
    captured = {}

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes."
        "inc_wna16_scheme._build_humming_linear_method",
        lambda layer_config: (
            captured.update({"layer_config": layer_config}) or expected_method
        ),
    )

    layer_config = make_layer_config(bits=bits, packing_format=packing_format)
    method = INCWna16Scheme().get_linear_method(
        make_config(), object(), "model.layers.0.mlp.down_proj", layer_config
    )

    assert method is expected_method
    assert captured["layer_config"] is layer_config


@pytest.mark.parametrize("bits", [2, 3])
def test_wna16_cuda_low_bit_moe_routes_to_humming(monkeypatch, bits) -> None:
    expected_method = object()
    captured = {}

    class DummyMoeConfig:
        pass

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes."
        "inc_wna16_scheme._build_humming_moe_method",
        lambda layer, layer_config: (
            captured.update({"layer": layer, "layer_config": layer_config})
            or expected_method
        ),
    )

    layer = object.__new__(RoutedExperts)
    layer.moe_config = DummyMoeConfig()
    layer_config = make_layer_config(bits=bits)
    method = INCWna16Scheme().get_moe_method(
        make_config(), layer, "model.layers.0.mlp", layer_config
    )

    assert method is expected_method
    assert captured["layer"] is layer
    assert captured["layer_config"] is layer_config


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="This test only exercises the CUDA Marlin path.",
)
@pytest.mark.parametrize("bits", [4, 8])
def test_wna16_cuda_high_bit_skips_humming(monkeypatch, bits) -> None:
    """4/8-bit int stays on the Marlin/GPTQ/AWQ path even on CUDA so a single
    model can mix high-bit Marlin and low-bit humming layers."""
    called = {"humming": False}

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes."
        "inc_wna16_scheme._build_humming_linear_method",
        lambda layer_config: called.update({"humming": True}),
    )

    method = INCWna16Scheme().get_linear_method(
        make_config(),
        object(),
        "model.layers.0.mlp.down_proj",
        make_layer_config(bits=bits),
    )

    assert called["humming"] is False
    assert isinstance(method, INCLinearMethod)


def test_inc_config_accepts_mxfp_family_llm_compressor() -> None:
    config = INCConfig.from_config(
        {
            "quant_method": "auto-round",
            "bits": 4,
            "group_size": 32,
            "sym": True,
            "packing_format": "auto_round:llm_compressor",
            "data_type": "mx_fp4e2m1",
        }
    )

    layer_config = config.config_parser.resolve(
        DummyLayer(), "model.layers.0.mlp.down_proj"
    )

    assert config.sym is True
    assert layer_config.is_mxfp4 is True
    assert isinstance(resolve_scheme(layer_config), INCMxfp4Scheme)


def test_qwen3_1p7b_mxfp4_autoround_uses_mxfp4_linear_scheme(
    monkeypatch,
) -> None:
    class DummyKernel:
        pass

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes."
        "inc_mxfp4_linear.init_mxfp4_linear_kernel",
        lambda **kwargs: DummyKernel(),
    )

    from vllm.model_executor.layers.quantization.inc.schemes.inc_mxfp4_linear import (  # noqa: E501
        INCMxfp4LinearMethod,
    )

    config = make_qwen3_autoround_config("qwen3_1p7b_mxfp4")

    assert (
        INCConfig.override_quantization_method(
            {"quant_method": "auto-round"}, user_quant=None
        )
        == "inc"
    )
    ignored_method = config.get_quant_method(
        object.__new__(LinearBase), "model.layers.0.self_attn.q_proj"
    )
    layer_config = config.config_parser.resolve(
        DummyLayer(), "model.layers.0.mlp.gate_proj"
    )
    method = INCMxfp4Scheme().get_linear_method(
        config,
        object.__new__(LinearBase),
        "model.layers.0.mlp.gate_proj",
        layer_config,
    )

    assert isinstance(ignored_method, UnquantizedLinearMethod)
    assert layer_config.bits == 4
    assert layer_config.group_size == 32
    assert layer_config.is_mxfp4 is True
    assert isinstance(resolve_scheme(layer_config), INCMxfp4Scheme)
    assert isinstance(method, INCLinearMethod)
    assert isinstance(method.scheme, INCMxfp4LinearMethod)
    assert isinstance(method.scheme.kernel, DummyKernel)


def test_qwen3_30b_a3b_w4a16_autoround_routes_to_gptq_moe(
    monkeypatch,
) -> None:
    captured = {}
    expected_method = object()

    class DummyMoEScheme:
        def __init__(self, layer_config) -> None:
            captured["layer_config"] = layer_config

        def get_method(self, layer):
            captured["layer"] = layer
            return expected_method

    monkeypatch.setattr(current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(
        inc_wna16_moe,
        "INCWNA16MoEScheme",
        DummyMoEScheme,
    )

    config = make_qwen3_autoround_config("qwen3_30b_a3b_w4a16")
    prefix = "model.layers.0.mlp.experts"
    layer = make_routed_experts(prefix)

    method = config.get_quant_method(layer, prefix)

    assert method is expected_method
    assert captured["layer"] is layer
    assert captured["layer_config"].bits == 4
    assert captured["layer_config"].group_size == 32
    assert captured["layer_config"].is_gptq is True
    assert captured["layer_config"].is_wna16_int is True


def test_qwen3_30b_a3b_mxfp4_autoround_routes_to_mxfp4_moe(
    monkeypatch,
) -> None:
    class DummyMxfp4MoEMethod:
        def __init__(self, moe_config, *, act_bits) -> None:
            self.moe_config = moe_config

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.inc_mxfp4_moe.INCMxfp4MoEMethod",
        DummyMxfp4MoEMethod,
    )

    config = make_qwen3_autoround_config("qwen3_30b_a3b_mxfp4")
    prefix = "model.layers.0.mlp.experts"
    layer = make_routed_experts(prefix)

    ignored_method = config.get_quant_method(
        object.__new__(LinearBase), "model.layers.0.self_attn.q_proj"
    )
    method = config.get_quant_method(layer, prefix)
    layer_config = config.config_parser.resolve(layer, prefix)

    assert isinstance(ignored_method, UnquantizedLinearMethod)
    assert layer_config.bits == 4
    assert layer_config.group_size == 32
    assert layer_config.is_mxfp4 is True
    assert isinstance(resolve_scheme(layer_config), INCMxfp4Scheme)
    assert isinstance(method, DummyMxfp4MoEMethod)
    assert method.moe_config is layer.moe_config


def test_qwen3_30b_a3b_mxfp8_autoround_routes_to_mxfp8_moe(
    monkeypatch,
) -> None:
    expected_backend = object()
    expected_experts_cls = object()
    captured = {}

    def fake_select_mxfp8_moe_backend(*, config):
        captured["moe_config"] = config
        return expected_backend, expected_experts_cls

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes."
        "inc_mxfp8_moe.select_mxfp8_moe_backend",
        fake_select_mxfp8_moe_backend,
    )

    config = make_qwen3_autoround_config("qwen3_30b_a3b_mxfp8")
    prefix = "model.layers.0.mlp.experts"
    layer = make_routed_experts(prefix)

    linear_method = config.get_quant_method(
        object.__new__(LinearBase), "model.layers.0.self_attn.q_proj"
    )
    moe_method = config.get_quant_method(layer, prefix)
    gate_method = config.get_quant_method(
        object.__new__(LinearBase), "model.layers.0.mlp.gate"
    )

    from vllm.model_executor.layers.quantization.inc.schemes.inc_mxfp8_moe import (
        INCMxfp8MoEMethod,
    )

    assert isinstance(linear_method, INCLinearMethod)
    assert isinstance(linear_method.scheme, INCMxfp8LinearScheme)
    assert isinstance(moe_method, INCMxfp8MoEMethod)
    assert moe_method.mxfp8_backend is expected_backend
    assert moe_method.experts_cls is expected_experts_cls
    assert captured["moe_config"] is layer.moe_config
    assert isinstance(gate_method, UnquantizedLinearMethod)


def test_inc_mxfp8_moe_method_registers_block_scaled_weights(monkeypatch) -> None:
    expected_backend = object()
    expected_experts_cls = object()

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes."
        "inc_mxfp8_moe.select_mxfp8_moe_backend",
        lambda *, config: (expected_backend, expected_experts_cls),
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank",
        lambda: 0,
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size",
        lambda: 1,
    )

    from vllm.model_executor.layers.quantization.inc.schemes.inc_mxfp8_moe import (
        INCMxfp8MoEMethod,
    )

    class DummyMoeConfig:
        is_act_and_mul = True

    method = INCMxfp8MoEMethod(cast(Any, DummyMoeConfig()))
    layer = torch.nn.Module()
    layer.hidden_size = 64
    layer.intermediate_size_per_partition = 32

    method.create_weights(
        layer,
        num_experts=2,
        hidden_size=64,
        intermediate_size_per_partition=32,
        params_dtype=torch.bfloat16,
    )

    assert method.mxfp8_backend is expected_backend
    assert method.experts_cls is expected_experts_cls
    assert method.weight_block_size == [1, 32]
    assert layer.w13_weight.shape == (2, 64, 64)
    assert layer.w2_weight.shape == (2, 64, 32)
    assert layer.w13_weight.dtype is torch.float8_e4m3fn
    assert layer.w2_weight.dtype is torch.float8_e4m3fn
    assert layer.w13_weight_scale.shape == (2, 64, 2)
    assert layer.w2_weight_scale.shape == (2, 64, 1)
    assert layer.w13_weight_scale.dtype is torch.uint8
    assert layer.w2_weight_scale.dtype is torch.uint8
    assert layer.w13_weight_scale.quant_method == "block"
    assert layer.w2_weight_scale.quant_method == "block"

    misaligned_layer = torch.nn.Module()
    misaligned_layer.hidden_size = 65
    misaligned_layer.intermediate_size_per_partition = 32
    with pytest.raises(ValueError, match="hidden_size divisible by 32"):
        method.create_weights(
            misaligned_layer,
            num_experts=2,
            hidden_size=65,
            intermediate_size_per_partition=32,
            params_dtype=torch.bfloat16,
        )


def test_inc_mxfp8_moe_method_forwards_monolithic_kernel(monkeypatch) -> None:
    """A monolithic MXFP8 MoE kernel (e.g. the AITER Triton one on gfx942) gets
    the router logits and the layer's routing parameters."""
    from unittest.mock import Mock

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes."
        "inc_mxfp8_moe.select_mxfp8_moe_backend",
        lambda *, config: (object(), object()),
    )
    from vllm.model_executor.layers.quantization.inc.schemes.inc_mxfp8_moe import (
        INCMxfp8MoEMethod,
    )

    method = INCMxfp8MoEMethod(cast(Any, SimpleNamespace(is_act_and_mul=True)))
    method.moe_kernel = Mock(is_monolithic=True)
    layer = SimpleNamespace(
        w13_weight=object(),
        w2_weight=object(),
        activation=object(),
        global_num_experts=8,
        expert_map=None,
        apply_router_weight_on_input=False,
        num_expert_group=4,
        topk_group=2,
        e_score_correction_bias=object(),
        routed_scaling_factor=2.5,
        routing_sink=object(),
    )
    x, router_logits = object(), object()

    out = method.apply_monolithic(cast(Any, layer), x, router_logits)

    assert out is method.moe_kernel.apply_monolithic.return_value
    method.moe_kernel.apply_monolithic.assert_called_once_with(
        x,
        layer.w13_weight,
        layer.w2_weight,
        router_logits,
        activation=layer.activation,
        global_num_experts=layer.global_num_experts,
        expert_map=layer.expert_map,
        apply_router_weight_on_input=layer.apply_router_weight_on_input,
        num_expert_group=layer.num_expert_group,
        topk_group=layer.topk_group,
        e_score_correction_bias=layer.e_score_correction_bias,
        routed_scaling_factor=layer.routed_scaling_factor,
        routing_sink=layer.routing_sink,
    )


def test_inc_mxfp4_linear_method_registers_and_processes_weights(
    monkeypatch,
) -> None:
    captured = {}

    class DummyKernel:
        def process_weights_after_loading(self, layer) -> None:
            captured["processed_layer"] = layer

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes."
        "inc_mxfp4_linear.init_mxfp4_linear_kernel",
        lambda **kwargs: DummyKernel(),
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank",
        lambda: 0,
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size",
        lambda: 1,
    )

    from vllm.model_executor.layers.quantization.inc.schemes.inc_mxfp4_linear import (  # noqa: E501
        INCMxfp4LinearMethod,
    )

    layer = torch.nn.Module()
    method = INCMxfp4LinearMethod(
        make_layer_config(group_size=32, data_type="mx_fp4e2m1")
    )

    method.create_weights(
        layer,
        input_size_per_partition=64,
        output_partition_sizes=[16, 32],
        input_size=64,
        output_size=48,
        params_dtype=torch.bfloat16,
    )

    assert layer.weight_packed.shape == (48, 32)
    assert layer.weight_packed.dtype is torch.uint8
    assert layer.weight_scale.shape == (48, 2)
    assert layer.weight_scale.dtype is torch.uint8
    assert layer.logical_widths == [16, 32]
    assert layer.input_size_per_partition == 64
    assert layer.output_size_per_partition == 48

    packed_data = layer.weight_packed.data
    method.process_weights_after_loading(layer)

    assert layer.weight.data.data_ptr() == packed_data.data_ptr()
    assert layer.weight_packed is layer.weight
    assert captured["processed_layer"] is layer


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="MXFP4 MoE regression requires CUDA"
)
def test_mxfp4_moe_rejects_incompatible_activation_in_llm(
    vllm_runner,
    monkeypatch,
):
    """The real INC model must reject an activation unsupported by DeepGEMM."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    with (
        pytest.raises(ValueError, match="does not support activation="),
        vllm_runner(
            "INCModel/Qwen3-30B-A3B-12L-MXFP4-test",
            moe_backend="deep_gemm",
            quantization_config={"moe": {"activation": "mxfp8"}},
            enforce_eager=True,
            max_model_len=128,
            max_num_seqs=1,
            gpu_memory_utilization=0.3,
        ),
    ):
        pass


@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_humming(),
    reason="Requires CUDA Humming kernels",
)
@pytest.mark.parametrize("scope", ["global", "layer", "humming_env", "checkpoint"])
def test_mxfp4_moe_retains_bf16_activation_after_model_loading(
    vllm_runner, monkeypatch, caplog_vllm, disable_log_dedup, scope
):
    """Humming must retain BF16 from checkpoint metadata or an override."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "0")
    monkeypatch.delenv("VLLM_HUMMING_INPUT_QUANT_CONFIG", raising=False)
    target = "model.layers.0.mlp.experts"
    hf_overrides: HfOverrides = {}
    args = None
    if scope == "humming_env":
        monkeypatch.setenv(
            "VLLM_HUMMING_INPUT_QUANT_CONFIG", '{"input_quant_mode": "none"}'
        )
    elif scope == "checkpoint":

        def weight_only_metadata(config):
            if hasattr(config, "quantization_config"):
                # W4A16 exports use the same packed weights and omit act fields.
                config.quantization_config = {
                    key: value
                    for key, value in config.quantization_config.items()
                    if not key.startswith("act_")
                }
            return config

        hf_overrides = weight_only_metadata
    else:
        args = (
            {"moe": {"activation": None}}
            if scope == "global"
            else {"targets": {target: {"activation": None}}}
        )

    def activations(model):
        from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
        from vllm.model_executor.layers.quantization.inc.schemes.inc_mxfp4_moe import (
            INCMxfp4MoEMethod,
        )

        actual = {}
        for layer in model.modules():
            if isinstance(layer, RoutedExperts):
                method = layer.quant_method
                assert isinstance(method, INCMxfp4MoEMethod)
                assert method.mxfp4_backend is Mxfp4MoeBackend.HUMMING
                config = method.moe_quant_config
                assert config is not None
                actual[layer.layer_name] = config.quant_dtype
        return actual

    uses_mxfp4 = scope == "layer" and current_platform.has_device_capability(100)
    with vllm_runner(
        "INCModel/Qwen3-30B-A3B-12L-MXFP4-test",
        moe_backend="humming",
        quantization_config=args,
        hf_overrides=hf_overrides,
        enforce_eager=True,
        max_model_len=128,
        max_num_seqs=1,
        gpu_memory_utilization=0.3,
    ) as llm:
        for actual in llm.apply_model(activations):
            assert len(actual) > 1 and target in actual
            assert actual == {
                name: "float4e2m1" if uses_mxfp4 and name != target else None
                for name in actual
            }
        assert (
            "Falling back to 'HUMMING' with BF16 activations" in caplog_vllm.text
        ) == (scope == "layer" and not uses_mxfp4)
        assert (
            "Humming is using unquantized activations for MXFP4 MoE" in caplog_vllm.text
        ) == (scope == "humming_env")
        output = llm.generate_greedy("The capital of France is", max_tokens=4)
        assert output[0][0]


def test_wna16_xpu_moe_routes_to_gptq_moe(monkeypatch) -> None:
    captured = {}
    expected_method = object()

    class DummyMoeConfig:
        pass

    class DummyMoEScheme:
        def __init__(self, layer_config) -> None:
            captured["layer_config"] = layer_config

        def get_method(self, layer):
            captured["layer"] = layer
            return expected_method

    monkeypatch.delenv(_BACKEND_ENV, raising=False)
    monkeypatch.setattr(current_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(
        _ARK_STATE,
        lambda: (False, "missing", None, None),
    )
    monkeypatch.setattr(
        inc_wna16_moe,
        "INCWNA16MoEScheme",
        DummyMoEScheme,
    )

    layer = object.__new__(RoutedExperts)
    layer.moe_config = DummyMoeConfig()
    method = INCWna16Scheme().get_moe_method(
        make_config(),
        layer,
        "model.layers.0.mlp",
        make_layer_config(group_size=32),
    )

    assert method is expected_method
    assert captured["layer"] is layer
    assert captured["layer_config"].is_gptq is True


def test_wna16_xpu_moe_prefers_ark_when_moe_kernel_available(monkeypatch) -> None:
    captured = {}

    class DummyMoeConfig:
        pass

    class DummyArk:
        xpu_lib = object()

        class MoeSymmetricGemm:
            pass

    class DummyArkMethod:
        def __init__(self, quant_config, moe_config) -> None:
            captured["quant_config"] = quant_config
            captured["moe_config"] = moe_config

    monkeypatch.delenv(_BACKEND_ENV, raising=False)
    monkeypatch.setattr(current_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(_ARK_STATE, lambda: (True, None, DummyArk(), object()))
    monkeypatch.setattr(
        inc_wna16_moe,
        "INCARKWNA16MoEMethod",
        DummyArkMethod,
    )

    layer = object.__new__(RoutedExperts)
    layer.moe_config = DummyMoeConfig()

    method = INCWna16Scheme().get_moe_method(
        make_config(),
        layer,
        "model.layers.0.mlp",
        make_layer_config(group_size=32),
    )

    assert isinstance(method, DummyArkMethod)
    assert captured["quant_config"].weight_bits == 4
    assert captured["quant_config"].group_size == 32
    assert captured["moe_config"] is layer.moe_config


def test_wna16_xpu_moe_falls_back_when_ark_lacks_moe_kernel(monkeypatch) -> None:
    expected_method = object()

    class DummyMoeConfig:
        pass

    class DummyArk:
        xpu_lib = object()

    class DummyMoEScheme:
        def __init__(self, layer_config) -> None:
            self.layer_config = layer_config

        def get_method(self, layer):
            return expected_method

    monkeypatch.delenv(_BACKEND_ENV, raising=False)
    monkeypatch.setattr(current_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(_ARK_STATE, lambda: (True, None, DummyArk(), object()))
    monkeypatch.setattr(
        inc_wna16_moe,
        "INCWNA16MoEScheme",
        DummyMoEScheme,
    )

    layer = object.__new__(RoutedExperts)
    layer.moe_config = DummyMoeConfig()

    method = INCWna16Scheme().get_moe_method(
        make_config(),
        layer,
        "model.layers.0.mlp",
        make_layer_config(group_size=32),
    )

    assert method is expected_method


def test_wna16_xpu_moe_ark_backend_requested_but_unavailable_raises(
    monkeypatch,
) -> None:
    class DummyMoeConfig:
        pass

    monkeypatch.setenv(_BACKEND_ENV, "ark")
    monkeypatch.setattr(current_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(_ARK_STATE, lambda: (False, "missing", None, None))

    layer = object.__new__(RoutedExperts)
    layer.moe_config = DummyMoeConfig()

    with pytest.raises(NotImplementedError, match="ARK MoE kernels are unavailable"):
        INCWna16Scheme().get_moe_method(
            make_config(),
            layer,
            "model.layers.0.mlp",
            make_layer_config(group_size=32),
        )


def test_wna16_xpu_moe_w4a16_backend_overrides_available_ark(monkeypatch) -> None:
    expected_method = object()

    class DummyMoeConfig:
        pass

    class DummyMoEScheme:
        def __init__(self, layer_config) -> None:
            self.layer_config = layer_config

        def get_method(self, layer):
            return expected_method

    monkeypatch.setenv(_BACKEND_ENV, "w4a16")
    monkeypatch.setattr(current_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(
        inc_wna16_moe,
        "INCWNA16MoEScheme",
        DummyMoEScheme,
    )

    layer = object.__new__(RoutedExperts)
    layer.moe_config = DummyMoeConfig()

    method = INCWna16Scheme().get_moe_method(
        make_config(),
        layer,
        "model.layers.0.mlp",
        make_layer_config(group_size=32),
    )

    assert method is expected_method


def test_inc_resolve_scheme_selects_mxfp8() -> None:
    layer_config = INCLayerConfig(
        bits=8,
        group_size=32,
        sym=True,
        packing_format="auto_round:llm_compressor",
        backend="auto",
        data_type="mx_fp",
        quantized=True,
    )

    scheme = resolve_scheme(layer_config)

    assert isinstance(scheme, INCMxfp8Scheme)


class DummyLinearScheme(INCLinearScheme):
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    def create_weights(self, *args, **kwargs) -> None:
        self.calls.append(("create_weights", args, kwargs))

    def process_weights_after_loading(self, layer) -> None:
        self.calls.append(("process_weights_after_loading", layer))

    def apply_weights(self, layer, x, bias=None):
        self.calls.append(("apply_weights", layer, x, bias))
        return "applied"


def test_inc_mxfp8_linear_scheme_delegates_to_kernel(monkeypatch) -> None:
    class DummyKernel:
        def __init__(self) -> None:
            self.calls: list[tuple] = []

        def process_weights_after_loading(self, layer) -> None:
            self.calls.append(("process", layer))

        def apply_weights(self, layer, x, bias=None):
            self.calls.append(("apply", layer, x, bias))
            return "applied"

        def input_quant_key(self) -> None:
            return None

    kernel = DummyKernel()
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.inc_mxfp8_linear.init_mxfp8_linear_kernel",
        lambda weight_shape: kernel,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.inc_mxfp8_linear.ModelWeightParameter",
        lambda **kwargs: torch.nn.Parameter(kwargs["data"], requires_grad=False),
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.inc_mxfp8_linear.GroupQuantScaleParameter",
        lambda **kwargs: torch.nn.Parameter(kwargs["data"], requires_grad=False),
    )

    scheme = INCMxfp8LinearScheme()
    layer = torch.nn.Module()

    scheme.create_weights(
        layer=layer,
        input_size_per_partition=64,
        output_partition_sizes=[48, 16],
        input_size=64,
        output_size=64,
        params_dtype=torch.bfloat16,
        weight_loader=lambda *args, **kwargs: None,
    )

    assert layer.weight.shape == (64, 64)
    assert layer.weight.dtype == torch.float8_e4m3fn
    assert layer.weight_scale.shape == (64, 2)
    assert layer.weight_scale.dtype == torch.uint8

    scheme.process_weights_after_loading(layer)
    result = scheme.apply_weights(layer, torch.randn(1, 64), None)

    assert result == "applied"
    assert [call[0] for call in kernel.calls] == ["process", "apply"]


def test_inc_mxfp8_linear_scheme_requires_block_32_input(monkeypatch) -> None:
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.inc_mxfp8_linear.init_mxfp8_linear_kernel",
        lambda weight_shape: object(),
    )
    scheme = INCMxfp8LinearScheme()

    with pytest.raises(ValueError, match="divisible by 32"):
        scheme.create_weights(
            layer=torch.nn.Module(),
            input_size_per_partition=48,
            output_partition_sizes=[32],
            input_size=48,
            output_size=32,
            params_dtype=torch.bfloat16,
            weight_loader=lambda *args, **kwargs: None,
        )


def test_inc_linear_method_delegates() -> None:
    scheme = DummyLinearScheme()
    method = INCLinearMethod(scheme)
    layer = DummyLayer()

    method.create_weights(
        layer,
        input_size_per_partition=1,
        output_partition_sizes=[2],
        input_size=1,
        output_size=2,
        params_dtype=None,
    )
    method.process_weights_after_loading(layer)
    result = method.apply(layer, "x", "b")

    assert result == "applied"
    assert [call[0] for call in scheme.calls] == [
        "create_weights",
        "process_weights_after_loading",
        "apply_weights",
    ]


def test_inc_fp8_linear_scheme_delegates_to_fp8_linear_method(
    monkeypatch,
) -> None:
    captured = {}

    class DummyMethod:
        def __init__(self, quant_config) -> None:
            captured["quant_config"] = quant_config
            captured["method"] = self
            self.calls: list[tuple] = []

        def create_weights(
            self,
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        ) -> None:
            self.calls.append(
                (
                    "create_weights",
                    layer,
                    input_size_per_partition,
                    output_partition_sizes,
                    input_size,
                    output_size,
                    params_dtype,
                    extra_weight_attrs,
                )
            )

        def process_weights_after_loading(self, layer) -> None:
            self.calls.append(("process_weights_after_loading", layer))

        def apply(self, layer, x, bias=None):
            self.calls.append(("apply", layer, x, bias))
            return "applied"

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.inc_fp8_linear."
        "Fp8LinearMethod",
        DummyMethod,
    )

    scheme = INCFp8LinearScheme(
        prefix="layers.0.mlp.down_proj",
        weight_block_size=(128, 128),
    )
    layer = torch.nn.Module()

    scheme.create_weights(
        layer=layer,
        input_size_per_partition=128,
        output_partition_sizes=[64, 64],
        input_size=128,
        output_size=128,
        params_dtype=torch.bfloat16,
        weight_loader=lambda *args, **kwargs: None,
    )
    scheme.process_weights_after_loading(layer)
    result = scheme.apply_weights(layer, torch.randn(1, 128), None)

    assert captured["quant_config"].is_checkpoint_fp8_serialized is True
    assert captured["quant_config"].activation_scheme == "dynamic"
    assert captured["quant_config"].weight_block_size == [128, 128]
    assert result == "applied"
    assert [call[0] for call in captured["method"].calls] == [
        "create_weights",
        "process_weights_after_loading",
        "apply",
    ]


def test_wna16_xpu_prefers_ark_when_available(monkeypatch) -> None:
    class DummyQuantLinear:
        pass

    monkeypatch.setattr(current_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.inc_ark_ops.get_ark_state",
        lambda: (True, None, object(), DummyQuantLinear),
    )

    method = INCWna16Scheme().get_linear_method(
        make_config(),
        object(),
        "layer",
        make_layer_config(),
    )

    assert isinstance(method, INCLinearMethod)
    assert isinstance(method.scheme, INCARKLinearMethod)


def test_inc_config_from_config_accepts_xpu_int2() -> None:
    def _make_int2_raw_config(**overrides) -> dict[str, object]:
        kwargs = {
            "bits": 2,
            "group_size": 64,
            "sym": True,
            "data_type": "int",
            "quant_method": "auto-round",
        }
        kwargs.update(overrides)

        return kwargs

    config = INCConfig.from_config(_make_int2_raw_config())

    assert config.weight_bits == 2
    assert config.group_size == 64
    assert config.sym is True
    assert config.data_type == "int"
    assert config.packing_format == "auto_round:auto_gptq"
    assert config.backend == "auto"


def test_wna16_xpu_int2_prefers_ark_when_available(monkeypatch) -> None:
    class DummyQuantLinear:
        pass

    monkeypatch.setattr(current_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.inc_ark_ops.get_ark_state",
        lambda: (True, None, object(), DummyQuantLinear),
    )

    method = INCWna16Scheme().get_linear_method(
        make_config(weight_bits=2, group_size=64),
        object(),
        "layer",
        make_layer_config(bits=2, group_size=64),
    )

    assert isinstance(method, INCLinearMethod)
    assert isinstance(method.scheme, INCARKLinearMethod)


def test_wna16_xpu_int2_requires_ark_when_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(current_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.inc_ark_ops.get_ark_state",
        lambda: (False, "missing", None, None),
    )

    with pytest.raises(
        NotImplementedError,
        match="INC int2 on XPU requires the ARK backend",
    ):
        INCWna16Scheme().get_linear_method(
            make_config(weight_bits=2, group_size=64),
            object(),
            "layer",
            make_layer_config(bits=2, group_size=64),
        )


def test_wna16_xpu_int2_unsupported_config_still_raises(monkeypatch) -> None:
    monkeypatch.setattr(current_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)

    with pytest.raises(NotImplementedError, match="unsupported config"):
        INCWna16Scheme().get_linear_method(
            make_config(weight_bits=2, sym=False),
            object(),
            "layer",
            make_layer_config(bits=2, sym=False),
        )


def test_inc_ark_linear_method_xpu_int2_create_weights(monkeypatch) -> None:
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank",
        lambda: 0,
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size",
        lambda: 1,
    )

    class DummyQuantLinear:
        pass

    class DummyLayer(torch.nn.Module):
        pass

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.inc_ark_ops.get_ark_state",
        lambda: (True, None, object(), DummyQuantLinear),
    )

    layer = DummyLayer()
    method = INCARKLinearMethod(make_layer_config(bits=2, group_size=64))

    method.create_weights(
        layer=layer,
        input_size_per_partition=64,
        output_partition_sizes=[32, 32],
        input_size=64,
        output_size=64,
        params_dtype=torch.bfloat16,
        weight_loader=lambda *args, **kwargs: None,
    )

    assert method.pack_factor == 16
    assert layer.qweight.shape == (4, 64)
    assert layer.qweight.dtype == torch.int32
    assert layer.scales.shape == (1, 64)
    assert layer.scales.dtype == torch.bfloat16
    assert layer.qzeros.shape == (1, 4)
    assert layer.qzeros.dtype == torch.int32
    assert not hasattr(layer, "g_idx")
    assert layer.in_features == 64
    assert layer.out_features == 64
    assert layer.params_dtype == torch.bfloat16


def _make_ark_method(monkeypatch, ark: Any = None) -> INCARKLinearMethod:
    class DummyQuantLinear:
        pass

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.inc_ark_ops.get_ark_state",
        lambda: (True, None, ark if ark is not None else object(), DummyQuantLinear),
    )
    return INCARKLinearMethod(make_layer_config())


def test_inc_ark_packed_qweight_reuses_reserved_storage(monkeypatch) -> None:
    method = _make_ark_method(monkeypatch)
    layer = torch.nn.Module()
    buffer = torch.zeros(96, dtype=torch.int8)
    layer.qweight = torch.nn.Parameter(
        buffer[:64].view(torch.int32).view(2, 8), requires_grad=False
    )
    layer.ark_reserved_nbytes = 96
    packed = torch.arange(96, dtype=torch.int8)

    out = method._into_qweight_storage(layer, packed)

    assert out.data_ptr() == buffer.data_ptr()
    torch.testing.assert_close(out, packed)


def test_inc_ark_packed_qweight_not_written_past_unreserved_qweight(
    monkeypatch,
) -> None:
    method = _make_ark_method(monkeypatch)
    layer = torch.nn.Module()
    buffer = torch.zeros(96, dtype=torch.int8)
    layer.qweight = torch.nn.Parameter(
        buffer[:64].view(torch.int32).view(2, 8), requires_grad=False
    )
    packed = torch.arange(96, dtype=torch.int8)

    out = method._into_qweight_storage(layer, packed)

    assert out.data_ptr() == packed.data_ptr()
    assert not buffer.any()


@pytest.mark.skipif(not current_platform.is_xpu(), reason="ARK XPU repack only")
def test_inc_ark_xpu_repack_stays_in_qweight_storage(monkeypatch) -> None:
    ark = pytest.importorskip("auto_round_kernel")
    from auto_round_kernel.qlinear import QuantLinear

    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank",
        lambda: 0,
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.inc_ark_ops.get_ark_state",
        lambda: (True, None, ark, QuantLinear),
    )
    k, n, group_size = 512, 512, 128
    method = INCARKLinearMethod(make_layer_config(group_size=group_size))
    layer = torch.nn.Module()
    with torch.device("xpu"):
        method.create_weights(
            layer=layer,
            input_size_per_partition=k,
            output_partition_sizes=[n],
            input_size=k,
            output_size=n,
            params_dtype=torch.float16,
            weight_loader=lambda *args, **kwargs: None,
        )
    layer.input_size = k
    layer.output_size = n
    layer.bias = None
    torch.manual_seed(0)
    layer.qweight.data.random_(-(2**31), 2**31 - 1)
    layer.scales.data.uniform_(0.001, 0.01)
    layer.qzeros.data.fill_(0x88888888 - 2**32)

    reference = QuantLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        in_features=k,
        out_features=n,
        bias=False,
        weight_dtype=torch.float16,
    ).to("xpu")
    reference.qweight = layer.qweight.detach().clone()
    reference.qzeros = layer.qzeros.detach().clone()
    reference.scales = layer.scales.detach().clone()
    reference.post_init()

    storage_ptr = layer.qweight.untyped_storage().data_ptr()
    assert layer.qweight.untyped_storage().nbytes() == reference.qweight.nbytes

    method.process_weights_after_loading(layer)

    assert layer.qweight.untyped_storage().data_ptr() == storage_ptr
    assert torch.equal(layer.qweight, reference.qweight)


def test_wna16_xpu_falls_back_when_ark_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(current_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.inc_ark_ops.get_ark_state",
        lambda: (False, "missing", None, None),
    )

    method = INCWna16Scheme().get_linear_method(
        make_config(),
        object(),
        "layer",
        make_layer_config(),
    )

    assert isinstance(method, INCLinearMethod)
    assert isinstance(method.scheme, INCXPULinearMethod)


def test_wna16_cpu_gptq_prefers_ark_when_available(monkeypatch) -> None:
    class DummyQuantLinear:
        pass

    monkeypatch.setattr(current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: True)
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.inc_ark_ops.get_ark_state",
        lambda: (True, None, object(), DummyQuantLinear),
    )

    method = INCWna16Scheme().get_linear_method(
        make_config(),
        object(),
        "layer",
        make_layer_config(),
    )

    assert isinstance(method, INCLinearMethod)
    assert isinstance(method.scheme, INCARKLinearMethod)


def test_wna16_cpu_gptq_raises_when_ark_and_marlin_unavailable(
    monkeypatch,
) -> None:
    monkeypatch.setattr(current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: True)
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.inc_ark_ops.get_ark_state",
        lambda: (False, "missing", None, None),
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.inc_wna16_linear.check_marlin_supported",
        lambda *args, **kwargs: False,
    )

    with pytest.raises(NotImplementedError, match="Only 4-bit and 8-bit symmetric"):
        INCWna16Scheme().get_linear_method(
            make_config(),
            object(),
            "layer",
            make_layer_config(),
        )


def test_wna16_linear_gptq_uses_auto_gptq_when_supported(monkeypatch) -> None:
    captured = {}

    class DummyMethod:
        def __init__(self, cfg):
            captured["cfg"] = cfg

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.inc_wna16_linear."
        "check_marlin_supported",
        lambda *args, **kwargs: True,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.auto_gptq.AutoGPTQLinearMethod",
        DummyMethod,
    )

    scheme = INCWNA16LinearScheme(make_layer_config())

    assert isinstance(scheme.linear_method, DummyMethod)
    assert isinstance(captured["cfg"], AutoGPTQConfig)
    assert captured["cfg"].weight_bits == 4
    assert captured["cfg"].group_size == 128
    assert captured["cfg"].is_sym is True


def test_wna16_linear_gptq_unsupported_config_raises() -> None:
    with pytest.raises(NotImplementedError, match="Only 4-bit and 8-bit symmetric"):
        INCWNA16LinearScheme(make_layer_config(sym=False))


def test_inc_get_quant_method_unquantized_linear_returns_unquantized() -> None:
    config = make_config(extra_config={"layer": {"bits": 16}})
    layer = object.__new__(LinearBase)

    method = config.get_quant_method(layer, "layer")

    assert isinstance(method, UnquantizedLinearMethod)


def test_inc_get_quant_method_unquantized_moe_returns_unquantized(
    monkeypatch,
) -> None:
    """Early-exit returns UnquantizedFusedMoEMethod for FusedMoE layers
    when extra_config has bits >= 16."""
    config = make_config(extra_config={"layer": {"bits": 16}})
    layer = object.__new__(RoutedExperts)
    layer.moe_config = None

    class DummyUnquantizedFusedMoEMethod:
        def __init__(self, moe_config) -> None:
            self.moe_config = moe_config

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.inc.UnquantizedFusedMoEMethod",
        DummyUnquantizedFusedMoEMethod,
    )

    method = config.get_quant_method(layer, "layer")

    assert isinstance(method, DummyUnquantizedFusedMoEMethod)
    assert method.moe_config is None


def test_inc_get_quant_method_linear_uses_resolved_scheme(monkeypatch) -> None:
    config = make_config()
    layer = object.__new__(LinearBase)
    sentinel = object()

    class DummyScheme:
        def get_linear_method(self, _config, _layer, _prefix, _layer_config):
            return sentinel

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.factory.resolve_scheme",
        lambda _layer_config: DummyScheme(),
    )

    method = config.get_quant_method(layer, "layer")

    assert method is sentinel


def test_inc_get_quant_method_lm_head_uses_suffix_match(monkeypatch) -> None:
    """lm_head extra_config should apply to fully-qualified prefix."""
    config = make_config(
        extra_config={
            "lm_head": {
                "bits": 4,
                "group_size": 128,
                "sym": True,
            }
        }
    )
    layer = object.__new__(ParallelLMHead)
    sentinel = object()

    class DummyScheme:
        def get_linear_method(self, _config, _layer, _prefix, _layer_config):
            return sentinel

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.factory.resolve_scheme",
        lambda _layer_config: DummyScheme(),
    )

    method = config.get_quant_method(layer, "model.language_model.lm_head")

    assert method is sentinel


def test_inc_get_quant_method_moe_uses_resolved_scheme(monkeypatch) -> None:
    config = make_config()
    layer = object.__new__(RoutedExperts)
    sentinel = object()

    class DummyScheme:
        def get_moe_method(self, _config, _layer, _prefix, _layer_config):
            return sentinel

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.inc.schemes.factory.resolve_scheme",
        lambda _layer_config: DummyScheme(),
    )

    method = config.get_quant_method(layer, "layer")

    assert method is sentinel


def test_resolve_gptq_moe_falls_back_to_moe_wna16(monkeypatch) -> None:
    captured = {}

    class DummyMoeConfig:
        pass

    class DummyLayer:
        moe_config = DummyMoeConfig()

    class DummyBuiltConfig:
        pass

    built_config = DummyBuiltConfig()

    class DummyMethod:
        def __init__(self, cfg, moe):
            captured["cfg"] = cfg
            captured["moe"] = moe

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.utils.marlin_utils."
        "check_moe_marlin_supports_layer",
        lambda *args, **kwargs: False,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.moe_wna16.MoeWNA16Config.from_config",
        lambda cfg: captured.update({"from_config": cfg}) or built_config,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.moe_wna16.MoeWNA16Method",
        DummyMethod,
    )

    layer_config = INCLayerConfig(
        bits=4,
        group_size=128,
        sym=True,
        packing_format="auto_round:auto_gptq",
        backend="auto",
        data_type="int",
        quantized=True,
    )

    inc_wna16_moe.INCWNA16MoEScheme(layer_config)._build_gptq_method(DummyLayer())

    assert captured["from_config"] == {
        "quant_method": "gptq",
        "bits": 4,
        "group_size": 128,
        "sym": True,
        "lm_head": False,
    }
    assert captured["cfg"] is built_config
    assert captured["moe"] is DummyLayer.moe_config


def test_resolve_gptq_moe_uses_auto_gptq_when_supported(monkeypatch) -> None:
    captured = {}

    class DummyMoeConfig:
        pass

    class DummyLayer:
        moe_config = DummyMoeConfig()

    class DummyMethod:
        def __init__(self, cfg, moe):
            captured["cfg"] = cfg
            captured["moe"] = moe

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.utils.marlin_utils."
        "check_moe_marlin_supports_layer",
        lambda *args, **kwargs: True,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.auto_gptq.AutoGPTQMoEMethod",
        DummyMethod,
    )

    inc_wna16_moe.INCWNA16MoEScheme(make_layer_config())._build_gptq_method(
        DummyLayer()
    )

    assert isinstance(captured["cfg"], AutoGPTQConfig)
    assert captured["cfg"].weight_bits == 4
    assert captured["cfg"].group_size == 128
    assert captured["cfg"].is_sym is True
    assert captured["moe"] is DummyLayer.moe_config


def test_resolve_awq_moe_uses_marlin_when_supported(monkeypatch) -> None:
    captured = {}

    class DummyMoeConfig:
        pass

    class DummyLayer:
        moe_config = DummyMoeConfig()

    class DummyMethod:
        def __init__(self, cfg, moe):
            captured["cfg"] = cfg
            captured["moe"] = moe

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.utils.marlin_utils.check_moe_marlin_supports_layer",
        lambda *args, **kwargs: True,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.auto_awq.verify_marlin_supported",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.auto_awq.AutoAWQMoEMethod",
        DummyMethod,
    )

    layer_config = INCLayerConfig(
        bits=4,
        group_size=128,
        sym=False,
        packing_format="auto_round:auto_awq",
        backend="auto",
        data_type="int",
        quantized=True,
    )

    inc_wna16_moe.INCWNA16MoEScheme(layer_config)._build_awq_method(DummyLayer())

    assert captured["cfg"].weight_bits == 4
    assert captured["cfg"].zero_point is True
    assert captured["moe"] is DummyLayer.moe_config


# ---------------------------------------------------------------------------
# Tests for get_layer_config step 4 (fused QKV / packed_modules_mapping)
# ---------------------------------------------------------------------------


class TestGetLayerConfigFusedQKV:
    """Tests for step-4 (fused QKV / packed_modules_mapping) logic.

    Focused on preventing false-positive substring matches.
    """

    def test_exact_fusion_key_match(self):
        """A layer whose name contains 'qkv' maps to its extra_config entry."""
        config = make_config(
            extra_config={
                "model.layers.0.self_attn.qkv_proj": {"bits": 8},
            }
        )
        config.packed_modules_mapping = {
            "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        }
        bits, _, _ = config.get_layer_config(
            DummyLayer(), "model.layers.0.self_attn.qkv_proj"
        )
        assert bits == 8

    def test_false_substring_match_does_not_override(self):
        """Regression test for the false-substring-match bug.

        Scenario (Qwen3.6-35B-A3B VLM):
        - packed_modules_mapping has "qkv" → ["qkv"] (from vision encoder).
        - The GDN text-attention layer is named "in_proj_qkvz".
        - "qkv" is a substring of "in_proj_qkvz", so old code would enter
          step 4 and generate sub_name "in_proj_qkvz" (replacing "qkv" with
          "qkv"). That name is NOT in extra_config, so get_config() falls
          back to the global default (bits=4), even though correct is 16.
        - Fix: skip the fusion key when none of the generated sub_names
          actually exist in extra_config.
        """
        config = make_config(
            extra_config={
                "model.layers.0.in_proj_qkv": {"bits": 16},
                "model.layers.0.in_proj_z": {"bits": 16},
            }
        )
        config.packed_modules_mapping = {
            "qkv": ["qkv"],
        }
        bits, _, _ = config.get_layer_config(
            DummyLayer(), "model.layers.0.in_proj_qkvz"
        )
        # bits should be the global default (4) – no erroneous fusion match
        assert bits == 4

    def test_real_qkv_fusion_key_still_resolves(self):
        """The true "qkv" fusion (vision encoder) still resolves correctly."""
        config = make_config(
            extra_config={
                "vision_model.encoder.layers.0.self_attn.qkv": {"bits": 8},
            }
        )
        config.packed_modules_mapping = {
            "qkv": ["qkv"],
        }
        bits, _, _ = config.get_layer_config(
            DummyLayer(), "vision_model.encoder.layers.0.self_attn.qkv"
        )
        assert bits == 8

    def test_mixed_fp16_and_int4_fused_layer(self):
        """All sub-keys must agree; inconsistent configs raise ValueError."""
        config = make_config(
            extra_config={
                "model.layers.0.self_attn.q_proj": {"bits": 16},
                "model.layers.0.self_attn.k_proj": {"bits": 4},
                "model.layers.0.self_attn.v_proj": {"bits": 4},
            }
        )
        config.packed_modules_mapping = {
            "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        }
        with pytest.raises(ValueError, match="consistent quant config"):
            config.get_layer_config(DummyLayer(), "model.layers.0.self_attn.qkv_proj")

    def test_fusion_triggered_by_regex_configured_sub_name(self):
        """Fusion step 4 is still triggered when sub_names match via regex.

        Ensures the guard does not regress when extra_config uses regex
        patterns instead of exact keys to configure sub-modules.
        """
        config = make_config(
            extra_config={
                r"model\.layers\.\d+\.self_attn\.(q|k|v)_proj": {"bits": 8},
            }
        )
        config.packed_modules_mapping = {
            "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        }
        bits, _, _ = config.get_layer_config(
            DummyLayer(), "model.layers.0.self_attn.qkv_proj"
        )
        assert bits == 8


# ---------------------------------------------------------------------------
# INC XPU w4a8: int4 weights with dynamic per-token int8 activations
#
# The w4a8 path keeps int4 weights but dynamically quantizes activations to
# per-token symmetric int8, so the GEMM stays on the int8 datapath instead of
# upconverting weights to the activation dtype. It is opt-in through
# VLLM_XPU_INC_WNA16_BACKEND because which kernel is fastest depends on the
# device: ARK can use XMX int8 on some XPUs, and the default ("auto")
# preference order is deliberately left unchanged.
#
# The backend-selection tests stub out ARK and the platform; the weight-creation
# tests only need the TP-rank stubs. Both run anywhere. The apply_weights tests
# stub out int4_gemm_w4a8 — what needs guarding there is the calling convention
# (scale dtypes, argument order, weight reuse, batch-size gate), which is where
# this path is easy to get silently wrong, since the kernel accepts bf16 scales
# and returns plausible-looking garbage rather than raising. The ones that cross
# the token threshold reach ``vllm._xpu_ops`` for the activation quantizer, so
# they are XPU-image only; the small-batch fallback test returns before that
# import and must stay unmarked to keep covering the gate off-XPU. The
# end-to-end tests load a real int4 checkpoint and additionally need the op.
# ---------------------------------------------------------------------------

_BACKEND_ENV = "VLLM_XPU_INC_WNA16_BACKEND"
_ARK_STATE = (
    "vllm.model_executor.layers.quantization.inc.schemes.inc_ark_ops.get_ark_state"
)
_QUANT_REF = "vllm._xpu_ops.xpu_ops.dynamic_per_token_int8_quant_ref"

IN_FEATURES = 128
OUT_FEATURES = 64

# auto-round int4/sym/g128 checkpoints, which is what this backend serves. The
# GPTQ- and AWQ-packed variants take different repack branches in
# ``process_weights_after_loading``, so both are worth loading.
E2E_MODELS = [
    pytest.param("OPEA/Qwen2.5-0.5B-Instruct-int4-sym-inc", id="auto_round:auto_gptq"),
    pytest.param(
        "Intel/Qwen2-0.5B-Instruct-int4-sym-AutoRound", id="auto_round:auto_awq"
    ),
]


def _has_xpu_ops() -> bool:
    """True when `vllm._xpu_ops` is importable.

    `apply_weights` imports it for the activation quantizer, and the stubs
    below patch through it, so tests that exercise that path cannot even be set
    up on a build without vllm-xpu-kernels installed.
    """
    if not current_platform.is_xpu():
        return False
    try:
        import vllm._xpu_ops  # noqa: F401
    except ImportError:
        return False
    return True


def _has_w4a8_kernel() -> bool:
    """True when this build can actually run the w4a8 GEMM.

    The op is registered as a side effect of importing `vllm._xpu_ops`, so it
    is not visible on `torch.ops._xpu_C` until that import happens.
    """
    return _has_xpu_ops() and hasattr(torch.ops._xpu_C, "int4_gemm_w4a8")


requires_xpu_ops = pytest.mark.skipif(
    not _has_xpu_ops(),
    reason="needs an XPU image with vllm._xpu_ops available",
)

requires_w4a8_kernel = pytest.mark.skipif(
    not _has_w4a8_kernel(),
    reason="needs an XPU with the int4_gemm_w4a8 op",
)


def _fake_xpu(monkeypatch, ark_available: bool = True) -> None:
    class DummyQuantLinear:
        pass

    monkeypatch.setattr(current_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(
        _ARK_STATE,
        lambda: (
            (True, None, object(), DummyQuantLinear)
            if ark_available
            else (False, "missing", None, None)
        ),
    )


def _with_w4a8_kernel(monkeypatch) -> None:
    """Present the op so the w4a8 support check passes off-XPU."""

    class FakeOps:
        int4_gemm_w4a8 = object()

    monkeypatch.setattr(torch.ops, "_xpu_C", FakeOps, raising=False)


def _dispatch(layer_config=None):
    return INCWna16Scheme().get_linear_method(
        make_config(), object(), "layer", layer_config or make_layer_config()
    )


@pytest.fixture
def single_tp_rank(monkeypatch):
    """Parameter creation reads the TP rank/size; there is no distributed init."""
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank",
        lambda: 0,
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size",
        lambda: 1,
    )


def _create_weights(
    method,
    input_size_per_partition: int = IN_FEATURES,
    output_partition_sizes: list[int] | None = None,
) -> torch.nn.Module:
    class DummyLayer(torch.nn.Module):
        pass

    layer = DummyLayer()
    output_partition_sizes = (
        [OUT_FEATURES] if output_partition_sizes is None else output_partition_sizes
    )
    method.create_weights(
        layer=layer,
        input_size_per_partition=input_size_per_partition,
        output_partition_sizes=output_partition_sizes,
        input_size=input_size_per_partition,
        output_size=sum(output_partition_sizes),
        params_dtype=torch.bfloat16,
        weight_loader=lambda *args, **kwargs: None,
    )
    return layer


@pytest.fixture
def w4a8_layer(single_tp_rank):
    """A w4a8 method plus a layer whose weights are created but not processed."""
    method = INCXPUW4A8LinearMethod(make_layer_config())
    return method, _create_weights(method)


def _stub_quant(monkeypatch, captured=None):
    def fake_quant(x, use_sym, bits):
        if captured is not None:
            captured["quant_args"] = (tuple(x.shape), use_sym, bits)
        m, k = x.shape
        return (
            torch.zeros(m, k, dtype=torch.int8),
            torch.ones(m, 1, dtype=x.dtype),
            torch.zeros(m, 1, dtype=torch.int32),
        )

    monkeypatch.setattr(_QUANT_REF, fake_quant, raising=False)


def _stub_gemm(monkeypatch, captured=None):
    def fake_gemm(*args):
        if captured is not None:
            captured["gemm_args"] = args
        # The real kernel always emits float16, whatever the model dtype.
        return torch.zeros(args[0].shape[0], OUT_FEATURES, dtype=torch.float16)

    monkeypatch.setattr(torch.ops._xpu_C, "int4_gemm_w4a8", fake_gemm, raising=False)


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------


def test_default_backend_keeps_ark_preference(monkeypatch) -> None:
    """The "auto" default must not change upstream behaviour.

    ARK still wins whenever it is importable.
    """
    monkeypatch.delenv(_BACKEND_ENV, raising=False)
    _fake_xpu(monkeypatch, ark_available=True)
    _with_w4a8_kernel(monkeypatch)

    method = _dispatch()

    assert isinstance(method, INCLinearMethod)
    assert isinstance(method.scheme, INCARKLinearMethod)


def test_w4a8_backend_overrides_available_ark(monkeypatch) -> None:
    """An explicit request wins even though ARK would otherwise be chosen."""
    monkeypatch.setenv(_BACKEND_ENV, "w4a8")
    _fake_xpu(monkeypatch, ark_available=True)
    _with_w4a8_kernel(monkeypatch)

    method = _dispatch()

    assert isinstance(method.scheme, INCXPUW4A8LinearMethod)
    assert not isinstance(method.scheme, INCARKLinearMethod)
    # w4a8 subclasses w4a16 so it can fall back for small batches.
    assert isinstance(method.scheme, INCXPULinearMethod)


def test_w4a16_backend_overrides_available_ark(monkeypatch) -> None:
    monkeypatch.setenv(_BACKEND_ENV, "w4a16")
    _fake_xpu(monkeypatch, ark_available=True)

    method = _dispatch()

    assert isinstance(method.scheme, INCXPULinearMethod)
    assert not isinstance(method.scheme, INCXPUW4A8LinearMethod)
    assert not isinstance(method.scheme, INCARKLinearMethod)


def test_ark_backend_requested_but_unavailable_raises(monkeypatch) -> None:
    """Explicitly asking for ARK must fail loudly, not fall back silently."""
    monkeypatch.setenv(_BACKEND_ENV, "ark")
    _fake_xpu(monkeypatch, ark_available=False)

    with pytest.raises(NotImplementedError, match="auto_round_kernel is unavailable"):
        _dispatch()


@pytest.mark.parametrize("backend", ["w4a16", "w4a8"])
def test_onednn_backends_reject_int2(monkeypatch, backend) -> None:
    """The oneDNN int4 GEMMs cannot serve int2; ARK is the only int2 path."""
    monkeypatch.setenv(_BACKEND_ENV, backend)
    _fake_xpu(monkeypatch, ark_available=True)
    _with_w4a8_kernel(monkeypatch)

    with pytest.raises(NotImplementedError, match="only supports int4"):
        _dispatch(make_layer_config(bits=2))


@pytest.mark.parametrize("group_size", [48, -1, 0])
def test_w4a8_rejects_unaligned_group_size(monkeypatch, group_size) -> None:
    """The kernel needs a group size that is a positive multiple of 32."""
    monkeypatch.setenv(_BACKEND_ENV, "w4a8")
    _fake_xpu(monkeypatch, ark_available=True)
    _with_w4a8_kernel(monkeypatch)

    with pytest.raises(NotImplementedError, match="multiple of 32"):
        _dispatch(make_layer_config(group_size=group_size))


@pytest.mark.parametrize("group_size", [128, 64, 32])
def test_w4a8_accepts_aligned_group_size(monkeypatch, group_size) -> None:
    monkeypatch.setenv(_BACKEND_ENV, "w4a8")
    _fake_xpu(monkeypatch, ark_available=True)
    _with_w4a8_kernel(monkeypatch)

    method = _dispatch(make_layer_config(group_size=group_size))

    assert isinstance(method.scheme, INCXPUW4A8LinearMethod)


def test_w4a8_requires_the_kernel(monkeypatch) -> None:
    """Older vllm-xpu-kernels builds lack the op entirely."""
    monkeypatch.setenv(_BACKEND_ENV, "w4a8")
    _fake_xpu(monkeypatch, ark_available=True)

    class FakeOpsNoW4A8:
        pass

    monkeypatch.setattr(torch.ops, "_xpu_C", FakeOpsNoW4A8, raising=False)

    with pytest.raises(NotImplementedError, match="int4_gemm_w4a8"):
        _dispatch()


def test_invalid_backend_value_raises(monkeypatch) -> None:
    import vllm.envs as envs

    monkeypatch.setenv(_BACKEND_ENV, "onednn")
    with pytest.raises(ValueError, match=_BACKEND_ENV):
        _ = envs.VLLM_XPU_INC_WNA16_BACKEND


# ---------------------------------------------------------------------------
# Partition shape
# ---------------------------------------------------------------------------
#
# ``XPUW4A8IntLinearKernel.can_implement`` rejects partition shapes whose in/out
# dims are not multiples of 8, but that check is unreachable from the INC path:
# the shapes only exist once ``create_weights`` is called, well after backend
# selection. Unaligned dims must not reach the kernel — the int4 packing divides
# both dims by 8, so an unaligned size is silently truncated into a weight tensor
# that is too small rather than rejected.


def test_rejects_unaligned_input_partition(single_tp_rank) -> None:
    method = INCXPUW4A8LinearMethod(make_layer_config(group_size=32))

    with pytest.raises(NotImplementedError, match=r"multiples of 8.*input=132"):
        _create_weights(method, input_size_per_partition=132)


def test_rejects_unaligned_output_partition(single_tp_rank) -> None:
    method = INCXPUW4A8LinearMethod(make_layer_config())

    with pytest.raises(NotImplementedError, match=r"multiples of 8.*output=60"):
        _create_weights(method, output_partition_sizes=[60])


def test_rejects_unaligned_sum_of_output_partitions(single_tp_rank) -> None:
    """A fused QKV/MLP layer is only as aligned as the sum of its shards."""
    method = INCXPUW4A8LinearMethod(make_layer_config())

    with pytest.raises(NotImplementedError, match=r"multiples of 8.*output=76"):
        _create_weights(method, output_partition_sizes=[OUT_FEATURES, 12])


def test_reports_both_unaligned_dims(single_tp_rank) -> None:
    """The message names every offending dim, not just the first."""
    method = INCXPUW4A8LinearMethod(make_layer_config(group_size=32))

    with pytest.raises(NotImplementedError) as excinfo:
        _create_weights(
            method, input_size_per_partition=132, output_partition_sizes=[60]
        )

    assert "input=132" in str(excinfo.value)
    assert "output=60" in str(excinfo.value)


def test_accepts_aligned_partition_shape(single_tp_rank) -> None:
    """Multiples of 8 that are not powers of two are still fine."""
    method = INCXPUW4A8LinearMethod(make_layer_config(group_size=32))

    layer = _create_weights(
        method, input_size_per_partition=96, output_partition_sizes=[24, 48]
    )

    assert layer.qweight.shape == (96 // 8, 72)


def test_w4a16_accepts_unaligned_partition_shape(single_tp_rank) -> None:
    """The constraint is a w4a8 kernel requirement; w4a16 must stay unaffected."""
    method = INCXPULinearMethod(make_layer_config(group_size=32))

    layer = _create_weights(method, output_partition_sizes=[60])

    assert layer.scales.shape[1] == 60


# ---------------------------------------------------------------------------
# Weight processing
# ---------------------------------------------------------------------------


def test_keeps_fp16_scales(w4a8_layer) -> None:
    """The kernel reads scales as fp16 regardless of activation dtype.

    Passing bf16 scales does not raise — it silently returns wrong results — so
    an fp16 copy must exist, while the bf16 `scales` survive for the
    small-batch w4a16 fallback.
    """
    method, layer = w4a8_layer
    layer.scales.data.fill_(0.125)  # exactly representable in both dtypes

    method.process_weights_after_loading(layer)

    assert layer.scales_fp16.dtype is torch.float16
    assert layer.scales_fp16.shape == layer.scales.shape
    assert torch.equal(layer.scales_fp16.data.float(), layer.scales.data.float())
    # The w4a16 fallback still needs the original activation-dtype scales.
    assert layer.scales.dtype is torch.bfloat16


def test_reuses_w4a16_weight_layout(w4a8_layer) -> None:
    """w4a8 and w4a16 accept bit-identical weights, so there is no repacking."""
    method, layer = w4a8_layer
    qweight_before = layer.qweight.data.clone()

    method.process_weights_after_loading(layer)

    assert layer.qweight.dtype is torch.int32
    assert layer.qweight.shape == (IN_FEATURES // 8, OUT_FEATURES)
    assert torch.equal(layer.qweight.data, qweight_before)
    # Symmetric int4: the zero point is the constant 8, as for w4a16.
    assert layer.qzeros.dtype is torch.int8
    assert layer.qzeros.tolist() == [8]


# ---------------------------------------------------------------------------
# apply_weights
# ---------------------------------------------------------------------------


def test_falls_back_to_w4a16_for_small_batches(monkeypatch, w4a8_layer) -> None:
    """Below the token threshold, per-token quant overhead dominates."""
    method, layer = w4a8_layer
    method.process_weights_after_loading(layer)

    calls = []

    def record_fallback(self, layer, x, bias=None):
        calls.append(tuple(x.shape))
        return torch.zeros(x.shape[:-1] + (OUT_FEATURES,), dtype=x.dtype)

    monkeypatch.setattr(INCXPULinearMethod, "apply_weights", record_fallback)
    monkeypatch.setattr(
        torch.ops._xpu_C,
        "int4_gemm_w4a8",
        lambda *args: pytest.fail("small batches must not call the w4a8 kernel"),
        raising=False,
    )

    tokens = method._MIN_TOKENS_FOR_INT8 - 1
    x = torch.zeros(tokens, IN_FEATURES, dtype=torch.bfloat16)
    out = method.apply_weights(layer, x)

    assert calls == [(tokens, IN_FEATURES)]
    assert out.shape == (tokens, OUT_FEATURES)


@requires_xpu_ops
def test_calls_kernel_at_threshold(monkeypatch, w4a8_layer) -> None:
    """At/above the threshold, activations are int8-quantized per token."""
    method, layer = w4a8_layer
    method.process_weights_after_loading(layer)

    monkeypatch.setattr(
        INCXPULinearMethod,
        "apply_weights",
        lambda self, layer, x, bias=None: pytest.fail(
            "large batches must not take the w4a16 fallback"
        ),
    )
    captured: dict[str, tuple] = {}
    _stub_quant(monkeypatch, captured)
    _stub_gemm(monkeypatch, captured)

    tokens = method._MIN_TOKENS_FOR_INT8
    x = torch.zeros(tokens, IN_FEATURES, dtype=torch.bfloat16)
    out = method.apply_weights(layer, x)

    # Symmetric 8-bit per-token quantization over the flattened activations.
    assert captured["quant_args"] == ((tokens, IN_FEATURES), True, 8)

    (
        quant_x,
        x_scale,
        x_zero,
        qweight,
        w_scale,
        w_zp,
        group_size,
        group_idx,
        bias,
    ) = captured["gemm_args"]
    assert quant_x.dtype is torch.int8
    # Both scales must reach the kernel as fp16, whatever the model dtype.
    assert x_scale.dtype is torch.float16
    assert w_scale.dtype is torch.float16
    assert w_scale is layer.scales_fp16
    assert x_zero.dtype is torch.int32
    assert qweight is layer.qweight
    assert w_zp is layer.qzeros
    assert group_size == 128
    assert group_idx is None
    assert bias is None

    # The kernel emits fp16; the result is cast back to the activation dtype.
    assert out.dtype is torch.bfloat16
    assert out.shape == (tokens, OUT_FEATURES)


@requires_xpu_ops
@pytest.mark.parametrize("act_dtype", [torch.bfloat16, torch.float16])
def test_scales_are_fp16_for_any_activation_dtype(
    monkeypatch, w4a8_layer, act_dtype
) -> None:
    """fp16 scales are required for bf16 *and* fp16 activations alike."""
    method, layer = w4a8_layer
    layer.scales.data = layer.scales.data.to(act_dtype)
    method.process_weights_after_loading(layer)

    captured: dict[str, tuple] = {}
    _stub_quant(monkeypatch, captured)
    _stub_gemm(monkeypatch, captured)

    x = torch.zeros(method._MIN_TOKENS_FOR_INT8, IN_FEATURES, dtype=act_dtype)
    out = method.apply_weights(layer, x)

    assert captured["gemm_args"][1].dtype is torch.float16
    assert captured["gemm_args"][4].dtype is torch.float16
    assert out.dtype is act_dtype


@requires_xpu_ops
def test_forwards_bias_to_kernel(monkeypatch, w4a8_layer) -> None:
    """Bias is applied by the kernel, not added afterwards."""
    method, layer = w4a8_layer
    method.process_weights_after_loading(layer)

    captured: dict[str, tuple] = {}
    _stub_quant(monkeypatch)
    _stub_gemm(monkeypatch, captured)

    bias = torch.zeros(OUT_FEATURES, dtype=torch.bfloat16)
    x = torch.zeros(method._MIN_TOKENS_FOR_INT8, IN_FEATURES, dtype=torch.bfloat16)
    method.apply_weights(layer, x, bias)

    assert captured["gemm_args"][8] is bias


@requires_xpu_ops
def test_preserves_leading_dims(monkeypatch, w4a8_layer) -> None:
    """3D activations must round-trip through the flatten/reshape."""
    method, layer = w4a8_layer
    method.process_weights_after_loading(layer)

    _stub_quant(monkeypatch)
    _stub_gemm(monkeypatch)

    tokens = method._MIN_TOKENS_FOR_INT8
    x = torch.zeros(4, tokens, IN_FEATURES, dtype=torch.bfloat16)
    out = method.apply_weights(layer, x)

    assert out.shape == (4, tokens, OUT_FEATURES)
    assert out.dtype is torch.bfloat16


@requires_xpu_ops
def test_batch_gate_uses_flattened_token_count(monkeypatch, w4a8_layer) -> None:
    """The gate counts total tokens, not the leading dimension."""
    method, layer = w4a8_layer
    method.process_weights_after_loading(layer)

    monkeypatch.setattr(
        INCXPULinearMethod,
        "apply_weights",
        lambda self, layer, x, bias=None: pytest.fail(
            "flattened token count is at the threshold; must use w4a8"
        ),
    )
    _stub_quant(monkeypatch)
    _stub_gemm(monkeypatch)

    tokens = method._MIN_TOKENS_FOR_INT8
    # Each leading slice is below the threshold, but 4 * (tokens // 4) is not.
    x = torch.zeros(4, tokens // 4, IN_FEATURES, dtype=torch.bfloat16)
    out = method.apply_weights(layer, x)

    assert out.shape == (4, tokens // 4, OUT_FEATURES)


# ---------------------------------------------------------------------------
# End to end on real weights
# ---------------------------------------------------------------------------


@requires_w4a8_kernel
@pytest.mark.parametrize("model", E2E_MODELS)
def test_e2e_generates_with_real_weights(vllm_runner, monkeypatch, model) -> None:
    """The whole path — real int4 checkpoint, real kernel, real output.

    The stubbed tests above cannot catch a wrong-but-plausible calling
    convention, because the fake kernel accepts anything. Greedy decoding of a
    factual prompt does: wrongly set scales or a bad weight layout turn the
    answer into noise rather than raising.
    """
    monkeypatch.setenv(_BACKEND_ENV, "w4a8")

    with vllm_runner(
        model, max_model_len=512, enforce_eager=True, gpu_memory_utilization=0.55
    ) as vllm_model:
        out = vllm_model.generate_greedy(["The capital of France is"], max_tokens=8)

    assert "Paris" in out[0][1]


@requires_w4a8_kernel
def test_e2e_selects_w4a8_for_every_linear(vllm_runner, monkeypatch) -> None:
    """Guard against the validation silently becoming dead code.

    If backend selection stopped routing here, the generation test above would
    still pass on the w4a16 path, so assert the method is actually in use and
    that every partition shape it accepted honours the alignment rule.
    """
    monkeypatch.setenv(_BACKEND_ENV, "w4a8")
    # apply_model pickles the closure below.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    with vllm_runner(
        E2E_MODELS[0].values[0],
        max_model_len=512,
        enforce_eager=True,
        gpu_memory_utilization=0.55,
    ) as vllm_model:

        def check_model(model):
            shapes = []
            for module in model.modules():
                scheme = getattr(getattr(module, "quant_method", None), "scheme", None)
                if isinstance(scheme, INCXPUW4A8LinearMethod):
                    # qweight is the packed [in // 8, out] layout.
                    packed_in, out = module.qweight.shape
                    shapes.append((packed_in * 8, out))

            assert shapes, "no linear layer used the w4a8 method"
            assert all(i % 8 == 0 and o % 8 == 0 for i, o in shapes), shapes

        vllm_model.apply_model(check_model)
