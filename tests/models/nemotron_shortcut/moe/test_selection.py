# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How Nemotron Shortcut picks its experts and communication backends.

Every path must end in an experts class that applies the clamp: a generic
ReLU² backend would run and silently drop it.
"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.config import ModelConfig, ParallelConfig, VllmConfig
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.models.nemotron_shortcut.nvidia.moe import experts as moe_experts
from vllm.models.nemotron_shortcut.nvidia.moe import flashinfer as moe_flashinfer
from vllm.models.nemotron_shortcut.nvidia.moe.clamped_experts import (
    NemotronShortcutFusedTritonExperts,
)
from vllm.models.nemotron_shortcut.nvidia.moe.config import NemotronShortcutMoEConfig

from ..utils import make_config, save_checkpoint_config


@pytest.mark.parametrize("quantization", [None, "modelopt_fp4"])
@pytest.mark.parametrize(
    "backend", ["auto", "flashinfer_nvlink_one_sided", "deepep_high_throughput"]
)
def test_model_communication_restriction(tmp_path, quantization, backend):
    """BF16 and NVFP4 default to AG/RS without rewriting explicit choices."""
    save_checkpoint_config(tmp_path, make_config(), image_token_id=127)
    overrides = {}
    if quantization is not None:
        overrides["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "exclude_modules": [],
            "group_size": 16,
        }
    config = VllmConfig(
        model_config=ModelConfig(
            str(tmp_path),
            trust_remote_code=True,
            dtype="bfloat16",
            hf_overrides=overrides,
        ),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            all2all_backend=backend,
            distributed_executor_backend="mp",
        ),
    )
    assert config.model_config.quantization == quantization
    expected = "allgather_reducescatter" if backend == "auto" else backend
    assert config.parallel_config.all2all_backend == expected


def _moe_config(**overrides) -> NemotronShortcutMoEConfig:
    values = dict(
        num_experts=64,
        experts_per_token=4,
        hidden_dim=256,
        intermediate_size=1024,
        num_local_experts=64,
        num_logical_experts=64,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.RELU2_NO_MUL,
        activation_clamp_value=4.0,
        in_dtype=torch.bfloat16,
        device="cpu",
        routing_method=RoutingMethodType.TopK,
        moe_backend="triton",
    )
    values.update(overrides)
    return NemotronShortcutMoEConfig(**values)


def _supported(monkeypatch, cls, supported: bool = True) -> None:
    monkeypatch.setattr(cls, "_supports_current_device", lambda: supported)


@pytest.mark.parametrize(
    "override",
    [
        {"pcp_size": 2},
        {"sp_size": 2},
        {"enable_eplb": True},
        {"all2all_backend": "deepep_low_latency"},
        {"all2all_backend": "flashinfer_nvlink_one_sided"},
        {"placement": "round_robin"},
    ],
)
def test_expert_parallel_rejects_dispatching_tokens(override):
    """The experts run every token, so EP must not redistribute tokens. Only
    the NVFP4 experts take the one-sided all-to-all, not these BF16 ones."""
    options = dict(
        use_ep=True,
        dp_size=1,
        pcp_size=1,
        sp_size=1,
        enable_eplb=False,
        all2all_backend="allgather_reducescatter",
        placement="linear",
    )
    options.update(override)
    layer = SimpleNamespace(expert_placement_strategy=options.pop("placement"))
    options["is_sequence_parallel"] = override.get("sp_size", 1) != 1
    config = SimpleNamespace(moe_parallel_config=SimpleNamespace(**options))
    with pytest.raises(NotImplementedError):
        moe_experts.NemotronShortcutRoutedExperts._get_quant_method(
            layer, "test", None, config
        )


def test_mixed_precision_resolves_each_expert_group(monkeypatch):
    """One checkpoint may mix NVFP4 experts, MXFP8 experts and BF16 experts."""
    quant = moe_experts.ModelOptMixedPrecisionConfig.from_config(
        {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.language_model.layers.0.moe.experts": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                },
                "model.language_model.layers.1.moe.experts": {"quant_algo": "MXFP8"},
                "lm_head": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
            },
        }
    )
    monkeypatch.setattr(moe_experts.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        moe_experts.current_platform, "has_device_capability", lambda _: True
    )
    config = _moe_config()
    for index, name, args in (
        (0, "NemotronShortcutModelOptNvFp4MoEMethod", (quant.nvfp4_config, config)),  # type: ignore[attr-defined]
        (1, "NemotronShortcutModelOptMxfp8MoEMethod", (config,)),
        (2, "NemotronShortcutMoEMethod", (config,)),
    ):
        factory = Mock()
        monkeypatch.setattr(moe_experts, name, factory)
        result = moe_experts.NemotronShortcutRoutedExperts._get_quant_method(
            SimpleNamespace(),
            f"language_model.model.layers.{index}.moe.experts",
            quant,
            config,
        )
        assert result is factory.return_value
        factory.assert_called_once_with(*args)


@pytest.mark.parametrize("flashinfer", [False, True])
def test_unquantized_experts_prefer_flashinfer(monkeypatch, flashinfer):
    _supported(
        monkeypatch, moe_flashinfer.NemotronShortcutFlashInferExperts, flashinfer
    )
    method = moe_experts.NemotronShortcutMoEMethod(_moe_config(moe_backend="auto"))
    expected = (
        moe_flashinfer.NemotronShortcutFlashInferExperts
        if flashinfer
        else moe_experts.NemotronShortcutTritonExperts
    )
    assert method.moe_kernel is not None
    assert type(method.moe_kernel.fused_experts) is expected


def test_lora_unquantized_experts_use_fused_triton(monkeypatch):
    """MoE LoRA runs on vLLM's fused Triton experts, even where FlashInfer is
    supported."""
    _supported(monkeypatch, moe_flashinfer.NemotronShortcutFlashInferExperts)
    config = _moe_config(moe_backend="auto", is_lora_enabled=True)
    method = moe_experts.NemotronShortcutMoEMethod(config)
    assert method.moe_kernel is not None
    assert type(method.moe_kernel.fused_experts) is NemotronShortcutFusedTritonExperts


@pytest.mark.parametrize("clamp", [None, 4.0])
def test_fused_triton_experts_apply_the_clamp(clamp):
    experts = NemotronShortcutFusedTritonExperts(
        _moe_config(activation_clamp_value=clamp), FusedMoEQuantConfig.make()
    )
    x = torch.randn(64, 32, dtype=torch.bfloat16) * 8
    out = torch.empty_like(x)
    experts.activation(MoEActivation.RELU2_NO_MUL, out, x)
    expected = x.float() if clamp is None else clamp * torch.tanh(x.float() / clamp)
    expected = torch.relu(expected.to(x.dtype).float()).square().to(x.dtype)
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize(
    "backend,cute_dsl,expected",
    [
        ("auto", True, "cute_dsl"),
        ("auto", False, "triton"),
        ("triton", True, "triton"),
        ("flashinfer_cutedsl", False, "CuTe-DSL MXFP8 experts are unavailable"),
        ("marlin", True, "does not implement"),
        ("flashinfer_trtllm", True, "does not implement"),
    ],
)
def test_mxfp8_experts_selection(monkeypatch, backend, cute_dsl, expected):
    """Only backends that apply the clamp are chosen; the others are refused."""
    _supported(
        monkeypatch, moe_flashinfer.NemotronShortcutCuteDslMxfp8Experts, cute_dsl
    )
    _supported(monkeypatch, moe_experts.NemotronShortcutMxfp8TritonExperts)
    config = _moe_config(moe_backend=backend)
    classes = {
        "cute_dsl": moe_flashinfer.NemotronShortcutCuteDslMxfp8Experts,
        "triton": moe_experts.NemotronShortcutMxfp8TritonExperts,
    }
    if expected not in classes:
        with pytest.raises(ValueError, match=expected):
            moe_experts.select_mxfp8_experts(config)
        return
    assert moe_experts.select_mxfp8_experts(config) is classes[expected]


@pytest.mark.parametrize(
    "num_experts,size,rank,local,offset",
    [
        (64, 2, 1, 32, 32),
        (10, 3, 0, 4, 0),
        (10, 3, 1, 3, 4),
        (10, 3, 2, 3, 7),
        (10, 3, 1, 4, None),
        (2, 3, 0, 1, None),
    ],
)
def test_flashinfer_linear_expert_partitions(
    monkeypatch, num_experts, size, rank, local, offset
):
    monkeypatch.setattr(moe_flashinfer, "has_cute_dsl_options", lambda *_: True)
    parallel = replace(
        FusedMoEParallelConfig.make_no_parallel(),
        use_ep=True,
        ep_size=size,
        ep_rank=rank,
        dp_size=size,
        dp_rank=rank,
    )
    config = _moe_config(
        num_experts=num_experts,
        num_logical_experts=num_experts,
        experts_per_token=2,
        num_local_experts=local,
        moe_parallel_config=parallel,
    )
    quant = FusedMoEQuantConfig.make(quant_dtype="nvfp4")
    if offset is None:
        with pytest.raises(NotImplementedError, match="nonempty linear"):
            moe_flashinfer.NemotronShortcutCuteDslNvFp4Experts(config, quant)
        return
    experts = moe_flashinfer.NemotronShortcutCuteDslNvFp4Experts(config, quant)
    assert experts.local_expert_offset == offset
    assert experts.clamp == 4.0

    unquantized = FusedMoEQuantConfig.make()
    mxfp8 = moe_flashinfer.NemotronShortcutCuteDslMxfp8Experts(config, unquantized)
    bf16 = moe_flashinfer.NemotronShortcutFlashInferExperts(config, unquantized)
    assert mxfp8.local_expert_offset == offset
    assert rank * local + bf16._expert_id_shift == offset


@pytest.mark.parametrize(
    "backend,accepted",
    [
        ("allgather_reducescatter", True),
        ("flashinfer_nvlink_one_sided", True),
        ("deepep_high_throughput", False),
    ],
)
def test_nvfp4_experts_take_tokens_with_global_routes(monkeypatch, backend, accepted):
    """The NVFP4 experts compute each received token's routes into the local
    expert interval, so they accept the dispatchers that deliver tokens with
    their global routes and refuse the others."""
    monkeypatch.setattr(moe_flashinfer, "has_cute_dsl_options", lambda *_: True)
    parallel = replace(
        FusedMoEParallelConfig.make_no_parallel(),
        use_ep=True,
        ep_size=2,
        ep_rank=1,
        dp_size=2,
        dp_rank=1,
        all2all_backend=backend,
    )
    config = _moe_config(
        experts_per_token=2, num_local_experts=32, moe_parallel_config=parallel
    )
    quant = FusedMoEQuantConfig.make(quant_dtype="nvfp4")
    if accepted:
        moe_flashinfer.NemotronShortcutCuteDslNvFp4Experts(config, quant)
        return
    with pytest.raises(NotImplementedError, match="flashinfer_nvlink_one_sided"):
        moe_flashinfer.NemotronShortcutCuteDslNvFp4Experts(config, quant)


def test_experts_claim_only_the_non_gated_relu2():
    for cls in (
        moe_experts.NemotronShortcutTritonExperts,
        moe_experts.NemotronShortcutMxfp8TritonExperts,
        moe_flashinfer.NemotronShortcutFlashInferExperts,
        moe_flashinfer.NemotronShortcutCuteDslMxfp8Experts,
    ):
        assert cls._supports_activation(MoEActivation.RELU2_NO_MUL)
        assert not cls._supports_activation(MoEActivation.SILU)


def _flashinfer_experts(monkeypatch, sizing):
    """Replace FlashInfer workspace sizing for the CPU test."""
    fused_moe = pytest.importorskip("flashinfer.fused_moe")
    monkeypatch.setattr(fused_moe, "cutlass_fused_moe_workspace_size", sizing)
    monkeypatch.setattr(
        moe_flashinfer,
        "_activation_type",
        lambda: SimpleNamespace(ClampedRelu2="clamped_relu2"),
    )
    monkeypatch.setattr(moe_flashinfer, "_cutlass_workspaces", {})
    config = _moe_config(max_num_tokens=96, num_local_experts=8)
    return moe_flashinfer.NemotronShortcutFlashInferExperts(
        config, FusedMoEQuantConfig.make()
    )


# [local experts, hidden, intermediate], as FlashInfer's FC2 takes it.
_W2_SHAPE = (8, 256, 1024)


@pytest.mark.parametrize("chunk_size", [0, 2, 5, 10])
def test_flashinfer_experts_split_batches_past_the_chunk_size(
    monkeypatch, default_vllm_config, chunk_size
):
    """Each chunk reuses the same workspace, including the final partial chunk."""
    default_vllm_config.additional_config = {"cutlass_moe_chunk_size": chunk_size}
    sizing = Mock(return_value=4096)
    experts = _flashinfer_experts(monkeypatch, sizing)
    fused_moe = Mock()
    monkeypatch.setattr(moe_flashinfer, "flashinfer_cutlass_fused_moe", fused_moe)
    w2 = torch.empty(_W2_SHAPE, dtype=torch.bfloat16)
    output = torch.empty(5, 256, dtype=torch.bfloat16)
    x = torch.randn_like(output)
    weights = torch.rand(5, 4)
    ids = torch.arange(weights.numel(), dtype=torch.int32).view_as(weights) % 8
    experts.apply(
        output=output,
        hidden_states=x,
        w1=torch.empty(8, 1024, 256, dtype=torch.bfloat16),
        w2=w2,
        topk_weights=weights,
        topk_ids=ids,
        activation=MoEActivation.RELU2_NO_MUL,
        global_num_experts=8,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=None,
        workspace2=None,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    assert sizing.call_args.args[0] == (chunk_size or 96)
    workspace = moe_flashinfer._cutlass_workspaces[(w2.device, 4096)]
    calls = [call.kwargs for call in fused_moe.call_args_list]
    sizes = [2, 2, 1] if chunk_size == 2 else [5]
    assert [call["input"].size(0) for call in calls] == sizes
    start = 0
    for call, size in zip(calls, sizes, strict=True):
        rows = slice(start, start + size)
        assert call["workspace_buffer"] is workspace
        assert torch.equal(call["input"], x[rows])
        assert torch.equal(call["token_selected_experts"], ids[rows])
        assert torch.equal(call["token_final_scales"], weights[rows])
        assert call["output"].data_ptr() == output[rows].data_ptr()
        assert call["output"].shape == output[rows].shape
        start += size
