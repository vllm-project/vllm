# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deployment policy for the Muse Spark post-expert-norm MoE (CPU only)."""

import pytest
import torch

from vllm.config import LoRAConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.models.muse_spark.common.moe import configure_expert_lora
from vllm.models.muse_spark.nvidia.muse_moe_runner import (
    MuseSparkMoEConfig,
    MuseSparkUnquantizedFusedMoE,
    _validate_quantized_route_major_deployment,
    _validate_route_major_deployment,
    needs_pre_norm_all_reduce,
    validate_deployment,
)


def _moe_config(
    *,
    is_lora_enabled: bool = False,
    tp_size: int = 1,
    ep_size: int = 1,
    dp_size: int = 1,
    sp_size: int = 1,
    enable_eplb: bool = False,
    routing_method: RoutingMethodType = RoutingMethodType.MiniMax2,
    skip_final_all_reduce: bool = False,
) -> FusedMoEConfig:
    parallel_config = FusedMoEParallelConfig(
        tp_size=tp_size,
        pcp_size=1,
        dp_size=dp_size,
        ep_size=ep_size,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=sp_size,
        use_ep=ep_size > 1,
        all2all_backend="allgather_reducescatter",
        enable_eplb=enable_eplb,
    )
    return MuseSparkMoEConfig(
        is_lora_enabled=is_lora_enabled,
        num_experts=32,
        experts_per_token=8,
        hidden_dim=2048,
        intermediate_size=1024,
        num_local_experts=32 // ep_size,
        num_logical_experts=32,
        moe_parallel_config=parallel_config,
        in_dtype=torch.bfloat16,
        max_num_tokens=64,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=routing_method,
        skip_final_all_reduce=skip_final_all_reduce,
    )


@pytest.mark.parametrize(
    "kwargs,expect_pre",
    [
        # TP shards the intermediate dim, so GEMM2 rows are partial sums and
        # must be summed *before* the row-wise norm.
        ({"tp_size": 8}, True),
        # EP leaves every expert whole on its owning rank, so the ranks hold
        # disjoint addends, summed after the norm by the runner's all-reduce...
        ({"ep_size": 8}, False),
        # ...or, with DP+EP, by the prepare/finalize combine.
        ({"ep_size": 8, "dp_size": 2, "sp_size": 4}, False),
        ({"ep_size": 8, "dp_size": 2}, False),
        ({}, False),
    ],
)
def test_supported_deployments_reduce_only_before_the_norm(kwargs, expect_pre):
    """The finalizer's only collective is the pre-norm TP all-reduce.

    Under EP, DP ranks call it with different token counts, so any other
    collective would hang.
    """
    config = _moe_config(**kwargs)
    validate_deployment(config, kernel_routes=True)
    assert needs_pre_norm_all_reduce(config) is expect_pre


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({"routing_method": RoutingMethodType.Unspecified}, "MiniMax2"),
        ({"routing_method": RoutingMethodType.DeepSeekV3}, "MiniMax2"),
        ({"enable_eplb": True}, "EPLB"),
        # Sequence parallel without an all2all combine has nothing to fold
        # the reduce-scatter into.
        ({"tp_size": 8, "sp_size": 8}, "sequence-parallel"),
        # The runner reduces inside, so an un-reduced output cannot be honored.
        ({"tp_size": 8, "skip_final_all_reduce": True}, "un-reduced"),
    ],
)
def test_unsupported_deployments_are_rejected(kwargs, reason):
    """Unsupported deployments must raise, not skip the norm or miscount sums."""
    with pytest.raises((NotImplementedError, ValueError), match=reason):
        validate_deployment(_moe_config(**kwargs), kernel_routes=True)


def test_routing_is_only_constrained_when_the_kernel_routes():
    """Modular experts take topk_ids from MuseSparkRouter, so any routing works."""
    config = _moe_config(routing_method=RoutingMethodType.Unspecified)
    validate_deployment(config, kernel_routes=False)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"tp_size": 8}, None),
        ({"ep_size": 8}, None),
        ({"dp_size": 2}, "DP1"),
        ({"sp_size": 2}, "sequence-parallel"),
        ({"enable_eplb": True}, "EPLB"),
    ],
)
def test_hopper_route_major_deployments(kwargs, match):
    if match is None:
        _validate_route_major_deployment(_moe_config(**kwargs))
        return
    with pytest.raises(NotImplementedError, match=match):
        _validate_route_major_deployment(_moe_config(**kwargs))


@pytest.mark.parametrize(
    ("targets", "expert_lora"),
    [
        (["qkv_proj"], False),
        (["o_proj"], False),
        (["model.layers.0.mlp.experts"], True),
        (["model.layers.1.mlp.experts"], False),
        (["q_proj", "v_proj"], False),
        (None, True),
        (["qkv_proj", "experts"], True),
    ],
)
def test_muse_spark_attention_only_lora(targets, expert_lora):
    config = VllmConfig()
    config.lora_config = LoRAConfig(target_modules=targets)
    with set_current_vllm_config(config):
        moe = _moe_config(is_lora_enabled=True)
        configure_expert_lora(moe, "model.layers.0.mlp.experts")
    assert moe.is_lora_enabled == expert_lora
    _validate_route_major_deployment(moe, supports_lora=True)
    if expert_lora:
        with pytest.raises(NotImplementedError, match="expert LoRA"):
            _validate_route_major_deployment(moe)
    else:
        _validate_route_major_deployment(moe)


@pytest.mark.parametrize("factor_dtype", [torch.bfloat16, torch.float32])
def test_quantized_expert_lora_dtype(factor_dtype, monkeypatch):
    from vllm.platforms import current_platform

    moe = _moe_config(is_lora_enabled=True)
    config = VllmConfig()
    config.lora_config = LoRAConfig(lora_dtype=factor_dtype)
    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda cap: cap == 90
    )
    with set_current_vllm_config(config):
        if factor_dtype == torch.bfloat16:
            _validate_quantized_route_major_deployment(moe)
        else:
            with pytest.raises(NotImplementedError, match="requires BF16 adapters"):
                _validate_quantized_route_major_deployment(moe)


@pytest.mark.parametrize(
    ("base_dtype", "mixed", "reason"),
    [
        (torch.float16, False, "BF16 base activations"),
        (torch.bfloat16, True, "native 3D"),
    ],
)
def test_fp32_expert_lora_rejects_unsupported_backend_inputs(
    base_dtype, mixed, reason, monkeypatch
):
    from vllm.platforms import current_platform

    config = VllmConfig()
    config.lora_config = LoRAConfig(
        lora_dtype=torch.float32,
        target_modules=["experts"],
        enable_mixed_moe_lora_format=mixed,
    )
    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda cap: cap == 90
    )
    with set_current_vllm_config(config):
        moe = _moe_config(is_lora_enabled=True)
        moe.in_dtype = base_dtype
        with pytest.raises(ValueError, match=reason):
            MuseSparkUnquantizedFusedMoE(moe)
