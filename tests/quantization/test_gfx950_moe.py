# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for MXFP4 MoE oracle backend selection on mi355x (GFX950).

These tests run on real hardware — no mocks. Skipped on non-GFX950 platforms.
"""

import pytest
import torch

from vllm.config.kernel import MoEBackend
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    select_mxfp4_moe_backend,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Dynamic,
)
from vllm.platforms import current_platform

ROCM_AVAILABLE = current_platform.is_rocm()
ROCM_GFX950 = False
ROCM_AITER_SUPPORTED = False

if ROCM_AVAILABLE:
    from vllm._aiter_ops import is_aiter_found_and_supported, rocm_aiter_ops
    from vllm.platforms.rocm import on_gfx950

    ROCM_GFX950 = on_gfx950()
    ROCM_AITER_SUPPORTED = is_aiter_found_and_supported()


def set_rocm_aiter(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    value = "1" if enabled else "0"
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", value)
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", value)
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", enabled)
    monkeypatch.setattr(rocm_aiter_ops, "_FMOE_ENABLED", enabled)


@pytest.fixture
def enable_rocm_aiter(monkeypatch: pytest.MonkeyPatch):
    set_rocm_aiter(monkeypatch, True)


@pytest.fixture
def disable_rocm_aiter(monkeypatch: pytest.MonkeyPatch):
    set_rocm_aiter(monkeypatch, False)


def _make_w4a4_moe_config(moe_backend: MoEBackend = "auto") -> FusedMoEConfig:
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    return FusedMoEConfig(
        num_experts=8,
        experts_per_token=2,
        hidden_dim=256,
        intermediate_size=256,
        num_local_experts=8,
        num_logical_experts=8,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device="cuda",
        routing_method=RoutingMethodType.Renormalize,
        moe_backend=moe_backend,
    )


def _make_qwen38_tep8_moe_config() -> FusedMoEConfig:
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    return FusedMoEConfig(
        num_experts=512,
        experts_per_token=9,
        hidden_dim=2560,
        intermediate_size=640,
        num_local_experts=64,
        num_logical_experts=512,
        moe_parallel_config=FusedMoEParallelConfig(
            tp_size=1,
            tp_rank=0,
            pcp_size=1,
            pcp_rank=0,
            dp_size=1,
            dp_rank=0,
            ep_size=8,
            ep_rank=0,
            sp_size=1,
            use_ep=True,
            all2all_backend="allgather_reducescatter",
            enable_eplb=False,
        ),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device="cuda",
        routing_method=RoutingMethodType.Renormalize,
    )


@pytest.mark.parametrize("requested_backend", ["auto", "aiter"])
def test_qwen38_tep8_selects_native_aiter(requested_backend, monkeypatch):
    import vllm.model_executor.layers.fused_moe.oracle.mxfp4 as mxfp4_oracle

    class SupportedExperts:
        @staticmethod
        def is_supported_config(*args, **kwargs):
            return True, None

    config = _make_qwen38_tep8_moe_config()
    config.moe_backend = requested_backend
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: True)
    monkeypatch.setattr(mxfp4_oracle, "_user_moe_activation_override", lambda: None)
    monkeypatch.setattr(
        mxfp4_oracle, "backend_to_kernel_cls", lambda backend: [SupportedExperts]
    )

    backend, experts_cls = select_mxfp4_moe_backend(
        config, activation_key=kMxfp4Dynamic
    )

    assert backend == Mxfp4MoeBackend.AITER_MXFP4_MXFP4
    assert experts_cls is SupportedExperts


@pytest.mark.skipif(not ROCM_GFX950, reason="Requires GFX950 (mi355x)")
@pytest.mark.skipif(not ROCM_AITER_SUPPORTED, reason="Requires supported AITER")
@pytest.mark.parametrize("requested_backend", ["auto", "aiter"])
@pytest.mark.parametrize(
    ("case", "expected_backend"),
    [
        ("w4a4", "AITER_MXFP4_MXFP4"),
        ("fixed-mxfp8", "AITER_MXFP4_MXFP8"),
        ("online-gpt-oss", "AITER_MXFP4_BF16"),
        ("situv2", "AITER_MXFP4_BF16"),
        ("separated-a4w4", "AITER_MXFP4_BF16"),
    ],
)
def test_mxfp4_dispatches_to_aiter(
    default_vllm_config,
    enable_rocm_aiter,
    tmp_path,
    requested_backend,
    case,
    expected_backend,
):
    """Online MXFP4 selects the AITER variant for the activation and layout."""
    from transformers import GptOssConfig

    from vllm.config import ModelConfig
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.quantization.online.mxfp4 import (
        Mxfp4OnlineMoEMethod,
    )

    config = _make_w4a4_moe_config(moe_backend=requested_backend)
    if case == "online-gpt-oss":
        GptOssConfig(architectures=["GptOssForCausalLM"]).save_pretrained(tmp_path)
        default_vllm_config.model_config = ModelConfig(
            model=str(tmp_path), skip_tokenizer_init=True
        )
        config.activation = MoEActivation.SWIGLUOAI
    elif case == "situv2":
        config.activation = MoEActivation.SITU
    elif case == "separated-a4w4":
        config.use_mxfp4_w4a4_dsv4 = True

    activation_key = kMxfp4Dynamic if case == "w4a4" else None
    method = Mxfp4OnlineMoEMethod(moe=config, activation_quant_key=activation_key)
    assert method.mxfp4_backend == Mxfp4MoeBackend[expected_backend]
    assert method.experts_cls is not None


@pytest.mark.skipif(not ROCM_GFX950, reason="Requires GFX950 (mi355x)")
def test_w4a4_falls_back_without_aiter(
    default_vllm_config,
    disable_rocm_aiter,
):
    config = _make_w4a4_moe_config()
    backend, experts_cls = select_mxfp4_moe_backend(
        config, activation_key=kMxfp4Dynamic
    )
    assert backend == Mxfp4MoeBackend.EMULATION
    assert experts_cls is not None


@pytest.mark.skipif(not ROCM_GFX950, reason="Requires GFX950 (mi355x)")
def test_w4a4_dispatches_to_emulation_with_moe_backend(default_vllm_config):
    """With --moe-backend emulation, W4A4 selects EMULATION."""
    config = _make_w4a4_moe_config(moe_backend="emulation")
    backend, experts_cls = select_mxfp4_moe_backend(
        config, activation_key=kMxfp4Dynamic
    )
    assert backend == Mxfp4MoeBackend.EMULATION
    assert experts_cls is not None


def _make_deepseek_v4_moe_config(moe_backend: MoEBackend = "auto") -> FusedMoEConfig:
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    return FusedMoEConfig(
        num_experts=384,
        experts_per_token=6,
        hidden_dim=5120,
        intermediate_size=1152,
        num_local_experts=384,
        num_logical_experts=384,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device="cuda",
        routing_method=RoutingMethodType.DeepseekV4,
        moe_backend=moe_backend,
    )


@pytest.mark.skipif(not ROCM_GFX950, reason="Requires GFX950 (mi355x)")
@pytest.mark.skipif(not ROCM_AITER_SUPPORTED, reason="Requires supported AITER")
def test_deepseek_v4_batch_invariant_falls_back_to_emulation(
    default_vllm_config,
    enable_rocm_aiter,
    monkeypatch: pytest.MonkeyPatch,
):
    """DeepSeek-V4's ROCm list keeps a backend under VLLM_BATCH_INVARIANT=1.

    None of AITER MXFP8, AITER BF16 and Triton-unfused reports itself batch
    invariant, so without emulation in the list the engine has nothing to fall
    back to and the model cannot start at all.
    """
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        select_deepseek_v4_mxfp4_moe_backend,
    )

    config = _make_deepseek_v4_moe_config()

    backend, _ = select_deepseek_v4_mxfp4_moe_backend(config)
    assert backend == Mxfp4MoeBackend.AITER_MXFP4_MXFP8

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    backend, experts_cls = select_deepseek_v4_mxfp4_moe_backend(config)
    assert backend == Mxfp4MoeBackend.EMULATION
    assert experts_cls is not None


@pytest.mark.skipif(not ROCM_GFX950, reason="Requires GFX950 (mi355x)")
@pytest.mark.skipif(not ROCM_AITER_SUPPORTED, reason="Requires supported AITER")
def test_pinned_backend_reports_every_variant_it_rejected(
    default_vllm_config,
    enable_rocm_aiter,
    monkeypatch: pytest.MonkeyPatch,
):
    """`moe_backend='aiter'` names six variants; a failure names all six.

    Reporting only the last one hands the user an unrelated device message for
    a backend gated to gfx1250.
    """
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        select_deepseek_v4_mxfp4_moe_backend,
    )

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    config = _make_deepseek_v4_moe_config(moe_backend="aiter")

    with pytest.raises(ValueError) as excinfo:
        select_deepseek_v4_mxfp4_moe_backend(config)

    message = str(excinfo.value)
    # The first and the last variant: the old code reported only the last.
    assert "AITER_MXFP4_MXFP8" in message
    assert "AITER_TRITON_MXFP4_MXFP4" in message
    assert "batch invariance" in message
