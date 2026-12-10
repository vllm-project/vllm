# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for MXFP4 and NVFP4 MoE oracle backend selection on mi355x (GFX950).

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


@pytest.fixture
def mxfp4_oracle_config():
    """Stub the config the oracle reads (`model_config.quantization_config`)
    so backend dispatch resolves without a real model / user override."""
    from unittest.mock import patch

    with patch(
        "vllm.model_executor.layers.fused_moe.oracle.mxfp4.get_current_vllm_config"
    ) as mock_get_config:
        mock_get_config.return_value.model_config.quantization_config = None
        yield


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
    mxfp4_oracle_config,
    disable_rocm_aiter,
):
    config = _make_w4a4_moe_config()
    backend, experts_cls = select_mxfp4_moe_backend(
        config, activation_key=kMxfp4Dynamic
    )
    assert backend == Mxfp4MoeBackend.EMULATION
    assert experts_cls is not None


@pytest.mark.skipif(not ROCM_GFX950, reason="Requires GFX950 (mi355x)")
def test_w4a4_dispatches_to_emulation_with_moe_backend(mxfp4_oracle_config):
    """With --moe-backend emulation, W4A4 selects EMULATION."""
    config = _make_w4a4_moe_config(moe_backend="emulation")
    backend, experts_cls = select_mxfp4_moe_backend(
        config, activation_key=kMxfp4Dynamic
    )
    assert backend == Mxfp4MoeBackend.EMULATION
    assert experts_cls is not None


def _has_moe_nvfp4() -> bool:
    if not (ROCM_GFX950 and ROCM_AITER_SUPPORTED):
        return False
    from vllm.model_executor.layers.fused_moe.experts.aiter_nvfp4_moe import (
        _has_moe_nvfp4,
    )

    return _has_moe_nvfp4()


ROCM_MOE_NVFP4 = _has_moe_nvfp4()
# MiniMax-M3.1-Flash TP4 routed experts.
NV_E, NV_K, NV_H, NV_I = 128, 4, 6144, 768


def _make_nvfp4_a16_moe_config(
    ep: bool = False, alpha: float = 1.702, dtype: torch.dtype = torch.bfloat16
) -> FusedMoEConfig:
    import dataclasses

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    parallel = FusedMoEParallelConfig.make_no_parallel()
    if ep:
        parallel = dataclasses.replace(parallel, ep_size=2, use_ep=True)
    return FusedMoEConfig(
        num_experts=NV_E,
        experts_per_token=NV_K,
        hidden_dim=NV_H,
        intermediate_size=NV_I,
        num_local_experts=NV_E,
        num_logical_experts=NV_E,
        moe_parallel_config=parallel,
        activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        in_dtype=dtype,
        device="cuda",
        routing_method=RoutingMethodType.Renormalize,
        swiglu_limit=7.0,
        swiglu_alpha=alpha,
        swiglu_beta=1.0,
    )


@pytest.mark.skipif(not ROCM_MOE_NVFP4, reason="Requires GFX950 and AITER moe_nvfp4")
@pytest.mark.parametrize(
    ("aiter", "ep", "alpha", "per_token", "supported"),
    [
        (True, False, 1.702, False, True),
        (False, False, 1.702, False, False),
        (True, True, 1.702, False, False),
        (True, False, 1.0, False, False),
        (True, False, 1.702, True, False),
    ],
)
def test_aiter_nvfp4_experts_supported(
    monkeypatch, aiter, ep, alpha, per_token, supported
):
    from vllm.model_executor.layers.fused_moe.experts.aiter_nvfp4_moe import (
        AiterNvFp4Experts,
    )
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEActivationFormat,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4DynamicToken,
        kNvfp4Static,
    )

    set_rocm_aiter(monkeypatch, aiter)
    ok, _ = AiterNvFp4Experts.is_supported_config(
        AiterNvFp4Experts,
        _make_nvfp4_a16_moe_config(ep=ep, alpha=alpha),
        kNvfp4Static,
        kNvfp4DynamicToken if per_token else None,
        FusedMoEActivationFormat.Standard,
    )
    assert ok is supported


@pytest.mark.skipif(not ROCM_MOE_NVFP4, reason="Requires GFX950 and AITER moe_nvfp4")
@pytest.mark.parametrize("per_token", [False, True])
def test_nvfp4_a16_dispatches_to_aiter(
    default_vllm_config, enable_rocm_aiter, per_token
):
    """Unquantized activations select AITER; per-token NVFP4 keeps another one."""
    from vllm.model_executor.layers.fused_moe.experts.aiter_nvfp4_moe import (
        AiterNvFp4Experts,
    )
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
        NvFp4MoeBackend,
        select_nvfp4_moe_backend,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4DynamicToken,
        kNvfp4Static,
    )

    backend, experts_cls = select_nvfp4_moe_backend(
        _make_nvfp4_a16_moe_config(),
        kNvfp4Static,
        kNvfp4DynamicToken if per_token else None,
    )
    if per_token:
        assert backend == NvFp4MoeBackend.EMULATION
    else:
        assert backend == NvFp4MoeBackend.AITER
        assert experts_cls is AiterNvFp4Experts


@pytest.mark.skipif(not ROCM_MOE_NVFP4, reason="Requires GFX950 and AITER moe_nvfp4")
@pytest.mark.parametrize("aiter", [True, False])
def test_modelopt_nvfp4_experts_activation_null(
    default_vllm_config, monkeypatch, aiter
):
    """`moe.activation null` on ModelOpt MXFP8 checkpoints with NVFP4 experts
    (MiniMax-M3.1) selects AITER, and fails with a clear error without it."""
    from unittest.mock import Mock

    from vllm.config.quantization import QuantSpec, layer_target_spec_scope
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4 import (  # noqa: E501
        CompressedTensorsW4A4Nvfp4MoEMethod,
    )
    from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config

    set_rocm_aiter(monkeypatch, aiter)
    config = ModelOptMxFp8Config.from_config(
        {
            "quant_method": "mxfp8",
            "group_size": 16,
            "moe_quant_algo": "NVFP4",
            "moe_quant_format": "nvfp4-pack-quantized",
        }
    )
    layer = Mock(spec=RoutedExperts)
    layer.moe_config = _make_nvfp4_a16_moe_config()
    prefix = "model.layers.3.block_sparse_moe.experts"
    with layer_target_spec_scope(QuantSpec(activation=None)):
        if not aiter:
            with pytest.raises(ValueError, match="moe.activation null"):
                config.get_quant_method(layer, prefix)
            return
        method = config.get_quant_method(layer, prefix)
    assert isinstance(method, CompressedTensorsW4A4Nvfp4MoEMethod)
    assert method.nvfp4_backend == NvFp4MoeBackend.AITER


_E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]


def _dequant_nvfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[N, K/2] packed fp4 (low nibble first) x [N, K/16] E4M3 -> fp32 [N, K]."""
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2).long()
    v = torch.tensor(_E2M1, device=packed.device)[codes]
    n, k = v.shape
    s = scale.view(torch.float8_e4m3fn).float().view(n, k // 16, 1)
    return (v.view(n, k // 16, 16) * s).view(n, k)


@pytest.mark.skipif(not ROCM_MOE_NVFP4, reason="Requires GFX950 and AITER moe_nvfp4")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("tokens", [1, 64, 128, 2048])
def test_aiter_nvfp4_a16_moe_accuracy(
    default_vllm_config, workspace_init, enable_rocm_aiter, tokens, dtype
):
    """Oracle weight conversion, quant config and modular kernel vs exact fp32."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.aiter_nvfp4_moe import (
        AiterNvFp4Experts,
    )
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4 import (  # noqa: E501
        CompressedTensorsW4A4Nvfp4MoEMethod,
    )

    E, K, H, INTER = NV_E, NV_K, NV_H, NV_I
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)

    def codes(*shape):
        return torch.randint(0, 256, shape, generator=g, device=dev).to(torch.uint8)

    def scales(*shape):
        s = torch.randint(0x3F, 0x7F, shape, generator=g, device=dev)
        return s.to(torch.uint8).view(torch.float8_e4m3fn)

    w13, s13 = codes(E, 2 * INTER, H // 2), scales(E, 2 * INTER, H // 16)
    w2, s2 = codes(E, H, INTER // 2), scales(E, H, INTER // 16)
    # Checkpoint global scales; gate and up share one per expert.
    gs13 = 1.0 / (torch.rand(E, generator=g, device=dev) * 1e-4 + 1e-4)
    gs2 = 1.0 / (torch.rand(E, generator=g, device=dev) * 1e-4 + 1e-4)

    # Load as a checkpoint would: the compressed-tensors method's parameters,
    # then its post-load conversion and kernel setup.
    method = CompressedTensorsW4A4Nvfp4MoEMethod(
        _make_nvfp4_a16_moe_config(dtype=dtype), use_a16=True
    )
    assert method.nvfp4_backend == NvFp4MoeBackend.AITER
    assert method.experts_cls is AiterNvFp4Experts
    layer = torch.nn.Module()
    with torch.device(dev):
        method.create_weights(layer, E, H, INTER, dtype)
    for name, value in (
        ("w13_weight_packed", w13),
        ("w13_weight_scale", s13),
        ("w13_weight_global_scale", gs13.view(-1, 1).expand(-1, 2)),
        ("w13_input_global_scale", torch.ones(E, 2, device=dev)),
        ("w2_weight_packed", w2),
        ("w2_weight_scale", s2),
        ("w2_weight_global_scale", gs2),
        ("w2_input_global_scale", torch.ones(E, device=dev)),
    ):
        getattr(layer, name).data.copy_(value)
    layer._expert_routing_tables = lambda: None
    layer.swiglu_limit, layer.swiglu_alpha, layer.swiglu_beta = 7.0, 1.702, 1.0
    layer.activation = MoEActivation.SWIGLUOAI_UNINTERLEAVE
    layer.global_num_experts, layer.expert_map = E, None
    layer.apply_router_weight_on_input = False
    method.process_weights_after_loading(layer)

    x = torch.randn(tokens, H, generator=g, device=dev).to(dtype)
    ids = torch.stack(
        [torch.randperm(E, generator=g, device=dev)[:K] for _ in range(tokens)]
    ).to(torch.int32)
    w = torch.rand(tokens, K, generator=g, device=dev)
    out = method.apply(layer, x, w, ids, None, None)
    assert isinstance(out, torch.Tensor)
    g13, g2 = 1.0 / gs13, 1.0 / gs2

    expected = torch.zeros(tokens, H, device=dev)
    for e in ids.unique().tolist():
        rows, slot = (ids == e).nonzero(as_tuple=True)
        h = x[rows].float() @ (_dequant_nvfp4(w13[e], s13[e]) * g13[e]).t()
        gate, up = h[:, :INTER].clamp(max=7.0), h[:, INTER:].clamp(-7.0, 7.0)
        a = gate * torch.sigmoid(1.702 * gate) * (up + 1.0)
        y = a @ (_dequant_nvfp4(w2[e], s2[e]) * g2[e]).t()
        expected.index_add_(0, rows, y * w[rows, slot].view(-1, 1))
    rel = (out.float() - expected).norm() / expected.norm()
    assert rel < 1e-2, f"relative error {rel:.4f}"
