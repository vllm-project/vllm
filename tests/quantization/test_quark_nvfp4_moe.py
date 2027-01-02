# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for QuarkNvfp4MoEMethod post-load weight prep, direct reload,
and monolithic dispatch using the real NVFP4 conversion and kernel pipeline."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm.model_executor.layers.fused_moe.oracle.nvfp4 as nvfp4_oracle
import vllm.model_executor.layers.quantization.quark.quark_moe as quark_moe_module
import vllm.model_executor.layers.quantization.utils.flashinfer_fp4_moe as fi_fp4_moe
from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
    CutlassExpertsFp4,
)
from vllm.model_executor.layers.fused_moe.experts.flashinfer_b12x_moe import (
    FlashInferB12xExperts,
)
from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe import (
    FlashInferExperts,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
from vllm.model_executor.layers.fused_moe.experts.nvfp4_emulation_moe import (
    Nvfp4QuantizationEmulationTritonExperts,
)
from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
    TrtLlmNvFp4ExpertsMonolithic,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic
from vllm.model_executor.model_loader.reload.direct import (
    begin_direct_reload,
    finish_direct_reload,
)
from vllm.model_executor.model_loader.utils import (
    process_weights_after_loading as run_model_pwal,
)
from vllm.model_executor.utils import kernel_parameters
from vllm.utils.math_utils import round_up


def _cpu_swizzle_blockscale(scale: torch.Tensor) -> torch.Tensor:
    """Identical layout transform to `nvfp4_utils.swizzle_blockscale`, keeping
    the result on `scale.device` so real `convert_to_nvfp4_moe_kernel_format`
    runs end-to-end on CPU-only hosts."""
    assert scale.dtype == torch.float8_e4m3fn
    scale_ndim = scale.ndim
    if scale_ndim == 2:
        scale = scale.unsqueeze(0)
    b, m, k = scale.shape
    m_padded = round_up(m, 128)
    k_padded = round_up(k, 4)
    padded = torch.zeros(
        (b, m_padded, k_padded), dtype=scale.dtype, device=scale.device
    )
    padded[:b, :m, :k] = scale
    padded = padded.reshape(b, m_padded // 128, 4, 32, k_padded // 4, 4)
    swizzled = padded.permute(0, 1, 4, 3, 2, 5).contiguous()
    if scale_ndim == 2:
        return swizzled.reshape(m_padded, k_padded)
    return swizzled.reshape(b, m_padded, k_padded)


def _fill_checkpoint_weights(layer: torch.nn.Module, seed: int) -> None:
    """Populate checkpoint parameters deterministically without replacing the
    parameter objects (mirroring checkpoint loaders during cold start/reload)."""
    gen = torch.Generator().manual_seed(seed)
    layer.w13_weight.data.copy_(
        torch.randint(0, 255, layer.w13_weight.shape, dtype=torch.uint8, generator=gen)
    )
    layer.w2_weight.data.copy_(
        torch.randint(0, 255, layer.w2_weight.shape, dtype=torch.uint8, generator=gen)
    )
    layer.w13_weight_scale.data.copy_(
        (torch.rand(layer.w13_weight_scale.shape, generator=gen) + 0.5).to(
            torch.float8_e4m3fn
        )
    )
    layer.w2_weight_scale.data.copy_(
        (torch.rand(layer.w2_weight_scale.shape, generator=gen) + 0.5).to(
            torch.float8_e4m3fn
        )
    )
    # Gate/up share the same weight global scale per expert as expected by w13.
    w13_s2 = torch.rand((layer.w13_weight_scale_2.shape[0], 1), generator=gen) + 0.5
    layer.w13_weight_scale_2.data.copy_(w13_s2.expand_as(layer.w13_weight_scale_2))
    layer.w2_weight_scale_2.data.copy_(
        torch.rand(layer.w2_weight_scale_2.shape, generator=gen) + 0.5
    )
    layer.w13_input_scale_2.data.copy_(
        torch.rand(layer.w13_input_scale_2.shape, generator=gen) + 0.25
    )
    layer.w2_input_scale_2.data.copy_(
        torch.rand(layer.w2_input_scale_2.shape, generator=gen) + 0.25
    )


def _kernel_tensors(
    layer: torch.nn.Module, method: quark_moe_module.QuarkNvfp4MoEMethod
) -> dict[str, torch.Tensor]:
    """Collect every tensor read by the MoE kernel (layer params, experts, and
    quant config), matching `tests/quantization/test_keep_param_objects.py`."""
    assert method.moe_kernel is not None
    assert method.moe_quant_config is not None
    config = method.moe_quant_config
    holders: dict[str, object] = {
        "layer": layer,
        "experts": method.moe_kernel.fused_experts,
        "config._a1": config._a1,
        "config._a2": config._a2,
        "config._w1": config._w1,
        "config._w2": config._w2,
    }
    tensors = {f"layer.{n}": p for n, p in layer.named_parameters()}
    for holder_name, holder in holders.items():
        for attr, value in vars(holder).items():
            if isinstance(value, torch.Tensor) and value.numel():
                tensors[f"{holder_name}.{attr}"] = value
    return tensors


def _same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(
        a.reshape(-1).contiguous().view(torch.uint8),
        b.reshape(-1).contiguous().view(torch.uint8),
    )


def _make_quark_nvfp4_layer_and_method(
    monkeypatch: pytest.MonkeyPatch,
    backend: NvFp4MoeBackend,
    experts_cls: type,
    *,
    num_experts: int = 4,
    global_num_experts: int | None = None,
    hidden_size: int = 256,
    intermediate_size: int = 128,
    routing_method: RoutingMethodType = RoutingMethodType.Renormalize,
):
    total_experts = num_experts if global_num_experts is None else global_num_experts
    moe_config = make_dummy_moe_config(
        num_experts=total_experts,
        experts_per_token=2,
        hidden_dim=hidden_size,
        intermediate_size=intermediate_size,
        in_dtype=torch.bfloat16,
        activation=MoEActivation.SILU,
    )
    moe_config.num_local_experts = num_experts
    moe_config.routing_method = routing_method
    monkeypatch.setattr(
        quark_moe_module,
        "select_nvfp4_moe_backend",
        lambda **_kwargs: (backend, experts_cls),
    )
    monkeypatch.setattr(fi_fp4_moe, "swizzle_blockscale", _cpu_swizzle_blockscale)

    method = quark_moe_module.QuarkNvfp4MoEMethod(
        moe=moe_config,
        quant_config=MagicMock(),
        activation_quant_key=kNvfp4Dynamic,
    )

    layer = torch.nn.Module()
    layer.quant_method = method
    layer.moe_config = moe_config
    layer.hidden_size = hidden_size
    layer.intermediate_size_per_partition = intermediate_size
    layer.activation = MoEActivation.SILU
    layer.global_num_experts = total_experts
    layer.expert_map = None
    layer.apply_router_weight_on_input = False
    layer.num_expert_group = None
    layer.topk_group = None
    layer.e_score_correction_bias = None
    layer.routed_scaling_factor = None
    layer.routing_sink = None
    layer._expert_routing_tables = lambda: None

    create_kwargs = {}
    if global_num_experts is not None:
        create_kwargs["global_num_experts"] = global_num_experts
    method.create_weights(
        layer,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size_per_partition=intermediate_size,
        params_dtype=torch.bfloat16,
        **create_kwargs,
    )
    return layer, method


@pytest.mark.parametrize(
    ("backend", "experts_cls", "global_sf"),
    [
        pytest.param(
            NvFp4MoeBackend.VLLM_CUTLASS,
            CutlassExpertsFp4,
            False,
            id="vllm-cutlass",
        ),
        pytest.param(
            NvFp4MoeBackend.FLASHINFER_CUTLASS,
            FlashInferExperts,
            True,
            id="flashinfer-cutlass",
        ),
    ],
)
def test_quark_nvfp4_moe_real_convert_fuses_scales_and_aliases_params(
    monkeypatch: pytest.MonkeyPatch,
    backend: NvFp4MoeBackend,
    experts_cls: type,
    global_sf: bool,
):
    """Real `convert_to_nvfp4_moe_kernel_format` + `process_weights_after_loading`
    must alias `*_input_scale_2` to `*_input_scale` and fuse the converted
    activation scales into `w13_weight_scale_2`/`w2_weight_scale_2`
    (`g1/g2_alphas`)."""
    layer, method = _make_quark_nvfp4_layer_and_method(
        monkeypatch, backend, experts_cls
    )
    _fill_checkpoint_weights(layer, seed=7)

    # Distinct per-expert scales distinguish per-expert max (VLLM_CUTLASS) from
    # global amax broadcast (FLASHINFER_CUTLASS).
    raw_w13_s2 = torch.tensor([2.0, 3.0, 4.0, 5.0], dtype=torch.float32)
    raw_w2_s2 = torch.tensor([1.5, 2.5, 3.5, 4.5], dtype=torch.float32)
    raw_a13 = torch.tensor(
        [[0.125, 0.25], [0.5, 0.25], [0.25, 0.75], [0.25, 0.25]],
        dtype=torch.float32,
    )
    raw_a2 = torch.tensor([0.25, 0.5, 0.125, 1.0], dtype=torch.float32)
    layer.w13_weight_scale_2.data.copy_(raw_w13_s2[:, None].expand(4, 2))
    layer.w2_weight_scale_2.data.copy_(raw_w2_s2)
    layer.w13_input_scale_2.data.copy_(raw_a13)
    layer.w2_input_scale_2.data.copy_(raw_a2)

    method.process_weights_after_loading(layer)

    assert hasattr(layer, "w13_input_scale")
    assert hasattr(layer, "w2_input_scale")
    assert layer.w13_input_scale is layer.w13_input_scale_2
    assert layer.w2_input_scale is layer.w2_input_scale_2

    kparams = kernel_parameters(layer)
    assert "w13_input_scale" in kparams and "w13_input_scale_2" not in kparams
    assert "w2_input_scale" in kparams and "w2_input_scale_2" not in kparams

    expected_a13 = (
        torch.full((4,), 0.75, dtype=torch.float32)
        if global_sf
        else raw_a13.max(dim=1).values
    )
    expected_a2 = torch.full((4,), 1.0, dtype=torch.float32) if global_sf else raw_a2
    assert torch.allclose(layer.w13_input_scale, expected_a13)
    assert torch.allclose(layer.w2_input_scale, expected_a2)

    expected_g1 = raw_w13_s2 * expected_a13
    expected_g2 = raw_w2_s2 * expected_a2
    assert torch.allclose(layer.w13_weight_scale_2, expected_g1)
    assert torch.allclose(layer.w2_weight_scale_2, expected_g2)
    assert method.moe_quant_config is not None
    assert torch.allclose(method.moe_quant_config.g1_alphas, expected_g1)
    assert torch.allclose(method.moe_quant_config.g2_alphas, expected_g2)
    assert torch.allclose(method.moe_quant_config.a1_gscale, 1.0 / expected_a13)
    assert torch.allclose(method.moe_quant_config.a2_gscale, 1.0 / expected_a2)


def test_quark_nvfp4_moe_emulation_real_convert_without_any_converter_stubs(
    monkeypatch: pytest.MonkeyPatch,
):
    """Run the real `convert_to_nvfp4_moe_kernel_format` EMULATION path on CPU
    with zero converter stubs and verify scale aliasing."""
    layer, method = _make_quark_nvfp4_layer_and_method(
        monkeypatch,
        NvFp4MoeBackend.EMULATION,
        Nvfp4QuantizationEmulationTritonExperts,
    )
    _fill_checkpoint_weights(layer, seed=11)
    layer.w13_input_scale_2.data.fill_(0.5)
    layer.w2_input_scale_2.data.fill_(0.25)

    method.process_weights_after_loading(layer)

    assert layer.w13_input_scale is layer.w13_input_scale_2
    assert layer.w2_input_scale is layer.w2_input_scale_2
    assert torch.allclose(layer.w13_input_scale, torch.tensor(2.0))
    assert torch.allclose(layer.w2_input_scale, torch.tensor(4.0))
    kparams = kernel_parameters(layer)
    assert "w13_input_scale" in kparams and "w2_input_scale" in kparams


@pytest.mark.parametrize(
    ("backend", "experts_cls"),
    [
        pytest.param(
            NvFp4MoeBackend.VLLM_CUTLASS, CutlassExpertsFp4, id="vllm-cutlass"
        ),
        pytest.param(
            NvFp4MoeBackend.FLASHINFER_CUTLASS,
            FlashInferExperts,
            id="flashinfer-cutlass",
        ),
    ],
)
def test_quark_nvfp4_moe_direct_reload_keeps_kernel_addresses_and_matches_cold_start(
    monkeypatch: pytest.MonkeyPatch,
    backend: NvFp4MoeBackend,
    experts_cls: type,
):
    """Exercise vLLM's real direct-reload path (`begin_direct_reload` /
    `finish_direct_reload`): every kernel tensor keeps its cold-start address
    and matches a fresh cold start on the reloaded weights bit-for-bit."""
    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    fake_model_config = SimpleNamespace(
        quantization="quark",
        word_embeddings_untied_by_checkpoint=False,
    )

    layer, method = _make_quark_nvfp4_layer_and_method(
        monkeypatch, backend, experts_cls
    )
    _fill_checkpoint_weights(layer, seed=0)
    run_model_pwal(layer, fake_model_config, torch.device("cpu"))
    assert hasattr(layer, "w13_input_scale")
    assert hasattr(layer, "w2_input_scale")
    cold = {n: t.detach() for n, t in _kernel_tensors(layer, method).items()}

    # Real direct reload: restore checkpoint views, write new weights into the
    # Quark checkpoint parameter names, and rerun PWAL.
    begin_direct_reload(layer)
    assert layer.w13_input_scale_2.shape == (4, 2)
    assert layer.w13_weight_scale_2.shape == (4, 2)
    _fill_checkpoint_weights(layer, seed=1)
    finish_direct_reload(layer, fake_model_config, torch.device("cpu"))

    reloaded = _kernel_tensors(layer, method)
    assert {n: t.data_ptr() for n, t in reloaded.items()} == {
        n: t.data_ptr() for n, t in cold.items()
    }

    fresh_layer, fresh_method = _make_quark_nvfp4_layer_and_method(
        monkeypatch, backend, experts_cls
    )
    _fill_checkpoint_weights(fresh_layer, seed=1)
    run_model_pwal(fresh_layer, fake_model_config, torch.device("cpu"))
    fresh = _kernel_tensors(fresh_layer, fresh_method)
    assert [n for n in reloaded if not _same_bytes(reloaded[n], fresh[n])] == []


def test_quark_nvfp4_moe_invokes_expert_post_load_hook_with_runtime_scale_names(
    monkeypatch: pytest.MonkeyPatch,
):
    """Custom expert `process_weights_after_loading(layer)` hooks (e.g. b12x /
    FlashInfer b12x / FlashInfer MoE EP) must execute with `w13_input_scale`
    and `w2_input_scale` already registered on `layer`."""
    seen: dict[str, object] = {}

    class SpyExperts(CutlassExpertsFp4):
        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            seen["has_w13_input_scale"] = hasattr(layer, "w13_input_scale")
            seen["has_w2_input_scale"] = hasattr(layer, "w2_input_scale")
            seen["called"] = True
            super().process_weights_after_loading(layer)

    layer, method = _make_quark_nvfp4_layer_and_method(
        monkeypatch, NvFp4MoeBackend.VLLM_CUTLASS, SpyExperts
    )
    _fill_checkpoint_weights(layer, seed=3)

    method.process_weights_after_loading(layer)

    assert seen == {
        "has_w13_input_scale": True,
        "has_w2_input_scale": True,
        "called": True,
    }


def test_quark_nvfp4_moe_weight_only_marlin_retires_input_scales(
    monkeypatch: pytest.MonkeyPatch,
):
    """Real `convert_to_nvfp4_moe_kernel_format` MARLIN branch returns no input
    scales and must retire `*_input_scale_2` without exposing `*_input_scale`."""
    monkeypatch.setattr(
        nvfp4_oracle,
        "prepare_nvfp4_moe_layer_for_marlin",
        lambda *, layer, w13, w13_scale, w13_scale_2, w2, w2_scale, w2_scale_2, is_act_and_mul: (  # noqa: E501
            w13.clone(),
            w13_scale.clone(),
            w13_scale_2.clone(),
            w2.clone(),
            w2_scale.clone(),
            w2_scale_2.clone(),
        ),
    )
    layer, method = _make_quark_nvfp4_layer_and_method(
        monkeypatch, NvFp4MoeBackend.MARLIN, MarlinExperts
    )
    _fill_checkpoint_weights(layer, seed=5)

    method.process_weights_after_loading(layer)

    assert method.uses_input_scales is False
    assert getattr(layer.w13_input_scale_2, "retired", False) is True
    assert getattr(layer.w2_input_scale_2, "retired", False) is True
    assert not hasattr(layer, "w13_input_scale")
    assert not hasattr(layer, "w2_input_scale")


def test_quark_nvfp4_moe_trtllm_monolithic_prep_and_real_dispatch(
    monkeypatch: pytest.MonkeyPatch,
):
    """Monolithic NVFP4 (`FLASHINFER_TRTLLM` / `TrtLlmNvFp4ExpertsMonolithic`)
    must run `fused_experts.process_weights_after_loading(layer)`, guard
    `apply()`, and dispatch `apply_monolithic()` through the real
    `FusedMoEKernel` -> `TrtLlmNvFp4ExpertsMonolithic.apply` path."""
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: "cpu")
    # Patch only the external FlashInfer weight-shuffle leaf so real
    # `convert_to_nvfp4_moe_kernel_format` runs alignment and amax reduction.
    monkeypatch.setattr(
        fi_fp4_moe,
        "prepare_static_weights_for_trtllm_fp4_moe",
        lambda gemm1_weights, gemm2_weights, gemm1_scales_linear_fp4_bytes, gemm2_scales_linear_fp4_bytes, **_kwargs: (  # noqa: E501
            gemm1_weights,
            gemm1_scales_linear_fp4_bytes,
            gemm2_weights,
            gemm2_scales_linear_fp4_bytes,
        ),
    )
    layer, method = _make_quark_nvfp4_layer_and_method(
        monkeypatch,
        NvFp4MoeBackend.FLASHINFER_TRTLLM,
        TrtLlmNvFp4ExpertsMonolithic,
    )
    _fill_checkpoint_weights(layer, seed=9)
    layer.w13_weight_scale_2.data.fill_(2.0)
    layer.w2_weight_scale_2.data.fill_(3.0)
    layer.w13_input_scale_2.data.fill_(0.25)
    layer.w2_input_scale_2.data.fill_(0.5)

    method.process_weights_after_loading(layer)

    assert method.is_monolithic is True
    assert method.moe_kernel is not None
    assert hasattr(layer, "g1_scale_c")
    assert torch.allclose(
        layer.w13_weight_scale_2, torch.full((4,), 0.5, dtype=torch.float32)
    )
    assert torch.allclose(
        layer.w2_weight_scale_2, torch.full((4,), 1.5, dtype=torch.float32)
    )
    # Expected g1_scale_c = g1_alphas * a2_gscale = (2.0 * 0.25) * (1.0 / 0.5) = 1.0
    assert torch.allclose(layer.g1_scale_c, torch.full((4,), 1.0, dtype=torch.float32))

    x = torch.randn((2, 256), dtype=torch.bfloat16)
    router_logits = torch.randn((2, 4), dtype=torch.float32)

    with pytest.raises(AssertionError):
        method.apply(
            layer,
            x,
            torch.ones((2, 2)),
            torch.zeros((2, 2), dtype=torch.int32),
            None,
            None,
        )

    # Drive the real FusedMoEKernel -> FusedMoEKernelMonolithicImpl ->
    # TrtLlmNvFp4ExpertsMonolithic.apply pipeline, stubbing only the GPU leaf
    # input quantizer and FlashInfer kernel entrypoint.
    quant_x = torch.zeros((2, 128), dtype=torch.uint8)
    quant_scale = torch.ones((2, 16), dtype=torch.float8_e4m3fn)
    monkeypatch.setattr(
        method.moe_kernel.impl.prepare_finalize,
        "prepare",
        lambda *_args, **_kwargs: (quant_x, quant_scale, router_logits),
    )

    captured_kwargs: dict[str, object] = {}
    sentinel_out = torch.full((2, 256), 7.0, dtype=torch.bfloat16)

    def fake_trtllm_moe(**kwargs):
        captured_kwargs.update(kwargs)
        return [sentinel_out]

    from enum import IntEnum

    class _FakeActivationType(IntEnum):
        Gelu = 0
        Relu2 = 1
        Silu = 2
        Swiglu = 3
        Geglu = 4

    fake_core = ModuleType("flashinfer.fused_moe.core")
    fake_core.ActivationType = _FakeActivationType
    fake_fused_moe = ModuleType("flashinfer.fused_moe")
    fake_fused_moe.core = fake_core
    fake_fused_moe.trtllm_fp4_block_scale_moe = fake_trtllm_moe
    fake_flashinfer = ModuleType("flashinfer")
    fake_flashinfer.fused_moe = fake_fused_moe
    monkeypatch.setitem(sys.modules, "flashinfer", fake_flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe", fake_fused_moe)
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe.core", fake_core)

    out = method.apply_monolithic(layer, x, router_logits)

    assert torch.equal(out, sentinel_out)
    assert captured_kwargs["gemm1_weights"] is layer.w13_weight
    assert captured_kwargs["gemm2_weights"] is layer.w2_weight
    assert captured_kwargs["output1_scale_scalar"] is layer.g1_scale_c
    assert torch.allclose(
        captured_kwargs["output1_scale_gate_scalar"], layer.w13_weight_scale_2
    )
    assert torch.allclose(
        captured_kwargs["output2_scale_scalar"], layer.w2_weight_scale_2
    )
    assert captured_kwargs["num_experts"] == 4
    assert captured_kwargs["top_k"] == 2
    assert captured_kwargs["activation_type"] == int(_FakeActivationType.Swiglu)


@pytest.mark.parametrize(
    ("backend", "experts_cls", "expect_global_sf"),
    [
        pytest.param(
            NvFp4MoeBackend.FLASHINFER_CUTLASS,
            FlashInferExperts,
            True,
            id="flashinfer-cutlass",
        ),
        pytest.param(
            NvFp4MoeBackend.FLASHINFER_TRTLLM,
            TrtLlmNvFp4ExpertsMonolithic,
            True,
            id="flashinfer-trtllm",
        ),
        pytest.param(
            NvFp4MoeBackend.FLASHINFER_B12X,
            FlashInferB12xExperts,
            True,
            id="flashinfer-b12x",
        ),
        pytest.param(
            NvFp4MoeBackend.VLLM_CUTLASS,
            CutlassExpertsFp4,
            False,
            id="vllm-cutlass",
        ),
        pytest.param(
            NvFp4MoeBackend.MARLIN,
            MarlinExperts,
            False,
            id="marlin",
        ),
    ],
)
def test_quark_nvfp4_moe_use_global_sf_matches_modelopt_contract(
    monkeypatch: pytest.MonkeyPatch,
    backend: NvFp4MoeBackend,
    experts_cls: type,
    expect_global_sf: bool,
):
    """`QuarkNvfp4MoEMethod` must match `ModelOptNvFp4FusedMoE`'s
    `use_global_sf` contract: allocate global input scales under FlashInfer
    backends and local input scales otherwise."""
    layer, method = _make_quark_nvfp4_layer_and_method(
        monkeypatch,
        backend,
        experts_cls,
        num_experts=2,
        global_num_experts=6,
    )
    expected_rows = 6 if expect_global_sf else 2
    assert method.use_global_sf is expect_global_sf
    assert layer.w13_input_scale_2.shape == (expected_rows, 2)
    assert layer.w2_input_scale_2.shape == (expected_rows,)


def test_quark_nvfp4_moe_ep_asymmetric_two_rank_global_input_scales(
    monkeypatch: pytest.MonkeyPatch,
):
    """Under 2-rank FlashInfer EP with asymmetric per-expert input scales,
    both ranks must load all global input scales via `RoutedExperts.weight_loader`
    and converge to identical global amax so sender quantization (`a1_gscale`)
    matches receiver alpha fusion (`g1_alphas`) on cold start and direct reload."""
    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    fake_model_config = SimpleNamespace(
        quantization="quark",
        word_embeddings_untied_by_checkpoint=False,
    )

    def _make_ep_rank(local_global_ids: list[int]):
        layer, method = _make_quark_nvfp4_layer_and_method(
            monkeypatch,
            NvFp4MoeBackend.FLASHINFER_CUTLASS,
            FlashInferExperts,
            num_experts=2,
            global_num_experts=4,
        )
        # Attach the minimal RoutedExperts attributes used by weight_loader.
        layer.quant_config = None
        layer.layer_name = "layers.0.mlp.experts"
        layer.shared_expert_online_loader = None
        layer.expert_map_manager = SimpleNamespace(num_fused_shared_experts=0)
        id_map = {gid: lid for lid, gid in enumerate(local_global_ids)}
        layer._map_global_expert_id_to_local_expert_id = lambda gid: id_map.get(gid, -1)
        layer._to_scalar = RoutedExperts._to_scalar
        layer._load_single_value = RoutedExperts._load_single_value.__get__(
            layer, type(layer)
        )
        return layer, method

    def _load_global_input_scales(
        layer: torch.nn.Module,
        a13_per_expert: list[tuple[float, float]],
        a2_per_expert: list[float],
    ) -> None:
        layer.w13_input_scale_2.data.zero_()
        layer.w2_input_scale_2.data.zero_()
        for gid, (s_w1, s_w3) in enumerate(a13_per_expert):
            assert RoutedExperts.weight_loader(
                layer,
                layer.w13_input_scale_2,
                torch.tensor([s_w1], dtype=torch.float32),
                "w13_input_scale_2",
                "w1",
                gid,
                return_success=True,
            )
            assert RoutedExperts.weight_loader(
                layer,
                layer.w13_input_scale_2,
                torch.tensor([s_w3], dtype=torch.float32),
                "w13_input_scale_2",
                "w3",
                gid,
                return_success=True,
            )
        for gid, s_w2 in enumerate(a2_per_expert):
            assert RoutedExperts.weight_loader(
                layer,
                layer.w2_input_scale_2,
                torch.tensor([s_w2], dtype=torch.float32),
                "w2_input_scale_2",
                "w2",
                gid,
                return_success=True,
            )

    rank0_layer, rank0_method = _make_ep_rank([0, 1])
    rank1_layer, rank1_method = _make_ep_rank([2, 3])
    _fill_checkpoint_weights(rank0_layer, seed=10)
    _fill_checkpoint_weights(rank1_layer, seed=20)
    raw_r0_w13_s2 = torch.tensor([1.5, 2.0], dtype=torch.float32)
    raw_r1_w13_s2 = torch.tensor([3.0, 5.0], dtype=torch.float32)
    raw_r0_w2_s2 = torch.tensor([1.25, 1.75], dtype=torch.float32)
    raw_r1_w2_s2 = torch.tensor([2.5, 3.5], dtype=torch.float32)
    rank0_layer.w13_weight_scale_2.data.copy_(raw_r0_w13_s2[:, None].expand(2, 2))
    rank1_layer.w13_weight_scale_2.data.copy_(raw_r1_w13_s2[:, None].expand(2, 2))
    rank0_layer.w2_weight_scale_2.data.copy_(raw_r0_w2_s2)
    rank1_layer.w2_weight_scale_2.data.copy_(raw_r1_w2_s2)

    # Asymmetric across ranks: rank 0 local experts are small, rank 1 holds the max.
    a13_cold = [(0.25, 0.5), (0.5, 0.25), (2.0, 1.0), (1.5, 4.0)]
    a2_cold = [0.25, 0.5, 1.5, 3.0]
    _load_global_input_scales(rank0_layer, a13_cold, a2_cold)
    _load_global_input_scales(rank1_layer, a13_cold, a2_cold)

    run_model_pwal(rank0_layer, fake_model_config, torch.device("cpu"))
    run_model_pwal(rank1_layer, fake_model_config, torch.device("cpu"))

    assert rank0_method.moe_quant_config is not None
    assert rank1_method.moe_quant_config is not None
    # Both ranks must agree on global amax (4.0 for w13, 3.0 for w2).
    assert torch.allclose(rank0_layer.w13_input_scale, torch.full((2,), 4.0))
    assert torch.allclose(rank1_layer.w13_input_scale, torch.full((2,), 4.0))
    assert torch.allclose(rank0_layer.w2_input_scale, torch.full((2,), 3.0))
    assert torch.allclose(rank1_layer.w2_input_scale, torch.full((2,), 3.0))
    # Sender quantization (rank 0 a1_gscale) x receiver alpha (rank 1 g1_alphas)
    # must recover exact raw weight global scale without cross-rank drift.
    assert torch.allclose(
        rank0_method.moe_quant_config.a1_gscale
        * rank1_method.moe_quant_config.g1_alphas,
        raw_r1_w13_s2,
    )
    assert torch.allclose(
        rank1_method.moe_quant_config.a2_gscale
        * rank0_method.moe_quant_config.g2_alphas,
        raw_r0_w2_s2,
    )

    # Direct reload must restore global (4, 2) / (4,) views, flip which rank
    # holds the max, converge both ranks, and preserve all kernel addresses.
    r0_cold_ptrs = {
        n: t.detach().data_ptr()
        for n, t in _kernel_tensors(rank0_layer, rank0_method).items()
    }
    r1_cold_ptrs = {
        n: t.detach().data_ptr()
        for n, t in _kernel_tensors(rank1_layer, rank1_method).items()
    }
    begin_direct_reload(rank0_layer)
    begin_direct_reload(rank1_layer)
    assert rank0_layer.w13_input_scale_2.shape == (4, 2)
    assert rank1_layer.w13_input_scale_2.shape == (4, 2)
    assert rank0_layer.w2_input_scale_2.shape == (4,)
    assert rank1_layer.w2_input_scale_2.shape == (4,)

    _fill_checkpoint_weights(rank0_layer, seed=11)
    _fill_checkpoint_weights(rank1_layer, seed=21)
    rank0_layer.w13_weight_scale_2.data.copy_(raw_r0_w13_s2[:, None].expand(2, 2))
    rank1_layer.w13_weight_scale_2.data.copy_(raw_r1_w13_s2[:, None].expand(2, 2))
    rank0_layer.w2_weight_scale_2.data.copy_(raw_r0_w2_s2)
    rank1_layer.w2_weight_scale_2.data.copy_(raw_r1_w2_s2)
    a13_reload = [(8.0, 2.0), (1.0, 0.5), (0.5, 0.25), (0.25, 0.5)]
    a2_reload = [6.0, 1.0, 0.5, 0.25]
    _load_global_input_scales(rank0_layer, a13_reload, a2_reload)
    _load_global_input_scales(rank1_layer, a13_reload, a2_reload)

    finish_direct_reload(rank0_layer, fake_model_config, torch.device("cpu"))
    finish_direct_reload(rank1_layer, fake_model_config, torch.device("cpu"))

    assert torch.allclose(rank0_layer.w13_input_scale, torch.full((2,), 8.0))
    assert torch.allclose(rank1_layer.w13_input_scale, torch.full((2,), 8.0))
    assert torch.allclose(rank0_layer.w2_input_scale, torch.full((2,), 6.0))
    assert torch.allclose(rank1_layer.w2_input_scale, torch.full((2,), 6.0))
    assert {
        n: t.data_ptr() for n, t in _kernel_tensors(rank0_layer, rank0_method).items()
    } == r0_cold_ptrs
    assert {
        n: t.data_ptr() for n, t in _kernel_tensors(rank1_layer, rank1_method).items()
    } == r1_cold_ptrs
