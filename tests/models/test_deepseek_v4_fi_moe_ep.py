# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import regex as re
import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.config.kernel import (
    FLASHINFER_MOE_EP_BACKENDS,
    FLASHINFER_MOE_EP_CUTEDSL,
    FLASHINFER_MOE_EP_DEEP_GEMM,
    MEGA_MOE_BACKENDS,
    NATIVE_MEGA_MOE_BACKENDS,
    PASSTHROUGH_ALL2ALL_BACKEND,
    bind_passthrough_all2all_backend,
    validate_flashinfer_moe_ep_model,
)
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.fused_moe import flashinfer_moe_ep as fi_ep
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEQuantConfig,
    RoutingMethodType,
    fp8_w8a8_moe_quant_config,
    nvfp4_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts import flashinfer_moe_ep as fi_experts
from vllm.model_executor.layers.fused_moe.experts.flashinfer_moe_ep import (
    FlashInferMoeEpExperts,
    epilogue_from_quant_config,
    sm107_nvfp4_epilogue,
)
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    Fp8MoeBackend,
    map_fp8_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    backend_to_kernel_cls as fp8_backend_to_kernel_cls,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    FLASHINFER_MOE_EP_MXFP4_BACKENDS,
    Mxfp4MoeBackend,
    convert_weight_to_mxfp4_moe_kernel_format,
    make_mxfp4_moe_quant_config,
    map_mxfp4_backend,
    mxfp4_round_up_hidden_size_and_intermediate_size,
    select_deepseek_v4_mxfp4_moe_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    backend_to_kernel_cls as mxfp4_backend_to_kernel_cls,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    convert_to_nvfp4_moe_kernel_format,
    map_nvfp4_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    backend_to_kernel_cls as nvfp4_backend_to_kernel_cls,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.passthrough import (
    PassThroughPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
    kFp8StaticTensorSym,
    kMxfp4Static,
    kNvfp4Dynamic,
    kNvfp4Static,
)
from vllm.platforms.interface import DeviceCapability
from vllm.utils.argparse_utils import FlexibleArgumentParser


def test_flashinfer_backends_are_megakernels_outside_the_native_model_path():
    assert FLASHINFER_MOE_EP_BACKENDS <= MEGA_MOE_BACKENDS
    assert FLASHINFER_MOE_EP_BACKENDS.isdisjoint(NATIVE_MEGA_MOE_BACKENDS)


def test_only_deep_gemm_backend_is_dsv4_specific():
    validate_flashinfer_moe_ep_model(
        FLASHINFER_MOE_EP_CUTEDSL,
        ["MixtralForCausalLM"],
    )
    with pytest.raises(ValueError, match="only supported for DeepSeek-V4"):
        validate_flashinfer_moe_ep_model(
            FLASHINFER_MOE_EP_DEEP_GEMM,
            ["MixtralForCausalLM"],
        )
    validate_flashinfer_moe_ep_model(
        FLASHINFER_MOE_EP_DEEP_GEMM,
        ["DeepseekV4ForCausalLM"],
    )


@pytest.mark.parametrize(
    "architectures",
    [["KimiK3ForConditionalGeneration"], ["MixtralForCausalLM"]],
)
def test_native_deep_gemm_mega_moe_not_arch_gated(architectures):
    """Models validate native deep_gemm mega constraints at construction time."""
    validate_flashinfer_moe_ep_model("deep_gemm_mega_moe", architectures)


def test_non_fi_backend_ignores_architectures():
    validate_flashinfer_moe_ep_model("auto", ["MixtralForCausalLM"])


@pytest.mark.parametrize("pipeline_parallel_size", [1, 2])
@pytest.mark.parametrize("moe_backend", sorted(MEGA_MOE_BACKENDS))
def test_token_sharding_backends_enable_dsv4_sequence_parallel(
    moe_backend: str, pipeline_parallel_size: int
):
    from vllm.models.deepseek_v4.nvidia.model import _use_sequence_parallel

    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pipeline_parallel_size,
            enable_expert_parallel=True,
            tensor_parallel_size=8,
            data_parallel_size=1,
        ),
        kernel_config=SimpleNamespace(moe_backend=moe_backend),
    )
    assert _use_sequence_parallel(vllm_config)


def test_dsv4_requests_pre_fc2_router_weight_placement():
    dsv4 = SimpleNamespace(routing_method=RoutingMethodType.DeepseekV4)
    default = SimpleNamespace(routing_method=RoutingMethodType.Default)
    assert fi_ep.apply_topk_in_fc1(dsv4)
    assert not fi_ep.apply_topk_in_fc1(default)


def test_backend_specs_preserve_weight_format_contracts():
    cutedsl = fi_ep.flashinfer_moe_ep_backend_spec(FLASHINFER_MOE_EP_CUTEDSL)
    assert cutedsl.kernel == "cutedsl"
    assert cutedsl.weight_formats == frozenset({"nvfp4", "mxfp4", "fp8_block"})

    deep_gemm = fi_ep.flashinfer_moe_ep_backend_spec(FLASHINFER_MOE_EP_DEEP_GEMM)
    assert deep_gemm.kernel == "deep_gemm"
    assert deep_gemm.weight_formats == frozenset({"mxfp4"})


def _megakernel_moe(moe_backend: str, **overrides) -> SimpleNamespace:
    fields = dict(
        moe_backend=moe_backend,
        moe_parallel_config=SimpleNamespace(
            use_ep=True, use_batched_activation_format=False
        ),
        is_act_and_mul=True,
        activation=MoEActivation.SILU,
        has_hash_routing=False,
        require_decomposed_backend=False,
        require_partial_expert_execution=False,
        require_routing_replay_capture=False,
        routing_method=RoutingMethodType.DeepseekV4,
        router_logits_dtype=torch.float32,
        hidden_dim=256,
        is_lora_enabled=False,
        skip_final_all_reduce=False,
        in_dtype=torch.bfloat16,
        has_bias=False,
        swiglu_alpha=None,
        swiglu_beta=None,
        qat_activation_key=None,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _is_supported(moe, weight_key, activation_key) -> tuple[bool, str]:
    supported, reason = FlashInferMoeEpExperts.is_supported_config(
        FlashInferMoeEpExperts,
        moe,
        weight_key,
        activation_key,
        mk.FusedMoEActivationFormat.Standard,
    )
    return supported, reason or ""


@pytest.fixture
def megakernel_host(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A vLLM config without DBO/EPLB/weight transfer, on a supported device."""
    config = SimpleNamespace(
        weight_transfer_config=None,
        parallel_config=SimpleNamespace(
            enable_dbo=False, enable_eplb=False, enable_elastic_ep=False
        ),
    )
    monkeypatch.setattr(fi_ep, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(
        FlashInferMoeEpExperts, "_supports_current_device", staticmethod(lambda: True)
    )
    monkeypatch.setattr(fi_ep, "_current_capability", lambda: (10, 0))
    return config


@pytest.mark.parametrize(
    "capability, supported, sm107",
    [
        (DeviceCapability(10, 0), True, False),
        (DeviceCapability(10, 7), True, True),
        (DeviceCapability(12, 0), False, False),
        (None, False, False),
    ],
    ids=["sm100", "sm107", "sm120", "unknown"],
)
def test_device_gate_admits_sm107(monkeypatch, capability, supported, sm107):
    monkeypatch.setattr(
        fi_ep.current_platform, "get_device_capability", lambda: capability
    )
    assert fi_ep.supports_current_device() is supported
    assert FlashInferMoeEpExperts._supports_current_device() is supported
    assert fi_ep.is_sm107_device() is sm107


def test_megakernel_requires_expert_parallel(megakernel_host):
    """The oracle rejects the megakernel through the experts' support check."""
    moe = _megakernel_moe(FLASHINFER_MOE_EP_CUTEDSL)
    assert _is_supported(moe, kNvfp4Static, kNvfp4Dynamic) == (True, "")

    moe.moe_parallel_config.use_ep = False
    supported, reason = _is_supported(moe, kNvfp4Static, kNvfp4Dynamic)
    assert not supported and "parallel config" in reason


def test_megakernel_reports_its_own_constraints(megakernel_host):
    """Constraints the framework does not know about surface as reasons."""
    _, reason = _is_supported(
        _megakernel_moe(FLASHINFER_MOE_EP_CUTEDSL), kNvfp4Static, None
    )
    assert "A16 activations" in reason

    deep_gemm = _megakernel_moe(
        FLASHINFER_MOE_EP_DEEP_GEMM, routing_method=RoutingMethodType.Renormalize
    )
    _, reason = _is_supported(deep_gemm, kMxfp4Static, None)
    assert "routing method" in reason

    megakernel_host.parallel_config.enable_eplb = True
    _, reason = _is_supported(
        _megakernel_moe(FLASHINFER_MOE_EP_DEEP_GEMM), kMxfp4Static, None
    )
    assert reason.endswith("EPLB")


def test_sm107_admits_cutedsl_and_refuses_deep_gemm(monkeypatch, megakernel_host):
    """SM107 runs the CuTeDSL megakernel for NVFP4 and MXFP4 checkpoints, and
    MXFP4 layers select it; the DeepGEMM megakernel stays on SM100/SM103."""
    monkeypatch.setattr(fi_ep, "_current_capability", lambda: (10, 7))

    cutedsl = _megakernel_moe(
        FLASHINFER_MOE_EP_CUTEDSL,
        activation_format=mk.FusedMoEActivationFormat.Standard,
    )
    assert _is_supported(cutedsl, kNvfp4Static, kNvfp4Dynamic) == (True, "")
    assert select_deepseek_v4_mxfp4_moe_backend(cutedsl) == (
        Mxfp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL,
        FlashInferMoeEpExperts,
    )
    deep_gemm = _megakernel_moe(FLASHINFER_MOE_EP_DEEP_GEMM)
    supported, reason = _is_supported(deep_gemm, kMxfp4Static, None)
    assert not supported and "MXFP4 weights on this GPU" in reason

    monkeypatch.setattr(fi_ep, "_current_capability", lambda: (10, 0))
    assert _is_supported(deep_gemm, kMxfp4Static, None) == (True, "")


def test_sm107_eplb_requires_fixed_ep(monkeypatch, megakernel_host):
    parallel_config = megakernel_host.parallel_config
    parallel_config.enable_eplb = True
    moe = _megakernel_moe(FLASHINFER_MOE_EP_CUTEDSL)

    monkeypatch.setattr(fi_ep, "_current_capability", lambda: (10, 7))
    assert _is_supported(moe, kNvfp4Static, kNvfp4Dynamic) == (True, "")
    assert _is_supported(moe, kMxfp4Static, None) == (True, "")

    parallel_config.enable_elastic_ep = True
    supported, reason = _is_supported(moe, kNvfp4Static, kNvfp4Dynamic)
    assert not supported and reason.endswith("Elastic EP on SM107")
    supported, reason = _is_supported(moe, kMxfp4Static, None)
    assert not supported and reason.endswith("Elastic EP on SM107")

    parallel_config.enable_elastic_ep = False
    monkeypatch.setattr(fi_ep, "_current_capability", lambda: (10, 0))
    assert _is_supported(moe, kNvfp4Static, kNvfp4Dynamic) == (True, "")


def test_sm107_epilogue_uses_checkpoint_activation_scales(monkeypatch):
    """The layer maxima of the activation scales set the norm constants and
    scale the alphas in place, so they keep aliasing the layer's tensors."""
    monkeypatch.setattr(
        fi_experts, "get_ep_group", lambda: SimpleNamespace(world_size=1)
    )
    g1 = torch.tensor([1e-4, 2e-4])
    g2 = torch.tensor([3e-4, 4e-4])
    g1_orig, g2_orig = g1.clone(), g2.clone()

    epilogue = sm107_nvfp4_epilogue(
        fi_ep.FlashInferMoeEpEpilogue(fc1_alpha=g1, fc2_alpha=g2),
        torch.tensor([[1e-3, 1e-3], [4e-3, 4e-3]]),
        torch.tensor([1e-4, 5e-4]),
    )

    assert epilogue.input_norm_const == pytest.approx(1 / 4e-3)
    assert epilogue.fc1_alpha is not None and epilogue.fc2_alpha is not None
    assert epilogue.fc1_alpha.data_ptr() == g1.data_ptr()
    assert epilogue.fc2_alpha.data_ptr() == g2.data_ptr()
    torch.testing.assert_close(epilogue.fc1_alpha, g1_orig * 4e-3, rtol=1e-6, atol=0)
    torch.testing.assert_close(epilogue.fc2_alpha, g2_orig * 5e-4, rtol=1e-6, atol=0)
    fc1_norm_const = epilogue.fc1_norm_const
    assert fc1_norm_const is not None
    assert fc1_norm_const.dtype == torch.float32 and fc1_norm_const.is_contiguous()
    torch.testing.assert_close(fc1_norm_const, torch.full((2,), 1 / 5e-4))


@pytest.mark.parametrize(
    "w13_input_scale, w2_input_scale, match",
    [
        (
            torch.tensor([[1e-3, float("nan")]]),
            torch.tensor([1e-3]),
            re.escape("got inf (w13) and 0.001"),
        ),
        (
            torch.tensor([[1e-3, 1e-3]]),
            torch.tensor([float("inf")]),
            re.escape("and inf (w2)"),
        ),
        (torch.zeros(1, 2), torch.zeros(1), "activation input scales"),
        (None, torch.tensor([1e-3]), "activation input scales"),
    ],
    ids=["nan", "inf", "all-zero", "missing"],
)
def test_sm107_epilogue_rejects_invalid_activation_scales(
    monkeypatch, w13_input_scale, w2_input_scale, match
):
    monkeypatch.setattr(
        fi_experts, "get_ep_group", lambda: SimpleNamespace(world_size=1)
    )
    epilogue = fi_ep.FlashInferMoeEpEpilogue(
        fc1_alpha=torch.ones(1), fc2_alpha=torch.ones(1)
    )
    with pytest.raises(ValueError, match=match) as error:
        sm107_nvfp4_epilogue(epilogue, w13_input_scale, w2_input_scale)
    assert "activation input scales" in str(error.value)


def test_block_fp8_weights_run_on_hopper_and_fp4_on_blackwell(
    megakernel_host, monkeypatch: pytest.MonkeyPatch
):
    cutedsl = _megakernel_moe(
        FLASHINFER_MOE_EP_CUTEDSL, routing_method=RoutingMethodType.Renormalize
    )
    monkeypatch.setattr(fi_ep, "_current_capability", lambda: (9, 0))
    quant_config = fp8_w8a8_moe_quant_config(
        w1_scale=None, w2_scale=None, block_shape=[128, 128]
    )
    assert fi_ep.sm90_weight_format(quant_config) == "fp8_block"
    assert _is_supported(cutedsl, kFp8Static128BlockSym, kFp8Dynamic128Sym) == (
        True,
        "",
    )
    _, reason = _is_supported(cutedsl, kNvfp4Static, kNvfp4Dynamic)
    assert "NVFP4 weights on this GPU" in reason

    monkeypatch.setattr(fi_ep, "_current_capability", lambda: (10, 0))
    assert fi_ep.sm90_weight_format(quant_config) is None
    _, reason = _is_supported(cutedsl, kFp8Static128BlockSym, kFp8Dynamic128Sym)
    assert "FP8_BLOCK weights on this GPU" in reason

    deep_gemm = _megakernel_moe(FLASHINFER_MOE_EP_DEEP_GEMM)
    _, reason = _is_supported(deep_gemm, kFp8Static128BlockSym, kFp8Dynamic128Sym)
    assert "FP8_BLOCK weights" in reason

    # The kernel quantizes bf16 activations per 1x128 group itself.
    monkeypatch.setattr(fi_ep, "_current_capability", lambda: (9, 0))
    _, reason = _is_supported(cutedsl, kFp8Static128BlockSym, kFp8StaticTensorSym)
    assert "with block FP8" in reason


def test_mxfp4_weights_run_packed_on_hopper_without_eplb(
    megakernel_host, monkeypatch: pytest.MonkeyPatch
):
    """Hopper runs MXFP4 checkpoints on the CuTeDSL megakernel as loaded.

    FlashInfer keeps a per-expert scale of those weights that EPLB cannot move,
    so EPLB is rejected. FlashInfer's DeepGEMM kernel targets Blackwell.
    """
    monkeypatch.setattr(fi_ep, "_current_capability", lambda: (9, 0))
    cutedsl = _megakernel_moe(FLASHINFER_MOE_EP_CUTEDSL)
    assert _is_supported(cutedsl, kMxfp4Static, None) == (True, "")
    _, reason = _is_supported(
        _megakernel_moe(FLASHINFER_MOE_EP_DEEP_GEMM), kMxfp4Static, None
    )
    assert "FlashInfer DeepGEMM kernel on Hopper" in reason

    tensors = tuple(torch.zeros(2, 2, dtype=torch.uint8) for _ in range(4))
    weights = fi_ep.mxfp4_moe_ep_weights(FLASHINFER_MOE_EP_CUTEDSL, *tensors)
    assert all(
        out is src
        for out, src in zip(
            (weights.w13, weights.w2, weights.w13_scale, weights.w2_scale), tensors
        )
    )
    quant_config = make_mxfp4_moe_quant_config(
        Mxfp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL, w1_scale=None, w2_scale=None
    )
    assert fi_ep.sm90_weight_format(quant_config) == "mxfp4"

    megakernel_host.parallel_config.enable_eplb = True
    _, reason = _is_supported(cutedsl, kMxfp4Static, None)
    assert reason.endswith("EPLB")
    monkeypatch.setattr(fi_ep, "_current_capability", lambda: (10, 0))
    assert _is_supported(cutedsl, kMxfp4Static, None) == (True, "")
    assert fi_ep.sm90_weight_format(quant_config) is None


def test_megakernels_are_oracle_backends():
    """Quant methods reach the megakernel through the NVFP4/MXFP4/FP8 oracles."""
    nvfp4 = map_nvfp4_backend(FLASHINFER_MOE_EP_CUTEDSL)
    assert nvfp4 is NvFp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL
    assert nvfp4_backend_to_kernel_cls(nvfp4) == [FlashInferMoeEpExperts]

    assert map_mxfp4_backend(FLASHINFER_MOE_EP_DEEP_GEMM) == [
        Mxfp4MoeBackend.FLASHINFER_MOE_EP_DEEP_GEMM
    ]
    for backend in FLASHINFER_MOE_EP_MXFP4_BACKENDS:
        assert mxfp4_backend_to_kernel_cls(backend) == [FlashInferMoeEpExperts]
        # The megakernel takes the model's own dimensions.
        assert mxfp4_round_up_hidden_size_and_intermediate_size(
            backend, 2880, 2880
        ) == (2880, 2880)

    quant_config = make_mxfp4_moe_quant_config(
        Mxfp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL, w1_scale=None, w2_scale=None
    )
    assert quant_config is not None and quant_config.use_nvfp4_w4a4

    fp8 = map_fp8_backend(FLASHINFER_MOE_EP_CUTEDSL)
    assert fp8 is Fp8MoeBackend.FLASHINFER_MOE_EP_CUTEDSL
    assert fp8_backend_to_kernel_cls(fp8) == [FlashInferMoeEpExperts]


def test_megakernel_is_a_modular_kernel_with_pass_through_stages():
    """The megakernel plugs into `FusedMoEKernel` like any other experts impl.

    Routing stays outside (top-k ids in), dispatch and combine happen inside,
    so prepare passes tokens through untouched and finalize has nothing to do.
    """
    moe = make_dummy_moe_config(
        num_experts=8, experts_per_token=2, hidden_dim=256, intermediate_size=128
    )
    quant_config = FusedMoEQuantConfig.make("nvfp4", weight_dtype="nvfp4")
    kernel = mk.FusedMoEKernel(
        PassThroughPrepareAndFinalize(),
        FlashInferMoeEpExperts(moe, quant_config),
    )

    assert not kernel.is_monolithic
    assert kernel.prepare_finalize.output_is_reduced()
    # Generic stages: the int32 top-k ids the megakernel wants are its concern.
    assert kernel.prepare_finalize.topk_indices_dtype() is None
    assert kernel.fused_experts.expects_unquantized_inputs
    reduce_impl = kernel.fused_experts.finalize_weight_and_reduce_impl()  # type: ignore[attr-defined]
    assert isinstance(reduce_impl, TopKWeightAndReduceNoOP)
    assert kernel.fused_experts.workspace_shapes(  # type: ignore[attr-defined]
        16, 256, 256, 2, 8, 8, None, MoEActivation.SILU
    ) == ((0,), (0,), (16, 256))

    tokens = torch.zeros(4, 256, dtype=torch.bfloat16)
    prepared = kernel.prepare_finalize.prepare(  # type: ignore[attr-defined]
        tokens,
        torch.ones(4, 2),
        torch.zeros(4, 2, dtype=torch.int32),
        8,
        None,
        False,
        quant_config,
    )
    assert prepared[0] is tokens and all(item is None for item in prepared[1:])


def test_epilogue_takes_the_weight_global_scales_from_the_quant_config():
    """The canonical `g1/g2_alphas` become the per-expert fc1/fc2 alphas and
    keep aliasing the layer's tensors, so EPLB permutations reach the kernel."""
    g1_alphas = torch.tensor([1.0, 2.0])
    g2_alphas = torch.tensor([3.0, 4.0])
    quant_config = nvfp4_moe_quant_config(
        g1_alphas=g1_alphas,
        g2_alphas=g2_alphas,
        a1_gscale=torch.ones(2),
        a2_gscale=torch.ones(2),
        w1_scale=torch.ones(2, 4, 1),
        w2_scale=torch.ones(2, 2, 1),
    )

    epilogue = epilogue_from_quant_config(quant_config)

    assert epilogue.fc1_alpha is not None and epilogue.fc2_alpha is not None
    assert epilogue.fc1_alpha.data_ptr() == g1_alphas.data_ptr()
    assert epilogue.fc2_alpha.data_ptr() == g2_alphas.data_ptr()
    # Activations are quantized dynamically: no norm constants.
    assert epilogue.input_norm_const == 1.0 and epilogue.fc1_norm_const is None


def test_epilogue_rejects_unloaded_weight_global_scales():
    quant_config = nvfp4_moe_quant_config(
        g1_alphas=torch.tensor([1.0, float("nan")]),
        g2_alphas=torch.ones(2),
        a1_gscale=torch.ones(2),
        a2_gscale=torch.ones(2),
        w1_scale=torch.ones(2, 4, 1),
        w2_scale=torch.ones(2, 2, 1),
    )
    with pytest.raises(ValueError, match="g1_alphas"):
        epilogue_from_quant_config(quant_config)


def test_mxfp4_checkpoints_keep_the_default_epilogue():
    """MXFP4 has no per-tensor global scales; the megakernel needs no alphas."""
    quant_config = FusedMoEQuantConfig.make("nvfp4", weight_dtype="mxfp4")
    assert epilogue_from_quant_config(quant_config) == fi_ep.FlashInferMoeEpEpilogue()


def test_nvfp4_kernel_format_passes_megakernel_weights_through():
    """The megakernel takes the canonical tensors as they are; the oracle must
    not reject or reshape them."""
    tensors = tuple(torch.arange(4.0).reshape(2, 2) + i for i in range(8))
    converted = convert_to_nvfp4_moe_kernel_format(  # type: ignore[misc]
        NvFp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL,
        SimpleNamespace(),
        *tensors,
        is_act_and_mul=True,
    )
    assert all(out is src for out, src in zip(converted, tensors))


def test_mxfp4_kernel_format_passes_megakernel_weights_through_on_sm107(monkeypatch):
    """SM107 takes MXFP4 experts as stored; SM100/SM103 still get bf16."""
    w13 = torch.zeros(2, 64, 32, dtype=torch.uint8)
    w2 = torch.zeros(2, 64, 16, dtype=torch.uint8)
    w13_scale = torch.full((2, 64, 2), 127, dtype=torch.uint8)
    w2_scale = torch.full((2, 64, 1), 127, dtype=torch.uint8)
    # E2M1 1.0 in the low nibble of the first byte, at block scale 2**1.
    w13[0, 0, 0] = 0x02
    w13_scale[0, 0, 0] = 128
    tensors = (w13, w2, w13_scale, w2_scale)

    layer = torch.nn.Module()
    layer.moe_config = make_dummy_moe_config()
    layer.moe_config.moe_backend = FLASHINFER_MOE_EP_CUTEDSL

    def convert():
        return convert_weight_to_mxfp4_moe_kernel_format(
            Mxfp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL,
            FlashInferMoeEpExperts,
            layer,
            *tensors,
        )

    monkeypatch.setattr(fi_ep, "_current_capability", lambda: (10, 7))
    assert all(out is src for out, src in zip(convert(), tensors))

    monkeypatch.setattr(fi_ep, "_current_capability", lambda: (10, 0))
    w13_out, w2_out, w13_scale_out, w2_scale_out, _, _ = convert()
    expected_w13 = torch.zeros(2, 64, 64, dtype=torch.bfloat16)
    expected_w13[0, 0, 0] = 2.0
    assert torch.equal(w13_out, expected_w13)
    assert torch.equal(w2_out, torch.zeros(2, 64, 32, dtype=torch.bfloat16))
    assert w13_scale_out is None and w2_scale_out is None


def test_passthrough_all2all_backend_selects_the_pass_through_stages():
    """`all2all_backend="passthrough"` is how the oracles get the
    pass-through prepare/finalize."""
    moe = make_dummy_moe_config(
        num_experts=8, experts_per_token=2, hidden_dim=256, intermediate_size=128
    )
    moe.moe_parallel_config = replace(
        moe.moe_parallel_config, all2all_backend=PASSTHROUGH_ALL2ALL_BACKEND
    )
    assert not moe.moe_parallel_config.use_all2all_kernels

    prepare_finalize = maybe_make_prepare_finalize(
        moe, FusedMoEQuantConfig.make("nvfp4", weight_dtype="nvfp4")
    )

    assert isinstance(prepare_finalize, PassThroughPrepareAndFinalize)


def test_passthrough_all2all_backend_is_not_a_cli_choice():
    """Users cannot pick the passthrough all2all backend explicitly."""
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    with pytest.raises(SystemExit):
        parser.parse_args(["--all2all-backend", PASSTHROUGH_ALL2ALL_BACKEND])
    parser.parse_args(["--all2all-backend", "deepep_low_latency"])


def test_megakernel_moe_backend_binds_the_all2all_backend():
    """A megakernel deployment gets its all2all backend by default."""
    parallel = SimpleNamespace(all2all_backend="allgather_reducescatter")
    bind_passthrough_all2all_backend(FLASHINFER_MOE_EP_CUTEDSL, parallel)
    assert parallel.all2all_backend == PASSTHROUGH_ALL2ALL_BACKEND
    bind_passthrough_all2all_backend(FLASHINFER_MOE_EP_CUTEDSL, parallel)

    with pytest.raises(ValueError, match="cannot be paired"):
        bind_passthrough_all2all_backend(
            FLASHINFER_MOE_EP_DEEP_GEMM,
            SimpleNamespace(all2all_backend="deepep_low_latency"),
        )
    with pytest.raises(ValueError, match="only valid with"):
        bind_passthrough_all2all_backend(
            "flashinfer_trtllm",
            SimpleNamespace(all2all_backend=PASSTHROUGH_ALL2ALL_BACKEND),
        )

    untouched = SimpleNamespace(all2all_backend="deepep_low_latency")
    bind_passthrough_all2all_backend("flashinfer_trtllm", untouched)
    assert untouched.all2all_backend == "deepep_low_latency"


def _make_fake_nvlink_api():
    """Minimal fake FlashInfer #10057 API enforcing `#10057` geometry contracts."""

    def _ns(name: str):
        return type(name, (SimpleNamespace,), {})

    Sm103NVLinkConfig = _ns("Sm103_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig")
    Sm107NVLinkConfig = _ns("Sm107_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig")
    Prequantized = _ns("PrequantizedMoEWeights")
    PrequantizedWithShared = type(
        "PrequantizedMoEWeightsWithSharedExpert", (Prequantized,), {}
    )

    class MoEEpTensors(SimpleNamespace):
        def __init__(
            self,
            hidden_states,
            topk_ids,
            topk_weights,
            *,
            fc1_alpha=None,
            fc2_alpha=None,
            fc1_norm_const=None,
            output=None,
            runtime_max_tokens_per_rank=None,
        ):
            super().__init__(
                hidden_states=hidden_states,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                fc1_alpha=fc1_alpha,
                fc2_alpha=fc2_alpha,
                fc1_norm_const=fc1_norm_const,
                output=output,
                runtime_max_tokens_per_rank=runtime_max_tokens_per_rank,
            )

    created_layers: list[object] = []

    def _leg(e: int, r: int, c: int, pack: int = 2):
        return (
            torch.zeros(e, r, c // pack, dtype=torch.uint8).transpose(1, 2),
            torch.zeros(e, r * (c // 32), dtype=torch.uint8),
        )

    class FakeMegaLayer:
        supports_output_view = True

        def __init__(self, bootstrap, fleet_params, weight_pack, backend):
            hidden = fleet_params.token_hidden_size
            cfg = backend.megakernel
            if isinstance(cfg, (Sm103NVLinkConfig, Sm107NVLinkConfig)):
                assert hidden % 512 == 0 and cfg.intermediate_size % 128 == 0
                assert cfg.top_k <= 32
                if getattr(cfg, "shared_expert", None) is not None:
                    assert weight_pack.shared_w13.shape == (
                        2 * cfg.intermediate_size,
                        hidden,
                    )
            self.bootstrap = bootstrap
            self.fleet_params = fleet_params
            self.weight_pack = weight_pack
            self.backend = backend
            self.warmup_calls: list[MoEEpTensors] = []
            self.stage_calls: list[MoEEpTensors] = []
            self.forward_calls: list[tuple[MoEEpTensors, object, bool]] = []
            self.workspace_out = torch.empty(
                fleet_params.max_tokens_per_rank, hidden, dtype=torch.bfloat16
            )
            nl = max(1, fleet_params.num_experts // bootstrap.world_size)
            inter = cfg.intermediate_size
            routed = (_leg(nl, 2 * inter, hidden), _leg(nl, hidden, inter))
            shared = (
                (_leg(1, 2 * inter, hidden, 1), _leg(1, hidden, inter, 1))
                if getattr(cfg, "shared_expert", None) is not None
                else ()
            )
            self._transformed = routed + shared
            created_layers.append(self)

        def get_transformed_weights(self):
            return self._transformed

        def warmup(self, tensors, workspace=None):
            self.warmup_calls.append(tensors)

        def stage_inputs(self, tensors, workspace=None):
            self.stage_calls.append(tensors)

        def forward(self, tensors, workspace=None, return_workspace_view=False):
            self.forward_calls.append((tensors, workspace, return_workspace_view))
            rows = tensors.hidden_states.shape[0]
            view = self.workspace_out[:rows]
            view.fill_(float(tensors.runtime_max_tokens_per_rank or rows))
            if tensors.output is not None:
                tensors.output.copy_(view)
                return tensors.output
            return view if return_workspace_view else view.clone()

        def destroy(self):
            pass

    return SimpleNamespace(
        BootstrapConfig=_ns("BootstrapConfig"),
        DeepGemmMegaMoeConfig=_ns("DeepGemmMegaMoeConfig"),
        FleetParams=_ns("FleetParams"),
        MegaConfig=_ns("MegaConfig"),
        MoEEpMegaLayer=FakeMegaLayer,
        MoEEpTensors=MoEEpTensors,
        MoEWeightPack=_ns("MoEWeightPack"),
        Nvfp4CutedslMegaMoeConfig=_ns("Nvfp4CutedslMegaMoeConfig"),
        PrequantizedMoEWeights=Prequantized,
        PrequantizedMoEWeightsWithSharedExpert=PrequantizedWithShared,
        Sm90PullFp8MegaMoeConfig=_ns("Sm90PullFp8MegaMoeConfig"),
        Sm90Mxfp4MegaMoeConfig=_ns("Sm90Mxfp4MegaMoeConfig"),
        Sm107Nvfp4MegaMoeConfig=_ns("Sm107Nvfp4MegaMoeConfig"),
        Sm107Mxfp4MegaMoeConfig=_ns("Sm107Mxfp4MegaMoeConfig"),
        Sm103NVLinkOneSidedMegaMoeConfig=Sm103NVLinkConfig,
        Sm107NVLinkOneSidedMegaMoeConfig=Sm107NVLinkConfig,
        created_layers=created_layers,
    )


@pytest.fixture
def nvlink_api(monkeypatch: pytest.MonkeyPatch):
    api = _make_fake_nvlink_api()
    attrs = {
        "Sm103_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig": (
            api.Sm103NVLinkOneSidedMegaMoeConfig
        ),
        "Sm107_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig": (
            api.Sm107NVLinkOneSidedMegaMoeConfig
        ),
        "PrequantizedMoEWeightsWithSharedExpert": (
            api.PrequantizedMoEWeightsWithSharedExpert
        ),
    }
    monkeypatch.setattr(fi_ep, "_load_flashinfer_moe_ep_api", lambda: api)
    monkeypatch.setattr(fi_ep, "_moe_ep_attr", lambda name: attrs.get(name))
    monkeypatch.setattr(fi_ep, "_current_capability", lambda: (10, 3))
    monkeypatch.setattr(
        fi_ep,
        "get_ep_group",
        lambda: SimpleNamespace(
            world_size=4, rank_in_group=1, device_group="nccl_ep", cpu_group="gloo_ep"
        ),
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 1)
    return api


def _make_mxfp8_shared_mlp(
    hidden: int,
    inter: int,
    *,
    swiglu_limit: float | None = None,
    weight_dtype: torch.dtype = torch.float8_e4m3fn,
    scale_dtype: torch.dtype = torch.uint8,
    scale_attr: str = "weight_scale",
    scale_shape_13: tuple[int, int] | None = None,
    scale_shape_2: tuple[int, int] | None = None,
    with_bias: bool = False,
) -> torch.nn.Module:
    from vllm.model_executor.layers.activation import SiluAndMul, SiluAndMulWithClamp
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

    class DummyQM(QuantizeMethodBase):
        processed = False

        def create_weights(self, layer, *a, **kw):
            pass

        def process_weights_after_loading(self, layer):
            self.processed = True

        def apply(self, layer, x, bias=None):
            return x

    def _linear(r: int, c: int, s_shape: tuple[int, int]):
        lin = torch.nn.Module()
        lin.register_parameter(
            "weight",
            torch.nn.Parameter(
                torch.zeros(r, c, dtype=weight_dtype), requires_grad=False
            ),
        )
        lin.register_parameter(
            scale_attr,
            torch.nn.Parameter(
                torch.full(s_shape, 127, dtype=scale_dtype), requires_grad=False
            ),
        )
        lin.bias = torch.zeros(r) if with_bias else None
        lin.quant_method = DummyQM()
        return lin

    mlp = torch.nn.Module()
    mlp.gate_up_proj = _linear(
        2 * inter, hidden, scale_shape_13 or (2 * inter, hidden // 32)
    )
    mlp.down_proj = _linear(hidden, inter, scale_shape_2 or (hidden, inter // 32))
    mlp.act_fn = (
        SiluAndMulWithClamp(swiglu_limit) if swiglu_limit is not None else SiluAndMul()
    )
    return mlp


@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (10, 7)])
def test_nvlink_one_sided_passes_packed_mxfp4_weights_directly(
    monkeypatch: pytest.MonkeyPatch, nvlink_api, capability: tuple[int, int]
):
    """512/128-aligned MXFP4 passes straight through on SM100/103/107;
    non-512 geometry (e.g. GPT-OSS hidden=2880) falls back to legacy handling."""
    monkeypatch.setattr(fi_ep, "_current_capability", lambda: capability)
    layer = torch.nn.Module()
    layer.moe_config = make_dummy_moe_config(hidden_dim=512, intermediate_size=128)
    layer.moe_config.moe_backend = FLASHINFER_MOE_EP_CUTEDSL

    aligned = (
        torch.zeros(2, 256, 256, dtype=torch.uint8),
        torch.zeros(2, 512, 64, dtype=torch.uint8),
        torch.full((2, 256, 16), 127, dtype=torch.uint8),
        torch.full((2, 512, 4), 127, dtype=torch.uint8),
    )
    converted = convert_weight_to_mxfp4_moe_kernel_format(
        Mxfp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL,
        FlashInferMoeEpExperts,
        layer,
        *aligned,
    )
    assert all(out is src for out, src in zip(converted, aligned))

    # Non-512 hidden (GPT-OSS hidden=2880, inter=128): SM100/103 dequantizes to
    # BF16 while SM107 keeps packed MXFP4 for Sm107Mxfp4MegaMoeConfig.
    gpt_oss = (
        torch.zeros(1, 256, 1440, dtype=torch.uint8),
        torch.zeros(1, 2880, 64, dtype=torch.uint8),
        torch.full((1, 256, 90), 127, dtype=torch.uint8),
        torch.full((1, 2880, 4), 127, dtype=torch.uint8),
    )
    fallback = convert_weight_to_mxfp4_moe_kernel_format(
        Mxfp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL,
        FlashInferMoeEpExperts,
        layer,
        *gpt_oss,
    )
    if capability == (10, 7):
        assert fallback[0] is gpt_oss[0]
    else:
        assert fallback[0].dtype == torch.bfloat16 and fallback[2] is None


def test_nvlink_one_sided_eplb_and_situ_support_checks(
    monkeypatch: pytest.MonkeyPatch, megakernel_host, nvlink_api
):
    """NVLinkOneSided rejects EPLB on SM103/SM107, accepts SiTU with positive
    finite betas, and preserves PD KV transfer support."""
    geo = dict(hidden_dim=512, intermediate_size=128, experts_per_token=8)
    megakernel_host.kv_transfer_config = SimpleNamespace(kv_connector="NixlConnector")
    moe = _megakernel_moe(FLASHINFER_MOE_EP_CUTEDSL, **geo)
    assert _is_supported(moe, kMxfp4Static, None) == (True, "")

    situ_kw = dict(
        **geo,
        activation=MoEActivation.SITU,
        swiglu_limit=None,
        activation_situ_beta=2.0,
        activation_situ_linear_beta=4.0,
    )
    assert _is_supported(
        _megakernel_moe(FLASHINFER_MOE_EP_CUTEDSL, **situ_kw), kMxfp4Static, None
    ) == (True, "")
    ok, reason = _is_supported(
        _megakernel_moe(FLASHINFER_MOE_EP_DEEP_GEMM, **situ_kw), kMxfp4Static, None
    )
    assert not ok and "SiTU" in reason

    megakernel_host.parallel_config.enable_eplb = True
    assert _is_supported(moe, kMxfp4Static, None)[1].endswith("EPLB")
    assert _is_supported(moe, kNvfp4Static, kNvfp4Dynamic) == (True, "")
    monkeypatch.setattr(fi_ep, "_current_capability", lambda: (10, 7))
    assert _is_supported(moe, kMxfp4Static, None)[1].endswith("EPLB")


@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("with_shared", [False, True])
def test_nvlink_one_sided_adapter_config_warmup_and_reload(
    monkeypatch: pytest.MonkeyPatch,
    nvlink_api,
    capability: tuple[int, int],
    with_shared: bool,
):
    """Verify SM103/SM107 config selection, device_group, 8,192 workspace cap,
    rank-local shared-stager warmup, GPT-OSS fallback, and reload refusal."""
    monkeypatch.setattr(fi_ep, "_current_capability", lambda: capability)
    fi_ep._WARMED_NVLINK_SHARED_STAGERS.clear()
    hidden, inter = 512, 128
    moe = SimpleNamespace(
        moe_backend=FLASHINFER_MOE_EP_CUTEDSL,
        num_experts=8,
        experts_per_token=2,
        hidden_dim=hidden,
        intermediate_size=inter,
        max_num_tokens=16384,
        swiglu_limit=10.0,
        activation=MoEActivation.SILU,
        routing_method=RoutingMethodType.DeepseekV4,
        dp_size=4,
        sp_size=1,
        pcp_size=1,
    )
    weights = fi_ep.FlashInferMoeEpWeights(
        w13=torch.zeros(2, 2 * inter, hidden // 2, dtype=torch.uint8),
        w2=torch.zeros(2, hidden, inter // 2, dtype=torch.uint8),
        w13_scale=torch.full((2, 2 * inter, hidden // 32), 127, dtype=torch.uint8),
        w2_scale=torch.full((2, hidden, inter // 32), 127, dtype=torch.uint8),
    )
    shared = (
        fi_ep.FlashInferMoeEpSharedWeights(
            w13=torch.zeros(2 * inter, hidden, dtype=torch.float8_e4m3fn),
            w2=torch.zeros(hidden, inter, dtype=torch.float8_e4m3fn),
            w13_scale=torch.full((2 * inter, hidden // 32), 127, dtype=torch.uint8),
            w2_scale=torch.full((hidden, inter // 32), 127, dtype=torch.uint8),
            gate_up_clamp=10.0,
        )
        if with_shared
        else None
    )
    adapter = fi_ep.FlashInferMoeEp(
        moe,
        weights,
        apply_topk_in_fc1=True,
        weight_format="mxfp4",
        shared_weights=shared,
    )
    (layer,) = nvlink_api.created_layers
    expected_cfg = (
        nvlink_api.Sm107NVLinkOneSidedMegaMoeConfig
        if capability == (10, 7)
        else nvlink_api.Sm103NVLinkOneSidedMegaMoeConfig
    )
    assert isinstance(layer.backend.megakernel, expected_cfg)
    assert layer.bootstrap.process_group == "nccl_ep"
    assert layer.fleet_params.max_tokens_per_rank == 8192
    assert layer.backend.megakernel.routing_weights_after_fc2 is False
    assert layer.backend.megakernel.reduce_topk_in_kernel is False
    assert adapter.has_fused_shared_experts is with_shared
    if with_shared:
        assert isinstance(
            layer.weight_pack, nvlink_api.PrequantizedMoEWeightsWithSharedExpert
        )
        assert layer.backend.megakernel.shared_expert == "fp8_in_kernel"
    else:
        assert type(layer.weight_pack) is nvlink_api.PrequantizedMoEWeights
    assert len(adapter.kernel_weights()) == 4

    # Warmup runs one collective launch; extra shared-stager capacities use
    # rank-local stage_inputs (zero extra collectives).
    adapter.warmup()
    assert len(layer.warmup_calls) == 1
    assert len(layer.stage_calls) == (13 if with_shared else 0)

    # Reloading weights on NVLinkOneSided fails fast before any collective.
    experts = FlashInferMoeEpExperts(
        moe, FusedMoEQuantConfig.make("nvfp4", weight_dtype="mxfp4")
    )
    experts._adapter = adapter
    dummy_layer = SimpleNamespace(
        moe_config=moe,
        expert_map_manager=SimpleNamespace(placement_strategy="linear"),
        apply_router_weight_on_input=False,
    )
    with pytest.raises(NotImplementedError, match="reloading weights"):
        experts.process_weights_after_loading(dummy_layer)

    # Non-512 hidden (GPT-OSS 2880) falls back to legacy Sm107Mxfp4 on SM107.
    if capability == (10, 7) and not with_shared:
        nvlink_api.created_layers.clear()
        gpt_moe = SimpleNamespace(**{**moe.__dict__, "hidden_dim": 2880})
        fi_ep.FlashInferMoeEp(
            gpt_moe,
            fi_ep.FlashInferMoeEpWeights(
                w13=torch.zeros(2, 2 * inter, 1440, dtype=torch.uint8),
                w2=torch.zeros(2, 2880, inter // 2, dtype=torch.uint8),
                w13_scale=torch.full((2, 2 * inter, 90), 127, dtype=torch.uint8),
                w2_scale=torch.full((2, 2880, inter // 32), 127, dtype=torch.uint8),
            ),
            apply_topk_in_fc1=True,
            weight_format="mxfp4",
        )
        assert isinstance(
            nvlink_api.created_layers[-1].backend.megakernel,
            nvlink_api.Sm107Mxfp4MegaMoeConfig,
        )


@pytest.mark.parametrize("sizes", [[0, 8192], [6, 48], [128, 128], [0, 0], [1, 65536]])
def test_nvlink_runtime_max_tokens_agrees_on_uneven_and_empty_ranks(sizes):
    counts = torch.tensor(sizes, dtype=torch.int32)
    for rank, rows in enumerate(sizes):
        assert fi_ep.runtime_max_tokens(counts, rows, rank, 2, 65536) == max(sizes)


@pytest.mark.parametrize(
    "counts,rows,rank,width,capacity",
    [
        ([6, 48], 5, 0, 2, 64),
        ([6, 48], 6, 0, 4, 64),
        ([-1, 48], -1, 0, 2, 64),
        ([6, 65], 6, 0, 2, 64),
        ([6, 48], 6, 2, 2, 64),
    ],
)
def test_nvlink_runtime_max_tokens_rejects_inconsistent_metadata(
    counts, rows, rank, width, capacity
):
    with pytest.raises(ValueError):
        fi_ep.runtime_max_tokens(torch.tensor(counts), rows, rank, width, capacity)


@pytest.mark.parametrize(
    "peers",
    [(0, 8193), (65536, 1), (8193, 8192), (0, 0), (0, 8192, 1, 8193)],
)
def test_nvlink_ep_slices_synchronize_long_prefill_waves(peers):
    counts = torch.tensor(peers, dtype=torch.int32)
    full, tail = divmod(max(peers), 8192)
    expected = [8192] * full + ([tail] if tail else [])
    for rank, rows in enumerate(peers):
        bound = fi_ep.runtime_max_tokens(counts, rows, rank, len(peers), 65536)
        plan = list(fi_ep.ep_slices(bound, rows, 8192))
        assert [k for _, k in plan] == (expected or [0])
        cursor = 0
        for part, wave_bound in plan:
            assert part.start == cursor <= part.stop <= rows
            assert part.stop - cursor <= wave_bound <= 8192
            cursor = part.stop
        assert cursor == rows


def test_nvlink_forward_waves_alignment_and_direct_output(
    monkeypatch: pytest.MonkeyPatch, nvlink_api
):
    """Host check of DP/SP runtime_max_tokens, 32B alignment (including
    contiguous 16B-misaligned slices), VLLM_MOE_SKIP_PADDING masking,
    direct output forwarding through FusedMoEKernel, and >8,192 waves."""
    from vllm import envs
    from vllm.config import VllmConfig
    from vllm.forward_context import set_forward_context

    monkeypatch.setattr(
        fi_ep,
        "get_ep_group",
        lambda: SimpleNamespace(
            world_size=2, rank_in_group=0, device_group="nccl_ep", cpu_group="gloo_ep"
        ),
    )
    hidden, inter = 512, 128
    moe = make_dummy_moe_config(
        num_experts=8, experts_per_token=2, hidden_dim=hidden, intermediate_size=inter
    )
    moe.moe_backend = FLASHINFER_MOE_EP_CUTEDSL
    moe.max_num_tokens = 20000
    moe.moe_parallel_config = replace(
        moe.moe_parallel_config,
        dp_size=2,
        ep_size=2,
        use_ep=True,
        all2all_backend=PASSTHROUGH_ALL2ALL_BACKEND,
    )
    weights = fi_ep.FlashInferMoeEpWeights(
        w13=torch.zeros(4, 2 * inter, hidden // 2, dtype=torch.uint8),
        w2=torch.zeros(4, hidden, inter // 2, dtype=torch.uint8),
        w13_scale=torch.full((4, 2 * inter, hidden // 32), 127, dtype=torch.uint8),
        w2_scale=torch.full((4, hidden, inter // 32), 127, dtype=torch.uint8),
    )
    adapter = fi_ep.FlashInferMoeEp(
        moe, weights, apply_topk_in_fc1=True, weight_format="mxfp4"
    )
    (layer,) = nvlink_api.created_layers
    vllm_config = VllmConfig()
    vllm_config.parallel_config.data_parallel_size = 2

    # 1. Contiguous but 16B-misaligned slice + non-contiguous routing + padding mask.
    raw = torch.zeros(6 * hidden + 8, dtype=torch.bfloat16)
    x_misaligned = raw[8:].view(6, hidden)
    assert x_misaligned.is_contiguous() and x_misaligned.data_ptr() % 32 != 0
    monkeypatch.setattr(envs, "VLLM_MOE_SKIP_PADDING", True)
    pad_mask = torch.tensor([False, False, False, False, True, True])
    with set_forward_context(
        None,
        vllm_config,
        num_tokens=6,
        num_tokens_across_dp=torch.tensor([6, 48], dtype=torch.int32),
        is_padding=pad_mask,
    ):
        out = adapter(
            x_misaligned,
            torch.zeros(2, 6, dtype=torch.int64).t(),
            torch.ones(2, 6, dtype=torch.bfloat16).t(),
        )
    t, ws, ret_view = layer.forward_calls[-1]
    assert ws is None and ret_view is True and t.runtime_max_tokens_per_rank == 48
    assert t.hidden_states.is_contiguous() and t.hidden_states.data_ptr() % 32 == 0
    assert t.topk_ids.dtype == torch.int32 and (t.topk_ids[4:] == -1).all()
    assert t.topk_weights.dtype == torch.float32 and t.topk_weights.is_contiguous()
    assert out.data_ptr() == layer.workspace_out.data_ptr()

    # 2. SP sharding: _compute_sp_num_tokens([7, 11], sp=2) -> [4, 4, 6, 6] (max=6).
    adapter._sp_size, adapter._ep_world_size = 2, 4
    with set_forward_context(
        None,
        vllm_config,
        num_tokens=7,
        num_tokens_across_dp=torch.tensor([7, 11], dtype=torch.int32),
    ):
        assert adapter._runtime_max_tokens(4) == 6

    # 2b. Non-SP DP+TP (sp_size=1, ep = dp * pcp * tp in (dp, pcp, tp) order):
    # each (dp, pcp) count replicates across TP ranks in the EP group for both
    # num_tokens_across_dp_cpu (Tensor) and sp_local_sizes(sp_size=1) (list).
    from vllm.forward_context import get_forward_context

    adapter._sp_size, adapter._pcp_size, adapter._ep_world_size = 1, 1, 4
    with set_forward_context(
        None,
        vllm_config,
        num_tokens=7,
        num_tokens_across_dp=torch.tensor([7, 11], dtype=torch.int32),
    ):
        for ep_rank, rows in ((0, 7), (1, 7), (2, 11), (3, 11)):
            adapter._ep_rank = ep_rank
            assert adapter._runtime_max_tokens(rows) == 11
        dp_meta = get_forward_context().dp_metadata
        assert dp_meta is not None
        with dp_meta.sp_local_sizes(1, pcp_size=1, use_ep=True):
            for ep_rank, rows in ((0, 7), (1, 7), (2, 11), (3, 11)):
                adapter._ep_rank = ep_rank
                assert adapter._runtime_max_tokens(rows) == 11
            adapter._ep_rank = 2
            with pytest.raises(ValueError, match="local input rows"):
                adapter._runtime_max_tokens(7)

    # Non-SP DP+PCP+TP (dp=2, pcp=2, tp=2 -> ep=8): [7, 5, 11, 9] replicates
    # per (dp, pcp) pair into [7, 7, 5, 5, 11, 11, 9, 9].
    adapter._sp_size, adapter._pcp_size, adapter._ep_world_size = 1, 2, 8
    with set_forward_context(
        None,
        vllm_config,
        num_tokens=7,
        num_tokens_across_dp=torch.tensor([7, 11], dtype=torch.int32),
    ):
        dp_meta = get_forward_context().dp_metadata
        assert dp_meta is not None
        dp_meta.local_sizes = [7, 5, 11, 9]
        try:
            for ep_rank, rows in (
                (0, 7),
                (1, 7),
                (2, 5),
                (3, 5),
                (4, 11),
                (5, 11),
                (6, 9),
                (7, 9),
            ):
                adapter._ep_rank = ep_rank
                assert adapter._runtime_max_tokens(rows) == 11
        finally:
            dp_meta.local_sizes = None
    adapter._sp_size, adapter._pcp_size, adapter._ep_rank, adapter._ep_world_size = (
        1,
        1,
        0,
        2,
    )

    # 3. Direct caller output forwarding through FusedMoEKernel.
    experts = FlashInferMoeEpExperts(
        moe, FusedMoEQuantConfig.make("nvfp4", weight_dtype="mxfp4")
    )
    experts._adapter = adapter
    kernel = mk.FusedMoEKernel(PassThroughPrepareAndFinalize(), experts)
    with set_forward_context(
        None,
        vllm_config,
        num_tokens=6,
        num_tokens_across_dp=torch.tensor([6, 12], dtype=torch.int32),
    ):
        mk_out = kernel.apply(
            torch.zeros(6, hidden, dtype=torch.bfloat16),
            weights.w13,
            weights.w2,
            torch.ones(6, 2, dtype=torch.float32),
            torch.zeros(6, 2, dtype=torch.int32),
            MoEActivation.SILU,
            8,
            None,
            False,
        )
    mk_tensors, _, mk_ret_view = layer.forward_calls[-1]
    assert mk_tensors.output is mk_out and mk_ret_view is False

    # 4. Synchronized >8,192-row waves on an empty tail rank (rows=3, peer=16385).
    layer.forward_calls.clear()
    with set_forward_context(
        None,
        vllm_config,
        num_tokens=3,
        num_tokens_across_dp=torch.tensor([3, 16385], dtype=torch.int32),
    ):
        wave_out = adapter(
            torch.zeros(3, hidden, dtype=torch.bfloat16),
            torch.zeros(3, 2, dtype=torch.int32),
            torch.ones(3, 2, dtype=torch.float32),
        )
    assert wave_out.shape == (3, hidden)
    assert [
        (wt.hidden_states.shape[0], wt.runtime_max_tokens_per_rank, rv)
        for wt, _, rv in layer.forward_calls
    ] == [(3, 8192, False), (0, 8192, False), (0, 1, False)]


def test_nvlink_shared_expert_fusion_eligibility_and_lifecycle(nvlink_api):
    """Canonical [1, 32] MXFP8 and DeepSeek-V4 [128, 128] UE8M0 weight_scale_inv
    shared MLPs fuse; incompatible variants stay separate; online-quant wrapper
    binds and preserves raw weights until release."""
    from vllm.config import VllmConfig, set_current_vllm_config

    hidden, inter = 512, 128
    moe = make_dummy_moe_config(
        num_experts=8, experts_per_token=2, hidden_dim=hidden, intermediate_size=inter
    )
    moe.moe_backend = FLASHINFER_MOE_EP_CUTEDSL

    good_mlp = _make_mxfp8_shared_mlp(hidden, inter, swiglu_limit=10.0)
    dsv4_mlp = _make_mxfp8_shared_mlp(
        hidden,
        inter,
        swiglu_limit=10.0,
        scale_attr="weight_scale_inv",
        scale_shape_13=(2 * inter // 128, hidden // 128),
        scale_shape_2=(hidden // 128, inter // 128),
    )
    sharded = _make_mxfp8_shared_mlp(hidden, inter)
    sharded.gate_up_proj.tp_size = sharded.down_proj.tp_size = 2
    gated = _make_mxfp8_shared_mlp(hidden, inter)
    gated.expert_gate = torch.nn.Linear(hidden, 1, bias=False)

    with set_current_vllm_config(VllmConfig()):
        assert fi_ep.can_fuse_shared_experts(moe, good_mlp, weight_format="mxfp4")
        assert fi_ep.can_fuse_shared_experts(moe, dsv4_mlp, weight_format="mxfp4")

        bad_cases = [
            (_make_mxfp8_shared_mlp(hidden, 2 * inter), {}),
            (_make_mxfp8_shared_mlp(hidden, inter, weight_dtype=torch.bfloat16), {}),
            (
                _make_mxfp8_shared_mlp(
                    hidden,
                    inter,
                    scale_dtype=torch.float32,
                    scale_shape_13=(2 * inter // 128, hidden // 128),
                    scale_shape_2=(hidden // 128, inter // 128),
                ),
                {},
            ),
            (_make_mxfp8_shared_mlp(hidden, inter, with_bias=True), {}),
            (good_mlp, {"shared_expert_gate": torch.nn.Linear(hidden, 1)}),
            (good_mlp, {"routed_scaling_factor": 2.5}),
            (sharded, {}),
            (gated, {}),
        ]
        for mlp, extra in bad_cases:
            assert not fi_ep.can_fuse_shared_experts(
                moe, mlp, weight_format="mxfp4", **extra
            )

    # Binding works through online-quant wrapper (outer mxfp4_backend, inner
    # unquantized old_quant_method) and keeps loader post-processing a no-op.
    orig_qm = dsv4_mlp.gate_up_proj.quant_method
    online_routed = SimpleNamespace(
        quant_method=SimpleNamespace(
            mxfp4_backend=Mxfp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL,
            old_quant_method=SimpleNamespace(),
        )
    )
    assert fi_ep.maybe_bind_fused_shared_experts(moe, online_routed, dsv4_mlp)
    assert online_routed._fused_shared_experts is dsv4_mlp
    dsv4_mlp.gate_up_proj.quant_method.process_weights_after_loading(
        dsv4_mlp.gate_up_proj
    )
    assert not orig_qm.processed
    extracted = fi_ep.extract_fused_shared_expert_weights(
        dsv4_mlp, device=torch.device("cpu")
    )
    assert extracted.w13.shape == (2 * inter, hidden)
    assert extracted.w2.shape == (hidden, inter)
    assert extracted.w13_scale.shape == (2 * inter, hidden // 32)
    assert extracted.w2_scale.shape == (hidden, inter // 32)
    assert extracted.gate_up_clamp == 10.0

    fi_ep.release_fused_shared_expert_weights(dsv4_mlp)
    assert dsv4_mlp.gate_up_proj.weight.numel() == 0
    assert dsv4_mlp.down_proj.weight.numel() == 0


def test_strict_mxfp8_activation_selects_nvlink_one_sided(
    monkeypatch, megakernel_host, nvlink_api
) -> None:
    """Under VLLM_STRICT_QUANT_SCHEME=1, kMxfp8Dynamic accepts 512-aligned
    NVLinkOneSided on SM103 and rejects non-512 GPT-OSS hidden=2880."""
    from vllm import envs
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        select_mxfp4_moe_backend,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    monkeypatch.setattr(envs, "VLLM_STRICT_QUANT_SCHEME", True)
    moe = _megakernel_moe(
        FLASHINFER_MOE_EP_CUTEDSL,
        hidden_dim=512,
        intermediate_size=128,
        experts_per_token=8,
        activation_format=mk.FusedMoEActivationFormat.Standard,
    )
    with set_current_vllm_config(VllmConfig()):
        backend, kernel_cls = select_mxfp4_moe_backend(
            moe, activation_key=kMxfp8Dynamic
        )
        assert backend == Mxfp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL
        assert kernel_cls is FlashInferMoeEpExperts

        gpt_oss_moe = _megakernel_moe(
            FLASHINFER_MOE_EP_CUTEDSL,
            hidden_dim=2880,
            intermediate_size=128,
            experts_per_token=8,
            activation_format=mk.FusedMoEActivationFormat.Standard,
        )
        with pytest.raises(ValueError, match="VLLM_STRICT_QUANT_SCHEME"):
            select_mxfp4_moe_backend(gpt_oss_moe, activation_key=kMxfp8Dynamic)
