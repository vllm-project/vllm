# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests online quantization."""

import importlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch
from torch.distributed import ProcessGroup

import vllm.model_executor.layers.quantization.online.nvfp4 as online_nvfp4
from tests.quantization.utils import (
    _test_online_quant_peak_mem_impl,
    is_quant_method_supported,
    load_model_without_vllm_runner,
    quant_config_args,
)
from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from tests.utils import multi_gpu_test
from vllm import _custom_ops as ops
from vllm._aiter_ops import IS_AITER_FOUND, rocm_aiter_ops
from vllm._custom_ops import scaled_fp4_quant
from vllm.config.cache import CacheConfig
from vllm.config.kernel import KernelConfig
from vllm.config.load import LoadConfig
from vllm.config.model import ModelConfig
from vllm.config.parallel import ParallelConfig
from vllm.config.quantization import (
    QUANT_KEY_NAMES,
    QuantizationConfigArgs,
    QuantSpec,
    resolve_quantization_config,
)
from vllm.config.vllm import VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.forward_context import set_forward_context
from vllm.model_executor.kernels import linear as linear_kernels
from vllm.model_executor.kernels.linear import (
    LinearKernelOracle,
    NvFp4LinearLayerConfig,
    init_nvfp4_linear_kernel,
)
from vllm.model_executor.kernels.linear.fp8 import (
    MarlinFp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.emulation import (
    EmulationMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.humming import HummingMxfp8LinearKernel
from vllm.model_executor.kernels.linear.mxfp8.marlin import (
    MarlinMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.nvfp4.emulation import (
    EmulationNvFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
    FlashInferB12xNvFp4LinearKernel,
    FlashInferCudnnNvFp4LinearKernel,
    FlashInferCuteDslNvFp4LinearKernel,
    FlashInferCutlassNvFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.requantization_source import (
    FakeFp8LinearKernel,
    FakeMxFp8LinearKernel,
)
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.oracle import int_wna16
from vllm.model_executor.layers.fused_moe.oracle import nvfp4 as nvfp4_oracle
from vllm.model_executor.layers.fused_moe.oracle.base import RequantizationSourceExperts
from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (
    WNA16MoEBackend,
    WNA16WeightFormat,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    _backend_activation_key,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import (
    _CUSTOMIZED_METHOD_TO_QUANT_CONFIG,
    QUANTIZATION_METHODS,
    register_quantization_config,
)
from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    resolve_quant_method,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
    CompressedTensorsLinearMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
    CompressedTensorsMoEMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4 import (  # noqa: E501
    CompressedTensorsW4A4Nvfp4MoEMethod,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from vllm.model_executor.layers.quantization.input_hadamard import (
    InputHadamardLinearMethod,
)
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptFp8Config,
    ModelOptLinearMethod,
    ModelOptMxFp8Config,
    ModelOptNvFp4Config,
    ModelOptNvFp4FusedMoE,
)
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config, Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PerBlockOnlineLinearMethod,
    Fp8PerBlockOnlineMoEMethod,
    Fp8PerTensorOnlineLinearMethod,
    Fp8PerTensorOnlineMoEMethod,
    Fp8PtpcOnlineLinearMethod,
    Fp8PtpcOnlineMoEMethod,
    _fp8_channel_scale,
    _fp8_quant_per_channel,
    _fp8_scale,
    _is_tp_sharded,
)
from vllm.model_executor.layers.quantization.online.int4 import (
    Int4PerGroup32OnlineMoEMethod,
    quantize_int4_per_group_sym,
)
from vllm.model_executor.layers.quantization.online.int8 import Int8OnlineMoEMethod
from vllm.model_executor.layers.quantization.online.mxfp4 import (
    Mxfp4OnlineLinearMethod,
    Mxfp4OnlineMoEMethod,
)
from vllm.model_executor.layers.quantization.online.mxfp8 import (
    Mxfp8OnlineLinearMethod,
    Mxfp8OnlineMoEMethod,
)
from vllm.model_executor.layers.quantization.online.nvfp4 import (
    Nvfp4OnlineLinearMethod,
    Nvfp4OnlineMoEMethod,
    _quantize_moe_weight_to_nvfp4,
    _quantize_nvfp4,
)
from vllm.model_executor.layers.quantization.online.requantization import (
    is_requantization_source,
    skip_checkpoint_backend_selection,
)
from vllm.model_executor.layers.quantization.quark.quark import (
    QuarkConfig,
    QuarkLinearMethod,
)
from vllm.model_executor.layers.quantization.quark.quark_moe import (
    QuarkNvfp4MoEMethod,
)
from vllm.model_executor.layers.quantization.utils import quant_utils
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    is_fp4_marlin_supported,
)
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    dequantize_mxfp4_e8m0,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_SCALE_DTYPE,
    MXFP8_VALUE_DTYPE,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    dequantize_to_dtype,
    nvfp4_per_token_quant_dequant,
    ref_nvfp4_quant,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
    cutlass_fp4_supported,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    amax_for_moe_weight_quant,
    amax_for_tp_weight_quant,
    kFp8Dynamic128Sym,
    kFp8DynamicTensorSym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kMxfp4Dynamic,
    kMxfp4Static,
    kMxfp8Dynamic,
    kMxfp8Static,
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
    kNvfp4Static,
    weight_amax,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader import weight_utils
from vllm.model_executor.model_loader.base_loader import log_online_quantization
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
from vllm.model_executor.model_loader.reload.layerwise import (
    _get_original_loader,
    finalize_layerwise_processing,
    finalize_layerwise_reload,
    get_layerwise_info,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)
from vllm.model_executor.model_loader.reload.meta import materialize_meta_tensor
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.granitemoe import (
    GraniteMoeModel,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import (
    has_flashinfer_nvlink_one_sided,
    has_flashinfer_trtllm_fused_moe,
)
from vllm.utils.torch_utils import set_default_torch_dtype

if current_platform.is_rocm():
    from vllm.platforms.rocm import on_gfx942, on_gfx950
else:

    def on_gfx950() -> bool:
        return False

    def on_gfx942() -> bool:
        return False


DEVICE = current_platform.device_type


GRANITE_MODEL_NAME = "ibm-granite/granite-3.0-1b-a400m-base"
PARTIALLY_PREQUANTIZED_MODEL_NAME = (
    "nm-testing/tinysmokeqwen3moe-W4A16-first-only-CTstable"
)
NVFP4_MOE_MODEL_NAME = "RedHatAI/Qwen3-30B-A3B-NVFP4"
MODELOPT_NVFP4_MOE_MODEL_NAME = "nvidia/Qwen3-30B-A3B-NVFP4"


class _TestLinear(LinearBase):
    def __init__(self):
        torch.nn.Module.__init__(self)


class _TestRoutedExperts(RoutedExperts):
    def __init__(self):
        from tests.kernels.moe.utils import make_dummy_moe_config

        torch.nn.Module.__init__(self)
        self.moe_config = make_dummy_moe_config(
            num_experts=8, experts_per_token=2, hidden_dim=256, intermediate_size=256
        )


@pytest.mark.parametrize(
    ("method_cls", "weight_key", "activation_quant_key"),
    [
        (
            Fp8PerTensorOnlineLinearMethod,
            kFp8StaticTensorSym,
            Fp8PerTensorOnlineLinearMethod.activation_quant_key,
        ),
        (Fp8PerBlockOnlineLinearMethod, kFp8Static128BlockSym, kFp8Dynamic128Sym),
        (Fp8PtpcOnlineLinearMethod, kFp8StaticChannelSym, kFp8DynamicTokenSym),
        (Mxfp8OnlineLinearMethod, kMxfp8Static, None),
        (Mxfp4OnlineLinearMethod, kMxfp4Static, kMxfp4Dynamic),
        (Nvfp4OnlineLinearMethod, kNvfp4Static, None),
    ],
)
def test_online_linear_methods_resolve_activation_quant_key(
    default_vllm_config, method_cls, weight_key, activation_quant_key
) -> None:
    """An omitted activation resolves to the method's default key."""
    args = QuantizationConfigArgs(linear=QuantSpec(weight=weight_key))
    default_vllm_config.model_config = SimpleNamespace(
        quantization_config=args,
        dtype=torch.bfloat16,
    )

    config = OnlineQuantizationConfig(args)
    method = config.get_quant_method(_TestLinear(), "linear")
    assert method is not None
    assert isinstance(method, method_cls)
    assert method.activation_quant_key == activation_quant_key
    # The resolver must return the resolved key, not a placeholder.
    resolved = config.resolve_quant_method_cls(_TestLinear, "linear")
    assert resolved is not None and resolved[3].activation == activation_quant_key


@pytest.mark.parametrize(
    "explicit, strict", [(False, False), (True, False), (False, True)]
)
@pytest.mark.parametrize("hadamard_size", [None, 32])
def test_online_mxfp4_linear_target(
    default_vllm_config, monkeypatch, explicit, strict, hadamard_size
):
    """FlyDSL may run implicit MXFP4 as FP8 only outside strict mode."""
    spec = QuantSpec(
        weight=kMxfp4Static,
        hadamard_size=hadamard_size,
        **({"activation": kMxfp4Dynamic} if explicit else {}),
    )
    args = QuantizationConfigArgs(targets={"*linear*": spec})
    default_vllm_config.model_config = SimpleNamespace(
        quantization_config=args, dtype=torch.bfloat16
    )
    kernel = linear_kernels.Rdna4Mxfp4LinearKernel
    monkeypatch.setattr(kernel, "is_supported", Mock(return_value=(True, None)))
    monkeypatch.setattr(
        linear_kernels, "_resolve_backend_kernels", Mock(return_value=[kernel])
    )
    monkeypatch.setattr(linear_kernels.envs, "VLLM_STRICT_QUANT_SCHEME", strict)
    config = OnlineQuantizationConfig(args)
    if explicit or strict:
        with pytest.raises(ValueError, match="Failed to find a kernel"):
            config.get_quant_method(_TestLinear(), "linear")
    else:
        method = config.get_quant_method(_TestLinear(), "linear")
        if hadamard_size is not None:
            assert isinstance(method, InputHadamardLinearMethod)
            method = method.quant_method
        assert isinstance(method, Mxfp4OnlineLinearMethod)
        assert method.kernel.config.activation_quant_key == kFp8DynamicTokenSym


@pytest.mark.parametrize("targets", [False, True])
@pytest.mark.parametrize(
    "spec",
    [
        QuantSpec(weight=kMxfp4Static),
        QuantSpec(activation=None),
        QuantSpec(activation=kMxfp4Dynamic),
        QuantSpec(activation=kMxfp8Dynamic),
    ],
)
def test_activation_override_config_distinguishes_omitted_and_bf16(targets, spec):
    """Layer matching must preserve explicit BF16 without an active context."""
    prefix = "model.layers.0.mlp.experts"
    args = (
        QuantizationConfigArgs(targets={prefix: spec})
        if targets
        else QuantizationConfigArgs(moe=spec)
    )
    config = OnlineQuantizationConfig(args)
    override = config.get_activation_override(RoutedExperts, prefix)
    if "activation" in spec.fields_set:
        assert override is not None and override.activation == spec.activation
    else:
        assert override is None
    other = config.get_activation_override(RoutedExperts, "model.layers.1.mlp.experts")
    assert other == (None if targets else override)


@pytest.mark.parametrize(
    ("layer_kind", "layer_cls", "weight_key", "accepted", "error"),
    [
        ("linear", _TestLinear, kFp8StaticTensorSym, (), "activation override"),
        ("linear", _TestLinear, kFp8Static128BlockSym, (), "activation override"),
        ("linear", _TestLinear, kMxfp8Static, (), "activation override"),
        ("linear", _TestLinear, kMxfp4Static, None, None),
        ("linear", _TestLinear, kNvfp4Static, (None,), "activation override"),
        ("moe", _TestRoutedExperts, kFp8StaticTensorSym, (), "activation override"),
        ("moe", _TestRoutedExperts, kFp8Static128BlockSym, (), "activation override"),
        ("moe", _TestRoutedExperts, kFp8StaticChannelSym, (), "activation override"),
        ("moe", _TestRoutedExperts, kMxfp8Static, (kMxfp8Dynamic,), "supports only"),
        ("moe", _TestRoutedExperts, kMxfp4Static, None, None),
    ],
)
@pytest.mark.parametrize(
    "activation_quant_key", [None, kFp8DynamicTensorSym, kMxfp8Dynamic]
)
def test_online_activation_override(
    layer_kind, layer_cls, weight_key, accepted, error, activation_quant_key
) -> None:
    """MXFP4 online methods honor any activation override, `null` included;
    the MXFP8 MoE method honors only MXFP8 activations; others reject one."""
    args = QuantizationConfigArgs(
        **{layer_kind: QuantSpec(weight=weight_key, activation=activation_quant_key)}
    )
    config = OnlineQuantizationConfig(args)
    if accepted is not None and activation_quant_key not in accepted:
        with pytest.raises(NotImplementedError, match=error):
            config.resolve_quant_method_cls(layer_cls, layer_kind)
        return

    resolved = config.resolve_quant_method_cls(layer_cls, layer_kind)
    assert resolved is not None and resolved[3].activation == activation_quant_key


@pytest.mark.parametrize(
    "activation_quant_key",
    [None, *dict.fromkeys(QUANT_KEY_NAMES.values())],
    ids=lambda key: "null" if key is None else str(key),
)
@pytest.mark.parametrize(
    ("layer_kind", "method_cls"),
    [("linear", Mxfp4OnlineLinearMethod), ("moe", Mxfp4OnlineMoEMethod)],
)
def test_online_mxfp4_activation_key_is_honoured_or_rejected(
    default_vllm_config,
    layer_kind: str,
    method_cls: type,
    activation_quant_key: quant_utils.QuantKey | None,
) -> None:
    """Each activation key either dispatches to a kernel that computes it, or is
    rejected; it is never silently replaced by another format. Which keys are
    supported depends on the platform and the installed kernels."""
    default_vllm_config.model_config = SimpleNamespace(
        quantization_config=None,
        dtype=torch.bfloat16,
    )
    kwargs = {"moe": _TestRoutedExperts().moe_config} if layer_kind == "moe" else {}

    if activation_quant_key is not None and activation_quant_key.scale.static:
        # Online quantization has no calibrated activation scales.
        with pytest.raises(NotImplementedError, match="static activation scales"):
            method_cls(activation_quant_key=activation_quant_key, **kwargs)
        return
    try:
        method = method_cls(activation_quant_key=activation_quant_key, **kwargs)
    except (NotImplementedError, ValueError) as e:
        errors = ("Failed to find a kernel", "No MXFP4 MoE backend", "cannot honour")
        assert any(error in str(e) for error in errors), e
        return

    assert method.activation_quant_key == activation_quant_key
    if layer_kind == "linear":
        assert method.kernel.config.activation_quant_key == activation_quant_key
    elif activation_quant_key != kMxfp4Dynamic:  # The default may run BF16.
        computed_key = (
            kMxfp4Dynamic
            if method.mxfp4_backend == Mxfp4MoeBackend.EMULATION
            else _backend_activation_key(method.mxfp4_backend)
        )
        assert computed_key == activation_quant_key


def test_online_nvfp4_weight_only_shorthand_is_linear_only() -> None:
    """`nvfp4_weight_only` quantizes linear layers and leaves MoE unquantized."""
    args = resolve_quantization_config("nvfp4_weight_only", None)
    assert args is not None
    config = OnlineQuantizationConfig(args)

    resolved = config.resolve_quant_method_cls(_TestLinear, "linear")
    assert resolved is not None
    assert resolved[4] is Nvfp4OnlineLinearMethod
    assert config.resolve_quant_method_cls(_TestRoutedExperts, "moe") is None


@pytest.mark.parametrize("shorthand", ["nvfp4_per_token", "nvfp4_per_token_moe"])
def test_online_nvfp4_per_token_shorthands(shorthand: str) -> None:
    """Both quantize MoE activations per token, only the first linear ones."""
    args = resolve_quantization_config(shorthand, None)
    assert args is not None
    config = OnlineQuantizationConfig(args)

    moe = config.resolve_quant_method_cls(_TestRoutedExperts, "moe")
    assert moe is not None
    assert moe[4] is Nvfp4OnlineMoEMethod
    assert moe[3].activation == kNvfp4DynamicToken
    linear = config.resolve_quant_method_cls(_TestLinear, "linear")
    if shorthand == "nvfp4_per_token_moe":
        assert linear is None
    else:
        assert linear is not None
        assert linear[4] is Nvfp4OnlineLinearMethod
        assert linear[3].activation == kNvfp4DynamicToken


def _online_nvfp4_linear(
    scheme: str, weight: torch.Tensor, dtype: torch.dtype
) -> ReplicatedLinear:
    output_size, input_size = weight.shape
    with set_default_torch_dtype(dtype), torch.device("cuda"):
        layer = ReplicatedLinear(
            input_size,
            output_size,
            bias=False,
            params_dtype=dtype,
            quant_config=OnlineQuantizationConfig(quant_config_args(linear=scheme)),
            prefix="linear",
        )
    layer.weight.weight_loader(layer.weight, weight)
    return layer


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Needs a GPU.")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("output_size,input_size", [(256, 512), (250, 528)])
@pytest.mark.parametrize(
    "kernel_cls",
    [
        None,
        FlashInferCuteDslNvFp4LinearKernel,
        FlashInferCutlassNvFp4LinearKernel,
        FlashInferB12xNvFp4LinearKernel,
        FlashInferCudnnNvFp4LinearKernel,
        EmulationNvFp4LinearKernel,
    ],
)
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_online_nvfp4_per_token_linear_matches_reference(
    default_vllm_config, kernel_cls, output_size, input_size, dtype
) -> None:
    """Every kernel computes `q(x) @ dequant(W).T`, with `q` the per-token
    NVFP4 reference quantizer: a large row must not change the scale of the
    others, as CUDA-graph padding would with a per-tensor scale. Without
    `kernel_cls`, a native kernel is selected where there is one."""
    if kernel_cls is not None:
        config = NvFp4LinearLayerConfig(activation_quant_key=kNvfp4DynamicToken)
        for supported, reason in (
            kernel_cls.is_supported(),
            kernel_cls.can_implement(config),
        ):
            if not supported:
                pytest.skip(reason)
    default_vllm_config.model_config = SimpleNamespace(
        quantization_config=None, dtype=dtype
    )
    default_vllm_config.kernel_config.linear_backend = (
        kernel_cls.backend if kernel_cls else "auto"
    )
    torch.manual_seed(0)
    weight = torch.randn(output_size, input_size, device="cuda", dtype=dtype)
    x = torch.randn(2, 4, input_size, device="cuda", dtype=dtype)
    x[0, 0] *= 100
    layer = _online_nvfp4_linear("nvfp4_per_token", weight, dtype)
    kernel = layer.quant_method.kernel
    if kernel_cls is not None:
        assert type(kernel) is kernel_cls
    else:
        native = not isinstance(kernel, EmulationNvFp4LinearKernel)
        assert native == cutlass_fp4_supported()
    assert kernel.input_quant_key() is None

    packed, scales, global_scale = _quantize_nvfp4(weight, weight_amax(weight))
    dequantized = dequantize_to_dtype(
        packed, scales, global_scale, torch.float32, swizzle=False
    )
    x_2d = x.reshape(-1, input_size)
    ref = nvfp4_per_token_quant_dequant(x_2d).float() @ dequantized.T
    layer(x)  # Compile the kernels before the capture.
    # Host reads and copies are illegal in a capture, which must hold for serving.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = layer(x)[0]
    graph.replay()
    assert out.shape == (2, 4, output_size)
    assert out.dtype == dtype
    out = out.reshape(-1, output_size).float()
    rel_err = (out - ref).norm(dim=-1) / ref.norm(dim=-1)
    # One element that rounds the other way on a tie moves its row by about 1e-2.
    assert rel_err.max().item() < 2e-2, rel_err


def test_nvfp4_checkpoint_per_token_activation_override(default_vllm_config) -> None:
    """`linear.activation` replaces a checkpoint's static activation scales."""
    default_vllm_config.model_config = SimpleNamespace(
        quantization_config=quant_config_args(linear={"activation": "nvfp4_per_token"}),
        dtype=torch.bfloat16,
    )
    kernel = init_nvfp4_linear_kernel(kNvfp4Dynamic)
    assert kernel.config.activation_quant_key == kNvfp4DynamicToken


@pytest.mark.skipif(
    not is_fp4_marlin_supported(), reason="No NVFP4 W4A16 kernel on this platform."
)
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_online_nvfp4_layer_scheme_wins_over_linear_activation(
    default_vllm_config,
) -> None:
    """A weight-only NVFP4 layer, e.g. an lm_head, next to per-token linears
    stays weight-only."""
    default_vllm_config.model_config = SimpleNamespace(
        quantization_config=quant_config_args(linear="nvfp4_per_token"),
        dtype=torch.bfloat16,
    )
    weight = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
    layer = _online_nvfp4_linear("nvfp4_weight_only", weight, torch.bfloat16)
    assert layer.quant_method.kernel.config.activation_quant_key is None


@pytest.mark.skipif(
    not is_fp4_marlin_supported(), reason="No NVFP4 W4A16 kernel on this platform."
)
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_online_nvfp4_weight_only_linear_matches_dequantized_weight(
    default_vllm_config,
) -> None:
    """The W4A16 GEMM computes `x @ dequant(W).T` with the online NVFP4 weight."""
    default_vllm_config.model_config = SimpleNamespace(
        quantization_config=None, dtype=torch.bfloat16
    )
    config = OnlineQuantizationConfig(quant_config_args(linear="nvfp4_weight_only"))
    torch.manual_seed(0)
    weight = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(8, 512, device="cuda", dtype=torch.bfloat16)
    with torch.device("cuda"):
        layer = ReplicatedLinear(
            512,
            256,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=config,
            prefix="linear",
        )
    layer.weight.weight_loader(layer.weight, weight)

    packed, scales, global_scale = _quantize_nvfp4(weight, weight_amax(weight))
    dequantized = dequantize_to_dtype(
        packed, scales, global_scale, torch.bfloat16, swizzle=False
    )
    ref = x.float() @ dequantized.float().T
    out = layer(x)[0].float()
    assert ((out - ref).norm() / ref.norm()).item() < 1e-2


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Marlin and Humming FP8 are CUDA-only."
)
@pytest.mark.parametrize("weight_only", [False, True], ids=["w8a8", "w8a16"])
@pytest.mark.parametrize("linear_backend", ["auto", "marlin", "humming"])
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_online_fp8_per_channel_linear_matches_reference(
    default_vllm_config, linear_backend: str, weight_only: bool
) -> None:
    """Each kernel the per-channel method selects, including the W8A16 ones a
    W8A8 request falls back to, computes `x @ W.T`."""
    default_vllm_config.model_config = SimpleNamespace(
        quantization_config=None, dtype=torch.bfloat16
    )
    default_vllm_config.kernel_config.linear_backend = linear_backend
    spec = {"weight": "fp8_per_channel_static"}
    if weight_only:
        spec["activation"] = None
    config = OnlineQuantizationConfig(quant_config_args(linear=spec))
    torch.manual_seed(0)
    weight = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(8, 512, device="cuda", dtype=torch.bfloat16)
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        layer = ReplicatedLinear(
            512,
            256,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=config,
            prefix="linear",
        )
    layer.weight.weight_loader(layer.weight, weight)

    kernel = type(layer.quant_method.fp8_linear).__name__
    assert linear_backend == "auto" or kernel.lower().startswith(linear_backend)
    ref = x.float() @ weight.float().T
    out = layer(x)[0].float()
    assert ((out - ref).norm() / ref.norm()).item() < 0.1, kernel


@pytest.mark.skipif(
    current_platform.is_xpu(),
    reason="MXFP4 linear kernels on XPU only support dynamic activation.",
)
def test_online_hadamard_target_wraps_resolved_method(default_vllm_config) -> None:
    """`hadamard_size` on a `targets` spec wraps the method built with the
    resolved activation key in `InputHadamardLinearMethod`."""
    args = QuantizationConfigArgs(
        targets={
            "*linear*": QuantSpec(weight="mxfp4", activation=None, hadamard_size=32)
        }
    )
    default_vllm_config.model_config = SimpleNamespace(
        quantization_config=args,
        dtype=torch.bfloat16,
    )

    method = OnlineQuantizationConfig(args).get_quant_method(_TestLinear(), "linear")
    assert isinstance(method, InputHadamardLinearMethod)
    assert isinstance(method.quant_method, Mxfp4OnlineLinearMethod)
    assert method.quant_method.activation_quant_key is None
    assert method.size == 32


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Humming requires CUDA.")
@pytest.mark.parametrize(
    "scheme,use_targets",
    [
        ("fp8_per_block", False),
        ("fp8_per_channel", False),
        ("mxfp8", False),
        ("mxfp4", False),
        ("mxfp4", True),
    ],
)
@pytest.mark.parametrize("requantize", [False, True])
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_online_moe_stages_quantized_weights_for_humming(
    scheme, use_targets, requantize, tmp_path, workspace_init, monkeypatch
) -> None:
    """Real online conversion and reload must match a fresh Humming layer."""
    from vllm.config import set_current_vllm_config

    monkeypatch.delenv("VLLM_HUMMING_INPUT_QUANT_CONFIG", raising=False)
    _write_minimal_llama_config(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), dtype="bfloat16", skip_tokenizer_init=True
        ),
        kernel_config=KernelConfig(moe_backend="humming"),
    )
    args = (
        QuantizationConfigArgs(
            targets={
                "humming.*": QuantSpec(weight=scheme, activation=scheme),
                "humming_default.*": QuantSpec(weight=scheme),
            }
        )
        if use_targets
        else QuantizationConfigArgs(moe=scheme)
    )
    online_config = OnlineQuantizationConfig(args)
    quant_config = online_config
    if requantize:
        quant_config = ModelOptNvFp4Config(is_checkpoint_nvfp4_serialized=True)
        quant_config.online_quantization_config = online_config

    def create(prefix):
        return FusedMoEFactory(
            num_experts=2,
            top_k=1,
            hidden_size=256,
            intermediate_size=256,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix=prefix,
        )

    def load(runner, factor, expected_activation="float4e2m1"):
        layer = runner.routed_experts
        for name, parameter in list(layer.named_parameters()):
            if "scale" in name:
                weight = torch.full(
                    parameter.shape,
                    0.125 * factor,
                    dtype=parameter.dtype,
                    device=DEVICE,
                )
            elif parameter.dtype == torch.uint8:
                weight = torch.full_like(parameter, 0x22, device=DEVICE)
            else:
                weight = torch.full(
                    parameter.shape,
                    0.125 * factor,
                    dtype=parameter.dtype,
                    device=DEVICE,
                )
            for expert in range(2):
                if name.startswith("w13"):
                    if weight[expert].ndim == 0:
                        gate = up = weight[expert]
                    else:
                        gate, up = weight[expert].chunk(2, dim=0)
                    for shard, tensor in (("w1", gate), ("w3", up)):
                        parameter.weight_loader(parameter, tensor, name, shard, expert)
                else:
                    parameter.weight_loader(
                        parameter, weight[expert], name, "w2", expert
                    )
        runner._quant_method.process_weights_after_loading(layer)
        finalize_layerwise_reload(runner, config.model_config)
        if use_targets:
            assert runner._quant_method.moe_quant_config.quant_dtype == (
                expected_activation
            )

    with set_current_vllm_config(config), torch.device(DEVICE):
        if use_targets and not current_platform.has_device_capability(100):
            with pytest.raises(ValueError, match="moe_backend='humming'.*activation="):
                create("humming.loaded")
            return

        runner = create("humming.loaded")
        if use_targets:
            control = create("humming_default.control")
            record_metadata_for_reloading(control)
            load(control, 1.0, expected_activation=None)
        record_metadata_for_reloading(runner)
        load(runner, 1.0)
        parameters = dict(runner.named_parameters())
        first = {name: tensor.clone() for name, tensor in parameters.items()}
        initialize_layerwise_reload(runner)
        load(runner, 2.0)
        fresh = create("humming.fresh")
        record_metadata_for_reloading(fresh)
        load(fresh, 2.0)
        expected = dict(fresh.named_parameters())
        assert parameters.keys() == expected.keys()
        for name, tensor in runner.named_parameters():
            assert tensor is parameters[name]
            torch.testing.assert_close(
                tensor.view(torch.uint8),
                expected[name].view(torch.uint8),
                rtol=0,
                atol=0,
            )
        assert any(
            not torch.equal(tensor.view(torch.uint8), first[name].view(torch.uint8))
            for name, tensor in runner.named_parameters()
        )


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(100),
    reason="Requires SM100 Humming MXFP4",
)
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_quark_mxfp4_humming_activation_override_is_layer_local(
    tmp_path, workspace_init, monkeypatch
):
    """A checkpoint activation override survives construction on one MoE layer."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.quantization.quark.quark import QuarkConfig
    from vllm.model_executor.layers.quantization.quark.quark_moe import (
        QuarkOCP_MX_MoEMethod,
    )

    monkeypatch.delenv("VLLM_HUMMING_INPUT_QUANT_CONFIG", raising=False)
    _write_minimal_llama_config(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), dtype="bfloat16", skip_tokenizer_init=True
        ),
        kernel_config=KernelConfig(moe_backend="humming"),
    )
    quant_config = QuarkConfig(
        {
            "global_quant_config": {
                "weight": {
                    "dtype": "fp4",
                    "qscheme": "per_group",
                    "group_size": 32,
                    "scale_format": "e8m0",
                    "is_dynamic": False,
                },
                "input_tensors": None,
            },
            "layer_type_quant_config": {},
            "layer_quant_config": {},
            "exclude": [],
        }
    )
    quant_config.online_quantization_config = OnlineQuantizationConfig(
        QuantizationConfigArgs(
            targets={"humming.explicit": QuantSpec(activation="mxfp4")}
        )
    )
    expected = {"humming.explicit": "float4e2m1", "humming.default": None}
    with set_current_vllm_config(config), torch.device(DEVICE):
        layers = {
            prefix: FusedMoEFactory(
                num_experts=2,
                top_k=1,
                hidden_size=256,
                intermediate_size=256,
                params_dtype=torch.bfloat16,
                quant_config=quant_config,
                prefix=prefix,
            ).routed_experts
            for prefix in expected
        }
        for prefix, layer in layers.items():
            method = layer.quant_method
            assert isinstance(method, QuarkOCP_MX_MoEMethod)
            assert method.mxfp4_backend is Mxfp4MoeBackend.HUMMING
            for name, parameter in layer.named_parameters():
                parameter.data.fill_(124 if name.endswith("_scale") else 0x22)
            method.process_weights_after_loading(layer)
            assert method.moe_quant_config is not None
            assert method.moe_quant_config.quant_dtype == expected[prefix]


@pytest.mark.parametrize("strict", [False, True], ids=["default", "strict"])
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_online_mxfp4_b12x_distinguishes_omitted_and_bf16(
    tmp_path, monkeypatch, strict
):
    """Online targets preserve whether the activation was explicitly supplied."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.b12x import B12xExperts

    if not B12xExperts._supports_current_device():
        pytest.skip("Requires b12x MoE on SM12x")
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict)))
    monkeypatch.setenv("VLLM_B12X_MOE_FP4_FORCE_A16", "0")
    _write_minimal_llama_config(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), dtype="bfloat16", skip_tokenizer_init=True
        ),
        kernel_config=KernelConfig(moe_backend="b12x"),
    )
    quant_config = OnlineQuantizationConfig(
        QuantizationConfigArgs(
            targets={
                "b12x.default": QuantSpec(weight="mxfp4"),
                "b12x.bf16": QuantSpec(weight="mxfp4", activation=None),
            }
        )
    )

    def make_layer(prefix):
        return FusedMoEFactory(
            num_experts=2,
            top_k=1,
            hidden_size=256,
            intermediate_size=256,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix=prefix,
        )

    with set_current_vllm_config(config), torch.device(DEVICE):
        if strict:
            with pytest.raises(ValueError, match="moe_backend='b12x'.*activation="):
                make_layer("b12x.default")
        else:
            assert (
                make_layer("b12x.default").routed_experts.quant_method.mxfp4_backend
                is Mxfp4MoeBackend.B12X_MXFP4_MXFP8
            )
        assert (
            make_layer("b12x.bf16").routed_experts.quant_method.mxfp4_backend
            is Mxfp4MoeBackend.B12X_MXFP4_BF16
        )


@pytest.mark.parametrize(
    "overrides",
    [
        None,
        {"ignore": ["model.layers.0.self_attn.o_proj"]},
        {
            "linear": "fp8_per_block",
            "ignore": ["model.layers.0.self_attn.o_proj"],
        },
    ],
    ids=["defaults", "ignore", "linear-and-ignore"],
)
def test_legacy_fp8_online_quantization_uses_per_tensor_shorthand(
    tmp_path, caplog, disable_log_dedup, overrides
) -> None:
    """The legacy alias preserves overrides and fills in per-tensor defaults."""
    _write_minimal_llama_config(tmp_path)
    model_config = ModelConfig(
        model=str(tmp_path), quantization="fp8", quantization_config=overrides
    )

    result = weight_utils.get_quant_config(model_config, LoadConfig())

    assert isinstance(result, OnlineQuantizationConfig)
    assert result.args == resolve_quantization_config("fp8_per_tensor", overrides)
    assert "--quantization fp8 is deprecated for online quantization" in caplog.text
    assert "--quantization fp8_per_tensor instead" in caplog.text


@pytest.mark.parametrize(
    "quantization_config",
    [
        {"moe": {"activation": "mxfp8"}},
        {"targets": {"*experts*": {"activation": "mxfp8"}}},
    ],
)
def test_online_activation_only_spec_raises(tmp_path, quantization_config) -> None:
    """Without a weight key, standalone online quantization would silently no-op."""
    _write_minimal_llama_config(tmp_path)
    model_config = ModelConfig(
        model=str(tmp_path),
        quantization="online",
        quantization_config=resolve_quantization_config("online", quantization_config),
    )
    with pytest.raises(ValueError, match="does not set a weight quantization key"):
        config = weight_utils.get_quant_config(model_config, LoadConfig())
        assert isinstance(config, OnlineQuantizationConfig)
        config.resolve_quant_method_cls(RoutedExperts, "model.layers.0.mlp.experts")


@pytest.mark.parametrize(
    "quantization_config",
    [
        {"linear": "fp8_per_tensor"},
        {"targets": {"*o_proj": "fp8_per_tensor"}},
        {"targets": {"*experts*": {"weight": "mxfp4", "activation": "mxfp8"}}},
        {"lm_head": "fp8_per_channel"},
    ],
    ids=["linear", "targets_shorthand", "targets_spec", "lm_head"],
)
def test_unquantized_checkpoint_weight_config_selects_online(
    tmp_path, quantization_config
) -> None:
    """Weight specs on an unquantized checkpoint need no `--quantization online`."""
    _write_minimal_llama_config(tmp_path)
    model_config = ModelConfig(
        model=str(tmp_path), quantization_config=quantization_config
    )

    assert model_config.quantization == "online"
    config = weight_utils.get_quant_config(model_config, LoadConfig())
    assert isinstance(config, OnlineQuantizationConfig)
    assert config.args == resolve_quantization_config("online", quantization_config)


@pytest.mark.parametrize(
    "quantization_config",
    [
        {"moe": {"activation": "mxfp8"}},
        {"targets": {"*experts*": {"activation": "mxfp8"}}},
        {"ignore": ["lm_head"]},
    ],
    ids=["moe_activation", "targets_activation", "ignore_only"],
)
def test_unquantized_checkpoint_config_without_weights_raises(
    tmp_path, quantization_config
) -> None:
    """A config that quantizes no weights of an unquantized checkpoint is rejected
    instead of being dropped."""
    _write_minimal_llama_config(tmp_path)
    with pytest.raises(ValueError, match="quantizes no weights"):
        ModelConfig(model=str(tmp_path), quantization_config=quantization_config)


@pytest.mark.parametrize(
    ("speculative_config", "error"),
    [
        (None, "requires --speculative-config"),
        (
            {"method": "ngram", "num_speculative_tokens": 2},
            "draft_lm_head_quantization is not supported with speculative method",
        ),
        (
            {
                "method": "ngram",
                "num_speculative_tokens": 2,
                "draft_lm_head_quantization": "nvfp4",
            },
            "mutually exclusive",
        ),
    ],
    ids=["no_speculation", "forwarded", "both_set"],
)
def test_draft_lm_head_forwards_to_speculative_config(
    tmp_path, speculative_config, error
) -> None:
    """`draft_lm_head` leaves the target unquantized and is validated as
    `speculative_config.draft_lm_head_quantization`."""
    _write_minimal_llama_config(tmp_path)
    engine_args = EngineArgs(
        model=str(tmp_path),
        quantization_config={"draft_lm_head": "fp8_per_channel"},
        speculative_config=speculative_config,
    )
    model_config = engine_args.create_model_config()
    assert model_config.quantization is None
    assert model_config.quantization_config is None
    with pytest.raises(ValueError, match=error):
        engine_args.create_speculative_config(model_config, ParallelConfig())


@pytest.mark.parametrize(
    "shorthand,method_cls",
    [
        ("fp8_per_tensor", Fp8PerTensorOnlineLinearMethod),
        ("fp8_per_block", Fp8PerBlockOnlineLinearMethod),
        ("fp8_per_channel", Fp8PtpcOnlineLinearMethod),
    ],
)
def test_qianfan_online_fp8_keeps_vision_layers_unquantized(
    shorthand, method_cls
) -> None:
    """Model exclusions preserve the language backbone and shared defaults."""
    from vllm.model_executor.models.qianfan_ocr import (
        QianfanOCRForConditionalGeneration,
    )

    args = resolve_quantization_config(shorthand, None)
    assert args is not None
    config = OnlineQuantizationConfig(args)
    other_config = OnlineQuantizationConfig(args)
    model = QianfanOCRForConditionalGeneration.__new__(
        QianfanOCRForConditionalGeneration  # type: ignore[type-abstract]
    )
    model._patch_quant_config(
        SimpleNamespace(vision_config=SimpleNamespace(num_hidden_layers=2)),
        config,
    )

    for prefix in (
        "vision_model.encoder.layers.0.attn.qkv",
        "vision_model.encoder.layers.1.mlp.fc2",
        "language_model.lm_head",
        "mlp1.1",
        "mlp1.3",
    ):
        assert config.resolve_quant_method_cls(LinearBase, prefix) is None

    resolved = config.resolve_quant_method_cls(
        LinearBase, "language_model.model.layers.0.self_attn.qkv_proj"
    )
    assert resolved is not None and resolved[-1] is method_cls
    assert other_config.ignored_layers == []
    assert args.ignore == []


@pytest.mark.parametrize(
    ("is_act_and_mul", "expected_hidden_alignment"),
    [(True, 256), (False, 512)],
)
def test_online_nvfp4_reuses_kernel_when_weights_are_reprocessed(
    monkeypatch, is_act_and_mul, expected_hidden_alignment
) -> None:
    monkeypatch.setattr(current_platform, "is_device_capability_family", lambda _: True)
    select_backend = Mock(return_value=(object(), object))
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.online.nvfp4.select_nvfp4_moe_backend",
        select_backend,
    )
    moe_config = SimpleNamespace(is_act_and_mul=is_act_and_mul)
    method = Nvfp4OnlineMoEMethod(moe=moe_config)
    select_backend.assert_called_once_with(
        config=moe_config,
        weight_key=kNvfp4Static,
        activation_key=kNvfp4DynamicToken,
    )

    layer = Mock()
    converted_weights = [
        tuple(torch.full((2,), value + index) for index in range(8))
        for value in (1.0, 2.0, 0.5)
    ]
    convert_weights = Mock(side_effect=converted_weights)
    quant_config = SimpleNamespace(
        g1_alphas=converted_weights[0][2].clone(),
        g2_alphas=converted_weights[0][6].clone(),
    )
    alpha_ptrs = (quant_config.g1_alphas.data_ptr(), quant_config.g2_alphas.data_ptr())
    observed_scales = []
    process_weights = Mock(
        side_effect=lambda _: observed_scales.append(
            (quant_config.g1_alphas.clone(), quant_config.g2_alphas.clone())
        )
    )
    kernel = SimpleNamespace(
        fused_experts=SimpleNamespace(
            process_weights_after_loading=process_weights,
            keep_constants=lambda layer: None,
        )
    )
    make_kernel = Mock(return_value=kernel)
    get_quant_config = Mock(return_value=quant_config)
    monkeypatch.setattr(method, "get_fused_moe_quant_config", get_quant_config)

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.online.nvfp4."
        "convert_to_nvfp4_moe_kernel_format",
        convert_weights,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.online.nvfp4.replace_parameter",
        Mock(),
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.online.nvfp4.make_nvfp4_moe_kernel",
        make_kernel,
    )

    for weights in converted_weights:
        method._setup_kernel(layer)
        # Expert post-processing must observe fresh scales, with stable storage.
        torch.testing.assert_close(observed_scales[-1][0], weights[2])
        torch.testing.assert_close(observed_scales[-1][1], weights[6])
        assert method.moe_quant_config is quant_config
        assert (
            quant_config.g1_alphas.data_ptr(),
            quant_config.g2_alphas.data_ptr(),
        ) == alpha_ptrs

    assert method.moe_kernel is kernel
    assert convert_weights.call_count == 3
    assert all(
        call.kwargs["trtllm_hidden_alignment"] == expected_hidden_alignment
        for call in convert_weights.call_args_list
    )
    make_kernel.assert_called_once()
    assert make_kernel.call_args.kwargs["per_token_activation"] is True
    get_quant_config.assert_called_once()
    assert process_weights.call_count == 3


def _fully_quantized_quark_config(**overrides: Any) -> QuarkConfig:
    global_config = {
        name: dict(dtype="int8", qscheme="per_tensor", is_dynamic=False, symmetric=True)
        for name in ("weight", "input_tensors")
    }
    return QuarkConfig(
        {
            "exclude": [],
            "global_quant_config": global_config | overrides,
            "layer_quant_config": {},
            "layer_type_quant_config": {},
        }
    )


def _fully_quantized_modelopt_config() -> ModelOptFp8Config:
    return ModelOptFp8Config(
        quant_method="FP8",
        is_checkpoint_fp8_serialized=True,
        kv_cache_quant_method=None,
        exclude_modules=[],
    )


def _fully_quantized_modelopt_mxfp8_config() -> ModelOptMxFp8Config:
    return ModelOptMxFp8Config(
        is_checkpoint_mxfp8_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=["lm_head"],
    )


def _moe_only_compressed_tensors_config() -> CompressedTensorsConfig:
    return CompressedTensorsConfig(
        target_scheme_map={"RoutedExperts": {}},
        ignore=[],
        quant_format="pack-quantized",
    )


def _write_minimal_llama_config(
    model_path: Path, quantization_config: dict[str, Any] | None = None
) -> None:
    config: dict[str, Any] = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_hidden_layers": 1,
        "vocab_size": 32,
        "max_position_embeddings": 32,
    }
    if quantization_config is not None:
        config["quantization_config"] = quantization_config
    (model_path / "config.json").write_text(json.dumps(config))


@pytest.mark.parametrize(
    "checkpoint_config_factory,raises_requantization_error",
    [
        pytest.param(_fully_quantized_quark_config, True, id="quark"),
        pytest.param(
            _fully_quantized_modelopt_config,
            True,
            id="modelopt",
        ),
        pytest.param(
            _fully_quantized_modelopt_mxfp8_config,
            False,
            id="modelopt_mxfp8",
        ),
        pytest.param(
            _moe_only_compressed_tensors_config,
            False,
            id="compressed_tensors",
        ),
    ],
)
@pytest.mark.skipif(
    not (current_platform.is_cuda() or current_platform.is_rocm()),
    reason="MXFP8 requantization requires CUDA or ROCm.",
)
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_online_prequantized_compatibility(
    checkpoint_config_factory,
    raises_requantization_error: bool,
    default_vllm_config,
) -> None:
    """Online weights replace only layers left unquantized by a checkpoint."""
    default_vllm_config.model_config = ModelConfig()
    checkpoint_config = checkpoint_config_factory()

    checkpoint_config.online_quantization_config = OnlineQuantizationConfig(
        quant_config_args(linear="mxfp8")
    )
    config = checkpoint_config

    layer_kwargs = {
        "input_size": 32,
        "output_size": 32,
        "bias": False,
        "params_dtype": torch.bfloat16,
        "quant_config": config,
        "prefix": "model.layers.0.self_attn.o_proj",
        "disable_tp": True,
    }

    layer = ColumnParallelLinear(**layer_kwargs)
    assert isinstance(layer.quant_method, Mxfp8OnlineLinearMethod)

    if layer.weight.is_meta:
        # Weight loading.
        layer = layer.to_empty(device=DEVICE)
        for parameter in layer.parameters():
            parameter.zero_()
    else:
        layer = layer.to(device=DEVICE)

    if raises_requantization_error:
        with pytest.raises(
            NotImplementedError,
            match="does not implement dequantize_weight|only supported for MXFP8",
        ):
            layer.quant_method.process_weights_after_loading(layer)
    else:
        layer.quant_method.process_weights_after_loading(layer)

    if isinstance(checkpoint_config, ModelOptMxFp8Config):
        assert isinstance(layer.quant_method, Mxfp8OnlineLinearMethod)
        assert layer.quant_method.uses_meta_device
        assert isinstance(
            layer.quant_method.requantization_source, ModelOptLinearMethod
        )
    elif not raises_requantization_error:
        assert layer.quant_method.uses_meta_device
        assert layer.quant_method.requantization_source is None


@pytest.mark.skipif(
    not (current_platform.is_cuda() or current_platform.is_rocm())
    or not is_quant_method_supported("fp8"),
    reason="Requires FP8 support on CUDA or ROCm.",
)
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_online_block_fp8_requantization_removes_source_scales(
    default_vllm_config, workspace_init
) -> None:
    """Blockwise FP8 replaces MXFP8 scales with its own scale parameter."""
    default_vllm_config.model_config = ModelConfig(dtype="bfloat16")
    quant_config = _fully_quantized_modelopt_mxfp8_config()
    quant_config.online_quantization_config = OnlineQuantizationConfig(
        QuantizationConfigArgs(linear="fp8_per_block")
    )
    with set_default_torch_dtype(torch.bfloat16), torch.device(DEVICE):
        layer = ColumnParallelLinear(
            input_size=256,
            output_size=256,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix="model.layers.0.self_attn.o_proj",
            disable_tp=True,
        )
        # The serialized weights start on the meta device: without materializing
        # them, the fills below are no-ops and kernels (deep_gemm) see meta tensors.
        _materialize_requantization_source(layer)
        with torch.no_grad():
            layer.weight.fill_(1)
            layer.weight_scale.fill_(127)  # E8M0 encoding of scale 1.

        layer.quant_method.process_weights_after_loading(layer)

        assert not hasattr(layer, "weight_scale")
        assert layer.weight_scale_inv.numel() > 0


@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_online_ignore_keeps_checkpoint_quantization_linear(
    default_vllm_config, monkeypatch
):
    """Ignoring online quantization does not replace a checkpoint method (linear)."""
    default_vllm_config.model_config = ModelConfig()
    quant_config = _fully_quantized_modelopt_config()
    prefix = "model.layers.0.self_attn.o_proj"
    quant_config.online_quantization_config = OnlineQuantizationConfig(
        quant_config_args(linear="mxfp8", ignore=[prefix])
    )
    monkeypatch.setattr(
        quant_config.online_quantization_config,
        "get_quant_method",
        lambda *args: pytest.fail("online method should not be constructed"),
    )

    layer = ColumnParallelLinear(
        input_size=32,
        output_size=32,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=quant_config,
        prefix=prefix,
        disable_tp=True,
    )

    assert isinstance(layer.quant_method, ModelOptLinearMethod)


@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_online_quantization_configures_prequantized_moe(
    default_vllm_config,
) -> None:
    """Configure the checkpoint method as the online MoE's weight source."""
    default_vllm_config.model_config = ModelConfig()
    prefix = "model.layers.0.mlp.experts"
    quant_config = _fully_quantized_quark_config()
    quant_config.online_quantization_config = OnlineQuantizationConfig(
        quant_config_args(linear="mxfp4", moe="mxfp4")
    )

    layer = FusedMoEFactory(
        num_experts=4,
        top_k=2,
        hidden_size=32,
        intermediate_size=64,
        params_dtype=torch.bfloat16,
        quant_config=quant_config,
        prefix=prefix,
    )

    assert isinstance(layer._quant_method, Mxfp4OnlineMoEMethod)
    assert layer._quant_method.requantization_source is not None
    # Serialized experts are materialized and requantized one layer at a time.
    assert layer._quant_method.uses_meta_device
    assert all(
        p.is_meta for p in layer._quant_method.requantization_source_parameters.values()
    )


def _pack_e2m1(values: torch.Tensor) -> torch.Tensor:
    codes = torch.zeros_like(values, dtype=torch.uint8)
    for code, magnitude in enumerate((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)):
        codes[values.abs() == magnitude] = code
    codes |= (values < 0).to(torch.uint8) << 3
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def _serialize_nvfp4_experts(
    weights: torch.Tensor, global_scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    packed_weights = []
    block_scales = []
    reconstructed_weights = []
    for weight, global_scale in zip(weights, global_scales, strict=True):
        fp4_values, block_scale = ref_nvfp4_quant(weight, global_scale, block_size=16)
        packed_weights.append(_pack_e2m1(fp4_values))
        block_scales.append(block_scale.to(torch.float8_e4m3fn))
        reconstructed_weights.append(
            (
                fp4_values.reshape(*fp4_values.shape[:-1], -1, 16)
                * (block_scale / global_scale).unsqueeze(-1)
            )
            .reshape_as(weight)
            .to(weight.dtype)
        )
    return (
        torch.stack(packed_weights),
        torch.stack(block_scales),
        torch.stack(reconstructed_weights),
    )


def _materialize_requantization_source(layer: torch.nn.Module) -> None:
    """Materialize the serialized (meta) weights of an online MoE layer and drop its
    layerwise tracking, as the layerwise loader does once a layer is fully loaded,
    for tests that load or process the layer by hand."""
    for name, parameter in list(layer.named_parameters(recurse=False)):
        if parameter.is_meta:
            setattr(layer, name, materialize_meta_tensor(parameter))
            # Parameters created without a loader were wrapped around the default.
            original_loader = _get_original_loader(parameter)
            if original_loader is default_weight_loader:
                del layer._parameters[name].weight_loader
            else:
                layer._parameters[name].weight_loader = original_loader
    get_layerwise_info(layer).reset()


def _make_nvfp4_moe_source(source_format: str, moe, monkeypatch):
    if source_format == "compressed_tensors":
        monkeypatch.setattr(
            "vllm.model_executor.layers.quantization.compressed_tensors."
            "compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4."
            "select_nvfp4_moe_backend",
            lambda **kwargs: (object(), None),
        )
        monkeypatch.setattr(
            "vllm.model_executor.layers.quantization.compressed_tensors."
            "compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4."
            "is_global_sf_supported_for_nvfp4_backend",
            lambda backend: False,
        )
        return CompressedTensorsW4A4Nvfp4MoEMethod(moe)

    if source_format == "quark":
        monkeypatch.setattr(
            "vllm.model_executor.layers.quantization.quark.quark_moe."
            "select_nvfp4_moe_backend",
            lambda **kwargs: (object(), None),
        )
        return QuarkNvfp4MoEMethod(
            moe=moe,
            quant_config=QuarkConfig({}),
            activation_quant_key=kNvfp4Dynamic,
        )

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.modelopt.select_nvfp4_moe_backend",
        lambda **kwargs: (object(), None),
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.modelopt."
        "is_global_sf_supported_for_nvfp4_backend",
        lambda backend: False,
    )
    config = ModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=[],
    )
    return ModelOptNvFp4FusedMoE(config, moe)


def _nvfp4_moe_checkpoint_tensors(
    source_format: str,
    w1: torch.Tensor,
    w3: torch.Tensor,
    w2: torch.Tensor,
    w1_global_scale: torch.Tensor,
    w3_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    w1_packed, w1_scale, w1_reference = _serialize_nvfp4_experts(w1, w1_global_scale)
    w3_packed, w3_scale, w3_reference = _serialize_nvfp4_experts(w3, w3_global_scale)
    w2_packed, w2_scale, w2_reference = _serialize_nvfp4_experts(w2, w2_global_scale)
    tensors = {
        "w13_weight_scale": torch.cat((w1_scale, w3_scale), dim=1),
        "w2_weight_scale": w2_scale,
    }
    if source_format == "compressed_tensors":
        tensors.update(
            {
                "w13_weight_packed": torch.cat((w1_packed, w3_packed), dim=1),
                "w2_weight_packed": w2_packed,
                "w13_weight_global_scale": torch.stack(
                    (w1_global_scale, w3_global_scale), dim=1
                ),
                "w2_weight_global_scale": w2_global_scale,
                "w13_input_global_scale": torch.ones_like(
                    torch.stack((w1_global_scale, w3_global_scale), dim=1)
                ),
                "w2_input_global_scale": torch.ones_like(w2_global_scale),
            }
        )
    else:
        tensors.update(
            {
                "w13_weight": torch.cat((w1_packed, w3_packed), dim=1),
                "w2_weight": w2_packed,
                "w13_weight_scale_2": 1.0
                / torch.stack((w1_global_scale, w3_global_scale), dim=1),
                "w2_weight_scale_2": 1.0 / w2_global_scale,
                (
                    "w13_input_scale_2"
                    if source_format == "quark"
                    else "w13_input_scale"
                ): torch.ones_like(
                    torch.stack((w1_global_scale, w3_global_scale), dim=1)
                ),
                (
                    "w2_input_scale_2" if source_format == "quark" else "w2_input_scale"
                ): torch.ones_like(w2_global_scale),
            }
        )
    return tensors, torch.cat((w1_reference, w3_reference), dim=1), w2_reference


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize("projection", ["column", "row", "merged", "merged_unequal"])
@pytest.mark.parametrize("source_format", ["modelopt_mxfp8", "modelopt_nvfp4"])
def test_weight_loading_requantization(
    source_format: str,
    projection: str,
    tp_rank: int,
    default_vllm_config,
    monkeypatch,
) -> None:
    """Checkpoint sources retain parameter-specific loaders under online overrides."""
    default_vllm_config.model_config = SimpleNamespace(dtype=torch.bfloat16)
    for module in (
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.parameter",
    ):
        monkeypatch.setattr(f"{module}.get_tensor_model_parallel_rank", lambda: tp_rank)
        monkeypatch.setattr(f"{module}.get_tensor_model_parallel_world_size", lambda: 2)
    if source_format == "modelopt_mxfp8":
        monkeypatch.setattr(
            "vllm.model_executor.layers.quantization.modelopt.init_mxfp8_linear_kernel",
            lambda **kwargs: Mock(),
        )
        config = _fully_quantized_modelopt_mxfp8_config()
    elif source_format == "modelopt_nvfp4":
        config = ModelOptNvFp4Config(is_checkpoint_nvfp4_serialized=True)
    else:
        pytest.fail(f"Unsupported checkpoint source: {source_format}")
    config.online_quantization_config = OnlineQuantizationConfig(
        quant_config_args(linear="fp8_per_channel")
    )
    kwargs = dict(
        input_size=128,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=config,
        prefix="model.layers.0.self_attn.o_proj",
    )
    output_sizes = [64, 32, 32] if projection == "merged_unequal" else [64, 64]
    is_merged = projection.startswith("merged")
    if is_merged:
        layer = MergedColumnParallelLinear(output_sizes=output_sizes, **kwargs)
    elif projection == "row":
        layer = RowParallelLinear(output_size=64, **kwargs)
    else:
        layer = ColumnParallelLinear(output_size=64, **kwargs)
    _materialize_requantization_source(layer)
    target = layer.quant_method
    # Online processing must remain assigned to the requested target.
    assert isinstance(target, Fp8PtpcOnlineLinearMethod)
    source = target.requantization_source
    # Checkpoint parameters must belong to the selected source method.
    assert isinstance(source, ModelOptLinearMethod)
    for name in ("weight", "weight_scale"):
        # Source registration must choose V2 rather than the online target's loader.
        assert getattr(layer, name).weight_loader == layer.weight_loader_v2

    torch.manual_seed(11)
    rows = sum(output_sizes) if is_merged else 64
    if source_format == "modelopt_mxfp8":
        checkpoint = {
            "weight": torch.randn(rows, 128, dtype=torch.bfloat16).to(
                MXFP8_VALUE_DTYPE
            ),
            "weight_scale": torch.randint(124, 131, (rows, 4), dtype=MXFP8_SCALE_DTYPE),
        }
    elif source_format == "modelopt_nvfp4":
        checkpoint = {
            "weight": torch.full((rows, 64), 0x22, dtype=torch.uint8),
            "weight_scale": torch.ones(rows, 8, dtype=torch.float8_e4m3fn),
            "weight_scale_2": torch.tensor(
                [2.0, 3.0, 5.0][: len(output_sizes)] if is_merged else [2.0]
            ),
        }
    else:
        pytest.fail(f"Unsupported checkpoint source: {source_format}")
    expected = {}
    for name, tensor in checkpoint.items():
        param = getattr(layer, name)
        if name == "weight_scale_2":
            if is_merged:
                for shard, scale in enumerate(tensor):
                    param.weight_loader(param, scale, shard)
            else:
                param.weight_loader(param, tensor)
            expected[name] = tensor
        elif is_merged:
            parts = tensor.split(output_sizes, dim=0)
            for shard, part in enumerate(parts):
                param.weight_loader(param, part, shard)
            expected[name] = torch.cat(
                [part.chunk(2, dim=0)[tp_rank] for part in parts]
            )
        else:
            param.weight_loader(param, tensor)
            expected[name] = tensor.chunk(2, dim=1 if projection == "row" else 0)[
                tp_rank
            ]
        # TP loading must preserve each source weight/scale shard exactly.
        torch.testing.assert_close(
            param.cpu().float(), expected[name].float(), rtol=0, atol=0
        )
    actual_weight = source.dequantize_weight(layer)
    reference = source.dequantize_weight(
        SimpleNamespace(**expected, logical_widths=layer.logical_widths)
    )
    # Loaded source shards must dequantize identically to their checkpoint slices.
    torch.testing.assert_close(actual_weight.cpu(), reference.cpu(), rtol=0, atol=0)
    if source_format == "modelopt_nvfp4":
        widths = layer.logical_widths if is_merged else [actual_weight.shape[0]]
        expected_values = torch.repeat_interleave(
            checkpoint["weight_scale_2"], torch.tensor(widths)
        )
        torch.testing.assert_close(
            actual_weight.cpu().float(),
            expected_values[:, None].expand_as(actual_weight),
            rtol=0,
            atol=0,
        )
    # Source loading must leave the online processing method attached.
    assert layer.quant_method is target


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    "source_format",
    [
        pytest.param("compressed_tensors", id="compressed_tensors_nvfp4"),
        pytest.param("modelopt", id="modelopt_nvfp4"),
        pytest.param("quark", id="quark_nvfp4"),
    ],
)
@override_parallel_groups(SingleRankGroup())
def test_weight_loading_requantization_moe(
    source_format: str, default_vllm_config, monkeypatch
) -> None:
    """Online re-quantization uses the original quant method for loading."""
    from tests.kernels.moe.utils import make_dummy_moe_config

    default_vllm_config.model_config = SimpleNamespace(dtype=torch.bfloat16)
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.online.fp8.select_fp8_moe_backend",
        lambda **kwargs: (None, None),
    )
    config = make_dummy_moe_config(num_experts=2, hidden_dim=32, intermediate_size=64)
    source = _make_nvfp4_moe_source(source_format, config, monkeypatch)
    quant_config = Mock()
    quant_config.packed_modules_mapping = {}
    quant_config.get_name.return_value = source_format
    quant_config.get_quant_method.return_value = source
    quant_config.online_quantization_config = OnlineQuantizationConfig(
        quant_config_args(moe="fp8_per_tensor")
    )
    prefix = "model.layers.0.mlp.experts"

    def make_layer() -> RoutedExperts:
        return RoutedExperts(
            prefix,
            torch.bfloat16,
            config,
            quant_config,
            expert_map_manager=SimpleNamespace(
                local_num_experts=2,
                num_fused_shared_experts=0,
                placement_strategy="linear",
                expert_map=None,
                expert_mask=None,
                routing_tables=None,
                map_global_to_local=lambda index: index,
            ),
        )

    layer = make_layer()
    _materialize_requantization_source(layer)
    target = layer.quant_method
    # Construction must select the override, not execute the checkpoint method.
    assert isinstance(target, Fp8PerTensorOnlineMoEMethod)
    # Source allocation and loading must use the original checkpoint method.
    assert target.requantization_source is source
    # Requantization requires a checkpoint source for dequantization.
    assert source is not None
    torch.manual_seed(11)
    w1 = torch.randn(2, 64, 32, dtype=torch.bfloat16)
    w3 = torch.randn_like(w1)
    w2 = torch.randn(2, 32, 64, dtype=torch.bfloat16)
    tensors, expected_w13, expected_w2 = _nvfp4_moe_checkpoint_tensors(
        source_format,
        w1,
        w3,
        w2,
        torch.tensor([96.0, 160.0]),
        torch.tensor([40.0, 72.0]),
        torch.tensor([128.0, 56.0]),
    )
    # Distinct input scales expose gate/up overwrites independently of dequantization.
    input_name = {
        "compressed_tensors": "w13_input_global_scale",
        "modelopt": "w13_input_scale",
        "quark": "w13_input_scale_2",
    }[source_format]
    tensors[input_name] = torch.tensor([[0.25, 0.5], [0.75, 1.0]])
    checkpoint = []
    for name, tensor in tensors.items():
        stem, suffix = name.split("_", 1)
        projections = ("gate_proj", "up_proj") if stem == "w13" else ("down_proj",)
        for expert in range(2):
            parts = (
                tensor[expert].chunk(2, dim=0) if stem == "w13" else (tensor[expert],)
            )
            for projection, part in zip(projections, parts, strict=True):
                checkpoint.append((f"{expert}.{projection}.{suffix}", part))
    # Input scales first: a loader counting them more than once would complete
    # the layerwise element count before the last checkpoint tensor.
    checkpoint.sort(key=lambda item: "input" not in item[0])

    # Serialized sources are exactly sized: an unmaterialized layer must wait
    # for its last checkpoint tensor before it is requantized.
    meta_layer = make_layer()
    meta_info = get_layerwise_info(meta_layer)
    list(meta_layer.load_weights(checkpoint[:-1]))
    assert meta_info.load_numel_total is not None
    assert 0 < meta_info.load_numel < meta_info.load_numel_total

    loaded = set(layer.load_weights(checkpoint))

    # Every source parameter must be reached through checkpoint-name mapping.
    assert loaded == set(tensors)

    for name, expected in tensors.items():
        # Public loading must preserve all packed weights and scale conventions.
        torch.testing.assert_close(getattr(layer, name).cpu(), expected, rtol=0, atol=0)
    ((_, actual_w13, actual_w2),) = source.dequantize_weight(layer)

    # Gate/up ordering and distinct global scales must survive source loading.
    torch.testing.assert_close(actual_w13.cpu(), expected_w13, rtol=0, atol=0)
    # Down-projection block and global scales must survive source loading.
    torch.testing.assert_close(actual_w2.cpu(), expected_w2, rtol=0, atol=0)

    # Source-aware loading must not replace the target used for processing/inference.
    assert layer.quant_method is target


@pytest.mark.parametrize("is_act_and_mul", [False, True])
@pytest.mark.parametrize(
    "target_hidden,target_intermediate,has_bias,error",
    [
        pytest.param(16, 32, False, None, id="unpadded"),
        pytest.param(24, 48, False, None, id="padded"),
        pytest.param(24, 48, True, NotImplementedError, id="bias-with-padding"),
        pytest.param(8, 32, False, ValueError, id="shrinking-hidden"),
        pytest.param(16, 16, False, ValueError, id="shrinking-intermediate"),
    ],
)
def test_online_requantized_moe_padding(
    is_act_and_mul: bool,
    target_hidden: int,
    target_intermediate: int,
    has_bias: bool,
    error: type[Exception] | None,
) -> None:
    """Preserve logical expert weights and shard boundaries when padding."""
    num_shards = 2 if is_act_and_mul else 1
    w13 = torch.arange(
        2 * num_shards * 32 * 16, device="cpu", dtype=torch.float32
    ).reshape(2, num_shards * 32, 16)
    w2 = torch.arange(2 * 16 * 32, device="cpu", dtype=torch.float32).reshape(2, 16, 32)
    method = Fp8PerTensorOnlineMoEMethod.__new__(Fp8PerTensorOnlineMoEMethod)
    method.moe = SimpleNamespace(
        w13_num_shards=num_shards, is_act_and_mul=is_act_and_mul, has_bias=has_bias
    )
    method.requantization_source = Mock()
    method.requantization_source.dequantize_weight.return_value = iter(
        [(slice(0, 2), w13, w2)]
    )
    layer = SimpleNamespace(
        local_num_experts=2,
        expert_map_manager=SimpleNamespace(num_fused_shared_experts=0),
        moe_config=SimpleNamespace(
            hidden_dim_unpadded=16,
            intermediate_size_per_partition_unpadded=32,
            hidden_dim=target_hidden,
            intermediate_size_per_partition=target_intermediate,
        ),
        w13_bias=torch.zeros(2, num_shards * 32, device="cpu") if has_bias else None,
        w2_bias=torch.zeros(2, 16, device="cpu") if has_bias else None,
    )
    if error is not None:
        message = "biases is unsupported" if has_bias else "cannot shrink weights"
        # Unsupported padding must fail explicitly rather than truncate weights.
        with pytest.raises(error, match=message):
            method.get_weights_for_quantization(layer)
        return

    padded_w13, padded_w2 = method.get_weights_for_quantization(layer)
    if (target_hidden, target_intermediate) == (16, 32):
        # Unpadded w13 must not allocate a replacement tensor.
        assert padded_w13 is w13
        # Unpadded w2 must not allocate a replacement tensor.
        assert padded_w2 is w2

    expected_w13 = w13.new_zeros(2, num_shards * target_intermediate, target_hidden)

    for shard in range(num_shards):
        start = shard * target_intermediate
        expected_w13[:, start : start + 32, :16] = w13[:, shard * 32 : (shard + 1) * 32]

    expected_w2 = w2.new_zeros(2, target_hidden, target_intermediate)
    expected_w2[:, :16, :32] = w2

    # Preserve each gate/up shard and zero all added rows and columns.
    torch.testing.assert_close(padded_w13, expected_w13, rtol=0, atol=0)

    # Preserve the logical down projection and zero both padding dimensions.
    torch.testing.assert_close(padded_w2, expected_w2, rtol=0, atol=0)


@pytest.mark.skipif(
    not (current_platform.is_cuda() or current_platform.is_rocm())
    or not is_quant_method_supported("fp8"),
    reason="Requires FP8 support on CUDA or ROCm.",
)
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("source_format", ["compressed_tensors", "modelopt", "quark"])
@pytest.mark.parametrize(
    "online_target",
    [
        "fp8_per_tensor",
        "fp8_per_block",
        "fp8_per_channel",
        "mxfp4",
        "mxfp8",
        "int8",
    ],
)
@override_parallel_groups(SingleRankGroup())
def test_online_requantized_moe_reload(
    source_format: str,
    online_target: str,
    default_vllm_config,
    monkeypatch,
    tmp_path,
) -> None:
    """Reload each online target in place and match a fresh checkpoint conversion.

    Source loading is covered separately; this test isolates target reload processing.
    """
    from vllm.model_executor.layers.quantization.online import fp8 as online_fp8

    # Test conversion and reload behavior, not torch.compile.
    monkeypatch.setattr(
        online_fp8,
        "per_block_cast_to_fp8",
        online_fp8.per_block_cast_to_fp8.__wrapped__,
    )

    _write_minimal_llama_config(tmp_path)
    default_vllm_config.model_config = ModelConfig(
        model=str(tmp_path), dtype="bfloat16", skip_tokenizer_init=True
    )

    moe = SimpleNamespace(
        w13_num_shards=2,
        has_bias=False,
        is_act_and_mul=True,
        activation=MoEActivation.SILU,
        tp_size=1,
        use_mxfp4_w4a4_dsv4=False,
    )
    target_methods = {
        "fp8_per_tensor": (Fp8PerTensorOnlineMoEMethod, "fp8"),
        "fp8_per_block": (Fp8PerBlockOnlineMoEMethod, "fp8"),
        "fp8_per_channel": (Fp8PtpcOnlineMoEMethod, "fp8"),
        "mxfp4": (Mxfp4OnlineMoEMethod, "mxfp4"),
        "mxfp8": (Mxfp8OnlineMoEMethod, "mxfp8"),
        "int8": (Int8OnlineMoEMethod, "int8"),
    }
    method_cls, module_name = target_methods[online_target]
    monkeypatch.setattr(
        f"vllm.model_executor.layers.quantization.online.{module_name}."
        f"select_{module_name}_moe_backend",
        lambda **kwargs: (object(), object()),
    )
    source = _make_nvfp4_moe_source(source_format, moe, monkeypatch)

    if module_name in ("fp8", "mxfp8"):
        kernel_module = "vllm.model_executor.layers.fused_moe.oracle.fp8"
        converter_name = "convert_to_fp8_moe_kernel_format"
        factory_name = "make_fp8_moe_kernel"
        weight_names = ("w13", "w2", "w13_scale", "w2_scale")
    elif module_name == "mxfp4":
        kernel_module = "vllm.model_executor.layers.quantization.online.mxfp4"
        converter_name = "convert_weight_to_mxfp4_moe_kernel_format"
        factory_name = "make_mxfp4_moe_kernel"
        weight_names = (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
            "w13_bias",
            "w2_bias",
        )
    else:
        kernel_module = "vllm.model_executor.layers.quantization.online.int8"
        converter_name = "convert_to_int8_moe_kernel_format"
        factory_name = "make_int8_moe_kernel"
        weight_names = ("w13", "w2")

    converter = Mock(
        side_effect=lambda **kwargs: tuple(kwargs[name] for name in weight_names)
    )
    kernel = Mock()
    kernel_factory = Mock(return_value=kernel)
    monkeypatch.setattr(f"{kernel_module}.{converter_name}", converter)
    monkeypatch.setattr(f"{kernel_module}.{factory_name}", kernel_factory)
    device = current_platform.device_type
    size = 128

    def create_layer() -> tuple[torch.nn.Module, Any]:
        method = method_cls(moe=moe)
        monkeypatch.setattr(
            method, "get_fused_moe_quant_config", lambda layer: object()
        )
        method.set_requantization_source(source)
        layer = torch.nn.Module()
        layer.local_num_experts = 2
        layer.num_experts = 2
        layer.expert_map_manager = SimpleNamespace(num_fused_shared_experts=0)
        layer._expert_routing_tables = lambda: None
        layer.moe_config = SimpleNamespace(
            hidden_dim_unpadded=size,
            intermediate_size_per_partition_unpadded=size,
            hidden_dim=size,
            intermediate_size_per_partition=size,
            is_act_and_mul=True,
            moe_parallel_config=SimpleNamespace(tp_size=1),
        )
        layer._get_hidden_dim = RoutedExperts._get_hidden_dim
        layer._narrow_expert_data_for_padding = (
            RoutedExperts._narrow_expert_data_for_padding
        )
        layer.quant_method = method
        layer.quant_config = SimpleNamespace(online_quantization_config=None)
        method.create_weights(
            layer,
            num_experts=2,
            hidden_size=size,
            intermediate_size_per_partition=size,
            params_dtype=torch.bfloat16,
            weight_loader=default_weight_loader,
        )
        _materialize_requantization_source(layer)
        record_metadata_for_reloading(layer)
        return layer, method

    with torch.device(device):
        layer, method = create_layer()
        source_parameters = dict(method.requantization_source_parameters)
        source_names = set(source_parameters)
        packed_w13_name = (
            "w13_weight_packed"
            if source_format == "compressed_tensors"
            else "w13_weight"
        )
        # Source allocation must retain the packed NVFP4 checkpoint layout.
        assert source_parameters[packed_w13_name].shape == (
            2,
            2 * size,
            size // 2,
        )

        def serialized_weights(value: float) -> dict[str, torch.Tensor]:
            shape = (2, size, size)
            pattern = (
                torch.linspace(
                    -1.0, 1.0, size * size, device=device, dtype=torch.bfloat16
                )
                .reshape(1, size, size)
                .expand(shape)
            )
            w1 = pattern * value + value**2
            w3 = pattern.flip(-1) * (value * 2) - value**2
            w2 = pattern.flip(-2) * (value * 3) + value**2
            w1_global_scale = torch.tensor([96.0, 160.0], device=device)
            w3_global_scale = torch.tensor([40.0, 72.0], device=device)
            w2_global_scale = torch.tensor([128.0, 56.0], device=device)
            tensors, _, _ = _nvfp4_moe_checkpoint_tensors(
                source_format,
                w1,
                w3,
                w2,
                w1_global_scale,
                w3_global_scale,
                w2_global_scale,
            )
            return tensors

        def load_serialized_weights(
            layer: torch.nn.Module, weights: dict[str, torch.Tensor], *, reload: bool
        ) -> None:
            for name, loaded_weight in weights.items():
                parameter = getattr(layer, name)
                if reload:
                    parameter.weight_loader(parameter, loaded_weight)
                elif name in (packed_w13_name, "w2_weight", "w2_weight_packed"):
                    for expert in range(2):
                        if name == packed_w13_name:
                            gate, up = loaded_weight[expert].chunk(2, dim=0)
                            for shard_id, shard_weight in (("w1", gate), ("w3", up)):
                                RoutedExperts._load_w13(
                                    layer,
                                    parameter.data[expert],
                                    0,
                                    shard_id,
                                    shard_weight,
                                    0,
                                )
                        else:
                            RoutedExperts._load_w2(
                                layer,
                                parameter.data[expert],
                                1,
                                loaded_weight[expert],
                                0,
                            )
                else:
                    parameter.data.copy_(loaded_weight)

        # Initial loading replaces NVFP4 staging weights with online target weights.
        load_serialized_weights(layer, serialized_weights(0.25), reload=False)
        method.process_weights_after_loading(layer)
        finalize_layerwise_reload(layer, default_vllm_config.model_config)
        # Initial processing must invoke backend-format conversion exactly once.
        converter.assert_called_once()
        # Initial processing must construct the target kernel exactly once.
        kernel_factory.assert_called_once()
        # The method must attach the kernel returned by the factory.
        assert method.moe_kernel is kernel

        # Initial conversion must release references to the NVFP4 parameters.
        assert not method.requantization_source_parameters

        for name, parameter in source_parameters.items():
            # No original NVFP4 parameter object may remain attached to the layer.
            assert getattr(layer, name, None) is not parameter

        expected_dtype = {
            "mxfp4": torch.uint8,
            "int8": torch.int8,
            "mxfp8": torch.float8_e4m3fn,
        }.get(online_target, current_platform.fp8_dtype())

        # Gate/up weights must use the requested target's quantized dtype.
        assert layer.w13_weight.dtype == expected_dtype
        # Down-projection weights must use the same target dtype.
        assert layer.w2_weight.dtype == expected_dtype

        packed_factor = 2 if online_target == "mxfp4" else 1
        # Target packing must preserve both gate/up shards and expert count.
        assert layer.w13_weight.shape == (
            2,
            2 * size,
            size // packed_factor,
        )
        # Target packing must preserve the down-projection dimensions.
        assert layer.w2_weight.shape == (2, size, size // packed_factor)
        # Initial processing must materialize gate/up weights on the device.
        assert not layer.w13_weight.is_meta
        # Initial processing must materialize down-projection weights on the device.
        assert not layer.w2_weight.is_meta

        target_parameters = dict(layer.named_parameters())
        target_storage = {
            name: parameter.data_ptr() for name, parameter in target_parameters.items()
        }
        first_weights = {
            name: parameter.clone() for name, parameter in target_parameters.items()
        }
        second_checkpoint = serialized_weights(0.75)
        fresh_layer, fresh_method = create_layer()
        load_serialized_weights(fresh_layer, second_checkpoint, reload=False)
        fresh_method.process_weights_after_loading(fresh_layer)
        finalize_layerwise_reload(fresh_layer, default_vllm_config.model_config)
        expected_parameters = dict(fresh_layer.named_parameters())
        # Fresh conversion must produce the same target parameter schema.
        assert expected_parameters.keys() == target_parameters.keys()
        # The reference conversion must also release its NVFP4 staging references.
        assert not fresh_method.requantization_source_parameters
        for name in ("w13_weight", "w2_weight"):
            # Checkpoint B must change both matrices so stale reloads cannot pass.
            assert not torch.equal(expected_parameters[name], first_weights[name])
        converter.reset_mock()
        kernel_factory.reset_mock()

        # Reload restores the original NVFP4 checkpoint-facing layout, not the
        # already-converted target runtime layout.
        initialize_layerwise_reload(layer)

        # Reload must recreate every NVFP4 source parameter on the meta device.
        assert all(getattr(layer, name).is_meta for name in source_names)

        load_serialized_weights(layer, second_checkpoint, reload=True)
        finalize_layerwise_reload(layer, default_vllm_config.model_config)
        # Reload must reconvert checkpoint B rather than reuse checkpoint A's weights.
        converter.assert_called_once()
        # Reload must rebuild the kernel using the newly processed target tensors.
        kernel_factory.assert_called_once()
        # The method must attach the kernel returned by the reload factory call.
        assert method.moe_kernel is kernel

    # Reload must not retain references to temporary NVFP4 source parameters.
    assert not method.requantization_source_parameters

    source_only_names = source_names - target_parameters.keys()

    # NVFP4-only staging parameters must be absent or reset to the target's
    # non-parameter sentinel after reload processing.
    assert all(getattr(layer, name, None) is None for name in source_only_names)

    # Reload must restore exactly the target parameters, without extra staging weights.
    assert dict(layer.named_parameters()).keys() == target_parameters.keys()

    for name, parameter in target_parameters.items():
        # Reload must update target weights and scales without replacing Parameters.
        assert getattr(layer, name) is parameter

        assert parameter.data_ptr() == target_storage[name]
        assert not parameter.is_meta

        torch.testing.assert_close(parameter, expected_parameters[name], rtol=0, atol=0)


@pytest.mark.parametrize("targets", [False, True])
def test_activation_only_override_applies_to_checkpoint_method(
    default_vllm_config, tmp_path, monkeypatch, targets
) -> None:
    """Activation-only overrides remain available to the checkpoint method."""
    _write_minimal_llama_config(tmp_path)
    model_config = ModelConfig(
        model=str(tmp_path),
        quantization="compressed-tensors",
        quantization_config=quant_config_args(
            **{"targets": {"*layers.0.mlp.experts": {"activation": "mxfp8"}}}
            if targets
            else {"moe": {"activation": "mxfp8"}}
        ),
        hf_overrides={
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "format": "pack-quantized",
                "config_groups": {},
            }
        },
    )

    result = weight_utils.get_quant_config(model_config, LoadConfig())

    assert isinstance(result, CompressedTensorsConfig)
    assert isinstance(result.online_quantization_config, OnlineQuantizationConfig)
    # An activation-only override quantizes no layer online, and does not raise.
    assert (
        result.online_quantization_config.resolve_quant_method_cls(
            RoutedExperts, "model.layers.0.mlp.experts"
        )
        is None
    )

    default_vllm_config.model_config = model_config
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        _resolve_activation_key,
    )
    from vllm.model_executor.layers.quantization import resolve_quant_method

    # The activation key the checkpoint method resolves while it is built; a
    # `targets` override only applies to the layers it matches.
    keys = []
    monkeypatch.setattr(
        result,
        "get_quant_method",
        lambda *_: keys.append(_resolve_activation_key(None)),
    )
    for prefix in ("model.layers.0.mlp.experts", "model.layers.1.mlp.experts"):
        resolve_quant_method(result, _TestRoutedExperts(), prefix)
    assert keys == [kMxfp8Dynamic, None if targets else kMxfp8Dynamic]


def test_online_overlay_requires_normalized_quantization_config(tmp_path) -> None:
    """The loader rejects a raw config dict instead of silently ignoring it."""
    _write_minimal_llama_config(tmp_path)
    model_config = ModelConfig(
        model=str(tmp_path),
        quantization="compressed-tensors",
        quantization_config={"linear": "mxfp8"},
        hf_overrides={
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "format": "pack-quantized",
                "config_groups": {},
            }
        },
    )

    # assert isinstance(online_args, QuantizationConfigArgs)
    # in maybe_compose_online_quantization
    with pytest.raises(AssertionError):
        weight_utils.get_quant_config(model_config, LoadConfig())


def test_online_overlay_loads_checkpoint_config_file(tmp_path) -> None:
    """An online overlay must not bypass checkpoint config file loading."""
    _write_minimal_llama_config(tmp_path)
    (tmp_path / "quantize_config.json").write_text(
        '{"w_bit": 4, "q_group_size": 128, "zero_point": true}'
    )
    model_config = ModelConfig(
        model=str(tmp_path),
        quantization="awq",
        quantization_config=quant_config_args(linear="mxfp8"),
    )

    result = weight_utils.get_quant_config(model_config, LoadConfig())

    assert isinstance(result, AutoAWQConfig)
    assert result.weight_bits == 4
    assert result.group_size == 128
    assert result.zero_point
    assert isinstance(result.online_quantization_config, OnlineQuantizationConfig)
    assert result.online_quantization_config.args is model_config.quantization_config


@pytest.mark.parametrize(
    "quantization,checkpoint_quantization_config,is_config_file",
    [
        pytest.param("fp8_per_block", None, False, id="fp8-per-block-online"),
        pytest.param("mxfp4", None, False, id="mxfp4-online"),
        pytest.param("mxfp8", None, False, id="mxfp8-online"),
        pytest.param(
            "mxfp4",
            {"quant_method": "modelopt", "quant_algo": "NVFP4"},
            False,
            id="modelopt-nvfp4-to-online-mxfp4",
        ),
        pytest.param(
            "mxfp8",
            {"quant_method": "mxfp8", "ignored_layers": []},
            False,
            id="mxfp8-inline-checkpoint-config",
        ),
        pytest.param(
            "mxfp8",
            {"quant_method": "mxfp8", "ignored_layers": []},
            True,
            id="mxfp8-checkpoint-config-file",
        ),
    ],
)
def test_online_shorthand_selects_checkpoint_or_online_config(
    tmp_path, quantization, checkpoint_quantization_config, is_config_file
) -> None:
    """Online shorthands defer to checkpoint metadata when available."""
    if is_config_file:
        (tmp_path / "hf_quant_config.json").write_text(
            '{"quant_method": "mxfp8", "ignored_layers": []}'
        )

    _write_minimal_llama_config(
        tmp_path,
        None if is_config_file else checkpoint_quantization_config,
    )
    model_config = ModelConfig(model=str(tmp_path), quantization=quantization)

    result = weight_utils.get_quant_config(model_config, LoadConfig())

    if (
        checkpoint_quantization_config is not None
        and checkpoint_quantization_config.get("quant_algo") == "NVFP4"
    ):
        assert isinstance(result, ModelOptNvFp4Config)
        assert model_config.quantization == "modelopt_fp4"
        assert result.online_quantization_config is not None
        assert result.online_quantization_config.args == quant_config_args(
            linear="mxfp4", moe="mxfp4"
        )
    elif checkpoint_quantization_config is not None:
        assert isinstance(result, ModelOptMxFp8Config)
        assert result.online_quantization_config is None
    else:
        assert isinstance(result, OnlineQuantizationConfig)
        assert result.online_quantization_config is None


@pytest.mark.parametrize("quantization", [None, "mxfp4"])
@pytest.mark.parametrize("target", ["mxfp4", {"weight": "mxfp4"}])
def test_modelopt_nvfp4_targets_preserve_checkpoint_and_selection(
    tmp_path, quantization, target
) -> None:
    """Targets keep the NVFP4 loader without quantizing untargeted linears."""
    _write_minimal_llama_config(
        tmp_path, {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    )
    model_config = ModelConfig(
        model=str(tmp_path),
        quantization=quantization,
        quantization_config=QuantizationConfigArgs(targets={"*mlp*": target}),
    )
    result = weight_utils.get_quant_config(model_config, LoadConfig())

    assert isinstance(result, ModelOptNvFp4Config)
    online_config = result.online_quantization_config
    assert online_config is not None
    assert online_config.args.linear is None
    assert online_config.args.moe is None
    selected = online_config.resolve_quant_method_cls(
        ColumnParallelLinear, "model.layers.0.mlp.gate_proj"
    )
    assert selected is not None
    assert selected[3].weight == kMxfp4Static
    assert (
        online_config.resolve_quant_method_cls(
            ColumnParallelLinear, "model.layers.0.self_attn.q_proj"
        )
        is None
    )


@pytest.mark.skip_global_cleanup
def test_checkpoint_platform_validation_applies_to_untargeted_layers(
    tmp_path, default_vllm_config, dist_init, monkeypatch
) -> None:
    """A converted layer cannot make an unsupported native layer valid."""
    monkeypatch.setattr(type(current_platform), "supported_quantization", ["online"])
    _write_minimal_llama_config(
        tmp_path, {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    )
    model_config = ModelConfig(
        model=str(tmp_path),
        quantization_config=quant_config_args(targets={"*mlp*": "fp8_per_channel"}),
    )
    default_vllm_config.model_config = model_config
    config = weight_utils.get_quant_config(model_config, LoadConfig())
    kwargs = dict(
        input_size=128,
        output_size=64,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=config,
        disable_tp=True,
    )
    targeted = ColumnParallelLinear(prefix="model.layers.0.mlp.proj", **kwargs)
    assert isinstance(targeted.quant_method, Fp8PtpcOnlineLinearMethod)
    with pytest.raises(ValueError, match="modelopt_fp4.*not supported"):
        ColumnParallelLinear(prefix="model.layers.0.self_attn.proj", **kwargs)


def test_log_online_quantization_for_composable_config(monkeypatch) -> None:
    """Composable configs log their nested online quantization results."""
    online_config = OnlineQuantizationConfig(quant_config_args(linear="mxfp8"))
    online_config.quantized_layers = {
        "model.layers.0.self_attn.o_proj": ("linear", "mxfp8", None),
        "model.layers.1.self_attn.o_proj": ("linear", "mxfp8", None),
    }
    vllm_config = VllmConfig(quant_config=online_config)
    log_args = []
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.base_loader.logger.info",
        lambda *args: log_args.append(args),
    )

    log_online_quantization(vllm_config)

    assert log_args == [
        (
            "Quantizing %d layers of types: %s",
            2,
            "; ".join(online_config.quantized_layer_summaries),
        )
    ]


def test_online_quantization_unmatched_selections() -> None:
    """Patterns that select no layer are reported in config order."""
    config = OnlineQuantizationConfig(
        quant_config_args(
            targets={
                r"re:.*self_atn\.o_proj": "fp8_per_tensor",
                r"re:.*self_attn\.o_proj": "fp8_per_tensor",
                "lm_head": "fp8_per_channel",
                "*experts*": {"activation": "mxfp8"},
            }
        )
    )
    config.resolve_quant_method_cls(LinearBase, "model.layers.0.self_attn.o_proj")
    # An activation-only target selects a layer without quantizing it online.
    assert (
        config.resolve_quant_method_cls(RoutedExperts, "model.layers.0.mlp.experts")
        is None
    )
    assert not config.quantized_layers.get("model.layers.0.mlp.experts")

    assert config.unmatched_selections == [
        r"re:.*self_atn\.o_proj",
        "lm_head",
    ]
    assert (
        OnlineQuantizationConfig(
            quant_config_args(linear="fp8_per_tensor")
        ).unmatched_selections
        == []
    )


def test_online_quantization_unmatched_lm_head() -> None:
    """`lm_head` is reported until a layer takes it, e.g. on a model that
    builds its lm_head without a quantization config."""
    config = OnlineQuantizationConfig(quant_config_args(lm_head="fp8_per_channel"))
    assert config.unmatched_selections == ["lm_head"]
    config.quantized_layers = {"lm_head": ("lm_head", "fp8_per_channel", None)}
    assert config.unmatched_selections == []


@pytest.mark.parametrize(
    ("pipeline_parallel_size", "speculative", "warns"),
    [(1, False, True), (2, False, False), (1, True, False)],
    ids=["single_stage", "pipeline_parallel", "speculative"],
)
def test_log_online_quantization_warns_on_unmatched_targets(
    monkeypatch, pipeline_parallel_size: int, speculative: bool, warns: bool
) -> None:
    """An unmatched target is reported unless another stage or a drafter may
    use it."""
    config = OnlineQuantizationConfig(
        QuantizationConfigArgs(
            targets={"*o_proj": "fp8_per_tensor", "*typo_proj": "fp8_per_tensor"}
        )
    )
    config.resolve_quant_method_cls(LinearBase, "model.layers.0.self_attn.o_proj")
    vllm_config = VllmConfig(quant_config=config)
    vllm_config.parallel_config.pipeline_parallel_size = pipeline_parallel_size
    if speculative:
        vllm_config.speculative_config = SimpleNamespace()
    warnings: list[str] = []
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.base_loader.logger.warning",
        lambda message, *args: warnings.append(message % args),
    )

    log_online_quantization(vllm_config)

    if warns:
        assert len(warnings) == 1
        assert "no effect: *typo_proj." in warnings[0]
    else:
        assert warnings == []


def test_checkpoint_quantization_rejects_online_shorthand(tmp_path) -> None:
    """A checkpoint quant method cannot be replaced by an online shorthand."""
    _write_minimal_llama_config(tmp_path, {"quant_method": "mxfp4"})

    with pytest.raises(ValueError, match="does not match the quantization"):
        ModelConfig(model=str(tmp_path), quantization="fp8_per_channel")


def test_nvfp4_per_token_backend_contract() -> None:
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_moe import (
        FlashInferCuteDSLExperts,
    )
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe import (
        FlashInferExperts,
    )
    from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
        TrtLlmNvFp4ExpertsModular,
        TrtLlmNvFp4ExpertsMonolithic,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4DynamicToken,
        kNvfp4Static,
    )

    scheme = (kNvfp4Static, kNvfp4DynamicToken)
    assert TrtLlmNvFp4ExpertsMonolithic._supports_quant_scheme(*scheme)
    assert TrtLlmNvFp4ExpertsModular._supports_quant_scheme(*scheme)
    assert FlashInferCuteDSLExperts._supports_quant_scheme(*scheme)
    assert FlashInferCuteDSLExperts._supports_no_act_and_mul()
    assert not FlashInferExperts._supports_quant_scheme(*scheme)


@pytest.mark.parametrize("per_token_activation", [False, True])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.skipif(
    not has_flashinfer_nvlink_one_sided(), reason="Requires FI dispatch-format API"
)
def test_nvfp4_one_sided_sizes_dispatched_activations(
    monkeypatch, per_token_activation: bool, input_dtype: torch.dtype
) -> None:
    from flashinfer.fused_moe import QuantFormat
    from flashinfer.moe_ep import MoEEpCommParams

    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.all2all_utils import (
        flashinfer_one_sided_dispatch_layout,
    )
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
        TrtLlmNvFp4ExpertsModular,
    )

    config = make_dummy_moe_config(hidden_dim=6144, in_dtype=input_dtype)
    config.moe_parallel_config.dp_size = 2
    config.moe_parallel_config.ep_size = 2
    config.moe_parallel_config.use_ep = True
    config.moe_parallel_config.all2all_backend = "flashinfer_nvlink_one_sided"
    expert_quant_config = FusedMoEQuantConfig.make("nvfp4")

    def check_dispatch_layout(*, quant_config, input_dtype, **kwargs):
        assert quant_config is expert_quant_config
        layout = flashinfer_one_sided_dispatch_layout(
            config.hidden_dim, quant_config, input_dtype=input_dtype
        )
        if per_token_activation:
            assert input_dtype == config.in_dtype
            assert layout.dispatch_format == (
                QuantFormat.FP16 if input_dtype == torch.float16 else QuantFormat.BF16
            )
            expected_bytes = config.hidden_dim * config.in_dtype.itemsize
        else:
            assert input_dtype is None
            assert layout.dispatch_format == QuantFormat.NVFP4
            expected_bytes = config.hidden_dim // 2 + config.hidden_dim // 16
        params = MoEEpCommParams(
            num_experts=8,
            top_k=2,
            max_tokens_per_rank=32,
            hidden_size=config.hidden_dim,
            dtype=torch.bfloat16,
            dispatch_format=layout.dispatch_format,
        )
        assert params.dispatch_bytes_per_token == expected_bytes
        assert layout.extra_payload_bytes_per_token == 0
        assert expert_quant_config.quant_dtype == "nvfp4"
        raise RuntimeError("dispatch layout verified before allocation")

    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.oracle.base.maybe_make_prepare_finalize",
        check_dispatch_layout,
    )
    with pytest.raises(
        RuntimeError, match="dispatch layout verified before allocation"
    ):
        nvfp4_oracle.make_nvfp4_moe_kernel(
            moe_quant_config=expert_quant_config,
            moe_config=config,
            experts_cls=TrtLlmNvFp4ExpertsModular,
            backend=nvfp4_oracle.NvFp4MoeBackend.FLASHINFER_TRTLLM,
            per_token_activation=per_token_activation,
        )


@pytest.mark.parametrize(
    "quant_dtype,block_shape,hidden,alignment,expected_format,expected_bytes",
    [
        (None, None, 256, 0, "BF16", 512),
        ("nvfp4", None, 256, 0, "NVFP4", 144),
        ("mxfp8", None, 256, 128, "MXFP8", 264),
        ("mxfp8", None, 160, 128, "MXFP8", 168),
        (torch.float8_e4m3fn, [128, 128], 256, 0, "DeepSeekFp8", 264),
    ],
)
@pytest.mark.skipif(
    not has_flashinfer_nvlink_one_sided(), reason="Requires FI dispatch-format API"
)
def test_one_sided_dispatch_format_preserves_payload_capacity(
    quant_dtype, block_shape, hidden, alignment, expected_format, expected_bytes
):
    """Match the old payload sizes, including MXFP8's padded scale row."""
    from flashinfer.moe_ep import MoEEpCommParams

    from vllm.model_executor.layers.fused_moe.all2all_utils import (
        flashinfer_one_sided_dispatch_layout,
    )
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig

    quant_config = FusedMoEQuantConfig.make(quant_dtype, block_shape=block_shape)
    quant_config.mx_alignment = alignment
    layout = flashinfer_one_sided_dispatch_layout(hidden, quant_config)
    assert layout.dispatch_format.name == expected_format
    params = MoEEpCommParams(
        num_experts=8,
        top_k=2,
        max_tokens_per_rank=32,
        hidden_size=hidden,
        dtype=torch.bfloat16,
        dispatch_format=layout.dispatch_format,
    )
    assert (
        params.dispatch_bytes_per_token + layout.extra_payload_bytes_per_token
        == expected_bytes
    )


@pytest.mark.parametrize(
    "input_dtype",
    [torch.float32, torch.float8_e4m3fn, torch.float8_e5m2, torch.int8],
)
def test_nvfp4_one_sided_rejects_unsupported_input_dtype(input_dtype: torch.dtype):
    from vllm.model_executor.layers.fused_moe.all2all_utils import (
        flashinfer_one_sided_dispatch_layout,
    )
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig

    with pytest.raises(ValueError, match="unpacked inputs must be float16 or bfloat16"):
        flashinfer_one_sided_dispatch_layout(
            6144, FusedMoEQuantConfig.make("nvfp4"), input_dtype=input_dtype
        )


@pytest.mark.skipif(
    not is_quant_method_supported("fp8"),
    reason="FP8 is not supported on this GPU type.",
)
@pytest.mark.parametrize(
    (
        "model_name,quant_scheme,online_quant_args,expected_linear_cls,expected_moe_cls,extra_runner_kwargs"
    ),
    [
        # simple case - quantization='fp8_per_tensor'
        pytest.param(
            GRANITE_MODEL_NAME,
            "fp8_per_tensor",
            None,
            Fp8PerTensorOnlineLinearMethod,
            Fp8PerTensorOnlineMoEMethod,
            {},
            id="fp8_per_tensor",
        ),
        # FP8 KV cache with the fp8_per_tensor shorthand.
        pytest.param(
            GRANITE_MODEL_NAME,
            "fp8_per_tensor",
            None,
            Fp8PerTensorOnlineLinearMethod,
            Fp8PerTensorOnlineMoEMethod,
            {"kv_cache_dtype": "fp8"},
            id="fp8_per_tensor-fp8-kv-cache",
        ),
        pytest.param(
            GRANITE_MODEL_NAME,
            "fp8_per_tensor",
            None,
            Fp8PerTensorOnlineLinearMethod,
            Fp8PerTensorOnlineMoEMethod,
            {"linear_backend": "marlin", "moe_backend": "marlin"},
            marks=pytest.mark.skipif(
                not current_platform.is_cuda(),
                reason="Marlin online FP8 coverage is CUDA-only.",
            ),
            id="fp8_per_tensor-marlin",
        ),
        pytest.param(
            GRANITE_MODEL_NAME,
            "fp8_per_tensor",
            None,
            Fp8PerTensorOnlineLinearMethod,
            Fp8PerTensorOnlineMoEMethod,
            {
                "kv_cache_dtype": "fp8",
                "linear_backend": "marlin",
                "moe_backend": "marlin",
            },
            marks=pytest.mark.skipif(
                not current_platform.is_cuda(),
                reason="Marlin online FP8 coverage is CUDA-only.",
            ),
            id="fp8_per_tensor-fp8-kv-cache-marlin",
        ),
        # simple case - quantization='fp8_per_block'
        pytest.param(
            GRANITE_MODEL_NAME,
            "fp8_per_block",
            None,
            Fp8PerBlockOnlineLinearMethod,
            Fp8PerBlockOnlineMoEMethod,
            {},
            id="fp8_per_block",
        ),
        pytest.param(
            GRANITE_MODEL_NAME,
            "fp8_per_channel",
            None,
            Fp8PtpcOnlineLinearMethod,
            Fp8PtpcOnlineMoEMethod,
            {},
            id="fp8_per_channel",
        ),
        # quantization='online' with per-layer-kind overrides
        pytest.param(
            GRANITE_MODEL_NAME,
            "online",
            {
                "linear": "fp8_per_block",
                "moe": "fp8_per_tensor",
            },
            Fp8PerBlockOnlineLinearMethod,
            Fp8PerTensorOnlineMoEMethod,
            {},
            id="per_layer_kind_overrides",
        ),
        # quantization='online' with per-layer target patterns
        pytest.param(
            GRANITE_MODEL_NAME,
            "online",
            {
                "targets": {
                    r"re:.*self_attn\.o_proj": "fp8_per_block",
                    r"re:.*block_sparse_moe\.experts": "fp8_per_tensor",
                }
            },
            Fp8PerBlockOnlineLinearMethod,
            Fp8PerTensorOnlineMoEMethod,
            {},
            id="targets",
        ),
        # ignore with direct layer name
        pytest.param(
            GRANITE_MODEL_NAME,
            "fp8_per_tensor",
            # qkv_proj is fused from q_proj/k_proj/v_proj. The shard regex
            # remains supported alongside direct fused-name regexes.
            {"ignore": ["model.layers.1.self_attn.o_proj", "re:.*[qkv]_proj"]},
            Fp8PerTensorOnlineLinearMethod,
            Fp8PerTensorOnlineMoEMethod,
            {},
            id="ignore",
        ),
        pytest.param(
            GRANITE_MODEL_NAME,
            "mxfp4",
            None,
            Mxfp4OnlineLinearMethod,
            Mxfp4OnlineMoEMethod,
            {},
            id="mxfp4",
        ),
        pytest.param(
            PARTIALLY_PREQUANTIZED_MODEL_NAME,
            None,
            {"targets": {"model.layers.1.self_attn.o_proj": "mxfp8"}},
            Mxfp8OnlineLinearMethod,
            CompressedTensorsMoEMethod,
            {},
            id="partially_prequantized_checkpoint",
        ),
        pytest.param(
            GRANITE_MODEL_NAME,
            "mxfp4",
            {"moe": {"weight": "mxfp4", "activation": None}},
            Mxfp4OnlineLinearMethod,
            Mxfp4OnlineMoEMethod,
            # AITER_MXFP4_BF16 experts compute with MXFP8 activations and reject
            # a BF16 request; the Triton W4A16 kernel computes in BF16.
            (
                {"moe_backend": "aiter_triton_mxfp4_bf16"}
                if current_platform.is_rocm()
                else {}
            ),
            id="mxfp4_null_activation_override",
        ),
        pytest.param(
            GRANITE_MODEL_NAME,
            "online",
            {
                "targets": {
                    "*experts*": {
                        "weight": "mxfp4",
                        "activation": None,
                    },
                },
            },
            UnquantizedLinearMethod,
            Mxfp4OnlineMoEMethod,
            {},
            id="targets_activation_override",
        ),
        pytest.param(
            GRANITE_MODEL_NAME,
            "online",
            {"moe": "int4_per_group_32"},
            UnquantizedLinearMethod,
            Int4PerGroup32OnlineMoEMethod,
            {},
            marks=pytest.mark.skipif(
                not current_platform.is_rocm(),
                reason="int4_per_group_32 MoE is ROCm-only.",
            ),
            id="int4_per_group_32_moe",
        ),
        pytest.param(
            GRANITE_MODEL_NAME,
            "online",
            {"moe": {"weight": "mxfp8", "activation": "mxfp8"}},
            UnquantizedLinearMethod,
            Mxfp8OnlineMoEMethod,
            {},
            id="mxfp8_moe_mxfp8_activation",
        ),
        pytest.param(
            "vllm/Qwen3-0.6B-MXFP8",
            None,
            {"linear": "fp8_per_channel"},
            Fp8PtpcOnlineLinearMethod,
            None,
            {},
            id="requantization_mxfp8_ptcp_fp8",
        ),
        pytest.param(
            NVFP4_MOE_MODEL_NAME,
            None,
            {"targets": {"*mlp.experts*": "mxfp4"}},
            CompressedTensorsLinearMethod,
            Mxfp4OnlineMoEMethod,
            {},
            id="requantization_nvfp4_mxfp4_moe",
        ),
        pytest.param(
            MODELOPT_NVFP4_MOE_MODEL_NAME,
            None,
            {"targets": {"*mlp.experts*": "fp8_per_tensor"}},
            ModelOptLinearMethod,
            Fp8PerTensorOnlineMoEMethod,
            {},
            id="requantization_modelopt_nvfp4_fp8_moe",
        ),
    ],
)
@pytest.mark.parametrize(
    "use_rocm_aiter", [True, False] if current_platform.is_rocm() else [False]
)
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_online_quantization(
    model_name: str,
    quant_scheme: str | None,
    online_quant_args: dict | None,
    expected_linear_cls,
    expected_moe_cls,
    extra_runner_kwargs: dict,
    use_rocm_aiter: bool,
    monkeypatch,
    workspace_init,
) -> None:
    """Tests that online quantization frontend configuration works -
    selecting quant schemes, overriding quant schemes by type, ignoring
    layers.

    Does not test performance, peak memory usage, etc.
    """
    # TODO: Relax this condition once there is a native MXFP4_MXFP4
    # linear/moe backend supported on cuda.
    target_specs = (
        online_quant_args.get("targets", {})
        if isinstance(online_quant_args, dict)
        else {}
    )
    if (quant_scheme == "mxfp4" or expected_moe_cls is Mxfp4OnlineMoEMethod) and not (
        on_gfx950() or on_gfx942()
    ):
        pytest.skip("mxfp4 online quantization is only tested on AMD gfx942, gfx950.")

    if current_platform.is_rocm():
        monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1" if use_rocm_aiter else "0")
        rocm_aiter_ops.refresh_env_variables()
        if (
            not use_rocm_aiter
            and expected_moe_cls is Mxfp4OnlineMoEMethod
            and "activation" in str(online_quant_args)
        ):
            pytest.skip("Only AITER computes BF16 activations for MXFP4 MoE.")

    if current_platform.is_xpu():
        if quant_scheme in ("fp8_per_block", "fp8_per_channel"):
            pytest.skip(f"Skip test for online {quant_scheme} on XPU platform.")
        if model_name == MODELOPT_NVFP4_MOE_MODEL_NAME:
            pytest.skip(
                "modelopt_fp4 quantization (base format of "
                f"{MODELOPT_NVFP4_MOE_MODEL_NAME}) is not supported on XPU platform."
            )

    runner_kwargs = dict(extra_runner_kwargs)
    kv_cache_dtype = runner_kwargs.get("kv_cache_dtype", "auto")
    force_marlin = extra_runner_kwargs.get("linear_backend") == "marlin"
    if kv_cache_dtype == "fp8" and current_platform.is_device_capability_family(90):
        # FA3 requires BF16 output when the query input is FP8.
        runner_kwargs["dtype"] = "bfloat16"

    vllm_config_kwargs = {
        "cache_config": CacheConfig(cache_dtype=kv_cache_dtype),
        "kernel_config": KernelConfig(
            linear_backend=runner_kwargs.get("linear_backend", "auto"),
            moe_backend=runner_kwargs.get("moe_backend", "auto"),
        ),
    }
    if model_name in (NVFP4_MOE_MODEL_NAME, MODELOPT_NVFP4_MOE_MODEL_NAME):
        original_process = expected_moe_cls.process_weights_after_loading
        expected_source_cls = (
            CompressedTensorsW4A4Nvfp4MoEMethod
            if model_name == NVFP4_MOE_MODEL_NAME
            else ModelOptNvFp4FusedMoE
        )

        def assert_source_weights_released(method, layer) -> None:
            source_parameters = dict(method.requantization_source_parameters)
            assert isinstance(method.requantization_source, expected_source_cls)
            original_process(method, layer)
            assert not method.requantization_source_parameters
            for name, parameter in source_parameters.items():
                assert getattr(layer, name, None) is not parameter

            if expected_moe_cls is Mxfp4OnlineMoEMethod:
                assert layer.w13_weight_scale.dtype == torch.uint8
                assert layer.w2_weight_scale.dtype == torch.uint8
            else:
                assert layer.w13_weight.dtype == current_platform.fp8_dtype()
                assert layer.w2_weight.dtype == current_platform.fp8_dtype()

        monkeypatch.setattr(
            expected_moe_cls,
            "process_weights_after_loading",
            assert_source_weights_released,
        )

    if model_name == "vllm/Qwen3-0.6B-MXFP8":
        original_process = Fp8PtpcOnlineLinearMethod.process_weights_after_loading

        def assert_source_weights_released(method, layer) -> None:
            if getattr(layer, "_already_called_process_weights_after_loading", False):
                return
            source_parameters = dict(method.requantization_source_parameters)
            assert set(source_parameters) == {"weight", "weight_scale"}

            original_process(method, layer)

            assert not method.requantization_source_parameters
            assert layer.weight is not source_parameters["weight"]
            assert layer.weight_scale is not source_parameters["weight_scale"]
            assert layer.weight_scale.numel() == layer.output_size_per_partition

        monkeypatch.setattr(
            Fp8PtpcOnlineLinearMethod,
            "process_weights_after_loading",
            assert_source_weights_released,
        )

    if model_name == PARTIALLY_PREQUANTIZED_MODEL_NAME:
        model, vllm_config = load_model_without_vllm_runner(
            model_name,
            dtype=runner_kwargs.get("dtype", "bfloat16"),
            model_config_kwargs={
                "quantization_config": resolve_quantization_config(
                    None, online_quant_args
                )
            },
            vllm_config_kwargs=vllm_config_kwargs,
            model_loader_cls=DummyModelLoader,
        )
        assert isinstance(
            model.model.layers[1].self_attn.o_proj.quant_method,
            expected_linear_cls,
        )
        assert isinstance(
            model.model.layers[0].mlp.experts._quant_method,
            expected_moe_cls,
        )
        assert isinstance(
            model.model.layers[0].self_attn.o_proj.quant_method,
            CompressedTensorsLinearMethod,
        )
    else:
        model, vllm_config = load_model_without_vllm_runner(
            model_name,
            dtype=runner_kwargs.get("dtype", "bfloat16"),
            quantization=quant_scheme,
            model_config_kwargs={
                "quantization_config": resolve_quantization_config(
                    quant_scheme, online_quant_args
                ),
                "hf_overrides": {
                    "num_hidden_layers": 3,
                    "vocab_size": 256,
                    "hidden_size": 256,
                    "intermediate_size": 512,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 4,
                    "max_position_embeddings": 64,
                    "num_local_experts": 4,
                    "num_experts_per_tok": 2,
                },
            },
            vllm_config_kwargs=vllm_config_kwargs,
            model_loader_cls=DummyModelLoader,
        )

    monkeypatch.setattr(Attention, "forward", lambda _, q, k, v: q.contiguous())

    if model_name == PARTIALLY_PREQUANTIZED_MODEL_NAME:
        o_proj = model.model.layers[1].self_attn.o_proj
        moe = model.model.layers[0].mlp.experts
    elif model_name == "vllm/Qwen3-0.6B-MXFP8":
        o_proj = model.model.layers[0].self_attn.o_proj
        moe = None
    elif model_name in (NVFP4_MOE_MODEL_NAME, MODELOPT_NVFP4_MOE_MODEL_NAME):
        o_proj = model.model.layers[0].self_attn.o_proj
        moe = model.model.layers[0].mlp.experts
    else:
        o_proj = model.model.layers[0].self_attn.o_proj
        moe = model.model.layers[0].block_sparse_moe.experts

    assert isinstance(o_proj.quant_method, expected_linear_cls)

    if moe is not None:
        assert isinstance(moe._quant_method, expected_moe_cls)

    moe_args = (
        online_quant_args.get("moe") if isinstance(online_quant_args, dict) else None
    )
    moe_spec = moe_args if isinstance(moe_args, dict) else target_specs.get("*experts*")
    if isinstance(moe_spec, dict) and "activation" in moe_spec:
        activation = moe_spec["activation"]
        assert moe._quant_method.activation_quant_key == (
            None if activation is None else QUANT_KEY_NAMES[activation]
        )
    if expected_moe_cls is Mxfp8OnlineMoEMethod and on_gfx942() and use_rocm_aiter:
        assert moe._quant_method.fp8_backend == Fp8MoeBackend.AITER_TRITON_MXFP8_MXFP8

    if model_name == PARTIALLY_PREQUANTIZED_MODEL_NAME and isinstance(
        o_proj.quant_method.kernel, (MarlinMxfp8LinearKernel, HummingMxfp8LinearKernel)
    ):
        assert o_proj.weight.dtype == torch.int32
    elif model_name == PARTIALLY_PREQUANTIZED_MODEL_NAME and isinstance(
        o_proj.quant_method.kernel, EmulationMxfp8LinearKernel
    ):
        assert o_proj.weight.dtype == torch.bfloat16
    elif model_name == PARTIALLY_PREQUANTIZED_MODEL_NAME:
        assert o_proj.weight.dtype == MXFP8_VALUE_DTYPE
    elif expected_linear_cls is UnquantizedLinearMethod:
        assert o_proj.weight.dtype == torch.bfloat16
    elif (
        model_name
        in (
            NVFP4_MOE_MODEL_NAME,
            MODELOPT_NVFP4_MOE_MODEL_NAME,
        )
        or quant_scheme == "mxfp4"
    ):
        if (
            model_name in (NVFP4_MOE_MODEL_NAME, MODELOPT_NVFP4_MOE_MODEL_NAME)
            and current_platform.is_cuda()
            and not current_platform.has_device_capability(100)
        ):
            # NVFP4 linear falls back to Marlin, which repacks weights to int32.
            assert o_proj.weight.dtype == torch.int32
        else:
            assert o_proj.weight.dtype == torch.uint8
    elif current_platform.is_cuda() or current_platform.is_xpu():
        if current_platform.supports_fp8() and not force_marlin:
            assert o_proj.weight.dtype == torch.float8_e4m3fn
            assert not isinstance(o_proj.quant_method.fp8_linear, MarlinFp8LinearKernel)
        else:
            assert o_proj.weight.dtype == torch.int32
            assert isinstance(o_proj.quant_method.fp8_linear, MarlinFp8LinearKernel)
    elif current_platform.is_rocm():
        assert o_proj.weight.dtype == current_platform.fp8_dtype()
    else:
        pytest.skip("Only runs on CUDA and ROCm.")

    if quant_scheme == "fp8_per_channel":
        assert o_proj.weight_scale.ndim == 2
        assert o_proj.weight_scale.shape[-1] == 1
        assert o_proj.input_scale is None

    if isinstance(online_quant_args, dict) and "ignore" in online_quant_args:
        for layer_idx in range(len(model.model.layers)):
            o_proj = model.model.layers[layer_idx].self_attn.o_proj
            if layer_idx == 1:
                assert isinstance(o_proj.quant_method, UnquantizedLinearMethod)
            else:
                assert isinstance(o_proj.quant_method, expected_linear_cls)

        for layer in model.model.layers:
            assert isinstance(
                layer.self_attn.qkv_proj.quant_method, UnquantizedLinearMethod
            )

    if kv_cache_dtype == "fp8":
        attn = model.model.layers[0].self_attn.attn
        assert attn._k_scale == 1.0
        assert attn._v_scale == 1.0

    if (
        model_name == GRANITE_MODEL_NAME
        and isinstance(online_quant_args, dict)
        and "targets" in online_quant_args
    ):
        for layer in model.model.layers:
            assert isinstance(
                layer.self_attn.qkv_proj.quant_method, UnquantizedLinearMethod
            )

    input_ids = torch.tensor([1, 2, 3, 4], device=DEVICE)
    positions = torch.arange(input_ids.numel(), device=DEVICE)
    with set_forward_context(None, vllm_config, num_tokens=input_ids.numel()):
        hidden_states = model(input_ids, positions, None)
        logits = model.compute_logits(hidden_states)
    assert torch.isfinite(logits).all()


@pytest.mark.skipif(
    not is_quant_method_supported("fp8"),
    reason="FP8 is not supported on this GPU type.",
)
@pytest.mark.parametrize(
    "model_name", [GRANITE_MODEL_NAME, PARTIALLY_PREQUANTIZED_MODEL_NAME]
)
def test_online_quantization_loads_real_weights(
    model_name, vllm_runner, monkeypatch
) -> None:
    """Verify online quantization loads real checkpoints end to end."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    original_load_weights = GraniteMoeModel.load_weights

    def load_weights(self, weights):
        weights = (
            (name, weight)
            for name, weight in weights
            if not name.startswith("layers.") or int(name.split(".")[1]) < 3
        )
        return original_load_weights(self, weights)

    monkeypatch.setattr(GraniteMoeModel, "load_weights", load_weights)

    if model_name == GRANITE_MODEL_NAME:
        runner_kwargs = {
            "quantization": "fp8_per_tensor",
            "dtype": "bfloat16",
            "enforce_eager": True,
            "hf_overrides": {"num_hidden_layers": 3},
            "max_model_len": 16,
            "max_num_seqs": 1,
        }
    else:
        runner_kwargs = {
            "quantization_config": {
                "targets": {"model.layers.1.self_attn.o_proj": "mxfp8"}
            },
            "enforce_eager": True,
        }

    with vllm_runner(model_name, **runner_kwargs) as llm:
        if model_name == GRANITE_MODEL_NAME:

            def check_model(model):
                layer = model.model.layers[0]
                assert isinstance(
                    layer.self_attn.o_proj.quant_method,
                    Fp8PerTensorOnlineLinearMethod,
                )
                assert isinstance(
                    layer.block_sparse_moe.experts._quant_method,
                    Fp8PerTensorOnlineMoEMethod,
                )

        else:

            def check_model(model):
                assert isinstance(
                    model.model.layers[1].self_attn.o_proj.quant_method,
                    Mxfp8OnlineLinearMethod,
                )
                assert isinstance(
                    model.model.layers[0].self_attn.o_proj.quant_method,
                    CompressedTensorsLinearMethod,
                )
                assert isinstance(
                    model.model.layers[0].mlp.experts._quant_method,
                    CompressedTensorsMoEMethod,
                )

        llm.apply_model(check_model)
        outputs = llm.generate_greedy(["Hello my name is"], max_tokens=1)
        assert outputs


@pytest.mark.skipif(
    not is_quant_method_supported("fp8"),
    reason="FP8 is not supported on this GPU type.",
)
@pytest.mark.parametrize(
    "targets,prefix,expected_method_cls,unmatched_prefix,expected_metadata",
    [
        (
            {r"re:.*self_attn\.o_proj": "fp8_per_block"},
            "model.layers.0.self_attn.o_proj",
            Fp8PerBlockOnlineLinearMethod,
            "model.layers.0.self_attn.qkv_proj",
            ("targets", "fp8_per_block", r"re:.*self_attn\.o_proj"),
        ),
        (
            {r"re:.*qkv_proj.*": "fp8_per_tensor"},
            "model.layers.0.self_attn.qkv_proj",
            Fp8PerTensorOnlineLinearMethod,
            "model.layers.0.self_attn.o_proj",
            ("targets", "fp8_per_tensor", r"re:.*qkv_proj.*"),
        ),
        (
            {r"re:.*[qkv]_proj": "fp8_per_tensor"},
            "model.layers.0.self_attn.qkv_proj",
            Fp8PerTensorOnlineLinearMethod,
            "model.layers.0.self_attn.o_proj",
            ("targets", "fp8_per_tensor", r"re:.*[qkv]_proj"),
        ),
    ],
    ids=["linear_regex", "direct_fused_regex", "legacy_fused_regex"],
)
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_online_quantization_targets(
    default_vllm_config,
    targets: dict[str, str],
    prefix: str,
    expected_method_cls,
    unmatched_prefix: str,
    expected_metadata: tuple[str, str, str],
) -> None:
    """Target patterns select the real online linear methods."""
    default_vllm_config.model_config = ModelConfig()
    config = OnlineQuantizationConfig(QuantizationConfigArgs(targets=targets))
    config.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    layer = ColumnParallelLinear(
        input_size=1,
        output_size=1,
        bias=False,
        disable_tp=True,
    )

    method = config.get_quant_method(layer, prefix)
    assert isinstance(method, expected_method_cls)
    assert config.quantized_layers == {prefix: expected_metadata}

    unmatched_method = config.get_quant_method(layer, unmatched_prefix)
    assert isinstance(unmatched_method, UnquantizedLinearMethod)
    assert config.quantized_layers == {prefix: expected_metadata}


@pytest.mark.skipif(
    not is_quant_method_supported("fp8"),
    reason="FP8 is not supported on this GPU type.",
)
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_online_quantization_records_global_config(
    default_vllm_config,
) -> None:
    default_vllm_config.model_config = ModelConfig()
    config = OnlineQuantizationConfig(quant_config_args(linear="fp8_per_block"))
    prefix = "model.layers.0.self_attn.o_proj"
    layer = ColumnParallelLinear(
        input_size=1,
        output_size=1,
        bias=False,
        disable_tp=True,
    )

    method = config.get_quant_method(layer, prefix)

    assert isinstance(method, Fp8PerBlockOnlineLinearMethod)
    assert config.quantized_layers == {
        prefix: ("linear", str(config.args.linear), None)
    }


def test_online_quantization_targets_ignore_collision() -> None:
    """A targets/ignore collision is reported when the layer is dispatched."""
    config = OnlineQuantizationConfig(
        QuantizationConfigArgs(
            targets={"model.layers.0.self_attn.o_proj": "fp8_per_tensor"},
            ignore=["model.layers.0.self_attn.o_proj"],
        )
    )
    with pytest.raises(ValueError, match="matches both quantization_config.ignore"):
        config.resolve_quant_method_cls(LinearBase, "model.layers.0.self_attn.o_proj")


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (
            QuantizationConfigArgs(
                targets={
                    "lm_head": QuantSpec(
                        weight="fp8_per_channel_static", activation=None
                    )
                }
            ),
            "weight_only",
        ),
        (QuantizationConfigArgs(targets={"lm_head": "fp8_per_channel"}), "w8a8"),
        (QuantizationConfigArgs(lm_head="fp8_per_channel"), "w8a8"),
        (
            QuantizationConfigArgs(
                lm_head={"weight": "fp8_per_channel_static", "activation": None}
            ),
            "weight_only",
        ),
        (QuantizationConfigArgs(lm_head="fp8_per_tensor"), "unsupported"),
        (
            QuantizationConfigArgs(lm_head="fp8_per_channel", ignore=["lm_head"]),
            None,
        ),
        (QuantizationConfigArgs(targets={"lm_head": "fp8_per_tensor"}), "unsupported"),
        (
            QuantizationConfigArgs(targets={"lm_head": "fp8_per_block"}),
            "unsupported",
        ),
        (quant_config_args(linear="fp8_per_channel"), None),
        (QuantizationConfigArgs(targets={"re:.*": "fp8_per_tensor"}), None),
        (
            QuantizationConfigArgs(
                targets={"re:.*": "fp8_per_channel"}, ignore=["lm_head"]
            ),
            None,
        ),
    ],
    ids=[
        "targets_weight_only_spec",
        "targets_per_channel",
        "lm_head_per_channel",
        "lm_head_weight_only_spec",
        "lm_head_per_tensor",
        "lm_head_ignored",
        "targets_per_tensor",
        "targets_per_block",
        "linear_spec",
        "broad_target",
        "broad_target_ignored_head",
    ],
)
def test_online_quantization_lm_head_needs_explicit_selection(
    args: QuantizationConfigArgs, expected: str | None
) -> None:
    """The lm_head is quantized online only by `lm_head` or a target naming it;
    the scheme is the one the linear layers use for that name."""
    config = OnlineQuantizationConfig(args)
    if expected == "unsupported":
        # Only per-channel FP8 is validated on the padded, sharded vocab.
        with pytest.raises(NotImplementedError, match="does not support the lm_head"):
            config.resolve_quant_method_cls(ParallelLMHead, "lm_head")
        return
    resolved = config.resolve_quant_method_cls(ParallelLMHead, "lm_head")
    if expected is None:
        assert resolved is None
        return
    assert resolved is not None
    assert resolved[-1] is Fp8PtpcOnlineLinearMethod
    expected_activation = None if expected == "weight_only" else kFp8DynamicTokenSym
    assert resolved[3].activation == expected_activation


class _TestLMHead(ParallelLMHead):
    def __init__(self):
        torch.nn.Module.__init__(self)


def test_online_resolve_quant_method_lm_head(default_vllm_config) -> None:
    """An online target on an unquantized lm_head selects weight-only PTPC."""
    from vllm.model_executor.layers.quantization import resolve_quant_method

    default_vllm_config.model_config = SimpleNamespace(dtype=torch.bfloat16)
    quant_config = SimpleNamespace(
        online_quantization_config=OnlineQuantizationConfig(
            QuantizationConfigArgs(
                targets={
                    "lm_head": QuantSpec(
                        weight="fp8_per_channel_static", activation=None
                    )
                }
            )
        ),
        packed_modules_mapping={},
        get_quant_method=lambda *_: UnquantizedEmbeddingMethod(),
    )
    method = resolve_quant_method(quant_config, _TestLMHead(), "lm_head")
    assert isinstance(method, Fp8PtpcOnlineLinearMethod)
    assert method.activation_quant_key is None
    # The seq-cls adapters index `lm_head.weight` by token id.
    default_vllm_config.model_config.convert_type = "classify"
    with pytest.raises(NotImplementedError, match="sequence classification"):
        resolve_quant_method(quant_config, _TestLMHead(), "lm_head")


def test_online_ptpc_activation_override(default_vllm_config) -> None:
    """PTPC accepts `activation: null` (weight-only) and nothing but per-token."""
    default_vllm_config.model_config = SimpleNamespace(dtype=torch.bfloat16)
    assert Fp8PtpcOnlineLinearMethod().activation_quant_key == kFp8DynamicTokenSym
    assert Fp8PtpcOnlineLinearMethod(None).activation_quant_key is None
    for activation in (None, kFp8DynamicTokenSym):
        args = QuantizationConfigArgs(
            linear=QuantSpec(weight=kFp8StaticChannelSym, activation=activation)
        )
        resolved = OnlineQuantizationConfig(args).resolve_quant_method_cls(
            _TestLinear, "linear"
        )
        assert resolved is not None and resolved[3].activation == activation
    args = QuantizationConfigArgs(
        linear=QuantSpec(weight=kFp8StaticChannelSym, activation=kFp8DynamicTensorSym)
    )
    with pytest.raises(NotImplementedError, match="activation override"):
        OnlineQuantizationConfig(args).resolve_quant_method_cls(_TestLinear, "linear")


def test_online_quantization_targets_reject_unsupported_layer() -> None:
    """A targets match on a non-linear, non-MoE layer is rejected."""
    config = OnlineQuantizationConfig(
        QuantizationConfigArgs(targets={"lm_head": "fp8_per_tensor"})
    )
    lm_head = VocabParallelEmbedding(
        num_embeddings=1,
        embedding_dim=1,
        disable_tp=True,
    )

    with pytest.raises(
        ValueError,
        match=(
            "Layer lm_head was matched by quantization_config.targets "
            r"\(lm_head\), but online quantization is not supported for "
            "VocabParallelEmbedding."
        ),
    ):
        config.get_quant_method(lm_head, "lm_head")


@pytest.mark.parametrize(
    ("target_quantization", "expected_target_summary"),
    [
        ("mxfp4", "mxfp4"),
        (
            {"weight": "mxfp4", "activation": "mxfp8"},
            '{"weight":"mxfp4","activation":"mxfp8"}',
        ),
    ],
)
def test_log_online_quantization(
    default_vllm_config,
    monkeypatch,
    target_quantization,
    expected_target_summary,
) -> None:
    config = OnlineQuantizationConfig(
        quant_config_args(targets={"*experts*": target_quantization})
    )
    config.quantized_layers = {
        "model.layers.0.mlp.down_proj": ("linear", "fp8_per_tensor", None),
        "model.layers.1.mlp.down_proj": ("linear", "fp8_per_tensor", None),
        "model.layers.0.block_sparse_moe.experts": (
            "targets",
            expected_target_summary,
            "*experts*",
        ),
    }
    default_vllm_config.quant_config = config

    logged_messages: list[str] = []

    def record_info(message: str, *args: object) -> None:
        logged_messages.append(message % args)

    monkeypatch.setattr(
        "vllm.model_executor.model_loader.base_loader.logger.info", record_info
    )
    log_online_quantization(default_vllm_config)

    assert logged_messages == [
        (
            "Quantizing 3 layers of types: block_sparse_moe.experts: 1 (from "
            f"targets: *experts*, {expected_target_summary}); mlp.down_proj: 2 "
            "(from linear: fp8_per_tensor)"
        )
    ]


@pytest.mark.parametrize(
    ("moe_backend", "expected_backend"),
    [
        pytest.param(
            "flashinfer_trtllm",
            "flashinfer_trtllm",
            id="flashinfer_trtllm",
            marks=pytest.mark.skipif(
                not (
                    current_platform.is_cuda()
                    and current_platform.is_device_capability_family(100)
                    and has_flashinfer_trtllm_fused_moe()
                ),
                reason="Requires Blackwell (SM100) and FlashInfer TRTLLM MoE.",
            ),
        ),
        pytest.param(
            "auto",
            "emulation",
            id="emulation",
            marks=pytest.mark.skipif(
                not current_platform.is_rocm(), reason="ROCm emulation test."
            ),
        ),
    ],
)
def test_online_nvfp4_per_token_moe(
    vllm_runner, monkeypatch, moe_backend: str, expected_backend: str
) -> None:
    """`nvfp4_per_token_moe` leaves dense layers unquantized."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    with vllm_runner(
        "ibm-granite/granite-3.0-1b-a400m-base",
        quantization="nvfp4_per_token_moe",
        kernel_config=KernelConfig(moe_backend=moe_backend),
        enforce_eager=True,
    ) as llm:

        def check_model(model):
            layer = model.model.layers[0]
            experts = layer.block_sparse_moe.experts.routed_experts
            method = experts.quant_method
            assert isinstance(method, Nvfp4OnlineMoEMethod)
            assert method.nvfp4_backend.value.lower() == expected_backend
            assert method.per_token_activation
            if expected_backend == "emulation":
                assert experts.w13_weight.dtype == torch.uint8
                assert experts.w2_weight.dtype == torch.uint8
            assert isinstance(
                layer.self_attn.o_proj.quant_method, UnquantizedLinearMethod
            )

        llm.apply_model(check_model)
        outputs = llm.generate_greedy(["Hello my name is"], max_tokens=4)
        assert outputs[0][0]


def _check_loaded_ep_experts(model: torch.nn.Module) -> None:
    experts = next(
        layer for layer in model.modules() if isinstance(layer, RoutedExperts)
    )
    assert experts.expert_map is not None
    num_local = (experts.expert_map >= 0).sum().item()
    assert 0 < num_local < experts.expert_map.numel()
    assert experts.w2_weight.shape[0] == num_local
    assert getattr(experts, "w2_input_scale", None) is None


@multi_gpu_test(num_gpus=4)
def test_modelopt_nvfp4_mxfp4_ep_loads_local_experts(vllm_runner, monkeypatch) -> None:
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    with vllm_runner(
        MODELOPT_NVFP4_MOE_MODEL_NAME,
        quantization="mxfp4",
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        enforce_eager=True,
        max_model_len=256,
    ) as llm:
        llm.apply_model(_check_loaded_ep_experts)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="LUT-B MoE needs a CUDA-like GPU."
)
def test_online_lut_b_moe(vllm_runner, monkeypatch) -> None:
    """LUT-B quantizes only the routed experts; Rubin runs it natively."""
    from vllm.model_executor.layers.quantization.online.lut_b import (
        LutBOnlineMoEMethod,
    )

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    with vllm_runner(
        "ibm-granite/granite-3.0-1b-a400m-base",
        quantization="lut_b_moe",
        enforce_eager=True,
    ) as llm:

        def check_model(model):
            layer = model.model.layers[0]
            method = layer.block_sparse_moe.experts._quant_method
            assert isinstance(method, LutBOnlineMoEMethod)
            assert isinstance(
                layer.self_attn.o_proj.quant_method, UnquantizedLinearMethod
            )

        llm.apply_model(check_model)
        outputs = llm.generate_greedy(["Hello my name is"], max_tokens=4)
        print(outputs[0][1])


def _patch_max_reduce(monkeypatch, full_amax) -> None:
    """Stand in for the TP/EP MAX all-reduce, returning the unsharded amax."""
    expected = cast(ProcessGroup, object())
    stub = SimpleNamespace(device_group=expected)
    monkeypatch.setattr(quant_utils, "get_tp_group", lambda: stub)
    monkeypatch.setattr(quant_utils, "get_ep_group", lambda: stub)

    def fake_all_reduce(tensor, op, group):
        assert op == torch.distributed.ReduceOp.MAX
        assert group is expected
        tensor.copy_(full_amax)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)


def test_is_tp_sharded_false_when_scale_is_already_global() -> None:
    """Replicated and column-parallel-with-channel-scales need no collective."""
    replicated = SimpleNamespace(
        tp_size=4,
        input_size=64,
        output_size=32,
        input_size_per_partition=64,
        output_size_per_partition=32,
    )
    assert not _is_tp_sharded(replicated)

    column = SimpleNamespace(
        tp_size=4,
        input_size=64,
        output_size=32,
        input_size_per_partition=64,
        output_size_per_partition=8,
    )
    assert not _is_tp_sharded(column, reduces_output_dim=False)
    assert _is_tp_sharded(column)


def _quantize_linear(weight, scheme, is_sharded):
    if scheme == "per_tensor":
        amax = weight_amax(weight).reshape(1)
        scale = _fp8_scale(amax_for_tp_weight_quant(amax, is_sharded))
        return ops.scaled_fp8_quant(weight, scale=scale)[0], scale
    amax = weight_amax(weight, dim=-1, keepdim=True)
    scale = _fp8_channel_scale(amax_for_tp_weight_quant(amax, is_sharded))
    return _fp8_quant_per_channel(weight, scale), scale


@pytest.mark.skipif(
    not is_quant_method_supported("fp8"),
    reason="FP8 is not supported on this GPU type.",
)
@pytest.mark.parametrize("scheme", ["per_tensor", "per_channel"])
@pytest.mark.parametrize("shard_dim", [0, 1])
def test_online_linear_tp_weight_quant_matches_unsharded(
    monkeypatch, scheme: str, shard_dim: int
) -> None:
    """TP shards pack the same FP8 values and scales as the unsharded weight."""
    torch.manual_seed(0)
    weight = torch.randn(32, 64, device=DEVICE, dtype=torch.bfloat16)
    weight[-1, -1] = 64.0

    full_weight, full_scale = _quantize_linear(weight, scheme, False)

    # Per-channel scales reduce only the input dim, so a column (dim 0) shard
    # already matches without a collective.
    is_sharded = scheme == "per_tensor" or shard_dim == 1
    if is_sharded:
        full_amax = (
            weight_amax(weight).reshape(1)
            if scheme == "per_tensor"
            else weight_amax(weight, dim=-1, keepdim=True)
        )
        _patch_max_reduce(monkeypatch, full_amax)

    shard_size = weight.shape[shard_dim] // 2
    shard = weight.narrow(shard_dim, 0, shard_size).contiguous()
    tp_weight, tp_scale = _quantize_linear(shard, scheme, is_sharded)

    assert torch.equal(tp_weight, full_weight.narrow(shard_dim, 0, shard_size))
    if scheme == "per_channel" and shard_dim == 0:
        assert torch.equal(tp_scale, full_scale.narrow(0, 0, shard_size))
    else:
        assert torch.equal(tp_scale, full_scale)


@pytest.mark.parametrize("shard_dim", [0, 1])
def test_online_nvfp4_weight_only_tp_quant_matches_unsharded(
    monkeypatch, shard_dim: int
) -> None:
    """A TP shard without the max packs like the same slice of the full weight."""
    torch.manual_seed(0)
    weight = torch.randn(32, 64, device=DEVICE, dtype=torch.bfloat16)
    weight[-1, -1] = 64.0
    full_amax = weight_amax(weight).reshape(1)
    full_weight, full_scales, full_global = _quantize_nvfp4(weight, full_amax)

    _patch_max_reduce(monkeypatch, full_amax)
    shard_size = weight.shape[shard_dim] // 2
    shard = weight.narrow(shard_dim, 0, shard_size).contiguous()
    amax = amax_for_tp_weight_quant(weight_amax(shard).reshape(1), True)
    tp_weight, tp_scales, tp_global = _quantize_nvfp4(shard, amax)

    # Along the input dim, a byte packs 2 values and a scale covers 16.
    packed_size, scale_size = (
        (shard_size, shard_size)
        if shard_dim == 0
        else (shard_size // 2, shard_size // 16)
    )
    assert torch.equal(tp_global, full_global)
    assert torch.equal(tp_weight, full_weight.narrow(shard_dim, 0, packed_size))
    assert torch.equal(
        tp_scales.view(torch.uint8),
        full_scales.view(torch.uint8).narrow(shard_dim, 0, scale_size),
    )


@pytest.mark.skipif(not cutlass_fp4_supported(), reason="No native NVFP4 quant kernel.")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_online_nvfp4_native_quant_matches_reference(monkeypatch, dtype) -> None:
    """The native packer and the PyTorch fallback dequantize to equally close
    values: they may only differ on ties between two E2M1 values."""
    torch.manual_seed(0)
    weight = torch.randn(256, 512, device=DEVICE, dtype=dtype) * 0.02
    weight[::7] = 0
    weight.view(256, 32, 16)[:, ::5] = 0
    amax = weight_amax(weight)
    native = _quantize_nvfp4(weight, amax)
    monkeypatch.setattr(online_nvfp4, "cutlass_fp4_supported", lambda: False)
    reference = _quantize_nvfp4(weight, amax)

    assert torch.equal(native[2], reference[2])
    assert torch.equal(native[1].view(torch.uint8), reference[1].view(torch.uint8))
    dequant_native, dequant_ref = (
        dequantize_to_dtype(q, s, g, torch.float32, swizzle=False)
        for q, s, g in (native, reference)
    )
    differ = dequant_native != dequant_ref
    w = weight.float()
    torch.testing.assert_close(
        (dequant_native - w).abs()[differ], (dequant_ref - w).abs()[differ]
    )
    assert torch.all(dequant_native[weight == 0] == 0)


@pytest.mark.skipif(
    not is_quant_method_supported("fp8"),
    reason="FP8 is not supported on this GPU type.",
)
def test_modelopt_mxfp8_requantized_ptpc_tp_shards_match_unsharded() -> None:
    """MXFP8 source shards convert to slices of the unsharded PTPC weight."""
    torch.manual_seed(0)
    serialized_weight = torch.randn(16, 64, device=DEVICE, dtype=torch.bfloat16).to(
        MXFP8_VALUE_DTYPE
    )
    serialized_scale = torch.randint(
        124,
        131,
        (16, 2),
        device=DEVICE,
        dtype=MXFP8_SCALE_DTYPE,
    )

    source = ModelOptLinearMethod.__new__(ModelOptLinearMethod)
    source.wkey = SimpleNamespace(key=kMxfp8Static)

    def dequantize(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        layer = SimpleNamespace(weight=weight, weight_scale=scale)
        return source.dequantize_weight(layer)

    full_weight = dequantize(serialized_weight, serialized_scale)
    full_scale = _fp8_channel_scale(weight_amax(full_weight, dim=-1, keepdim=True))
    full_qweight = _fp8_quant_per_channel(full_weight, full_scale)

    # Mimic the two K-dimension shards of a row-parallel layer. PTPC's global
    # per-output-channel scale is the same on both ranks after its MAX reduce.
    for rank in range(2):
        start = rank * 32
        shard_weight = serialized_weight[:, start : start + 32].contiguous()
        shard_scale = serialized_scale[:, rank : rank + 1].contiguous()
        weight = dequantize(shard_weight, shard_scale)
        qweight = _fp8_quant_per_channel(weight, full_scale)

        assert torch.equal(weight, full_weight[:, start : start + 32])
        assert torch.equal(qweight, full_qweight[:, start : start + 32])


def _quantize_moe(weight, scheme, moe_tp_size):
    if scheme == "nvfp4":
        return _quantize_moe_weight_to_nvfp4(weight, moe_tp_size)
    if scheme == "per_tensor":
        amax = weight_amax(weight.flatten(1), dim=-1)
        scale = _fp8_scale(amax_for_moe_weight_quant(amax, moe_tp_size))
        quant = lambda w, s: ops.scaled_fp8_quant(w, scale=s)[0]  # noqa: E731
    else:
        amax = weight_amax(weight, dim=-1, keepdim=True)
        scale = _fp8_channel_scale(amax_for_moe_weight_quant(amax, moe_tp_size))
        quant = _fp8_quant_per_channel
    qweight = torch.stack([quant(w, s) for w, s in zip(weight, scale)])
    return qweight, scale


@pytest.mark.skipif(
    not is_quant_method_supported("fp8"),
    reason="FP8 is not supported on this GPU type.",
)
@pytest.mark.parametrize("source_format", ["compressed_tensors", "modelopt", "quark"])
def test_nvfp4_moe_dequantization_and_fp8_requantization_numerics(
    source_format: str,
    monkeypatch,
) -> None:
    """NVFP4 checkpoint weights survive dequantization and FP8 requantization."""
    torch.manual_seed(11)
    num_experts = 2
    hidden_size = intermediate_size = 32
    device = current_platform.device_type

    w1 = (
        torch.randn(
            num_experts,
            intermediate_size,
            hidden_size,
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.35
        + 0.2
    )
    w3 = torch.randn_like(w1) * 1.7 - 0.15
    w2 = (
        torch.randn(
            num_experts,
            hidden_size,
            intermediate_size,
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.8
        + 0.05
    )

    # The reference quantizer takes encode scales; the checkpoint helper converts
    # them to each source format's stored convention. Distinct values for every
    # expert and w13 shard catch reciprocal, ordering, and chunking bugs.
    w1_global_scale = torch.tensor([96.0, 160.0], device=device)
    w3_global_scale = torch.tensor([40.0, 72.0], device=device)
    w2_global_scale = torch.tensor([128.0, 56.0], device=device)

    checkpoint_tensors, w13_reference, w2_reference = _nvfp4_moe_checkpoint_tensors(
        source_format,
        w1,
        w3,
        w2,
        w1_global_scale,
        w3_global_scale,
        w2_global_scale,
    )
    moe = SimpleNamespace(is_act_and_mul=True, has_bias=False)
    source = _make_nvfp4_moe_source(source_format, moe, monkeypatch)
    source_layer = SimpleNamespace(
        **checkpoint_tensors,
        params_dtype=torch.bfloat16,
    )
    ((_, w13_dequantized, w2_dequantized),) = source.dequantize_weight(source_layer)

    w13 = torch.cat((w1, w3), dim=1)
    torch.testing.assert_close(w13_dequantized, w13_reference, rtol=0, atol=0)
    torch.testing.assert_close(w2_dequantized, w2_reference, rtol=0, atol=0)

    w13_fp8, w13_fp8_scale = _quantize_moe(w13_dequantized, "per_tensor", 1)
    w2_fp8, w2_fp8_scale = _quantize_moe(w2_dequantized, "per_tensor", 1)
    w13_requantized = w13_fp8.float() * w13_fp8_scale[:, None, None]
    w2_requantized = w2_fp8.float() * w2_fp8_scale[:, None, None]

    inputs = (
        torch.randn(num_experts, 8, hidden_size, device=device, dtype=torch.bfloat16)
        * 0.4
    )

    def expert_output(
        w13_weight: torch.Tensor, w2_weight: torch.Tensor
    ) -> torch.Tensor:
        gate_up = torch.einsum("eth,eih->eti", inputs.float(), w13_weight.float())
        gate, up = gate_up.chunk(2, dim=-1)
        hidden = torch.nn.functional.silu(gate) * up
        return torch.einsum("eti,ehi->eth", hidden, w2_weight.float())

    reference_output = expert_output(w13, w2)
    requantized_output = expert_output(w13_requantized, w2_requantized)
    relative_error = torch.linalg.vector_norm(
        requantized_output - reference_output
    ) / torch.linalg.vector_norm(reference_output)

    # This includes NVFP4 error in both expert matrices plus a second FP8
    # quantization. A 20% relative L2 bound allows for that compounded error
    # while still rejecting scale inversion or w1/w3 layout errors by orders
    # of magnitude.
    assert relative_error < 0.2


def _fp8_moe_source_method(
    source: str,
    block_size: list[int] | None,
    channel: bool = False,
    static: bool = False,
):
    """A checkpoint FP8 MoE method with only the state `dequantize_weight` reads."""
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import (  # noqa: E501
        CompressedTensorsW8A8Fp8MoEMethod,
    )
    from vllm.model_executor.layers.quantization.quark.quark_moe import (
        QuarkW8A8Fp8MoEMethod,
    )

    cls = {
        "fp8": Fp8MoEMethod,
        "compressed_tensors": CompressedTensorsW8A8Fp8MoEMethod,
        "quark": QuarkW8A8Fp8MoEMethod,
    }[source]
    method: Any = object.__new__(cls)
    method.moe = SimpleNamespace(w13_num_shards=2)
    method.block_quant = block_size is not None
    method.weight_block_size = block_size
    if block_size:
        method.weight_quant_key = quant_utils.QuantKey(
            quant_utils.FP8_DTYPE,
            quant_utils.ScaleDesc(
                torch.float32, True, quant_utils.GroupShape(*block_size)
            ),
        )
    else:
        method.weight_quant_key = (
            kFp8StaticChannelSym if channel else kFp8StaticTensorSym
        )
    # Only `Fp8MoEMethod` names block scales `weight_scale_inv`.
    method.scale_name = (
        "weight_scale_inv" if source == "fp8" and block_size else "weight_scale"
    )
    method.weight_scale_name = method.scale_name
    method.scale_block_size = block_size
    method.static_input_scales = static
    method.quant_config = SimpleNamespace(
        activation_scheme="static" if static else "dynamic"
    )
    return method


@pytest.mark.parametrize(
    "source,scheme",
    [
        (source, scheme)
        for source in ("fp8", "compressed_tensors", "quark")
        for scheme in (
            "block_partial",
            "block_small",
            "per_tensor",
            "per_channel",
            "static_activation",
        )
        # `Fp8MoEMethod` only supports per-tensor and block scales.
        if not (source == "fp8" and scheme == "per_channel")
    ],
)
@pytest.mark.parametrize("chunk_experts", [1, 100])
@pytest.mark.skip_global_cleanup
def test_fp8_moe_dequantize_weight_numerics(
    source, scheme, chunk_experts, monkeypatch
) -> None:
    """The `dequantize_weight` of FP8 checkpoint MoE methods (the source of
    FP8 -> MXFP4/... online requantization) matches a reference for block,
    per-tensor and per-channel scales, whatever the chunking."""
    import vllm.model_executor.layers.quantization.utils.fp8_utils as fp8_utils

    # Partial trailing blocks: each w13 shard has its own block grid.
    block_size, inter, hidden = {
        "block_partial": ([128, 128], 192, 320),
        "block_small": ([64, 32], 96, 96),
    }.get(scheme, (None, 64, 96))
    num_experts = 4
    expert_bytes = (2 * inter * hidden + hidden * inter) * (4 + 4 + 2)
    monkeypatch.setattr(fp8_utils, "_DEQUANT_CHUNK_BYTES", chunk_experts * expert_bytes)
    method = _fp8_moe_source_method(
        source, block_size, scheme == "per_channel", scheme == "static_activation"
    )

    torch.manual_seed(5)
    w13 = torch.randn(num_experts, 2 * inter, hidden).to(torch.float8_e4m3fn)
    w2 = torch.randn(num_experts, hidden, inter).to(torch.float8_e4m3fn)
    if block_size:
        bn, bk = block_size
        n_w13 = -(-inter // bn)
        w13_scale = torch.rand(num_experts, 2 * n_w13, -(-hidden // bk)) + 0.5
        w2_scale = torch.rand(num_experts, -(-hidden // bn), -(-inter // bk)) + 0.5
        # Each w13 shard (w1, w3) has its own block grid.
        expected_w13 = torch.cat(
            [
                _naive_block_fp8_dequant(
                    w13[:, s * inter : (s + 1) * inter],
                    w13_scale[:, s * n_w13 : (s + 1) * n_w13],
                    block_size,
                )
                for s in range(2)
            ],
            dim=1,
        ).float()
        expected_w2 = _naive_block_fp8_dequant(w2, w2_scale, block_size).float()
    elif scheme == "per_channel":
        # compressed-tensors keeps a trailing singleton dim, Quark does not.
        tail = (1,) if source == "compressed_tensors" else ()
        w13_scale = torch.rand(num_experts, 2 * inter, *tail) + 0.5
        w2_scale = torch.rand(num_experts, hidden, *tail) + 0.5
        expected_w13 = w13.float() * w13_scale.reshape(num_experts, 2 * inter, 1)
        expected_w2 = w2.float() * w2_scale.reshape(num_experts, hidden, 1)
    else:
        w13_scale = torch.rand(num_experts, 2) + 0.5
        w2_scale = torch.rand(num_experts) + 0.5
        expected_w13 = (
            w13.float().reshape(num_experts, 2, inter, hidden)
            * w13_scale[:, :, None, None]
        ).reshape(num_experts, 2 * inter, hidden)
        expected_w2 = w2.float() * w2_scale[:, None, None]

    layer = SimpleNamespace(
        w13_weight=w13,
        w2_weight=w2,
        orig_dtype=torch.bfloat16,
        **{
            f"w13_{method.scale_name}": w13_scale,
            f"w2_{method.scale_name}": w2_scale,
        },
    )
    if scheme == "static_activation":
        # w1 and w3 share one input-scale slot, which the loader counts twice.
        with pytest.raises(NotImplementedError, match="static activation"):
            list(method.dequantize_weight(layer))
        return
    chunks = list(method.dequantize_weight(layer))

    assert len(chunks) == -(-num_experts // min(chunk_experts, num_experts))
    covered = [
        e for experts, _, _ in chunks for e in range(experts.start, experts.stop)
    ]
    assert covered == list(range(num_experts))
    actual_w13 = torch.cat([w13_chunk for _, w13_chunk, _ in chunks])
    actual_w2 = torch.cat([w2_chunk for _, _, w2_chunk in chunks])
    assert actual_w13.dtype == actual_w2.dtype == torch.bfloat16
    torch.testing.assert_close(
        actual_w13, expected_w13.to(torch.bfloat16), rtol=0, atol=0
    )
    torch.testing.assert_close(
        actual_w2, expected_w2.to(torch.bfloat16), rtol=0, atol=0
    )


@pytest.mark.parametrize("defer_processing", [False, True])
@pytest.mark.parametrize("requantization_source", [True, False])
@pytest.mark.skip_global_cleanup
def test_finalize_rejects_partially_loaded_requantization_source(
    requantization_source, defer_processing, monkeypatch
) -> None:
    """A missing serialized tensor would be materialized as zeros and silently
    requantized: only padded full-precision weights may be partially loaded."""
    from vllm.model_executor.model_loader.reload import layerwise

    processed = []
    monkeypatch.setattr(
        layerwise, "_layerwise_process", lambda layer, info: processed.append(layer)
    )
    layer = torch.nn.Linear(2, 2)
    layer.quant_method = SimpleNamespace(
        requantization_source=object() if requantization_source else None
    )
    info = get_layerwise_info(layer)
    info.load_numel_total = 10
    info.load_numel = 4
    info.defer_processing = defer_processing
    model = torch.nn.Sequential(layer)

    if requantization_source:
        with pytest.raises(ValueError, match="missing weights to requantize"):
            finalize_layerwise_processing(model, SimpleNamespace())
        assert not processed
    else:
        finalize_layerwise_processing(model, SimpleNamespace())
        assert processed == [layer]


def _naive_block_fp8_dequant(
    weight: torch.Tensor, scale_inv: torch.Tensor, block: list[int]
) -> torch.Tensor:
    """Reference `[E, N, K]` block-FP8 -> bf16, one block at a time."""
    bn, bk = block
    out = torch.empty(weight.shape, dtype=torch.float32, device=weight.device)
    for e in range(weight.shape[0]):
        for i in range(0, weight.shape[1], bn):
            for j in range(0, weight.shape[2], bk):
                out[e, i : i + bn, j : j + bk] = (
                    weight[e, i : i + bn, j : j + bk].float()
                    * scale_inv[e, i // bn, j // bk]
                )
    return out.to(torch.bfloat16)


def _enable_aiter_mxfp4_moe(monkeypatch) -> None:
    """Make the MoE oracle pick the AITER MXFP4 backends (as on gfx950)."""
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: True)
    rocm_aiter_ops.refresh_env_variables()


@pytest.mark.parametrize("moe_backend", ["aiter", "aiter_mxfp4_mxfp4"])
@pytest.mark.skip_global_cleanup
def test_block_fp8_source_layout_ignores_pinned_moe_backend(moe_backend) -> None:
    """A pinned --moe-backend (an FP8 one rejecting the refined block key, or the
    target's) must not decide the layout of a block-FP8 source: the unaligned TP4
    shard 352 refines to [32, 32] instead of being padded or raising."""
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
        resolve_fp8_moe_weight_block_shape,
    )

    config = SimpleNamespace(
        moe_backend=moe_backend,
        tp_size=4,
        ep_size=1,
        intermediate_size=1408,
        intermediate_size_per_partition=352,
        hidden_dim=2048,
        is_lora_enabled=False,
        has_bias=False,
        tp_shard_with_padding=False,
    )
    with skip_checkpoint_backend_selection():
        shape, refine = resolve_fp8_moe_weight_block_shape(
            config, [128, 128], kFp8Dynamic128Sym, True
        )
    assert (shape, refine) == ([32, 32], (4, 4))
    assert not config.tp_shard_with_padding
    assert config.intermediate_size_per_partition == 352


@pytest.mark.skipif(not current_platform.is_rocm(), reason="Requires ROCm AITER.")
# 192 is not a multiple of the 128 block: the source then allocates its scales on a
# refined block grid, which `dequantize_weight` must follow.
@pytest.mark.parametrize("intermediate_size", [256, 192])
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_online_mxfp4_moe_requantizes_block_fp8_checkpoint(
    intermediate_size, default_vllm_config, monkeypatch
) -> None:
    """A block-FP8 checkpoint requantized to MXFP4 by online quantization
    (`--quantization-config.moe mxfp4`, which replaces
    `VLLM_FP8_MOE_REQUANT=mxfp4`) yields the same MXFP4 weights as online
    quantization of the dequantized bf16 experts."""
    from tests.quantization.test_online_mxfp4 import assert_quantized_weights_equal
    from vllm.model_executor.utils import replace_parameter

    activation_key = kMxfp4Dynamic
    _enable_aiter_mxfp4_moe(monkeypatch)
    default_vllm_config.model_config = ModelConfig()
    default_vllm_config.model_config.quantization_config = quant_config_args(
        moe="mxfp4"
    )

    num_experts, hidden_size = 4, 256
    block = [128, 128]
    device = current_platform.device_type

    def make_layer(prefix: str):
        layer = FusedMoEFactory(
            num_experts=num_experts,
            top_k=2,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            prefix=prefix,
        ).routed_experts
        layer.moe_config.moe_backend = "aiter"
        return layer

    torch.manual_seed(0)
    with torch.device(device):
        source_layer = make_layer("fp8_source_layer")
        reference_layer = make_layer("bf16_layer")

        # The FP8 checkpoint method only creates and loads the FP8 parameters.
        with skip_checkpoint_backend_selection():
            fp8_method = Fp8MoEMethod(Fp8Config(weight_block_size=block), source_layer)
        online_method = Mxfp4OnlineMoEMethod(
            moe=source_layer.moe_config, activation_quant_key=activation_key
        )
        online_method.set_requantization_source(fp8_method)
        online_method.create_weights(
            layer=source_layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size,
            params_dtype=torch.bfloat16,
        )
        assert online_method.uses_meta_device
        # The block size the FP8 source sets on the layer describes the serialized
        # weights: the target must not inherit it in its kernel selection.
        assert source_layer.weight_block_size != block
        _materialize_requantization_source(source_layer)
        assert source_layer.w13_weight.dtype == torch.float8_e4m3fn

        w13_fp8 = (
            torch.randn(
                num_experts, 2 * intermediate_size, hidden_size, dtype=torch.bfloat16
            )
            .clamp(-4, 4)
            .to(torch.float8_e4m3fn)
        )
        w2_fp8 = (
            torch.randn(
                num_experts, hidden_size, intermediate_size, dtype=torch.bfloat16
            )
            .clamp(-4, 4)
            .to(torch.float8_e4m3fn)
        )
        # Distinct scales per expert and block expose block/shard mix-ups.
        w13_scale, w2_scale = (
            torch.exp2(torch.randint(-6, 3, p.shape, dtype=torch.float32))
            * (1 + torch.rand(p.shape))
            for p in (
                source_layer.w13_weight_scale_inv,
                source_layer.w2_weight_scale_inv,
            )
        )
        w13_scale, w2_scale = w13_scale.contiguous(), w2_scale.contiguous()
        source_layer.w13_weight.data.copy_(w13_fp8)
        source_layer.w2_weight.data.copy_(w2_fp8)
        source_layer.w13_weight_scale_inv.data.copy_(w13_scale)
        source_layer.w2_weight_scale_inv.data.copy_(w2_scale)
        online_method.process_weights_after_loading(source_layer)

        # The source parameters are released once requantized.
        assert not hasattr(source_layer, "w13_weight_scale_inv")
        assert not hasattr(source_layer, "w2_weight_scale_inv")

        reference_method = Mxfp4OnlineMoEMethod(
            moe=reference_layer.moe_config, activation_quant_key=activation_key
        )
        reference_method.create_weights(
            layer=reference_layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size,
            params_dtype=torch.bfloat16,
        )
        replace_parameter(
            reference_layer,
            "w13_weight",
            _naive_block_fp8_dequant(w13_fp8, w13_scale, fp8_method.scale_block_size),
        )
        replace_parameter(
            reference_layer,
            "w2_weight",
            _naive_block_fp8_dequant(w2_fp8, w2_scale, fp8_method.scale_block_size),
        )
        reference_method.process_weights_after_loading(reference_layer)

    assert online_method.mxfp4_backend == reference_method.mxfp4_backend
    assert_quantized_weights_equal(
        reference_layer,
        source_layer,
        keys=("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"),
        packed_weight_keys=("w13_weight", "w2_weight"),
    )


# int4_per_group_32 MoE is ROCm-only: AITER's a16wi4 kernels on gfx942, Triton
# (or int4 emulation for SiTU) otherwise.
_AITER_GFX942 = on_gfx942() and IS_AITER_FOUND
requires_aiter_gfx942 = pytest.mark.skipif(
    not _AITER_GFX942, reason="Requires AITER on gfx942."
)
_INT4_SITU_BETAS = {"activation_situ_beta": 1.5, "activation_situ_linear_beta": 2.0}
# Checkpoint quantization_config, scale name, and (experts, hidden, intermediate,
# top-k) per checkpoint format.
_INT4_MOE_SOURCES = {
    # Mistral Large 4's routed experts per rank under TP4.
    "fp8": (
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        },
        "weight_scale_inv",
        (128, 6144, 1536, 4),
    ),
    # Kimi-K3's intermediate size per rank under TP8, with fewer, narrower experts.
    "mxfp4": ({"quant_method": "mxfp4"}, "weight_scale", (64, 2048, 384, 8)),
    "bf16": (None, None, (64, 2048, 384, 8)),
}


@pytest.fixture
def set_aiter_moe(monkeypatch):
    def set_enabled(enabled: bool) -> None:
        for name in ("VLLM_ROCM_USE_AITER", "VLLM_ROCM_USE_AITER_MOE"):
            monkeypatch.setenv(name, "1" if enabled else "0")
        rocm_aiter_ops.refresh_env_variables()

    yield set_enabled
    monkeypatch.undo()
    rocm_aiter_ops.refresh_env_variables()


def _unpack_uint4b8(packed: torch.Tensor) -> torch.Tensor:
    """int32 words of 8 uint4b8 codes along K, low nibble first -> int8."""
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=packed.device)
    return (((packed.unsqueeze(-1) >> shifts) & 0xF).flatten(-2) - 8).to(torch.int8)


def _int4_reference_quant(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric int4 with one scale per 32 input channels, in the weight dtype:
    scale = amax / 7 and code = round(w / scale), in [-7, 7]."""
    groups = weight.unflatten(-1, (-1, 32))
    scale = groups.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7
    codes = torch.round(groups / scale).clamp(-7, 7).to(torch.int8)
    return codes.flatten(-2), scale.squeeze(-1)


def _int4_reference_weight(weight: torch.Tensor) -> torch.Tensor:
    """What the int4 kernels multiply by: the int4 codes times their scales."""
    codes, scale = _int4_reference_quant(weight)
    return codes.float() * scale.float().repeat_interleave(32, dim=-1)


def _ocp_mxfp4_to_bf16(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Decode MXFP4 as the OCP MX spec defines it, element 2i in the low nibble."""
    e2m1 = (0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6)
    codes = torch.stack((weight & 0xF, weight >> 4), dim=-1).flatten(-2)
    values = torch.tensor(e2m1, device=weight.device)[codes.long()]
    block_scales = torch.ldexp(
        torch.ones_like(scale, dtype=torch.float32), scale.int() - 127
    )
    values = values.unflatten(-1, (-1, 32)) * block_scales.unsqueeze(-1)
    return values.flatten(-2).to(torch.bfloat16)


def _int4_moe_source_experts(
    source: str, num_experts: int, rows: int, cols: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Random experts as a `source` checkpoint stores them, `(weight, scale)`,
    and their bf16 values."""
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    if source == "mxfp4":
        # Every E2M1 code, with E8M0 block scales around 2^-7.
        kwargs = {"dtype": torch.uint8, "device": DEVICE, "generator": gen}
        weight = torch.randint(0, 256, (num_experts, rows, cols // 2), **kwargs)
        scale = torch.randint(117, 123, (num_experts, rows, cols // 32), **kwargs)
        return weight, scale, _ocp_mxfp4_to_bf16(weight, scale)
    bf16 = torch.randn(num_experts, rows, cols, device=DEVICE, generator=gen)
    bf16 = (bf16 * cols**-0.5).to(torch.bfloat16)
    if source == "bf16":
        return bf16, None, bf16
    # Block-FP8: e4m3fn values with fp32 128x128 block scales.
    blocks = bf16.float().unflatten(1, (-1, 128)).unflatten(-1, (-1, 128))
    scale = blocks.abs().amax(dim=(2, 4)).clamp(min=1e-12) / 448.0
    weight = (blocks / scale[:, :, None, :, None]).to(torch.float8_e4m3fn)
    values = (weight.float() * scale[:, :, None, :, None]).to(torch.bfloat16)
    return weight.flatten(3).flatten(1, 2), scale, values.flatten(3).flatten(1, 2)


def _int4_moe_quant_config(tmp_path, vllm_config, source: str) -> QuantizationConfig:
    """The quant config the loader builds for a `source` checkpoint served with
    `--quantization-config.moe.weight int4_per_group_32`."""
    checkpoint_config = _INT4_MOE_SOURCES[source][0]
    _write_minimal_llama_config(tmp_path, checkpoint_config)
    vllm_config.model_config = ModelConfig(
        model=str(tmp_path),
        quantization=None if checkpoint_config else "online",
        quantization_config=quant_config_args(moe="int4_per_group_32"),
    )
    return weight_utils.get_quant_config(vllm_config.model_config, LoadConfig())


def _int4_reference_moe(x, w13, w2, topk_weights, topk_ids, activation: str):
    """Float32 MoE over the int4 quantization of the bf16 experts `w13`, `w2`."""
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e in topk_ids.unique().tolist():
        tokens, slots = (topk_ids == e).nonzero(as_tuple=True)
        gate_up = x[tokens].float() @ _int4_reference_weight(w13[e]).t()
        gate, up = gate_up.chunk(2, -1)
        if activation == "situ":
            beta, linear_beta = _INT4_SITU_BETAS.values()
            gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
            up = linear_beta * torch.tanh(up / linear_beta)
        else:
            gate = torch.nn.functional.silu(gate)
        y = (gate * up) @ _int4_reference_weight(w2[e]).t()
        out.index_add_(0, tokens, y * topk_weights[tokens, slots, None])
    return out


@pytest.mark.parametrize(
    ("reference", "dtype"),
    [
        ("torch", torch.bfloat16),
        ("torch", torch.float16),
        ("torch", torch.float32),
        pytest.param("aiter", torch.bfloat16, marks=requires_aiter_gfx942),
    ],
)
def test_int4_per_group_32_quantizer_matches_reference(reference, dtype) -> None:
    # The torch reference runs on any platform; AITER needs the GPU.
    device = DEVICE if reference == "aiter" else "cpu"
    gen = torch.Generator(device=device).manual_seed(0)
    weight = torch.randn(8, 256, 1024, device=device, generator=gen).to(dtype)
    # An all-zero group exercises the scale clamp.
    weight[0, 0, :32] = 0

    packed, scale = quantize_int4_per_group_sym(weight, 32)

    if reference == "aiter":
        from aiter.ops.quant import per_1x32_i4_quant

        ref_codes, ref_scale = per_1x32_i4_quant(weight)
        ref_codes, ref_scale = ref_codes.view(torch.int8), ref_scale.transpose(-1, -2)
    else:
        ref_codes, ref_scale = _int4_reference_quant(weight)
    assert packed.dtype == torch.int32 and packed.shape == (8, 256, 1024 // 8)
    codes = _unpack_uint4b8(packed)
    assert torch.equal(codes, ref_codes) and torch.equal(scale, ref_scale)
    assert scale.dtype == dtype and not codes[0, 0, :32].any()
    # Round to nearest, up to the rounding of the weight dtype's math.
    step = scale.float().repeat_interleave(32, dim=-1)
    assert ((codes.float() * step - weight.float()).abs() <= step * (0.5 + 2**-5)).all()


@pytest.mark.parametrize(
    "reference", ["ocp", pytest.param("aiter", marks=requires_aiter_gfx942)]
)
def test_mxfp4_dequant_matches_reference(reference) -> None:
    # The OCP reference runs on any platform; AITER needs the GPU.
    device = DEVICE if reference == "aiter" else "cpu"
    gen = torch.Generator(device=device).manual_seed(0)
    weight = torch.randint(
        0, 256, (4, 256, 512), dtype=torch.uint8, device=device, generator=gen
    )
    # Every E8M0 scale whose values fit bf16: 255 is NaN, 253 and 254 overflow.
    scale = torch.randint(
        0, 253, (4, 256, 32), dtype=torch.uint8, device=device, generator=gen
    )

    out = dequantize_mxfp4_e8m0(weight, scale, torch.bfloat16)

    if reference == "aiter":
        from aiter.utility import fp4_utils

        values = fp4_utils.mxfp4_to_f32(weight.view(torch.float4_e2m1fn_x2))
        scales = fp4_utils.e8m0_to_f32(scale.view(torch.float8_e8m0fnu))
        ref = (values.view(4, 256, 32, 32) * scales.unsqueeze(-1)).view(4, 256, 1024)
        ref = ref.to(torch.bfloat16)
    else:
        ref = _ocp_mxfp4_to_bf16(weight, scale)
    assert torch.equal(out, ref)


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_mxfp4_dequant_rejects_nan_scale_and_overflow(out_dtype) -> None:
    # 0.5 everywhere at the largest finite E8M0 scale still fits.
    weight = torch.full((1, 16), 0x11, dtype=torch.uint8)
    scale = torch.full((1, 1), 254, dtype=torch.uint8)
    out = dequantize_mxfp4_e8m0(weight, scale, out_dtype)
    assert torch.equal(out.bfloat16(), _ocp_mxfp4_to_bf16(weight, scale))

    weight[0, 0] = 0x77  # 6 * 2**127
    with pytest.raises(ValueError, match="overflow"):
        dequantize_mxfp4_e8m0(weight, scale, out_dtype)
    scale[0, 0] = 255
    with pytest.raises(ValueError, match="NaN"):
        dequantize_mxfp4_e8m0(weight, scale, out_dtype)


@pytest.mark.parametrize(
    ("fp8_dtype", "fp8_max"),
    [(torch.float8_e4m3fn, 448.0), (torch.float8_e4m3fnuz, 224.0)],
)
def test_block_fp8_ue8m0_cast_keeps_mxfp4_exact(
    fp8_dtype, fp8_max, monkeypatch
) -> None:
    """Power-of-two block scales keep MXFP4 values exact when the E8M0 scales in
    a 128x128 block span at most 2**14."""
    from vllm.utils import deep_gemm

    monkeypatch.setattr(deep_gemm.current_platform, "fp8_dtype", lambda: fp8_dtype)
    monkeypatch.setattr(deep_gemm, "get_fp8_min_max", lambda: (-fp8_max, fp8_max))
    gen = torch.Generator().manual_seed(0)
    weight = torch.randint(0, 256, (288, 128), dtype=torch.uint8, generator=gen)
    scale = torch.randint(113, 128, (288, 8), dtype=torch.uint8, generator=gen)
    weight[0, 0], scale[0, 0] = 0x77, 127  # 6, the block maximum
    weight[1, 0], scale[1, 0] = 0x01, 113  # 0.5 * 2**-14, the smallest value
    # A TP shard of 288 channels, zero-padded to 384.
    values = torch.zeros(384, 256, dtype=torch.bfloat16)
    values[:288] = dequantize_mxfp4_e8m0(weight, scale, torch.bfloat16)

    quantized, block_scale = deep_gemm.per_block_cast_to_fp8.__wrapped__(
        values, [128, 128], use_ue8m0=True
    )

    assert quantized.dtype == fp8_dtype and block_scale.shape == (3, 2)
    assert torch.all(torch.frexp(block_scale).mantissa == 0.5)
    restored = quantized.float().view(3, 128, 2, 128) * block_scale[:, None, :, None]
    assert torch.equal(restored.view(384, 256), values.float())


# 192 is not a multiple of the 128 block: the shard is zero-padded to 256.
@pytest.mark.parametrize("intermediate_size", [256, 192])
@pytest.mark.parametrize("source_key", [kMxfp4Static, None], ids=["mxfp4", "unknown"])
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_online_block_fp8_moe_keeps_mxfp4_values(
    source_key, intermediate_size, default_vllm_config
) -> None:
    """MXFP4 experts targeted by `fp8_per_block` keep every value when the E8M0
    scales of a 128x128 block span at most 2**14 (113 to 127). A source without
    a power-of-two weight key takes the regular block cast."""
    # Triton keeps the natural weight layout, so values compare directly.
    default_vllm_config.kernel_config = KernelConfig(moe_backend="triton")
    quant_config = Mxfp4Config()
    quant_config.online_quantization_config = OnlineQuantizationConfig(
        quant_config_args(moe="fp8_per_block")
    )
    num_experts, hidden_size = 3, 256
    torch.manual_seed(0)
    with torch.device(DEVICE):
        layer = FusedMoEFactory(
            num_experts=num_experts,
            top_k=2,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix="model.layers.0.mlp.experts",
        ).routed_experts
        method = layer.quant_method
        assert isinstance(method, Fp8PerBlockOnlineMoEMethod)
        assert isinstance(method.requantization_source, Mxfp4MoEMethod)
        assert method.requantization_source.weight_quant_key == kMxfp4Static
        method.requantization_source.weight_quant_key = source_key
        _materialize_requantization_source(layer)

        source = {}
        for name in ("w13", "w2"):
            weight = getattr(layer, f"{name}_weight")
            scale = getattr(layer, f"{name}_weight_scale")
            weight.data.copy_(torch.randint(0, 256, weight.shape, dtype=torch.uint8))
            scale.data.copy_(torch.randint(113, 128, scale.shape, dtype=torch.uint8))
            source[name] = (weight.data.cpu(), scale.data.cpu())
        method.process_weights_after_loading(layer)

    # The source parameters are released once requantized.
    assert not hasattr(layer, "w13_weight_scale")
    assert not hasattr(layer, "w2_weight_scale")
    for name in ("w13", "w2"):
        weight = getattr(layer, f"{name}_weight")
        assert weight.dtype == current_platform.fp8_dtype()
        scale = getattr(layer, f"{name}_weight_scale_inv").double().cpu()
        pow2 = torch.all(torch.frexp(scale).mantissa == 0.5)
        if source_key is None:
            assert not pow2
            continue
        assert pow2
        scale = scale.repeat_interleave(128, dim=1).repeat_interleave(128, dim=2)
        restored = weight.double().cpu() * scale
        if name == "w13":
            restored = restored.unflatten(1, (2, -1))
        assert not restored[:, :, intermediate_size:].any()
        reference = _ocp_mxfp4_to_bf16(*source[name]).double()
        restored = restored[:, :, :intermediate_size].reshape(reference.shape)
        assert torch.equal(restored, reference)


@pytest.mark.parametrize(
    "routed_key, shared_key",
    [(kMxfp4Static, None), (None, kMxfp8Static), (kMxfp4Static, kMxfp8Static)],
)
def test_online_block_fp8_moe_pow2_cast_follows_weight_keys(
    routed_key, shared_key, monkeypatch
) -> None:
    """Routed experts take the power-of-two cast by the source's weight key, the
    fused shared expert (last) by the key it is stored with."""
    from vllm.model_executor.layers.quantization.online import fp8 as online_fp8

    monkeypatch.setattr(
        online_fp8,
        "per_block_cast_to_fp8",
        online_fp8.per_block_cast_to_fp8.__wrapped__,
    )
    torch.manual_seed(0)
    w13 = torch.randn(3, 256, 128, device="cpu")
    w2 = torch.randn(3, 128, 128, device="cpu")
    method = Fp8PerBlockOnlineMoEMethod.__new__(Fp8PerBlockOnlineMoEMethod)
    method.moe = SimpleNamespace(w13_num_shards=2)
    method.weight_block_size = [128, 128]
    method.requantization_source = SimpleNamespace(weight_quant_key=routed_key)
    monkeypatch.setattr(method, "get_weights_for_quantization", lambda _: (w13, w2))
    monkeypatch.setattr(method, "_zero_padding", lambda *_: None)
    monkeypatch.setattr(method, "release_requantization_source_weights", lambda _: None)
    kernel_args = []
    monkeypatch.setattr(
        method, "_setup_kernel", lambda *args, **_: kernel_args.extend(args)
    )
    layer = SimpleNamespace(
        local_num_experts=3,
        shared_expert_online_loader=SimpleNamespace(
            stored_key=shared_key, num_fused_shared_experts=1
        ),
    )

    method.process_weights_after_loading(layer)

    _, _, _, w13_scale, w2_scale = kernel_args

    expected = [routed_key is not None] * 2 + [shared_key is not None]
    for scale in (w13_scale, w2_scale):
        pow2 = (torch.frexp(scale).mantissa == 0.5).flatten(1).all(dim=1)
        assert pow2.tolist() == expected


@requires_aiter_gfx942
@pytest.mark.parametrize(
    "experts_per_chunk",
    [1, 5, 16],
    ids=["one_expert", "uneven_last_chunk", "single_chunk"],
)
def test_mxfp4_requant_matches_previous_kimi_path(
    monkeypatch, experts_per_chunk
) -> None:
    """MXFP4 -> int4 -> AITER a16wi4 matches Kimi-K3's previous gfx942 path,
    where AITER quantized the dequantized experts, then shuffled and packed them."""
    from aiter.ops.quant import per_1x32_i4_quant
    from aiter.ops.shuffle import (
        pack_int8_to_packed_int4,
        shuffle_scale_for_int4,
        shuffle_weight,
    )

    num_experts, rows, cols = 16, 256, 2048
    monkeypatch.setattr(
        int_wna16, "_AITER_REPACK_CHUNK_VALUES", experts_per_chunk * rows * cols
    )
    weight, scale, values = _int4_moe_source_experts(
        "mxfp4", num_experts, rows, cols, seed=0
    )

    packed, int4_scale = quantize_int4_per_group_sym(
        dequantize_mxfp4_e8m0(weight, scale, torch.bfloat16), 32
    )
    out_weight, out_scale = int_wna16._aiter_int4_repack(packed, int4_scale)

    ref_int4, ref_scale = per_1x32_i4_quant(values)
    ref_weight = pack_int8_to_packed_int4(shuffle_weight(ref_int4, (16, 16)))
    ref_scale = shuffle_scale_for_int4(ref_scale, group_size=32)
    assert out_scale.shape[0] == num_experts
    assert torch.equal(
        out_weight.view(torch.uint8), ref_weight.view(torch.uint8).view(weight.shape)
    )
    assert torch.equal(out_scale.reshape(-1), ref_scale.reshape(-1))


@pytest.mark.parametrize(
    ("overrides", "num_bits", "group_size", "may_have_bias", "reason"),
    [
        ({}, 4, 32, False, None),
        ({}, 8, 32, False, "group size 32"),
        ({}, 4, 128, False, "group size 32"),
        ({"hidden_dim": 2880}, 4, 32, False, "multiples of 128"),
        ({}, 4, 32, True, "bias"),
        ({"in_dtype": torch.float16}, 4, 32, False, "bfloat16"),
        # rocm_aiter_fused_experts would double the pad of a padded SiLU layer.
        ({"intermediate_size_per_partition_unpadded": 300}, 4, 32, False, "padded"),
        ({"intermediate_pad": 128}, 4, 32, False, "padded"),
        ({"hidden_dim_unpadded": 1920}, 4, 32, False, "padded"),
        (
            {
                "activation": MoEActivation.SITU,
                "intermediate_size_per_partition_unpadded": 300,
            },
            4,
            32,
            False,
            None,
        ),
        (
            {"activation": MoEActivation.SITU, "hidden_dim_unpadded": 1920},
            4,
            32,
            False,
            None,
        ),
    ],
)
def test_aiter_int4_moe_backend_requirements(
    overrides, num_bits, group_size, may_have_bias, reason
) -> None:
    from tests.kernels.moe.utils import make_dummy_moe_config

    moe = make_dummy_moe_config(num_experts=8, hidden_dim=2048, intermediate_size=384)
    for name, value in overrides.items():
        setattr(moe, name, value)
    out = int_wna16._backend_incompatibility_reason(
        WNA16MoEBackend.AITER,
        moe,
        WNA16WeightFormat(num_bits=num_bits, group_size=group_size),
        False,
        may_have_bias,
        True,
    )
    if reason is None:
        assert out is None
    else:
        assert out is not None and reason in out


def test_online_int4_moe_is_rocm_only(monkeypatch) -> None:
    from tests.kernels.moe.utils import make_dummy_moe_config

    moe = make_dummy_moe_config()
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    with pytest.raises(NotImplementedError, match="only supported on ROCm"):
        Int4PerGroup32OnlineMoEMethod(moe=moe)


@pytest.mark.skipif(
    not current_platform.is_rocm(), reason="int4_per_group_32 MoE is ROCm-only."
)
@pytest.mark.parametrize(
    ("source", "activation", "aiter", "num_tokens"),
    [
        *(("fp8", "silu", True, n) for n in (1, 16, 256, 4096)),
        ("fp8", "silu", False, 16),
        *(
            ("mxfp4", activation, aiter, n)
            for activation in ("silu", "situ")
            for aiter in (True, False)
            for n in (1, 256)
        ),
        ("bf16", "silu", True, 1),
        ("bf16", "silu", True, 256),
        ("bf16", "silu", False, 16),
    ],
)
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_online_int4_moe_matches_reference(
    source,
    activation,
    aiter,
    num_tokens,
    tmp_path,
    default_vllm_config,
    workspace_init,
    set_aiter_moe,
) -> None:
    """`int4_per_group_32` MoE from block-FP8, MXFP4 (Kimi-K3) and bf16
    checkpoints, on the backend the oracle selects, against a float32 MoE over
    the same int4 weights."""
    set_aiter_moe(aiter)
    _, scale_name, (num_experts, hidden, inter, top_k) = _INT4_MOE_SOURCES[source]
    quant_config = _int4_moe_quant_config(tmp_path, default_vllm_config, source)
    with set_default_torch_dtype(torch.bfloat16), torch.device(DEVICE):
        runner = FusedMoEFactory(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden,
            intermediate_size=inter,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix="model.layers.0.mlp.experts",
            activation=activation,
            **(_INT4_SITU_BETAS if activation == "situ" else {}),
        )
    method = runner._quant_method
    assert type(method) is Int4PerGroup32OnlineMoEMethod
    if aiter and _AITER_GFX942:
        expected_backend = WNA16MoEBackend.AITER
    elif activation == "silu":
        expected_backend = WNA16MoEBackend.TRITON
    else:
        # Triton WNA16 has no SiTU.
        expected_backend = WNA16MoEBackend.EMULATION
    assert method.wna16_backend == expected_backend

    w13, w13_s, w13_ref = _int4_moe_source_experts(
        source, num_experts, 2 * inter, hidden, seed=1
    )
    w2, w2_s, w2_ref = _int4_moe_source_experts(
        source, num_experts, hidden, inter, seed=2
    )
    tensors = {"weight": (w13, w2)}
    if scale_name is not None:
        tensors[scale_name] = (w13_s, w2_s)
    checkpoint = []
    for e in range(num_experts):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            for name, (t13, t2) in tensors.items():
                gate, up = t13[e].chunk(2)
                shard = {"gate_proj": gate, "up_proj": up, "down_proj": t2[e]}[proj]
                checkpoint.append((f"{e}.{proj}.{name}", shard))
    # The layerwise loader quantizes the experts once all of them are loaded.
    list(runner.load_weights(checkpoint))
    layer = runner.routed_experts
    assert not hasattr(layer, "w13_weight_scale_inv")
    if expected_backend == WNA16MoEBackend.AITER:
        assert layer.w13_weight.dtype == torch.int4
        assert layer.w13_weight.shape == (num_experts, 2 * inter, hidden // 2)

    gen = torch.Generator(device=DEVICE).manual_seed(3)
    x = torch.randn(
        num_tokens, hidden, device=DEVICE, generator=gen, dtype=torch.bfloat16
    )
    logits = torch.randn(num_tokens, num_experts, device=DEVICE, generator=gen)
    topk_weights, topk_ids = torch.topk(logits.softmax(-1), top_k, dim=-1)
    topk_weights /= topk_weights.sum(-1, keepdim=True)
    out = method.apply(layer, x, topk_weights, topk_ids, None, None)
    assert isinstance(out, torch.Tensor) and out.shape == x.shape
    ref = _int4_reference_moe(x, w13_ref, w2_ref, topk_weights, topk_ids, activation)
    assert ((out.float() - ref).norm() / ref.norm()).item() < 0.02


@pytest.mark.skipif(
    not current_platform.is_rocm(), reason="int4_per_group_32 MoE is ROCm-only."
)
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_fp8_moe_requant_env_conflicts_with_online_int4(
    tmp_path, monkeypatch, default_vllm_config, set_aiter_moe
) -> None:
    set_aiter_moe(True)
    monkeypatch.setenv("VLLM_FP8_MOE_REQUANT", "mxfp4")
    quant_config = _int4_moe_quant_config(tmp_path, default_vllm_config, "fp8")
    with (
        pytest.raises(ValueError, match="conflicts"),
        set_default_torch_dtype(torch.bfloat16),
        torch.device(DEVICE),
    ):
        FusedMoEFactory(
            num_experts=8,
            top_k=2,
            hidden_size=256,
            intermediate_size=256,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix="model.layers.0.mlp.experts",
        )


@pytest.mark.parametrize("scheme", ["per_tensor", "per_channel", "nvfp4"])
def test_online_moe_tp_weight_quant_matches_ep(monkeypatch, scheme: str) -> None:
    """TP shards of w2 pack the same values and scales as full experts."""
    if scheme == "nvfp4":
        if (
            not (
                current_platform.is_cuda()
                and current_platform.is_device_capability_family(100)
            )
            or current_platform.is_xpu()
        ):
            pytest.skip("NVFP4 weight quantization needs a Blackwell (SM100) GPU.")
    elif not is_quant_method_supported("fp8"):
        pytest.skip("FP8 is not supported on this GPU type.")

    torch.manual_seed(0)
    weight = torch.randn(2, 32, 32, device=DEVICE, dtype=torch.bfloat16)
    weight[:, -1, -1] = torch.tensor([32.0, 64.0], device=DEVICE)

    ep_out = _quantize_moe(weight, scheme, 1)

    full_amax = (
        weight_amax(weight, dim=-1, keepdim=True)
        if scheme == "per_channel"
        else weight_amax(weight.flatten(1), dim=-1).to(torch.float32)
    )
    _patch_max_reduce(monkeypatch, full_amax)

    # w2 is sharded along its last (intermediate) dim.
    shard_size = weight.shape[2] // 2
    tp_out = _quantize_moe(weight[:, :, :shard_size], scheme, 2)

    packing = 2 if scheme == "nvfp4" else 1
    assert torch.equal(tp_out[0], ep_out[0][:, :, : shard_size // packing])
    if scheme == "nvfp4":
        assert torch.equal(tp_out[1], ep_out[1][:, :, : shard_size // 16])
    assert torch.equal(tp_out[-1], ep_out[-1])


def test_online_int8_moe_w2_scale_matches_unsharded(monkeypatch) -> None:
    """Int8 MoE w2 reduces over the sharded intermediate dim."""
    torch.manual_seed(0)
    w13 = torch.randn(2, 16, 8, dtype=torch.bfloat16)
    w2 = torch.randn(2, 8, 16, dtype=torch.bfloat16)
    w2[:, -1, -1] = 64.0

    def quantize(w2_in, moe_tp_size):
        layer = torch.nn.Module()
        layer.w13_weight = torch.nn.Parameter(w13.clone(), requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2_in.clone(), requires_grad=False)
        layer.num_experts = layer.local_num_experts = w13.shape[0]
        method = SimpleNamespace(moe=SimpleNamespace(tp_size=moe_tp_size))
        Int8OnlineMoEMethod._quantize_weights(method, layer)
        return layer.w2_weight, layer.w2_scale

    full_weight, full_scale = quantize(w2, 1)

    _patch_max_reduce(monkeypatch, weight_amax(w2, dim=-1))

    shard_size = w2.shape[2] // 2
    tp_weight, tp_scale = quantize(w2[:, :, :shard_size].contiguous(), 2)

    assert torch.equal(tp_weight, full_weight[:, :, :shard_size])
    assert torch.equal(tp_scale, full_scale)


@pytest.mark.skipif(
    not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(100)
    ),
    reason="NVFP4 weight quantization needs a Blackwell (SM100) GPU.",
)
@pytest.mark.parametrize("staging_device", ["cuda", "cpu"])
def test_online_nvfp4_quantizes_original_expert_weights(staging_device: str) -> None:
    """CPU-staged experts (CPU weight offloading) quantize on the GPU."""
    torch.manual_seed(0)
    weight = torch.randn(2, 32, 32, device="cuda", dtype=torch.bfloat16)

    quantized, block_scale, global_decode_scale = _quantize_moe_weight_to_nvfp4(
        weight.to(staging_device)
    )
    assert quantized.is_cuda and block_scale.is_cuda and global_decode_scale.is_cuda
    global_encode_scale = 1.0 / global_decode_scale
    expected = [
        scaled_fp4_quant(
            expert_weight,
            expert_scale,
            is_sf_swizzled_layout=False,
        )
        for expert_weight, expert_scale in zip(
            weight,
            global_encode_scale,
            strict=True,
        )
    ]

    assert torch.equal(
        quantized,
        torch.stack([expert_weight for expert_weight, _ in expected]),
    )
    assert torch.equal(
        block_scale,
        torch.stack([expert_scale for _, expert_scale in expected]),
    )


@pytest.mark.skipif(
    not is_quant_method_supported("fp8"),
    reason="FP8 is not supported on this GPU type.",
)
@pytest.mark.parametrize(
    "model_name, expected_model_memory_gib, quantization_kwargs",
    [
        # MoE models covering both linear and MoE paths, one per modeling backend
        (GRANITE_MODEL_NAME, 1.35, {"quantization": "fp8_per_tensor"}),
        (
            "allenai/OLMoE-1B-7B-0125-Instruct",
            6.7,
            {"quantization": "fp8_per_tensor"},
        ),
        # Requantization: the serialized weights are materialized one layer at a
        # time, so the peak stays close to the model memory instead of holding the
        # whole serialized model next to the requantized one.
        (
            "vllm/Qwen3-0.6B-MXFP8",
            0.76,
            {"quantization_config": {"linear": "fp8_per_channel"}},
        ),
    ],
    ids=["moe", "moe_transformers", "requantization"],
)
def test_online_quant_peak_mem(
    vllm_runner,
    caplog_mp_spawn,
    monkeypatch,
    model_name,
    expected_model_memory_gib,
    quantization_kwargs,
) -> None:
    _test_online_quant_peak_mem_impl(
        quantization_kwargs,
        model_name,
        expected_model_memory_gib,
        vllm_runner,
        caplog_mp_spawn,
        monkeypatch,
    )


@pytest.mark.skipif(
    not is_quant_method_supported("fp8"),
    reason="FP8 is not supported on this GPU type.",
)
def test_online_quant_load_format_dummy(
    vllm_runner,
    monkeypatch,
    caplog,
) -> None:
    with vllm_runner(
        "ibm-granite/granite-3.0-1b-a400m-base",
        quantization="fp8_per_tensor",
        enforce_eager=True,
        load_format="dummy",
    ) as llm:
        outputs = llm.generate_greedy(["The future of AI is"], max_tokens=4)
        print(outputs[0][1])


def _required_selector_args(selector):
    """Use sentinels to detect config access, without duplicating signatures."""
    return {
        name: object()
        for name, param in inspect.signature(selector).parameters.items()
        if param.default is inspect.Parameter.empty
    }


@pytest.fixture
def source_construction(monkeypatch, default_vllm_config):
    """Set up single-rank source allocation and observe target-only dispatch."""

    def setup(target_path, target_result):
        default_vllm_config.model_config = ModelConfig()
        for name, value in (("rank", 0), ("world_size", 1)):
            monkeypatch.setattr(
                f"vllm.model_executor.parameter.get_tensor_model_parallel_{name}",
                Mock(return_value=value),
            )

        def select_target(**kwargs):
            assert not is_requantization_source()
            return target_result

        dispatch = Mock(side_effect=select_target)
        monkeypatch.setattr(target_path, dispatch)
        return dispatch

    return setup


@pytest.mark.parametrize(
    "kind,source_format",
    [
        *[
            pytest.param(kind, None, id=kind)
            for kind in (
                "fp8",
                "mxfp8",
                "mxfp4",
                "deepseek_v4_mxfp4",
                "nvfp4",
                "int8",
                "wna16",
                "w4a8_int8",
                "unquantized",
            )
        ],
        *[
            pytest.param("nvfp4", fmt, id=f"nvfp4-construct-{fmt}")
            for fmt in ("modelopt", "compressed_tensors", "quark")
        ],
    ],
)
@pytest.mark.skip_global_cleanup
def test_moe_oracles_skip_dispatch_for_requantization_source(
    kind: str,
    source_format: str | None,
    monkeypatch,
    source_construction,
) -> None:
    """Selectors and source construction skip the checkpoint compute backend."""
    module = {"wna16": "int_wna16", "deepseek_v4_mxfp4": "mxfp4"}.get(kind, kind)
    oracle_cls, backend_enum = {
        "fp8": ("Fp8MoEKernelOracle", "Fp8MoeBackend"),
        "mxfp8": ("Mxfp8MoEKernelOracle", "Fp8MoeBackend"),
        "mxfp4": ("Mxfp4MoEKernelOracle", "Mxfp4MoeBackend"),
        "nvfp4": ("NvFp4MoEKernelOracle", "NvFp4MoeBackend"),
        "int8": ("Int8MoEKernelOracle", "Int8MoeBackend"),
        "int_wna16": ("WNA16MoEKernelOracle", "WNA16MoEBackend"),
        "w4a8_int8": ("W4A8Int8MoEKernelOracle", "W4A8Int8MoeBackend"),
        "unquantized": ("UnquantizedMoEKernelOracle", "UnquantizedMoeBackend"),
    }[module]
    oracle_module = importlib.import_module(
        f"vllm.model_executor.layers.fused_moe.oracle.{module}"
    )
    select = getattr(oracle_module, f"select_{kind}_moe_backend")
    oracle = getattr(oracle_module, oracle_cls)
    none_backend = getattr(oracle_module, backend_enum).NONE

    assert oracle.placeholder_backend is none_backend
    # Outside of a requantization source, selection is not skipped.
    assert oracle.maybe_skip_for_requantization_source() is None

    def fail(*args, **kwargs):
        raise AssertionError("Checkpoint backend dispatch must be skipped.")

    monkeypatch.setattr(oracle, "try_backend", fail)
    monkeypatch.setattr(oracle, "return_or_raise", fail)

    if source_format is None:
        # Dispatch must not read the config or any other argument.
        with skip_checkpoint_backend_selection():
            assert select(**_required_selector_args(select)) == (
                none_backend,
                RequantizationSourceExperts,
            )
        return

    target_dispatch = source_construction(
        "vllm.model_executor.layers.quantization.online.mxfp4.select_mxfp4_moe_backend",
        (Mxfp4MoeBackend.EMULATION, RequantizationSourceExperts),
    )
    config: QuantizationConfig
    expected_source_cls: type[
        ModelOptNvFp4FusedMoE
        | CompressedTensorsW4A4Nvfp4MoEMethod
        | QuarkNvfp4MoEMethod
    ]
    if source_format == "modelopt":
        config = ModelOptNvFp4Config(is_checkpoint_nvfp4_serialized=True)
        expected_source_cls = ModelOptNvFp4FusedMoE
    elif source_format == "compressed_tensors":
        config = ModelOptMxFp8Config(
            is_checkpoint_mxfp8_serialized=True,
            kv_cache_quant_algo=None,
            exclude_modules=[],
            moe_quant_algo="NVFP4",
        )
        expected_source_cls = CompressedTensorsW4A4Nvfp4MoEMethod
    else:
        weight = [
            {
                "dtype": "fp4",
                "qscheme": "per_group",
                "group_size": 16,
                "is_dynamic": False,
            },
            {"dtype": "fp8_e4m3", "qscheme": "per_tensor", "is_dynamic": False},
        ]
        config = _fully_quantized_quark_config(
            weight=weight, input_tensors=[{**weight[0], "is_dynamic": True}, weight[1]]
        )
        expected_source_cls = QuarkNvfp4MoEMethod
    config.online_quantization_config = OnlineQuantizationConfig(
        quant_config_args(moe="mxfp4")
    )

    layer = _TestRoutedExperts()
    layer.expert_map_manager = SimpleNamespace(num_fused_shared_experts=0)
    target = resolve_quant_method(config, layer, "model.layers.0.mlp.experts")
    assert isinstance(target, Mxfp4OnlineMoEMethod)
    source = target.requantization_source
    assert isinstance(source, expected_source_cls)
    assert source.nvfp4_backend is none_backend
    assert source.experts_cls is RequantizationSourceExperts
    assert not is_requantization_source()
    with torch.device("cpu"):
        target.create_weights(
            layer,
            num_experts=8,
            hidden_size=256,
            intermediate_size_per_partition=256,
            params_dtype=torch.bfloat16,
            global_num_experts=8,
            weight_loader=default_weight_loader,
        )
    assert target.requantization_source_parameters
    assert all(parameter.is_meta for parameter in layer.parameters())
    target_dispatch.assert_called_once()
    assert not is_requantization_source()


@pytest.mark.parametrize(
    "kind,source_format",
    [
        *[
            pytest.param(kind, None, id=kind)
            for kind in ("mxfp8", "mxfp4", "mxfp6", "nvfp4", "fp8", "wfp8_a16", "int8")
        ],
        *[
            pytest.param("mxfp8", fmt, id=f"mxfp8-construct-{fmt}")
            for fmt in ("modelopt", "quark")
        ],
    ],
)
@pytest.mark.skip_global_cleanup
def test_linear_dispatch_skipped_for_requantization_source(
    kind: str,
    source_format: str | None,
    monkeypatch,
    source_construction,
) -> None:
    """Requantization sources get a placeholder linear kernel, without dispatch."""

    def fail(*args, **kwargs):
        raise AssertionError("Kernel dispatch must be skipped.")

    for dispatch in (
        "_resolve_backend_kernels",
        "_get_linear_backend",
        "choose_scaled_mm_linear_kernel",
    ):
        monkeypatch.setattr(linear_kernels, dispatch, fail)
    assert not LinearKernelOracle.maybe_skip_for_requantization_source()

    if source_format is None:
        with skip_checkpoint_backend_selection():
            assert LinearKernelOracle.maybe_skip_for_requantization_source()
            select = getattr(linear_kernels, f"init_{kind}_linear_kernel")
            kernel = select(**_required_selector_args(select))
    else:
        target_dispatch = source_construction(
            "vllm.model_executor.layers.quantization.online.fp8.init_fp8_linear_kernel",
            FakeFp8LinearKernel(),
        )
        config: QuantizationConfig
        if source_format == "modelopt":
            config = _fully_quantized_modelopt_mxfp8_config()
        else:
            weight = dict(
                dtype="fp8_e4m3",
                qscheme="per_group",
                group_size=32,
                is_dynamic=False,
                scale_format="e8m0",
            )
            config = _fully_quantized_quark_config(
                weight=weight, input_tensors={**weight, "is_dynamic": True}
            )
        config.online_quantization_config = OnlineQuantizationConfig(
            quant_config_args(linear="fp8_per_channel")
        )

        layer = _TestLinear()
        target = resolve_quant_method(config, layer, "model.layers.0.self_attn.o_proj")
        assert isinstance(target, Fp8PtpcOnlineLinearMethod)
        source = target.requantization_source
        assert not is_requantization_source()
        with torch.device("cpu"):
            target.create_weights(
                layer,
                input_size_per_partition=128,
                output_partition_sizes=[64],
                input_size=128,
                output_size=64,
                params_dtype=torch.bfloat16,
                weight_loader=default_weight_loader,
            )
        assert target.requantization_source_parameters
        assert layer.weight.shape == (64, 128)
        assert layer.weight.is_meta
        if source_format == "modelopt":
            assert isinstance(source, ModelOptLinearMethod)
            kernel = source.kernel
        else:
            assert isinstance(source, QuarkLinearMethod)
            kernel = layer.scheme.ocp_mx_linear
        assert isinstance(kernel, FakeMxFp8LinearKernel)
        target_dispatch.assert_called_once()
        assert not is_requantization_source()

    assert type(kernel).__module__.endswith("requantization_source")
    # The placeholder must fail loudly if it is ever used for compute.
    with pytest.raises(RuntimeError, match="no linear kernel"):
        kernel.process_weights_after_loading(torch.nn.Module())


class _OotOnlineConfig(OnlineQuantizationConfig):
    """Stand-in for a backend-specific online quantization config."""

    @classmethod
    def get_min_capability(cls) -> int:
        return 0


def _register_online_config(name: str):
    """Register `_OotOnlineConfig` for `name` and return a restore hook."""
    previous = _CUSTOMIZED_METHOD_TO_QUANT_CONFIG.get(name)
    added_to_methods = name not in QUANTIZATION_METHODS
    supported = current_platform.supported_quantization
    added_to_platform = bool(supported) and name not in supported

    register_quantization_config(name)(_OotOnlineConfig)

    def restore() -> None:
        if previous is None:
            _CUSTOMIZED_METHOD_TO_QUANT_CONFIG.pop(name, None)
        else:
            _CUSTOMIZED_METHOD_TO_QUANT_CONFIG[name] = previous
        if added_to_methods and name in QUANTIZATION_METHODS:
            QUANTIZATION_METHODS.remove(name)
        if (
            added_to_platform
            and current_platform.supported_quantization
            and name in current_platform.supported_quantization
        ):
            current_platform.supported_quantization.remove(name)

    return restore


@pytest.mark.parametrize(
    "quantization,quant_args",
    [
        pytest.param("test_oot_online_method", {"moe": "mxfp8"}, id="custom-method"),
        pytest.param("online", {"moe": "mxfp4"}, id="online"),
        pytest.param("fp8_per_block", None, id="shorthand"),
    ],
)
@pytest.mark.skip_global_cleanup
def test_registered_online_config_is_instantiated(
    tmp_path, quantization, quant_args
) -> None:
    """`get_quant_config` builds the class registered for the method name."""
    restore = _register_online_config(quantization)
    try:
        _write_minimal_llama_config(tmp_path)
        model_config = ModelConfig(
            model=str(tmp_path),
            quantization=quantization,
            quantization_config=(
                quant_config_args(**quant_args) if quant_args else None
            ),
        )

        result = weight_utils.get_quant_config(model_config, LoadConfig())
    finally:
        restore()

    assert type(result) is _OotOnlineConfig
    assert result.args is not None
