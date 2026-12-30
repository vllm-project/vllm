# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract tests for the QuantizedActivation linear-kernel integration."""

import sys
from dataclasses import replace

import pytest
import torch

from tests.config_utils import create_test_model_config
from vllm.model_executor.kernels.linear import (
    _POSSIBLE_FP8_BLOCK_KERNELS,
    _POSSIBLE_FP8_KERNELS,
    _POSSIBLE_INT8_KERNELS,
    _POSSIBLE_MXFP8_KERNELS,
    _POSSIBLE_NVFP4_KERNELS,
)
from vllm.model_executor.kernels.linear.fp8.aiter import (
    AiterHipbMMPerTokenFp8LinearKernel,
    AiterPerTokenFp8LinearKernel,
    AiterPreshuffledPerTokenFp8LinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.base import (
    Fp8LinearLayerConfig,
)
from vllm.model_executor.kernels.linear.fp8.block_base import (
    Fp8BlockLinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.cutlass import (
    CutlassFp8BlockLinearKernel,
    CutlassFp8LinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.flashinfer import (
    FlashInferFp8LinearKernel,
    FlashInferTrtllmFp8BlockLinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.marlin import MarlinFp8LinearKernel
from vllm.model_executor.kernels.linear.fp8.pytorch import (
    PerTensorTorchFp8LinearKernel,
    RowWiseTorchFp8LinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.xpu import XPUW8A8Fp8LinearKernel
from vllm.model_executor.kernels.linear.int8.base import (
    Int8LinearKernel,
    Int8LinearLayerConfig,
)
from vllm.model_executor.kernels.linear.mxfp8.aiter import (
    AiterFlyDSLMxfp8LinearKernel,
    AiterTritonMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.emulation import (
    EmulationMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
    FlashInferCutedslMxfp8LinearKernel,
    FlashInferCutlassMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.pytorch import TorchMxFp8LinearKernel
from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
    RocmDotScaledMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.xpu import XPUMxFp8LinearKernel
from vllm.model_executor.kernels.linear.nvfp4.base import (
    NvFp4LinearKernel,
    NvFp4LinearLayerConfig,
)
from vllm.model_executor.kernels.linear.nvfp4.cutlass import CutlassNvFp4LinearKernel
from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
    FlashInferB12xNvFp4LinearKernel,
    FlashInferCudnnNvFp4LinearKernel,
    FlashInferCuteDslNvFp4LinearKernel,
    FlashInferCutlassNvFp4LinearKernel,
    FlashInferTrtllmNvFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.nvfp4.pytorch import TorchNvFp4LinearKernel
from vllm.model_executor.layers.activation import (
    GeluAndMul,
    MulAndSilu,
    SiluAndMul,
    SiluAndMulWithClamp,
    SituAndMul,
    SwigluStepAndMul,
    get_act_fn,
)
from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    as_quantized_activation,
    expose_input_quant_key,
    get_input_quant_key,
    get_input_scale_layout,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from vllm.model_executor.layers.quantization.inc.schemes.inc_mxfp8_linear import (
    INCMxfp8LinearScheme,
)
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.online.mxfp8 import (
    Mxfp8OnlineLinearMethod,
)
from vllm.model_executor.layers.quantization.utils.humming.act_quant import (
    maybe_humming_act_quant,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    _mxfp8_e4m3_quantize_torch,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    ScaleLayout,
    kFp8Dynamic128Sym,
    kFp8DynamicTensorSym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kInt8DynamicTokenSym,
    kMxfp8Dynamic,
    kNvfp4Dynamic,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming

# The only backends that consume a pre-quantized activation.
SUPPORTING = {
    CutlassFp8LinearKernel,
    CutlassFp8BlockLinearKernel,
    FlashInferTrtllmFp8BlockLinearKernel,
    FlashInferFp8LinearKernel,
    FlashInferCuteDslNvFp4LinearKernel,
    FlashInferCutlassNvFp4LinearKernel,
    PerTensorTorchFp8LinearKernel,
    AiterHipbMMPerTokenFp8LinearKernel,
    AiterPreshuffledPerTokenFp8LinearKernel,
    AiterPerTokenFp8LinearKernel,
    FlashInferCutedslMxfp8LinearKernel,
    FlashInferCutlassMxfp8LinearKernel,
    RocmDotScaledMxfp8LinearKernel,
    CutlassNvFp4LinearKernel,
    TorchNvFp4LinearKernel,
    FlashInferCudnnNvFp4LinearKernel,
    FlashInferB12xNvFp4LinearKernel,
    AiterFlyDSLMxfp8LinearKernel,
    AiterTritonMxfp8LinearKernel,
    XPUMxFp8LinearKernel,
}
if current_platform.is_cuda():
    SUPPORTING.add(TorchMxFp8LinearKernel)


def _all_kernel_classes() -> list[type]:
    seen: dict[type, None] = {}
    for registry in (
        _POSSIBLE_FP8_KERNELS,
        _POSSIBLE_FP8_BLOCK_KERNELS,
        _POSSIBLE_INT8_KERNELS,
        _POSSIBLE_NVFP4_KERNELS,
        _POSSIBLE_MXFP8_KERNELS,
    ):
        for kernels in registry.values():
            for cls in kernels:
                seen.setdefault(cls, None)
    return list(seen)


def _probe(cls: type):
    """A bare kernel instance with a plausible config, so input_quant_key()
    can be queried without the hardware-gated constructor."""
    obj = cls.__new__(cls)  # type: ignore[call-overload]
    if issubclass(cls, NvFp4LinearKernel):
        obj.config = NvFp4LinearLayerConfig()
    elif issubclass(cls, Int8LinearKernel):
        obj.config = Int8LinearLayerConfig(
            is_static_input_scheme=True, is_channelwise=False, input_symmetric=True
        )
    elif issubclass(cls, Fp8BlockLinearKernel):
        obj.config = Fp8LinearLayerConfig(
            weight_quant_key=kFp8Static128BlockSym,
            activation_quant_key=kFp8Dynamic128Sym,
            weight_shape=(128, 128),
            input_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
        )
    else:
        obj.config = Fp8LinearLayerConfig(
            weight_quant_key=kFp8StaticTensorSym,
            activation_quant_key=kFp8StaticTensorSym,
            weight_shape=(16, 16),
            input_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
        )
    return obj


def test_rowwise_torch_fp8_dynamic_token_contract_is_aiter_independent():
    kernel = RowWiseTorchFp8LinearKernel.__new__(RowWiseTorchFp8LinearKernel)
    kernel.config = Fp8LinearLayerConfig(
        weight_quant_key=kFp8StaticChannelSym,
        activation_quant_key=kFp8DynamicTokenSym,
        weight_shape=(16, 16),
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
    )

    assert not hasattr(kernel, "quant_fp8")
    assert kernel.input_quant_key() == kFp8DynamicTokenSym

    kernel.config.activation_quant_key = kFp8StaticTensorSym
    assert kernel.input_quant_key() is None


def _resolved_apply_weights(cls: type):
    for base in cls.__mro__:
        if "apply_weights" in base.__dict__:
            return base.__dict__["apply_weights"]
    raise AssertionError(f"{cls.__name__} has no apply_weights in its MRO")


def test_only_known_backends_support_prequantized_input():
    declarers = {c for c in _all_kernel_classes() if _probe(c).input_quant_key()}
    assert declarers == SUPPORTING


@pytest.mark.parametrize(
    "act_key, expected",
    [
        (kFp8DynamicTokenSym, kFp8DynamicTokenSym),
        (kFp8DynamicTensorSym, None),
        (kFp8StaticTensorSym, None),
    ],
)
def test_xpu_w8a8_fp8_accepts_only_dynamic_per_token(act_key, expected):
    obj = _probe(XPUW8A8Fp8LinearKernel)
    obj.config = Fp8LinearLayerConfig(
        weight_quant_key=kFp8StaticChannelSym,
        activation_quant_key=act_key,
        weight_shape=(16, 16),
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
    )
    assert obj.input_quant_key() == expected


@pytest.mark.skipif(not current_platform.is_xpu(), reason="XPU only")
def test_xpu_w8a8_fp8_prequantized_nd_input_matches_unfused(default_vllm_config):
    """A 3-D activation quantized upstream keeps `[B, S, 1]` token scales; the
    kernel must give the same output as when it quantizes the input itself."""
    torch.manual_seed(0)
    k, n = 256, 128
    config = Fp8LinearLayerConfig(
        weight_quant_key=kFp8StaticChannelSym,
        activation_quant_key=kFp8DynamicTokenSym,
        weight_shape=(n, k),
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
    )
    kernel = XPUW8A8Fp8LinearKernel(
        config, ["weight", "weight_scale", "input_scale", "input_scale_ub"]
    )
    fp8 = current_platform.fp8_dtype()
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.randn(n, k, device="xpu").to(fp8), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(
        torch.rand(n, device="xpu") / 10 + 0.01, requires_grad=False
    )
    kernel.process_weights_after_loading(layer)

    x = torch.randn(2, 5, k, device="xpu", dtype=torch.bfloat16)
    x_q, x_s = QuantFP8(static=False, group_shape=GroupShape.PER_TOKEN)(x.view(-1, k))
    qa = QuantizedActivation(
        data=x_q.view(2, 5, k),
        scale=x_s.view(2, 5, 1),
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=kFp8DynamicTokenSym,
    )

    fused = kernel.apply_weights(layer, qa)
    unfused = kernel.apply_weights(layer, x)
    assert fused.shape == (2, 5, n)
    torch.testing.assert_close(fused, unfused, atol=0, rtol=0)


# Input quant key -> (minimum compute capability, Humming weight config).
HUMMING_CONFIGS = {
    kFp8StaticTensorSym: (
        89,
        {
            "quant_method": "humming",
            "dtype": "float8e4m3",
            "weight_scale_type": "channel",
        },
    ),
    kFp8DynamicTokenSym: (
        89,
        {
            "quant_method": "humming",
            "dtype": "float8e4m3",
            "weight_scale_type": "channel",
        },
    ),
    kInt8DynamicTokenSym: (
        80,
        {
            "quant_method": "humming",
            "dtype": "int8",
            "weight_scale_type": "channel",
        },
    ),
    kMxfp8Dynamic: (
        100,
        {
            "quant_method": "humming",
            "dtype": "float8e4m3",
            "scale_dtype": "float8e8m0",
            "group_size": 32,
            "weight_scale_type": "group",
        },
    ),
    kNvfp4Dynamic: (
        100,
        {
            "quant_method": "humming",
            "dtype": "float4e2m1",
            "group_size": 16,
            "scale_dtype": "float8e4m3",
            "weight_scale_type": "group",
            "weight_scale_2_type": "tensor",
        },
    ),
}
HUMMING_KEYS = [
    pytest.param(kFp8StaticTensorSym, id="fp8_static"),
    pytest.param(kFp8DynamicTokenSym, id="fp8_token"),
    pytest.param(kInt8DynamicTokenSym, id="int8_token"),
    pytest.param(kMxfp8Dynamic, id="mxfp8"),
    pytest.param(kNvfp4Dynamic, id="nvfp4"),
]
requires_humming = pytest.mark.skipif(
    not (current_platform.is_cuda() and has_humming()),
    reason="requires CUDA and humming",
)


def _humming_linear(key, k: int, n: int = 128, hadamard_block_size: int | None = None):
    """A prepared Humming (n, k) layer that quantizes its input to `key`."""
    import vllm.utils.humming as hm
    from vllm.model_executor.layers.quantization.utils.humming import (
        prepare_humming_linear,
        quant_key_to_input_schema,
    )

    min_cc, w_cfg = HUMMING_CONFIGS[key]
    if not current_platform.has_device_capability(min_cc):
        pytest.skip(f"requires SM{min_cc}+")
    g = torch.Generator(device="cuda").manual_seed(0)
    layer = torch.nn.Module()
    layer.input_size_per_partition = k
    layer.output_partition_sizes = [n]
    layer.params_dtype = torch.bfloat16
    layer.has_bias = False
    w_schema = hm.BaseWeightSchema.from_config(w_cfg)
    raw_w = torch.randn((n, k), generator=g, device="cuda", dtype=torch.bfloat16) * 0.1
    params = {
        name: val
        for name, val in w_schema.quant_tensor(raw_w, w_schema, torch.bfloat16).items()
        if val is not None and val.numel() > 0
    }
    if key == kFp8StaticTensorSym:
        params["input_scale"] = torch.tensor([0.25], device="cuda")
    elif key == kNvfp4Dynamic:
        params["input_scale_2"] = torch.tensor([1 / 740.0], device="cuda")
    for name, val in params.items():
        layer.register_parameter(name, torch.nn.Parameter(val, requires_grad=False))
    fwd = prepare_humming_linear(
        layer,
        w_cfg,
        input_schema=quant_key_to_input_schema(key),
        allow_input_schema_fallback=False,
        hadamard_block_size=hadamard_block_size,
    )
    return layer, fwd


@requires_humming
@pytest.mark.parametrize("key", HUMMING_KEYS)
def test_humming_prequantized_nd_input_matches_unfused(default_vllm_config, key):
    block_scaled = key in (kMxfp8Dynamic, kNvfp4Dynamic)
    layout = ScaleLayout.ROW_MAJOR if block_scaled else None
    import vllm._custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    # k=192 exercises Humming's K-padding (`pad_k_to_multiple=128` -> 256) and
    # 4-byte group-scale tail padding (192/32=6); k=5120 exercises a production
    # hidden size with a non-unit NVFP4 global scale.
    k = 5120 if key == kNvfp4Dynamic else 192
    layer, fwd = _humming_linear(key, k)
    assert get_input_quant_key(layer, layout) == key
    # Producers that do not write the consumer's scale layout never see the key.
    assert block_scaled == (get_input_quant_key(layer) is None)

    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(2, 5, k, generator=g, device="cuda", dtype=torch.bfloat16)
    x_2d = x.flatten(0, 1)
    if key == kFp8StaticTensorSym:
        x_q, x_s = QuantFP8(static=True, group_shape=GroupShape.PER_TENSOR)(
            x_2d, layer.input_scale
        )
    elif key == kFp8DynamicTokenSym:
        x_q, x_s = QuantFP8(static=False, group_shape=GroupShape.PER_TOKEN)(x_2d)
    elif key == kInt8DynamicTokenSym:
        x_q, x_s, _ = ops.scaled_int8_quant(x_2d, None, None, symmetric=True)
    elif key == kMxfp8Dynamic:
        x_q, x_s = mxfp8_e4m3_quantize(x_2d)
    else:
        x_q, x_s = ops.scaled_fp4_quant(
            x_2d, layer.input_global_scale_inv, is_sf_swizzled_layout=False
        )
    qa = QuantizedActivation(
        data=x_q.view(*x.shape[:-1], -1),
        scale=x_s if key == kFp8StaticTensorSym else x_s.view(*x.shape[:-1], -1),
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=key,
        scale_layout=layout,
    )

    fused = fwd(qa, skip_bias_add=True)
    unfused = fwd(x, skip_bias_add=True)
    assert fused.shape == (*x.shape[:-1], 128)
    if key in (kFp8StaticTensorSym, kMxfp8Dynamic):
        # Power-of-2 scales round identically in both quantizers.
        torch.testing.assert_close(fused, unfused, atol=0, rtol=0)
    else:
        # Standalone vs Humming quantizers differ at rounding boundaries
        # (`x / scale` vs `x * inv_scale`, and `cvt.rn` vs upward-rounded E4M3).
        tol = 0.12 if key == kNvfp4Dynamic else 1e-2
        rel = (fused.float() - unfused.float()).norm() / unfused.float().norm()
        assert rel < tol


@requires_humming
def test_humming_hadamard_hides_input_quant_key(default_vllm_config):
    layer, fwd = _humming_linear(kNvfp4Dynamic, 128, hadamard_block_size=16)
    assert fwd.hadamard_block_size == 16
    assert get_input_quant_key(layer, ScaleLayout.ROW_MAJOR) is None
    assert get_input_quant_key(layer) is None
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    assert isinstance(maybe_fused_act_quant(SiluAndMul(), x, layer), torch.Tensor)


HUMMING_ACT_FNS = [
    pytest.param(lambda: SiluAndMul(), True, id="silu_and_mul"),
    pytest.param(lambda: SiluAndMulWithClamp(3.0), True, id="silu_clamp"),
    pytest.param(lambda: SiluAndMulWithClamp(3.0, 1.702, 1.0), True, id="swigluoai"),
    pytest.param(lambda: SituAndMul(1.5, 2.0), True, id="situ"),
    pytest.param(lambda: SwigluStepAndMul(), True, id="swiglustep"),
    pytest.param(lambda: GeluAndMul(), True, id="gelu_and_mul"),
    pytest.param(lambda: GeluAndMul("tanh"), True, id="gelu_tanh_and_mul"),
    pytest.param(lambda: get_act_fn("silu"), False, id="silu"),
    pytest.param(lambda: get_act_fn("gelu"), False, id="gelu"),
    pytest.param(lambda: get_act_fn("gelu_pytorch_tanh"), False, id="gelu_tanh"),
    pytest.param(lambda: get_act_fn("relu2"), False, id="relu2"),
]


def _assert_fuses_like_humming_quantizer(act_fn, gated: bool, key, k: int):
    """The fused kernel must give what Humming's own quantizer gives for the
    unrounded fp32 activation, and the linear must consume it."""
    from vllm.utils.humming import may_process_input

    layer, fwd = _humming_linear(key, k)
    g = torch.Generator(device="cuda").manual_seed(1)
    width = 2 * k if gated else k
    x = 2 * torch.randn(3, 5, width, generator=g, device="cuda", dtype=torch.bfloat16)
    fused = maybe_humming_act_quant(act_fn, x, layer)
    assert isinstance(fused, QuantizedActivation)
    # Models reach it through maybe_fused_act_quant.
    assert isinstance(maybe_fused_act_quant(act_fn, x, layer), QuantizedActivation)
    assert fused.orig_shape == (3, 5, k) and fused.quant_key == key

    native = getattr(act_fn, "forward_native", act_fn)
    static_scale = (
        fwd.tensors["input_scale_2"] if key == kNvfp4Dynamic else fwd.input_scale
    )
    data, group_scale, token_scale = may_process_input(
        fwd.layer_config,
        native(x.flatten(0, 1).float()),
        token_scales=static_scale,
    )
    flat = fused.flatten()
    # The fused expressions use fast exp/division: allow rare neighboring codes.
    codes, ref_codes = (t.contiguous().view(torch.uint8) for t in (flat.data, data))
    assert (codes != ref_codes).float().mean() <= 1e-3
    if group_scale is not None:
        mismatch = flat.scale != group_scale.view(torch.uint8)
        assert mismatch.float().mean() <= 1e-3
    else:
        torch.testing.assert_close(flat.scale, token_scale, rtol=1e-5, atol=0)

    out = fwd(fused, skip_bias_add=True)
    ref_out = fwd(native(x.float()).to(x.dtype), skip_bias_add=True)
    assert out.shape == (3, 5, 128)
    rel = (out.float() - ref_out.float()).norm() / ref_out.float().norm()
    assert rel < 0.04


@requires_humming
@pytest.mark.parametrize("key", HUMMING_KEYS)
def test_humming_act_quant_covers_each_input_quant(default_vllm_config, key):
    # k=192 leaves a partial int32 word of MXFP8 scales.
    _assert_fuses_like_humming_quantizer(SiluAndMul(), True, key, 192)


@requires_humming
@pytest.mark.parametrize(("make_act_fn", "gated"), HUMMING_ACT_FNS)
def test_humming_act_quant_covers_each_activation(
    default_vllm_config, make_act_fn, gated
):
    _assert_fuses_like_humming_quantizer(
        make_act_fn(), gated, kFp8DynamicTokenSym, 3072
    )


@requires_humming
def test_humming_act_quant_falls_back(default_vllm_config):
    layer, _ = _humming_linear(kFp8DynamicTokenSym, 192)
    x = torch.randn(4, 384, device="cuda", dtype=torch.bfloat16)
    # No matching expression: a different clamp limit, and an unmapped type.
    for act_fn in (SwigluStepAndMul(limit=3.0), MulAndSilu()):
        assert isinstance(maybe_fused_act_quant(act_fn, x, layer), torch.Tensor)
    # LoRA needs the unquantized activation.
    layer.requires_unquantized_input = True
    assert isinstance(maybe_fused_act_quant(SiluAndMul(), x, layer), torch.Tensor)


def test_supporting_backend_declares_consume_via_helper():
    helper_names = NvFp4LinearKernel.prepare_input.__code__.co_names
    assert "as_quantized_activation" in helper_names
    for cls in SUPPORTING:
        names = _resolved_apply_weights(cls).__code__.co_names
        assert {"as_quantized_activation", "prepare_input"} & set(names), cls.__name__


def test_bridge_marks_supporting_and_skips_others():
    supported = _probe(FlashInferCutlassNvFp4LinearKernel)
    layer = torch.nn.Module()
    expose_input_quant_key(layer, supported)
    assert get_input_quant_key(layer) == kNvfp4Dynamic

    unsupported = _probe(FlashInferTrtllmNvFp4LinearKernel)
    assert unsupported.input_quant_key() is None
    layer = torch.nn.Module()
    expose_input_quant_key(layer, unsupported)
    assert get_input_quant_key(layer) is None


@pytest.mark.parametrize("pre_processed", [False, True])
@pytest.mark.parametrize("cls", [XPUMxFp8LinearKernel, EmulationMxfp8LinearKernel])
@pytest.mark.parametrize("method_cls", [Mxfp8OnlineLinearMethod, INCMxfp8LinearScheme])
def test_mxfp8_linear_methods_expose_input_quant_key(
    monkeypatch, method_cls, cls, pre_processed
):
    monkeypatch.setattr(cls, "process_weights_after_loading", lambda *_: None)
    monkeypatch.setattr(cls, "supports_pre_processed_weights", True, raising=False)
    module = sys.modules[method_cls.__module__]
    monkeypatch.setattr(module, "is_weights_pre_processed", lambda: pre_processed)
    monkeypatch.setattr(
        module, "mxfp8_e4m3_quantize", _mxfp8_e4m3_quantize_torch, raising=False
    )
    method = method_cls.__new__(method_cls)
    method.requantization_source = None
    method.requantization_source_parameters = {}
    method.kernel = _probe(cls)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(torch.randn(16, 64), requires_grad=False)
    method.process_weights_after_loading(layer)
    assert get_input_quant_key(layer) == method.kernel.input_quant_key()
    if method.kernel.input_quant_key() is not None:
        assert get_input_scale_layout(layer) == method.kernel.input_scale_layout()


def test_as_quantized_activation_validates_key():
    qa = QuantizedActivation(
        data=torch.zeros(2, 4, dtype=current_platform.fp8_dtype()),
        scale=torch.tensor(1.0),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size([2, 4]),
        quant_key=kFp8StaticTensorSym,
    )
    with pytest.raises(AssertionError):
        as_quantized_activation(qa, kNvfp4Dynamic)
    with pytest.raises(AssertionError):
        as_quantized_activation(qa, None)
    assert as_quantized_activation(torch.zeros(2, 4), kFp8StaticTensorSym) is None
    assert as_quantized_activation(qa, kFp8StaticTensorSym) is qa
    for key in (kNvfp4Dynamic, kMxfp8Dynamic):
        swizzled = replace(qa, quant_key=key)
        with pytest.raises(AssertionError):
            as_quantized_activation(swizzled, key, ScaleLayout.ROW_MAJOR)
        row_major = replace(swizzled, scale_layout=ScaleLayout.ROW_MAJOR)
        with pytest.raises(AssertionError):
            as_quantized_activation(row_major, key)
        assert as_quantized_activation(row_major, key, ScaleLayout.ROW_MAJOR)


@pytest.mark.parametrize("batch_invariant", [False, True])
@pytest.mark.parametrize(
    "online, kernel_cls, expected",
    [
        (False, CutlassFp8LinearKernel, kFp8DynamicTokenSym),
        (True, CutlassFp8LinearKernel, kFp8DynamicTokenSym),
        (False, MarlinFp8LinearKernel, None),
    ],
)
def test_fp8_preprocessed_input_quant_key(
    default_vllm_config, monkeypatch, batch_invariant, online, kernel_cls, expected
):
    from vllm.model_executor.layers.quantization.online.fp8 import (
        Fp8PerTensorOnlineLinearMethod,
    )
    from vllm.model_executor.utils import weights_already_processed

    default_vllm_config.model_config = create_test_model_config()
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", str(int(batch_invariant)))
    method = (
        Fp8PerTensorOnlineLinearMethod() if online else Fp8LinearMethod(Fp8Config())
    )
    method.fp8_linear = _probe(kernel_cls)
    method.fp8_linear.config.activation_quant_key = kFp8DynamicTokenSym
    method.use_marlin = kernel_cls is MarlinFp8LinearKernel
    layer = torch.nn.Module()
    with weights_already_processed():
        method.process_weights_after_loading(layer)
    assert get_input_quant_key(layer) == expected


@pytest.mark.parametrize("batch_invariant", [False, True])
def test_fp8_static_input_quant_key(default_vllm_config, monkeypatch, batch_invariant):
    default_vllm_config.model_config = create_test_model_config()
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", str(int(batch_invariant)))
    method = Fp8LinearMethod(Fp8Config(activation_scheme="static"))
    method.fp8_linear = _probe(PerTensorTorchFp8LinearKernel)
    layer = torch.nn.Module()
    layer.logical_widths = [16]
    layer.weight = torch.zeros(16, 16, dtype=torch.float8_e4m3fn)
    layer.weight_scale = torch.ones(())
    layer.input_scale = torch.ones(())
    method.process_weights_after_loading(layer)
    # This backend falls back to a BF16 linear in batch-invariant mode.
    expected = None if batch_invariant else kFp8StaticTensorSym
    assert get_input_quant_key(layer) == expected


def test_silu_and_mul_static_fp8_falls_back_on_cpu(default_vllm_config):
    default_vllm_config.compilation_config.custom_ops = ["none"]
    act_fn = SiluAndMul(compile_native=False)
    linear = torch.nn.Module()
    linear.input_scale = torch.ones((), device="cpu")
    expose_input_quant_key(linear, _probe(PerTensorTorchFp8LinearKernel))
    x = torch.randn(4, 16, dtype=torch.bfloat16, device="cpu")
    torch.testing.assert_close(maybe_fused_act_quant(act_fn, x, linear), act_fn(x))
