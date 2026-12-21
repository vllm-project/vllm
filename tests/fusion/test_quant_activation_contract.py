# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract tests for the QuantizedActivation linear-kernel integration."""

import pytest
import torch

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
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    as_quantized_activation,
    expose_input_quant_key,
    get_input_quant_key,
)
from vllm.model_executor.layers.linear import apply_flattened
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    kFp8Dynamic128Sym,
    kFp8DynamicTensorSym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kInt8DynamicTokenSym,
    kNvfp4Dynamic,
)
from vllm.platforms import current_platform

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


@pytest.mark.parametrize("batch,seq", [(0, 3), (2, 0), (2, 3)])
@pytest.mark.parametrize("prequantized", [False, True])
def test_apply_flattened_preserves_leading_dims(
    batch: int, seq: int, prequantized: bool
):
    """An empty batch or sequence still has a known projection width."""
    data = torch.arange(batch * seq * 4, dtype=torch.int8).view(batch, seq, 4)
    scale = torch.full((batch, seq, 1), 0.5)
    x = data * scale
    weight = torch.ones(4, 7)

    def project(activation: torch.Tensor | QuantizedActivation) -> torch.Tensor:
        if isinstance(activation, QuantizedActivation):
            assert activation.scale.shape == (batch * seq, 1)
            activation = activation.data * activation.scale
        assert activation.shape == (batch * seq, 4)
        return activation @ weight

    if prequantized:
        qa = QuantizedActivation(data, scale, x.dtype, x.shape, kInt8DynamicTokenSym)
        actual = apply_flattened(project, qa)
    else:
        actual = apply_flattened(project, x)
    assert torch.equal(actual, x @ weight)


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
