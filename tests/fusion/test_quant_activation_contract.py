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
from vllm.model_executor.kernels.linear.nvfp4.hybrid import NvFp4HybridLinearKernel
from vllm.model_executor.kernels.linear.nvfp4.pytorch import TorchNvFp4LinearKernel
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    as_quantized_activation,
    expose_input_quant_key,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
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
    NvFp4HybridLinearKernel,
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


def test_unquantized_rows_ride_along_and_gate_producers(monkeypatch):
    """A consumer with needs_unquantized_rows gets the unquantized rows with a
    QuantizedActivation; producers without a dual variant hand it the plain
    activation instead of a QuantizedActivation without them."""
    from vllm.model_executor.layers.fusion import fused_act_quant
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
        needs_unquantized_rows,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Dynamic,
    )

    y = torch.arange(24.0).view(1, 3, 8)
    qa = QuantizedActivation(
        torch.zeros(1, 3, 4, dtype=torch.uint8),
        torch.zeros(128, 4),
        torch.bfloat16,
        y.shape,
        kNvfp4Dynamic,
        unquantized=y,
    )
    flat = qa.flatten()
    assert flat.unquantized.shape == (3, 8) and flat.data.shape == (3, 4)
    assert torch.equal(flat.unquantized, y.view(3, 8))
    assert (
        QuantizedActivation(
            qa.data, qa.scale, qa.orig_dtype, qa.orig_shape, qa.quant_key
        )
        .flatten()
        .unquantized
        is None
    )

    class Act(torch.nn.Module):
        def forward(self, x):
            return x * 2

    linear = torch.nn.Module()
    linear._input_quant_key = kNvfp4Dynamic
    produced = QuantizedActivation(
        qa.data, qa.scale, qa.orig_dtype, qa.orig_shape, kNvfp4Dynamic
    )
    monkeypatch.setitem(
        fused_act_quant._FUSED_ACT_QUANT, (Act, kNvfp4Dynamic), lambda x, lin: produced
    )
    x = torch.ones(2, 8)
    assert fused_act_quant.maybe_fused_act_quant(Act(), x, linear) is produced
    linear.needs_unquantized_rows = True
    assert needs_unquantized_rows(linear)
    plain = fused_act_quant.maybe_fused_act_quant(Act(), x, linear)
    assert torch.equal(plain, x * 2)
    monkeypatch.setitem(
        fused_act_quant._FUSED_ACT_QUANT_DUAL,
        (Act, kNvfp4Dynamic),
        lambda act_fn, x, lin: qa,
    )
    assert fused_act_quant.maybe_fused_act_quant(Act(), x, linear) is qa


def test_input_quant_key_for_step_is_asked_per_call():
    from vllm.model_executor.layers.fusion.quant_activation import get_input_quant_key
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Dynamic,
    )

    layer = torch.nn.Module()
    keys = [None, kNvfp4Dynamic]
    layer.input_quant_key_for_step = lambda: keys.pop(0)
    assert get_input_quant_key(layer) is None
    assert get_input_quant_key(layer) == kNvfp4Dynamic
    layer.requires_unquantized_input = True
    assert get_input_quant_key(layer) is None
