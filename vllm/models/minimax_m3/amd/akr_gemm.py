# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3.1's dense MXFP8 linears on `amd_kernels.gemm.mxfp8_common` (the
`gemm` route): locally binds `AkrMxfp8LinearKernel` onto marked model layers
without registering in vLLM's global MXFP8 kernel table."""

import torch

from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
    Mxfp8LinearKernel,
    Mxfp8LinearLayerConfig,
)
from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
    RocmDotScaledMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.requantization_source import (
    FakeMxFp8LinearKernel,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    as_quantized_activation,
    expose_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.minimax_m3.amd import akr_config

logger = init_logger(__name__)


def _gemm():
    from amd_kernels.gemm.mxfp8_common import gemm

    return gemm


def is_akr_layer(layer: torch.nn.Module) -> bool:
    return bool(getattr(layer, "_akr_mxfp8", False))


def akr_codes(q: torch.Tensor, s: torch.Tensor, rows: int, k: int):
    """amd_kernels' MXFP8 codes of a [rows, k] bf16 activation, in the layout its
    consumer GEMM reads (only `AkrMxfp8LinearKernel` reads them)."""
    return QuantizedActivation(
        q, s, torch.bfloat16, torch.Size((rows, k)), kMxfp8Dynamic
    )


def mark_akr_linear(layer: torch.nn.Module | None) -> bool:
    """Switch `layer` (one of the M3 model's own MXFP8 linears, before weights
    load) to `AkrMxfp8LinearKernel`; returns whether it switched."""
    if layer is None or not akr_config.on("gemm"):
        return False
    # Quark keeps the kernel on the layer's scheme, ModelOpt on the method.
    scheme = getattr(layer, "scheme", None)
    if scheme is not None and hasattr(scheme, "ocp_mx_linear"):
        holder, attr = scheme, "ocp_mx_linear"
    else:
        qm = getattr(layer, "quant_method", None)
        if qm is None or not hasattr(qm, "kernel"):
            return False
        holder, attr = qm, "kernel"
    prev = getattr(holder, attr, None)
    if not isinstance(prev, Mxfp8LinearKernel):
        return False
    # A requantization source only dequantizes weights. Its placeholder
    # has no config and must not be replaced by a compute kernel.
    if isinstance(prev, FakeMxFp8LinearKernel):
        return False
    ok, _ = AkrMxfp8LinearKernel.is_supported()
    if not ok:
        return False
    ok, _ = AkrMxfp8LinearKernel.can_implement(prev.config)
    if not ok:
        return False
    kernel = AkrMxfp8LinearKernel(prev.config)
    setattr(holder, attr, kernel)
    expose_input_quant_key(layer, kernel)
    layer._akr_mxfp8 = True
    return True


class AkrMxfp8LinearKernel(RocmDotScaledMxfp8LinearKernel):
    """Model-local ROCm MXFP8 linear kernel backed by `amd_kernels`."""

    # the weights are shuffled at load; already-processed weights must not be
    supports_pre_processed_weights = False

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not akr_config.on("gemm"):
            return False, "the amd_kernels gemm route is off"
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
        if cfg is not None and cfg.kernel_config.monokernel:
            return False, "the mono decode path (--monokernel) owns the layers"
        return super().is_supported(compute_capability)

    @classmethod
    def can_implement(cls, config: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        if config.bmm_batch_size is not None:
            return False, "no batched MXFP8"
        weight_shape = tuple(config.weight_shape)
        if weight_shape not in _gemm().tuned_shapes(torch.bfloat16):
            return False, f"amd_kernels has no tuned rows for {weight_shape}"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        if not is_akr_layer(layer):
            return
        G = _gemm()
        # the model plans its fused norms on the marks: a layer cannot fall back now
        if not G.preshuffle_mxfp8_weight_(layer.weight.data, layer.weight_scale.data):
            raise ValueError(
                "amd_kernels gemm: unexpected MXFP8 weight layout "
                f"{tuple(layer.weight.shape)} / {tuple(layer.weight_scale.shape)} "
                "(a block32 checkpoint?); disable the gemm route"
            )
        logger.info_once(
            "Using amd_kernels MXFP8 GEMMs for the M3 dense linears (amd_kernels gemm)"
        )
        # compile at load
        G.warmup_mxfp8_gemm_weight(
            layer.weight, layer.weight_scale, _max_num_tokens(), torch.bfloat16
        )

    @staticmethod
    def supports_quantized_input(layer: torch.nn.Module) -> bool:
        # a switched layer reads amd_kernels' codes only (akr_codes), never the
        # stock norm's row-major ones
        if is_akr_layer(layer):
            return False
        return RocmDotScaledMxfp8LinearKernel.supports_quantized_input(layer)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not is_akr_layer(layer):
            return super().apply_weights(layer, x, bias)
        G = _gemm()
        w, ws = layer.weight, layer.weight_scale
        n, k = w.shape
        qa = as_quantized_activation(x, self.input_quant_key())
        if qa is not None:  # akr_codes
            lead = qa.orig_shape[:-1]
            out = G.mxfp8_gemm_prequant(
                qa.data, qa.scale, w, ws, qa.orig_dtype, lead.numel()
            )
        else:
            assert isinstance(x, torch.Tensor)
            lead = x.shape[:-1]
            out = G.mxfp8_linear(x.reshape(-1, k), w, ws, x.dtype)
        assert bias is None  # the M3 linears have none
        return out.reshape(*lead, n)


def _max_num_tokens() -> int:
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    return 32768 if config is None else config.scheduler_config.max_num_batched_tokens
