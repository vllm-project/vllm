# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP6-activation dense linear layers on aiter's FlyDSL MX GEMM (gfx950).

One implementation behind three kernel classes, one per weight-format registry
(`MxFp4LinearKernel`, `MxFp6LinearKernel`, `Mxfp8LinearKernel`):

    weights MXFP4 / MXFP6 E2M3 / MXFP6 E3M2 / MXFP8   x   activations MXFP6 E2M3 /
    MXFP6 E3M2 (any weight), or MXFP8 E4M3 (MXFP6 weights).

At least one operand is MXFP6; pairs with no MXFP6 keep their own kernels. The
weight and activation formats are independent and come from the checkpoint's
quantization config (or `--quantization-config.linear.activation`). The
activation is quantized inside the kernel (scale = 2^ceil(log2(amax / fmt_max)),
round to nearest even) and the products run on the matrix instruction of the
wider operand format, not on bf16.

The aiter side is `aiter.ops.flydsl.mxfp6_linear` (`mx_linear_supported`,
`prepare_mx_linear_weight`, `flydsl_mx_linear`), imported lazily; without it
`is_supported()` is False and kernel selection moves on.
"""

import functools

import torch

import vllm.envs as envs
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
    kMxfp6E2M3Dynamic,
    kMxfp6E2M3Static,
    kMxfp6E3M2Dynamic,
    kMxfp6E3M2Static,
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform

from ..mxfp4.base import MxFp4LinearKernel, MxFp4LinearLayerConfig
from ..mxfp8.Mxfp8LinearKernel import Mxfp8LinearKernel, Mxfp8LinearLayerConfig
from .base import MxFp6LinearKernel, MxFp6LinearLayerConfig

_WEIGHT_FMT: dict[QuantKey, str] = {
    kMxfp4Static: "e2m1",
    kMxfp6E2M3Static: "e2m3",
    kMxfp6E3M2Static: "e3m2",
    kMxfp8Static: "e4m3",
}
_ACTIVATION_FMT: dict[QuantKey, str] = {
    kMxfp6E2M3Dynamic: "e2m3",
    kMxfp6E3M2Dynamic: "e3m2",
    kMxfp8Dynamic: "e4m3",
}


@functools.cache
def _flydsl_mx_linear():
    """Aiter's dense MX GEMM module, or why it is unusable (a str)."""
    if not (current_platform.is_rocm() and current_platform.supports_mx()):
        return "it needs an AMD gfx950 GPU"
    try:
        from aiter.ops.flydsl import mxfp6_linear
    except Exception as e:  # ImportError, or a failing FlyDSL import
        return f"the installed aiter has no aiter.ops.flydsl.mxfp6_linear: {e}"
    return mxfp6_linear


def flydsl_mx_linear_formats(
    weight_key: QuantKey | None, activation_key: QuantKey | None
) -> tuple[str, str] | None:
    """(weight, activation) format names when this kernel computes the pair: an
    MX weight and an MX activation, at least one of them MXFP6, that aiter
    supports; else None."""
    w_fmt, a_fmt = _WEIGHT_FMT.get(weight_key), _ACTIVATION_FMT.get(activation_key)
    if w_fmt is None or a_fmt is None:
        return None
    if "e2m3" not in (w_fmt, a_fmt) and "e3m2" not in (w_fmt, a_fmt):
        return None
    mod = _flydsl_mx_linear()
    if isinstance(mod, str) or not mod.mx_linear_supported(w_fmt, a_fmt):
        return None
    return w_fmt, a_fmt


class FlyDSLMxLinearMixin:
    """Load-time weight preparation and the GEMM call, shared by the classes."""

    w_fmt: str
    a_fmt: str
    _prepared = None

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        mod = _flydsl_mx_linear()
        if isinstance(mod, str):
            return False, mod
        if envs.VLLM_BATCH_INVARIANT:
            return False, "the tuned GEMM is not batch invariant"
        return True, None

    @classmethod
    def _check(
        cls, weight_key: QuantKey, activation_key: QuantKey | None
    ) -> tuple[bool, str | None]:
        if flydsl_mx_linear_formats(weight_key, activation_key) is None:
            return False, (
                f"aiter has no FlyDSL MX GEMM for {weight_key} x {activation_key}"
            )
        # The GEMM writes bf16.
        if torch.get_default_dtype() != torch.bfloat16:
            return False, "requires a bf16 model"
        return True, None

    def _set_formats(self, weight_key: QuantKey, activation_key: QuantKey | None):
        fmts = flydsl_mx_linear_formats(weight_key, activation_key)
        assert fmts is not None
        self.w_fmt, self.a_fmt = fmts

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        mod = _flydsl_mx_linear()
        weight, scale = layer.weight.data, layer.weight_scale.data
        if self.w_fmt == "e4m3":
            # MXFP8 scales may be stored padded.
            weight = weight.view(torch.float8_e4m3fn)
            scale = scale[: weight.shape[0], : weight.shape[1] // 32]
        self._prepared = mod.prepare_mx_linear_weight(
            weight,
            scale.view(torch.uint8),
            w_fmt=self.w_fmt,
            a_fmt=self.a_fmt,
        )
        if self.w_fmt == "e4m3":
            # MXFP8 weights stay: MiniMax-M3's fused paths read them directly.
            return
        # The prepared weight owns the data now: keep shape-only views on
        # 1-element storage (the layer reads its sizes from them).
        for name in ("weight", "weight_scale"):
            p = getattr(layer, name)
            stub = torch.empty(1, dtype=p.dtype, device=p.device).as_strided(
                p.shape, (0,) * p.dim()
            )
            replace_parameter(layer, name, stub)
        torch.accelerator.empty_cache()

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mod = _flydsl_mx_linear()
        x2d = x.reshape(-1, x.shape[-1])
        y = mod.flydsl_mx_linear(
            x2d.contiguous(), self._prepared, bias=bias, out_dtype=x.dtype
        )
        return y.reshape(*x.shape[:-1], y.shape[-1])


class AiterFlyDSLMxfp4LinearKernel(FlyDSLMxLinearMixin, MxFp4LinearKernel):
    """MXFP4 weights x MXFP6 activations (W4A6)."""

    def __init__(self, config: MxFp4LinearLayerConfig) -> None:
        super().__init__(config)
        self._set_formats(kMxfp4Static, config.activation_quant_key)

    @classmethod
    def _supports_quant_scheme(
        cls, weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return weight_key == kMxfp4Static and activation_key in (
            kMxfp6E2M3Dynamic,
            kMxfp6E3M2Dynamic,
        )

    @classmethod
    def can_implement(cls, config: MxFp4LinearLayerConfig) -> tuple[bool, str | None]:
        return cls._check(kMxfp4Static, config.activation_quant_key)


class AiterFlyDSLMxfp6LinearKernel(FlyDSLMxLinearMixin, MxFp6LinearKernel):
    """MXFP6 weights x MXFP6 or MXFP8 activations (W6A6, W6A8)."""

    def __init__(self, config: MxFp6LinearLayerConfig) -> None:
        super().__init__(config)
        self._set_formats(config.weight_quant_key, config.activation_quant_key)

    @classmethod
    def can_implement(cls, config: MxFp6LinearLayerConfig) -> tuple[bool, str | None]:
        return cls._check(config.weight_quant_key, config.activation_quant_key)


class AiterFlyDSLMxfp8Fp6LinearKernel(FlyDSLMxLinearMixin, Mxfp8LinearKernel):
    """MXFP8 weights x MXFP6 activations (W8A6). MXFP8 x MXFP8 has its own kernels."""

    def __init__(self, config: Mxfp8LinearLayerConfig) -> None:
        super().__init__(config)
        self._set_formats(kMxfp8Static, config.activation_quant_key)

    @classmethod
    def _supports_quant_scheme(
        cls, weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return weight_key == kMxfp8Static and activation_key in (
            kMxfp6E2M3Dynamic,
            kMxfp6E3M2Dynamic,
        )

    @classmethod
    def can_implement(cls, config: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        if config.bmm_batch_size is not None:
            return False, "batched GEMM is not supported"
        return cls._check(kMxfp8Static, config.activation_quant_key)
