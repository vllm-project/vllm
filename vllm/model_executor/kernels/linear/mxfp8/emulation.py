# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
from types import ModuleType

import torch

from vllm import envs
from vllm.config import CompilationMode, get_current_vllm_config_or_none
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_SCALE_DTYPE,
    dequant_mxfp8_to_bf16,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.model_executor.utils import refill_derived, replace_parameter

from .Mxfp8LinearKernel import Mxfp8LinearKernel, Mxfp8LinearLayerConfig


@functools.cache
def _gemm_small_m_op() -> ModuleType | None:
    """AITER's BF16 GEMM of up to 16 rows on MI300X, None if absent or off."""
    from vllm._aiter_ops import rocm_aiter_ops

    if envs.VLLM_BATCH_INVARIANT or not rocm_aiter_ops.is_linear_enabled():
        return None
    from vllm.platforms.rocm import on_mi300x

    if not on_mi300x():
        return None
    try:
        from aiter.ops.asm import gemm_bf16_small_m
    except ImportError:
        return None
    return gemm_bf16_small_m


class EmulationMxfp8LinearKernel(Mxfp8LinearKernel):
    """Software emulation fallback for MXFP8 (dequant to BF16)."""

    backend = "emulation"

    supports_pre_processed_weights = True

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        return None

    @classmethod
    def _supports_quant_scheme(
        cls, weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        # Retain the existing A16 fallback for W8A8 checkpoints.
        return weight_key == kMxfp8Static and activation_key in (None, kMxfp8Dynamic)

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        return True, None

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data  # [N, K]
        N, K = weight.shape
        scale_k = K // MXFP8_BLOCK_SIZE

        weight_scale = layer.weight_scale.data[:N, :scale_k].contiguous()

        # Dequantize MXFP8 -> BF16 ONCE here, at load time, so apply_weights runs
        # a plain BF16 linear with no per-step dequant -- i.e. run as if from a
        # BF16 checkpoint. The 1-byte MXFP8 weight is replaced by BF16 (2x its
        # size, but linear weights are small vs the MoE experts); the tiny E8M0
        # scale is kept for the dtype/ndim asserts but is otherwise unused.
        # Opt out (VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD=0) to keep the MXFP8
        # weight and dequant per-step in apply_weights instead.
        import vllm.envs as envs

        if envs.VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD:
            weight = dequant_mxfp8_to_bf16(weight.contiguous(), weight_scale)
        replace_parameter(layer, "weight", weight.contiguous())
        replace_parameter(layer, "weight_scale", weight_scale)
        # A compiled model never calls AITER's kernels, so it keeps no copy for them.
        config = get_current_vllm_config_or_none()
        compiled = config and config.compilation_config.mode != CompilationMode.NONE
        op = None if compiled else _gemm_small_m_op()
        packed = op and op.gemm_bf16_small_m_pack(layer.weight.data)
        refill_derived(layer, "_small_m_weight", packed)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight = layer.weight
        # Load-time dequant path: weights are already BF16/FP16 (>= 2-byte), so
        # run a plain linear -- no per-step dequant. (MXFP8 weights are 1-byte.)
        if weight.element_size() >= 2:
            if weight.dtype != x.dtype:  # F.linear requires them to match.
                weight = weight.to(x.dtype)
            elif (
                (packed := getattr(layer, "_small_m_weight", None)) is not None
                and 0 < x.shape[0] <= 16
                and x.dim() == 2
                and x.is_contiguous()
                and bias is None
                and not torch.compiler.is_compiling()
                and (op := _gemm_small_m_op()) is not None
            ):
                return op.gemm_bf16_small_m(x, packed, weight.shape[0])
            return torch.nn.functional.linear(x, weight, bias)

        # Fallback: weights still in MXFP8 -- dequant on the fly (other archs /
        # if a future caller skips the load-time conversion above).
        weight_scale = layer.weight_scale
        if weight_scale.dtype != MXFP8_SCALE_DTYPE:
            raise ValueError(
                f"Emulation backend requires {MXFP8_SCALE_DTYPE} "
                f"weight_scale dtype, got {weight_scale.dtype}."
            )
        if weight_scale.ndim != 2:
            raise ValueError(
                f"Emulation backend requires 2D weight_scale, "
                f"got {weight_scale.ndim}D. "
                f"Ensure process_weights_after_loading was called."
            )

        # Cast to x's dtype: dequant yields BF16, but F.linear needs both operands
        # to match (e.g. an FP16 model). No-op when x is already BF16.
        weight_bf16 = dequant_mxfp8_to_bf16(weight, weight_scale).to(x.dtype)
        output = torch.nn.functional.linear(x, weight_bf16, bias)
        return output.to(x.dtype)
