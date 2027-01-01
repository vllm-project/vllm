# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    LinearBase,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.models.common.ops.sequence_parallel import sp_reduce_scatter
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_deepsymm

from . import deep_symm
from .collective_gemm import row_parallel_bias

logger = init_logger(__name__)


class GemmRs:
    """Row-parallel GEMM followed by a reduce-scatter; works for any quant
    method. The GEMM goes through the linear's quant method, so the linear's
    own all-reduce is skipped. Subclasses fuse the GEMM with the reduce-scatter
    by overriding `_can_fuse` and `_fused`; `__call__` falls back to `_unfused`
    when `_can_fuse` is false."""

    def __init__(self, linear: LinearBase):
        self.linear = linear

    @classmethod
    def can_implement(cls, linear: LinearBase) -> tuple[bool, str]:
        if isinstance(linear, RowParallelLinear) and linear.input_is_parallel:
            return True, ""
        return False, "requires a RowParallelLinear with input_is_parallel"

    def _can_fuse(self, x: torch.Tensor) -> bool:
        """Whether `_fused` applies to this input; the base has no fused path."""
        return False

    def _fused(self, x: torch.Tensor) -> torch.Tensor:
        """The fused GEMM + reduce-scatter; the base has none."""
        raise NotImplementedError

    def _unfused(self, x: torch.Tensor) -> torch.Tensor:
        """The GEMM, then a reduce-scatter; the fallback for any input."""
        # As in `RowParallelLinear.forward`: only rank 0 adds the bias.
        linear = self.linear
        bias = row_parallel_bias(linear)
        return sp_reduce_scatter(linear.quant_method.apply(linear, x, bias=bias))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self._fused(x) if self._can_fuse(x) else self._unfused(x)


class DeepSymmBF16GemmRs(GemmRs):
    """BF16 GEMM fused with reduce-scatter via `deep_symm.async_tp`."""

    @classmethod
    def can_implement(cls, linear: LinearBase) -> tuple[bool, str]:
        ok, reason = super().can_implement(linear)
        if not ok:
            return False, reason
        if not has_deepsymm():
            return False, "deep_symm is not installed"
        if type(linear.quant_method) is not UnquantizedLinearMethod:
            return False, "requires an unquantized linear"
        return True, ""

    def _can_fuse(self, x: torch.Tensor) -> bool:
        tp_size = get_tensor_model_parallel_world_size()
        weight = self.linear.weight
        return (
            x.shape[0] // tp_size >= deep_symm.MIN_TOKENS_PER_RANK
            and x.dtype == weight.dtype == torch.bfloat16
            and weight.ndim == 2
            and not current_platform.is_current_stream_capturing()
        )

    def _fused(self, x: torch.Tensor) -> torch.Tensor:
        return deep_symm.bf16_gemm_reduce_scatter(self.linear, x)


class DeepSymmQuantGemmRs(GemmRs):
    """FP8 / Block-FP8 / MXFP8 / MXFP4 GEMM fused with reduce-scatter via
    `deep_symm.async_tp.fused_scaled_matmul_v2_reduce_scatter`."""

    @classmethod
    def can_implement(cls, linear: LinearBase) -> tuple[bool, str]:
        ok, reason = super().can_implement(linear)
        if not ok:
            return False, reason
        if not has_deepsymm():
            return False, "deep_symm is not installed"
        if type(linear.quant_method) is UnquantizedLinearMethod:
            return False, "requires a quantized linear"
        return deep_symm.is_quant_supported(linear)

    def _can_fuse(self, x: torch.Tensor) -> bool:
        tp_size = get_tensor_model_parallel_world_size()
        return (
            x.shape[0] // tp_size >= deep_symm.MIN_TOKENS_PER_RANK
            and not current_platform.is_current_stream_capturing()
        )

    def _fused(self, x: torch.Tensor) -> torch.Tensor:
        return deep_symm.quant_gemm_reduce_scatter(self.linear, x)


# in priority order; the unfused GemmRs is the last resort
_POSSIBLE_GEMM_RS: list[type[GemmRs]] = [
    DeepSymmBF16GemmRs,
    DeepSymmQuantGemmRs,
    GemmRs,
]


def get_gemm_rs(linear: LinearBase) -> GemmRs:
    """An instance of the first GEMM-RS that can implement
    `linear`, else the unfused `GemmRs`."""
    linear_desc = f"{type(linear).__name__}({type(linear.quant_method).__name__})"
    failure_reason_list = []
    for gemm_cls in _POSSIBLE_GEMM_RS:
        ok, reason = gemm_cls.can_implement(linear)
        if ok:
            logger.info_once(
                "Using %s for GEMM reduce-scatter of %s",
                gemm_cls.__name__,
                linear_desc,
            )
            return gemm_cls(linear)
        failure_reason_list.append(f"{gemm_cls.__name__} {reason}")
    raise ValueError(
        f"Failed to find a GEMM reduce-scatter that can implement {linear_desc}. "
        "Reasons: " + "; ".join(failure_reason_list)
    )
