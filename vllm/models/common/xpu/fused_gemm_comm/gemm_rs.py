# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XPU sequence-parallel GEMM + reduce-scatter wrappers."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    LinearBase,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.models.common.ops.sequence_parallel import sp_reduce_scatter
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_deep_symm

from .ag_gemm import (
    _DEEPSYMM_MIN_TOKENS_PER_RANK,
    _is_deepsymm_quant_supported,
    _linear_bias,
    _prepare_scaled_inputs,
)

logger = init_logger(__name__)


def _pad_for_sp(x: torch.Tensor) -> torch.Tensor:
    tp_size = get_tensor_model_parallel_world_size()
    sp_pad = (-x.shape[0]) % tp_size
    if sp_pad > 0:
        x = F.pad(x, (0, 0, 0, sp_pad))
    return x


def _row_parallel_bias(linear: LinearBase) -> torch.Tensor | None:
    if linear.tp_rank > 0 or linear.skip_bias_add:
        return None
    return linear.bias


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
        bias = _row_parallel_bias(linear)
        return sp_reduce_scatter(linear.quant_method.apply(linear, x, bias=bias))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self._can_fuse(x):
            return self._fused(x)
        return self._unfused(x)


class DeepSymmBF16GemmRs(GemmRs):
    """BF16 GEMM fused with reduce-scatter via `deep_symm.async_tp`."""

    @classmethod
    def can_implement(cls, linear: LinearBase) -> tuple[bool, str]:
        ok, reason = super().can_implement(linear)
        if not ok:
            return False, reason
        if not has_deep_symm():
            return False, "deep_symm is not installed"
        if type(linear.quant_method) is not UnquantizedLinearMethod:
            return False, "requires an unquantized linear"
        return True, ""

    def _can_fuse(self, x: torch.Tensor) -> bool:
        tp_size = get_tensor_model_parallel_world_size()
        weight = self.linear.weight
        return (
            x.shape[0] // tp_size >= _DEEPSYMM_MIN_TOKENS_PER_RANK
            and x.dtype == weight.dtype == torch.bfloat16
            and weight.ndim == 2
            and not current_platform.is_current_stream_capturing()
        )

    def _fused(self, x: torch.Tensor) -> torch.Tensor:
        from deep_symm import async_tp

        x_padded = _pad_for_sp(x).contiguous()
        group_name = get_tp_group().device_group.group_name
        out = async_tp.fused_matmul_reduce_scatter(
            x_padded, self.linear.weight.t(), "sum", 0, group_name
        )
        bias = _linear_bias(self.linear)
        if bias is not None:
            out = out + bias
        return out


class DeepSymmQuantGemmRs(GemmRs):
    """FP8 / Block-FP8 / MXFP8 / MXFP4 GEMM fused with reduce-scatter via
    `deep_symm.async_tp.fused_scaled_matmul_v2_reduce_scatter`."""

    @classmethod
    def can_implement(cls, linear: LinearBase) -> tuple[bool, str]:
        ok, reason = super().can_implement(linear)
        if not ok:
            return False, reason
        if not has_deep_symm():
            return False, "deep_symm is not installed"
        if type(linear.quant_method) is UnquantizedLinearMethod:
            return False, "requires a quantized linear"
        return _is_deepsymm_quant_supported(linear)

    def _can_fuse(self, x: torch.Tensor) -> bool:
        tp_size = get_tensor_model_parallel_world_size()
        return (
            x.shape[0] // tp_size >= _DEEPSYMM_MIN_TOKENS_PER_RANK
            and not current_platform.is_current_stream_capturing()
        )

    def _fused(self, x: torch.Tensor) -> torch.Tensor:
        from deep_symm import async_tp

        x_padded = _pad_for_sp(x)
        a_q, b_q, a_scale, b_scale, recipe_a, recipe_b, _ = _prepare_scaled_inputs(
            self.linear, x_padded
        )
        group_name = get_tp_group().device_group.group_name
        output_shape = [a_q.shape[0], b_q.shape[1]]
        return async_tp.fused_scaled_matmul_v2_reduce_scatter(
            a_q,
            b_q,
            a_scale,
            b_scale,
            recipe_a,
            recipe_b,
            "sum",
            0,
            0,
            group_name,
            output_shape,
            _row_parallel_bias(self.linear),
            None,
            torch.bfloat16,
            False,
        )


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
                "Using %s for GEMM reduce-scatter of %s", gemm_cls.__name__, linear_desc
            )
            return gemm_cls(linear)
        failure_reason_list.append(f"{gemm_cls.__name__} {reason}")
    raise ValueError(
        f"Failed to find a GEMM reduce-scatter that can implement {linear_desc}. "
        "Reasons: " + "; ".join(failure_reason_list)
    )
