# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase, RowParallelLinear
from vllm.models.common.ops.sequence_parallel import sp_reduce_scatter
from vllm.platforms import PlatformEnum, current_platform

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
        if not isinstance(linear, RowParallelLinear):
            return False, "requires a RowParallelLinear"
        return True, ""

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
        bias = None if linear.tp_rank > 0 or linear.skip_bias_add else linear.bias
        return sp_reduce_scatter(linear.quant_method.apply(linear, x, bias=bias))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self._can_fuse(x):
            return self._fused(x)
        return self._unfused(x)


# in priority order; the unfused GemmRs is the last resort
_POSSIBLE_GEMM_RS: dict[PlatformEnum, list[type[GemmRs]]] = {
    PlatformEnum.XPU: [GemmRs],
}


def select_gemm_rs(linear: LinearBase) -> GemmRs:
    """An instance of the first GEMM-RS for this platform that can implement
    `linear`, else the unfused `GemmRs`."""
    linear_desc = f"{type(linear).__name__}({type(linear.quant_method).__name__})"
    failure_reason_list = []
    candidates = _POSSIBLE_GEMM_RS.get(current_platform._enum, [GemmRs])
    for gemm_cls in candidates:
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
