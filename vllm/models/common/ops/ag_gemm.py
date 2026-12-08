# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    UnquantizedLinearMethod,
)
from vllm.models.common.ops.sequence_parallel import (
    _has_fused_all_gather_matmul,
    can_sp_all_gather_matmul,
    has_symm_mem_support,
    sp_all_gather,
    sp_all_gather_matmul,
)
from vllm.platforms import PlatformEnum, current_platform

logger = init_logger(__name__)

# Measured on B60 TP4, Qwen3.5-27B (CI runs on B70): the fused all-gather wins
# from 512 tokens per rank.
_XPU_FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK = 512


class AgGemm:
    """All-gather of a sharded input followed by the linear's GEMM; works for
    any quant method. Subclasses fuse the two by overriding `_can_fuse` and
    `_fused`; `__call__` falls back to `_unfused` when `_can_fuse` is false."""

    def __init__(self, linear: LinearBase):
        self.linear = linear

    @classmethod
    def can_implement(cls, linear: LinearBase) -> tuple[bool, str]:
        if not isinstance(linear, ColumnParallelLinear) or linear.gather_output:
            return False, "requires a ColumnParallelLinear without gather_output"
        return True, ""

    def _can_fuse(self, x: torch.Tensor, num_tokens: int) -> bool:
        """Whether `_fused` applies to this input; the base has no fused path."""
        return False

    def __call__(self, x: torch.Tensor, num_tokens: int) -> torch.Tensor:
        if self._can_fuse(x, num_tokens):
            return self._fused(x, num_tokens)
        return self._unfused(x, num_tokens)

    def _fused(self, x: torch.Tensor, num_tokens: int) -> torch.Tensor:
        """The fused all-gather + GEMM; the base has none."""
        raise NotImplementedError

    def _unfused(self, x: torch.Tensor, num_tokens: int) -> torch.Tensor:
        """All-gather, then the linear's GEMM; the fallback for any input."""
        out, _ = self.linear(sp_all_gather(x)[:num_tokens])
        return out


class SymmAgGemm(AgGemm, ABC):
    """All-gather fused with the GEMM through symmetric memory, falling back to
    the unfused `AgGemm` when `_can_fuse` is false."""

    @classmethod
    def can_implement(cls, linear: LinearBase) -> tuple[bool, str]:
        ok, reason = super().can_implement(linear)
        if not ok:
            return False, reason
        if not _has_fused_all_gather_matmul():
            return False, "fused_all_gather_matmul op is not registered"
        if not has_symm_mem_support():
            return False, "symmetric memory is unusable on this TP group"
        return True, ""

    @abstractmethod
    def _can_fuse(self, x: torch.Tensor, num_tokens: int) -> bool:
        """Whether the fused path applies to this shard and linear."""


class SymmBF16AgGemm(SymmAgGemm):
    """Symmetric-memory all-gather fused with an unquantized BF16 GEMM when the
    shard is large enough."""

    @classmethod
    def can_implement(cls, linear: LinearBase) -> tuple[bool, str]:
        ok, reason = super().can_implement(linear)
        if not ok:
            return False, reason
        if type(linear.quant_method) is not UnquantizedLinearMethod:
            return False, "requires an unquantized linear"
        return True, ""

    def _can_fuse(self, x: torch.Tensor, num_tokens: int) -> bool:
        min_tokens_per_rank = (
            _XPU_FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK
            if current_platform.is_xpu()
            else None
        )
        return can_sp_all_gather_matmul(x, self.linear.weight, min_tokens_per_rank)

    def _fused(self, x: torch.Tensor, num_tokens: int) -> torch.Tensor:
        out = sp_all_gather_matmul(x, self.linear.weight)[:num_tokens]
        if self.linear.bias is not None and not self.linear.skip_bias_add:
            out = out + self.linear.bias
        return out


# in priority order; the unfused AgGemm is the last resort
_POSSIBLE_AG_GEMMS: dict[PlatformEnum, list[type[AgGemm]]] = {
    PlatformEnum.XPU: [SymmBF16AgGemm, AgGemm],
}


def select_ag_gemm(linear: LinearBase) -> AgGemm:
    """An instance of the first AG-GEMM for this platform that can implement
    `linear`, else the unfused `AgGemm`."""
    linear_desc = f"{type(linear).__name__}({type(linear.quant_method).__name__})"
    failure_reason_list = []
    candidates = _POSSIBLE_AG_GEMMS.get(current_platform._enum, [AgGemm])
    for gemm_cls in candidates:
        ok, reason = gemm_cls.can_implement(linear)
        if ok:
            logger.info_once(
                "Using %s for all-gather GEMM of %s", gemm_cls.__name__, linear_desc
            )
            return gemm_cls(linear)
        failure_reason_list.append(f"{gemm_cls.__name__} {reason}")
    raise ValueError(
        f"Failed to find a all-gather GEMM that can implement {linear_desc}. "
        "Reasons: " + "; ".join(failure_reason_list)
    )
