# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import lru_cache
from typing import Any

import torch

from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.scaled_mm.BlockScaledMMLinearKernel import (
    FP8BlockParams,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    UnquantizedLinearMethod,
)
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_all_gather_matmul,
)

logger = init_logger(__name__)

# Measured on B60 TP4, Qwen3.5-27B (CI runs on B70): the fused all-gather wins
# from 512 tokens per rank.
_FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK = 512


@lru_cache
def _has_fused_all_gather_matmul() -> bool:
    try:
        import torch.distributed._symmetric_memory  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch.ops.symm_mem, "fused_all_gather_matmul")


@lru_cache
def _has_pipelined_all_gather() -> bool:
    try:
        from torch.distributed._symmetric_memory import (  # noqa: F401
            _pipelined_multi_all_gather_and_consume,
        )
    except ImportError:
        return False
    return True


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


class BF16AgGemm(AgGemm):
    """Symmetric-memory all-gather fused with an unquantized BF16 GEMM when the
    shard is large enough."""

    @classmethod
    def can_implement(cls, linear: LinearBase) -> tuple[bool, str]:
        ok, reason = super().can_implement(linear)
        if not ok:
            return False, reason
        if not _has_fused_all_gather_matmul():
            return False, "fused_all_gather_matmul op is not registered"
        if type(linear.quant_method) is not UnquantizedLinearMethod:
            return False, "requires an unquantized linear"
        return True, ""

    def _can_fuse(self, x: torch.Tensor, num_tokens: int) -> bool:
        weight = self.linear.weight
        return (
            x.shape[0] >= _FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK
            and x.dtype == weight.dtype == torch.bfloat16
            and weight.ndim == 2
        )

    def _fused(self, x: torch.Tensor, num_tokens: int) -> torch.Tensor:
        out = sp_all_gather_matmul(x, self.linear.weight)[:num_tokens]
        if self.linear.bias is not None and not self.linear.skip_bias_add:
            out = out + self.linear.bias
        return out


def _resolve_fp8_linear(linear: LinearBase) -> object | None:
    """The FP8 GEMM kernel of `Fp8LinearMethod` or a compressed-tensors FP8
    scheme, else `None`."""
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
        CompressedTensorsLinearMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8 import (  # noqa: E501
        CompressedTensorsW8A8Fp8,
    )

    quant_method = linear.quant_method
    if isinstance(quant_method, CompressedTensorsLinearMethod):
        scheme = getattr(linear, "scheme", None)
        if isinstance(scheme, CompressedTensorsW8A8Fp8):
            return scheme.fp8_linear
        return None
    return getattr(quant_method, "fp8_linear", None)


class Fp8BlockAgGemm(AgGemm):
    """Block-scaled FP8 linears: each rank quantizes its own token shard, so
    the FP8 activation and its row-major scale cross the wire instead of the
    BF16 input. The all-gather is pipelined with the GEMM through symmetric
    memory when the shard is large enough."""

    def __init__(self, linear: LinearBase):
        super().__init__(linear)
        from vllm.model_executor.kernels.linear.scaled_mm.xpu import (
            XPUFp8BlockScaledMMKernel,
        )

        fp8_linear = _resolve_fp8_linear(linear)
        assert isinstance(fp8_linear, XPUFp8BlockScaledMMKernel)
        self.fp8_linear = fp8_linear

    @classmethod
    def can_implement(cls, linear: LinearBase) -> tuple[bool, str]:
        ok, reason = super().can_implement(linear)
        if not ok:
            return False, reason
        from vllm.model_executor.kernels.linear.scaled_mm.xpu import (
            XPUFp8BlockScaledMMKernel,
        )

        fp8_linear = _resolve_fp8_linear(linear)
        if not isinstance(fp8_linear, XPUFp8BlockScaledMMKernel):
            return False, "requires a block-scaled FP8 XPU linear"
        if not fp8_linear.apply_input_quant:
            return False, "requires dynamic input quantization"
        return True, ""

    def _can_fuse(self, x: torch.Tensor, num_tokens: int) -> bool:
        return (
            x.shape[0] >= _FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK
            and _has_pipelined_all_gather()
        )

    def _quantize(self, x: torch.Tensor) -> tuple[Any, torch.Tensor, torch.Tensor]:
        params = FP8BlockParams.from_layer(self.linear)
        x_q, x_scale = self.fp8_linear.quant_fp8(
            x,
            params.input_scale,
            params.input_scale_ub,
            use_triton=self.fp8_linear.use_triton,
        )
        return params, x_q, x_scale.contiguous()

    def _unfused(self, x: torch.Tensor, num_tokens: int) -> torch.Tensor:
        params, x_q, x_scale = self._quantize(x)
        out = self.fp8_linear.apply_block_scaled_mm(
            A=sp_all_gather(x_q),
            B=params.weight,
            As=sp_all_gather(x_scale),
            Bs=params.block_scale,
        )[:num_tokens]
        if self.linear.bias is not None and not self.linear.skip_bias_add:
            out = out + self.linear.bias
        return out

    def _fused(self, x: torch.Tensor, num_tokens: int) -> torch.Tensor:
        params, x_q, x_scale = self._quantize(x)
        out = self._pipelined_all_gather_mm(self.fp8_linear, params, x_q, x_scale)
        out = out[:num_tokens]
        if self.linear.bias is not None and not self.linear.skip_bias_add:
            out = out + self.linear.bias
        return out

    @staticmethod
    def _pipelined_all_gather_mm(
        fp8_linear: Any,
        params: Any,
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
    ) -> torch.Tensor:
        """Run the GEMM on each shard as its symmetric-memory all-gather
        arrives, writing straight into the output."""
        from torch.distributed._symmetric_memory import (
            _pipelined_multi_all_gather_and_consume,
        )

        weight_t = params.weight.t()  # [K, N] view
        weight_scale_t = params.block_scale.t()  # [k_blocks, n_blocks]
        out_dtype = fp8_linear.config.out_dtype
        world_size = get_tensor_model_parallel_world_size()
        gathered_tokens = x_q.shape[0] * world_size
        output = x_q.new_empty(gathered_tokens, weight_t.shape[1], dtype=out_dtype)
        output_shards = output.chunk(world_size)

        def consume(shards: list[torch.Tensor], rank: int) -> None:
            torch.ops.aten._scaled_mm.out(
                shards[0],
                weight_t,
                scale_a=shards[1],
                scale_b=weight_scale_t,
                out_dtype=out_dtype,
                out=output_shards[rank],
            )

        _pipelined_multi_all_gather_and_consume(
            [x_q, x_scale],
            consume,
            [
                x_q.new_empty(gathered_tokens, x_q.shape[1]),
                x_scale.new_empty(gathered_tokens, x_scale.shape[1]),
            ],
            get_tp_group().device_group.group_name,
            False,
        )
        return output


class Fp8W8A16BlockAgGemm(AgGemm):
    """Weight-only block-scaled FP8 linears (XPUs without native FP8): the
    BF16 all-gather is pipelined with the per-shard `fp8_gemm_w8a16` through
    symmetric memory when the shard is large enough."""

    def __init__(self, linear: LinearBase):
        super().__init__(linear)
        from vllm.model_executor.kernels.linear.scaled_mm.xpu import (
            XPUFp8W8A16BlockScaledMMKernel,
        )

        fp8_linear = _resolve_fp8_linear(linear)
        assert isinstance(fp8_linear, XPUFp8W8A16BlockScaledMMKernel)
        self.fp8_linear = fp8_linear

    @classmethod
    def can_implement(cls, linear: LinearBase) -> tuple[bool, str]:
        ok, reason = super().can_implement(linear)
        if not ok:
            return False, reason
        from vllm.model_executor.kernels.linear.scaled_mm.xpu import (
            XPUFp8W8A16BlockScaledMMKernel,
        )

        if not isinstance(_resolve_fp8_linear(linear), XPUFp8W8A16BlockScaledMMKernel):
            return False, "requires a weight-only block-scaled FP8 XPU linear"
        return True, ""

    def _can_fuse(self, x: torch.Tensor, num_tokens: int) -> bool:
        return (
            x.shape[0] >= _FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK
            and x.dtype == torch.bfloat16
            and _has_pipelined_all_gather()
        )

    def _fused(self, x: torch.Tensor, num_tokens: int) -> torch.Tensor:
        params = FP8BlockParams.from_layer(self.linear)
        out = self._pipelined_all_gather_mm(self.fp8_linear, params, x.contiguous())
        out = out[:num_tokens]
        if self.linear.bias is not None and not self.linear.skip_bias_add:
            out = out + self.linear.bias
        return out

    @staticmethod
    def _pipelined_all_gather_mm(
        fp8_linear: Any, params: Any, x: torch.Tensor
    ) -> torch.Tensor:
        """Run the GEMM on each shard as its symmetric-memory all-gather
        arrives, writing straight into the output."""
        from torch.distributed._symmetric_memory import (
            _pipelined_multi_all_gather_and_consume,
        )

        world_size = get_tensor_model_parallel_world_size()
        gathered_tokens = x.shape[0] * world_size
        output = x.new_empty(gathered_tokens, params.weight.shape[0])
        output_shards = output.chunk(world_size)

        def consume(shards: list[torch.Tensor], rank: int) -> None:
            output_shards[rank].copy_(
                fp8_linear.apply_block_scaled_mm(
                    shards[0], params.weight, None, params.block_scale
                )
            )

        _pipelined_multi_all_gather_and_consume(
            [x],
            consume,
            [x.new_empty(gathered_tokens, x.shape[1])],
            get_tp_group().device_group.group_name,
            False,
        )
        return output


# in priority order; the unfused AgGemm is the last resort
_POSSIBLE_AG_GEMMS: list[type[AgGemm]] = [
    Fp8BlockAgGemm,
    Fp8W8A16BlockAgGemm,
    BF16AgGemm,
    AgGemm,
]


def get_ag_gemm(linear: LinearBase) -> AgGemm:
    """An instance of the first AG-GEMM that can implement
    `linear`, else the unfused `AgGemm`."""
    linear_desc = f"{type(linear).__name__}({type(linear.quant_method).__name__})"
    failure_reason_list = []
    for gemm_cls in _POSSIBLE_AG_GEMMS:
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
