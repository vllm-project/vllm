# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    UnquantizedLinearMethod,
)
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_deepsymm

from . import deep_symm, torch_symm
from .collective_gemm import linear_bias, resolve_quant_kernel

logger = init_logger(__name__)


class AgGemm:
    """All-gather of a sharded input followed by the linear's GEMM; works for
    any quant method. Subclasses fuse the two by overriding `_can_fuse` and
    `_fused`; `__call__` falls back to `_unfused` when `_can_fuse` is false."""

    def __init__(self, linear: LinearBase):
        self.linear = linear

    @classmethod
    def can_implement(cls, linear: LinearBase) -> tuple[bool, str]:
        if isinstance(linear, ColumnParallelLinear) and not linear.gather_output:
            return True, ""
        return False, "requires a ColumnParallelLinear without gather_output"

    def _can_fuse(
        self,
        x: torch.Tensor,
        num_tokens: int,
        *,
        return_A: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> bool:
        """Whether `_fused` applies to this input; the base has no fused path."""
        return False

    def __call__(
        self,
        x: torch.Tensor,
        num_tokens: int,
        *,
        return_A: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self._can_fuse(x, num_tokens, return_A=return_A, out_dtype=out_dtype):
            return self._fused(x, num_tokens, return_A=return_A, out_dtype=out_dtype)
        return self._unfused(x, num_tokens, return_A=return_A, out_dtype=out_dtype)

    def _fused(
        self,
        x: torch.Tensor,
        num_tokens: int,
        *,
        return_A: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """The fused all-gather + GEMM; the base has none."""
        raise NotImplementedError

    def _unfused(
        self,
        x: torch.Tensor,
        num_tokens: int,
        *,
        return_A: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """All-gather, then the linear's GEMM; the fallback for any input."""
        gathered = sp_all_gather(x)[:num_tokens]
        out, _ = self.linear(gathered)
        if out_dtype is not None and out.dtype != out_dtype:
            out = out.to(out_dtype)
        return (gathered, out) if return_A else out


class DeepSymmBF16AgGemm(AgGemm):
    """All-gather fused with an unquantized BF16 GEMM via `deep_symm.async_tp`."""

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

    def _can_fuse(
        self,
        x: torch.Tensor,
        num_tokens: int,
        *,
        return_A: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> bool:
        weight = self.linear.weight
        return (
            x.shape[0] >= deep_symm.MIN_TOKENS_PER_RANK
            and x.dtype == weight.dtype == torch.bfloat16
            and weight.ndim == 2
            and not current_platform.is_current_stream_capturing()
        )

    def _fused(
        self,
        x: torch.Tensor,
        num_tokens: int,
        *,
        return_A: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return deep_symm.bf16_all_gather_gemm(
            self.linear,
            x,
            num_tokens,
            return_A=return_A,
            out_dtype=out_dtype,
        )


class DeepSymmQuantAgGemm(AgGemm):
    """All-gather fused with FP8 / Block-FP8 / MXFP8 / MXFP4 GEMM via
    `deep_symm.async_tp.fused_all_gather_scaled_matmul_v2`."""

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

    def _can_fuse(
        self,
        x: torch.Tensor,
        num_tokens: int,
        *,
        return_A: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> bool:
        return (
            x.shape[0] >= deep_symm.MIN_TOKENS_PER_RANK
            and out_dtype is None
            and not current_platform.is_current_stream_capturing()
        )

    def _fused(
        self,
        x: torch.Tensor,
        num_tokens: int,
        *,
        return_A: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return deep_symm.quant_all_gather_gemm(
            self.linear, x, num_tokens, return_A=return_A
        )


class TorchSymmBF16AgGemm(AgGemm):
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

    def _can_fuse(
        self,
        x: torch.Tensor,
        num_tokens: int,
        *,
        return_A: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> bool:
        weight = self.linear.weight
        return (
            not return_A
            and out_dtype is None
            and x.shape[0] >= torch_symm.MIN_TOKENS_PER_RANK
            and x.dtype == weight.dtype == torch.bfloat16
            and weight.ndim == 2
            and torch_symm.has_fused_all_gather_matmul()
            and not current_platform.is_current_stream_capturing()
        )

    def _fused(
        self,
        x: torch.Tensor,
        num_tokens: int,
        *,
        return_A: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return torch_symm.bf16_all_gather_gemm(self.linear, x, num_tokens)


class TorchSymmFp8BlockAgGemm(AgGemm):
    """Block-scaled FP8 linears, through the kernel's own interface
    (`Fp8BlockLinearKernel`), so no concrete kernel class is named here.

    - W8A8 kernels (`apply_input_quant`): each rank quantizes its own token
      shard, and the FP8 activation and its scale cross the wire.
    - Weight-only kernels (W8A16, XPUs without native FP8): the 16-bit
      activation crosses the wire.

    Shards run through `apply_block_scaled_mm`, so the fused and unfused paths
    use the same GEMM as the plain linear; large W8A8 shards on XPU kernels use
    `_scaled_mm.out` instead to write the output in place. The all-gather is pipelined
    with the per-shard GEMM through symmetric memory when the shard is large
    enough."""

    def __init__(self, linear: LinearBase):
        super().__init__(linear)
        from vllm.model_executor.kernels.linear.fp8 import Fp8BlockLinearKernel

        fp8_linear = resolve_quant_kernel(linear)
        assert isinstance(fp8_linear, Fp8BlockLinearKernel)
        self.fp8_linear = fp8_linear
        self._scaled_mm_out_ok = self._supports_scaled_mm_out()

    def _supports_scaled_mm_out(self) -> bool:
        from vllm.model_executor.kernels.linear.fp8 import XPUFp8BlockLinearKernel

        kernel = self.fp8_linear
        return isinstance(kernel, XPUFp8BlockLinearKernel) and kernel.apply_input_quant

    @classmethod
    def can_implement(cls, linear: LinearBase) -> tuple[bool, str]:
        ok, reason = super().can_implement(linear)
        if not ok:
            return False, reason
        from vllm.model_executor.kernels.linear.fp8 import Fp8BlockLinearKernel

        if not isinstance(resolve_quant_kernel(linear), Fp8BlockLinearKernel):
            return False, "requires a block-scaled FP8 linear"
        return True, ""

    def _can_fuse(
        self,
        x: torch.Tensor,
        num_tokens: int,
        *,
        return_A: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> bool:
        return (
            not return_A
            and out_dtype is None
            and x.shape[0] >= torch_symm.MIN_TOKENS_PER_RANK
            and torch_symm.has_pipelined_all_gather()
            and not current_platform.is_current_stream_capturing()
        )

    def _shard_inputs(self, x: torch.Tensor):
        """The layer params and the per-rank tensors to all-gather:
        `[x_q, x_scale]` for W8A8 kernels, `[x]` for weight-only ones."""
        from vllm.model_executor.kernels.linear.fp8.block_base import FP8BlockParams

        kernel = self.fp8_linear
        params = FP8BlockParams.from_layer(self.linear)
        if not kernel.apply_input_quant:
            return params, [x.contiguous()]
        x_q, x_scale = kernel.quant_fp8(
            x,
            params.input_scale,
            params.input_scale_ub,
            use_triton=kernel.use_triton,
        )
        return params, [x_q, x_scale.contiguous()]

    def _mm(self, params, inputs: list[torch.Tensor]) -> torch.Tensor:
        # Weight-only kernels ignore the activation scale.
        x_scale = inputs[1] if len(inputs) > 1 else None
        return self.fp8_linear.apply_block_scaled_mm(
            inputs[0],
            params.weight,
            x_scale,  # type: ignore[arg-type]
            params.block_scale,
        )

    def _use_scaled_mm_out(self, params, shard_tokens: int) -> bool:
        # `_scaled_mm` reads the XPU kernel's scale layout; ragged N makes the
        # kernel re-expand the scale, which `_scaled_mm` rejects.
        n = params.weight.shape[0]
        return (
            self._scaled_mm_out_ok
            and n % 128 == 0
            and shard_tokens * n >= torch_symm.SCALED_MM_OUT_MIN_ELEMENTS
        )

    def _add_bias(self, out: torch.Tensor) -> torch.Tensor:
        bias = linear_bias(self.linear)
        return out + bias if bias is not None else out

    def _unfused(
        self,
        x: torch.Tensor,
        num_tokens: int,
        *,
        return_A: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_A or out_dtype is not None:
            return super()._unfused(
                x, num_tokens, return_A=return_A, out_dtype=out_dtype
            )
        params, inputs = self._shard_inputs(x)
        out = self._mm(params, [sp_all_gather(t) for t in inputs])
        return self._add_bias(out[:num_tokens])

    def _fused(
        self,
        x: torch.Tensor,
        num_tokens: int,
        *,
        return_A: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Run the GEMM on each shard as its symmetric-memory all-gather
        arrives, writing into that shard's rows of the output."""
        params, inputs = self._shard_inputs(x)
        world_size = get_tensor_model_parallel_world_size()
        gathered_tokens = x.shape[0] * world_size
        output = x.new_empty(gathered_tokens, params.weight.shape[0])
        output_shards = output.chunk(world_size)
        out_dtype = output.dtype
        in_place = self._use_scaled_mm_out(params, x.shape[0])

        def consume(shards: list[torch.Tensor], rank: int) -> None:
            if in_place:
                torch.ops.aten._scaled_mm.out(
                    shards[0],
                    params.weight.t(),
                    scale_a=shards[1],
                    scale_b=params.block_scale.t(),
                    out_dtype=out_dtype,
                    out=output_shards[rank],
                )
            else:
                output_shards[rank].copy_(self._mm(params, shards))

        torch_symm.pipelined_all_gather_gemm(inputs, output, consume)
        return self._add_bias(output[:num_tokens])


class TorchSymmMxfp8AgGemm(AgGemm):
    """MXFP8 linears on XPU.

    - W8A8 kernels: each rank quantizes its own token shard, and the FP8
      activation and its E8M0 scale cross the wire. Shards run through
      `torch._scaled_mm`, which gives the same result as either XPU MXFP8
      kernel.
    - Weight-only kernels (W8A16): the 16-bit activation crosses the wire and
      shards run through the kernel's own `apply_weights`.

    The all-gather is pipelined with the per-shard GEMM through symmetric
    memory when the shard is large enough."""

    def __init__(self, linear: LinearBase):
        super().__init__(linear)
        from vllm.model_executor.kernels.linear.mxfp8 import Mxfp8LinearKernel
        from vllm.model_executor.kernels.linear.mxfp8.xpu import XPUMxFp8LinearKernel
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kMxfp8Dynamic,
        )

        kernel = resolve_quant_kernel(linear)
        assert isinstance(kernel, Mxfp8LinearKernel)
        self.kernel = kernel
        self._weight_only = kernel.executed_activation_key(kMxfp8Dynamic) is None
        # The XPU kernel keeps the `fp8_gemm` layout: `[N, K]` weight and
        # `[N, K//32]` scale, rather than `[K, N]` and `[K//32, N]`.
        self._fp8_gemm_layout = isinstance(kernel, XPUMxFp8LinearKernel)

    @classmethod
    def can_implement(cls, linear: LinearBase) -> tuple[bool, str]:
        ok, reason = super().can_implement(linear)
        if not ok:
            return False, reason
        from vllm.model_executor.kernels.linear.mxfp8.pytorch import (
            TorchMxFp8LinearKernel,
        )
        from vllm.model_executor.kernels.linear.mxfp8.xpu import XPUMxFp8LinearKernel

        if not isinstance(
            resolve_quant_kernel(linear),
            XPUMxFp8LinearKernel | TorchMxFp8LinearKernel,
        ):
            return False, "requires an XPU MXFP8 linear"
        return True, ""

    def _can_fuse(
        self,
        x: torch.Tensor,
        num_tokens: int,
        *,
        return_A: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> bool:
        return (
            not return_A
            and out_dtype is None
            and x.shape[0] >= torch_symm.MIN_TOKENS_PER_RANK
            and torch_symm.has_pipelined_all_gather()
            and not current_platform.is_current_stream_capturing()
        )

    def _shard_inputs(self, x: torch.Tensor) -> list[torch.Tensor]:
        """The per-rank tensors to all-gather: the FP8 activation and its scale,
        sent as bytes, or `[x]` for weight-only kernels."""
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            xpu_mxfp8_quantize,
        )

        if self._weight_only:
            return [x.contiguous()]
        x_q, x_scale = xpu_mxfp8_quantize(x)
        return [x_q, x_scale.view(torch.uint8)]

    def _mm(
        self,
        inputs: list[torch.Tensor],
        out_dtype: torch.dtype,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        layer = self.linear
        bias = linear_bias(layer)
        if self._weight_only:
            y = self.kernel.apply_weights(layer, inputs[0], bias)
            return y if out is None else out.copy_(y)
        weight, scale = layer.weight, layer.weight_scale
        if self._fp8_gemm_layout:
            weight, scale = weight.t(), scale.t()
        return torch._scaled_mm(
            inputs[0],
            weight,
            scale_a=inputs[1].view(torch.float8_e8m0fnu),
            scale_b=scale,
            bias=bias,
            out_dtype=out_dtype,
            out=out,
        )

    def _unfused(
        self,
        x: torch.Tensor,
        num_tokens: int,
        *,
        return_A: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_A or out_dtype is not None:
            return super()._unfused(
                x, num_tokens, return_A=return_A, out_dtype=out_dtype
            )
        inputs = [sp_all_gather(t) for t in self._shard_inputs(x)]
        return self._mm(inputs, x.dtype)[:num_tokens]

    def _fused(
        self,
        x: torch.Tensor,
        num_tokens: int,
        *,
        return_A: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Run the GEMM on each shard as its symmetric-memory all-gather
        arrives, writing into that shard's rows of the output."""
        inputs = self._shard_inputs(x)
        world_size = get_tensor_model_parallel_world_size()
        gathered_tokens = x.shape[0] * world_size
        output = x.new_empty(gathered_tokens, self.linear.output_size_per_partition)
        output_shards = output.chunk(world_size)

        def consume(shards: list[torch.Tensor], rank: int) -> None:
            self._mm(shards, x.dtype, output_shards[rank])

        torch_symm.pipelined_all_gather_gemm(inputs, output, consume)
        return output[:num_tokens]


# in priority order; the unfused AgGemm is the last resort
_POSSIBLE_AG_GEMMS: list[type[AgGemm]] = [
    DeepSymmBF16AgGemm,
    DeepSymmQuantAgGemm,
    TorchSymmFp8BlockAgGemm,
    TorchSymmMxfp8AgGemm,
    TorchSymmBF16AgGemm,
    AgGemm,
]

# Compatibility names used by model tests before the DeepSymm/TorchSymm split.
Fp8BlockAgGemm = TorchSymmFp8BlockAgGemm
Mxfp8AgGemm = TorchSymmMxfp8AgGemm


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
