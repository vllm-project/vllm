# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import lru_cache
from typing import Any

import torch

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    UnquantizedLinearMethod,
)
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_all_gather_matmul,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_deep_symm

logger = init_logger(__name__)

# Measured on B60 TP4, Qwen3.5-27B (CI runs on B70): the fused all-gather wins
# from 512 tokens per rank.
_FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK = 512

# Matches deep_symm.async_tp._MIN_M_FOR_ASYNC_TP.
_DEEPSYMM_MIN_TOKENS_PER_RANK = 128

# Measured on B60: writing each W8A8 shard with `_scaled_mm.out` saves the output
# copy only when shard_tokens * N is at least this; below it the op's fixed
# overhead outweighs the saving.
_SCALED_MM_OUT_MIN_ELEMENTS = 1 << 22

_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@lru_cache
def _can_use_symm_mem() -> bool:
    """Whether symmetric memory can import peer allocations. It uses
    `pidfd_getfd`, which container seccomp profiles block without
    CAP_SYS_PTRACE."""
    from torch.distributed import _symmetric_memory as symm

    from vllm.distributed import get_tp_group

    tp_group = get_tp_group()
    if tp_group.world_size < 2:
        return False
    reason = "a peer rank failed"
    try:
        tensor = symm.empty(1 << 10, dtype=torch.bfloat16, device=tp_group.device)
        symm.rendezvous(tensor, tp_group.device_group.group_name)
        ok = 1
    except RuntimeError as e:
        reason, ok = str(e), 0
    # Every rank must take the same path: the fused ops are collective.
    flag = torch.tensor([ok], device="cpu")
    torch.distributed.all_reduce(
        flag, op=torch.distributed.ReduceOp.MIN, group=tp_group.cpu_group
    )
    if flag.item():
        return True

    logger.warning_once(
        "Symmetric memory cannot import peer allocations (%s); falling back to "
        "unfused all-gather GEMMs for sequence parallelism, which may degrade "
        "performance. In a container this is usually the seccomp profile "
        "blocking pidfd_getfd: start it with --cap-add=SYS_PTRACE (or "
        "--security-opt seccomp=unconfined).",
        reason,
    )
    return False


@lru_cache
def _has_fused_all_gather_matmul() -> bool:
    try:
        import torch.distributed._symmetric_memory  # noqa: F401
    except ImportError:
        return False
    return (
        hasattr(torch.ops.symm_mem, "fused_all_gather_matmul") and _can_use_symm_mem()
    )


@lru_cache
def _has_pipelined_all_gather() -> bool:
    try:
        from torch.distributed._symmetric_memory import (  # noqa: F401
            _pipelined_multi_all_gather_and_consume,
        )
    except ImportError:
        return False
    return _can_use_symm_mem()


def _resolve_fp8_linear(linear: LinearBase) -> object | None:
    """The FP8 GEMM kernel of a compressed-tensors scheme or an FP8 linear
    method, else `None`."""
    scheme = getattr(linear, "scheme", None)
    return getattr(scheme, "fp8_linear", None) or getattr(
        linear.quant_method, "fp8_linear", None
    )


def _resolve_quant_kernel(linear: LinearBase) -> Any:
    quant_method = getattr(linear, "quant_method", None)
    if quant_method is None:
        return None
    kernel = getattr(quant_method, "kernel", None)
    if kernel is None:
        kernel = getattr(getattr(quant_method, "scheme", None), "kernel", None)
    if kernel is None:
        kernel = getattr(getattr(linear, "scheme", None), "kernel", None)
    if kernel is None:
        fp8_kernel = _resolve_fp8_linear(linear)
        kernel = getattr(fp8_kernel, "mxfp8", None) or fp8_kernel
    return kernel


def _is_deepsymm_quant_supported(linear: LinearBase) -> tuple[bool, str]:
    from vllm.model_executor.kernels.linear.fp8.xpu import (
        XPUFp8BlockLinearKernel,
        XPUW8A8Fp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp4.xpu import XPUMxFp4LinearKernel
    from vllm.model_executor.kernels.linear.mxfp8.xpu import XPUMxFp8LinearKernel

    kernel = _resolve_quant_kernel(linear)
    if isinstance(
        kernel,
        (XPUMxFp8LinearKernel, XPUMxFp4LinearKernel, XPUW8A8Fp8LinearKernel),
    ):
        return True, ""
    if isinstance(kernel, XPUFp8BlockLinearKernel):
        if not kernel.apply_input_quant:
            return False, "weight-only block FP8 is not supported by DeepSymm async_tp"
        weight = getattr(linear, "weight", None)
        if weight is not None and weight.shape[0] % 128 != 0:
            return False, "ragged-N block FP8 is not supported by DeepSymm async_tp"
        return True, ""
    return False, f"unsupported quant kernel {type(kernel).__name__}"


def _dequantize_blockwise(
    activation_q: torch.Tensor, activation_scale: torch.Tensor, block_size: int
) -> torch.Tensor:
    width = activation_q.shape[-1]
    blocked = activation_q.to(torch.float32).unflatten(
        -1, (width // block_size, block_size)
    )
    if activation_scale.dtype in (torch.uint8, torch.float8_e8m0fnu):
        descale = torch.exp2(
            activation_scale.view(torch.uint8).to(torch.float32) - 127.0
        )
    else:
        descale = activation_scale.to(torch.float32)
    return (blocked * descale.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)


def _dequantize_e2m1(
    activation_q: torch.Tensor, activation_scale: torch.Tensor
) -> torch.Tensor:
    packed = activation_q.view(torch.uint8)
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=packed.device)
    lut = torch.cat([lut, -lut])
    lo = lut[(packed & 0xF).long()]
    hi = lut[(packed >> 4).long()]
    values = torch.stack([lo, hi], dim=-1).flatten(-2)
    blocked = values.unflatten(-1, (activation_scale.shape[-1], 32))
    descale = torch.exp2(activation_scale.view(torch.uint8).to(torch.float32) - 127.0)
    return (blocked * descale.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)


def _prepare_scaled_inputs(
    linear: LinearBase, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Any, Any, str]:
    """Return `(a_q, b_q, a_scale, b_scale, recipe_a, recipe_b, kind)`."""
    from deep_symm import async_tp

    from vllm.model_executor.kernels.linear.fp8.block_base import FP8BlockParams
    from vllm.model_executor.kernels.linear.fp8.xpu import (
        XPUFp8BlockLinearKernel,
        XPUW8A8Fp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp4.xpu import XPUMxFp4LinearKernel
    from vllm.model_executor.kernels.linear.mxfp8.xpu import XPUMxFp8LinearKernel

    kernel = _resolve_quant_kernel(linear)
    x_2d = x.view(-1, x.shape[-1])

    if isinstance(kernel, XPUMxFp8LinearKernel):
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            xpu_mxfp8_quantize,
        )

        a_q, a_scale = xpu_mxfp8_quantize(x_2d)
        if a_scale.dtype == torch.uint8:
            a_scale = a_scale.view(torch.float8_e8m0fnu)
        b_q = linear.weight.t()
        b_scale = linear.weight_scale.contiguous()
        if b_scale.dtype == torch.uint8:
            b_scale = b_scale.view(torch.float8_e8m0fnu)
        return (
            a_q,
            b_q,
            a_scale,
            b_scale,
            async_tp.ScalingType.BlockWise1x32,
            async_tp.ScalingType.BlockWise1x32,
            "mxfp8",
        )

    if isinstance(kernel, XPUMxFp4LinearKernel):
        from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
            xpu_mxfp4_quantize,
        )

        a_q, a_scale = xpu_mxfp4_quantize(x_2d)
        if a_scale.dtype == torch.uint8:
            a_scale = a_scale.view(torch.float8_e8m0fnu)
        b_q = linear.weight
        b_scale = linear.weight_scale.t().contiguous()
        if b_scale.dtype == torch.uint8:
            b_scale = b_scale.view(torch.float8_e8m0fnu)
        return (
            a_q,
            b_q,
            a_scale,
            b_scale,
            async_tp.ScalingType.BlockWise1x32,
            async_tp.ScalingType.BlockWise1x32,
            "mxfp4",
        )

    if isinstance(kernel, XPUFp8BlockLinearKernel) and kernel.apply_input_quant:
        params = FP8BlockParams.from_layer(linear)
        a_q, a_scale = kernel.quant_fp8(
            x_2d,
            params.input_scale,
            params.input_scale_ub,
            use_triton=kernel.use_triton,
        )
        if a_scale.dtype == torch.uint8:
            a_scale = a_scale.view(torch.float8_e8m0fnu)
        b_q = params.weight.t()
        b_scale = params.block_scale.t()
        if b_scale.dtype == torch.uint8:
            b_scale = b_scale.view(torch.float8_e8m0fnu)
        return (
            a_q,
            b_q,
            a_scale,
            b_scale,
            async_tp.ScalingType.BlockWise1x128,
            async_tp.ScalingType.BlockWise128x128,
            "block_fp8",
        )

    if isinstance(kernel, XPUW8A8Fp8LinearKernel):
        static_scale = getattr(linear, "input_scale", None)
        upper_bound = getattr(linear, "input_scale_upper_bound", None)
        a_q, a_scale = kernel.quant_fp8(x_2d, static_scale, upper_bound)
        b_scale = linear.weight_scale
        recipe_a = (
            async_tp.ScalingType.TensorWise
            if a_scale.numel() == 1
            else async_tp.ScalingType.RowWise
        )
        recipe_b = (
            async_tp.ScalingType.TensorWise
            if b_scale.numel() == 1
            else async_tp.ScalingType.RowWise
        )
        return (
            a_q,
            linear.weight,
            a_scale,
            b_scale,
            recipe_a,
            recipe_b,
            "fp8",
        )

    raise TypeError(f"Unsupported DeepSymm quant kernel: {type(kernel).__name__}")


def _linear_bias(linear: LinearBase) -> torch.Tensor | None:
    if linear.skip_bias_add:
        return None
    return linear.bias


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
        if not has_deep_symm():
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
            x.shape[0] >= _DEEPSYMM_MIN_TOKENS_PER_RANK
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
        from deep_symm import async_tp

        group_name = get_tp_group().device_group.group_name
        kwargs: dict[str, Any] = {"return_A": return_A}
        if out_dtype is not None:
            kwargs["out_dtype"] = out_dtype
        result = async_tp.fused_all_gather_matmul(
            x.contiguous(),
            self.linear.weight.t(),
            gather_dim=0,
            group_name=group_name,
            **kwargs,
        )
        bias = _linear_bias(self.linear)
        if return_A:
            gathered_a, out = result
            gathered_a = gathered_a[:num_tokens]
            out = out[:num_tokens]
            if bias is not None:
                out = out + bias
            return gathered_a, out
        out = result[:num_tokens]
        if bias is not None:
            out = out + bias
        return out


class DeepSymmQuantAgGemm(AgGemm):
    """All-gather fused with FP8 / Block-FP8 / MXFP8 / MXFP4 GEMM via
    `deep_symm.async_tp.fused_all_gather_scaled_matmul_v2`."""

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

    def _can_fuse(
        self,
        x: torch.Tensor,
        num_tokens: int,
        *,
        return_A: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> bool:
        return (
            x.shape[0] >= _DEEPSYMM_MIN_TOKENS_PER_RANK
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
        from deep_symm import async_tp

        a_q, b_q, a_scale, b_scale, recipe_a, recipe_b, kind = _prepare_scaled_inputs(
            self.linear, x
        )
        group_name = get_tp_group().device_group.group_name
        result = async_tp.fused_all_gather_scaled_matmul_v2(
            a_q,
            b_q,
            a_scale,
            b_scale,
            recipe_a,
            recipe_b,
            gather_dim=0,
            group_name=group_name,
            bias=_linear_bias(self.linear),
            result_scale=None,
            out_dtype=torch.bfloat16,
            use_fast_accum=False,
            return_A=return_A,
        )
        if not return_A:
            return result[:num_tokens]
        gathered_q, gathered_s, out = result
        if kind == "mxfp8":
            gathered_a = _dequantize_blockwise(gathered_q, gathered_s, 32)
        elif kind == "block_fp8":
            gathered_a = _dequantize_blockwise(gathered_q, gathered_s, 128)
        elif kind == "mxfp4":
            gathered_a = _dequantize_e2m1(gathered_q, gathered_s)
        else:
            gathered_a = (
                gathered_q.to(torch.float32) * gathered_s.to(torch.float32)
            ).to(torch.bfloat16)
        return gathered_a[:num_tokens], out[:num_tokens]


class BF16AgGemm(AgGemm):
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
            and x.shape[0] >= _FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK
            and x.dtype == weight.dtype == torch.bfloat16
            and weight.ndim == 2
            and _has_fused_all_gather_matmul()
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
        out = sp_all_gather_matmul(x, self.linear.weight)[:num_tokens]
        bias = _linear_bias(self.linear)
        if bias is not None:
            out = out + bias
        return out


class Fp8BlockAgGemm(AgGemm):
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

        fp8_linear = _resolve_fp8_linear(linear)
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

        if not isinstance(_resolve_fp8_linear(linear), Fp8BlockLinearKernel):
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
            and x.shape[0] >= _FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK
            and _has_pipelined_all_gather()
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
            and shard_tokens * n >= _SCALED_MM_OUT_MIN_ELEMENTS
        )

    def _add_bias(self, out: torch.Tensor) -> torch.Tensor:
        if self.linear.bias is not None and not self.linear.skip_bias_add:
            out = out + self.linear.bias
        return out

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
        from torch.distributed._symmetric_memory import (
            _pipelined_multi_all_gather_and_consume,
        )

        from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group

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

        _pipelined_multi_all_gather_and_consume(
            inputs,
            consume,
            [t.new_empty(gathered_tokens, t.shape[1]) for t in inputs],
            get_tp_group().device_group.group_name,
            False,
        )
        return self._add_bias(output[:num_tokens])


def _resolve_mxfp8_kernel(linear: LinearBase) -> object | None:
    """The MXFP8 kernel of a compressed-tensors scheme or the online MXFP8
    method, else `None`."""
    from vllm.model_executor.kernels.linear.mxfp8.pytorch import (
        TorchMxFp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp8.xpu import XPUMxFp8LinearKernel

    kernel = getattr(getattr(linear, "scheme", None), "kernel", None) or getattr(
        linear.quant_method, "kernel", None
    )
    if isinstance(kernel, XPUMxFp8LinearKernel | TorchMxFp8LinearKernel):
        return kernel
    return None


class Mxfp8AgGemm(AgGemm):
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

        kernel = _resolve_mxfp8_kernel(linear)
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
        if _resolve_mxfp8_kernel(linear) is None:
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
            and x.shape[0] >= _FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK
            and _has_pipelined_all_gather()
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
        bias = None if layer.skip_bias_add else layer.bias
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
        from torch.distributed._symmetric_memory import (
            _pipelined_multi_all_gather_and_consume,
        )

        from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group

        inputs = self._shard_inputs(x)
        world_size = get_tensor_model_parallel_world_size()
        gathered_tokens = x.shape[0] * world_size
        output = x.new_empty(gathered_tokens, self.linear.output_size_per_partition)
        output_shards = output.chunk(world_size)

        def consume(shards: list[torch.Tensor], rank: int) -> None:
            self._mm(shards, x.dtype, output_shards[rank])

        _pipelined_multi_all_gather_and_consume(
            inputs,
            consume,
            [t.new_empty(gathered_tokens, t.shape[1]) for t in inputs],
            get_tp_group().device_group.group_name,
            False,
        )
        return output[:num_tokens]


# in priority order; the unfused AgGemm is the last resort
_POSSIBLE_AG_GEMMS: list[type[AgGemm]] = [
    DeepSymmBF16AgGemm,
    DeepSymmQuantAgGemm,
    Fp8BlockAgGemm,
    Mxfp8AgGemm,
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
