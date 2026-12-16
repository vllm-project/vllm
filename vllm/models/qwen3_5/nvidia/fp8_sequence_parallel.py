# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hopper FP8 communication overlap for dense Qwen3.5 eager prefill."""

import inspect
from functools import lru_cache

import torch

from vllm.distributed import get_tp_group
from vllm.model_executor.kernels.linear.scaled_mm.BlockScaledMMLinearKernel import (
    FP8BlockParams,
)
from vllm.model_executor.kernels.linear.scaled_mm.cutlass import (
    CutlassFP8ScaledMMLinearKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.deep_gemm import (
    DeepGemmFp8BlockScaledMMKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.flashinfer import (
    FlashInferFp8DeepGEMMDynamicBlockScaledKernel,
)
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
)
from vllm.platforms import current_platform


def supports_fp8_sp(config) -> bool:
    if not current_platform.is_cuda() or not current_platform.is_device_capability(90):
        return False
    if config.get_name() == "fp8":
        return True
    if config.get_name() != "online" or config.args.targets:
        return False
    linear = config.args.linear
    return linear is not None and linear.weight in (
        kFp8StaticTensorSym,
        kFp8StaticChannelSym,
        kFp8Static128BlockSym,
    )


@lru_cache
def _pipelines():
    try:
        import torch.distributed._symmetric_memory as sm
    except ImportError:
        return None
    if hasattr(sm, "_pipelined_multi_all_gather_and_consume") and hasattr(
        sm, "_pipelined_produce_and_all2all"
    ):
        # This is an optional PyTorch fast path. Older signatures do not
        # expose the flag that elides the additional all-gather write.
        ag = sm._pipelined_multi_all_gather_and_consume
        if "ag_out_needed" in inspect.signature(ag).parameters:
            return sm
    return None


def _kernel(linear, x: torch.Tensor, tokens: int):
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        # Narrow projections cannot hide the extra launches on Hopper.
        # Both the local K and N must be large enough for overlap.
        or linear.weight.ndim != 2
        or min(linear.weight.shape) < 2048
        or x.shape[1] % 16
        or torch.cuda.is_current_stream_capturing()
        or _pipelines() is None
    ):
        return None
    kernel = getattr(linear.quant_method, "fp8_linear", None)
    if isinstance(kernel, FlashInferFp8DeepGEMMDynamicBlockScaledKernel):
        # Choose using the full projection size. A small shard must not
        # independently switch a DeepGEMM projection to FlashInfer swapAB.
        if tokens < 32:
            return None
        kernel = kernel.fallback
    if isinstance(kernel, CutlassFP8ScaledMMLinearKernel):
        # Dynamic tensor-wide scales cannot be computed independently per shard.
        if (
            kernel.input_quant_key() is not None
            and linear.weight.shape == (x.size(1), kernel.logical_output_size)
            and kernel.logical_output_size % 16 == 0
        ):
            return kernel
        return None
    if isinstance(kernel, DeepGemmFp8BlockScaledMMKernel):
        return kernel
    return None


def fp8_ag_gemm(
    linear: ColumnParallelLinear, x: torch.Tensor, num_tokens: int
) -> torch.Tensor | None:
    # On H20 the extra launches dominate at small per-rank token counts.
    if x.size(0) < 2048:
        return None
    kernel = _kernel(linear, x, num_tokens)
    if kernel is None:
        return None
    tp = get_tp_group()
    m = x.size(0)
    bias = None if linear.skip_bias_add else linear.bias
    block = not isinstance(kernel, CutlassFP8ScaledMMLinearKernel)
    if block:
        if m % 4 or (tp.world_size == 2 and m < 4096):
            return None
        params = FP8BlockParams.from_layer(linear)
        q, scales = kernel.quant_fp8(
            x.contiguous(),
            params.input_scale,
            params.input_scale_ub,
            use_triton=kernel.use_triton,
        )
        width = params.weight.size(0)
    else:
        w, ws, xs, ub = kernel._get_layer_params(linear)
        q, scales = kernel.quant_fp8(x.contiguous(), xs, ub)
        width = kernel.logical_output_size

    # Preserve column-major block scales. Reject layouts with hidden padding
    # instead of asking symmetric memory to reinterpret their strides.
    transposed = not scales.is_contiguous()
    wire = scales.t() if transposed else scales
    if not wire.is_contiguous() or q.shape != x.shape:
        return None
    shards = [q.contiguous(), wire.reshape(-1)]
    gathered = [a.new_empty((a.size(0) * tp.world_size, *a.shape[1:])) for a in shards]
    output = x.new_empty((m * tp.world_size, width))

    def consume(parts: list[torch.Tensor], rank: int) -> None:
        data, flat = parts
        scale = flat.view_as(wire)
        if transposed:
            scale = scale.t()
        dest = output.narrow(0, rank * m, m)
        if block:
            result = kernel.apply_block_scaled_mm(
                A=data, B=params.weight, As=scale, Bs=params.block_scale
            )
            if bias is not None:
                result = result + bias
            dest.copy_(result)
        else:
            # Aligned CUTLASS projections can write directly to their final slice.
            torch.ops._C.cutlass_scaled_mm(dest, data, w, scale, ws, bias)

    _pipelines()._pipelined_multi_all_gather_and_consume(
        shards, consume, gathered, tp.device_group.group_name, ag_out_needed=False
    )
    return output[:num_tokens]


def fp8_gemm_rs(linear: RowParallelLinear, x: torch.Tensor) -> torch.Tensor | None:
    # Keep the original reduction for larger TP groups. Accumulating
    # gathered partials locally changes the BF16 reduction tree at TP > 2.
    tp = get_tp_group()
    if tp.world_size != 2 or x.size(0) < 2048 * tp.world_size:
        return None
    kernel = _kernel(linear, x, x.size(0))
    if not isinstance(kernel, CutlassFP8ScaledMMLinearKernel):
        return None
    pad = -x.size(0) % tp.world_size
    parts = x.chunk(tp.world_size)
    bias = linear.bias if linear.tp_rank == 0 and not linear.skip_bias_add else None
    partials = x.new_empty((x.size(0) + pad, linear.output_size))
    w, ws, xs, ub = kernel._get_layer_params(linear)

    def produce(rank: int, dest: torch.Tensor) -> None:
        q, scales = kernel.quant_fp8(parts[rank].contiguous(), xs, ub)
        # For an odd token count only the last TP2 shard is short. Pad
        # the output after GEMM to avoid copying the entire input or adding
        # bias to the padding row.
        if pad and rank == tp.world_size - 1:
            dest[-pad:].zero_()
            dest = dest[:-pad]
        torch.ops._C.cutlass_scaled_mm(dest, q, w, scales, ws, bias)

    _pipelines()._pipelined_produce_and_all2all(
        produce, partials, tp.device_group.group_name
    )
    # TP2 has exactly one peer. A pairwise add avoids a generic reduction.
    left, right = partials.chunk(2)
    return left + right
