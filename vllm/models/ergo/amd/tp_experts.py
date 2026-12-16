# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's tensor-parallel routed experts (no expert parallelism) on AITER's
MXFP4 experts: w1 sharded along the intermediate dim, w2 by its output
(hidden) rows and whole along the intermediate dim.

Each rank runs stage 1 on its intermediate slice and all-gathers the
intermediate (MXFP8 where the experts' activations resolve to MXFP8), then
runs stage 2 at full depth on its hidden rows. The per-expert norm needs each
route's sum of squares over the whole hidden dim: the ranks all-reduce their
fp32 partial sums, normalize and weight their own columns, and all-gather the
routed rows. No routed partial sum crosses ranks. The shared expert's partial
is all-reduced beside the chain. The monokernel reads the same tensors
(`mono.stages.tpx`).
"""

import torch

from vllm.distributed import get_tp_group
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.model_executor.utils import copy_weight_
from vllm.triton_utils import tl, triton

from .ops.moe import _relu2_routes_block_m

# Fewest routes whose intermediate is gathered as MXFP8: below, quantizing
# costs more than the FP8 stage 2 saves.
MXFP8_MIN_ROUTES = 512
# CK-Tile block_m of the MXFP8 stage 2.
MXFP8_BLOCK_M = 32
# Fewest tokens whose routed rows are gathered along dim 0 and interleaved by
# one copy; fewer take the last-dim all-gather.
GATHER_DIM0_MIN_TOKENS = 512
# Fewest rows whose shared all-reduce runs on the aux stream beside the chain;
# fewer are reduced at the chain's end.
AUX_SHARED_MIN_ROWS = 512
BLOCK = 1024


@triton.jit
def _route_ssq_kernel(rows_ptr, out_ptr, H, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for c in range(0, H, BLOCK):
        offs = c + tl.arange(0, BLOCK)
        x = tl.load(rows_ptr + row * H + offs, mask=offs < H, other=0.0)
        acc += x.to(tl.float32) * x.to(tl.float32)
    tl.store(out_ptr + row, tl.sum(acc, 0))


@triton.jit
def _finalize_slice_kernel(
    rows_ptr,
    ssq_ptr,
    scale_ptr,
    tw_ptr,
    ids_ptr,
    out_ptr,
    Hs,
    H,
    col0,
    eps,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """`fused_post_expert_finalize` (each route normed with its expert's
    scale, rounded, weighted, summed over the top-k) on columns
    `col0 .. col0 + Hs` from the whole-row sums of squares."""
    t = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < Hs
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(K):
        r = t * K + k
        expert = tl.load(ids_ptr + r).to(tl.int64)
        live = mask & (expert >= 0)
        x = tl.load(rows_ptr + r * Hs + cols, mask=live, other=0.0).to(tl.float32)
        w = tl.load(scale_ptr + expert * H + col0 + cols, mask=live, other=0.0)
        y = x * tl.rsqrt(tl.load(ssq_ptr + r) / H + eps) * w
        y = y.to(out_ptr.dtype.element_ty).to(tl.float32)
        acc += y * tl.load(tw_ptr + r).to(tl.float32)
    tl.store(out_ptr + t * Hs + cols, acc.to(out_ptr.dtype.element_ty), mask=mask)


class HsplitMxfp4MoEMethod(Mxfp4MoEMethod):
    """MXFP4 experts whose w2 each rank holds as `[E, hidden / tp,
    intermediate]` where the experts kernel is AITER's CK MXFP4 (BF16
    activations) and nothing is padded; the row-parallel layout otherwise."""

    def __init__(
        self, moe: FusedMoEConfig, activation_key: QuantKey | None = None
    ) -> None:
        super().__init__(moe, activation_key)
        self.w2_output_sharded = (
            self.mxfp4_backend == Mxfp4MoeBackend.AITER_MXFP4_BF16
            and not moe.has_bias
            and not moe.tp_shard_with_padding
        )

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> tuple[int, int]:
        sizes = super().maybe_roundup_sizes(
            hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config
        )
        self.w2_output_sharded &= sizes == (
            hidden_size,
            intermediate_size_per_partition,
        )
        return sizes

    def _w2_shape(self, hidden_size: int, intermediate_size: int) -> tuple[int, int]:
        if not self.w2_output_sharded:
            return super()._w2_shape(hidden_size, intermediate_size)
        tp_size = self.moe.moe_parallel_config.tp_size
        return hidden_size // tp_size, intermediate_size * tp_size


class ErgoRoutedExperts(RoutedExperts):
    """Ergo's routed experts. Tensor-parallel (no EP) MXFP4 experts take
    `HsplitMxfp4MoEMethod`, and their w2 then loads this rank's hidden rows
    with the whole intermediate."""

    @property
    def w2_output_sharded(self) -> bool:
        return getattr(self.quant_method, "w2_output_sharded", False)

    def _get_quant_method(self, prefix, quant_config, moe_config):
        quant_method = super()._get_quant_method(prefix, quant_config, moe_config)
        parallel = moe_config.moe_parallel_config
        if (
            type(quant_method) is Mxfp4MoEMethod
            and parallel.tp_size > 1
            and not parallel.use_ep
        ):
            quant_method = HsplitMxfp4MoEMethod(
                moe_config, activation_key=quant_method.activation_key
            )
        return quant_method

    def _load_w2(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        loaded_weight: torch.Tensor,
        tp_rank: int,
        load_full: bool = False,
    ):
        if not self.w2_output_sharded or loaded_weight.ndim == 0:
            return super()._load_w2(
                expert_data, shard_dim, loaded_weight, tp_rank, load_full
            )
        dim = self._get_hidden_dim(shard_dim, expert_data.ndim)
        rows = expert_data.shape[dim]
        copy_weight_(expert_data, loaded_weight.narrow(dim, rows * tp_rank, rows))


class HsplitExperts:
    """One layer's routed experts on the output-sharded w2: writes the
    finalized routed rows (each route normed with its expert's scale and
    weighted, summed over the top-k) into `output`, and all-reduces the
    layer's shared expert partial (`moe._tp_shared`)."""

    def __init__(self, moe, experts, mxfp8: bool):
        self.moe, self.experts, self.mxfp8 = moe, experts, mxfp8
        self.routed: RoutedExperts = moe.experts.routed_experts
        routed, self.eps = self.routed, moe.eps
        # the aux stream of the shared all-reduce, from its fork to its join
        self._aux: torch.cuda.Stream | None = None
        self._forked = False
        tp = get_tp_group()
        self.tp_size, self.tp_rank = tp.world_size, tp.rank_in_group
        num_experts, hidden_slice, _ = routed.w2_weight.shape
        self.hidden = hidden_slice * self.tp_size
        # Shape stand-ins for AITER's size inference (never read): a
        # row-parallel w2 for stage 1, and for stage 2 a w1 whose packed K is
        # the hidden slice.
        like = torch.empty(1, dtype=torch.uint8, device=routed.w2_weight.device)
        inter_slice = routed.w13_weight.shape[1]
        self._w2_like = like.expand(num_experts, self.hidden, inter_slice // 2)
        self._w1_like = like.expand(num_experts, 1, hidden_slice // 2)

    def fork_shared_all_reduce(self, shared: torch.Tensor) -> None:
        """Start the all-reduce of the shared partial `shared`, in place, on
        the aux stream for an eager step of at least `AUX_SHARED_MIN_ROWS`
        rows (an output allocated there would stay in that stream's pool).
        The chain joins it before its first collective, so no two collectives
        run at once; otherwise the chain reduces it at its end."""
        from vllm.utils.torch_utils import aux_stream
        from vllm.v1.worker.ubatching import dbo_enabled

        pynccl = getattr(get_tp_group().device_communicator, "pynccl_comm", None)
        stream = aux_stream()
        if (
            shared.shape[0] < AUX_SHARED_MIN_ROWS
            or stream is None
            or pynccl is None
            or pynccl.disabled
            or dbo_enabled()
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            pynccl.all_reduce(shared, out_tensor=shared)
        self._aux, self._forked = stream, True

    def _join_shared(self) -> None:
        if self._aux is not None:
            torch.cuda.current_stream().wait_stream(self._aux)
            self._aux = None

    def __call__(
        self,
        output: torch.Tensor,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> None:
        from aiter import ActivationType, dtypes
        from aiter.fused_moe import cktile_moe_stage1, cktile_moe_stage2, moe_sorting
        from aiter.ops.quant import mxfp4_moe_sort_hip, per_1x32_mx_quant_hip

        tp = get_tp_group()
        qc = self.experts.quant_config
        w13, w2 = self.routed.w13_weight, self.routed.w2_weight
        num_experts, hidden_slice, _ = w2.shape
        num_tokens, top_k = topk_ids.shape
        num_routes = num_tokens * top_k
        topk_ids = topk_ids.to(torch.int32)
        ones = torch.ones(num_tokens, top_k, dtype=torch.float32, device=x.device)
        block_m = _relu2_routes_block_m(num_routes)
        sorted_ids, _, sorted_expert_ids, num_valid_ids, _ = moe_sorting(
            topk_ids, ones, num_experts, self.hidden, x.dtype,
            block_size=block_m, expert_mask=None, accumulate=False,
        )  # fmt: skip
        act = x.new_empty(num_tokens, top_k, w13.shape[1])
        cktile_moe_stage1(
            x, w13, self._w2_like, sorted_ids, sorted_expert_ids, num_valid_ids,
            act, top_k, block_m, None, qc.w1_scale,
            activation=ActivationType.Relu2, dtype=x.dtype,
        )  # fmt: skip
        act = act.view(num_routes, -1)
        act_scale = None
        self._join_shared()
        if self.mxfp8 and num_routes >= MXFP8_MIN_ROUTES:
            # A 32-wide block never crosses a rank's slice: the gathered
            # slices are the codes and scales of the whole intermediate.
            codes, scales = per_1x32_mx_quant_hip(
                act, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0, shuffle=False
            )
            act_scale = tp.all_gather(scales.view(torch.uint8), dim=-1)
            act = tp.all_gather(codes.view(torch.uint8), dim=-1).view(dtypes.fp8)
            block_m = MXFP8_BLOCK_M
        else:
            act = tp.all_gather(act, dim=-1)
        # Every route as its own top-1 row, so stage 2 writes each route's row;
        # the sort zeroes `routes`, which stage 2 accumulates into.
        sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, routes = (
            moe_sorting(
                topk_ids.view(-1, 1), ones.view(-1, 1), num_experts, hidden_slice,
                x.dtype, block_size=block_m, expert_mask=None,
            )
        )  # fmt: skip
        if act_scale is not None:
            inter = act.shape[-1]
            sorted_scale = torch.empty(
                triton.cdiv(sorted_ids.shape[0], 32) * 32,
                triton.cdiv(inter // 32, 8) * 8,
                dtype=dtypes.fp8_e8m0,
                device=x.device,
            )
            mxfp4_moe_sort_hip(
                sorted_scale, act_scale.view(dtypes.fp8_e8m0), sorted_ids,
                num_valid_ids, num_routes, inter,
            )  # fmt: skip
            act_scale = sorted_scale
        cktile_moe_stage2(
            act.view(num_routes, 1, -1), self._w1_like, w2, sorted_ids,
            sorted_expert_ids, num_valid_ids, routes, 1, qc.w2_scale, act_scale,
            block_m, activation=ActivationType.Relu2, sorted_weights=sorted_weights,
        )  # fmt: skip
        ssq = torch.empty(num_routes, dtype=torch.float32, device=x.device)
        _route_ssq_kernel[(num_routes,)](
            routes, ssq, hidden_slice, BLOCK=BLOCK, num_warps=4
        )
        ssq = tp.all_reduce(ssq)
        mine = output.new_empty(num_tokens, hidden_slice)
        _finalize_slice_kernel[(num_tokens, triton.cdiv(hidden_slice, BLOCK))](
            routes, ssq, self.routed.expert_output_norm_scale,
            topk_weights.contiguous(), topk_ids, mine, hidden_slice, self.hidden,
            self.tp_rank * hidden_slice, self.eps, K=top_k, BLOCK=BLOCK, num_warps=4,
        )  # fmt: skip
        if num_tokens >= GATHER_DIM0_MIN_TOKENS:
            gathered = tp.all_gather(mine, dim=0).view(self.tp_size, num_tokens, -1)
            output.view(num_tokens, self.tp_size, -1).copy_(gathered.transpose(0, 1))
        else:
            output.copy_(tp.all_gather(mine, dim=-1))
        if self._forked:
            self._forked = False
        else:
            self.moe._tp_shared = tp.all_reduce(self.moe._tp_shared)
