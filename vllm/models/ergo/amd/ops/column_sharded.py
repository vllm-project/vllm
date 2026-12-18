# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Column-wise W2 sharding for Ergo TP-only (non-EP) MXFP4 MoE on ROCm.

Adapts the column-sharded W2 design from Muse Spark (#64461) to Ergo's
gate-only ReLU² MXFP4 experts (CK-Tile w4a16, BF16 activations) and per-expert
output RMSNorm (`[E, H]` scale, `weight_first=False`, `round_routes=True`).

Instead of all-reducing `[K, T, H]` partial routes across TP ranks before
RMSNorm, each rank holds `H / tp` output columns of `w2` with the full
intermediate dimension `I`:
  1. Stage 1 (K-sharded) produces `[T * K, I / tp]` ReLU² activations.
  2. All-gather along `I` produces `[T * K, I]` (half the bytes of `[K, T, H]`).
  3. Stage 2 (column-sharded) produces `[T, K, H / tp]` complete output slices.
  4. Local sum-of-squares `[T, K]` fp32 is all-reduced across TP ranks.
  5. Local RMSNorm + per-expert scale + top-k weighted sum produces `[T, H / tp]`.
  6. All-gather along `H` produces the full `[T, H]` routed output.
"""

from dataclasses import dataclass

import torch

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.triton_utils import tl, triton


@triton.jit
def _ergo_route_sum_squares_kernel(
    x_ptr,
    out_ptr,
    K,
    H,
    stride_xt,
    stride_xk,
    stride_out,
    BLOCK_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BLOCK_K)
    offs = tl.arange(0, BLOCK_H)
    k_mask = k < K
    h_mask = offs < H
    x = tl.load(
        x_ptr + t * stride_xt + k[:, None] * stride_xk + offs[None, :],
        mask=k_mask[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    tl.store(out_ptr + t * stride_out + k, tl.sum(x * x, axis=1), mask=k_mask)


@triton.jit
def _ergo_column_sharded_finalize_kernel(
    x_ptr,
    w_ptr,
    tw_ptr,
    ss_ptr,
    expert_ids_ptr,
    out_ptr,
    K,
    H_local,
    hidden_size,
    eps,
    stride_xt,
    stride_xk,
    stride_w,
    stride_twt,
    stride_sst,
    stride_ids,
    stride_out,
    BLOCK_H: tl.constexpr,
    ROUND_ROUTES: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H_local
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    x_row = x_ptr + t * stride_xt
    for k in range(K):
        slot = tl.load(expert_ids_ptr + t * stride_ids + k)
        valid = slot >= 0
        x = tl.load(x_row + k * stride_xk + offs, mask=mask & valid, other=0.0).to(
            tl.float32
        )
        w = tl.load(
            w_ptr + slot.to(tl.int64) * stride_w + offs, mask=mask & valid, other=0.0
        ).to(tl.float32)
        ss = tl.load(ss_ptr + t * stride_sst + k)
        y = x * tl.rsqrt(ss / hidden_size + eps) * w
        if ROUND_ROUTES:
            y = y.to(out_ptr.dtype.element_ty).to(tl.float32)
        tw = tl.load(tw_ptr + t * stride_twt + k).to(tl.float32)
        acc += y * tw
    tl.store(
        out_ptr + t * stride_out + offs, acc.to(out_ptr.dtype.element_ty), mask=mask
    )


def ergo_route_sum_squares(routed: torch.Tensor) -> torch.Tensor:
    """`[T, K]` fp32 sums of squares of each route over this rank's columns."""
    T, K, H = routed.shape
    assert routed.stride(2) == 1
    out = torch.empty((T, K), dtype=torch.float32, device=routed.device)
    if T == 0:
        return out
    block_k = triton.next_power_of_2(K)
    block_h = triton.next_power_of_2(H)
    assert block_k * block_h <= 65536
    num_warps = 8 if block_k * block_h >= 4096 else 4
    _ergo_route_sum_squares_kernel[(T,)](
        routed,
        out,
        K,
        H,
        routed.stride(0),
        routed.stride(1),
        out.stride(0),
        BLOCK_K=block_k,
        BLOCK_H=block_h,
        num_warps=num_warps,
    )
    return out


def ergo_column_sharded_finalize(
    routed: torch.Tensor,
    weight_col: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    sum_squares: torch.Tensor,
    hidden_size: int,
    eps: float,
    out: torch.Tensor,
    *,
    round_routes: bool = True,
) -> torch.Tensor:
    """`out[t] = sum_k tw[t, k] * round(rms_norm(routed[t, k]) * w[id[t, k]])`
    on this rank's `H_local` columns."""
    T, K, H_local = routed.shape
    assert routed.stride(2) == 1 and out.stride(1) == 1
    assert weight_col.dim() == 2 and weight_col.shape[1] == H_local
    assert weight_col.stride(1) == 1
    assert topk_weights.shape == (T, K) and topk_weights.stride(1) == 1
    assert topk_ids.shape == (T, K) and topk_ids.stride(1) == 1
    assert sum_squares.shape == (T, K) and sum_squares.dtype == torch.float32
    assert out.shape == (T, H_local)
    if T == 0:
        return out
    block_h = triton.next_power_of_2(H_local)
    num_warps = 8 if block_h >= 4096 else 4
    _ergo_column_sharded_finalize_kernel[(T,)](
        routed,
        weight_col,
        topk_weights,
        sum_squares,
        topk_ids,
        out,
        K,
        H_local,
        hidden_size,
        eps,
        routed.stride(0),
        routed.stride(1),
        weight_col.stride(0),
        topk_weights.stride(0),
        sum_squares.stride(0),
        topk_ids.stride(0),
        out.stride(0),
        BLOCK_H=block_h,
        ROUND_ROUTES=round_routes,
        num_warps=num_warps,
    )
    return out


def all_to_all_w2_rows(x: torch.Tensor) -> torch.Tensor:
    """Re-shard `[E, H, c]` (intermediate-sharded) -> `[E, H / tp, tp * c]`
    (output-column-sharded, full intermediate dim) across TP ranks."""
    orig_dtype = x.dtype
    x_u8 = x.contiguous().view(torch.uint8)
    tp_size = get_tensor_model_parallel_world_size()
    num_experts, rows, cols = x_u8.shape
    assert rows % tp_size == 0
    rows_per_rank = rows // tp_size
    send = (
        x_u8.view(num_experts, tp_size, rows_per_rank, cols)
        .transpose(0, 1)
        .contiguous()
    )
    recv = torch.empty_like(send)
    torch.distributed.all_to_all_single(recv, send, group=get_tp_group().device_group)
    out = recv.permute(1, 2, 0, 3).reshape(num_experts, rows_per_rank, -1).contiguous()
    return out.view(orig_dtype)


def all_gather_columns(
    x: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """All-gather TP shards `[n, c]` along dim -1 into `[n, tp * c]`."""
    if not torch.cuda.is_current_stream_capturing():
        comm = getattr(get_tp_group().device_communicator, "aiter_ar_comm", None)
        if comm is not None and not comm.disabled and x.is_contiguous():
            ca = comm.aiter_ca
            row_bytes = x.shape[1] * x.element_size()
            max_chunk = ca.max_size // (ca.world_size * 2) // row_bytes
            rows = min(x.shape[0], max_chunk)
            if row_bytes % 16 == 0 and rows > 0 and ca.should_custom_ag(x[:rows]):
                if out is None:
                    out = x.new_empty(x.shape[0], x.shape[1] * ca.world_size)
                for start in range(0, x.shape[0], rows):
                    end = min(start + rows, x.shape[0])
                    ca.all_gather_unreg(x[start:end], out=out[start:end], dim=-1)
                return out
    gathered = tensor_model_parallel_all_gather(x, dim=-1)
    return gathered if out is None else out.copy_(gathered)


@dataclass
class ErgoColumnShardedDownWeights:
    """This rank's output rows of `w2` in AITER's a16w4 CK-Tile stage2 layout."""

    w2: torch.Tensor
    w2_scale: torch.Tensor
    hidden_size_full: int
    inter_dim_full: int

    @classmethod
    def from_raw_ksharded(
        cls, w2_raw: torch.Tensor, w2_scale_raw: torch.Tensor
    ) -> "ErgoColumnShardedDownWeights":
        from vllm._aiter_ops import rocm_aiter_ops

        num_experts, hidden_size_full, _ = w2_raw.shape
        w2_col = all_to_all_w2_rows(w2_raw)
        w2_scale_col = all_to_all_w2_rows(w2_scale_raw)
        inter_dim_full = w2_col.shape[-1] * 2

        fp4_dtype = torch.float4_e2m1fn_x2
        e8m0_dtype = torch.float8_e8m0fnu
        w2_shuf = rocm_aiter_ops.shuffle_weight_a16w4(w2_col.view(fp4_dtype), 16, False)
        w2_scale_shuf = rocm_aiter_ops.shuffle_scale_a16w4(
            w2_scale_col.view(e8m0_dtype).reshape(-1, w2_scale_col.shape[-1]),
            num_experts,
            False,
        )
        w2_shuf.is_shuffled = True
        return cls(
            w2=w2_shuf,
            w2_scale=w2_scale_shuf,
            hidden_size_full=hidden_size_full,
            inter_dim_full=inter_dim_full,
        )


def _colshard_block_m(num_routes: int) -> int:
    return 16 if num_routes < 2048 else 32 if num_routes < 8192 else 64


def rocm_aiter_relu2_mxfp4_routes_colshard(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    col_w2: ErgoColumnShardedDownWeights,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """Run stage 1 (K-sharded), all-gather activations along K, and run stage 2
    (column-sharded) returning `[num_tokens, top_k, H / tp]` unweighted routes."""
    from aiter import ActivationType
    from aiter.fused_moe import (
        cktile_moe_stage1,
        cktile_moe_stage2,
        moe_sorting,
    )

    num_tokens, top_k = topk_ids.shape
    num_experts = w1.shape[0]
    inter_local = w1.shape[1]
    hidden_full = col_w2.hidden_size_full
    hidden_local = col_w2.w2.shape[1]
    inter_full = col_w2.inter_dim_full

    block_m = _colshard_block_m(num_tokens * top_k)
    topk_ids = topk_ids.to(torch.int32)
    ones = torch.ones(
        num_tokens, top_k, dtype=torch.float32, device=hidden_states.device
    )

    sorted_ids, _, sorted_expert_ids, num_valid_ids, _ = moe_sorting(
        topk_ids,
        ones,
        num_experts,
        hidden_full,
        hidden_states.dtype,
        block_size=block_m,
        expert_mask=None,
        accumulate=False,
    )
    act_local = torch.empty(
        num_tokens,
        top_k,
        inter_local,
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    w2_s1_shape = w1.new_empty(1).expand(num_experts, hidden_full, inter_local // 2)
    cktile_moe_stage1(
        hidden_states,
        w1,
        w2_s1_shape,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        act_local,
        top_k,
        block_m,
        None,
        w1_scale,
        activation=ActivationType.Relu2,
        dtype=hidden_states.dtype,
    )

    act_full = all_gather_columns(act_local.view(num_tokens * top_k, inter_local))

    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, routes_col = (
        moe_sorting(
            topk_ids.view(-1, 1),
            ones.view(-1, 1),
            num_experts,
            hidden_local,
            hidden_states.dtype,
            block_size=block_m,
            expert_mask=None,
        )
    )
    w1_s2_shape = col_w2.w2.new_empty(1).expand(
        num_experts, inter_full, hidden_local // 2
    )
    cktile_moe_stage2(
        act_full.view(num_tokens * top_k, 1, inter_full),
        w1_s2_shape,
        col_w2.w2,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        routes_col,
        1,
        col_w2.w2_scale,
        None,
        block_m,
        activation=ActivationType.Relu2,
        sorted_weights=sorted_weights,
    )
    return routes_col.view(num_tokens, top_k, hidden_local)


def finalize_colshard_routes(
    routes_col: torch.Tensor,
    norm_scale_full: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    eps: float,
    output: torch.Tensor,
    *,
    norm_scale_col: torch.Tensor | None = None,
) -> torch.Tensor:
    """Finalize `[T, K, H/tp]` column-sharded routes into `output[T, H]`."""
    hidden_full = output.shape[-1]
    hidden_local = routes_col.shape[-1]
    if norm_scale_col is None:
        tp_rank = get_tensor_model_parallel_rank()
        start = tp_rank * hidden_local
        norm_scale_col = norm_scale_full[:, start : start + hidden_local].contiguous()

    ss = ergo_route_sum_squares(routes_col)
    ss = tensor_model_parallel_all_reduce(ss)
    out_local = torch.empty(
        routes_col.shape[0], hidden_local, dtype=output.dtype, device=output.device
    )
    ergo_column_sharded_finalize(
        routes_col,
        norm_scale_col,
        topk_weights,
        topk_ids,
        ss,
        hidden_full,
        eps,
        out_local,
        round_routes=True,
    )
    return all_gather_columns(out_local, out=output)
