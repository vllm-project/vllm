# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Ergo sublayer boundary with its all-reduce fused in: one launch per
boundary, what the stock all-reduce(s) followed by `residual_norm` compute.

Each rank multicasts its BF16 partial rows into Lamport mailboxes (Muse
Spark's, `[3, tp, capacity, H]`): the attention boundary's o_proj partial
(one part), or the MoE boundary's routed and shared-expert partials (two
parts, one mailbox each). The consumer (grid `(m, 8)`, clusters of 8
CTAs of 128 threads, 8 columns per thread) polls every rank's fragments,
sums them in rank order in FP32 and rounds once to BF16, re-arms the slots,
then per row in FP32:

    shared = bf16(shared / sqrt(mean(shared**2) + eps) * shared_scale)
    branch = bf16(branch + shared)                       # two parts only
    branch = branch * rsqrt(mean(branch**2) + eps) * post_weight
    stream = branch_coef * branch + residual_coef * stream  # in place
    out = bf16(stream * rsqrt(mean(stream**2) + eps) * next_weight)

All weights are FP32. Not bitwise the stock path: the stock all-reduce sums
in its own order, and the gated add is fused differently.

The MoE boundary first finalizes and publishes this rank's routed partial
itself: per token, the sum over its local routes of
`weight * bf16(route * rsqrt(mean(route**2) + eps) * expert_norm[slot])`
(the stock `fused_post_expert_finalize` with `round_routes`; each route's
sum of squares is the cluster's 32 warp sums exchanged through distributed
shared memory), multicast into this rank's slot. Its CTAs are the routed
mailbox's only producers and consumers, each of its own fragments, so each
CTA keeps that mailbox's Lamport stage in a counter of its own. It counts the
shared-expert mailbox's stage the same way rather than reading the
publisher's ACTIVE_STAGE, so that it need not run after the publisher (on
another stream): the publisher still takes NEXT_STAGE, which this boundary
advances.
"""

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cu_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr
from cutlass.cute.runtime import make_fake_compact_tensor

from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.dual_norm import (  # noqa: E501
    CLUSTER_N,
    INV_H,
    NSLOT,
    NWARPS,
    THREADS,
    _row_sum4,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.host import (
    assert_not_capturing,
    resolve_kernel,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.mailbox import (
    SPIN_TIMEOUT_NS,
    LamportMailbox,
    spin_deadline,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.policy import (
    FP32_ADDS,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.primitives import (  # noqa: E501
    ACTIVE_STAGE,
    LAMPORT_GENERATIONS,
    NEXT_STAGE,
    VEC_BF16,
    bf16x8_to_packed_u32x4,
    current_cu_stream,
    fragment_has_negative_zero,
    load_bf16x8_as_f32,
    load_f32x8,
    load_global_u32x4,
    load_volatile_u32,
    make_fake_dynamic_compact_tensor,
    map_shared_to_peer,
    sanitize_negative_zero_u32x4,
    stmc_bf16x8,
    store_f32x8,
    store_global_u32,
    store_global_u32x4,
    store_lamport_sentinel_u32x4,
    store_shared_cluster_f32,
    to_cute,
    to_cute_dynamic,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.oproj.all_reduce_dual_norm import (  # noqa: E501
    rank_order_sum,
)

H = 8192
TOP_K = 8
ROUNDS = 3
SMEM_BYTES = ROUNDS * 8 + 4 * NSLOT * ROUNDS * 4 + 16
# The MoE boundary's route sums of squares [TOP_K, NSLOT].
FINALIZE_SMEM_BYTES = TOP_K * NSLOT * 4


def tree_row_sum(buf, mbar, tidx, lane, warp, rank):
    """Muse's `dual_norm.tree_row_sum` over `ROUNDS` cluster rounds: round i
    through `buf` [4, ROUNDS * NSLOT] columns i * NSLOT .. and `mbar + i`."""
    parts = tuple(
        cute.make_tensor(
            buf.iterator + 4 * NSLOT * i, cute.make_layout((4, NSLOT), stride=(1, 4))
        )
        for i in range(ROUNDS)
    )
    zero = Float32(0.0)

    def row_sum(value, round_index):
        total, _, _, _ = _row_sum4(
            value,
            zero,
            zero,
            zero,
            parts[round_index],
            mbar + round_index,
            tidx,
            lane,
            warp,
            rank,
        )
        return total

    return row_sum


class _ErgoBoundaryKernel:
    def __init__(
        self,
        *,
        tp: int,
        rank: int,
        capacity: int,
        parts: int,
        eps: float,
        expert_eps: float,
        timeout_ns: int,
    ) -> None:
        self.tp, self.rank, self.capacity, self.parts = tp, rank, capacity, parts
        self.eps, self.expert_eps, self.timeout_ns = eps, expert_eps, timeout_ns

    @cute.jit
    def __call__(
        self,
        mailbox: cute.Tensor,
        stage_state: cute.Tensor,
        shared_mailbox: cute.Tensor,
        shared_stage_state: cute.Tensor,
        stream_rows: cute.Tensor,
        post_weight: cute.Tensor,
        branch_coef: cute.Tensor,
        residual_coef: cute.Tensor,
        next_weight: cute.Tensor,
        shared_scale: cute.Tensor,
        out: cute.Tensor,
        routes: cute.Tensor,
        permuted_idx: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        norm_scale: cute.Tensor,
        cta_stages: cute.Tensor,
        multicast: Int64,
        local_offset: Int32,
        num_local: Int32,
        m: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            mailbox,
            stage_state,
            shared_mailbox,
            shared_stage_state,
            stream_rows,
            post_weight,
            branch_coef,
            residual_coef,
            next_weight,
            shared_scale,
            out,
            routes,
            permuted_idx,
            topk_ids,
            topk_weights,
            norm_scale,
            cta_stages,
            multicast,
            local_offset,
            num_local,
        ).launch(
            grid=(m, CLUSTER_N, 1),
            block=(THREADS, 1, 1),
            cluster=(1, CLUSTER_N, 1),
            smem=SMEM_BYTES + (FINALIZE_SMEM_BYTES if self.parts == 2 else 0),
            stream=stream,
            use_pdl=True,
        )

    @cute.jit
    def slot(self, stage: Uint32, r: int, token: Int32, column: Int64) -> Int64:
        """Element offset of rank `r`'s fragment `column` of row `token`."""
        return (
            (Int64(stage) * self.tp + Int64(r)) * self.capacity + Int64(token)
        ) * H + column

    @cute.kernel
    def kernel(
        self,
        mailbox: cute.Tensor,
        stage_state: cute.Tensor,
        shared_mailbox: cute.Tensor,
        shared_stage_state: cute.Tensor,
        stream_rows: cute.Tensor,
        post_weight: cute.Tensor,
        branch_coef: cute.Tensor,
        residual_coef: cute.Tensor,
        next_weight: cute.Tensor,
        shared_scale: cute.Tensor,
        out: cute.Tensor,
        routes: cute.Tensor,
        permuted_idx: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        norm_scale: cute.Tensor,
        cta_stages: cute.Tensor,
        multicast: Int64,
        local_offset: Int32,
        num_local: Int32,
    ) -> None:
        tp, parts = self.tp, self.parts
        mailboxes = (mailbox, shared_mailbox)
        stage_states = (stage_state, shared_stage_state)
        tidx, _, _ = cute.arch.thread_idx()
        token, cy, _ = cute.arch.block_idx()
        smem = cu_utils.SmemAllocator()
        mbar = smem.allocate_array(cutlass.Int64, num_elems=ROUNDS)
        buf = smem.allocate_tensor(
            Float32,
            cute.make_layout((4, NSLOT * ROUNDS), stride=(1, 4)),
            byte_alignment=16,
        )
        squares = None
        if const_expr(parts == 2):
            squares = smem.allocate_array(Float32, num_elems=TOP_K * NSLOT)
        fragment = cy * THREADS + tidx
        column = Int64(fragment) * VEC_BF16
        row_element = Int64(token) * H + column

        # Weights do not change between calls: load before the PDL wait.
        post_w = load_f32x8(post_weight, column)
        branch_c = load_f32x8(branch_coef, column)
        residual_c = load_f32x8(residual_coef, column)
        next_w = load_f32x8(next_weight, column)
        scale = post_w
        if const_expr(parts == 2):
            scale = load_f32x8(shared_scale, column)
        if tidx == 0:
            for i in cutlass.range_constexpr(ROUNDS):
                cute.arch.mbarrier_init(mbar + i, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        rank = cute.arch.block_idx_in_cluster()

        cute.arch.griddepcontrol_wait()
        # The next kernel may start its weight loads now; it reads our outputs
        # only after its own wait (for our completion).
        cute.arch.griddepcontrol_launch_dependents()
        residual = load_f32x8(stream_rows, row_element)

        stages = [
            load_volatile_u32(stage_states[p].iterator + ACTIVE_STAGE)
            for p in range(parts)
        ]
        own_stage = Int64(token) * CLUSTER_N + cy
        if const_expr(parts == 2):
            stages = [
                Uint32(cta_stages[p * self.capacity * CLUSTER_N + own_stage])
                for p in range(parts)
            ]
            self.finalize(
                routes, permuted_idx, topk_ids, topk_weights, norm_scale,
                multicast, local_offset, num_local, stages[0], token, column,
                squares, tidx, lane, warp, rank,
            )  # fmt: skip
        packed = cute.make_rmem_tensor(cute.make_layout((parts, tp, 4)), Uint32)
        packed.fill(Uint32(0))
        deadline = Int64(0)
        # Always true; a runtime value keeps the poll a device loop.
        dirty = fragment >= Int32(0)
        while dirty:
            dirty = False
            for p in cutlass.range_constexpr(parts):
                for r in cutlass.range_constexpr(tp):
                    src = self.slot(stages[p], r, token, column)
                    ptr = cute.make_ptr(
                        BFloat16,
                        (mailboxes[p].iterator + src).llvm_ptr,
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    got = load_global_u32x4(ptr, volatile=True)
                    dirty = dirty | fragment_has_negative_zero(got)
                    for w in cutlass.range_constexpr(4):
                        packed[p, r, w] = got[w]
            if dirty:
                deadline = spin_deadline(deadline, self.timeout_ns)
        if token == 0 and fragment == 0:
            for p in cutlass.range_constexpr(parts):
                if const_expr(p == 1 or parts == 1):
                    store_global_u32(
                        stage_states[p].iterator + NEXT_STAGE,
                        (stages[p] + Uint32(1)) % Uint32(LAMPORT_GENERATIONS),
                    )
        if const_expr(parts == 2):  # noqa: SIM102 (compile-time, then runtime)
            if tidx == 0:
                # Also the rows this step does not run (token + m, ...): every
                # counter stays at the publisher's NEXT_STAGE whatever m is.
                m, _, _ = cute.arch.grid_dim()
                for row in cutlass.range(token, self.capacity, m, unroll=1):
                    for p in cutlass.range_constexpr(parts):
                        cta_stages[(p * self.capacity + row) * CLUSTER_N + cy] = Int32(
                            (stages[p] + Uint32(1)) % Uint32(LAMPORT_GENERATIONS)
                        )
        sums = [
            rank_order_sum(packed[p, None, None], tp, FP32_ADDS, self.capacity, False)
            .load()
            .to(BFloat16)
            .to(Float32)
            for p in range(parts)
        ]
        branch, shared = sums[0], sums[-1]
        for p in cutlass.range_constexpr(parts):
            for r in cutlass.range_constexpr(tp):
                src = self.slot(stages[p], r, token, column)
                store_lamport_sentinel_u32x4(
                    Int64((mailboxes[p].iterator + src).toint())
                )

        if const_expr(parts == 1):
            # (The finalize's exchange already waited for every peer.)
            cute.arch.cluster_wait()
        row_sum = tree_row_sum(buf, mbar, tidx, lane, warp, rank)
        eps = Float32(self.eps)
        if const_expr(parts == 2):
            shared_sum = row_sum(
                (shared * shared).reduce(cute.ReductionOp.ADD, 0.0, 0), 2
            )
            rms = cute.math.sqrt(shared_sum * INV_H + eps)
            shared = (shared / rms * scale).to(BFloat16).to(Float32)
            branch = (branch + shared).to(BFloat16).to(Float32)
        post_sum = row_sum((branch * branch).reduce(cute.ReductionOp.ADD, 0.0, 0), 0)
        branch = branch * cute.math.rsqrt(post_sum * INV_H + eps) * post_w
        residual = branch_c * branch + residual_c * residual
        next_sum = row_sum(
            (residual * residual).reduce(cute.ReductionOp.ADD, 0.0, 0), 1
        )
        result = residual * cute.math.rsqrt(next_sum * INV_H + eps) * next_w
        # No CTA may exit while a peer still reads its shared memory.
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        store_f32x8(stream_rows, row_element, residual)
        store_global_u32x4(
            Int64((out.iterator + row_element).toint()),
            bf16x8_to_packed_u32x4(result.to(BFloat16)),
        )

    @cute.jit
    def finalize(
        self,
        routes, permuted_idx, topk_ids, topk_weights, norm_scale, multicast,
        local_offset, num_local, stage, token, column, squares, tidx, lane, warp,
        rank,
    ) -> None:  # fmt: skip
        """This rank's routed partial of row `token`, columns `column` .. + 7,
        multicast into the routed mailbox at `stage`;
        waits for every peer of the cluster."""
        values = cute.make_rmem_tensor(cute.make_layout((TOP_K, VEC_BF16)), Float32)
        scales = cute.make_rmem_tensor(cute.make_layout((TOP_K, VEC_BF16)), Float32)
        rows = cute.make_rmem_tensor(cute.make_layout((TOP_K,)), Int32)
        slots = cute.make_rmem_tensor(cute.make_layout((TOP_K,)), Int32)
        route_weights = cute.make_rmem_tensor(cute.make_layout((TOP_K,)), Float32)
        cute.arch.cluster_wait()
        # Every load is issued before the first exchange: the routes' indices,
        # then their rows, norm scales and weights.
        for k in cutlass.range_constexpr(TOP_K):
            route = Int64(token) * TOP_K + k
            rows[k] = permuted_idx[route]
            slots[k] = topk_ids[route] - local_offset
            route_weights[k] = topk_weights[route]
        for k in cutlass.range_constexpr(TOP_K):
            slot = slots[k]
            if rows[k] < 0 or Uint32(slot) >= Uint32(num_local):
                slot = Int32(-1)
            slots[k] = slot
            values[k, None].fill(0.0)
            scales[k, None].fill(0.0)
            if slot >= 0:
                values[k, None].store(
                    load_bf16x8_as_f32(routes, Int64(rows[k]) * H + column)
                )
                scales[k, None].store(load_f32x8(norm_scale, Int64(slot) * H + column))
        for k in cutlass.range_constexpr(TOP_K):
            x = values[k, None].load()
            square = (x * x).reduce(cute.ReductionOp.ADD, 0.0, 0)
            for offset in (16, 8, 4, 2, 1):
                square = square + cute.arch.shuffle_sync_bfly(square, offset=offset)
            if lane < CLUSTER_N:
                peer = map_shared_to_peer(
                    squares + (k * NSLOT + rank * NWARPS + warp), lane
                )
                store_shared_cluster_f32(peer, square)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        acc = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
        acc.fill(0.0)
        eps = Float32(self.expert_eps)
        for k in cutlass.range_constexpr(TOP_K):
            total = Float32(0.0)
            for s in cutlass.range_constexpr(NSLOT):
                total = total + cute.arch.load(
                    (squares + (k * NSLOT + s)).llvm_ptr, Float32
                )
            if slots[k] >= 0:
                y = values[k, None].load() * cute.math.rsqrt(total * INV_H + eps)
                y = (y * scales[k, None].load()).to(BFloat16).to(Float32)
                acc.store(acc.load() + y * route_weights[k])
        element = (
            (Int64(stage) * self.tp + self.rank) * self.capacity + Int64(token)
        ) * H + column
        stmc_bf16x8(
            multicast + element * 2,
            sanitize_negative_zero_u32x4(
                bf16x8_to_packed_u32x4(acc.load().to(BFloat16))
            ),
        )


@functools.cache
def _compile(
    tp: int,
    rank: int,
    capacity: int,
    parts: int,
    eps: float,
    expert_eps: float,
    mailbox_numel: int,
    local_experts: int,
):
    assert_not_capturing("the Ergo boundary")
    vector = make_fake_compact_tensor(Float32, (H,), assumed_align=32)
    mailbox = make_fake_compact_tensor(BFloat16, (mailbox_numel,), assumed_align=16)
    stage = make_fake_compact_tensor(Int32, (2,), assumed_align=4)
    index = make_fake_dynamic_compact_tensor(Int32, alignment=4, divisibility=TOP_K)
    return cute.compile(
        _ErgoBoundaryKernel(
            tp=tp,
            rank=rank,
            capacity=capacity,
            parts=parts,
            eps=eps,
            expert_eps=expert_eps,
            timeout_ns=SPIN_TIMEOUT_NS,
        ),
        mailbox,
        stage,
        mailbox,
        stage,
        make_fake_dynamic_compact_tensor(Float32, alignment=32, divisibility=H),
        vector,
        vector,
        vector,
        vector,
        vector,
        make_fake_dynamic_compact_tensor(BFloat16, alignment=16, divisibility=H),
        make_fake_dynamic_compact_tensor(BFloat16, alignment=16, divisibility=H),
        index,
        index,
        make_fake_dynamic_compact_tensor(Float32, alignment=4, divisibility=TOP_K),
        make_fake_compact_tensor(Float32, (local_experts * H,), assumed_align=32),
        make_fake_compact_tensor(Int32, (2 * capacity * CLUSTER_N,), assumed_align=4),
        Int64(0),
        Int32(0),
        Int32(local_experts),
        Int32(capacity),
        current_cu_stream(),
    )


@functools.cache
def moe_resident_rows(tp: int, local_experts: int) -> int:
    """Rows the MoE boundary keeps co-resident on an idle GPU (one 8-CTA
    cluster per row). Its clusters publish their routed rows and spin on the
    peers' clusters of the same rows, so a grid that needs a second wave could
    wait on clusters a peer has not started. The same on every rank."""
    compiled = _compile(tp, 0, 1, 2, 1e-6, 1e-6, 3 * tp * H, local_experts)
    _, function = resolve_kernel(compiled, torch.accelerator.current_device_index())
    config = cuda.CUlaunchConfig()
    config.gridDimX, config.gridDimY, config.gridDimZ = 1, CLUSTER_N, 1
    config.blockDimX, config.blockDimY, config.blockDimZ = THREADS, 1, 1
    config.sharedMemBytes = SMEM_BYTES + FINALIZE_SMEM_BYTES
    cluster = cuda.CUlaunchAttribute()
    cluster.id = cuda.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    cluster.value.clusterDim.x, cluster.value.clusterDim.y = 1, CLUSTER_N
    cluster.value.clusterDim.z = 1
    config.attrs, config.numAttrs = [cluster], 1
    status, clusters = cuda.cuOccupancyMaxActiveClusters(function, config)
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"boundary occupancy query failed: {status}")
    return int(clusters)


class FusedBoundary:
    """`parts` mailboxes of H columns over the TP group (the branch's, then
    the shared expert's), shared by every boundary of its kind, and the
    publisher. Construction is collective."""

    def __init__(
        self, group, *, tp: int, rank: int, capacity: int, parts: int, device
    ) -> None:
        assert_not_capturing("FusedBoundary")
        self.parts, self.capacity = parts, capacity
        self.mailboxes = tuple(
            LamportMailbox(
                group, tp=tp, rank=rank, capacity=capacity, width=H, device=device
            )
            for _ in range(parts)
        )
        self.publisher = self.mailboxes[0].compile_publish()
        # Each consumer CTA's Lamport stage of both mailboxes (two parts).
        self.cta_stages = torch.zeros(
            2 * capacity * CLUSTER_N, dtype=torch.int32, device=device
        )

    def bind(
        self,
        eps: float,
        layer_weights: tuple[torch.Tensor | None, ...],
        experts: tuple[torch.Tensor, int, float] | None = None,
    ):
        """`layer_weights`: (post_weight, branch_coef, residual_coef,
        next_weight, shared_scale or None), FP32 [H] each. `experts` (two
        parts only): the per-expert norm scales FP32 [local experts, H], the
        first local expert and the norms' eps."""
        if (experts is not None) != (self.parts == 2):
            raise ValueError("the experts' finalize goes with two parts")
        mailbox = self.mailboxes[0]
        norm_scale, local_offset, expert_eps = (
            experts
            if experts is not None
            else (torch.zeros(1, H, device=self.cta_stages.device), 0, 0.0)
        )
        local = norm_scale.numel() // H
        consumer = _compile(
            mailbox.tp,
            mailbox.rank,
            self.capacity,
            self.parts,
            float(eps),
            float(expert_eps),
            mailbox.tensor.numel(),
            local,
        )
        *weights, shared_scale = layer_weights
        if (shared_scale is not None) != (self.parts == 2):
            raise ValueError("the shared-expert scale goes with two parts")
        views = []
        for weight in (
            *weights,
            shared_scale if shared_scale is not None else weights[0],
        ):
            if weight is None or weight.shape != (H,) or weight.dtype != torch.float32:
                raise ValueError(f"boundary weights must be FP32 [{H}]")
            views.append(to_cute(weight.contiguous(), 32))
        if experts is not None and (
            norm_scale.dtype != torch.float32 or norm_scale.shape != (local, H)
        ):
            raise ValueError(f"expert norm scales must be FP32 [local, {H}]")
        finalize = (
            to_cute(norm_scale.contiguous().view(-1), 32),
            to_cute(self.cta_stages, 4),
            Int64(mailbox.multicast),
            Int32(local_offset),
            Int32(local),
        )
        return BoundBoundary(self, consumer, tuple(views), finalize)


class BoundBoundary:
    def __init__(
        self, owner: FusedBoundary, consumer, views: tuple, finalize: tuple
    ) -> None:
        self.owner, self.consumer, self.views = owner, consumer, views
        self.finalize = finalize
        first, last = owner.mailboxes[0], owner.mailboxes[-1]
        self.mailbox_views = (
            first.view,
            first.stage_view,
            last.view,
            last.stage_view,
        )
        # The two-part arguments of a one-part boundary (unused).
        device = owner.cta_stages.device
        index = torch.zeros(TOP_K, dtype=torch.int32, device=device)
        self.no_routes = (
            to_cute_dynamic(
                torch.zeros(H, dtype=torch.bfloat16, device=device), 16, divisibility=H
            ),
            to_cute_dynamic(index, 4, divisibility=TOP_K),
            to_cute_dynamic(index, 4, divisibility=TOP_K),
            to_cute_dynamic(index.float(), 4, divisibility=TOP_K),
        )

    def run(
        self,
        partial: torch.Tensor | None,
        stream: torch.Tensor,
        out: torch.Tensor,
        routes: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        """All-reduce this rank's partials and run the boundary: `stream`
        (FP32 `[m, H]`) in place, `out` (BF16 `[m, H]`). One part: `partial`
        (BF16 `[m, H]`) is published into the mailbox, or None when its
        producer has already written this rank's slot. Two parts: `routes`
        (this rank's expert GEMM2 rows BF16 `[rows, H]`, the routes' permuted
        rows int32 `[m, 8]`, ids int32 `[m, 8]` and weights FP32 `[m, 8]`)
        are finalized into the routed mailbox here; the shared expert's
        producer always publishes its own."""
        owner = self.owner
        m = stream.shape[0]
        assert 1 <= m <= owner.capacity
        assert stream.shape == (m, H) and stream.dtype == torch.float32
        assert out.shape == (m, H) and out.dtype == torch.bfloat16
        assert (routes is not None) == (owner.parts == 2)
        if partial is not None:
            assert owner.parts == 1
            assert partial.shape == (m, H) and partial.is_contiguous()
            owner.mailboxes[0].publish(owner.publisher, partial)
        if routes is None:
            route_views = self.no_routes
        else:
            rows, permuted, ids, weights = routes
            assert rows.shape[1] == H and rows.is_contiguous()
            assert permuted.shape == ids.shape == weights.shape == (m, TOP_K)
            assert permuted.dtype == ids.dtype == torch.int32
            assert weights.dtype == torch.float32
            route_views = (
                to_cute_dynamic(rows.view(-1), 16, divisibility=H),
                to_cute_dynamic(permuted.contiguous().view(-1), 4, divisibility=TOP_K),
                to_cute_dynamic(ids.contiguous().view(-1), 4, divisibility=TOP_K),
                to_cute_dynamic(weights.contiguous().view(-1), 4, divisibility=TOP_K),
            )
        self.consumer(
            *self.mailbox_views,
            to_cute_dynamic(stream.flatten(), 32, divisibility=H),
            *self.views,
            to_cute_dynamic(out.flatten(), 16, divisibility=H),
            *route_views,
            *self.finalize,
            Int32(m),
            current_cu_stream(),
        )
