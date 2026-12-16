# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo routing for decode batches of at most 16 tokens, in one launch: the
sigmoid of the FP32 router logits plus the correction bias, top-8 of 256
experts, the selected sigmoid scores renormalized and scaled, written as
global expert ids (int32 [b, 8]) and weights (FP32 [b, 8]), and the TRT-LLM-gen
routing metadata of this rank's experts for one GEMM tile, so the routed MoE
op runs its GEMMs without a routing kernel of its own.

The ids and weights are bitwise those of vLLM's `topkGating` (the stock
router's `select_experts`): sigmoid as 1 / (1 + __expf(-x)) without fast
math (x * -log2(e), ex2.approx, + 1, rcp.rn), NaN scores as 0, selection by
score + bias with ties to the lowest expert, weights score * (scale / sum) with
the sum of the selected scores taken in selection order (1 when not
positive), all in round-to-nearest FP32.

The metadata is Muse Spark's routing metadata (`cutedsl/moe/routing.py`) at
16 tokens: local expert e takes ceil(count_e / tile) CTAs at the exclusive
prefix sum of the CTA counts in expert order, and its routes take the permuted
rows from that CTA offset times tile, in token order; a route to another
rank's expert and the padding rows of each expert's last CTA map to -1. The
histogram and per-expert token counts are not written, nor the guard element.

Launch: one CTA of 512 threads, one warp per token row, with programmatic
dependent launch: the bias is read before `griddepcontrol.wait`, the logits
after it. `ErgoRouting.route` also computes the logits (the BF16 router GEMM,
FP32 sums in another order than cuBLAS's) in the same launch
(`_RouterKernel`).
"""

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, Uint64
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import dsl_user_op

from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.host import (
    assert_not_capturing,
    fp32,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.primitives import (  # noqa: E501
    _f32_op,
    add_rn,
    atomic_add1_acq_rel_u32_address,
    atomic_exch_zero_u32_address,
    load_global_nc_u32x4_address,
    load_global_u32x4,
    lowest_set_bit,
    mma_m16n8k16_bf16,
    mul_rn,
    store_global_f32_address,
    store_global_u32x4,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.moe import (
    routing as muse,
)

EXPERTS = 256
TOP_K = 8
MAX_TOKENS = 16
WARP = 32
THREADS = WARP * MAX_TOKENS
EXPERTS_PER_LANE = EXPERTS // WARP
WARPS = THREADS // WARP
ROUTES = MAX_TOKENS * TOP_K
HIDDEN = 8192
# The router: CTAs of ROUTER_EXPERTS experts (the MMA's N) and 1 / ROUTER_SPLITS
# of the columns, each warp ROUTER_WARP_COLUMNS of them in chunks of
# ROUTER_CHUNK (4 lanes x 8).
ROUTER_EXPERTS = 8
ROUTER_SPLITS = 4
ROUTER_GROUPS = EXPERTS // ROUTER_EXPERTS
ROUTER_CTAS = ROUTER_GROUPS * ROUTER_SPLITS
ROUTER_WARP_COLUMNS = HIDDEN // ROUTER_SPLITS // WARPS
ROUTER_CHUNK = 32
ROUTER_CHUNKS = ROUTER_WARP_COLUMNS // ROUTER_CHUNK

# The int32 metadata buffer: offsets of its fields, each 16-byte aligned. A
# CTA holds at least one route.
MAX_CTAS = ROUTES
META_PADDED_TOKENS = 0  # [1] CTAs * tile
META_NUM_CTAS = 1  # [1] CTAs
META_EXPANDED_TO_PERMUTED = 4  # [8 b]
META_CTA_BATCH = META_EXPANDED_TO_PERMUTED + ROUTES  # [CTAs]
META_CTA_LIMIT = META_CTA_BATCH + MAX_CTAS  # [CTAs]
META_PERMUTED_TO_TOKEN = META_CTA_LIMIT + MAX_CTAS  # [CTAs * tile]
MAX_TILE = 256
assert ROUTES <= THREADS and EXPERTS <= THREADS
assert META_PERMUTED_TO_TOKEN % 4 == 0


def metadata_size(tile_n: int) -> int:
    """int32 elements of the metadata for GEMM tile `tile_n`, with the guard
    element."""
    return META_PERMUTED_TO_TOKEN + MAX_CTAS * tile_n + 1


@dsl_user_op
def _sigmoid(x: Float32, *, loc=None, ip=None) -> Float32:
    """1 / (1 + __expf(-x)) as nvcc lowers it without fast math."""
    return _f32_op(
        "{\n\t.reg .f32 a, e, d;\n\tmul.f32 a, $1, 0fBFB8AA3B;\n\t"
        "ex2.approx.f32 e, a;\n\tadd.f32 d, e, 0f3F800000;\n\t"
        "rcp.rn.f32 $0, d;\n\t}",
        "=f,f",
        (x,),
        loc,
        ip,
    )


@dsl_user_op
def _div_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return _f32_op("div.rn.f32 $0, $1, $2;", "=f,f,f", (a, b), loc, ip)


class _RoutingKernel:
    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        bias: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        meta: cute.Tensor,
        scale: Float32,
        local_offset: Int32,
        num_local: Int32,
        tile: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            logits, bias, ids, weights, meta, scale, local_offset, num_local, tile
        ).launch(grid=(1, 1, 1), block=(THREADS, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        logits: cute.Tensor,
        bias: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        meta: cute.Tensor,
        scale: Float32,
        local_offset: Int32,
        num_local: Int32,
        tile: Int32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        num_tokens = Int32(logits.shape[0])
        bias_at = Int64((bias.iterator + lane * EXPERTS_PER_LANE).toint())

        smem = cutlass.utils.SmemAllocator()
        # tokens[e]: bit t set when token t routes to local expert e;
        # cta_offset[e]: its first CTA; warp_ctas[w]: the CTAs of warp w's
        # experts; routes: the selected ids.
        tokens = smem.allocate_tensor(Uint32, cute.make_layout(EXPERTS), 16)
        cta_offset = smem.allocate_tensor(Int32, cute.make_layout(EXPERTS), 16)
        warp_ctas = smem.allocate_tensor(Int32, cute.make_layout(WARPS), 16)
        routes = smem.allocate_tensor(Int32, cute.make_layout(ROUTES), 16)
        bias_row = muse._load_row(bias_at)
        cute.arch.griddepcontrol_wait()
        self.route(
            logits, bias_row, ids, weights, meta, tokens, cta_offset, warp_ctas,
            routes, scale, local_offset, num_local, tile, num_tokens, tidx, warp,
            lane,
        )  # fmt: skip

    @cute.jit
    def route(
        self,
        logits, bias_row, ids, weights, meta, tokens, cta_offset, warp_ctas,
        routes, scale, local_offset, num_local, tile, num_tokens, tidx, warp, lane,
    ) -> None:  # fmt: skip
        """The routing of the logits rows (after the PDL wait)."""
        if tidx < num_local:
            tokens[tidx] = Uint32(0)
        cute.arch.sync_threads()
        if warp < num_tokens:
            picked_id = self.route_row(
                logits, bias_row, ids, weights, scale, warp, lane
            )
            if lane < TOP_K:
                routes[warp * TOP_K + lane] = picked_id
                expert = picked_id - local_offset
                if Uint32(expert) < Uint32(num_local):
                    cute.arch.atomic_or(
                        tokens.iterator + expert,
                        Uint32(1) << Uint32(warp),
                        scope="cta",
                    )
        cute.arch.sync_threads()
        self.write_expert_metadata(
            meta, tokens, cta_offset, warp_ctas, num_local, tile, tidx, warp, lane
        )
        cute.arch.sync_threads()
        self.write_route_metadata(
            meta, tokens, cta_offset, routes, local_offset, num_local, tile,
            num_tokens, tidx,
        )  # fmt: skip

    @cute.jit
    def load_logits(self, logits: cute.Tensor, warp: Int32, lane: Int32):
        """Lane `lane`'s 8 logits of row `warp`."""
        row = logits.iterator + (
            Int64(warp) * logits.stride[0] + lane * EXPERTS_PER_LANE
        )
        return muse._load_row(Int64(row.toint()))

    @cute.jit
    def route_row(
        self,
        logits: cute.Tensor,
        bias_row: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        scale: Float32,
        warp: Int32,
        lane: Int32,
    ) -> Int32:
        """Warp `warp`: the top-8 of logits row `warp` into its ids and
        weights rows; lanes 0..7 return the global id of pick `lane`."""
        g = self.load_logits(logits, warp, lane)
        s = []
        for j in cutlass.range_constexpr(EXPERTS_PER_LANE):
            v = _sigmoid(g[j])
            s.append(muse._select(v == v, v, Float32(0.0)))
        c = [
            muse._sort_word(add_rn(s[j], bias_row[j]), j)
            for j in range(EXPERTS_PER_LANE)
        ]
        for pair in cutlass.range_constexpr(len(muse._SORT8)):
            muse._compare_exchange(c, *muse._SORT8[pair])

        picked_ids = []
        picked = []
        for _ in cutlass.range_constexpr(TOP_K):
            head = c[0]
            key = Uint32(head >> Uint64(3))
            slot = Int32(Uint32(head) & Uint32(7))  # 7 - local index
            score = s[0]
            for j in cutlass.range_constexpr(1, EXPERTS_PER_LANE):
                score = muse._select(slot == Int32(7 - j), s[j], score)
            top = cute.arch.warp_redux_sync(key, "umax")
            holders = Uint32(cute.arch.vote_ballot_sync(key == top))
            winner = lowest_set_bit(holders)
            winner_slot = cute.arch.shuffle_sync(slot, winner)
            picked.append(cute.arch.shuffle_sync(score, winner))
            picked_ids.append(winner * 8 + (Int32(7) - winner_slot))
            won = lane == winner
            for j in cutlass.range_constexpr(EXPERTS_PER_LANE - 1):
                c[j] = muse._select(won, c[j + 1], c[j])
            c[EXPERTS_PER_LANE - 1] = muse._select(
                won, Uint64(0), c[EXPERTS_PER_LANE - 1]
            )

        total = add_rn(Float32(0.0), picked[0])
        for k in cutlass.range_constexpr(1, TOP_K):
            total = add_rn(total, picked[k])
        denom = muse._select(total > Float32(0.0), total, Float32(1.0))
        inverse = _div_rn(scale, denom)
        mine = picked[0]
        mine_id = picked_ids[0]
        for k in cutlass.range_constexpr(1, TOP_K):
            mine = muse._select(lane == Int32(k), picked[k], mine)
            mine_id = muse._select(lane == Int32(k), picked_ids[k], mine_id)
        if lane < TOP_K:
            ids[warp, lane] = mine_id
            weights[warp, lane] = mul_rn(mine, inverse)
        return mine_id

    @cute.jit
    def write_expert_metadata(
        self,
        meta: cute.Tensor,
        tokens: cute.Tensor,
        cta_offset: cute.Tensor,
        warp_ctas: cute.Tensor,
        num_local: Int32,
        tile: Int32,
        expert: Int32,
        warp: Int32,
        lane: Int32,
    ) -> None:
        """Muse's `write_expert_metadata` at 16 tokens and 16 warps."""
        mask = Uint32(0)
        if expert < num_local:
            mask = tokens[expert]
        count = Int32(cute.arch.popc(mask))
        ctas = Int32(Uint32(count + tile - 1) // Uint32(tile))
        inclusive = ctas
        for shift in cutlass.range_constexpr(5):
            below = cute.arch.shuffle_sync_up(inclusive, 1 << shift)
            inclusive = inclusive + muse._select(lane >= (1 << shift), below, Int32(0))
        if lane == WARP - 1:
            warp_ctas[warp] = inclusive
        cute.arch.sync_threads()
        before = Int32(0)
        total = Int32(0)
        for w in cutlass.range_constexpr(WARPS):
            ctas_w = warp_ctas[w]
            before = before + muse._select(warp > w, ctas_w, Int32(0))
            total = total + ctas_w
        cta0 = before + inclusive - ctas
        if expert < num_local:
            cta_offset[expert] = cta0
            row0 = cta0 * tile
            for j in cutlass.range_constexpr(MAX_TOKENS):
                if j < ctas:
                    meta[META_CTA_BATCH + cta0 + j] = expert
                    meta[META_CTA_LIMIT + cta0 + j] = cutlass.min(
                        (cta0 + j + 1) * tile, row0 + count
                    )
            for t in cutlass.range_constexpr(MAX_TOKENS):
                if ((mask >> Uint32(t)) & Uint32(1)) != Uint32(0):
                    rank = Int32(cute.arch.popc(mask & Uint32((1 << t) - 1)))
                    meta[META_PERMUTED_TO_TOKEN + row0 + rank] = Int32(t)
            first = row0 + count
            end = (cta0 + ctas) * tile
            body = cutlass.min((first + 3) & Int32(-4), end)
            tail = cutlass.max(end & Int32(-4), body)
            for padded in cutlass.range(first, body, 1, unroll=1):
                meta[META_PERMUTED_TO_TOKEN + padded] = Int32(-1)
            for padded in cutlass.range(body, tail, 4, unroll=4):
                at = meta.iterator + (META_PERMUTED_TO_TOKEN + padded)
                store_global_u32x4(Int64(at.toint()), [Uint32(0xFFFFFFFF)] * 4)
            for padded in cutlass.range(tail, end, 1, unroll=1):
                meta[META_PERMUTED_TO_TOKEN + padded] = Int32(-1)
        if expert == 0:
            meta[META_PADDED_TOKENS] = total * tile
            meta[META_NUM_CTAS] = total

    @cute.jit
    def write_route_metadata(
        self,
        meta: cute.Tensor,
        tokens: cute.Tensor,
        cta_offset: cute.Tensor,
        routes: cute.Tensor,
        local_offset: Int32,
        num_local: Int32,
        tile: Int32,
        num_tokens: Int32,
        route: Int32,
    ) -> None:
        """Thread r (r < 8 b): route r's permuted row, or -1 for another
        rank's expert."""
        if route < num_tokens * TOP_K:
            expert = routes[route] - local_offset
            permuted = Int32(-1)
            if Uint32(expert) < Uint32(num_local):
                earlier = (Uint32(1) << Uint32(route // TOP_K)) - Uint32(1)
                permuted = cta_offset[expert] * tile + Int32(
                    cute.arch.popc(tokens[expert] & earlier)
                )
            meta[META_EXPANDED_TO_PERMUTED + route] = permuted


class _RouterKernel(_RoutingKernel):
    """The router GEMM and the routing in one launch (`ErgoRouting.route`).

    CTA c computes, on the tensor cores (mma m16n8k16: the token rows padded
    to 16 with zeros, its experts as N), the FP32 partial logits of experts
    8 (c % 32) .. + 7 over columns 2048 (c // 32) .. + 2047 for the `rows`
    tokens. Warp w takes 128 of those columns in 4 chunks of 32; lane (g, k)
    of a chunk loads 8 consecutive columns from 8k of token rows g and g + 8
    and of expert g, and feeds words (0, 1) to one MMA and (2, 3) to the next
    (a dot product's columns may take any order, the same for both operands).
    The weights load before `griddepcontrol.wait`; the 16 warps' accumulators
    add in warp order. The last CTA to publish its partials (a release-acquire
    ticket, as CUTLASS's `GenericBarrier`) adds the 4 splits in order and
    routes the logits as `_RoutingKernel`."""

    def __init__(self, rows: int) -> None:
        self.rows = rows

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        gate: cute.Tensor,
        logits: cute.Tensor,
        ticket: cute.Tensor,
        bias: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        meta: cute.Tensor,
        scale: Float32,
        local_offset: Int32,
        num_local: Int32,
        tile: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.router(
            x, gate, logits, ticket, bias, ids, weights, meta, scale,
            local_offset, num_local, tile,
        ).launch(
            grid=(ROUTER_CTAS, 1, 1), block=(THREADS, 1, 1), stream=stream,
            use_pdl=True,
        )  # fmt: skip

    @cute.kernel
    def router(
        self,
        x: cute.Tensor,
        gate: cute.Tensor,
        logits: cute.Tensor,
        ticket: cute.Tensor,
        bias: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        meta: cute.Tensor,
        scale: Float32,
        local_offset: Int32,
        num_local: Int32,
        tile: Int32,
    ) -> None:
        rows: cutlass.Constexpr = self.rows
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        g, k = lane // 4, lane % 4
        smem = cutlass.utils.SmemAllocator()
        parts = smem.allocate_tensor(Float32, cute.make_layout(WARPS * WARP * 4), 16)
        last = smem.allocate_tensor(Int32, cute.make_layout(1), 4)
        tokens = smem.allocate_tensor(Uint32, cute.make_layout(EXPERTS), 16)
        cta_offset = smem.allocate_tensor(Int32, cute.make_layout(EXPERTS), 16)
        warp_ctas = smem.allocate_tensor(Int32, cute.make_layout(WARPS), 16)
        routes = smem.allocate_tensor(Int32, cute.make_layout(ROUTES), 16)

        group, split = cta % ROUTER_GROUPS, cta // ROUTER_GROUPS
        column = (split * WARPS + warp) * ROUTER_WARP_COLUMNS + k * 8
        expert_row = gate.iterator + ((group * ROUTER_EXPERTS + g) * HIDDEN + column)
        w = [
            load_global_nc_u32x4_address(
                Int64((expert_row + chunk * ROUTER_CHUNK).toint())
            )
            for chunk in range(ROUTER_CHUNKS)
        ]
        bias_row = muse._load_row(
            Int64((bias.iterator + lane * EXPERTS_PER_LANE).toint())
        )
        cute.arch.griddepcontrol_wait()

        low = x.iterator + (g * HIDDEN + column)
        high = low + 8 * HIDDEN
        acc = (Float32(0.0),) * 4
        for chunk in cutlass.range_constexpr(ROUTER_CHUNKS):
            a = load_global_u32x4(low + chunk * ROUTER_CHUNK, Int32(g < rows))
            b = load_global_u32x4(high + chunk * ROUTER_CHUNK, Int32(g + 8 < rows))
            for half in cutlass.range_constexpr(2):
                acc = mma_m16n8k16_bf16(
                    (a[2 * half], b[2 * half], a[2 * half + 1], b[2 * half + 1]),
                    Uint32(w[chunk][2 * half]),
                    Uint32(w[chunk][2 * half + 1]),
                    acc,
                )
        for j in cutlass.range_constexpr(4):
            parts[(warp * WARP + lane) * 4 + j] = acc[j]
        cute.arch.sync_threads()
        # Thread t < 128: token t // 8, expert t % 8, held by lane
        # 4 (token % 8) + expert // 2 at accumulator 2 (token // 8) + expert % 2.
        if tidx < MAX_TOKENS * ROUTER_EXPERTS:
            token, n = tidx // ROUTER_EXPERTS, tidx % ROUTER_EXPERTS
            at = ((token % 8) * 4 + n // 2) * 4 + (token // 8) * 2 + n % 2
            total = parts[at]
            for s in cutlass.range_constexpr(1, WARPS):
                total = add_rn(total, parts[s * WARP * 4 + at])
            out = logits.iterator + (
                (split * MAX_TOKENS + token) * EXPERTS + group * ROUTER_EXPERTS + n
            )
            store_global_f32_address(Int64(out.toint()), total, Int32(token < rows))
        cute.arch.sync_threads()
        if tidx == 0:
            arrived = atomic_add1_acq_rel_u32_address(Int64(ticket.iterator.toint()))
            last[0] = Int32(arrived == Uint32(ROUTER_CTAS - 1))
            if arrived == Uint32(ROUTER_CTAS - 1):
                atomic_exch_zero_u32_address(Int64(ticket.iterator.toint()))
        cute.arch.sync_threads()
        if last[0] != Int32(0):
            self.route(
                logits, bias_row, ids, weights, meta, tokens, cta_offset,
                warp_ctas, routes, scale, local_offset, num_local, tile,
                Int32(rows), tidx, warp, lane,
            )  # fmt: skip

    @cute.jit
    def load_logits(self, logits: cute.Tensor, warp: Int32, lane: Int32):
        """Lane `lane`'s 8 logits of row `warp`: the K splits' partial sums
        added in split order."""
        rows = [
            muse._load_row(
                Int64(
                    (
                        logits.iterator
                        + (
                            (split * MAX_TOKENS + warp) * EXPERTS
                            + lane * EXPERTS_PER_LANE
                        )
                    ).toint()
                )
            )
            for split in range(ROUTER_SPLITS)
        ]
        total = [rows[0][j] for j in range(EXPERTS_PER_LANE)]
        for split in cutlass.range_constexpr(1, ROUTER_SPLITS):
            total = [add_rn(total[j], rows[split][j]) for j in range(EXPERTS_PER_LANE)]
        return total


@functools.cache
def compiled_router(rows: int):
    """The compiled router + routing for `rows` tokens (before CUDA graph
    capture)."""
    assert_not_capturing("the Ergo router")
    return cute.compile(
        _RouterKernel(rows),
        make_fake_tensor(BFloat16, (rows, HIDDEN), (HIDDEN, 1), assumed_align=16),
        make_fake_tensor(BFloat16, (EXPERTS, HIDDEN), (HIDDEN, 1), assumed_align=16),
        make_fake_tensor(
            Float32,
            (ROUTER_SPLITS * MAX_TOKENS, EXPERTS),
            (EXPERTS, 1),
            assumed_align=16,
        ),
        make_fake_tensor(Int32, (1,), (1,), assumed_align=4),
        make_fake_tensor(Float32, (EXPERTS,), (1,), assumed_align=16),
        make_fake_tensor(Int32, (rows, TOP_K), (TOP_K, 1), assumed_align=4),
        make_fake_tensor(Float32, (rows, TOP_K), (TOP_K, 1), assumed_align=4),
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=16),
        Float32(1.0),
        Int32(0),
        Int32(EXPERTS),
        Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@functools.cache
def compiled_routing():
    """The compiled kernel, once per process (before CUDA graph capture)."""
    assert_not_capturing("the Ergo routing")
    rows = cute.sym_int32()
    return cute.compile(
        _RoutingKernel(),
        make_fake_tensor(
            Float32,
            (rows, EXPERTS),
            (cute.sym_int64(divisibility=4), 1),
            assumed_align=16,
        ),
        make_fake_tensor(Float32, (EXPERTS,), (1,), assumed_align=16),
        make_fake_tensor(Int32, (rows, TOP_K), (TOP_K, 1), assumed_align=4),
        make_fake_tensor(Float32, (rows, TOP_K), (TOP_K, 1), assumed_align=4),
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=16),
        Float32(1.0),
        Int32(0),
        Int32(EXPERTS),
        Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


class ErgoRouting:
    """One rank's routing for its local experts at GEMM tile `tile_n`, with a
    metadata buffer shared by every layer (a layer's routing runs after the
    previous layer's experts, its last reader). A call allocates nothing."""

    def __init__(
        self,
        local_expert_offset: int,
        num_local_experts: int,
        tile_n: int,
        device: torch.device,
    ) -> None:
        assert 1 <= tile_n <= MAX_TILE
        assert local_expert_offset >= 0
        assert local_expert_offset + num_local_experts <= EXPERTS
        self.offset, self.num_local, self.tile_n = (
            local_expert_offset,
            num_local_experts,
            tile_n,
        )
        # -1 everywhere: the guard element and the unwritten rows stay defined.
        self.metadata = torch.full(
            (metadata_size(tile_n),), -1, dtype=torch.int32, device=device
        )
        self.histogram = torch.zeros(2 * EXPERTS, dtype=torch.int32, device=device)
        self.expert_counts = torch.zeros(EXPERTS, dtype=torch.int32, device=device)
        # The router's logits and its CTA ticket (zero between launches).
        self.logits = torch.zeros(ROUTER_SPLITS * MAX_TOKENS, EXPERTS, device=device)
        self.ticket = torch.zeros(1, dtype=torch.int32, device=device)
        compiled_routing()

    def __call__(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        ids: torch.Tensor,
        weights: torch.Tensor,
    ) -> None:
        """`ids` and `weights` [b, 8] of FP32 `logits` [b, 256] (1 <= b <= 16)
        and the routing metadata of this rank's experts."""
        assert 1 <= logits.shape[0] <= MAX_TOKENS
        compiled_routing()(
            logits,
            bias,
            ids,
            weights,
            self.metadata,
            fp32(scale),
            self.offset,
            self.num_local,
            self.tile_n,
        )

    def route(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        ids: torch.Tensor,
        weights: torch.Tensor,
    ) -> None:
        """`__call__` of the logits `x @ gate.T` (BF16 [b, 8192] and
        [256, 8192], FP32 sums) in the same launch (`_RouterKernel`)."""
        assert 1 <= x.shape[0] <= MAX_TOKENS and x.is_contiguous()
        compiled_router(x.shape[0])(
            x,
            gate,
            self.logits,
            self.ticket,
            bias,
            ids,
            weights,
            self.metadata,
            fp32(scale),
            self.offset,
            self.num_local,
            self.tile_n,
        )

    def slot(self, weights: torch.Tensor):
        """The routed MoE op's routing metadata slot for the tokens of
        `weights`, at the extents the op allocates for them (with at most 256
        routes, at most one CTA per route)."""
        from flashinfer.fused_moe.core import TrtllmMoERoutingMetadataSlot

        m, routes = self.metadata, weights.shape[0] * TOP_K
        return TrtllmMoERoutingMetadataSlot(
            self.tile_n,
            m[META_PADDED_TOKENS : META_PADDED_TOKENS + 1],
            m[META_EXPANDED_TO_PERMUTED : META_EXPANDED_TO_PERMUTED + routes],
            m[
                META_PERMUTED_TO_TOKEN : META_PERMUTED_TO_TOKEN
                + routes * self.tile_n
                + 1
            ],
            weights,
            self.histogram,
            self.expert_counts,
            m[META_CTA_BATCH : META_CTA_BATCH + routes],
            m[META_CTA_LIMIT : META_CTA_LIMIT + routes],
            m[META_NUM_CTAS : META_NUM_CTAS + 1],
        )
