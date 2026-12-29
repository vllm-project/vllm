# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo top-8 routing and TRT-LLM metadata for decode.

The ids and weights are bitwise those of vLLM's `topkGating` (the stock
router's `select_experts`): sigmoid as 1 / (1 + __expf(-x)) without fast
math (x * -log2(e), ex2.approx, + 1, rcp.rn), NaN scores as 0, selection by
score + bias with ties to the lowest expert, weights score * (scale / sum) with
the sum of the selected scores taken in selection order (1 when not
positive), all in round-to-nearest FP32.

Local experts receive tile-aligned rows in token order. Padding and remote
routes map to -1. The histogram, expert counts and guard remain unwritten.
"""

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, Uint64, const_expr
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import dsl_user_op

from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.host import (
    assert_not_capturing,
    fp32,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.primitives import (  # noqa: E501
    _f32_op,
    _ordered,
    add_rn,
    atomic_add1_acq_rel_u32_address,
    atomic_exch_zero_u32_address,
    f32_bits,
    load_global_f32x4_address,
    load_global_u32_address,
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
from vllm.utils.math_utils import cdiv, round_up

from ..ops.routed_moe import EXPERTS, HIDDEN, TOP_K, max_ctas

# Last 16-row tile that fits the fused router's shared memory.
MAX_TOKENS = 400
# When hooks supply logits, unrolling the full workspace slows small batches.
SMALL_ROUTING_TOKENS = 128
WARP = 32
WARPS = 16
THREADS = WARP * WARPS
EXPERTS_PER_LANE = EXPERTS // WARP
# Bit t % 32 of word t // 32 of a local expert's token mask: token t routes to it.
MASK_WORDS = cdiv(MAX_TOKENS, WARP)
ROUTES = MAX_TOKENS * TOP_K
# The router: CTAs of ROUTER_EXPERTS experts (the MMA's N) and 1 / ROUTER_SPLITS
# of the columns, each warp ROUTER_WARP_COLUMNS of them in chunks of
# ROUTER_CHUNK (4 lanes x 8), for each 16-row tile (the MMA's M) of tokens.
M_TILE = 16
ROUTER_EXPERTS = 8
ROUTER_SPLITS = 4
ROUTER_GROUPS = EXPERTS // ROUTER_EXPERTS
ROUTER_CTAS = ROUTER_GROUPS * ROUTER_SPLITS
ROUTER_WARP_COLUMNS = HIDDEN // ROUTER_SPLITS // WARPS
ROUTER_CHUNK = 32
ROUTER_CHUNKS = ROUTER_WARP_COLUMNS // ROUTER_CHUNK
# The router's shared memory at MAX_TOKENS rows, its allocations in order: the
# tiles' FP32 partial logits and `last`, padded to the 16-byte alignment of the
# token masks, CTA offsets, warp CTAs and routes that follow.
ROUTER_SMEM_BYTES = (
    round_up(cdiv(MAX_TOKENS, M_TILE) * THREADS * 4 * 4 + 4, 16)
    + (MASK_WORDS * EXPERTS + EXPERTS + WARPS + ROUTES) * 4
)
assert MAX_TOKENS % M_TILE == 0 and ROUTER_SMEM_BYTES <= 227 * 1024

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
assert EXPERTS <= THREADS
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


@dsl_user_op
def _wait_until(address: Int64, count: Int32, *, loc=None, ip=None) -> None:
    """Wait for count with GPU-scope acquire semantics. Polls with relaxed
    loads that skip L1 and fences once: ld.acquire would invalidate L1 on
    every poll."""
    _ordered(
        "\n".join(
            [
                "{",
                ".reg .pred p;",
                ".reg .u32 v;",
                "W${:uid}:",
                "ld.relaxed.gpu.global.L1::no_allocate.u32 v, [$0];",
                "setp.lt.u32 p, v, $1;",
                "@p bra W${:uid};",
                "fence.acquire.gpu;",
                "}",
            ]
        ),
        "l,r,~{memory}",
        (Int64(address), Int32(count)),
        loc,
        ip,
    )


class _RoutingKernel:
    def __init__(self, rows: int, fc2_offset: int) -> None:
        self.rows = rows
        self.steps = cdiv(rows, WARPS)
        self.mask_words = cdiv(rows, WARP)
        self.fc2_offset = fc2_offset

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
        tokens = smem.allocate_tensor(
            Uint32, cute.make_layout(self.mask_words * EXPERTS), 16
        )
        cta_offset = smem.allocate_tensor(Int32, cute.make_layout(EXPERTS), 16)
        warp_ctas = smem.allocate_tensor(Int32, cute.make_layout(WARPS), 16)
        routes = smem.allocate_tensor(Int32, cute.make_layout(self.rows * TOP_K), 16)
        bias_row = muse._load_row(bias_at)
        cute.arch.griddepcontrol_wait()
        self.route_rows(
            logits, bias_row, ids, weights, routes, scale, Int32(0), num_tokens,
            warp, lane,
        )  # fmt: skip
        self.write_metadata(
            meta, tokens, cta_offset, warp_ctas, routes, local_offset, num_local,
            tile, num_tokens, tidx, warp, lane,
        )  # fmt: skip

    @cute.jit
    def route_rows(
        self, logits, bias_row, ids, weights, routes, scale, first, num_tokens,
        warp, lane,
    ) -> None:  # fmt: skip
        """Warp w routes rows first + w + 16k, clamping speculative loads."""
        rows = [
            self.load_logits(
                logits, cutlass.min(first + warp + step * WARPS, num_tokens - 1), lane
            )
            for step in range(self.steps)
        ]
        for step in cutlass.range_constexpr(self.steps):
            token = first + warp + step * WARPS
            if token < num_tokens:
                picked_id = self.route_row(
                    rows[step], bias_row, ids, weights, scale, token, lane
                )
                if lane < TOP_K:
                    routes[token * TOP_K + lane] = picked_id

    @cute.jit
    def write_metadata(
        self, meta, tokens, cta_offset, warp_ctas, routes, local_offset, num_local,
        tile, num_tokens, tidx, warp, lane,
    ) -> None:  # fmt: skip
        if tidx < num_local:
            for word in cutlass.range_constexpr(self.mask_words):
                tokens[word * EXPERTS + tidx] = Uint32(0)
        cute.arch.sync_threads()
        for route in cutlass.range(tidx, num_tokens * TOP_K, THREADS, unroll=1):
            token = route // TOP_K
            expert = routes[route] - local_offset
            if Uint32(expert) < Uint32(num_local):
                cute.arch.atomic_or(
                    tokens.iterator + (token // WARP * EXPERTS + expert),
                    Uint32(1) << Uint32(token % WARP),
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
    def load_logits(self, logits: cute.Tensor, token: Int32, lane: Int32):
        row = logits.iterator + (
            Int64(token) * logits.stride[0] + lane * EXPERTS_PER_LANE
        )
        return muse._load_row(Int64(row.toint()))

    @cute.jit
    def route_row(
        self,
        g: cute.Tensor,
        bias_row: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        scale: Float32,
        token: Int32,
        lane: Int32,
    ) -> Int32:
        """The top-8 of logits row `token` (lane `lane`'s 8 in `g`) into its ids
        and weights rows; lanes 0..7 return the global id of pick `lane`."""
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
            ids[token, lane] = mine_id
            weights[token, lane] = mul_rn(mine, inverse)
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
        """Adapt the per-expert route metadata to this graph's mask width and 16 warps.
        `write_route_metadata` writes the permuted token indices separately."""
        count = Int32(0)
        if expert < num_local:
            for word in cutlass.range_constexpr(self.mask_words):
                count += Int32(cute.arch.popc(tokens[word * EXPERTS + expert]))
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
            for j in cutlass.range(ctas, unroll=1):
                meta[META_CTA_BATCH + cta0 + j] = expert
                meta[META_CTA_LIMIT + cta0 + j] = cutlass.min(
                    (cta0 + j + 1) * tile, row0 + count
                )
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
        tidx: Int32,
    ) -> None:
        """Routes tidx, tidx + THREADS, ... (< 8 b): each route's permuted row
        (and that row's token), or -1 for another rank's expert."""
        for route in cutlass.range(tidx, num_tokens * TOP_K, THREADS, unroll=1):
            token = route // TOP_K
            expert = routes[route] - local_offset
            permuted = Int32(-1)
            if Uint32(expert) < Uint32(num_local):
                earlier = (Uint32(1) << Uint32(token % WARP)) - Uint32(1)
                rank = Int32(
                    cute.arch.popc(tokens[token // WARP * EXPERTS + expert] & earlier)
                )
                # The tokens of the earlier mask words.
                for word in cutlass.range_constexpr(self.mask_words - 1):
                    if token >= (word + 1) * WARP:
                        rank += Int32(cute.arch.popc(tokens[word * EXPERTS + expert]))
                permuted = cta_offset[expert] * tile + rank
                meta[META_PERMUTED_TO_TOKEN + permuted] = token
                if const_expr(self.fc2_offset != 0):
                    # FC2 consumes addresses in expert order, two rows at a time.
                    slots = cute.recast_tensor(meta, Int64)
                    slots[self.fc2_offset + ROUTES + permuted] = slots[
                        self.fc2_offset + route
                    ]
            meta[META_EXPANDED_TO_PERMUTED + route] = permuted


class _RouterKernel(_RoutingKernel):
    """Fuse the gate GEMM and routing. Each CTA reuses eight experts' weights
    across row tiles. The last CTAs sum four K splits in order and route one
    tile each, so FP32 rounding can differ from cuBLAS.
    """

    def __init__(self, rows: int, fc2_offset: int) -> None:
        super().__init__(rows, fc2_offset)
        self.steps = 1  # Each routing CTA owns one 16-row tile.
        self.split_stride = round_up(rows, M_TILE)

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
        tiles: cutlass.Constexpr = -(-rows // M_TILE)
        parts = smem.allocate_tensor(Float32, cute.make_layout(tiles * THREADS * 4), 16)
        last = smem.allocate_tensor(Int32, cute.make_layout(1), 4)
        tokens = smem.allocate_tensor(
            Uint32, cute.make_layout(self.mask_words * EXPERTS), 16
        )
        cta_offset = smem.allocate_tensor(Int32, cute.make_layout(EXPERTS), 16)
        warp_ctas = smem.allocate_tensor(Int32, cute.make_layout(WARPS), 16)
        routes = smem.allocate_tensor(Int32, cute.make_layout(rows * TOP_K), 16)

        group, split = cta % ROUTER_GROUPS, cta // ROUTER_GROUPS
        column = (split * WARPS + warp) * ROUTER_WARP_COLUMNS + k * 8
        expert_row = gate.iterator + ((group * ROUTER_EXPERTS + g) * HIDDEN + column)
        # A coherent load: ptxas would move a read-only-path one past the wait.
        w = [
            load_global_f32x4_address(
                Int64((expert_row + chunk * ROUTER_CHUNK).toint()), ordered=True
            )
            for chunk in range(ROUTER_CHUNKS)
        ]
        bias_row = muse._load_row(
            Int64((bias.iterator + lane * EXPERTS_PER_LANE).toint())
        )
        cute.arch.griddepcontrol_wait()

        # One tile's loads at a time: more in flight thrash the L1.
        for t in cutlass.range(tiles, unroll=1):
            low = x.iterator + ((t * M_TILE + g) * HIDDEN + column)
            high = low + 8 * HIDDEN
            acc = (Float32(0.0),) * 4
            for chunk in cutlass.range_constexpr(ROUTER_CHUNKS):
                a = load_global_u32x4(
                    low + chunk * ROUTER_CHUNK, Int32(t * M_TILE + g < rows)
                )
                b = load_global_u32x4(
                    high + chunk * ROUTER_CHUNK, Int32(t * M_TILE + g + 8 < rows)
                )
                for half in cutlass.range_constexpr(2):
                    acc = mma_m16n8k16_bf16(
                        (a[2 * half], b[2 * half], a[2 * half + 1], b[2 * half + 1]),
                        Uint32(f32_bits(w[chunk][2 * half])),
                        Uint32(f32_bits(w[chunk][2 * half + 1])),
                        acc,
                    )
            for j in cutlass.range_constexpr(4):
                parts[((t * WARPS + warp) * WARP + lane) * 4 + j] = acc[j]
        cute.arch.sync_threads()
        # Entry 128 t + i (i < 128): token 16 t + i // 8, expert i % 8, held
        # by lane 4 (token % 8) + expert // 2 of tile t at accumulator
        # 2 (token % 16 // 8) + expert % 2.
        for entry in cutlass.range(
            tidx, tiles * M_TILE * ROUTER_EXPERTS, THREADS, unroll=1
        ):
            token, n = entry // ROUTER_EXPERTS, entry % ROUTER_EXPERTS
            at = (
                token // M_TILE * THREADS * 4
                + ((token % 8) * 4 + n // 2) * 4
                + (token % M_TILE // 8) * 2
                + n % 2
            )
            total = parts[at]
            for s in cutlass.range_constexpr(1, WARPS):
                total = add_rn(total, parts[s * WARP * 4 + at])
            out = logits.iterator + (
                (split * self.split_stride + token) * EXPERTS
                + group * ROUTER_EXPERTS
                + n
            )
            store_global_f32_address(Int64(out.toint()), total, Int32(token < rows))
        # The last `tiles` CTAs each route one tile after all CTAs publish
        # their partials via release-acquire tickets (CUTLASS GenericBarrier).
        arrived = self.arrive(ticket, 0, ROUTER_CTAS, (0,) if tiles == 1 else (), last)
        if arrived >= ROUTER_CTAS - tiles:
            # The routed MoE op may launch while routing waits for publication.
            cute.arch.griddepcontrol_launch_dependents()
            if const_expr(tiles > 1):
                if tidx == 0:
                    _wait_until(Int64(ticket.iterator.toint()), Int32(ROUTER_CTAS))
                cute.arch.sync_threads()
            first = (arrived - (ROUTER_CTAS - tiles)) * M_TILE
            self.route_rows(
                logits, bias_row, ids, weights, routes, scale, first, Int32(rows),
                warp, lane,
            )  # fmt: skip
            # All waiters have passed before the final CTA resets the tickets.
            done = Int32(1)
            if const_expr(tiles > 1):
                done = Int32(self.arrive(ticket, 1, tiles, (0, 1), last) == tiles - 1)
                if done != Int32(0):
                    for route in cutlass.range(tidx, rows * TOP_K, THREADS, unroll=1):
                        routes[route] = Int32(
                            load_global_u32_address(
                                Int64((ids.iterator + route).toint()), ordered=True
                            )
                        )
            if done != Int32(0):
                self.write_metadata(
                    meta, tokens, cta_offset, warp_ctas, routes, local_offset,
                    num_local, tile, Int32(rows), tidx, warp, lane,
                )  # fmt: skip

    @cute.jit
    def arrive(self, ticket: cute.Tensor, index: int, count: int, resets, last):
        """This CTA's arrival order at `ticket[index]` (release-acquire); the
        last of `count` zeroes the tickets `resets`."""
        cute.arch.sync_threads()
        if cute.arch.thread_idx()[0] == 0:
            arrived = atomic_add1_acq_rel_u32_address(
                Int64((ticket.iterator + index).toint())
            )
            last[0] = Int32(arrived)
            if arrived == Uint32(count - 1):
                for reset in cutlass.range_constexpr(len(resets)):
                    atomic_exch_zero_u32_address(
                        Int64((ticket.iterator + resets[reset]).toint())
                    )
        cute.arch.sync_threads()
        return last[0]

    @cute.jit
    def load_logits(self, logits: cute.Tensor, token: Int32, lane: Int32):
        """Lane `lane`'s 8 logits of row `token`: the K splits' partial sums
        added in split order."""
        rows = [
            muse._load_row(
                Int64(
                    (
                        logits.iterator
                        + (
                            (split * self.split_stride + token) * EXPERTS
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
def compiled_router(rows: int, fc2_offset: int = 0):
    """The compiled router + routing for `rows` tokens (before CUDA graph
    capture)."""
    assert_not_capturing("the Ergo router")
    return cute.compile(
        _RouterKernel(rows, fc2_offset),
        make_fake_tensor(BFloat16, (rows, HIDDEN), (HIDDEN, 1), assumed_align=16),
        make_fake_tensor(BFloat16, (EXPERTS, HIDDEN), (HIDDEN, 1), assumed_align=16),
        make_fake_tensor(
            Float32,
            (ROUTER_SPLITS * MAX_TOKENS, EXPERTS),
            (EXPERTS, 1),
            assumed_align=16,
        ),
        make_fake_tensor(Int32, (2,), (1,), assumed_align=4),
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
def compiled_routing(max_tokens: int, fc2_offset: int):
    assert_not_capturing("the Ergo routing")
    rows = cute.sym_int32()
    return cute.compile(
        _RoutingKernel(max_tokens, fc2_offset),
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
        route_slots: torch.Tensor | None = None,
        capacity: int = MAX_TOKENS,
    ) -> None:
        assert 1 <= capacity <= MAX_TOKENS
        self.capacity = capacity
        assert 1 <= tile_n <= MAX_TILE
        assert local_expert_offset >= 0
        assert local_expert_offset + num_local_experts <= EXPERTS
        self.offset, self.num_local, self.tile_n = (
            local_expert_offset,
            num_local_experts,
            tile_n,
        )
        size = metadata_size(tile_n)
        self.fc2_offset = 0
        self.destinations = None
        if route_slots is not None:
            # Append the fixed and permuted FC2 addresses, aligned in pairs.
            self.fc2_offset = round_up(size, 4) // 2
            size = 2 * (self.fc2_offset + ROUTES + MAX_CTAS * tile_n)
        self.metadata = torch.full((size,), -1, dtype=torch.int32, device=device)
        if route_slots is not None:
            slots = self.metadata.view(torch.int64)[self.fc2_offset :]
            slots[: route_slots.numel()].copy_(route_slots)
            self.destinations = slots[ROUTES:]
        self.histogram = torch.zeros(2 * EXPERTS, dtype=torch.int32, device=device)
        self.expert_counts = torch.zeros(EXPERTS, dtype=torch.int32, device=device)
        # The router's split partial logits and its tickets: of its CTAs, then
        # of the CTAs routing a tile (zero between launches).
        self.logits = torch.zeros(ROUTER_SPLITS * MAX_TOKENS, EXPERTS, device=device)
        self.ticket = torch.zeros(2, dtype=torch.int32, device=device)
        # The cache shares one kernel when all captured graphs are small.
        self.small_routing = compiled_routing(
            min(capacity, SMALL_ROUTING_TOKENS), self.fc2_offset
        )
        self.large_routing = compiled_routing(capacity, self.fc2_offset)

    def __call__(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        ids: torch.Tensor,
        weights: torch.Tensor,
    ) -> None:
        """`ids` and `weights` [b, 8] of FP32 `logits` [b, 256] (1 <= b <=
        capacity) and the routing metadata of this rank's experts."""
        rows = logits.shape[0]
        assert 1 <= rows <= self.capacity
        kernel = (
            self.small_routing if rows <= SMALL_ROUTING_TOKENS else self.large_routing
        )
        kernel(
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
        assert 1 <= x.shape[0] <= self.capacity and x.is_contiguous()
        compiled_router(x.shape[0], self.fc2_offset)(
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
        `weights`, at the extents the op allocates for them."""
        from flashinfer.fused_moe.core import TrtllmMoERoutingMetadataSlot

        m, b = self.metadata, weights.shape[0]
        ctas = max_ctas(b, self.tile_n)
        return TrtllmMoERoutingMetadataSlot(
            self.tile_n,
            m[META_PADDED_TOKENS : META_PADDED_TOKENS + 1],
            m[META_EXPANDED_TO_PERMUTED : META_EXPANDED_TO_PERMUTED + b * TOP_K],
            m[META_PERMUTED_TO_TOKEN : META_PERMUTED_TO_TOKEN + ctas * self.tile_n + 1],
            weights,
            self.histogram,
            self.expert_counts,
            m[META_CTA_BATCH : META_CTA_BATCH + ctas],
            m[META_CTA_LIMIT : META_CTA_LIMIT + ctas],
            m[META_NUM_CTAS : META_NUM_CTAS + 1],
        )
