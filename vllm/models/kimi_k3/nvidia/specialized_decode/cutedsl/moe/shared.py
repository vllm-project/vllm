# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused shared expert for B>8: gate/up, SiTU, down and the routed tail's reduce-scatter
push in one persistent tcgen05 kernel, synchronized by DSMEM and one global-memory
barrier instead of kernel bounds.

120 CTAs of 160 threads in clusters of ks = 120 / tiles (TP8 5, TP16 10). Loader warps
0-3 feed a 128B-swizzled ring of W [64, 64] (TMA) and x [N, 64] (cp.async) K blocks to
warp 4, which issues each block's four M=64 kind::f16 MMAs warp-uniformly
(`mma_bf16_block`). Gate/up M-tile m (32 gate rows and the matching 32 up rows)
belongs to cluster m, whose CTAs split its K. Each CTA pushes its FP32 partial rows
over DSMEM to the owner of their h columns (`width` columns per owner); an owner
thread per (column, token) sums the parts in K (rank) order, rounds gate and up to BF16
for SiTU, and the owner stores h rows as vectors. After the grid's h barrier, CTAs
below 112 run 64 down rows (the first ring's worth of weights already staged) and
peer-store them, -0 made +0, into the tail's RS mailboxes. The last CTA through the
barrier re-arms the counters."""

import functools
import os

import cuda.bindings.driver as cuda
import cutlass as c
import cutlass.cute as cute
import torch
from cutlass import Constexpr, Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_stream

from ..common.host import fake, tensor_maps
from ..common import watchdog as wd
from ..common.primitives import (
    acquire_tensormap,
    alloc,
    asm,
    at,
    bits_float,
    commit_asm,
    copy_g2s,
    copy_s2cluster,
    fence_tmem,
    float_bits,
    launch,
    load_tma2,
    load_words,
    load_tmem,
    mma_bf16_block,
    multicast_words,
    named_barrier,
    pack_pair,
    push_float,
    release_tmem,
    situ_and_mul,
    smem_desc,
    smem_words,
    split,
    store_relaxed,
    store_words,
    thread,
    view,
    wait,
)
from ..gemm.ws_gemm import positive_zero, positive_zero32

GRID, ROWS = 120, 112  # CTAs; CTAs with 64 down rows
# SharedDown past 64 rows (W112): its shared-memory budget, and the fewest ring
# stages the whole batch's h image must leave (else the CTAs take two token halves).
WIDE_DOWN_BUDGET, WIDE_DOWN_STAGES = 224 * 1024, 8
# With the MoE front rows: the K split by TP and a deeper ring that still fits beside
# three o-proj consumer CTAs (<= 30 KB each; the kernel launches at the consumer's
# entry and loads its first ring meanwhile).
FRONT_KS, FRONT_RING = {8: 4, 16: 6, 32: 6}, {8: 112 * 1024, 16: 96 * 1024, 32: 96 * 1024}
COUNTERS = 4  # h ready, exit


@asm()
def prefetch_tma2(descriptor, column, row):
    """L2 prefetch of the 2D TMA box at (`column`, `row`)."""
    code = "cp.async.bulk.prefetch.tensor.2d.L2.global.tile [$0,{$1,$2}];"
    return code, "l,r,r", (descriptor, Int32(column), Int32(row))


@asm()
def release_count(address):
    return "red.release.gpu.global.add.u32 [$0],1;", "l,~{memory}", (address,)


@asm(Uint32)
def acquire_count(address):
    return "ld.acquire.gpu.global.u32 $0,[$1];", "=r,l,~{memory}", (address,)


@asm(Uint32)
def fetch_count(address):
    return "atom.relaxed.gpu.global.add.u32 $0,[$1],1;", "=r,l,~{memory}", (address,)


@cute.jit
def wait_count(address, target):
    seen = Int32(acquire_count(address))
    wd_t33 = wd.start()
    while seen < target:
        seen = Int32(acquire_count(address))
        wd.check(wd_t33, "moe.shared.wait_count", src=target, seen=seen, address=wd.addr(address))
    wd.passed("moe.shared.wait_count")


def weight_maps(gate_up, down, front=None):
    """TMA maps (W [64, 32] boxes, 128B swizzle) of gate/up, down, then (optional) the
    MoE front GEMM's packed router / latent rows."""
    dtype = cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
    swizzle = cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B
    l2 = cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B
    weights = (gate_up, down) if front is None else (gate_up, down, front)
    specs = [
        (w.data_ptr(), dtype, (w.shape[1], w.shape[0]), (2 * w.stride(0),))
        + ((64, 32), swizzle, l2)
        for w in weights
    ]
    return tensor_maps(specs, gate_up.device)


class SharedBase:
    """What the fused kernel and the split down kernel share: geometry, TMA weight and
    cp.async row tiles, the M=64 accumulator readout and the RS push of 64 rows."""

    def __init__(self, tp, batch):
        self.tp, self.batch, self.hidden = tp, batch, 6144 // tp
        self.down = self.hidden // 64  # down K blocks
        self.n = (batch + 7) // 8 * 8
        self.columns = max(32, 1 << (self.n - 1).bit_length())  # one accumulator

    @cute.jit
    def load_weight(self, tile, descriptor, barrier, row0, row1, column):
        """W rows [row0, + 32) and [row1, + 32), 64 columns from `column`, as a
        K-major 128B-swizzled [64, 64] tile (two TMA boxes)."""
        cute.arch.mbarrier_arrive_and_expect_tx(barrier, 8192)
        load_tma2(tile, descriptor, barrier, column, row0)
        load_tma2(tile + 4096, descriptor, barrier, column, row1)

    @cute.jit
    def load_rows(self, tile, source, column):
        """Rows [0, batch) of `source`, 64 columns from `column`, as the B tile
        (threads [0, 128))."""
        tid, _, _, _ = thread()
        count: Constexpr = self.batch * 8
        for i in c.range_constexpr((count + 127) // 128):
            item = tid + 128 * i
            row, chunk = item // 8, item % 8
            dst = tile + row // 8 * 1024 + row % 8 * 128 + (chunk ^ row % 8) * 16
            if c.const_expr((i + 1) * 128 <= count):
                copy_g2s(dst, at(source, row, column + chunk * 8))
            else:
                if item < count:  # noqa: SIM102
                    copy_g2s(dst, at(source, row, column + chunk * 8))

    @cute.jit
    def accumulated(self, tmem):
        """This lane's accumulator row (M=64: rows 16 warp + lane, lane < 16); later
        MMAs may then reuse the columns."""
        _, warp, _, _ = thread()
        values = load_tmem(tmem + Uint32(32 * warp << 16), self.columns)
        fence_tmem(before=True)
        return values

    @cute.jit
    def elected(self, barrier):
        with cute.arch.elect_one():
            commit_asm(barrier)

    @cute.jit
    def push(self, mailbox, staging, values, row0):
        """Down rows [row0, + 64) (`values` from `accumulated`) -> FP32 [token,
        row] tile at `staging` -> BF16 (-0 made +0) 16-byte peer stores into the RS
        mailbox slot; `mailbox` is (peers, parity, rank, capacity). Warps 0-3."""
        peers, parity, rank, capacity = mailbox
        tid, warp, lane, _ = thread()
        tile = view(staging, 0, Float32, (self.n, 68), (68, 1))
        if lane < 16:
            for t in c.range_constexpr(self.batch):
                tile[t, 16 * warp + lane] = values[t]
        named_barrier(1, 128)
        shard: Constexpr = 7168 // self.tp
        peer, column = row0 // shard, row0 % shard
        count: Constexpr = self.batch * 8
        for i in c.range_constexpr((count + 127) // 128):
            item = tid + 128 * i
            if item < count:
                t, part = item // 8, item % 8
                reduced = []
                for half in c.range_constexpr(2):
                    words = smem_words(at(tile, t, part * 8 + half * 4))
                    reduced += [bits_float(w) for w in words]
                packed = tuple(
                    pack_pair(reduced[2 * v], reduced[2 * v + 1], policy="latent")
                    for v in range(4)
                )
                row = (parity * self.tp + rank) * capacity + t
                offset = Int64(row * shard + column + part * 8)
                store_relaxed(peers[peer] + offset * 2, packed)
        named_barrier(1, 128)


class SharedUmma(SharedBase):
    def __init__(
        self, tp, batch, budget=80 * 1024, gate=False, front=None, wide_gate=False
    ):
        super().__init__(tp, batch)
        # gate: the split variant's front-window half (gate/up and SiTU into h; the
        # down rows run in ``SharedDown`` beside the routed experts). front: (rows,
        # split, valid, mailbox row) of the MoE front GEMM, whose packed router /
        # latent rows join as extra M-tiles (gate mode, on the main stream after the
        # o-proj consumer: the first ring's weights load before the dependency wait).
        self.gate, self.front = (gate or front is not None, front)
        # Two adjacent gate/up tiles share an activation load and one CTA.
        # Keep five K partitions and four reduction owners per cluster.
        self.wide_gate = wide_gate
        self.rows = 128 if wide_gate else 64
        self.tiles = 2 * self.hidden // self.rows  # gate/up M-tiles, one per cluster
        self.grid = GRID // 2 if wide_gate else GRID
        if front is not None:
            self.gtiles = self.tiles
            self.tiles += -(-front[0] // 64)
            self.grid = FRONT_KS[tp] * self.tiles
        self.ks = self.grid // self.tiles  # cluster size: the K split
        self.blocks = -(-112 // self.ks)  # gate/up K blocks per CTA, at most
        self.stage = self.rows * 128 + self.n * 128
        later = 0 if self.gate else self.down
        self.stages = min(self.blocks + later, budget // self.stage)
        # Each owner takes ``width`` columns of the tile's h output.
        self.width = 16 if wide_gate else (8 if self.ks < 8 else 4)
        self.owners = self.rows // (2 * self.width)
        self.received = self.ks * 2 * self.width * self.n * 4  # an owner's bytes
        # Past 64 rows (W112) the front clusters' owners take tokens instead of
        # columns: owner o gets all 64 rows of tokens [o T, o T + T) from every rank
        # and multicasts each token's rows as consecutive 16-byte granules (the
        # column owners' 16-byte stores scatter over every token). Same rank-order
        # sums and conversions as `publish`.
        self.by_token = front is not None and batch > 64 and self.owners == self.ks
        self.tok = -(-self.n // (4 * self.ks)) * 4 if self.by_token else 0
        self.share_tok = 64 * self.tok  # one owner's floats from one rank
        self.received_tok = self.ks * self.share_tok * 4
        if self.by_token:
            _, split, valid, _ = front
            assert valid % 4 == 0 and split % 8 == 0 and (3584 // tp) % 8 == 0, front

    @cute.jit
    def __call__(self, *args):
        options = dict(pdl=self.front is not None, min_blocks_per_mp=1)
        launch(self.kernel, args, self.grid, 160, self.ks, **options)

    @cute.kernel
    def kernel(self, args):
        maps = args[1]
        tid, warp, lane, cta = thread()
        rank = cta % self.ks
        stages, stage = self.stages, self.stage
        smem = c.utils.SmemAllocator()
        ring = alloc(smem, c.Uint8, stages * stage, 1024).iterator
        size = max(self.received, self.received_tok) // 4
        received = alloc(smem, Float32, size, 16).iterator
        staged = alloc(smem, c.BFloat16, self.n * self.width, 16)  # owned h rows
        if c.const_expr(self.front is not None):  # owned front rows [token, half]
            size = max(self.n * 2 * (self.width + 1), self.tok * 68)
            staged = (staged, alloc(smem, Float32, size, 16))
        bars = alloc(smem, c.Uint64, 2 * stages + 3, 8).iterator
        slot = alloc(smem, Uint32, 1)
        if tid == 0:
            for s in c.range_constexpr(stages):
                cute.arch.mbarrier_init(bars + s, 129)  # TMA + 128 cp.async arrivals
                cute.arch.mbarrier_init(bars + stages + s, 1)
            for i in c.range_constexpr(3):
                cute.arch.mbarrier_init(bars + 2 * stages + i, 1)
            cute.arch.mbarrier_init_fence()
            # Every rank's gate and up partials of the owned columns.
            nbytes = self.received if rank < self.owners else 0
            if c.const_expr(self.by_token):  # every rank owns (owners == ks)
                nbytes = Int32(self.received)
                if cta // self.ks >= self.gtiles:
                    nbytes = Int32(self.received_tok)
            cute.arch.mbarrier_arrive_and_expect_tx(bars + 2 * stages + 2, nbytes)
            acquire_tensormap(maps.iterator)
            acquire_tensormap(maps.iterator + 128)
            if c.const_expr(self.front is not None):
                acquire_tensormap(maps.iterator + 256)
        if warp == 4:
            cute.arch.alloc_tmem(self.columns, slot.iterator)
            cute.arch.relinquish_tmem_alloc_permit()
        fence_tmem(before=True)
        cute.arch.sync_threads()
        fence_tmem()
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()  # every owner's receive barrier is armed
        tmem = slot[0]
        if c.const_expr(self.front is not None):
            # Weights do not depend on the predecessor: the first ring's worth.
            if tid == 0:
                m, k0, q = self.span(cta)
                for kb in c.range_constexpr(stages):
                    if kb < q:
                        self.load_tile(ring + kb * stage, maps, bars + kb, m, k0 + kb)
                # The rest of the front tiles' boxes (on the routing path) into L2.
                if m >= self.gtiles:
                    for kb in c.range(stages, q, unroll=1):
                        self.prefetch_tile(maps, m, k0 + kb)
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        if warp < 4:
            self.stream(args, ring, (received, staged), bars, tmem, cta)
        else:
            self.multiply(ring, bars, tmem, cta)
        release_tmem(tmem, self.columns, warp, 4)
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()

    @cute.jit
    def load_tile(self, tile, maps, barrier, m, k):
        """K block `k` of M-tile `m`: 32 gate and the matching 32 up rows, or (front
        tiles past the gate/up ones) 64 consecutive front rows."""
        if m < self.gtiles:
            rows = (32 * m, self.hidden + 32 * m)
            self.load_weight(tile, maps.iterator, barrier, *rows, 64 * k)
        else:
            row = 64 * (m - self.gtiles)
            self.load_weight(tile, maps.iterator + 256, barrier, row, row + 32, 64 * k)

    @cute.jit
    def prefetch_tile(self, maps, m, k):
        """L2 prefetch of `load_tile`'s two boxes."""
        if m < self.gtiles:
            prefetch_tma2(maps.iterator, 64 * k, 32 * m)
            prefetch_tma2(maps.iterator, 64 * k, self.hidden + 32 * m)
        else:
            row = 64 * (m - self.gtiles)
            prefetch_tma2(maps.iterator + 256, 64 * k, row)
            prefetch_tma2(maps.iterator + 256, 64 * k, row + 32)

    @cute.jit
    def span(self, cta):
        """(tile, first K block, K blocks) of the CTA's gate/up work."""
        k0, count = split(112, cta % self.ks, self.ks)
        return cta // self.ks, k0, count

    @cute.jit
    def multiply(self, ring, bars, tmem, cta):
        """Warp 4: every K block's four K16 MMAs and its stage release; gate/up
        completes barrier 0 of three, down (the same columns) barrier 1."""
        stages, q = self.stages, self.span(cta)[2]
        total = q
        if c.const_expr(not self.gate):
            total = q + (self.down if cta < ROWS else 0)
        instruction: Constexpr = (
            1 << 4 | 1 << 7 | 1 << 10 | self.n >> 3 << 17 | (self.rows // 16) << 24
        )
        done = bars + 2 * stages
        for kb in c.range(total, unroll=1):
            s = kb % stages
            wait(bars + s, kb // stages % 2, scope="cta")
            cute.arch.fence_proxy("async.shared", space="cta")
            fence_tmem()
            tile = ring + s * self.stage
            a, b = smem_desc(tile, True), smem_desc(tile + self.rows * 128, True)
            index = kb - q  # block index within the product
            if kb < q:
                index = kb
            release = Int32(kb + stages < total)
            mma_bf16_block(tmem, a, b, instruction, index, bars + stages + s, release)
            if kb == q - 1:
                self.elected(done)
        if c.const_expr(not self.gate):  # noqa: SIM102
            if cta < ROWS:
                self.elected(done + 1)

    @cute.jit
    def stream(self, args, ring, buffers, bars, tmem, cta):
        """Loader warps: gate/up blocks, the first down weights, the partial push,
        owned h columns, the h barrier, then the down blocks' h (and remaining
        weights) and the push."""
        x, maps, h, counters = args[0:4]
        stages, stage, hidden = self.stages, self.stage, self.hidden
        tid, _, _, _ = thread()
        m, k0, q = self.span(cta)
        gate_up, down = maps.iterator, maps.iterator + 128
        for kb in c.range(q, unroll=1):
            s = kb % stages
            tile = ring + s * stage
            if kb >= stages:
                wait(bars + stages + s, (kb // stages - 1) % 2, scope="cta")
            k = k0 + kb
            if c.const_expr(self.front is not None):
                if (tid == 0) & (kb >= stages):  # the first ring went before the wait
                    self.load_tile(tile, maps, bars + s, m, k)
            elif tid == 0:
                if c.const_expr(self.wide_gate):
                    cute.arch.mbarrier_arrive_and_expect_tx(bars + s, 16384)
                    for j in c.range_constexpr(4):
                        start = 64 * m + (j // 2) * hidden + (j % 2) * 32
                        load_tma2(tile + 4096 * j, gate_up, bars + s, 64 * k, start)
                else:
                    rows = (32 * m, hidden + 32 * m)
                    self.load_weight(tile, gate_up, bars + s, *rows, 64 * k)
            self.load_rows(tile + self.rows * 128, x, 64 * k)
            cute.arch.cp_async_mbarrier_arrive_noinc(bars + s)
        received, staged = buffers
        if c.const_expr(self.gate):
            self.partial(received, bars, tmem, cta, ring)
            self.reduce(args, received, staged, bars, cta)
            return
        early = min(self.down, stages)
        row0 = 64 * cta
        if cta < ROWS:
            for j in c.range(early, unroll=1):
                s = (q + j) % stages
                if q + j >= stages:
                    wait(bars + stages + s, ((q + j) // stages - 1) % 2, scope="cta")
                if tid == 0:
                    tile = ring + s * stage
                    self.load_weight(tile, down, bars + s, row0, row0 + 32, 64 * j)
        self.partial(received, bars, tmem, cta)
        self.reduce(args, received, staged, bars, cta)
        if tid == 0:
            wait_count(counters.iterator, GRID)
            if fetch_count(counters.iterator + 1) == GRID - 1:
                counters[0], counters[1] = Int32(0), Int32(0)
        named_barrier(1, 128)
        if cta < ROWS:
            for j in c.range(self.down, unroll=1):
                s = (q + j) % stages
                tile = ring + s * stage
                if j >= early:
                    wait(bars + stages + s, ((q + j) // stages - 1) % 2, scope="cta")
                    if tid == 0:
                        self.load_weight(tile, down, bars + s, row0, row0 + 32, 64 * j)
                self.load_rows(tile + 8192, h, 64 * j)
                cute.arch.cp_async_mbarrier_arrive_noinc(bars + s)
            wait(bars + 2 * self.stages + 1, 0, scope="cta")
            fence_tmem()
            self.push(args[4:8], ring, self.accumulated(tmem), row0)

    @cute.jit
    def partial(self, received, bars, tmem, cta, ring=None):
        """Push the CTA's FP32 gate/up rows to their h columns' owners: row r (gate
        r, or up r - 32) of column g = r % 32 lands in owner g // width's slot
        [rank, r // 32, g % width]. With the front rows, the slots are staged in the
        drained ring and each owner's leaves in one DSMEM bulk copy."""
        tid, warp, lane, _ = thread()
        rank = cta % self.ks
        wait(bars + 2 * self.stages, 0, scope="cta")
        fence_tmem()
        values = self.accumulated(tmem)
        if c.const_expr(self.front is not None):
            if c.const_expr(self.by_token):
                if cta // self.ks >= self.gtiles:
                    self.partial_tokens(values, received, bars, rank, ring)
                else:
                    self.partial_columns(values, received, bars, rank, ring)
            else:
                self.partial_columns(values, received, bars, rank, ring)
            return
        lanes: Constexpr = self.rows // 4
        half: Constexpr = self.rows // 2
        if lane < lanes:
            row = lanes * warp + lane
            g = row % half
            cell = ((rank * 2 + row // half) * self.width + g % self.width) * self.n
            arrived = bars + 2 * self.stages + 2  # the owner's receive barrier
            for v in c.range_constexpr(self.n // 4):
                chunk = tuple(values[4 * v + i] for i in range(4))
                push_float(received + cell + 4 * v, chunk, arrived, g // self.width)

    @cute.jit
    def slot(self, t, j):
        """Token `t`'s place in a partial row of column `j`: with the front rows
        the row's 16-byte chunks rotate by `j` (conflict-free staging stores)."""
        if c.const_expr(self.front is None):
            return t
        chunks: Constexpr = self.n // 4
        return (t // 4 + j) % chunks * 4 + t % 4

    @cute.jit
    def partial_columns(self, values, received, bars, rank, ring):
        """With the front rows: the column owners' slots are staged in the drained
        ring and each owner's leaves in one DSMEM bulk copy."""
        tid, warp, lane, _ = thread()
        share: Constexpr = 2 * self.width * self.n  # one owner's floats
        if lane < 16:
            row = 16 * warp + lane
            g = row % 32
            owner = g // self.width
            cell = ((owner * 2 + row // 32) * self.width + g % self.width) * self.n
            for v in c.range_constexpr(self.n // 4):
                words = tuple(float_bits(values[4 * v + i]) for i in range(4))
                at_v = cell + self.slot(4 * v, g % self.width)
                store_words(ring + at_v * 4, words, shared=True)
        cute.arch.fence_proxy("async.shared", space="cta")
        named_barrier(1, 128)
        if tid < self.owners:
            arrived = bars + 2 * self.stages + 2
            source = ring + tid * share * 4
            dst = received + rank * share
            copy_s2cluster(dst, source, arrived, tid, size=share * 4)

    @cute.jit
    def partial_tokens(self, values, received, bars, rank, ring):
        """`by_token` front cluster: this CTA's FP32 rows go to owner o as [row,
        token] over tokens [o T, o T + T) (16-byte chunks rotated by row), one DSMEM
        bulk copy per owner."""
        tid, warp, lane, _ = thread()
        tok: Constexpr = self.tok
        chunks: Constexpr = self.tok // 4
        share: Constexpr = self.share_tok
        if lane < 16:
            row = 16 * warp + lane
            for o in c.range_constexpr(self.ks):
                for v in c.range_constexpr(chunks):
                    cols = [o * tok + 4 * v + i for i in range(4)]
                    words = tuple(  # columns past the MMA's N are never published
                        float_bits(values[j]) if j < self.columns else Uint32(0)
                        for j in cols
                    )
                    at_v = o * share + row * tok + (v + row) % chunks * 4
                    store_words(ring + at_v * 4, words, shared=True)
        cute.arch.fence_proxy("async.shared", space="cta")
        named_barrier(1, 128)
        if tid < self.ks:
            arrived = bars + 2 * self.stages + 2
            source = ring + tid * share * 4
            dst = received + rank * share
            copy_s2cluster(dst, source, arrived, tid, size=share * 4)

    @cute.jit
    def reduce(self, args, received, staged, bars, cta):
        """Owner: a thread per (column, token) sums the parts in rank order and
        applies SiTU; the rows leave in `width`-column vectors. Then the CTA counts
        into the h barrier (fused only)."""
        h, counters = args[2:4]
        beta, linear_beta = args[8:10]
        tid, _, _, _ = thread()
        m, rank = cta // self.ks, cta % self.ks
        wait(bars + 2 * self.stages + 2, 0)  # peers' DSMEM stores
        parts = view(received, 0, Float32, max(self.received, self.received_tok) // 4)
        if c.const_expr(self.front is None):
            if rank < self.owners:
                self.owned_h(h, parts, staged, m, rank, beta, linear_beta)
        else:
            staged, rows = staged
            if rank < self.owners:
                if m < self.gtiles:
                    self.owned_h(h, parts, staged, m, rank, beta, linear_beta)
                else:
                    if c.const_expr(self.by_token):
                        self.publish_tokens(args, parts, rows, m - self.gtiles, rank)
                    else:
                        self.publish(args, parts, rows, m - self.gtiles, rank)
        named_barrier(1, 128)
        if c.const_expr(not self.gate):  # noqa: SIM102
            if tid == 0:
                cute.arch.fence_acq_rel_gpu()
                release_count(counters.iterator)

    @cute.jit
    def owned_h(self, h, parts, staged, m, rank, beta, linear_beta):
        """Owner of gate/up tile `m`: SiTU of the summed parts into `width`-column
        h vectors."""
        tid, _, _, _ = thread()
        batch, width = self.batch, self.width
        for i in c.range_constexpr((width * batch + 127) // 128):
            item = tid + 128 * i
            if item < width * batch:
                j, t = item // batch, item % batch
                sums = [Float32(0), Float32(0)]
                for source in c.range_constexpr(self.ks):
                    for half in c.range_constexpr(2):
                        cell = (source * 2 + half) * width + j
                        sums[half] = sums[half] + parts[cell * self.n + self.slot(t, j)]
                gate = Float32(c.BFloat16(sums[0]))
                up = Float32(c.BFloat16(sums[1]))
                value = c.BFloat16(situ_and_mul(gate, up, beta, linear_beta))
                staged[t * width + j] = value
        named_barrier(1, 128)
        if c.const_expr(self.wide_gate):
            if tid < batch * 2:
                row = staged.iterator + tid * 8
                col = 64 * m + width * rank + (tid % 2) * 8
                store_words(at(h, tid // 2, col), smem_words(row))
        elif tid < batch:
            row = staged.iterator + tid * width
            words = smem_words(row) if width == 8 else smem_words(row, count=2)
            store_words(at(h, tid, 32 * m + width * rank), words)

    @cute.jit
    def publish(self, args, parts, rows, f, rank):
        """Owner of front tile `f`: sums each (row, token) in rank order, then
        publishes `width`-row vectors like the front GEMM: FP32 router logits (rows
        < valid) and BF16 latent columns (rows >= split), -0 made +0, as multicast
        stores into the front mailbox (`mc`; this rank's `slot` / `base`)."""
        mc, slot, base = args[10:13]
        _, split, valid, pitch = self.front
        tid, _, _, _ = thread()
        batch, width = self.batch, self.width
        shard: Constexpr = 3584 // self.tp
        for i in c.range_constexpr((width * batch + 127) // 128):
            item = tid + 128 * i
            if item < width * batch:
                j, t = item // batch, item % batch
                for half in c.range_constexpr(2):
                    total = Float32(0)
                    for source in c.range_constexpr(self.ks):
                        cell = (source * 2 + half) * width + j
                        total = total + parts[cell * self.n + self.slot(t, j)]
                    rows[(t * 2 + half) * (width + 1) + j] = total
        named_barrier(1, 128)
        # (token, half) items: one per thread up to 64 rows, more past it.
        for r in c.range_constexpr((2 * batch + 127) // 128):
            item = tid + 128 * r if r else tid
            if item < 2 * batch:
                t, half = item // 2, item % 2
                row = 64 * f + 32 * half + width * rank
                values = [rows[item * (width + 1) + v] for v in range(width)]
                if row < valid:
                    for v in c.range_constexpr(width // 4):
                        if row + 4 * v < valid:  # router rows only (pad rows spill: TP32)
                            words = tuple(
                                positive_zero32(values[4 * v + i]) for i in range(4)
                            )
                            offset = t * pitch + 3584 + 2 * (slot + row + 4 * v)
                            multicast_words(mc + Int64(offset) * 2, words, kind="bf16x2")
                elif (row >= split) & (row - split < shard):
                    pairs = range(0, width, 2)
                    words = tuple(
                        positive_zero(values[i], values[i + 1]) for i in pairs
                    )
                    offset = t * pitch + base + row - split
                    multicast_words(mc + Int64(offset) * 2, words, kind="bf16x2")

    @cute.jit
    def publish_tokens(self, args, parts, rows, f, rank):
        """`by_token` owner `rank` of front tile `f`: sums each (row, token) of its
        tokens in rank order (from 0.0, as `publish`), then multicasts each token's
        rows as consecutive 16-byte granules: FP32 router logits (rows < valid, four
        per granule) and BF16 latent columns (rows in [split, split + shard), eight
        per granule), -0 made +0."""
        mc, slot, base = args[10:13]
        _, split, valid, pitch = self.front
        tid, _, _, _ = thread()
        tok: Constexpr = self.tok
        chunks: Constexpr = self.tok // 4
        share: Constexpr = self.share_tok
        shard: Constexpr = 3584 // self.tp
        for i in c.range_constexpr(64 * tok // 128):
            item = tid + 128 * i
            row, tl = item // tok, item % tok  # lanes along a row's tokens
            at_t = row * tok + (tl // 4 + row) % chunks * 4 + tl % 4
            total = Float32(0)
            for source in c.range_constexpr(self.ks):
                total = total + parts[source * share + at_t]
            rows[tl * 68 + row] = total
        named_barrier(1, 128)
        r0 = Int32(64) * f
        logit_granules = Int32(0)
        if r0 < valid:
            logit_rows = valid - r0
            if logit_rows > 64:
                logit_rows = Int32(64)
            logit_granules = (logit_rows + 3) // 4
        latent0 = r0
        if latent0 < split:
            latent0 = Int32(split)
        latent_end = r0 + 64
        if latent_end > split + shard:
            latent_end = Int32(split + shard)
        granules: Constexpr = 16 * tok  # lanes over a token's granules
        for i in c.range_constexpr((granules + 127) // 128):
            item = tid + 128 * i
            tl, g = item // 16, item % 16
            t = rank * tok + tl
            if (item < granules) & (t < self.batch):
                if g < logit_granules:
                    r = r0 + 4 * g
                    values = [rows[tl * 68 + 4 * g + k] for k in range(4)]
                    words = tuple(positive_zero32(values[k]) for k in range(4))
                    offset = t * pitch + 3584 + 2 * (slot + r)
                    multicast_words(mc + Int64(offset) * 2, words, kind="bf16x2")
                else:
                    r = latent0 + 8 * (g - logit_granules)
                    if r < latent_end:
                        lr = r - r0
                        values = [rows[tl * 68 + lr + k] for k in range(8)]
                        pairs = range(0, 8, 2)
                        words = tuple(
                            positive_zero(values[k], values[k + 1]) for k in pairs
                        )
                        offset = t * pitch + base + r - split
                        multicast_words(mc + Int64(offset) * 2, words, kind="bf16x2")


class SharedDown(SharedBase):
    """The split variant's down projection beside the routed experts: `sms`
    persistent CTAs (one per SM the experts' grid leaves) stage h [N, hidden] once,
    take every `sms`-th 64-row tile, stream its W blocks through a TMA ring (warp 5)
    into alternating TMEM accumulators (warp 4) and peer-store each tile like the
    fused kernel (warps 0-3). Exactly the fused kernel's down numerics."""

    def __init__(self, tp, batch, sms, budget=200 * 1024):
        super().__init__(tp, batch)
        # Past 64 rows (W112) h [N, hidden] does not fit beside the ring: the
        # CTAs take two token halves (`kernel_halves`), the first `rows` tokens and
        # the rest, `sms` / 2 CTAs each; each CTA stages its half's h once and runs
        # every `sms` / 2-th tile over it (N = `rows` rounded to 8). Each output
        # element is the same K-ordered MMA chain as with the whole batch.
        self.halves, self.rows = 1, batch
        if batch > 64:
            budget = WIDE_DOWN_BUDGET
            ring = budget - self.down * self.n * 128 - self.n * 68 * 4
            if ring // 8192 < WIDE_DOWN_STAGES:
                self.halves, self.rows = 2, -(-batch // 2)
                self.n = (self.rows + 7) // 8 * 8
                self.columns = max(32, 1 << (self.n - 1).bit_length())
                assert sms % 2 == 0, sms
        self.sms, self.image = sms, self.down * self.n * 128  # h as B tiles
        ring = budget - self.image - self.n * 68 * 4
        self.stages = min(24, ring // 8192)  # W [64, 64] K blocks (8 KB)

    @cute.jit
    def __call__(self, *args):
        options = dict(pdl=False, min_blocks_per_mp=1)
        if c.const_expr(self.halves == 1):
            launch(self.kernel, args, self.sms, 192, **options)
        else:
            launch(self.kernel_halves, args, self.sms, 192, **options)

    @cute.jit
    def load_half(self, tile, source, column, t0, valid):
        """`load_rows` of rows [t0, t0 + valid) (valid <= `rows`) into tile rows
        [0, valid); the tile's later rows are left alone (their columns are never
        pushed)."""
        tid, _, _, _ = thread()
        for i in c.range_constexpr((self.rows * 8 + 127) // 128):
            item = tid + 128 * i
            if item < valid * 8:
                row, chunk = item // 8, item % 8
                dst = tile + row // 8 * 1024 + row % 8 * 128 + (chunk ^ row % 8) * 16
                copy_g2s(dst, at(source, t0 + row, column + chunk * 8))

    @cute.jit
    def push_half(self, mailbox, staging, values, row0, t0, valid):
        """`push` of the half's `valid` tokens, landing at token rows t0 + t."""
        peers, parity, rank, capacity = mailbox
        tid, warp, lane, _ = thread()
        tile = view(staging, 0, Float32, (self.n, 68), (68, 1))
        if lane < 16:
            for t in c.range_constexpr(self.n):
                tile[t, 16 * warp + lane] = values[t]
        named_barrier(1, 128)
        shard: Constexpr = 7168 // self.tp
        peer, column = row0 // shard, row0 % shard
        for i in c.range_constexpr((self.n * 8 + 127) // 128):
            item = tid + 128 * i
            if item < valid * 8:
                t, part = item // 8, item % 8
                reduced = []
                for half in c.range_constexpr(2):
                    words = smem_words(at(tile, t, part * 8 + half * 4))
                    reduced += [bits_float(w) for w in words]
                packed = tuple(
                    pack_pair(reduced[2 * v], reduced[2 * v + 1], policy="latent")
                    for v in range(4)
                )
                row = (parity * self.tp + rank) * capacity + t0 + t
                offset = Int64(row * shard + column + part * 8)
                store_relaxed(peers[peer] + offset * 2, packed)
        named_barrier(1, 128)

    @cute.kernel
    def kernel_halves(self, args):
        """`kernel` over two token halves: CTA `cta` takes half cta // (sms / 2) and
        every sms / 2-th tile from cta % (sms / 2)."""
        h, maps = args[0:2]
        tid, warp, lane, cta = thread()
        stages, columns = self.stages, self.columns
        smem = c.utils.SmemAllocator()
        image = alloc(smem, c.Uint8, self.image, 1024).iterator
        ring = alloc(smem, c.Uint8, stages * 8192, 1024).iterator
        staging = alloc(smem, c.Uint8, self.n * 68 * 4, 16).iterator
        bars = alloc(smem, c.Uint64, 2 * stages + 5, 8).iterator
        slot = alloc(smem, Uint32, 1)
        acc_full, acc_empty, ready = (bars + 2 * stages + i for i in (0, 2, 4))
        if tid == 0:
            for s in c.range_constexpr(stages):
                cute.arch.mbarrier_init(bars + s, 1)
                cute.arch.mbarrier_init(bars + stages + s, 1)
            for i in c.range_constexpr(2):
                cute.arch.mbarrier_init(acc_full + i, 1)
                cute.arch.mbarrier_init(acc_empty + i, 128)
            cute.arch.mbarrier_init(ready, 128)
            cute.arch.mbarrier_init_fence()
        if warp == 4:
            cute.arch.alloc_tmem(2 * columns, slot.iterator)
            cute.arch.relinquish_tmem_alloc_permit()
        fence_tmem(before=True)
        cute.arch.sync_threads()
        fence_tmem()
        tmem = slot[0]
        per: Constexpr = self.sms // 2  # CTAs per half
        half, part = cta // per, cta % per
        t0 = half * self.rows
        valid = c.select_(half == 0, Int32(self.rows), Int32(self.batch - self.rows))
        tiles = (ROWS - part + per - 1) // per
        if warp < 4:
            for j in c.range_constexpr(self.down):
                self.load_half(image + j * self.n * 128, h, 64 * j, t0, valid)
            cute.arch.cp_async_mbarrier_arrive_noinc(ready)
            for i in c.range(tiles, unroll=1):
                wait(acc_full + i % 2, i // 2 % 2, scope="cta")
                fence_tmem()
                values = self.accumulated(tmem + Uint32(i % 2 * columns))
                cute.arch.mbarrier_arrive(acc_empty + i % 2)
                row0 = 64 * (part + i * per)
                self.push_half(args[2:6], staging, values, row0, t0, valid)
        elif warp == 4:
            self.multiply(image, ring, bars, tmem, tiles)
        elif lane == 0:
            down = maps.iterator + 128
            acquire_tensormap(down)  # in the thread that issues its TMAs
            for i in c.range(tiles, unroll=1):
                row0 = 64 * (part + i * per)
                for j in c.range(self.down, unroll=1):
                    g = i * self.down + j
                    s = g % stages
                    if g >= stages:
                        wait(bars + stages + s, (g // stages - 1) % 2, scope="cta")
                    self.load_weight(
                        ring + s * 8192, down, bars + s, row0, row0 + 32, 64 * j
                    )
        release_tmem(tmem, 2 * columns, warp, 4)

    @cute.kernel
    def kernel(self, args):
        h, maps = args[0:2]
        tid, warp, lane, cta = thread()
        stages, columns = self.stages, self.columns
        smem = c.utils.SmemAllocator()
        image = alloc(smem, c.Uint8, self.image, 1024).iterator
        ring = alloc(smem, c.Uint8, stages * 8192, 1024).iterator
        staging = alloc(smem, c.Uint8, self.n * 68 * 4, 16).iterator
        # full [stages], empty [stages], accumulator full [2] / empty [2], h ready
        bars = alloc(smem, c.Uint64, 2 * stages + 5, 8).iterator
        slot = alloc(smem, Uint32, 1)
        acc_full, acc_empty, ready = (bars + 2 * stages + i for i in (0, 2, 4))
        if tid == 0:
            for s in c.range_constexpr(stages):
                cute.arch.mbarrier_init(bars + s, 1)
                cute.arch.mbarrier_init(bars + stages + s, 1)
            for i in c.range_constexpr(2):
                cute.arch.mbarrier_init(acc_full + i, 1)
                cute.arch.mbarrier_init(acc_empty + i, 128)
            cute.arch.mbarrier_init(ready, 128)
            cute.arch.mbarrier_init_fence()
        if warp == 4:
            cute.arch.alloc_tmem(2 * columns, slot.iterator)
            cute.arch.relinquish_tmem_alloc_permit()
        fence_tmem(before=True)
        cute.arch.sync_threads()
        fence_tmem()
        tmem = slot[0]
        tiles = (ROWS - cta + self.sms - 1) // self.sms
        if warp < 4:
            for j in c.range_constexpr(self.down):
                self.load_rows(image + j * self.n * 128, h, 64 * j)
            cute.arch.cp_async_mbarrier_arrive_noinc(ready)
            for i in c.range(tiles, unroll=1):
                wait(acc_full + i % 2, i // 2 % 2, scope="cta")
                fence_tmem()
                values = self.accumulated(tmem + Uint32(i % 2 * columns))
                cute.arch.mbarrier_arrive(acc_empty + i % 2)
                self.push(args[2:6], staging, values, 64 * (cta + i * self.sms))
        elif warp == 4:
            self.multiply(image, ring, bars, tmem, tiles)
        elif lane == 0:
            down = maps.iterator + 128
            acquire_tensormap(down)  # in the thread that issues its TMAs
            for i in c.range(tiles, unroll=1):
                row0 = 64 * (cta + i * self.sms)
                for j in c.range(self.down, unroll=1):
                    g = i * self.down + j
                    s = g % stages
                    if g >= stages:
                        wait(bars + stages + s, (g // stages - 1) % 2, scope="cta")
                    self.load_weight(
                        ring + s * 8192, down, bars + s, row0, row0 + 32, 64 * j
                    )
        release_tmem(tmem, 2 * columns, warp, 4)

    @cute.jit
    def multiply(self, image, ring, bars, tmem, tiles):
        """Warp 4: each tile's K blocks into accumulator half i % 2."""
        stages, columns = self.stages, self.columns
        instruction: Constexpr = 1 << 4 | 1 << 7 | 1 << 10 | self.n >> 3 << 17 | 4 << 24
        acc_full, acc_empty, ready = (bars + 2 * stages + i for i in (0, 2, 4))
        total = tiles * self.down
        wait(ready, 0, scope="cta")
        cute.arch.fence_proxy("async.shared", space="cta")
        for i in c.range(tiles, unroll=1):
            if i >= 2:
                wait(acc_empty + i % 2, (i // 2 - 1) % 2, scope="cta")
            fence_tmem()
            d = tmem + Uint32(i % 2 * columns)
            for j in c.range(self.down, unroll=1):
                g = i * self.down + j
                s = g % stages
                wait(bars + s, g // stages % 2, scope="cta")
                fence_tmem()
                a = smem_desc(ring + s * 8192, True)
                b = smem_desc(image + j * self.n * 128, True)
                release = Int32(g + stages < total)
                mma_bf16_block(d, a, b, instruction, j, bars + stages + s, release)
            self.elected(acc_full + i % 2)


@asm()
def _sd_stamp(address):
    """SHARED-lane probe: st.global [address] = %clock64 (K31_SHARED_SD_STAMP)."""
    code = "{ .reg .b64 t; mov.u64 t, %clock64; st.global.u64 [$0], t; }"
    return code, "l,~{memory}", (address,)


@asm()
def _sd_stamp_gt(address):
    code = "{ .reg .b64 t; mov.u64 t, %globaltimer; st.global.u64 [$0], t; }"
    return code, "l,~{memory}", (address,)


class SharedDownSitu(SharedDown):
    """The TP16 B8 shared expert's down GEMM + RS push on `sms` persistent CTAs beside
    the routed experts, launched programmatically right behind its predecessor on the
    side stream, so its CTAs take their SMs before the experts' grid and stream the
    first ring of down weights (and, with `prefetch`, L2-prefetch the rest) before the
    dependency wait. `fused`: the predecessor is the split-K gate/up GEMM and warps 0-3
    compute SiTU into the SMEM h image after the wait (the routing kernel's SiTU role
    arithmetic); else the predecessor is that SiTU kernel (launched with an entry
    release) and h [batch, hidden] is copied in. `m`: weight rows per tile and MMA (64
    or 128). Down numerics are the split-K chain's (K-ordered K16 BF16 MMAs, FP32
    accumulator, RN BF16, -0 made +0): its push rows bit for bit."""

    def __init__(self, tp, batch, sms, budget=200 * 1024, prefetch=True, fused=True,
                 m=64):  # fmt: skip
        SharedBase.__init__(self, tp, batch)
        assert batch <= 64 and m in (64, 128)
        self.halves, self.rows, self.sms, self.m = 1, batch, sms, m
        self.fused, self.prefetch = fused, prefetch
        self.image = self.down * self.n * 128  # h as B tiles
        self.pitch = m + 4  # staging row (FP32) of one token
        self.stage_bytes = m * 128  # one 64-K block of m rows
        ring = budget - self.image - self.n * self.pitch * 4
        self.stages = min(24, ring // self.stage_bytes)
        self.ntiles = 7168 // m
        # SHARED-lane timing probes (K31_SHARED_SD_DBG bits; never served): 1 no MMAs,
        # 2 no RS stores, 4 no SiTU image.
        self.dbg = int(os.environ.get("K31_SHARED_SD_DBG", "0"))
        self.stamp = int(os.environ.get("K31_SHARED_SD_STAMP", "0"))  # device address

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.sms, 192, pdl=True, min_blocks_per_mp=1)

    @cute.jit
    def mark(self, cta, slot):
        if c.const_expr(self.stamp != 0):
            _sd_stamp(Int64(self.stamp) + Int64(cta) * 256 + Int64(slot) * 8)

    @cute.jit
    def situ_image(self, image, gate_up, beta, linear_beta):
        """h [batch, hidden] as the B tiles of `load_rows`, from FP32 gate/up rows:
        every load first, then the arithmetic."""
        tid, _, _, _ = thread()
        count: Constexpr = self.down * self.batch * 8  # (K block, token, chunk)
        rounds: Constexpr = (count + 127) // 128
        g = cute.make_rmem_tensor((rounds, 16), Float32)
        for i in c.range_constexpr(rounds):
            item = tid + 128 * i
            if item < count:
                j, r = item // (self.batch * 8), item % (self.batch * 8)
                row, column = r // 8, 64 * j + 8 * (r % 8)
                for q in c.range_constexpr(4):
                    col = column + 4 * (q % 2) + (q // 2) * self.hidden
                    w = load_words(at(gate_up, row, col), count=4, mutable=True,
                                   result_type=Float32, word_type="f32")
                    for e in c.range_constexpr(4):
                        g[i, 4 * q + e] = w[e]
        for i in c.range_constexpr(rounds):
            item = tid + 128 * i
            if item < count:
                j, r = item // (self.batch * 8), item % (self.batch * 8)
                row, chunk = r // 8, r % 8
                values = []
                for e in c.range_constexpr(8):
                    gate = Float32(c.BFloat16(g[i, e]))
                    up = Float32(c.BFloat16(g[i, 8 + e]))
                    values.append(situ_and_mul(gate, up, beta, linear_beta))
                words = tuple(
                    pack_pair(values[2 * v], values[2 * v + 1], policy=None)
                    for v in range(4)
                )
                dst = image + j * self.n * 128 + row // 8 * 1024 + row % 8 * 128
                store_words(dst + (chunk ^ row % 8) * 16, words, shared=True)
        cute.arch.fence_proxy("async.shared", space="cta")

    @cute.jit
    def load_block(self, tile, descriptor, barrier, row0, column):
        cute.arch.mbarrier_arrive_and_expect_tx(barrier, self.stage_bytes)
        for q in c.range_constexpr(self.m // 32):
            load_tma2(tile + 4096 * q, descriptor, barrier, column, row0 + 32 * q)

    @cute.jit
    def push_tile(self, mailbox, staging, values, row0):
        """Rows [row0, + m) of this tile -> FP32 [token, row] staging -> BF16 (-0 made
        +0) 16-byte peer stores into the RS slot of the rows' shard."""
        peers, parity, rank, capacity = mailbox
        tid, warp, lane, _ = thread()
        tile = view(staging, 0, Float32, (self.n, self.pitch), (self.pitch, 1))
        if c.const_expr(self.m == 64):
            if lane < 16:
                for t in c.range_constexpr(self.batch):
                    tile[t, 16 * warp + lane] = values[t]
        else:
            for t in c.range_constexpr(self.batch):
                tile[t, 32 * warp + lane] = values[t]
        named_barrier(1, 128)
        shard: Constexpr = 7168 // self.tp
        parts: Constexpr = self.m // 8
        count: Constexpr = self.batch * parts
        for i in c.range_constexpr((count + 127) // 128):
            item = tid + 128 * i
            if item < count:
                t, part = item // parts, item % parts
                reduced = []
                for half in c.range_constexpr(2):
                    words = smem_words(at(tile, t, part * 8 + half * 4))
                    reduced += [bits_float(w) for w in words]
                packed = tuple(
                    pack_pair(reduced[2 * v], reduced[2 * v + 1], policy="latent")
                    for v in range(4)
                )
                column = row0 + part * 8
                row = (parity * self.tp + rank) * capacity + t
                offset = Int64(row * shard + column % shard)
                store_relaxed(peers[column // shard] + offset * 2, packed)
        named_barrier(1, 128)

    @cute.jit
    def multiply(self, image, ring, bars, tmem, tiles):
        """Warp 4: each tile's K blocks into accumulator half i % 2."""
        stages, columns, sb = self.stages, self.columns, self.stage_bytes
        instruction: Constexpr = (
            1 << 4 | 1 << 7 | 1 << 10 | self.n >> 3 << 17 | self.m >> 4 << 24
        )
        acc_full, acc_empty, ready = (bars + 2 * stages + i for i in (0, 2, 4))
        total = tiles * self.down
        wait(ready, 0, scope="cta")
        cute.arch.fence_proxy("async.shared", space="cta")
        for i in c.range(tiles, unroll=1):
            if i >= 2:
                wait(acc_empty + i % 2, (i // 2 - 1) % 2, scope="cta")
            fence_tmem()
            d = tmem + Uint32(i % 2 * columns)
            for j in c.range(self.down, unroll=1):
                g = i * self.down + j
                s = g % stages
                wait(bars + s, g // stages % 2, scope="cta")
                fence_tmem()
                if c.const_expr(self.stamp != 0):
                    if g == 0:
                        self.mark(cute.arch.block_idx()[0], 14)
                a = smem_desc(ring + s * sb, True)
                b = smem_desc(image + j * self.n * 128, True)
                release = Int32(g + stages < total)
                if c.const_expr(self.dbg & 1):
                    if release != 0:
                        self.elected(bars + stages + s)
                else:
                    mma_bf16_block(d, a, b, instruction, j, bars + stages + s, release)
            self.elected(acc_full + i % 2)

    @cute.kernel
    def kernel(self, args):
        source, maps = args[0:2]
        beta, linear_beta = args[6:8]
        tid, warp, lane, cta = thread()
        stages, columns, sb = self.stages, self.columns, self.stage_bytes
        smem = c.utils.SmemAllocator()
        image = alloc(smem, c.Uint8, self.image, 1024).iterator
        ring = alloc(smem, c.Uint8, stages * sb, 1024).iterator
        staging = alloc(smem, c.Uint8, self.n * self.pitch * 4, 16).iterator
        bars = alloc(smem, c.Uint64, 2 * stages + 5, 8).iterator
        slot = alloc(smem, Uint32, 1)
        acc_full, acc_empty, ready = (bars + 2 * stages + i for i in (0, 2, 4))
        if tid == 0:
            for s in c.range_constexpr(stages):
                cute.arch.mbarrier_init(bars + s, 1)
                cute.arch.mbarrier_init(bars + stages + s, 1)
            for i in c.range_constexpr(2):
                cute.arch.mbarrier_init(acc_full + i, 1)
                cute.arch.mbarrier_init(acc_empty + i, 128)
            cute.arch.mbarrier_init(ready, 128)
            cute.arch.mbarrier_init_fence()
        if warp == 4:
            cute.arch.alloc_tmem(2 * columns, slot.iterator)
            cute.arch.relinquish_tmem_alloc_permit()
        fence_tmem(before=True)
        cute.arch.sync_threads()
        fence_tmem()
        tmem = slot[0]
        tiles = (self.ntiles - cta + self.sms - 1) // self.sms
        if c.const_expr(self.stamp != 0):
            if tid == 0:
                _sd_stamp_gt(Int64(self.stamp) + Int64(cta) * 256)
                self.mark(cta, 1)
        if warp < 4:
            cute.arch.griddepcontrol_wait()  # the predecessor's rows complete
            if tid == 0:
                self.mark(cta, 5)
            if c.const_expr(self.fused):
                if c.const_expr(not self.dbg & 4):
                    self.situ_image(image, source, beta, linear_beta)
                cute.arch.mbarrier_arrive(ready)
            else:
                for j in c.range_constexpr(self.down):
                    self.load_rows(image + j * self.n * 128, source, 64 * j)
                cute.arch.cp_async_mbarrier_arrive_noinc(ready)
            if tid == 0:
                self.mark(cta, 6)
            for i in c.range(tiles, unroll=1):
                wait(acc_full + i % 2, i // 2 % 2, scope="cta")
                fence_tmem()
                values = self.accumulated(tmem + Uint32(i % 2 * columns))
                cute.arch.mbarrier_arrive(acc_empty + i % 2)
                if c.const_expr(not self.dbg & 2):
                    self.push_tile(args[2:6], staging, values, self.m * (cta + i * self.sms))
                if tid == 0:
                    self.mark(cta, 7 + i)
        elif warp == 4:
            self.multiply(image, ring, bars, tmem, tiles)
        elif lane == 0:
            # Weights do not depend on the predecessor: stream before its end.
            down = maps.iterator + 128
            acquire_tensormap(down)  # in the thread that issues its TMAs
            if c.const_expr(self.prefetch):
                for g in c.range(stages, tiles * self.down, unroll=1):
                    row0 = self.m * (cta + g // self.down * self.sms)
                    column = 64 * (g % self.down)
                    for q in c.range_constexpr(self.m // 32):
                        prefetch_tma2(down, column, row0 + 32 * q)
            self.mark(cta, 2)
            for i in c.range(tiles, unroll=1):
                row0 = self.m * (cta + i * self.sms)
                for j in c.range(self.down, unroll=1):
                    g = i * self.down + j
                    s = g % stages
                    if g >= stages:
                        wait(bars + stages + s, (g // stages - 1) % 2, scope="cta")
                    self.load_block(ring + s * sb, down, bars + s, row0, 64 * j)
            self.mark(cta, 4)
        release_tmem(tmem, 2 * columns, warp, 4)
        if c.const_expr(self.stamp != 0):
            if tid == 0:
                self.mark(cta, 16)


@functools.cache
def compile_down_situ(tp, batch, device, sms, prefetch=True, fused=True, m=64):
    """Arguments: gate/up FP32 [batch, 2 hidden] (`fused`) or h [batch, hidden],
    `weight_maps`, RS peers, parity, rank, capacity, beta, linear beta
    (`SharedDownSitu`)."""
    hidden = 6144 // tp
    if fused:
        args: tuple = (fake((batch, 2 * hidden), None, c.Float32),)
    else:
        args = (fake((batch, hidden)),)
    args += (fake((256,), None, c.Uint8, 64),)
    args += (fake((tp,), None, Int64), Int32(0), Int32(0), Int32(0))
    args += (Float32(4), Float32(25))
    kernel = SharedDownSitu(tp, batch, sms, prefetch=prefetch, fused=fused, m=m)
    with torch.accelerator.device_index(device):
        return cute.compile(kernel, *args, make_fake_stream())


@functools.cache
def compile_shared(tp, batch, device, gate=False, front=None, wide_gate=False):
    """Arguments: x, `weight_maps`, h, counters, RS peers, parity, rank, capacity,
    beta, linear beta. `gate`: the split variant's gate/up + SiTU half; `front`
    (rows, split, valid, mailbox row): with the MoE front GEMM's rows, whose results
    go to the front mailbox (more arguments: multicast address, logit slot, latent
    base; `weight_maps` with the front's)."""
    maps = fake((256 if front is None else 384,), None, c.Uint8, 64)
    args: tuple = (fake((batch, 7168)), maps, fake((batch, 6144 // tp)))
    args += (fake((COUNTERS,), None, Int32), fake((tp,), None, Int64))
    args += (Int32(0), Int32(0), Int32(0), Float32(4), Float32(25))
    if front is not None:
        args += (Int64(0), Int32(0), Int32(0))
    ring = 80 * 1024 if front is None else FRONT_RING[tp]
    if wide_gate:
        assert gate and front is None and tp == 8 and batch in (12, 18, 24, 30)
        ring = 160 * 1024
    kernel = SharedUmma(tp, batch, ring, gate, front, wide_gate)
    with torch.accelerator.device_index(device):
        return cute.compile(kernel, *args, make_fake_stream())


@functools.cache
def compile_down(tp, batch, device, sms):
    """Arguments: h, `weight_maps`, RS peers, parity, rank, capacity."""
    args: tuple = (fake((batch, 6144 // tp)), fake((256,), None, c.Uint8, 64))
    args += (fake((tp,), None, Int64), Int32(0), Int32(0), Int32(0))
    kernel = SharedDown(tp, batch, sms)
    with torch.accelerator.device_index(device):
        return cute.compile(kernel, *args, make_fake_stream())


def scratch(device):
    """Model-owned fused shared-expert counters (zeroed; re-armed by each launch)."""
    return torch.zeros(COUNTERS, dtype=torch.int32, device=device)
