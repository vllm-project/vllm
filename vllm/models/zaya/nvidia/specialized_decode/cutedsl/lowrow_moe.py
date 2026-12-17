# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA1 routed experts for calls of at most `MAX_ROWS` rows: one persistent launch.

16 experts, top-1, hidden and intermediate 2048, SiLU(gate) * up. The engine follows
Kimi K3's `PersistentExperts` (TMA weight producer, tcgen05 block-scaled MMAs with
the weights on the MMA's M side, a Lamport mailbox for split partials):

* inputs are the FusedMoE layer's own tensors: the E4M3 weights through tensor maps
  and their power-of-two 128 x 128 block scales as E8M0 pages (`lowrow_moe_runtime`),
  the post-attention norm's FP8 rows and per-128 power-of-two scales, and the router's
  column-major routing tensor (weights, then int32 ids; weight 0 = skip);
* no plan kernel: after the dependency wait, warp 0 of every CTA groups the rows
  into chunks of up to 16 rows of one expert (ballots and shuffles, no CTA barrier);
* a unit is (chunk, 128 intermediate columns j). Its 16 FC1 stages give gate/up
  [128 j, tokens]; the epilogue writes h = SiLU(gate) * up as the MXFP8 image of
  those 128 K columns into the CTA's shared memory; its 8 FC2 stages (two 128-row
  boxes each) multiply W2[all 2048 output rows, those 128 j] into 16 accumulators;
* the 16 partial outputs of a chunk (one per j slice) are reduced through
  K3's `common.mailbox`: the unit of slice s owns output strip s, stores its other
  15 strips into sentinel-armed slots of their owners with plain stores, polls the
  15 slots of its own strip, sums, writes BF16 times the routing weight and re-arms.
  No atomics, no fences, and the output is deterministic.

The unit of slice s waits for its 15 peers, so every CTA of the grid must be resident
(one CTA per SM; `check_residency`). The mailbox must hold the sentinel between
calls (the kernel leaves it so)."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common import mailbox
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    acquire_tensormap,
    alloc,
    bf16x2,
    bits_float,
    copy_evict,
    copy_g2s,
    fence_tmem,
    float_bits,
    launch,
    load_tma3,
    load_tmem,
    mx_exponent,
    mx_rescale,
    pack_fp8,
    release_tmem,
    shared_address,
    smem_desc,
    store_shared_words,
    store_words,
    thread,
    view,
    wait,
    wait_tmem,
    warp_max_abs,
)

from .primitives import bytes_of, mx_instruction, silu_mul, stage_mma, wait_copies

EXPERTS = 16
HIDDEN = 2048  # also the intermediate size
STRIPS = HIDDEN // 128  # 128-row weight strips (FC2 outputs, each FC1 half)
KCHUNKS = HIDDEN // 128  # K128 stages of a strip
NT = 16  # tokens per chunk (the MMA's N)
MAX_ROWS = 32  # one ballot group in the plan
MAX_CHUNKS = EXPERTS + MAX_ROWS // NT
GATHER = 192  # FC1 activation lanes (warps 2..7)
TEAMS = 4  # epilogue teams of four warps
assert (2 + GATHER // 32) % 4 == 0  # a team's warps read TMEM lanes 32 * (warp % 4)
STAGES = 5
FC2_STAGES = KCHUNKS // 2  # an FC2 stage loads two 128-row boxes
FC1, FC2, END = 0, 1, 2
PEERS = STRIPS - 1
# Mailbox: per chunk four fragments (4 tokens each) of [owner strip, peer, 128 rows]
# x 16 B FP32, where peer p of owner s is the slice p + (p >= s).
FRAG_BYTES = STRIPS * PEERS * 128 * 16
MAILBOX_BYTES = MAX_CHUNKS * (NT // 4) * FRAG_BYTES
# E8M0 scale pages of the weights: [expert, 128-row strip, K128 chunk] x 512 B.
W13_PAGE_BYTES = EXPERTS * 2 * STRIPS * KCHUNKS * 512
W2_PAGE_BYTES = EXPERTS * STRIPS * KCHUNKS * 512


def scale_offset(n, block):
    """Byte of K32 `block` (0..3) of row or token `n` in the 512 B scale pages the
    block-scaled MMA reads (pages of 128 rows)."""
    return n // 128 * 512 + n % 32 * 16 + n // 32 % 4 * 4 + block


def swizzled(n, piece):
    """Byte offset of 16-byte `piece` (0..7) of row `n` in a K-major 128B-swizzled
    K128 image."""
    return n * 128 + ((piece ^ n & 7) << 4)


def published_bits(value: Float32):
    """`value`'s bits for the mailbox: -0.0 is K3's sentinel, so it goes as +0.0."""
    bits = Uint32(float_bits(value))
    return bits ^ (Uint32(bits == Uint32(mailbox.SENTINEL)) << 31)


class LowRowExpertsKernel:
    """(x, x_scales, routing, maps, w13_pages, w2_pages, mailbox, output, rows):
    `x` E4M3 [rows, 2048], `x_scales` FP32 [rows, 16] (powers of two),
    `routing` FP32 [2, rows] (weights, then int32 ids), `maps` the W13 and W2
    tensor maps, `output` BF16 [rows, 2048]; `rows` <= MAX_ROWS."""

    threads = 64 + GATHER + 128 * TEAMS

    def __init__(self, grid):
        self.grid = grid
        self.fc2_column = 2 * NT
        self.sfa_column = self.fc2_column + STRIPS * NT
        self.sfb_column = self.sfa_column + 8
        self.act_bytes, self.sfb_bytes = NT * 128, 512
        self.off_act = STAGES * 32768
        self.off_sfa = self.off_act + STAGES * self.act_bytes
        self.off_sfb = self.off_sfa + STAGES * 1024
        self.off_misc = self.off_sfb + STAGES * self.sfb_bytes
        self.bar_full, self.bar_empty, self.bar_ready = 0, 8 * STAGES, 16 * STAGES
        self.bar_accfull = 24 * STAGES
        self.bar_accempty = self.bar_accfull + 8
        self.off_meta = self.off_misc + 24 * STAGES + 16
        self.off_accmeta = self.off_meta + 16 * STAGES
        self.off_tmem = self.off_accmeta + 32
        # The unit's hidden image [16 tokens, 128 B] and its scale page, then the plan.
        self.off_h = (self.off_tmem + 16 + 1023) // 1024 * 1024
        self.off_hsf = self.off_h + NT * 128
        self.off_chunks = self.off_hsf + 1024
        self.off_rows = self.off_chunks + 8 * MAX_CHUNKS + 16
        self.smem_bytes = (self.off_rows + 8 * MAX_CHUNKS * NT + 1023) // 1024 * 1024
        assert self.smem_bytes <= 227 * 1024

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.grid, self.threads, cluster=1)

    def barriers(self, sm):
        counts = (STAGES, STAGES, STAGES, 1, 1)
        offsets = (
            self.bar_full,
            self.bar_empty,
            self.bar_ready,
            self.bar_accfull,
            self.bar_accempty,
        )
        return tuple(
            view(sm.iterator, self.off_misc + o, Uint64, n)
            for o, n in zip(offsets, counts)
        )

    @cute.jit
    def initialize(self, sm, maps):
        tid = thread()[0]
        full, empty, ready, accfull, accempty = self.barriers(sm)
        tmem_base = view(sm.iterator, self.off_tmem, Uint32, 1)
        if tid == 0:
            for i in cutlass.range_constexpr(STAGES):
                # A stage's bytes: the producer and the gather warps.
                cute.arch.mbarrier_init(full.iterator + i, 1 + GATHER // 32)
                cute.arch.mbarrier_init(empty.iterator + i, 1)
                cute.arch.mbarrier_init(ready.iterator + i, 1)
            cute.arch.mbarrier_init(accfull.iterator, 1)
            cute.arch.mbarrier_init(accempty.iterator, 4 * TEAMS)
            cute.arch.mbarrier_init_fence()
            acquire_tensormap(maps.iterator)
            acquire_tensormap(maps.iterator + 128)
        if tid // 32 == 1:
            cute.arch.alloc_tmem(512, tmem_base.iterator)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()
        return tmem_base

    @cute.jit
    def plan(self, sm, weights, ids, rows_in):
        """Warp 0 alone, no CTA barrier. Chunk c holds up to 16 rows of one expert in
        row order, chunks in expert order; rows with routing weight 0 are unrouted.
        Lane l holds row l; lane e < 16 counts expert e from the ballots, the chunk
        bases are a ballot prefix sum, and a row's place is its expert's base and its
        rank. Returns the number of chunks."""
        lane = thread()[2]
        chunk_expert = view(sm.iterator, self.off_chunks, Int32, MAX_CHUNKS)
        chunk_count = view(
            sm.iterator, self.off_chunks + 4 * MAX_CHUNKS, Int32, MAX_CHUNKS
        )
        rows = view(sm.iterator, self.off_rows, Int32, 2 * MAX_CHUNKS * NT)
        token = min(lane, rows_in - 1)
        gate = weights[token]
        expert = ids[token]
        if (lane >= rows_in) | (gate == Float32(0)):
            expert = Int32(-1)
        below = (Uint32(1) << Uint32(lane)) - Uint32(1)
        count, rank = Int32(0), Int32(0)
        for k in cutlass.range_constexpr(EXPERTS):
            votes = Uint32(cute.arch.vote_ballot_sync(expert == k))
            count += Int32(cute.arch.popc(votes)) * Int32(lane == k)
            rank += Int32(cute.arch.popc(votes & below)) * Int32(expert == k)
        units = (count + (NT - 1)) // NT
        base, chunks = Int32(0), Int32(0)
        for bit in cutlass.range_constexpr(2):  # units <= MAX_ROWS / NT
            votes = Uint32(cute.arch.vote_ballot_sync(((units >> bit) & 1) != 0))
            base += Int32(cute.arch.popc(votes & below)) << bit
            chunks += Int32(cute.arch.popc(votes)) << bit
        for i in cutlass.range_constexpr(MAX_ROWS // NT):
            if i < units:
                chunk_expert[base + i] = lane
                chunk_count[base + i] = min(count - NT * i, NT)
        first = cute.arch.shuffle_sync(base, expert & 15)
        if expert >= 0:
            place = first * NT + rank
            rows[2 * place] = lane
            rows[2 * place + 1] = float_bits(gate)
        cute.arch.sync_warp()
        return chunks

    @cute.jit
    def produce(self, sm, maps, w13_pages, w2_pages, chunks):
        """Producer lane: this CTA's units (c, c + grid, ...), 24 stages each: FC1 K128
        chunk 0..15 of the unit's 128 intermediate rows (gate box, up box), then FC2
        output strips 2i, 2i + 1 at the unit's K128 chunk (two boxes)."""
        full, empty, ready, _, _ = self.barriers(sm)
        meta = view(sm.iterator, self.off_meta, Int32, 4 * STAGES)
        chunk_expert = view(sm.iterator, self.off_chunks, Int32, MAX_CHUNKS)
        chunk_count = view(
            sm.iterator, self.off_chunks + 4 * MAX_CHUNKS, Int32, MAX_CHUNKS
        )
        slot, phase, issued = Int32(0), Int32(0), Int32(0)
        job = thread()[3]
        while job < chunks * STRIPS:
            chunk, strip = job // STRIPS, job % STRIPS
            expert, count = chunk_expert[chunk], chunk_count[chunk]
            for st in cutlass.range(KCHUNKS + FC2_STAGES, unroll=1):
                if issued >= STAGES:
                    wait(empty.iterator + slot, phase ^ 1, scope="cta")
                kind = Int32(st >= KCHUNKS)
                index = st - kind * KCHUNKS
                meta[4 * slot], meta[4 * slot + 1] = kind, chunk
                meta[4 * slot + 2], meta[4 * slot + 3] = strip | index << 8, count
                cute.arch.mbarrier_arrive(ready.iterator + slot)
                bar = full.iterator + slot
                box = sm.iterator + slot * 32768
                sfa = sm.iterator + self.off_sfa + slot * 1024
                cute.arch.mbarrier_arrive_and_expect_tx(bar, 2 * 16384 + 1024)
                if kind == FC1:
                    row = expert * (2 * HIDDEN) + strip * 128
                    page = (Int64(expert) * 2 * STRIPS + strip) * KCHUNKS + index
                    load_tma3(box, maps.iterator, bar, row, index)
                    load_tma3(box + 16384, maps.iterator, bar, row + HIDDEN, index)
                    scales = w13_pages.iterator + page * 512
                    copy_evict(sfa, scales, 512, bar)
                    copy_evict(sfa + 512, scales + STRIPS * KCHUNKS * 512, 512, bar)
                else:
                    row = expert * HIDDEN + index * 256
                    page = (Int64(expert) * STRIPS + index * 2) * KCHUNKS + strip
                    load_tma3(box, maps.iterator + 128, bar, row, strip)
                    load_tma3(box + 16384, maps.iterator + 128, bar, row + 128, strip)
                    copy_evict(sfa, w2_pages.iterator + page * 512, 512, bar)
                    copy_evict(
                        sfa + 512, w2_pages.iterator + (page + KCHUNKS) * 512, 512, bar
                    )
                slot, issued = slot + 1, issued + 1
                if slot == STAGES:
                    slot, phase = Int32(0), phase ^ 1
            job += self.grid
        if issued >= STAGES:
            wait(empty.iterator + slot, phase ^ 1, scope="cta")
        meta[4 * slot] = Int32(END)
        cute.arch.mbarrier_arrive(ready.iterator + slot)
        cute.arch.mbarrier_arrive(full.iterator + slot, arrive_count=1 + GATHER // 32)

    @cute.jit
    def gather(self, sm, x, x_scales):
        """Gather lanes, FC1 stages: the K128 slice of the chunk's E4M3 rows as 16-byte
        `cp.async` pieces into the slot's swizzled image (lanes 0..127), and each
        row's power-of-two scale as the E8M0 byte of its four K32 blocks (lanes
        128..143). Rows past the chunk's count repeat its first row."""
        g, lane = thread()[0] - 64, thread()[2]
        full, _, ready, _, _ = self.barriers(sm)
        meta = view(sm.iterator, self.off_meta, Int32, 4 * STAGES)
        rows = view(sm.iterator, self.off_rows, Int32, 2 * MAX_CHUNKS * NT)
        data = x.iterator.toint()
        slot, phase, ended = Int32(0), Int32(0), False
        while not ended:
            wait(ready.iterator + slot, phase, scope="cta")
            kind, chunk, count = meta[4 * slot], meta[4 * slot + 1], meta[4 * slot + 3]
            kc = meta[4 * slot + 2] >> 8
            if kind == END:
                ended = True
            else:
                if kind == FC1:
                    if g < 8 * NT:
                        n, piece = g >> 3, g & 7
                        row = rows[2 * (chunk * NT + n * Int32(n < count))]
                        image = sm.iterator + self.off_act + slot * self.act_bytes
                        source = data + Int64(row) * HIDDEN + kc * 128 + piece * 16
                        copy_g2s(image + swizzled(n, piece), source)
                        wait_copies()
                    elif g < 9 * NT:
                        n = g - 8 * NT
                        row = rows[2 * (chunk * NT + n * Int32(n < count))]
                        bits = Uint32(float_bits(x_scales[row * KCHUNKS + kc]))
                        page = sm.iterator + self.off_sfb + slot * self.sfb_bytes
                        exponents = ((bits >> 23) & Uint32(255)) * Uint32(0x01010101)
                        store_shared_words(page + scale_offset(n, 0), (exponents,))
                    cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(full.iterator + slot)
                slot += 1
                if slot == STAGES:
                    slot, phase = Int32(0), phase ^ 1

    @cute.jit
    def consume(self, sm, tmem):
        """MMA warp. FC1 stage: gate into columns 0.., up into 16.. (accumulating over
        K). FC2 stage: output strips 2i, 2i + 1 into their own 16 columns each from
        the unit's hidden image."""
        lane = thread()[2]
        full, empty, _, accfull, accempty = self.barriers(sm)
        meta = view(sm.iterator, self.off_meta, Int32, 4 * STAGES)
        accmeta = view(sm.iterator, self.off_accmeta, Int32, 8)
        a0 = smem_desc(sm.iterator, True)
        b0 = smem_desc(sm.iterator + self.off_act, True)
        sfa0 = smem_desc(sm.iterator + self.off_sfa, False)
        sfb0 = smem_desc(sm.iterator + self.off_sfb, False)
        hidden = smem_desc(sm.iterator + self.off_h, True)
        hsf = smem_desc(sm.iterator + self.off_hsf, False)
        sfa, sfb = tmem + self.sfa_column, tmem + self.sfb_column
        instruction = mx_instruction(NT)
        done = shared_address(accfull.iterator)
        slot, phase, uses, ended = Int32(0), Int32(0), Int32(0), False
        while not ended:
            wait_tmem(full.iterator + slot, phase, scope="cta")
            cute.arch.fence_proxy("async.shared", space="cta")
            kind, chunk, count = meta[4 * slot], meta[4 * slot + 1], meta[4 * slot + 3]
            strip, index = meta[4 * slot + 2] & 255, meta[4 * slot + 2] >> 8
            if ((index == 0) | (kind == END)) & (uses >= 1):
                wait_tmem(accempty.iterator, uses - 1 & 1, scope="cta")
            if ((index == 0) | (kind == END)) & (lane == 0):
                accmeta[0], accmeta[1], accmeta[2], accmeta[3] = (
                    kind,
                    chunk,
                    strip,
                    count,
                )
            if kind == END:
                if lane == 0:
                    cute.arch.mbarrier_arrive(accfull.iterator)
                ended = True
            else:
                last = Uint32(index == KCHUNKS - 1)
                if kind == FC2:
                    last = Uint32(index == FC2_STAGES - 1)
                weights, wsf = a0 + slot * 2048, sfa0 + slot * 64
                released = shared_address(empty.iterator + slot)
                if kind == FC1:
                    accumulate = Uint32(index != 0) << 1
                    acts = b0 + slot * (self.act_bytes // 16)
                    xsf = sfb0 + slot * (self.sfb_bytes // 16)
                    stage_mma(
                        tmem, weights, acts, instruction, sfa, wsf, sfb, xsf,
                        accumulate | 1, released, done,
                    )  # fmt: skip
                    stage_mma(
                        tmem + NT, weights + 1024, acts, instruction, sfa + 4, wsf + 32,
                        sfb, xsf, accumulate | 4 | last << 3, released, done,
                    )  # fmt: skip
                else:
                    column = tmem + self.fc2_column + index * (2 * NT)
                    stage_mma(
                        column, weights, hidden, instruction, sfa, wsf, sfb, hsf,
                        Uint32(1), released, done,
                    )  # fmt: skip
                    stage_mma(
                        column + NT, weights + 1024, hidden, instruction, sfa + 4,
                        wsf + 32, sfb, hsf, Uint32(4) | last << 3, released, done,
                    )  # fmt: skip
                cute.arch.sync_warp()
                uses += Int32(last)
                slot += 1
                if slot == STAGES:
                    slot, phase = Int32(0), phase ^ 1

    @cute.jit
    def epilogue(self, sm, ws, weights, output, tmem, rows_in):
        """Sixteen warps, thread = one of the strip's 128 TMEM lanes. FC1: h into the
        unit's hidden image (a warp's 32 j of a token are one MXFP8 block). FC2: the
        unit's partial outputs of the 15 strips it does not own (team t: strips t,
        t + 4, ...) stored into the mailbox slots of their owners; then team t polls
        the 15 peers of the unit's own strip for tokens 4t..4t+3, sums and writes
        BF16 times the routing weight. Unrouted rows are written as zeros."""
        _, warp, lane, cta = thread()
        first: cutlass.Constexpr = 2 + GATHER // 32
        ew, team = (warp - first) % 4, (warp - first) // 4
        _, _, _, accfull, accempty = self.barriers(sm)
        accmeta = view(sm.iterator, self.off_accmeta, Int32, 8)
        rows = view(sm.iterator, self.off_rows, Int32, 2 * MAX_CHUNKS * NT)
        image = sm.iterator + self.off_h
        page = view(sm.iterator, self.off_hsf, Uint8, 512)
        out_bytes = bytes_of(output)
        column = thread()[0] - 32 * first
        for token in cutlass.range(cta, rows_in, self.grid, unroll=1):
            if weights[token] == Float32(0):
                row = out_bytes + Int64(token) * (2 * HIDDEN)
                store_words(row + column * 8, (Uint32(0), Uint32(0)))
        uses, ended = Int32(0), False
        while not ended:
            wait_tmem(accfull.iterator, uses & 1, scope="cta")
            kind, chunk = accmeta[0], accmeta[1]
            count = accmeta[3]
            if kind == END:
                ended = True
            else:
                address = tmem + (Uint32(32 * ew) << 16)
                if kind == FC1:
                    for group in cutlass.range(team, NT // 8, TEAMS, unroll=1):
                        gate = load_tmem(address + group * 8, 8)
                        up = load_tmem(address + NT + group * 8, 8)
                        for t in cutlass.range_constexpr(8):
                            n = group * 8 + t
                            h = silu_mul(gate[t], up[t])
                            scale = mx_exponent(warp_max_abs(h))
                            code = h * mx_rescale(scale)
                            codes = [
                                cute.arch.shuffle_sync(code, lane + i)
                                for i in (1, 2, 3)
                            ]
                            if lane % 4 == 0:
                                piece = (ew * 2 + (lane >> 4)) ^ (n & 7)
                                where = image + n * 128 + (piece << 4) + (lane & 15)
                                store_shared_words(where, (pack_fp8((code, *codes)),))
                            if lane == 0:
                                page[scale_offset(n, ew)] = Uint8(scale)
                    cute.arch.fence_proxy("async.shared", space="cta")
                else:
                    strip = accmeta[2]
                    row = ew * 32 + lane
                    mail = ws + Int64(chunk) * (4 * FRAG_BYTES)
                    for s in cutlass.range(team, STRIPS, TEAMS, unroll=1):
                        if s != strip:
                            peer = strip - Int32(strip > s)
                            cell = mail + ((s * PEERS + peer) * 128 + row) * 16
                            for group in cutlass.range((count + 7) >> 3, unroll=1):
                                part = load_tmem(
                                    address + self.fc2_column + s * NT + group * 8, 8
                                )
                                slot = cell + Int64(group) * (2 * FRAG_BYTES)
                                store_words(
                                    slot,
                                    tuple(published_bits(part[t]) for t in range(4)),
                                )
                                if group * 8 + 4 < count:
                                    upper = (
                                        published_bits(part[4 + t]) for t in range(4)
                                    )
                                    store_words(slot + FRAG_BYTES, tuple(upper))
                    # The unit's own strip: team t takes tokens 4t..4t+3 (fragment
                    # t), so the four fragments of a full chunk are polled at once.
                    if team * 4 < count:
                        mine = load_tmem(
                            address + self.fc2_column + strip * NT + team * 4, 4
                        )
                        own = (
                            mail
                            + Int64(team) * FRAG_BYTES
                            + (strip * PEERS * 128 + row) * 16
                        )
                        got = mailbox.poll(own, 128 * 16, PEERS)
                        for p in cutlass.range_constexpr(PEERS):
                            mailbox.rearm(own + p * (128 * 16))
                        for i in cutlass.range_constexpr(4):
                            n = team * 4 + i
                            y = mine[i]
                            for p in cutlass.range_constexpr(PEERS):
                                y += bits_float(got[p, i])
                            entry = 2 * (chunk * NT + n * Int32(n < count))
                            y = y * bits_float(rows[entry + 1])
                            pair = cute.arch.shuffle_sync_bfly(y, 1)
                            if (n < count) & (lane % 2 == 0):
                                where = out_bytes + Int64(rows[entry]) * (2 * HIDDEN)
                                store_words(
                                    where + (strip * 128 + row) * 2, (bf16x2(y, pair),)
                                )
                fence_tmem(before=True)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(accempty.iterator)
                uses += 1

    @cute.kernel
    def kernel(self, args):
        x, x_scales, routing, maps, w13_pages, w2_pages, workspace, output, rows_in = (
            args
        )
        weights = routing
        ids = view(bytes_of(routing), 4 * rows_in, Int32, MAX_ROWS)
        _, warp, lane, _ = thread()
        sm = alloc(cutlass.utils.SmemAllocator(), Uint8, self.smem_bytes, 1024)
        tmem_base = self.initialize(sm, maps)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        fence_tmem()
        tmem = tmem_base[0]
        if warp == 0:
            chunks = self.plan(sm, weights, ids, rows_in)
            if lane == 0:
                self.produce(sm, maps, w13_pages, w2_pages, chunks)
        elif warp == 1:
            self.consume(sm, tmem)
        elif warp < 2 + GATHER // 32:
            self.gather(sm, x, x_scales)
        else:
            self.epilogue(sm, workspace.iterator, weights, output, tmem, rows_in)
        release_tmem(tmem, 512, warp, 1)
