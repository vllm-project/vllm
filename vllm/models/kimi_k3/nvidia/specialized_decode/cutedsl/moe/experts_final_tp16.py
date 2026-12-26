# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501, SIM102
"""SPLITFIN: the TP16 B8 finalize as its own small PDL kernel (`ExpertsFinal`).

The MoE tail (FastTail7) has no dependency wait (it polls the latent mailbox), and the
experts release their
dependents early. With the finalize inside the experts kernel, the experts' large CTAs
stay resident until the last
line is published. Here the experts kernel only stages its FC2 rows and exits; this
kernel's CTAs are small (no SMEM,
256 threads), so the tail's clusters can launch as soon as the experts' CTAs exit.

Same arithmetic as the experts kernel's `final_line` (16 staged BF16 words per lane, the
slot-ordered FP32 FMAs with
the routing weights, `pack_pair(..., "latent")`, one 16-byte multicast per 8 columns,
re-arm): bit-identical."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.policy import STEP_CAP
import vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.watchdog as wd
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    asm,
    bf16,
    bits_float,
    fma,
    launch,
    load_words,
    multicast_words,
    pack_pair,
    store_words,
    thread,
    view,
)

shuffle = cute.arch.shuffle_sync

# FIN_WAIT: 1 = griddepcontrol.wait (the experts kernel has completed; the staged rows
# are all there) before polling.
# 0 = no wait: poll the staged rows' sentinel right away (the experts kernel's release
# follows its own dependency
# wait, so the routing weights are already final), with FIN_SLEEP ns between rounds.
FIN_WAIT = False
FIN_SLEEP = 0
# FIN_REL: 1 = release the tail at entry; 0 = after the line is published (the tail then
# launches after this kernel).
FIN_REL = True
FIN_WARPS = 8


@asm(Uint32)
def _poll_word(pointer, keep, old):
    """`old` if `keep` != 0, else a volatile load of the word at `pointer` (predicated,
    no branch)."""
    code = "{ .reg .pred p; setp.ne.u32 p,$2,0; mov.b32 $0,$3; @!p ld.volatile.global.u32 $0,[$1]; }"
    return code, "=r,l,r,r,~{memory}", (pointer, Uint32(keep), Uint32(old))


@asm(Uint32)
def _redux_and(value):
    return "redux.sync.and.b32 $0,$1,0xffffffff;", "=r,r", (Uint32(value),)


@asm(Uint32)
def _smid():
    return "mov.u32 $0,%smid;", "=r", ()


@asm()
def _sleep(ns: int):
    return f"nanosleep.u32 {ns};", "~{memory}", ()


class ExpertsFinal:
    def __init__(
        self,
        tp,
        capacity,
        batch,
        ws_stage,
        warps=FIN_WARPS,
        wait=FIN_WAIT,
        sleep=FIN_SLEEP,
        release=FIN_REL,
    ):
        self.tp, self.capacity, self.batch, self.ws_stage = (
            tp,
            capacity,
            batch,
            ws_stage,
        )
        self.warps, self.wait, self.sleep, self.release = warps, wait, sleep, release
        self.lines = batch * 56
        self.grid = (self.lines + warps - 1) // warps

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.grid, 32 * self.warps)

    @cute.kernel
    def kernel(self, args):
        workspace, weights, mc, parity, rank = args
        _, warp, lane, cta = thread()
        if cutlass.const_expr(self.release):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.wait):
            cute.arch.griddepcontrol_wait()
        line = cta * self.warps + warp
        if line < self.lines:
            token, column = line // 56, line % 56 * 64
            base = (
                workspace.iterator
                + self.ws_stage
                + (Int64(token) * 16 * 1792 + column // 2) * 4
            )
            source = base + lane * 4
            gain_words = view(weights.iterator, 0, Uint32, self.capacity * 8)
            g_lo = load_words(gain_words.iterator + token * 8, count=4, mutable=True)
            g_hi = load_words(
                gain_words.iterator + token * 8 + 4, count=4, mutable=True
            )
            gains = cute.make_rmem_tensor(16, Float32)
            for slot in cutlass.range_constexpr(16):
                g_word = (g_lo if slot < 8 else g_hi)[slot // 2 % 4]
                gains[slot] = bits_float(
                    g_word << 16 if slot % 2 == 0 else g_word & Uint32(4294901760)
                )
            words = cute.make_rmem_tensor(16, Uint32)
            words.fill(Uint32(0))
            done = Uint32(0)
            wd_t14 = wd.start()
            while done != Uint32(65535):
                for slot in cutlass.range_constexpr(16):
                    words[slot] = _poll_word(
                        source + slot * 7168, (done >> slot) & Uint32(1), words[slot]
                    )
                mask = Uint32(0)
                for slot in cutlass.range_constexpr(16):
                    mask |= Uint32(words[slot] != Uint32(4294967295)) << slot
                done = _redux_and(mask)
                if cutlass.const_expr(self.sleep > 0):
                    if done != Uint32(65535):
                        _sleep(self.sleep)
                wd.check(wd_t14, "moe.experts_final.finalize_a", want=done, seen=words[0], address=wd.addr(source))
            wd.passed("moe.experts_final.finalize_a")
            low, high = Float32(0), Float32(0)
            for slot in cutlass.range_constexpr(16):
                low = fma(bf16(words[slot]), gains[slot], low)
                high = fma(bf16(words[slot], True), gains[slot], high)
            word = pack_pair(low, high, policy="latent")
            packed = [shuffle(word, 4 * (lane & 7) + i) for i in range(4)]
            if lane < 8:
                offset = (parity * self.tp + rank) * STEP_CAP + token
                offset = offset * 3584 + column + 8 * lane
                multicast_words(mc + Int64(offset) * 2, packed)
            for i in cutlass.range_constexpr(4):
                # slot rows 7168 B apart
                rearm = base + (4 * i + (lane >> 3)) * 7168 + (lane & 7) * 16
                store_words(rearm, (Uint32(4294967295),) * 4)
        if cutlass.const_expr(not self.release):
            cute.arch.griddepcontrol_launch_dependents()


@asm()
def _prefetch_line(address):
    return "prefetch.global.L2 [$0];", "l", (Int64(address),)


@asm(Uint32)
def _claim_if(pointer, lane):
    code = "{ .reg .pred p; setp.eq.u32 p,$2,0; @p atom.relaxed.gpu.global.add.u32 $0,[$1],1; }"
    return code, "=r,l,r,~{memory}", (pointer, Uint32(lane))


@asm()
def _fence_gpu():
    return "fence.acq_rel.gpu;", "~{memory}", ()


class ExpertsEnd:
    """ENDK: the experts' end as a small PDL kernel launched right after the experts
    kernel, so the experts' large
    CTAs exit right after their epilogue and the MoE tail's clusters can launch early.
    Its CTAs have no SMEM and few
    threads.

    Each CTA releases its dependents (the tail) at entry, then sleeps until the experts'
    claim list is exhausted (a
    workspace flag the experts' first past-the-list claimer sets), then: warp 0 issues
    ahead share `cta` (the experts
    producers' end-of-stream LSU line prefetches, the same 16 KB chunks round-robin over
    `shares` CTAs; CTAs >=
    `shares - lateskip` skip theirs, as with AHEAD_LATESKIP); warps 1.. finalize lines
    (`ExpertsFinal`'s arithmetic:
    bit-identical). The grid's last CTA to finish re-arms the flag and its counter
    (-1)."""

    def __init__(
        self,
        tp,
        capacity,
        batch,
        ws_stage,
        ws_end,
        ws_stay,
        shares=136,
        lateskip=32,
        fwarps=4,
        sleep=0,
        split=False,
        grid=0,
    ):
        self.tp, self.capacity, self.batch, self.ws_stage, self.ws_end = (
            tp,
            capacity,
            batch,
            ws_stage,
            ws_end,
        )
        self.shares, self.lateskip, self.fwarps, self.sleep = (
            shares,
            lateskip,
            fwarps,
            sleep,
        )
        self.ws_stay, self.split = ws_stay, split
        self.lines = batch * 56
        self.grid = (
            grid if grid > 0 else max(shares, (self.lines + fwarps - 1) // fwarps)
        )

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.grid, 32 * (1 + self.fwarps))

    @cute.jit
    def prefetch_share(self, table, cta, lane):
        grid = Int64(self.shares)
        phase, row = Int64(0), Int32(0)
        while row < table.shape[0]:
            base, nbytes = table[row, 0], table[row, 1]
            if (base != 0) & (nbytes > 0):
                chunks = (nbytes + 16383) // 16384
                index = Int64(cta) - phase % grid
                if index < 0:
                    index += grid
                while index < chunks:
                    start = base + index * 16384
                    end = start + 16384
                    if end > base + nbytes:
                        end = base + nbytes
                    address = (start & Int64(-128)) + Int64(lane) * 128
                    while address < end:
                        _prefetch_line(address)
                        address += 32 * 128
                    index += grid
                phase += chunks
            row += 1

    @cute.jit
    def final_line(self, workspace, weights, line, mc, parity, rank):
        lane = thread()[2]
        token, column = line // 56, line % 56 * 64
        base = (
            workspace.iterator
            + self.ws_stage
            + (Int64(token) * 16 * 1792 + column // 2) * 4
        )
        source = base + lane * 4
        gain_words = view(weights.iterator, 0, Uint32, self.capacity * 8)
        g_lo = load_words(gain_words.iterator + token * 8, count=4, mutable=True)
        g_hi = load_words(gain_words.iterator + token * 8 + 4, count=4, mutable=True)
        gains = cute.make_rmem_tensor(16, Float32)
        for slot in cutlass.range_constexpr(16):
            g_word = (g_lo if slot < 8 else g_hi)[slot // 2 % 4]
            gains[slot] = bits_float(
                g_word << 16 if slot % 2 == 0 else g_word & Uint32(4294901760)
            )
        words = cute.make_rmem_tensor(16, Uint32)
        words.fill(Uint32(0))
        done = Uint32(0)
        wd_t15 = wd.start()
        while done != Uint32(65535):
            for slot in cutlass.range_constexpr(16):
                words[slot] = _poll_word(
                    source + slot * 7168, (done >> slot) & Uint32(1), words[slot]
                )
            mask = Uint32(0)
            for slot in cutlass.range_constexpr(16):
                mask |= Uint32(words[slot] != Uint32(4294967295)) << slot
            done = _redux_and(mask)
            if cutlass.const_expr(self.sleep > 0):
                if done != Uint32(65535):
                    _sleep(self.sleep)
            wd.check(wd_t15, "moe.experts_final.finalize_b", want=done, seen=words[0], address=wd.addr(source))
        wd.passed("moe.experts_final.finalize_b")
        low, high = Float32(0), Float32(0)
        for slot in cutlass.range_constexpr(16):
            low = fma(bf16(words[slot]), gains[slot], low)
            high = fma(bf16(words[slot], True), gains[slot], high)
        word = pack_pair(low, high, policy="latent")
        packed = [shuffle(word, 4 * (lane & 7) + i) for i in range(4)]
        if lane < 8:
            offset = (parity * self.tp + rank) * STEP_CAP + token
            offset = offset * 3584 + column + 8 * lane
            multicast_words(mc + Int64(offset) * 2, packed)
        for i in cutlass.range_constexpr(4):
            # slot rows 7168 B apart
            rearm = base + (4 * i + (lane >> 3)) * 7168 + (lane & 7) * 16
            store_words(rearm, (Uint32(4294967295),) * 4)

    @cute.kernel
    def kernel(self, args):
        workspace, weights, mc, parity, rank, table = args
        tid, warp, lane, cta = thread()
        cute.arch.griddepcontrol_launch_dependents()
        smid = Int32(_smid())
        stay = view(workspace.iterator, self.ws_stay, Int32, 256)[smid]
        # [go flag, done count, share count, line count], -1 between calls
        flag = workspace.iterator + self.ws_end
        seen = Uint32(load_words(flag, count=1, volatile=True, word_type="u32")[0])
        wd_t16 = wd.start()
        while seen != Uint32(1):  # the experts' list is exhausted
            _sleep(500)
            seen = Uint32(load_words(flag, count=1, volatile=True, word_type="u32")[0])
            wd.check(wd_t16, "moe.experts_final.end_flag", seen=seen, address=wd.addr(flag))
        wd.passed("moe.experts_final.end_flag")
        lines = Int32(self.lines)
        if cutlass.const_expr(self.split):
            # SPLIT: CTAs on stay SMs (outside the MoE tail's cluster slots) issue the
            # ahead shares (warp 0,
            # claimed), so the prefetches never share an SM with a finalize poll or the
            # tail; CTAs elsewhere
            # claim finalize lines (every warp); a stay CTA's warp 0 takes lines left
            # over.
            if stay != 0:
                if warp == 0:
                    share = Int32(shuffle(_claim_if(flag + 8, Uint32(lane)), 0)) + 1
                    while share < self.shares - self.lateskip:
                        self.prefetch_share(table, share, lane)
                        share = Int32(shuffle(_claim_if(flag + 8, Uint32(lane)), 0)) + 1
            if (stay == 0) | (warp == 0):
                line = Int32(shuffle(_claim_if(flag + 12, Uint32(lane)), 0)) + 1
                while line < lines:
                    self.final_line(workspace, weights, line, mc, parity, rank)
                    line = Int32(shuffle(_claim_if(flag + 12, Uint32(lane)), 0)) + 1
        else:
            if warp == 0:
                if cta < self.shares - self.lateskip:
                    self.prefetch_share(table, cta, lane)
            else:
                line = cta * self.fwarps + warp - 1
                if line < lines:
                    self.final_line(workspace, weights, line, mc, parity, rank)
        cute.arch.sync_threads()
        if tid == 0:
            _fence_gpu()
            # the counter is -1 between calls
            n = Int32(_claim_if(flag + 4, Uint32(0))) + 1
            if n == self.grid - 1:
                store_words(flag, (Uint32(4294967295),) * 4, scope="gpu")
