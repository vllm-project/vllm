# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode top-k of the sparse indexer's FP32 logits rows.

One cluster of `splits` CTAs per row. Each CTA bulk-copies its contiguous
slice of the row into shared memory as order-preserving uint32 keys; then
three radix rounds (11, 11 and 10 bits) find the k-th largest key: every CTA
counts its keys of the current prefix per digit, adds its non-zero bins into
the leader CTA's totals over distributed shared memory, and the leader picks
the digit and sends it to every CTA. Two cluster barriers per round, and no
CTA refines ties alone. Keys equal to the k-th are taken by lowest position.

Each row's positions are written in ascending order (deterministic), -1 past
the row's selected count, as the stock top-k kernels write them.
"""

from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64, Uint32

from vllm.models.glm_loop.nvidia.ops.cutedsl.host import stream
from vllm.models.glm_loop.nvidia.ops.cutedsl.primitives import (
    alloc,
    asm,
    copy_g2s,
    shared_address,
)
from vllm.utils.mem_utils import get_max_shared_memory_bytes

THREADS = 512
WARPS = THREADS // 32
BINS = 4 * THREADS  # the leader scans 4 bins per thread
ROUNDS = ((21, 11), (10, 11), (0, 10))  # (shift, width) of each digit


def _shared_memory_bytes(cap: int) -> int:
    return cap * 4 + 2 * BINS * 4 + 1024


@asm()
def _peer_add(address, peer, value):
    code = "{ .reg .b32 a; mapa.shared::cluster.u32 a,$0,$1; "
    code += "red.shared::cluster.add.u32 [a],$2; }"
    return code, "r,r,r,~{memory}", (address, Int32(peer), Uint32(value))


@asm()
def _peer_store(address, peer, value):
    code = "{ .reg .b32 a; mapa.shared::cluster.u32 a,$0,$1; "
    code += "st.shared::cluster.u32 [a],$2; }"
    return code, "r,r,r,~{memory}", (address, Int32(peer), Uint32(value))


@asm()
def _shared_inc(address):
    return "red.shared.add.u32 [$0],1;", "r,~{memory}", (address,)


@asm(Uint32, pure=True)
def _order_key(bits):
    """FP32 bits as a key whose unsigned order is the float order."""
    code = "{ .reg .pred p; .reg .b32 m; setp.lt.s32 p,$1,0; "
    code += "selp.b32 m,0xffffffff,0x80000000,p; xor.b32 $0,$1,m; }"
    return code, "=r,r", (Uint32(bits),)


@asm(Int32)
def _load_i32(address):
    return "ld.global.b32 $0,[$1];", "=r,l", (address,)


@asm()
def _store_i32(address, value):
    return "st.global.b32 [$0],$1;", "l,r,~{memory}", (address, Int32(value))


class _Kernel:
    def __init__(self, splits: int, cap: int, row_stride: int, out_stride: int, k: int):
        self.splits = splits
        self.cap = cap  # keys per CTA, a multiple of 4
        self.row_stride, self.out_stride = row_stride, out_stride
        self.k = k
        self.smem = _shared_memory_bytes(cap)

    @cute.jit
    def __call__(
        self, logits: Int64, row_ends: Int64, out: Int64, rows: Int32, st
    ):  # fmt: skip
        self.kernel(logits, row_ends, out).launch(
            grid=(self.splits, rows, 1),
            block=(THREADS, 1, 1),
            cluster=(self.splits, 1, 1),
            smem=self.smem,
            stream=st,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, logits: Int64, row_ends: Int64, out: Int64):
        splits, k = self.splits, self.k
        tid, _, _ = cute.arch.thread_idx()
        warp, lane = tid // 32, tid % 32
        rank, row, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        keys = alloc(smem, Uint32, self.cap, 128)
        hist = alloc(smem, Uint32, BINS, 128)
        totals = alloc(smem, Uint32, BINS, 128)  # the leader's cluster counts
        counts = alloc(smem, Uint32, 2 * splits, 16)  # every CTA's (gt, eq)
        result = alloc(smem, Uint32, 4, 16)  # digit, keys above it, its count
        scratch = alloc(smem, Uint32, 2 * WARPS, 16)
        landed = alloc(smem, cutlass.Int64, 1, 8)
        hist_at = shared_address(hist.iterator)
        totals_at = shared_address(totals.iterator)
        counts_at = shared_address(counts.iterator)
        result_at = shared_address(result.iterator)
        if tid == 0:
            cute.arch.mbarrier_init(landed.iterator, 1)
            cute.arch.mbarrier_init_fence()
        for b in cutlass.range(tid, BINS, THREADS, unroll=1):
            hist[b] = Uint32(0)
            totals[b] = Uint32(0)
        # Peers add into the leader's totals only after it zeroed them.
        cute.arch.cluster_arrive()

        cute.arch.griddepcontrol_wait()
        length = cutlass.max(_load_i32(row_ends + row * 4), Int32(0))
        units = (length + 3) // 4  # 16-byte copy units
        first = units * rank // splits
        count = units * (rank + 1) // splits - first
        start = first * 4
        n = cutlass.max(cutlass.min(count * 4, length - start), Int32(0))
        if tid == 0:
            if count > 0:
                cute.arch.mbarrier_arrive_and_expect_tx(landed.iterator, count * 16)
                copy_g2s(
                    shared_address(keys.iterator),
                    logits + (Int64(row) * self.row_stride + start) * 4,
                    count * 16,
                    shared_address(landed.iterator),
                )
            else:
                cute.arch.mbarrier_arrive(landed.iterator)
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.mbarrier_wait(landed.iterator, 0)
        cute.arch.cluster_wait()
        for i in cutlass.range(tid, n, THREADS, unroll=1):
            keys[i] = _order_key(keys[i])
        cute.arch.sync_threads()

        # With `full`, every key >= lo is taken; otherwise the keys > lo and
        # `need` of the keys == lo, by position.
        full = Int32(0)
        lo = Uint32(0)
        need = Int32(k)
        above = Int32(0)
        prefix = Uint32(0)
        if length <= k:
            full = Int32(1)
            need = Int32(0)
        for r in cutlass.range_constexpr(len(ROUNDS)):
            shift, width = ROUNDS[r]
            if full == 0:
                for i in cutlass.range(tid, n, THREADS, unroll=1):
                    key = keys[i]
                    if cutlass.const_expr(r == 0):
                        _shared_inc(hist_at + (key >> shift) * 4)
                    else:
                        if (key >> (shift + width)) == prefix:
                            _shared_inc(hist_at + ((key >> shift) & (BINS - 1)) * 4)
                cute.arch.sync_threads()
                for b in cutlass.range(tid, BINS, THREADS, unroll=1):
                    value = hist[b]
                    if value != Uint32(0):
                        _peer_add(totals_at + b * 4, 0, value)
                        hist[b] = Uint32(0)
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                if rank == 0:
                    # Thread t's bins 4 t..4 t + 3 and the count of every bin
                    # above them; the bin where `need` is reached is the digit.
                    c = [Int32(totals[4 * tid + e]) for e in range(4)]
                    for e in cutlass.range_constexpr(4):
                        totals[4 * tid + e] = Uint32(0)
                    local = c[0] + c[1] + c[2] + c[3]
                    suffix = local
                    for d in cutlass.range_constexpr(5):
                        other = cute.arch.shuffle_sync_down(suffix, 1 << d)
                        if lane + (1 << d) < 32:
                            suffix += other
                    if lane == 0:
                        scratch[warp] = Uint32(suffix)
                    cute.arch.sync_threads()
                    for w in cutlass.range_constexpr(WARPS):
                        if w > warp:
                            suffix += Int32(scratch[w])
                    higher = suffix - local
                    for e in cutlass.range_constexpr(3, -1, -1):
                        if higher < need and higher + c[e] >= need:
                            for p in cutlass.range_constexpr(splits):
                                _peer_store(result_at, p, 4 * tid + e)
                                _peer_store(result_at + 4, p, higher)
                                _peer_store(result_at + 8, p, c[e])
                        higher += c[e]
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                above += Int32(result[1])
                need = Int32(k) - above
                prefix = (prefix << width) | result[0]
                if Int32(result[2]) == need:
                    full = Int32(1)
                    lo = prefix << shift
                    need = Int32(0)
        if full == 0:  # all rounds ran: prefix is the k-th key
            lo = prefix

        # Thread t takes keys [t c, (t + 1) c), so positions stay ordered.
        chunk = (n + THREADS - 1) // THREADS
        begin = tid * chunk
        end = cutlass.min(begin + chunk, n)
        gt = Int32(0)
        eq = Int32(0)
        for i in cutlass.range(begin, end, unroll=1):
            key = keys[i]
            if key > lo or (full != 0 and key == lo):
                gt += 1
            elif full == 0 and key == lo:
                eq += 1
        gt_before, eq_before = gt, eq
        for d in cutlass.range_constexpr(5):
            g = cute.arch.shuffle_sync_up(gt_before, 1 << d)
            e = cute.arch.shuffle_sync_up(eq_before, 1 << d)
            if lane >= (1 << d):
                gt_before += g
                eq_before += e
        cute.arch.sync_threads()
        if lane == 31:
            scratch[warp] = Uint32(gt_before)
            scratch[WARPS + warp] = Uint32(eq_before)
        cute.arch.sync_threads()
        gt_before -= gt
        eq_before -= eq
        cta_gt = Int32(0)
        cta_eq = Int32(0)
        for w in cutlass.range_constexpr(WARPS):
            if w < warp:
                gt_before += Int32(scratch[w])
                eq_before += Int32(scratch[WARPS + w])
            cta_gt += Int32(scratch[w])
            cta_eq += Int32(scratch[WARPS + w])
        if tid == 0:
            for p in cutlass.range_constexpr(splits):
                _peer_store(counts_at + rank * 8, p, cta_gt)
                _peer_store(counts_at + rank * 8 + 4, p, cta_eq)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        # Lower CTAs hold lower positions: their keys and ties come first.
        base = Int32(0)
        ties_before = Int32(0)
        for p in cutlass.range_constexpr(splits):
            if p < rank:
                peer_eq = Int32(counts[2 * p + 1])
                taken = cutlass.min(peer_eq, cutlass.max(need - ties_before, Int32(0)))
                base += Int32(counts[2 * p]) + taken
                ties_before += peer_eq
        remaining = cutlass.max(need - ties_before, Int32(0))
        position = base + gt_before + cutlass.min(eq_before, remaining)
        ties_seen = eq_before
        row_out = out + Int64(row) * self.out_stride * 4
        for i in cutlass.range(begin, end, unroll=1):
            key = keys[i]
            pick = False
            if key > lo or (full != 0 and key == lo):
                pick = True
            elif full == 0 and key == lo:
                if ties_seen < remaining:
                    pick = True
                ties_seen += 1
            if pick:
                _store_i32(row_out + Int64(position) * 4, start + i)
                position += 1
        selected = cutlass.min(length, Int32(k))
        for j in cutlass.range(
            selected + rank * THREADS + tid, k, splits * THREADS, unroll=1
        ):
            _store_i32(row_out + Int64(j) * 4, Int32(-1))


_compiled: dict[tuple, Any] = {}
_active_clusters: dict[int, dict[int, int]] = {}


def _splits(rows: int, device: int) -> int | None:
    """CTAs per row: the largest cluster of which every row's runs at once."""
    if device not in _active_clusters:
        info = cutlass.utils.HardwareInfo()
        _active_clusters[device] = {
            size: info.get_max_active_clusters(size) for size in (4, 8, 16)
        }
    for splits in (16, 8, 4):
        if rows <= _active_clusters[device][splits]:
            return splits
    return None


def decode_topk(
    logits: torch.Tensor, row_ends: torch.Tensor, out: torch.Tensor, k: int
) -> bool:
    """Write the top-`k` positions of each FP32 `logits` row among its first
    `row_ends[row]` into `out` (int32, ascending, -1 padded). Returns False,
    writing nothing, for inputs it does not take."""
    rows = logits.shape[0]
    if (
        logits.dtype != torch.float32
        or logits.dim() != 2
        or logits.stride(1) != 1
        or logits.stride(0) % 4
        or logits.data_ptr() % 16
        or row_ends.dtype != torch.int32
        or row_ends.numel() != rows
        or not row_ends.is_contiguous()
        or out.dtype != torch.int32
        or out.stride(1) != 1
        or out.shape[0] < rows
        or out.shape[1] < k
        or not rows >= 1
    ):
        return False
    device = logits.device
    device_index = logits.get_device()
    splits = _splits(rows, device_index)
    if splits is None:
        return False
    stride = logits.stride(0)
    cap = -(-(stride // 4) // splits) * 4
    if _shared_memory_bytes(cap) > get_max_shared_memory_bytes(device_index):
        return False
    key = (splits, cap, stride, out.stride(0), k)
    args = (
        Int64(logits.data_ptr()),
        Int64(row_ends.data_ptr()),
        Int64(out.data_ptr()),
        Int32(rows),
    )
    st = stream(device)
    compiled = _compiled.get(key)
    if compiled is None:
        compiled = _compiled[key] = cute.compile(_Kernel(*key), *args, st)
    compiled(*args, st)
    return True
