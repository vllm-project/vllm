# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two-shot Lamport all-reduce of BF16 rows [B, width] over TP ranks.

Rank `o` owns columns [o W, (o + 1) W), W = width / owners. Every buffer is
Lamport-armed and only its local reader re-arms it:

- `push`: a rank stores its 8-column chunk of row `token` into the owner's
  receive slot [rank] (a peer store; the owner's `recv` [TP, cap, W]; callers with a
  runtime parity pass the whole [parities x TP, cap, W] and slot parity x TP + rank).
- `reduce`: the owner polls the TP slots of an owned chunk in its own memory, sums
  them in FP32 in rank order, rounds once and multicasts the BF16 sum into every
  rank's gather row [cap, width]; then re-arms the slots.
- every rank then polls its gather row (one slot) and re-arms it.

Each GPU moves ~2 x B x width x 2 bytes instead of TP x B x width x 2 (one-shot), and
every rank gets the same bits. `owners` = 1 is a one-GPU stand-in: rank 0 owns every
column and its TP local slots play the ranks. The o-projection reduces with `reduce`
and re-arms at once (two parities); the MoE tail reduces in WaveMoeTail and re-arms the
previous MoE layer's rows (three parities).
"""

import cutlass
import cutlass.cute as cute
import torch
import torch.distributed._symmetric_memory as symm_mem
from cutlass import Float32, Int32, Int64, Uint32

import vllm.envs as envs

from ....specialized_decode.symm import multicast_rendezvous, peer_rendezvous
from .mailbox import rearm
from . import watchdog as wd
from .primitives import (
    add_rn,
    at,
    load_vector,
    multicast_words,
    pack_pair,
    published,
    store_relaxed,
    unpack_bf16,
    zeros,
)

SENTINEL = -0x80000000


class TwoShot:
    """Symmetric buffers per layer parity: `recv` [TP, cap, W] (this rank's owned
    columns, one slot per source rank), `gather` [1, cap, width] (multicast) and the
    ranks' `recv` base addresses [parity, TP]."""

    def __init__(self, group, device, tp, rank, width=7168, cap=64, parities=2):
        self.tp, self.rank, self.width = tp, rank, width
        shape = (parities, tp, cap, width // tp)
        bf16 = dict(dtype=torch.bfloat16, device=device)
        self.recv = symm_mem.empty(shape, **bf16)
        self.gather = symm_mem.empty((parities, 1, cap, width), **bf16)
        # recv: peer stores only (no multicast object); gather: multicast stores.
        recv = peer_rendezvous(self.recv, group)
        _, self.gather_mc = multicast_rendezvous(
            self.gather, group, "Kimi K3 two-shot all-reduce"
        )
        size = self.recv[0].numel() * 2
        ptrs = recv.buffer_ptrs
        bases = [[int(b) + p * size for b in ptrs] for p in range(parities)]
        self.peers = torch.tensor(bases, dtype=torch.int64, device=device)
        if not self.gather_mc:  # views() offsets this address
            raise RuntimeError("Kimi K3 two-shot all-reduce needs multicast memory")
        for t in (self.recv, self.gather):
            t.view(torch.int32).fill_(SENTINEL)
        # K31_TP32_OPROJ_NVLS (NVLS32 prototype): FP32 partial rows [parity, cap, width] in
        # multicast memory, NaN-armed; nvls_peers[parity] = (local base, multicast address).
        self.nvls_peers = None
        import os

        if (os.environ.get("K31_TP32_OPROJ_NVLS", "0") == "1" or os.environ.get("K31_TP32_OPROJ_NVLS_ALLOC", "0") == "1") and tp == 32 and width == 7168 and parities == 2:
            self.part = symm_mem.empty((parities, cap, width), dtype=torch.float32, device=device)
            self.part.view(torch.int32).fill_(-1)
            _, part_mc = multicast_rendezvous(self.part, group, "Kimi K3 NVLS o-proj partials")
            if not part_mc:
                raise RuntimeError("K31_TP32_OPROJ_NVLS needs multicast memory")
            psize = self.part[0].numel() * 4
            base = self.part.data_ptr()
            rows = [[base + p * psize, part_mc + p * psize] + [0] * (tp - 2) for p in range(parities)]
            self.nvls_peers = torch.tensor(rows, dtype=torch.int64, device=device)
        torch.accelerator.synchronize(device)
        torch.distributed.barrier(group=group)

    def views(self, parity):
        """(recv, peers, gather, gather multicast address) of layer parity."""
        gather_mc = self.gather_mc + parity * self.gather[0].numel() * 2
        return self.recv[parity], self.peers[parity], self.gather[parity], gather_mc


@cute.jit
def push(recv, peers, slot, token, column, words):
    """Store this rank's BF16 chunk (token, column .. column + 7) in receive slot
    `slot` of its owner."""
    width: cutlass.Constexpr = recv.shape[2]
    owner = column // width
    offset = cute.crd2idx((slot, token, column - owner * width), recv.layout)
    store_relaxed(Int64(peers[owner]) + Int64(offset) * 2, words)  # polled remotely


@cute.jit
def reduce(recv, gather, gather_mc, rank, token, column):
    """Owner of (token, column): the TP slots summed in FP32 in rank order, rounded
    once (no negative zero, the sentinel), multicast to every gather row; slots
    re-armed. Returns nothing; callers then poll `gather` like a one-slot mailbox."""
    tp: cutlass.Constexpr = recv.shape[0]
    local = column - rank * recv.shape[2]
    raw = zeros((tp, 4), Uint32)
    # Uint32 bit mask: TP32 fills all 32 bits (an Int32 (1 << 32) - 1 overflows).
    pending = Uint32((1 << tp) - 1)
    if cutlass.const_expr(tp == 16 and envs.VLLM_KIMI_K3_TP16_WIDE_VERIFY):
        # The first pass below checks each slot before it loads the next one:
        # tp load latencies in a row. Here every load is in flight before the
        # first check, and a slot that has landed is final until this thread
        # re-arms it.
        while pending != Uint32(0):
            for slot in cutlass.range_constexpr(tp):
                words = load_vector(at(recv, slot, token, local), cache="volatile")
                for j in cutlass.range_constexpr(4):
                    raw[slot, j] = words[j]
            pending = Uint32(0)
            for slot in cutlass.range_constexpr(tp):
                if not published(raw[slot, j] for j in range(4)):
                    pending |= Uint32(1 << slot)
    wd_t3 = wd.start()
    while pending != Uint32(0):
        for slot in cutlass.range_constexpr(tp):
            if (pending & Uint32(1 << slot)) != Uint32(0):
                words = load_vector(at(recv, slot, token, local), cache="volatile")
                for j in cutlass.range_constexpr(4):
                    raw[slot, j] = words[j]
                if published(words):
                    pending &= Uint32(~(1 << slot) & 0xFFFFFFFF)
        wd.check(wd_t3, "common.twoshot.reduce", src=tp, want=pending, address=wd.addr(at(recv, 0, token, local)))
    wd.passed("common.twoshot.reduce")
    values = cute.make_rmem_tensor(8, Float32)
    for j in cutlass.range_constexpr(4):
        low, high = unpack_bf16(raw[0, j])
        for slot in cutlass.range_constexpr(1, tp):
            a, b = unpack_bf16(raw[slot, j])
            low, high = add_rn(low, a), add_rn(high, b)
        values[2 * j], values[2 * j + 1] = low, high
    words = tuple(
        pack_pair(values[2 * j], values[2 * j + 1], policy="latent") for j in range(4)
    )
    offset = cute.crd2idx((0, token, column), gather.layout)
    multicast_words(gather_mc + Int64(offset) * 2, words)
    for slot in cutlass.range_constexpr(tp):
        rearm(at(recv, slot, token, local))
