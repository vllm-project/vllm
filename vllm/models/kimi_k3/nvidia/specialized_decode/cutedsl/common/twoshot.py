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

from vllm.models.kimi_k3.nvidia.k31_spin_guard import (
    register_poll_helper,
    spin_start,
    spin_tick,
)

from ....specialized_decode.symm import multicast_rendezvous, peer_rendezvous
from .mailbox import rearm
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
        self.owner, self.cap, self.parities = (group, device, tp, rank), cap, parities
        self.wider: dict[int, TwoShot] = {}
        shape = (parities, tp, cap, width // tp)
        bf16 = dict(dtype=torch.bfloat16, device=device)
        self.recv = symm_mem.empty(shape, **bf16)
        # The gather rows, then [parities, cap, 16] FP32 gathered RMS squares in the
        # same multicast object (`WaveMoeTail` sq_gather; unused otherwise).
        rows = parities * cap * width
        self.gather_box = symm_mem.empty((rows + parities * cap * 32,), **bf16)
        self.gather = self.gather_box[:rows].view(parities, 1, cap, width)
        # recv: peer stores only (no multicast object); gather: multicast stores.
        recv = peer_rendezvous(self.recv, group)
        _, self.gather_mc = multicast_rendezvous(
            self.gather_box, group, "Kimi K3 two-shot all-reduce"
        )
        size = self.recv[0].numel() * 2
        ptrs = recv.buffer_ptrs
        bases = [[int(b) + p * size for b in ptrs] for p in range(parities)]
        self.peers = torch.tensor(bases, dtype=torch.int64, device=device)
        if not self.gather_mc:  # views() offsets this address
            raise RuntimeError("Kimi K3 two-shot all-reduce needs multicast memory")
        for t in (self.recv, self.gather_box):
            t.view(torch.int32).fill_(SENTINEL)
        torch.accelerator.synchronize(device)
        torch.distributed.barrier(group=group)

    def rows_box(self, cap):
        """A box of the same width and parities holding `cap` rows (made once per
        cap, collectively: every rank asks for it in the same order). Shapes above
        the 64-row tables use it; this box and its kernels keep their capacity."""
        if cap not in self.wider:
            self.wider[cap] = TwoShot(
                *self.owner, width=self.width, cap=cap, parities=self.parities
            )
        return self.wider[cap]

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
def poll_slots(recv, raw, token, local):
    """Lamport-poll the TP receive slots of (token, local) into `raw`: each pass
    reloads every slot straight into `raw` and then checks them all, until none
    holds the sentinel. A published slot keeps its words until this reader re-arms it,
    so reloading it is harmless; loading only the pending slots instead goes through
    predicated temporaries that the compiler merges into `raw` a few loads at a
    time, which turns a pass into several dependent round trips (16 ranks, M64
    o-projection: owner reduce done 4.03 -> 3.39 us after the last push)."""
    tp: cutlass.Constexpr = recv.shape[0]
    pending = Int32(1)
    sgn, sgt = spin_start()
    while pending != 0:
        for slot in cutlass.range_constexpr(tp):
            words = load_vector(at(recv, slot, token, local), cache="volatile")
            for j in cutlass.range_constexpr(4):
                raw[slot, j] = words[j]
        pending = Int32(0)
        for slot in cutlass.range_constexpr(tp):
            if not published(raw[slot, j] for j in range(4)):
                pending |= 1 << slot
        sgn, sgt = spin_tick(sgn, sgt, observed=pending, target=0, size=tp)


@cute.jit
def reduce(
    recv, gather, gather_mc, rank, token, column, batched: cutlass.Constexpr = False
):
    """Owner of (token, column): the TP slots summed in FP32 in rank order, rounded
    once (no negative zero, the sentinel), multicast to every gather row; slots
    re-armed. Returns nothing; callers then poll `gather` like a one-slot mailbox.
    `batched` (Rubin): the slots are polled by `poll_slots`; otherwise each slot's
    load waits for the previous slot's check (TP dependent round trips per pass).
    The same words are summed in the same order either way."""
    tp: cutlass.Constexpr = recv.shape[0]
    local = column - rank * recv.shape[2]
    raw = zeros((tp, 4), Uint32)
    if cutlass.const_expr(batched):
        poll_slots(recv, raw, token, local)
    else:
        pending = Int32((1 << tp) - 1)
        sgn, sgt = spin_start()
        while pending != 0:
            for slot in cutlass.range_constexpr(tp):
                if (pending & (1 << slot)) != 0:
                    words = load_vector(at(recv, slot, token, local), cache="volatile")
                    for j in cutlass.range_constexpr(4):
                        raw[slot, j] = words[j]
                    if published(words):
                        pending &= ~(1 << slot)
            sgn, sgt = spin_tick(
                sgn, sgt, observed=pending,
                target=0, rank=rank, size=tp
            )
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


# spin timeouts name the caller of these shared polls
register_poll_helper(__file__, "poll_slots", "reduce")
