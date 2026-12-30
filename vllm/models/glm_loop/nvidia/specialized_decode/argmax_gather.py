# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Greedy token of the vocab-parallel LM head logits in one kernel.

Stock takes each shard's max and index, stacks them as FP32 pairs, all-gathers
the pairs with NCCL and reduces them. Here one CTA per row scans its
`[vocab / tp]` BF16 shard for the first maximum, stores (value, column) as one
word into slot `rank` of every rank's symmetric `[row, tp]` mailbox over
NVLink, polls its own mailbox until every rank's word arrived (zero is the
empty slot), and writes the token of the first rank holding the largest value:
the argmax of the gathered logits.

Two mailbox generations alternate per row, counted on the device so that CUDA
graph replays advance them: a rank publishing gather k + 2 of a row has read
every peer's word of gather k + 1, which a peer publishes only after its kernel
of gather k cleared that row's slots.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from cutlass import BFloat16, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_compact_tensor

from vllm.distributed import get_tp_group
from vllm.models.common.ops.moe_tail_fusion.primitives import (
    current_cu_stream,
    load_volatile_u32,
    make_fake_dynamic_compact_tensor,
    to_cute,
    to_cute_dynamic,
)

from ..ops.cutedsl.primitives import asm, load_vector, redux, store_words

THREADS = 256
VEC = 8
UNROLL = 4
GENERATIONS = 2
# A mailbox word is (value key << 16) | (0xFFFF - column).
MAX_COLUMNS = 0xFFFF


@asm(Uint32)
def _atom_max(pointer, value):
    return "atom.global.max.u32 $0,[$1],$2;", "=r,l,r,~{memory}", (pointer, value)


@cute.jit
def _order(bits):
    """A BF16's bits as an unsigned 16-bit key of its order (-0 as +0)."""
    bits = Uint32(0) if bits == Uint32(0x8000) else bits
    return (
        bits ^ Uint32(0x8000)
        if (bits & Uint32(0x8000)) == Uint32(0)
        else bits ^ Uint32(0xFFFF)
    )


class _ArgmaxKernel:
    def __init__(
        self,
        *,
        columns: int,
        valid: int,
        rank: int,
        capacity: int,
        buffers: tuple[int, ...],
    ):
        self.columns, self.valid, self.rank = columns, valid, rank
        self.capacity = capacity
        # Every rank's mailbox, mapped into this rank's address space.
        self.buffers = buffers
        self.tp = len(buffers)
        self.vectors = valid // VEC

    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        cells: cute.Tensor,
        generations: cute.Tensor,
        mailbox: cute.Tensor,
        out: cute.Tensor,
        m: Int32,
        stream,
    ) -> None:
        self.kernel(logits, cells, generations, mailbox, out).launch(
            grid=(m, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        logits: cute.Tensor,
        cells: cute.Tensor,
        generations: cute.Tensor,
        mailbox: cute.Tensor,
        out: cute.Tensor,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        base = logits.iterator + Int64(row) * self.columns
        last = Int32(self.vectors - 1)
        best = Uint32(0)
        best_column = Uint32(0xFFFFFFFF)
        for first in cutlass.range(tidx, self.vectors, THREADS * UNROLL):
            # Out-of-range vectors reread the last one: harmless for a max.
            loaded = []
            for u in cutlass.range_constexpr(UNROLL):
                vector = cutlass.min(first + u * THREADS, last)
                loaded.append(load_vector(base + Int64(vector) * VEC))
            for u in cutlass.range_constexpr(UNROLL):
                vector = cutlass.min(first + u * THREADS, last)
                for w in cutlass.range_constexpr(4):
                    for h in cutlass.range_constexpr(2):
                        bits = (loaded[u][w] >> Uint32(16 * h)) & Uint32(0xFFFF)
                        key = _order(bits)
                        column = Uint32(vector * VEC + (2 * w + h))
                        better = (key > best) | ((key == best) & (column < best_column))
                        best = key if better else best
                        best_column = column if better else best_column
        top = redux(best, "max")
        first_column = redux(best_column if best == top else Uint32(0xFFFFFFFF), "min")
        if tidx % 32 == 0:
            _atom_max(
                cells.iterator + row,
                (top << Uint32(16)) | (Uint32(MAX_COLUMNS) - first_column),
            )
        cute.arch.barrier()
        if tidx == 0:
            word = load_volatile_u32(cells.iterator + row)
            store_words(cells.iterator + row, (Uint32(0),))
            generation = load_volatile_u32(generations.iterator + row) & Uint32(1)
            slot = (Int64(generation) * self.capacity + Int64(row)) * self.tp
            for peer in cutlass.range_constexpr(self.tp):
                address = Int64(self.buffers[peer]) + (slot + self.rank) * 4
                store_words(address, (word,))
            value = Uint32(0)
            token = Uint32(0)
            for r in cutlass.range_constexpr(self.tp):
                arrived = Uint32(0)
                while arrived == Uint32(0):
                    arrived = load_volatile_u32(mailbox.iterator + slot + r)
                store_words(mailbox.iterator + slot + r, (Uint32(0),))
                # Strictly greater: ties keep the lower rank's (lower) token.
                better = (arrived >> Uint32(16)) > value
                local = Uint32(MAX_COLUMNS) - (arrived & Uint32(0xFFFF))
                token = Uint32(r * self.valid) + local if better else token
                value = (arrived >> Uint32(16)) if better else value
            store_words(out.iterator + row, (token, Uint32(0)))
            store_words(generations.iterator + row, (generation ^ Uint32(1),))


class ArgmaxGather:
    """Global argmax (int64 `[M]`) of `[M, columns]` BF16 logits shards, of
    which the first `valid` columns are rank `r`'s tokens `r * valid` onwards.

    `M <= capacity`. The result is a view of a buffer the next call
    overwrites. Construction is collective over the TP group; calls may be
    captured in CUDA graphs.
    """

    def __init__(
        self, *, columns: int, valid: int, capacity: int, device: torch.device
    ):
        if not self.supported(columns, valid):
            raise ValueError("unsupported logits shard")
        group = get_tp_group().device_group
        rank = dist.get_rank(group)
        tp = dist.get_world_size(group)
        device = torch.device(device)
        self.columns, self.capacity = columns, capacity
        with torch.accelerator.device_index(device.index):
            self._mailbox = symm_mem.empty(
                (GENERATIONS, capacity, tp), dtype=torch.int32, device=device
            )
            self._mailbox.zero_()
            self._handle = symm_mem.rendezvous(self._mailbox, group)
            self._cells = torch.zeros(capacity, dtype=torch.int32, device=device)
            self._generations = torch.zeros_like(self._cells)
            self._out = torch.zeros(capacity, dtype=torch.int64, device=device)

            def words(n, dtype=Int32, align=4):
                return make_fake_compact_tensor(dtype, (n,), assumed_align=align)

            self._kernel = cute.compile(
                _ArgmaxKernel(
                    columns=columns,
                    valid=valid,
                    rank=rank,
                    capacity=capacity,
                    buffers=tuple(int(p) for p in self._handle.buffer_ptrs),
                ),
                make_fake_dynamic_compact_tensor(
                    BFloat16, alignment=16, divisibility=columns
                ),
                words(capacity),
                words(capacity),
                words(GENERATIONS * capacity * tp),
                words(capacity, Int64, 8),
                Int32(capacity),
                current_cu_stream(),
            )
            torch.accelerator.synchronize()
        dist.barrier(group=group)

    @staticmethod
    def supported(columns: int, valid: int) -> bool:
        """Whether a shard of `columns` logits, `valid` of them tokens, fits
        the kernel's 8-column vectors and 16-bit columns."""
        return (
            0 < valid <= min(columns, MAX_COLUMNS)
            and valid % VEC == 0
            and columns % VEC == 0
        )

    def supports(self, logits: torch.Tensor) -> bool:
        return (
            logits.dim() == 2
            and 1 <= logits.shape[0] <= self.capacity
            and logits.shape[1] == self.columns
            and logits.dtype == torch.bfloat16
            and logits.is_contiguous()
        )

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        m = logits.shape[0]
        self._kernel(
            to_cute_dynamic(logits.flatten(), 16, divisibility=self.columns),
            to_cute(self._cells, 4),
            to_cute(self._generations, 4),
            to_cute(self._mailbox.view(-1), 4),
            to_cute(self._out, 8),
            Int32(m),
            current_cu_stream(),
        )
        return self._out[:m]
