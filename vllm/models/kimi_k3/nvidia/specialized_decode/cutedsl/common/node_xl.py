# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DEC-K2 PUBL reader: the R2d x all-gather as MXFP8 (ops/k31_attnres_x.cu XMODE 4 is the writer).

Mailbox slot [members * cap, 7392] bytes per member: row (owner * cap + i) = owner's row i as 7168 E4M3 bytes + 224
UE8M0 scale bytes, stored by the owner's pre-attention AttnRes with relaxed.sys peer stores. Sentinel 0xFFFFFFFF per
32-bit word (a code word of four 0xFF (-NaN) codes is stored as 0x7FFFFFFF; scale bytes are <= 254, so no data word
is the sentinel). `GatherCodes` polls rows [0, members * S) (Lamport), writes the shard GEMM's operand (codes
[members * S, 7168] row j = owner (j // S)'s row j % S, and the FlashInfer 128x4-swizzled scale bytes, 4 contiguous
bytes per scale word) and re-arms. The scale buffer's padding rows are never written (zeroed once by the owner).
"""

import functools

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Uint32

from .primitives import at, load_words, store_relaxed, store_words

ROW = 7392          # bytes per mailbox row
CODE_FRAGS = 448    # 16-byte fragments of codes
FRAGS = 462         # + 14 fragments of scale words (56 words = 224 scale bytes)
SFC = 224           # scale columns (padded to a multiple of 4 already)
THREADS = 128
SENT = 0xFFFFFFFF


@cute.jit
def _fetch(values, pointer):
    got = load_words(pointer, count=4, volatile=True)
    dirty = Uint32(0)
    for k in cutlass.range_constexpr(4):
        values[k] = got[k]
        dirty = dirty | Uint32(got[k] == Uint32(SENT))
    return dirty


@cute.jit
def _poll(pointer):
    values = cute.make_rmem_tensor((4,), Uint32)
    dirty = _fetch(values, pointer)
    while dirty != 0:
        dirty = _fetch(values, pointer)
    return values


@cute.jit
def _store_u32(address, value):
    store_words(address, (Uint32(value),))


class GatherCodes:
    def __init__(self, cap):
        self.cap = cap
        self.chunks = -(-FRAGS // THREADS)

    @cute.jit
    def __call__(self, box: cute.Tensor, codes: cute.Tensor, scales: cute.Tensor, rows: Int32,
                 stream: _cuda.CUstream):
        self.kernel(box, codes, scales, rows).launch(grid=(codes.shape[0], self.chunks, 1), block=(THREADS, 1, 1),
                                                     stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, box: cute.Tensor, codes: cute.Tensor, scales: cute.Tensor, rows: Int32):
        tid, _, _ = cute.arch.thread_idx()
        j, chunk, _ = cute.arch.block_idx()
        f = chunk * THREADS + tid
        if f < FRAGS:
            src = (j // rows) * self.cap + j % rows
            base = box.iterator + src * ROW + f * 16
            got = _poll(base)
            if f < CODE_FRAGS:
                store_words(at(codes, j, f * 16), (got[0], got[1], got[2], got[3]))
            else:
                k0 = (f - CODE_FRAGS) * 16  # first scale column of this fragment (4 words x 4 columns)
                rowpart = (j % 32) * 16 + ((j % 128) // 32) * 4 + (j // 128) * (128 * SFC)
                for k in cutlass.range_constexpr(4):
                    col = k0 + 4 * k
                    _store_u32(scales.iterator + (col // 4) * 512 + rowpart, got[k])
            store_relaxed(base, (Uint32(SENT),) * 4)
        cute.arch.griddepcontrol_wait()       # Lamport: the poll is the barrier; order the exit only
        cute.arch.griddepcontrol_launch_dependents()


@functools.cache
def compile_gather_codes(device_index, cap):
    from .host import architecture, fake

    with torch.cuda.device(device_index):
        s = _cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        return cute.compile(GatherCodes(cap), fake((cute.sym_int(), ROW), (ROW, 1), torch.uint8),
                            fake((cute.sym_int(), 7168), (7168, 1), torch.uint8),
                            fake((cute.sym_int(),), (1,), torch.uint8), Int32(1), s,
                            options=f"--gpu-arch={architecture(torch.device('cuda', device_index))}")
