# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vectorized copy-back for a small set of discontiguous expert rows."""

from functools import cache

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor


@cute.kernel
def _scatter_kernel(dst, src, rows):
    tid, _, _ = cute.arch.thread_idx()
    tile, slot, _ = cute.arch.block_idx()
    col = (tile * 256 + tid) * 4
    send = src.iterator + cutlass.Int64(rows[rows.shape[0] // 2 + slot]) * src.shape[1]
    recv = dst.iterator + cutlass.Int64(rows[slot]) * dst.shape[1]
    layout = cute.make_layout((4,))
    vec = cute.make_rmem_tensor((4,), cutlass.Int32)
    cute.autovec_copy(cute.make_tensor(send + col, layout), vec)
    cute.autovec_copy(vec, cute.make_tensor(recv + col, layout))


@cute.jit
def _scatter_entry(dst, src, rows, stream):
    _scatter_kernel(dst, src, rows).launch(
        grid=(dst.shape[1] // 1024, rows.shape[0] // 2, 1),
        block=(256, 1, 1),
        stream=stream,
    )


@cache
def compile_scatter(slots: int, words: int):
    """Copy 4 KiB per CTA with one 128-bit vector per thread."""
    data = make_fake_tensor(cutlass.Int32, (slots, words), (words, 1), assumed_align=16)
    indices = make_fake_tensor(
        cutlass.Int32, (cute.sym_int(divisibility=2),), (1,), assumed_align=4
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        _scatter_entry, data, data, indices, stream, options="--enable-tvm-ffi"
    )
