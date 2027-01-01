# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup-only KDA input projection, using the dense grid's packed BF16 math."""

from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu
from flydsl.expr.typing import Int64

from vllm.models.kimi_k3.amd.specialized_decode.mono import run
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import kda
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import rsrc

BATCH = 512
N = 6288
H = 7168
TILES = (N + 31) // 32


def _receipt(ptr, i, v):
    bo.buffer_store(v, rsrc(ptr), i)


def _output(ptr, i, v):
    # native_tiles already rounded this value to BF16.
    bo.buffer_store(v.to(fx.BFloat16), rsrc(ptr), i)


@lru_cache(None)
def kernels():
    key = run.dense_grid_key(run._dense_entry())
    assert key and key.packed_input and key.pack_column == -1 and key.route_wave
    assert key.dma_in and key.reorder and not key.k1_stream
    assert key.out_eps == 1e-5 and not run.use_k1_perm(key)
    assert (kda.NPROJ, kda.HIDDEN, kda.PER_WAVE, run.NA) == (N, H, 7, 56)
    assert (kda.GEMV_TASKS, TILES, run.WAVES, run.THREADS) == (393, 197, 8, 512)
    keyed = run.key_tuple(key, kda._SOURCES + "/dense_prime")

    @fx.struct
    class Red:
        words: fx.Array[fx.Float32, 2048, 16]

    @fx.struct
    class Staging:
        decoded: fx.Array[fx.Int32, 16384, 16]
        dma: fx.Array[fx.Int32, 16384, 16]

    @flyc.kernel(name="k3_dense_prime_norm", known_block_size=[512, 1, 1])
    def norm(rows: Int64, norm_w: Int64, block: Int64, x: Int64, receipt: Int64):
        _ = keyed
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        off = fx.Int64((bid // 8) * (8 * H * 2))
        alloc = fx.SharedAllocator()
        red = alloc.allocate(Red).peek().words.ptr
        # Keep the same tmix loads, reduction and rounding as dense row 0.
        # Its block-bank store goes to an isolated verification buffer.
        c = {
            "tid": tid,
            "lane": tid % 64,
            "red": red,
            "xpad": 1,
            "xrdy": receipt + fx.Int64((bid // 8) * 32),
            "xbuf": x + off,
            "put": _receipt,
            "out_eps": key.out_eps,
            "args": {
                "delta": rows + off,
                "blocks": block + off,
                "blk_sm": H,
                "blk_sr": H,
                "in_nw": norm_w,
            },
        }
        run.dense_mix(c, bid % 8)

    @flyc.kernel(name="k3_dense_prime_input", known_block_size=[512, 1, 1])
    def project(x: Int64, weight: Int64, table: Int64):
        _ = keyed
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        panel, g = bid // TILES, bid % TILES
        gi = run.reordered_tile(g)
        lane, wave = tid % 64, tid // 64
        alloc = fx.SharedAllocator()
        red = alloc.allocate(Red).peek().words.ptr
        staging = alloc.allocate(Staging).peek()
        c = {
            "tid": tid,
            "lane": lane,
            "wave": wave,
            "bid": g + 56,
            "xbuf": x + fx.Int64(panel * (8 * H * 2)),
            "proj": table + fx.Int64(panel * (8 * N * 2)),
            "put": _output,
            "red": red,
            "xl": staging.decoded.ptr,
            "dma": staging.dma.ptr,
            "args": {"w_in": weight},
            "pack_column": -1,
            "predecode": True,
        }
        # The preceding startup kernel is ordered on this stream. No XRDY
        # poll is needed. Complete this wave's DMA before the tail LDS reads.
        run.dma_prime(c, key, weight, c["dma"])
        w0 = run.exact_weight(c, 2 * gi)
        w1 = run.exact_weight(c, 2 * gi + 1)
        w0, w1 = run.exact_predecode(c, w0, w1)
        llvm.inline_asm(
            None, [], "s_waitcnt vmcnt(0)", "~{memory}", has_side_effects=True
        )
        a, b = run.exact_gemv(c, run.native_x_reads(c), w0, w1)
        if lane % 16 < 8:
            fx.ptr_store(a, red + tid * 4)
            fx.ptr_store(b, red + tid * 4 + 32)
        gpu.barrier()
        # native_tiles applies the same row_sum and BF16 rounding that
        # native_convolve uses before state access. Only gi=196 has a tail.
        run.native_tiles(c, gi)

    @flyc.jit
    def norm_launch(
        rows: Int64,
        norm_w: Int64,
        block: Int64,
        x: Int64,
        receipt: Int64,
        stream: fx.Stream = run.k2._STREAM,
    ):
        _ = keyed
        norm(rows, norm_w, block, x, receipt).launch(
            grid=(BATCH,), block=(512,), stream=stream
        )

    @flyc.jit
    def project_launch(
        x: Int64, weight: Int64, table: Int64, stream: fx.Stream = run.k2._STREAM
    ):
        _ = keyed
        project(x, weight, table).launch(
            grid=(BATCH // 8 * TILES,), block=(512,), stream=stream
        )

    return norm_launch, project_launch
