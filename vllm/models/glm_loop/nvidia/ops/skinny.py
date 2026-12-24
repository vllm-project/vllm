# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent stream-K FP8 block-scaled skinny GEMM for 1-8 tokens.

out[t, n] = sum_k x[t, k] w[n, k]; FP8 x with DeepGEMM's packed UE8M0 per-128 scales
([T, K / 512] int32 at strides (1, mn)), FP8 w [N, K] with FP32 128x128 block scales.

Units are (16-row tile, KC-byte K chunk); CTA c of a one-per-SM grid takes units
[c U / C, (c + 1) U / C), in the order: its first tile's chunks, its last tile's, the
tiles between (tiles shared with neighbours complete early).
- Producer warp: streams each unit's 16 rows into a STAGES ring with cp.async.bulk (row
  stride KC + 64: a quarter-warp's LDS.128 of two rows covers all 32 banks), starting
  before the PDL wait.
- Consumer warp w: multiplies groups GPW w .. of each unit with mma.sync m16n8k32 E4M3
  (lane (g, q) takes bytes [16q, 16q + 16) and [64 + 16q, 80 + 16q) of rows g, g + 8
  and token g: the same k slots in A and B, exact products, FP32 group sums times both
  scales), prefetching the next unit's activations and scales; at a tile end it writes
  its sums into one of NB shared buffers and moves on.
- Reducer warp: sums a finished tile's buffer; a tile the CTA covered whole is stored as
  BF16, otherwise added to an FP32 workspace and counted, and the CTA completing the
  count stores the tile and clears its workspace and count.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32

from vllm.models.glm_loop.nvidia.ops.cutedsl.host import stream
from vllm.models.glm_loop.nvidia.ops.cutedsl.primitives import (
    alloc,
    asm,
    bits_float,
    shared_address,
)

GROUP = 128
ROWS = 16
CONSUMERS = 8
GPW = 2  # 128-wide K groups per consumer warp per unit
PRODUCER = CONSUMERS
REDUCER = CONSUMERS + 1
THREADS = 32 * (CONSUMERS + 2)
NB = 3  # tile-sum buffers between consumers and the reducer


@asm((Float32,) * 4, pure=True)
def _mma(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3):
    code = (
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{$0,$1,$2,$3},{$4,$5,$6,$7},{$8,$9},{$10,$11,$12,$13};"
    )
    return (
        code,
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        (a0, a1, a2, a3, b0, b1, c0, c1, c2, c3),
    )


@asm((Uint32,) * 4)
def _lds16(address):
    return "ld.shared.v4.b32 {$0,$1,$2,$3},[$4];", "=r,=r,=r,=r,r", (address,)


@asm((Uint32,) * 4)
def _ldg16(address):
    return "ld.global.v4.b32 {$0,$1,$2,$3},[$4];", "=r,=r,=r,=r,l", (address,)


@asm(Uint32)
def _ldg32(address):
    return "ld.global.b32 $0,[$1];", "=r,l", (address,)


@asm(Float32)
def _ldgf(address):
    return "ld.global.f32 $0,[$1];", "=f,l", (address,)


@asm()
def _red_add(address, value):
    return "red.relaxed.gpu.global.add.f32 [$0],$1;", "l,f", (address, value)


@asm(Int32)
def _atom_add(address, value):
    return "atom.acq_rel.gpu.global.add.u32 $0,[$1],$2;", "=r,l,r", (address, value)


@asm()
def _fence():
    return "fence.acq_rel.gpu;", "", ()


@asm(Float32)
def _load_l2(address):
    return "ld.relaxed.gpu.global.f32 $0,[$1];", "=f,l", (address,)


@asm()
def _store_f32(address, value):
    return "st.relaxed.gpu.global.f32 [$0],$1;", "l,f", (address, value)


@asm()
def _store_u32(address, value):
    return "st.relaxed.gpu.global.u32 [$0],$1;", "l,r", (address, value)


@asm()
def _store_bf16(address, value):
    code = "{ .reg .b16 h; cvt.rn.bf16.f32 h,$1; st.global.b16 [$0],h; }"
    return code, "l,f", (address, value)


@asm()
def _sts_f32(address, value):
    return "st.shared.f32 [$0],$1;", "r,f", (address, value)


@asm(Float32)
def _lds_f32(address):
    return "ld.shared.f32 $0,[$1];", "=f,r", (address,)


@asm()
def _wait(barrier, phase):
    """Spin on mbarrier phase parity `phase` without the sleeping back-off."""
    code = "{ .reg .pred p; WAIT${:uid}: "
    code += "mbarrier.try_wait.parity.shared::cta.b64 p,[$0],$1; @!p bra WAIT${:uid}; }"
    return code, "r,r", (barrier, phase)


@asm()
def _arrive(barrier):
    return "mbarrier.arrive.shared::cta.b64 _,[$0];", "r", (barrier,)


def _bulk_copy(nbytes):
    @asm()
    def copy(dst, src, barrier):
        code = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
        code += f"[$0],[$1],{nbytes},[$2];"
        return code, "r,l,r", (dst, src, barrier)

    return copy


class Skinny:
    def __init__(self, n, k, tokens, mn, ctas, stages=4):
        kc = CONSUMERS * GPW * GROUP
        assert n % ROWS == 0 and k % kc == 0 and 1 <= tokens <= 8
        self.n, self.k, self.tokens, self.mn = n, k, tokens, mn
        self.kc, self.stages, self.ctas = kc, stages, ctas
        self.chunks = k // kc
        self.units = n // ROWS * self.chunks
        self.stride = kc + 64
        self.stage_bytes = ROWS * self.stride
        self.copy = _bulk_copy(kc)
        self.smem = (
            stages * self.stage_bytes
            + NB * CONSUMERS * 128 * 4
            + (2 * stages + 2 * NB) * 8
            + 1024
        )

    @cute.jit
    def __call__(
        self,
        w: Int64,
        s: Int64,
        x: Int64,
        xs: Int64,
        out: Int64,
        ws: Int64,
        count: Int64,
        st: cuda.CUstream,
    ):
        self.kernel(w, s, x, xs, out, ws, count).launch(
            grid=(self.ctas, 1, 1),
            block=(THREADS, 1, 1),
            smem=self.smem,
            stream=st,
            use_pdl=True,
        )

    @cute.jit
    def unit(self, u0, u1, i):
        """The `i`-th unit of [u0, u1): first tile, last tile, then those between."""
        c = self.chunks
        first, last = u0 // c, (u1 - 1) // c
        n1 = cutlass.min(u1, (first + 1) * c) - u0
        n2 = Int32(0)
        if last != first:
            n2 = u1 - last * c
        u = (first + 1) * c + (i - n1 - n2)
        if i < n1 + n2:
            u = last * c + (i - n1)
        if i < n1:
            u = u0 + i
        return u

    @cute.jit
    def operands(self, x, xs, s, u, warp, token, cols, q, xw, xsc, wsc):
        """Unit `u`'s B fragments and scales for this warp's groups."""
        k, kc = self.k, self.kc
        tile, chunk = u // self.chunks, u % self.chunks
        for j in cutlass.range_constexpr(GPW):
            grp = chunk * (kc // GROUP) + warp * GPW + j
            for v in cutlass.range_constexpr(2):
                got = _ldg16(x + Int64(token) * k + grp * GROUP + q * 16 + v * 64)
                for e in cutlass.range_constexpr(4):
                    xw[j, 4 * v + e] = got[e]
            for c in cutlass.range_constexpr(2):
                packed = _ldg32(xs + (Int64(cols[c]) + Int64(grp // 4) * self.mn) * 4)
                xsc[j, c] = bits_float(
                    ((packed >> Uint32((grp % 4) * 8)) & Uint32(0xFF)) << 23
                )
            wsc[j] = _ldgf(s + (Int64(tile * ROWS // GROUP) * (k // GROUP) + grp) * 4)

    @cute.kernel
    def kernel(
        self,
        w: Int64,
        s: Int64,
        x: Int64,
        xs: Int64,
        out: Int64,
        ws: Int64,
        count: Int64,
    ):
        k, kc, stages, tokens, chunks = (
            self.k,
            self.kc,
            self.stages,
            self.tokens,
            self.chunks,
        )
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        cta, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        raw = alloc(smem, Uint8, (stages, self.stage_bytes), 128)
        part = alloc(smem, Float32, (NB, CONSUMERS, 128), 16)
        full = alloc(smem, cutlass.Int64, (stages,), 8)
        empty = alloc(smem, cutlass.Int64, (stages,), 8)
        sums = alloc(smem, cutlass.Int64, (NB,), 8)  # a buffer's sums written
        free = alloc(smem, cutlass.Int64, (NB,), 8)  # the reducer is done with it
        u0 = Int32((Int64(cta) * self.units) // self.ctas)
        u1 = Int32((Int64(cta + 1) * self.units) // self.ctas)
        n_units = u1 - u0
        if tid == 0:
            for i in cutlass.range_constexpr(stages):
                cute.arch.mbarrier_init(full.iterator + i, 1)
                cute.arch.mbarrier_init(empty.iterator + i, CONSUMERS)
            for i in cutlass.range_constexpr(NB):
                cute.arch.mbarrier_init(sums.iterator + i, 32 * CONSUMERS)
                cute.arch.mbarrier_init(free.iterator + i, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        if warp == PRODUCER:
            # Weights do not depend on the previous kernel: stream before the PDL wait.
            for i in cutlass.range(0, n_units, unroll=1):
                u = self.unit(u0, u1, i)
                slot = i % stages
                if i >= stages:
                    _wait(
                        shared_address(empty.iterator + slot),
                        Int32((i // stages - 1) % 2),
                    )
                if lane == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        full.iterator + slot, ROWS * kc
                    )
                if lane < ROWS:
                    tile, chunk = u // chunks, u % chunks
                    src = w + (Int64(tile * ROWS + lane) * k + chunk * kc)
                    dst = shared_address(
                        raw.iterator + slot * self.stage_bytes + lane * self.stride
                    )
                    self.copy(dst, src, shared_address(full.iterator + slot))
            cute.arch.griddepcontrol_wait()
        elif warp == REDUCER:
            cute.arch.griddepcontrol_wait()
            done = Int32(0)  # tiles finished so far
            for i in cutlass.range(0, n_units, unroll=1):
                u = self.unit(u0, u1, i)
                tile, chunk = u // chunks, u % chunks
                if (chunk == chunks - 1) | (u == u1 - 1):
                    buf = done % NB
                    _wait(shared_address(sums.iterator + buf), Int32((done // NB) % 2))
                    covered = cutlass.min(u1, (tile + 1) * chunks) - cutlass.max(
                        u0, tile * chunks
                    )
                    totals = []
                    for e in cutlass.range_constexpr(4):
                        idx = lane * 4 + e
                        total = Float32(0.0)
                        for v in cutlass.range_constexpr(CONSUMERS):
                            total = total + _lds_f32(
                                shared_address(
                                    part.iterator + (buf * CONSUMERS + v) * 128 + idx
                                )
                            )
                        totals.append(total)
                    cute.arch.sync_warp()
                    if lane == 0:
                        _arrive(shared_address(free.iterator + buf))
                    for e in cutlass.range_constexpr(4):
                        idx = lane * 4 + e
                        src_lane = idx // 4
                        row = tile * ROWS + src_lane // 4 + 8 * (e // 2)
                        column = (src_lane % 4) * 2 + e % 2
                        if column < tokens:
                            if covered == chunks:
                                _store_bf16(
                                    out + (Int64(column) * self.n + row) * 2, totals[e]
                                )
                            else:
                                _red_add(ws + (Int64(tile) * 128 + idx) * 4, totals[e])
                    if covered != chunks:
                        _fence()
                        cute.arch.sync_warp()
                        old = Int32(0)
                        if lane == 0:
                            old = _atom_add(count + Int64(tile) * 4, covered)
                        old = cute.arch.shuffle_sync(old, 0)
                        if old + covered == chunks:
                            _fence()
                            for e in cutlass.range_constexpr(4):
                                idx = lane * 4 + e
                                src_lane = idx // 4
                                row = tile * ROWS + src_lane // 4 + 8 * (e // 2)
                                column = (src_lane % 4) * 2 + e % 2
                                if column < tokens:
                                    value = _load_l2(ws + (Int64(tile) * 128 + idx) * 4)
                                    _store_bf16(
                                        out + (Int64(column) * self.n + row) * 2, value
                                    )
                                    _store_f32(
                                        ws + (Int64(tile) * 128 + idx) * 4, Float32(0.0)
                                    )
                            if lane == 0:
                                _store_u32(count + Int64(tile) * 4, Uint32(0))
                    done = done + 1
        else:
            cute.arch.griddepcontrol_wait()
            g, q = lane // 4, lane % 4
            token = cutlass.min(g, Int32(tokens - 1))
            cols = [cutlass.min(2 * q + c, Int32(tokens - 1)) for c in range(2)]
            acc = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
            for e in cutlass.range_constexpr(4):
                acc[e] = Float32(0.0)
            xw = cute.make_rmem_tensor(cute.make_layout((GPW, 8)), Uint32)
            xsc = cute.make_rmem_tensor(cute.make_layout((GPW, 2)), Float32)
            wsc = cute.make_rmem_tensor(cute.make_layout((GPW,)), Float32)
            self.operands(
                x, xs, s, self.unit(u0, u1, 0), warp, token, cols, q, xw, xsc, wsc
            )
            done = Int32(0)
            for i in cutlass.range(0, n_units, unroll=1):
                u = self.unit(u0, u1, i)
                slot = i % stages
                tile, chunk = u // chunks, u % chunks
                base = shared_address(raw.iterator + slot * self.stage_bytes)
                cur_w = [[xw[j, e] for e in range(8)] for j in range(GPW)]
                cur_xs = [[xsc[j, c] for c in range(2)] for j in range(GPW)]
                cur_ws = [wsc[j] for j in range(GPW)]
                self.operands(
                    x,
                    xs,
                    s,
                    self.unit(u0, u1, cutlass.min(i + 1, n_units - 1)),
                    warp,
                    token,
                    cols,
                    q,
                    xw,
                    xsc,
                    wsc,
                )
                _wait(shared_address(full.iterator + slot), Int32((i // stages) % 2))
                for j in cutlass.range_constexpr(GPW):
                    col = (warp * GPW + j) * GROUP
                    a = [
                        _lds16(base + (g + 8 * h) * self.stride + col + q * 16 + v * 64)
                        for h in range(2)
                        for v in range(2)
                    ]
                    d = [Float32(0.0)] * 4
                    for m in cutlass.range_constexpr(4):
                        v, e = m // 2, (m % 2) * 2
                        d = list(
                            _mma(
                                a[v][e],
                                a[2 + v][e],
                                a[v][e + 1],
                                a[2 + v][e + 1],
                                cur_w[j][2 * m],
                                cur_w[j][2 * m + 1],
                                *d,
                            )
                        )
                    for c in cutlass.range_constexpr(2):
                        both = cur_xs[j][c] * cur_ws[j]
                        acc[c] = acc[c] + d[c] * both
                        acc[2 + c] = acc[2 + c] + d[2 + c] * both
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(empty.iterator + slot)
                if (chunk == chunks - 1) | (u == u1 - 1):
                    buf = done % NB
                    if done >= NB:
                        _wait(
                            shared_address(free.iterator + buf),
                            Int32((done // NB - 1) % 2),
                        )
                    for e in cutlass.range_constexpr(4):
                        _sts_f32(
                            shared_address(
                                part.iterator
                                + (buf * CONSUMERS + warp) * 128
                                + lane * 4
                                + e
                            ),
                            acc[e],
                        )
                        acc[e] = Float32(0.0)
                    _arrive(shared_address(sums.iterator + buf))
                    done = done + 1


_compiled: dict = {}
_workspace: dict = {}


def supported(n: int, k: int, tokens: int) -> bool:
    return n % ROWS == 0 and k % (CONSUMERS * GPW * GROUP) == 0 and 1 <= tokens <= 8


def skinny(
    w: torch.Tensor, s: torch.Tensor, x: torch.Tensor, xs: torch.Tensor
) -> torch.Tensor:
    """BF16 `x @ w.T` for FP8 `w [N, K]` with FP32 block scales `s` and FP8
    `x [T, K]` with DeepGEMM's packed UE8M0 scales `xs`. The workspace and
    counters are per weight shape and left zeroed by every call."""
    n, k = w.shape
    tokens = x.shape[0]
    out = torch.empty(tokens, n, dtype=torch.bfloat16, device=x.device)
    key = (n, k, w.device)
    if key not in _workspace:
        _workspace[key] = (
            torch.zeros(n // ROWS * 128, dtype=torch.float32, device=w.device),
            torch.zeros(n // ROWS, dtype=torch.int32, device=w.device),
        )
    ws, cnt = _workspace[key]
    sms = torch.cuda.get_device_properties(w.device).multi_processor_count
    tensors = (w, s, x, xs, out, ws, cnt)
    args = tuple(Int64(t.data_ptr()) for t in tensors) + (stream(w.device),)
    mn = xs.stride(1)
    compiled = _compiled.get((n, k, tokens, mn))
    if compiled is None:
        kernel = Skinny(n, k, tokens, mn, sms)
        compiled = _compiled[(n, k, tokens, mn)] = cute.compile(kernel, *args)
    compiled(*args)
    return out
