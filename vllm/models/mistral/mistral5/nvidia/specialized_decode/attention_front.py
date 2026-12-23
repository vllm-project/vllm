# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""All projections of a sparse MQA layer for a few decode rows, with their input
quantization and what follows them, in one launch.

`out = x @ W.T` for row-major weights: MXFP8 with block-32 scales, or BF16. Output
columns come in groups of 128. Group `g`'s K is split over `split` CTAs, and two
groups form a cluster. Before the PDL wait, so that the HBM read overlaps the previous
kernel, a CTA loads its [128, K / split] MXFP8 weights into registers; of BF16 weights,
twice the bytes, it loads one half and prefetches the other into L2. After the wait it
copies its own K slice of `x` to shared memory, quantized for MXFP8, multiplies on
mma.sync (32 bytes of a weight row each) and leaves FP32 partial sums in shared memory.
CTA `t % split` of the group adds the partials of row `t` over DSMEM in K order,
rounds to BF16 as the stock GEMMs do, and runs the group's epilogue on all 128 columns.

The epilogues compute everything the layer derives from its normed input:

- q (BF16), and k and v as FP8 rows of the paged KV cache (`write_fp8_rows`);
- the indexer query, whose input takes the LayerNorm first, in FP8, and the head
  weights times the query scale;
- the indexer key: a BF16 projection in its own cluster, LayerNorm, FP8 and the
  paged index cache write.

It also clears the rows' top-k indices to -1, as the selection after it expects.

The stock kernels' FP32 sums differ from these only in summation order. The row
count is a runtime argument.
"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_stream
from torch import nn

from vllm.model_executor.utils import refill_derived
from vllm.models.glm5next.nvidia.specialized_decode.cutedsl.host import stream
from vllm.models.glm5next.nvidia.specialized_decode.cutedsl.primitives import (
    asm,
    bf16x2,
    bits_float,
    float_bits,
    fma_bf16,
    load_words,
    mma,
    pack_fp8,
    store_words,
    unpack_bf16,
)

GROUP = 128  # output columns of a group
BLOCK = 32  # K of one MXFP8 scale
WARPS = 16
THREADS = 32 * WARPS
TILES = GROUP // 16  # m16 tiles of a group; each has two warps, one per K half
HALVES = WARPS // TILES
CHUNK = 512  # K a warp quantizes at once: 16 values a lane
FP8_MAX = 448.0
KV_ROW_BYTES = 528
KEY_DIM = 128
MAX_ROWS = 32  # the stock kernels are as fast or faster for more


@asm()
def _shared_f32(address, count=1, *, cluster=False):
    names = ",".join(f"${i}" for i in range(count))
    vector = f".v{count}" if count > 1 else ""
    registers = f"{{{names}}}" if count > 1 else names
    space = "shared::cluster" if cluster else "shared"
    code = f"ld.{space}{vector}.f32 {registers},[${count}];"
    return code, ",".join(["=f"] * count + ["r"]), (Uint32(address),), (
        Float32,
    ) * count  # fmt: skip


@asm(Uint32, pure=True)
def _peer(address, rank):
    code = "mapa.shared::cluster.u32 $0,$1,$2;"
    return code, "=r,r,r", (Uint32(address), Uint32(rank))


@asm()
def _store_shared_f32(address, value):
    return "st.shared.f32 [$0],$1;", "r,f,~{memory}", (Uint32(address), value)


@asm(Uint32)
def _load_u8(address):
    return "ld.global.u8 $0,[$1];", "=r,l", (Int64(address),)


@asm(Int64)
def _load_s64(address):
    return "ld.global.s64 $0,[$1];", "=l,l", (Int64(address),)


@asm()
def _weight_words(address, count):
    """Static weights: streamed through L2, read before the PDL wait."""
    vector, names = f".v{count}", ",".join(f"${i}" for i in range(count))
    vector, names = (vector, f"{{{names}}}") if count > 1 else ("", names)
    code = "{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol,1.0; "
    code += "ld.global.L1::no_allocate.L2::cache_hint.L2::256B"
    code += f"{vector}.b32 {names},[${count}],pol; }}"
    return code, ",".join(["=r"] * count + ["l"]), (Int64(address),), (Uint32,) * count


@asm()
def _prefetch(address):
    return "prefetch.global.L2::evict_last [$0];", "l,~{memory}", (Int64(address),)


@asm()
def _store_bf16(address, value):
    """The upper half of an FP32 that holds a BF16 value."""
    code = "{ .reg .b16 l,h; mov.b32 {l,h},$1; st.global.b16 [$0],h; }"
    return code, "l,f,~{memory}", (Int64(address), value)


@asm(Uint32, pure=True)
def _max_abs(value):
    """The warp's largest |value|, as FP32 bits."""
    code = "{ .reg .b32 a; and.b32 a,$1,0x7fffffff; "
    code += "redux.sync.max.u32 $0,a,0xffffffff; }"
    return code, "=r,r", (float_bits(value),)


@asm(Float32, pure=True)
def _round_bf16(value):
    code = "{ .reg .b16 h,z; mov.b16 z,0; cvt.rn.bf16.f32 h,$1; mov.b32 $0,{z,h}; }"
    return code, "=f,f", (value,)


@asm(Float32, pure=True)
def _rsqrt(value):
    return "rsqrt.approx.f32 $0,$1;", "=f,f", (value,)


@cute.jit
def _pow2_scale(amax: Float32, floor: Float32):
    """(scale, inverse) of `amax / 448` rounded up to a power of two, as the
    stock indexer and KV cache writers compute them."""
    scale = cute.arch.fmax(amax, floor) * Float32(1.0 / FP8_MAX)
    bits = (Uint32(float_bits(scale)) + Uint32(0x7FFFFF)) & Uint32(0x7F800000)
    inverse = Float32(0.0)
    if bits != 0:
        inverse = bits_float(Uint32(254 << 23) - bits)
    return bits_float(bits), inverse


@cute.jit
def _mx_scale(amax: Float32):
    """(scale, inverse) of an MXFP8 block: FlashInfer's exponent rule."""
    bits = Uint32(float_bits(amax))
    e = Int32(bits >> 23)
    exponent = Int32(0)
    if e != 0:
        exponent = min(max(e - 8 + Int32(bits & 8388607 > 6291456), 0), 254)
    inverse = Float32(0.0)
    if exponent != 0:
        inverse = bits_float(Uint32(254 - exponent) << 23)
    return bits_float(Uint32(exponent) << 23), inverse


@cute.jit
def _clamp(value: Float32):
    return cute.arch.fmax(cute.arch.fmin(value, Float32(FP8_MAX)), Float32(-FP8_MAX))


def _pack4(values, inverse):
    return pack_fp8(tuple(_clamp(v * inverse) for v in values))


def _warp_sum(value):
    for shift in range(5):
        value = value + cute.arch.shuffle_sync_bfly(value, 1 << shift)
    return value


class _AttentionFront:
    """See the module docstring. `groups`: the (q, indexer head) group counts."""

    def __init__(self, k: int, split: int, groups: tuple[int, int], mx: bool):
        self.k, self.split, self.groups, self.mx = k, split, groups, mx
        self.cluster = 2 * split
        self.slice = k // split
        self.width = 1 if mx else 2  # bytes of a weight and of an activation
        # A warp holds the weights of `window` bytes of K at a time. The BF16 indexer
        # key has half the K a CTA: always one window.
        self.window = self.slice // HALVES
        self.steps = self.window // 32
        self.load = 2 if mx else 4  # weight words a lane loads at once
        assert self.window % (16 * self.load) == 0
        assert k % split == 0 and k % CHUNK == 0
        self.scale_words = (self.steps + 3) // 4  # of one weight row
        self.xq_row = self.slice * self.width
        self.stats = k // CHUNK  # LayerNorm partials of a row
        self.smem = MAX_ROWS * (self.xq_row + HALVES * GROUP * 4)
        # LayerNorm partials, and the head weight's partial a warp and a CTA.
        self.smem += MAX_ROWS * (self.stats * 8 + (WARPS + 1) * 4)
        if mx:
            self.blocks = self.slice // BLOCK
            self.smem += MAX_ROWS * self.blocks * 4

    @cute.jit
    def __call__(
        self, args, clusters: Int32, st: cuda.CUstream,
    ):  # fmt: skip
        self.kernel(args, clusters).launch(
            grid=(clusters * self.cluster, 1, 1), block=(THREADS, 1, 1),
            cluster=(self.cluster, 1, 1), smem=self.smem + 256, stream=st,
            use_pdl=True,
        )  # fmt: skip

    @cute.kernel
    def kernel(self, args, clusters: Int32):
        a = dict(zip(ARGS, args))
        rows = a["rows"]
        smem = cutlass.memory.SmemAllocator()
        array = lambda n: Uint32(
            smem.allocate_array(Uint32, n, byte_alignment=16).toint()
        )
        xq = array(MAX_ROWS * self.xq_row // 4)
        partial = array(HALVES * MAX_ROWS * GROUP)
        stats = array(MAX_ROWS * self.stats * 2)
        head_sum = array((WARPS + 1) * MAX_ROWS)
        x_scale = Uint32(0)
        if cutlass.const_expr(self.mx):
            x_scale = array(MAX_ROWS * self.blocks)

        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        cta, _, _ = cute.arch.block_idx()
        rank = cta % self.cluster
        group = cta // self.cluster * 2 + rank // self.split
        piece = rank % self.split
        tile, half = warp // HALVES, warp % HALVES
        g, q = lane // 4, lane % 4
        weights = cute.make_rmem_tensor(cute.make_layout((self.steps * 4,)), Uint32)
        w_scale = cute.make_rmem_tensor(
            cute.make_layout((2 * self.scale_words,)), Uint32
        )
        w_scale.fill(0)
        head_words: cutlass.Constexpr = -(-self.slice // (2 * THREADS))
        head_weight = cute.make_rmem_tensor(cute.make_layout((head_words,)), Uint32)
        head_weight.fill(0)
        nq, heads = self.groups
        is_key = Int32(cta // self.cluster == clusters - 1)
        head = group - (nq + 4)
        is_query = Int32((is_key == 0) & (head >= 0))
        base, first_row = a["w"], Int64(group) * GROUP
        k0, stride = Int64(piece * self.xq_row), Int64(self.k * self.width)
        if is_query != 0:
            base, first_row = a["wq"], Int64(head) * GROUP
        if is_key != 0:
            base, first_row = a["wk"], Int64(0)
            k0, stride = Int64(rank * self.slice), Int64(self.k * 2)
        row = first_row + tile * 16 + g
        source = base + row * stride + k0 + half * self.half_bytes(is_key)
        self.load_weights(weights, source + q * self.load * 4, stride)
        if cutlass.const_expr(self.mx):
            if is_key == 0:
                scales = a["ws"]
                if is_query != 0:
                    scales = a["wq_scale"]
                for h in cutlass.range_constexpr(2):
                    at = (row + h * 8) * self.cluster + piece * HALVES + half
                    for i in cutlass.range_constexpr(self.scale_words):
                        w_scale[h * self.scale_words + i] = load_words(
                            scales + (at * self.scale_words + i) * 4, count=1
                        )[0]
        elif is_key == 0:
            for h in cutlass.range_constexpr(2):
                lines: cutlass.Constexpr = -(-self.window // 128)
                for i in cutlass.range_constexpr(lines):
                    if i % 4 == q:
                        _prefetch(source + h * 8 * stride + self.window + i * 128)
        if is_query != 0:
            at = Int64(GROUP + head) * self.k + piece * self.slice
            for i in cutlass.range_constexpr(head_words):
                k = (i * THREADS + tid) * 2
                if k < self.slice:
                    head_weight[i] = _weight_words(a["wk"] + (at + k) * 2, 1)[0]

        cute.arch.cluster_arrive_relaxed()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        if is_query != 0:
            for t in cutlass.range(head * self.split + piece, rows, heads * self.split):
                row = a["topk"] + Int64(t) * a["topk_stride"]
                for i in cutlass.range(tid, a["topk_tokens"] // 4, THREADS):
                    store_words(row + i * 16, (Uint32(0xFFFFFFFF),) * 4)
            self.row_stats(a["x"], stats, rows, warp, lane)
            self.head_dot(
                a["x"] + Int64(piece * self.slice) * 2, head_weight,
                head_sum, rows, tid, warp, lane,
            )  # fmt: skip
            cute.arch.sync_threads()
        if (is_key == 0) & (Int32(self.mx) | is_query):
            self.quantize(a, xq, x_scale, stats, is_query, piece, rows, warp, lane)
        else:
            at, chunks = a["x"] + Int64(piece * self.slice) * 2, self.slice // 8
            if is_key != 0:
                at, chunks = a["x"] + Int64(rank * self.slice), self.slice // 16
            for i in cutlass.range(tid, rows * chunks, THREADS):
                t, c = i // chunks, i % chunks
                got = load_words(
                    at + Int64(t) * self.k * 2 + c * 16, count=4, mutable=True
                )
                store_words(xq + t * self.xq_row + c * 16, got, shared=True)
        if (is_query != 0) & (tid < rows):
            total = Float32(0.0)
            for w in cutlass.range_constexpr(WARPS):
                total = total + _shared_f32(head_sum + (w * MAX_ROWS + tid) * 4)[0]
            _store_shared_f32(head_sum + (WARPS * MAX_ROWS + tid) * 4, total)
        cute.arch.sync_threads()

        tiles = (rows + 7) // 8
        xq = xq + half * self.half_bytes(is_key) + q * self.load * 4
        for n in cutlass.range(tiles):
            if is_key == 0:
                self.multiply(
                    weights, w_scale, xq, x_scale, partial, rows, n, tile, half, g, q,
                    self.mx,
                )  # fmt: skip
            else:
                self.multiply(
                    weights, w_scale, xq, x_scale, partial, rows, n, tile, half, g, q,
                    False,
                )  # fmt: skip
        if (is_key == 0) & Int32(not self.mx):
            self.load_weights(weights, source + self.window + q * self.load * 4, stride)
            for n in cutlass.range(tiles):
                self.multiply(
                    weights, w_scale, xq + self.window, x_scale, partial, rows, n,
                    tile, half, g, q, False, add=True,
                )  # fmt: skip
        cute.arch.cluster_wait()  # every peer has started: its DSMEM is mapped
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()  # and every partial is complete

        if is_key == 0:
            first = rank - piece
            owned = (rows - piece + self.split - 1) // self.split
            for j in cutlass.range(warp, owned, WARPS):
                t = piece + j * self.split
                values = self.collect(partial, first, self.split, t, lane)
                self.epilogue(
                    a, values, group, t, lane, head, is_query, head_sum, first
                )
        else:
            owned = (rows - rank + self.cluster - 1) // self.cluster
            for j in cutlass.range(warp, owned, WARPS):
                t = rank + j * self.cluster
                values = self.collect(partial, Int32(0), self.cluster, t, lane)
                self.store_key(a, values, t, lane)
        # Keep this CTA's partials alive until the cluster has read them.
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()

    def half_bytes(self, is_key):
        """Bytes of a CTA's K slice that a warp multiplies."""
        if self.mx:
            return self.window
        return Int32(self.window) * (2 - is_key)

    def load_weights(self, weights, source, stride):
        """One window. The four lanes of a row split every `16 * load` bytes, and read
        the activations in the same K order."""
        for h in range(2):
            for i in range(0, self.steps * 2, self.load):
                got = _weight_words(source + h * 8 * stride + i * 16, self.load)
                for j in range(self.load):
                    weights[(i + j) * 2 + h] = got[j]

    @cute.jit
    def row_stats(self, x, stats, rows, warp, lane):
        """(sum, sum of squares) of every 512 values of each row."""
        for i in cutlass.range(warp, rows * self.stats, WARPS):
            values = self.load16(x + (Int64(i) * CHUNK + lane * 16) * 2)
            total = Float32(0.0)
            squares = Float32(0.0)
            for v in values:
                total = total + v
                squares = squares + v * v
            total, squares = _warp_sum(total), _warp_sum(squares)
            if lane == 0:
                _store_shared_f32(stats + i * 8, total)
                _store_shared_f32(stats + i * 8 + 4, squares)

    @cute.jit
    def head_dot(self, x, weight, head_sum, rows, tid, warp, lane):
        """The head-weight row's product with this CTA's K slice, a partial a warp."""
        words: cutlass.Constexpr = -(-self.slice // (2 * THREADS))
        for t in cutlass.range(rows):
            total = Float32(0.0)
            for i in cutlass.range_constexpr(words):
                k = min((i * THREADS + tid) * 2, self.slice - 2)
                word = load_words(
                    x + (Int64(t) * self.k + k) * 2, count=1, mutable=True
                )[0]
                total = fma_bf16(weight[i], word, total)
                total = fma_bf16(weight[i], word, total, high=True)
            total = _warp_sum(total)
            if lane == 0:
                _store_shared_f32(head_sum + (warp * MAX_ROWS + t) * 4, total)

    def load16(self, address):
        words = load_words(address, count=4, mutable=True)
        words += load_words(address + 16, count=4, mutable=True)
        return [v for word in words for v in unpack_bf16(word)]

    @cute.jit
    def quantize(self, a, xq, x_scale, stats, is_query, piece, rows, warp, lane):
        """This CTA's K slice of every row (of its LayerNorm for the indexer query),
        in MXFP8 for such weights: a lane pair quantizes one block."""
        chunks: cutlass.Constexpr = (self.slice + CHUNK - 1) // CHUNK
        for i in cutlass.range(warp, rows * chunks, WARPS):
            t = i // chunks
            k = i % chunks * CHUNK + lane * 16
            # Lanes past the slice repeat its last values, and store nothing.
            inside = Int32(k < self.slice)
            pos = piece * self.slice + min(k, self.slice - 16)
            loaded = self.load16(a["x"] + (Int64(t) * self.k + pos) * 2)
            values = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
            for v in cutlass.range_constexpr(16):
                values[v] = loaded[v]
            if is_query != 0:
                total = Float32(0.0)
                squares = Float32(0.0)
                for c in cutlass.range_constexpr(self.stats):
                    pair = _shared_f32(stats + (t * self.stats + c) * 8, 2)
                    total = total + pair[0]
                    squares = squares + pair[1]
                mean = total / Float32(self.k)
                var = squares / Float32(self.k) - mean * mean
                rstd = _rsqrt(var + a["q_eps"])
                gamma = self.load16(a["q_gamma"] + Int64(pos) * 2)
                beta = self.load16(a["q_beta"] + Int64(pos) * 2)
                for v in cutlass.range_constexpr(16):
                    values[v] = _round_bf16(
                        (values[v] - mean) * rstd * gamma[v] + beta[v]
                    )
            at = xq + (t * self.slice + k) * self.width
            if cutlass.const_expr(self.mx):
                amax = Float32(0.0)
                for v in cutlass.range_constexpr(16):
                    amax = cute.arch.fmax(amax, abs(values[v]))
                amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, 1))
                scale, inverse = _mx_scale(amax)
                words = tuple(
                    _pack4([values[4 * w + v] for v in range(4)], inverse)
                    for w in range(4)
                )
                if inside != 0:
                    store_words(at, words, shared=True)
                    if lane % 2 == 0:
                        _store_shared_f32(
                            x_scale + (t * self.blocks + k // BLOCK) * 4, scale
                        )
            elif inside != 0:
                words = tuple(
                    bf16x2(values[2 * w], values[2 * w + 1]) for w in range(8)
                )
                store_words(at, words[:4], shared=True)
                store_words(at + 16, words[4:], shared=True)

    def multiply(
        self, weights, w_scale, xq, x_scale, partial, rows, n, tile, half, g, q, mx,
        add=False,
    ):  # fmt: skip
        """Row tile `tile` x one window of K against activation rows 8n .. 8n + 7."""
        column = cutlass.min(n * 8 + g, rows - 1)
        source = xq + column * self.xq_row
        if mx:
            pair = [cutlass.min(n * 8 + 2 * q + c, rows - 1) for c in range(2)]
            scales = [
                x_scale + (pair[c] * self.blocks + half * self.steps) * 4
                for c in range(2)
            ]
        total = (Float32(0.0),) * 4
        for step in range(self.steps):
            i = step * 2 % self.load
            if i == 0:
                words = load_words(source + step * 32, count=self.load, shared=True)
            b = words[i : i + 2]
            a = tuple(weights[step * 4 + i] for i in range(4))
            if not mx:
                total = mma(a, b, total, bf16=True)
                continue
            acc = mma(a, b, (Float32(0.0),) * 4, fp8=True)
            xs = [_shared_f32(scales[c] + step * 4)[0] for c in range(2)]
            products = []
            for h in range(2):
                word = w_scale[h * self.scale_words + step // 4]
                exponent = (word >> (step % 4 * 8)) & 0xFF
                products += [bits_float(exponent << 23) * xs[c] for c in range(2)]
            total = tuple(t + v * p for t, v, p in zip(total, acc, products))
        self.store_partial(partial, total, n, tile, half, g, q, add)

    def store_partial(self, partial, total, n, tile, half, g, q, add):
        """FP32, `partial[half, row, column]`; `add`: to what is there."""
        for h in range(2):
            for c in range(2):
                t = n * 8 + 2 * q + c
                at = (half * MAX_ROWS + t) * GROUP + tile * 16 + h * 8 + g
                value = total[h * 2 + c]
                if add:
                    value = value + _shared_f32(partial + at * 4)[0]
                _store_shared_f32(partial + at * 4, value)

    def collect(self, partial, first, pieces, t, lane):
        """The lane's four columns of row `t`, summed over the K pieces."""
        total = None
        for piece in range(pieces):
            for half in range(HALVES):
                at = ((half * MAX_ROWS + t) * GROUP + lane * 4) * 4
                got = _shared_f32(_peer(partial + at, first + piece), 4, cluster=True)
                total = got if total is None else [x + y for x, y in zip(total, got)]
        return total

    @cute.jit
    def epilogue(self, a, values, group, t, lane, head, is_query, head_sum, first):
        words = (bf16x2(values[0], values[1]), bf16x2(values[2], values[3]))
        column = group * GROUP + lane * 4
        nq, _ = self.groups
        if group < nq:
            at = Int64(t) * nq * GROUP + column
            store_words(a["q"] + at * 2, words)
        else:
            rounded = [_round_bf16(v) for v in values]
            amax = Float32(0.0)
            for v in rounded:
                amax = cute.arch.fmax(amax, abs(v))
            amax = bits_float(_max_abs(amax))
            if is_query == 0:
                slot = _load_s64(a["slots"] + Int64(t) * 8)
                if slot >= 0:
                    part = group - nq
                    scale, inverse = _pow2_scale(amax, a["kv_floor"])
                    page = Int64(a["kv_page"])
                    row = a["kv"] + slot // page * a["kv_stride"]
                    row = row + slot % page * KV_ROW_BYTES
                    store_words(
                        row + part * GROUP + lane * 4,
                        (_pack4(rounded, inverse),),
                    )
                    if lane == 0:
                        store_words(
                            row + 4 * GROUP + part * 4,
                            (float_bits(scale),),
                        )
            else:
                scale, inverse = _pow2_scale(amax, a["q_floor"])
                padded = a["padded_heads"]
                index = Int64(t) * padded + head
                store_words(
                    a["iq"] + index * GROUP + lane * 4,
                    (_pack4(rounded, inverse),),
                )
                if lane == 0:
                    weight = Float32(0.0)
                    for piece in cutlass.range_constexpr(self.split):
                        at = head_sum + (WARPS * MAX_ROWS + t) * 4
                        weight = (
                            weight
                            + _shared_f32(_peer(at, first + piece), cluster=True)[0]
                        )
                    weight = _round_bf16(weight) * scale * a["weight_scale"]
                    _store_bf16(a["iw"] + index * 2, _round_bf16(weight))

    @cute.jit
    def store_key(self, a, values, t, lane):
        """LayerNorm, FP8 and the paged index cache write of row `t`'s key."""
        x = [_round_bf16(v) for v in values]
        slot = _load_s64(a["index_slots"] + Int64(t) * 8)
        if slot >= 0:
            mean = _warp_sum(x[0] + x[1] + x[2] + x[3]) * Float32(1.0 / KEY_DIM)
            d = [v - mean for v in x]
            var = _warp_sum(d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + d[3] * d[3])
            rstd = _rsqrt(var * Float32(1.0 / KEY_DIM) + a["k_eps"])
            at = Int64(lane) * 8
            gamma = load_words(a["k_gamma"] + at, count=2)
            beta = load_words(a["k_beta"] + at, count=2)
            gamma = [v for word in gamma for v in unpack_bf16(word)]
            beta = [v for word in beta for v in unpack_bf16(word)]
            y = [_round_bf16(d[i] * rstd * gamma[i] + beta[i]) for i in range(4)]
            amax = Float32(0.0)
            for v in y:
                amax = cute.arch.fmax(amax, abs(v))
            scale, inverse = _pow2_scale(bits_float(_max_abs(amax)), a["k_floor"])
            page = Int64(a["ik_page"])
            block = a["ik"] + slot // page * a["ik_stride"]
            offset = slot % page
            store_words(
                block + offset * KEY_DIM + lane * 4,
                (_pack4(y, inverse),),
            )
            if lane == 0:
                # Four UE8M0 copies of the scale (`pack_ue8m0_x4`).
                exponent = Uint32(float_bits(scale)) >> 23
                store_words(
                    block + page * KEY_DIM + offset * 4,
                    (exponent * Uint32(0x01010101),),
                )


ARGS = (
    "rows", "x", "w", "ws", "wq", "wq_scale", "wk", "q_gamma", "q_beta", "q_eps",
    "k_gamma", "k_beta", "k_eps", "q_floor", "k_floor", "kv_floor", "weight_scale",
    "padded_heads", "slots", "q", "kv", "kv_stride", "kv_page", "index_slots", "iq",
    "iw", "ik", "ik_stride", "ik_page", "topk", "topk_stride", "topk_tokens",
)  # fmt: skip
_FLOATS = {"q_eps", "k_eps", "q_floor", "k_floor", "kv_floor", "weight_scale"}
_INTS = {"rows", "padded_heads", "kv_page", "ik_page", "topk_tokens"}


def _arguments(values):
    kind = lambda n: Float32 if n in _FLOATS else Int32 if n in _INTS else Int64
    return tuple(
        kind(n)(v.data_ptr() if isinstance(v, torch.Tensor) else v)
        for n, v in ((n, values[n]) for n in ARGS)
    )


@cache
def _compiled(device: int, k: int, split: int, groups: tuple[int, int], mx: bool):
    """One kernel for every row count up to `MAX_ROWS`."""
    fake = _arguments(dict.fromkeys(ARGS, 1))
    with torch.accelerator.device_index(device):
        return cute.compile(
            _AttentionFront(k, split, groups, mx), fake, Int32(1), make_fake_stream()
        )


def choose_split(k: int) -> int:
    """CTAs a group: slices whose MXFP8 weights fit the registers."""
    return next(s for s in (1, 2, 3, 4) if k % s == 0 and k // s <= 1408)


def group_scales(scale: torch.Tensor, split: int) -> torch.Tensor:
    """[rows, K / 32] UE8M0 weight scales as [rows, 2 split, words] with every
    K half's bytes padded to whole words."""
    rows, blocks = scale.shape
    half = blocks // (split * HALVES)
    out = scale.new_zeros(rows, split * HALVES, (half + 3) // 4 * 4)
    out[..., :half] = scale.reshape(rows, split * HALVES, half)
    return out.contiguous()


def unswizzle_scale(scale: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """Inverse of `swizzle_mxfp8_scale`: [rows, K / 32]."""
    tiles, k_tiles = (rows + 127) // 128, (k + 127) // 128
    scale = scale.view(tiles, k_tiles, 32, 4, 4).transpose(1, 3)
    return scale.reshape(tiles * 128, k_tiles * 4)[:rows, : k // BLOCK].contiguous()


class Weight(nn.Module):
    """Row-major weight [rows, K]: BF16, or MXFP8 with this module's scale layout. The
    values stay the stock layer's; `scale` is its `swizzle_mxfp8_scale` layout."""

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor | None = None):
        super().__init__()
        self.mx = scale is not None
        assert weight.dtype == (torch.float8_e4m3fn if self.mx else torch.bfloat16)
        assert weight.is_contiguous() and weight.shape[0] % GROUP == 0
        self.rows, self.k = weight.shape
        self.split = choose_split(self.k)
        self.weight = weight
        self.stock_scale = scale
        self.scale = 0
        self.process_weights_after_loading()

    @classmethod
    def of(cls, linear: nn.Module) -> "Weight":
        """The weight of a stock BF16 or `flashinfer_cutedsl` MXFP8 layer."""
        weight = linear.weight.data
        if weight.dtype == torch.bfloat16:
            return cls(weight)
        return cls(weight.t(), linear.weight_scale.data)

    def process_weights_after_loading(self) -> None:
        if self.mx:
            scale = unswizzle_scale(self.stock_scale, self.rows, self.k)
            refill_derived(self, "scale", group_scales(scale, self.split))


class AttentionFront(nn.Module):
    """The sparse MQA layer's projections, norms, quantization and cache writes.

    `wk` is the BF16 [128 + heads, K] indexer key and head-weight projection;
    norms are (weight, bias, eps)."""

    def __init__(
        self, qkv: Weight, wq_b: Weight, wk: torch.Tensor, q_norm, k_norm, *,
        padded_heads: int, weight_scale: float, q_floor: float, k_floor: float,
        kv_floor: float,
    ):  # fmt: skip
        super().__init__()
        self.heads = wq_b.rows // GROUP
        self.shape = (qkv.rows // GROUP - 4, self.heads)
        assert (
            qkv.k == wq_b.k == wk.shape[1]
            and qkv.mx == wq_b.mx
            and wk.shape[0] == GROUP + self.heads
        )
        assert wk.dtype == torch.bfloat16 and wk.is_contiguous()
        self.qkv, self.wq_b = qkv, wq_b
        self.static = dict(
            w=qkv.weight, ws=qkv.scale, wq=wq_b.weight, wq_scale=wq_b.scale, wk=wk,
            q_gamma=q_norm[0], q_beta=q_norm[1], q_eps=q_norm[2],
            k_gamma=k_norm[0], k_beta=k_norm[1], k_eps=k_norm[2],
            q_floor=q_floor, k_floor=k_floor, kv_floor=448.0 * kv_floor,
            weight_scale=weight_scale, padded_heads=padded_heads,
        )  # fmt: skip
        self.clusters = (sum(self.shape) + 4) // 2 + 1
        assert sum(self.shape) % 2 == 0

    def _kernel(self):
        w = self.qkv
        return _compiled(w.weight.device.index, w.k, w.split, self.shape, w.mx)

    def supports(self, rows: int) -> bool:
        return 1 <= rows <= MAX_ROWS

    def prepare(self) -> None:
        self._kernel()

    def forward(
        self, x, slots, q, kv_cache, index_slots, index_q, index_weights, index_cache,
        topk,
    ):  # fmt: skip
        """`q` [M, heads, 256] BF16; `kv_cache` [blocks, N, 528] and `index_cache`
        [blocks, N, 132] bytes with the int64 slots of the rows in each; `index_q`
        [M, padded, 128] FP8 and `index_weights` [M, padded] BF16, of which only the
        real heads are written; `topk` [M, k] int32, cleared to -1."""
        assert x.dtype == index_weights.dtype == torch.bfloat16 and x.is_contiguous()
        assert self.supports(x.shape[0]) and x.shape[1] == self.qkv.k
        assert q.is_contiguous() and index_q.is_contiguous()
        for s in (slots, index_slots):
            assert s.dtype == torch.int64 and s.is_contiguous()
            assert s.shape[0] >= x.shape[0]
        assert topk.dtype == torch.int32 and topk.shape[1] % 4 == 0
        args = dict(
            self.static, rows=x.shape[0], x=x, slots=slots, q=q,
            kv=kv_cache, kv_stride=kv_cache.stride(0), kv_page=kv_cache.shape[1],
            index_slots=index_slots, iq=index_q, iw=index_weights,
            ik=index_cache, ik_stride=index_cache.stride(0),
            ik_page=index_cache.shape[1],
            topk=topk, topk_stride=topk.stride(0) * 4, topk_tokens=topk.shape[1],
        )  # fmt: skip
        self._kernel()(_arguments(args), Int32(self.clusters), stream(x.device))
