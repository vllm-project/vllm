# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4's `W_UK` absorption at decode rows in one kernel, in place of the
stock `torch.bmm`, in either query form the sparse MLA decode reads:

* FP8 MQA query (FlashInfer sparse MLA; e.g. `fp8_e4m3` KV), also in place of
  `fused_q`'s MQA half:

      mqa[t, h, :512] = e4m3(bf16(q_nope[t, h] @ W_UK_T[h]) * (1 / q_scale))
      mqa[t, h, 512:] = e4m3(RoPE(q_pe[t, h]) * (1 / q_scale))

* BF16 head-padded query (FlashMLA sparse; e.g. `nvfp4_ds_mla` KV), whose
  RoPE half `fused_q_into` writes beside it (`absorb`):

      query[t, h, :512] = bf16(q_nope[t, h] @ W_UK_T[h])

Bit for bit the stock outputs: each product sums its 12 16-wide k-steps in
ascending order into one FP32 accumulator from 0 (the BMM's order) and is
rounded to BF16; the FP8 form scales that BF16 value, and its RoPE is
`fused_q`'s (interleaved pairs; x0 cos - x1 sin with x1 sin rounded, the rest
fused; x1 cos + x0 sin with x0 sin rounded; then the scale).

A CTA owns (head, `cols` latent columns, `row_tile` rows). Before the PDL
wait it starts copying its BF16 `W_UK_T[h]` slice (192 x `cols`, the stock
weight as stored) into shared memory; after the wait it copies the rows'
q_nope (rows past the step's are zeros), each warp loads its columns' weight
fragments into registers, and the warps run BF16 mma.sync m16n8k16 (A = query
rows by ldmatrix). Outputs are staged in shared memory and stored 16 bytes at
a time. In the FP8 form each CTA of a head also writes its own `cols / 8`
dims of the RoPE half.

Rows each form is dispatched at: `config.max_rows` "uk_mqa" (the FP8 query,
default and most `MAX_ROWS`) and "uk_mqa_absorb" (the BF16 product, default
and most `ABSORB_ROWS`); `torch.bmm` above.
"""

from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32

from vllm.logger import init_logger

from .sm103.primitives import ptx_core as ptx

logger = init_logger(__name__)

NOPE, RANK, ROPE = 192, 512, 64
MQA_DIM = RANK + ROPE
# Shared bytes per staged q_nope row: 16 bytes of padding keep ldmatrix's
# eight rows on distinct banks.
Q_ROW = NOPE * 2 + 16


@ptx.ptx_op()
def _cp_async16(dst, src):
    return "cp.async.cg.shared.global [$0], [$1], 16;", "r,l", (dst, src)


@ptx.ptx_op()
def _cp_async16_or_zero(dst, src, live):
    """16 bytes from `src`, or (not `live`) zeros without reading `src`."""
    code = "{ .reg .pred p; .reg .b32 n; setp.ne.b32 p, $2, 0; selp.b32 n, 16, 0, p; "
    code += "cp.async.cg.shared.global [$0], [$1], 16, n; }"
    return code, "r,l,r", (dst, src, Int32(live))


@ptx.ptx_op()
def _cp_async_commit():
    return "cp.async.commit_group;", "", ()


@ptx.ptx_op()
def _cp_async_wait_all():
    return "cp.async.wait_group 0;", "", ()


@ptx.ptx_op()
def _cp_async_wait_prior():
    """Every committed group but the latest has landed."""
    return "cp.async.wait_group 1;", "", ()


@ptx.ptx_op(Int64)
def _ld_s64_if(addr, pred):
    code = "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b64 $0, 0; "
    code += "@p ld.global.s64 $0, [$1]; }"
    return code, "=l,l,r", (addr, Int32(pred))


@ptx.ptx_op((Uint32, Uint32))
def _ld_v2_if(addr, pred):
    code = "{ .reg .pred p; setp.ne.b32 p, $3, 0; mov.b32 $0, 0; mov.b32 $1, 0; "
    code += "@p ld.global.v2.u32 {$0, $1}, [$2]; }"
    return code, "=r,=r,l,r", (addr, Int32(pred))


@ptx.ptx_op(Uint32)
def _ld_b32_if(addr, pred):
    code = "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0; "
    code += "@p ld.global.b32 $0, [$1]; }"
    return code, "=r,l,r", (addr, Int32(pred))


@ptx.ptx_op(cutlass.Uint16)
def _ld_b16_if(addr, pred):
    code = "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b16 $0, 0; "
    code += "@p ld.global.b16 $0, [$1]; }"
    return code, "=h,l,r", (addr, Int32(pred))


@ptx.ptx_op()
def _st_words_if(addr, words, pred):
    n = len(words)
    vec = f".v{n}" if n > 1 else ""
    regs = ", ".join(f"${i + 1}" for i in range(n))
    regs = "{" + regs + "}" if n > 1 else regs
    code = f"{{ .reg .pred p; setp.ne.b32 p, ${n + 1}, 0; "
    code += f"@p st.global{vec}.b32 [$0], {regs}; }}"
    return code, "l" + ",r" * n + ",r", (addr, *[Uint32(w) for w in words], Int32(pred))


class UkMqaKernel:
    """See the module docstring. Each of the `warps` warps owns `cols / warps`
    columns (16 or 32) of the CTA's slice for all `row_tile` rows, `group`
    16-row MMA tiles at a time; its weight fragments are loaded into registers
    before the PDL wait. Call arguments: `q` (BF16 q_b output, nope then rope
    per head) with its token and head strides (elements), `w` (BF16 `W_UK_T`
    [heads, 192, 512], contiguous), `positions` (int64), the RoPE cos | sin
    cache [*, 64] (FP32 or BF16) and its row stride (elements), `q_scale` (FP32
    device scalar), `out` (E4M3 [rows, heads, 576]) and its token stride
    (bytes), `rows`, `heads`, then the stream."""

    def __init__(
        self,
        cols: int,
        row_tile: int,
        warps: int,
        group: int,
        rope_fp32: bool,
        bf16_out: bool = False,
    ):
        assert cols in (32, 64, 128) and row_tile % 16 == 0
        self.cols, self.row_tile, self.warps = cols, row_tile, warps
        self.warp_cols = cols // warps
        assert self.warp_cols * warps == cols and self.warp_cols in (16, 32)
        self.n_tiles = self.warp_cols // 8
        self.m_tiles = row_tile // 16
        assert self.m_tiles % group == 0
        self.group = group
        self.threads = 32 * warps
        self.blocks = RANK // cols  # CTAs per head and row tile
        self.pairs = ROPE // 2 // self.blocks  # RoPE pairs per CTA
        self.rope_iters = -(-row_tile // self.threads)
        self.chunks = cols // 8  # 16-byte chunks per weight row
        self.w_row = cols * 2
        # BF16 output (`bf16_out`): the BMM's product alone, unscaled, into a
        # BF16 [rows, heads, >= 512] query (no RoPE half).
        self.bf16_out = bf16_out
        self.out_bytes = 2 if bf16_out else 1
        self.o_row = cols * self.out_bytes + 16
        self.off_q = NOPE * self.w_row
        self.off_o = self.off_q + row_tile * Q_ROW
        self.smem = self.off_o + row_tile * self.o_row
        self.rope_fp32 = rope_fp32

    def _swizzle(self, k, chunk):
        """Physical 16-byte chunk of weight row `k`'s `chunk`: ldmatrix.trans's
        eight consecutive rows land on distinct banks."""
        if cutlass.const_expr(self.chunks >= 8):
            return chunk ^ (k & 7)
        return chunk ^ ((k >> 1) & 3)

    @cute.jit
    def __call__(
        self,
        q: Int64,
        q_token_stride: Int64,
        q_head_stride: Int64,
        w: Int64,
        positions: Int64,
        rope: Int64,
        rope_stride: Int64,
        q_scale: Int64,
        out: Int64,
        out_stride: Int64,
        out_head_stride: Int64,
        rows: Int32,
        heads: Int32,
        stream: cuda.CUstream,
    ):
        tiles = (rows + self.row_tile - 1) // self.row_tile
        self.kernel(
            q, q_token_stride, q_head_stride, w, positions, rope, rope_stride,
            q_scale, out, out_stride, out_head_stride, rows,
        ).launch(
            grid=[heads * self.blocks, tiles, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=True,
        )  # fmt: skip

    @cute.kernel
    def kernel(
        self,
        q: Int64,
        q_token_stride: Int64,
        q_head_stride: Int64,
        w: Int64,
        positions: Int64,
        rope: Int64,
        rope_stride: Int64,
        q_scale: Int64,
        out: Int64,
        out_stride: Int64,
        out_head_stride: Int64,
        rows: Int32,
    ):
        tid_, _, _ = cute.arch.thread_idx()
        cta_x, cta_y, _ = cute.arch.block_idx()
        tid = Int32(tid_)
        head = Int32(cta_x) // self.blocks
        block = Int32(cta_x) % self.blocks
        row0 = Int32(cta_y) * self.row_tile
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(
            cutlass.Uint8, cute.make_layout(self.smem), byte_alignment=1024
        )
        base = ptx.shared_address(buf.iterator)
        w_s = base
        q_s = base + self.off_q
        o_s = base + self.off_o
        warp = tid // 32
        lane = tid % 32
        g = lane // 4
        t = lane % 4
        lr = lane & 7
        lj = lane >> 3

        # The weight slice is static: its copy into shared memory starts before
        # the PDL wait; this warp's columns go into registers once it lands
        # (beside the query rows' copy). B fragments of k-step s and column
        # pair p: ldmatrix.trans of rows k = 16 s + lr + 8 (lj & 1) at chunk
        # c0 + 2 p + (lj >> 1) (the swizzle depends on lr only).
        w_src = w + (Int64(head) * NOPE * RANK + block * self.cols) * 2
        for i0 in cutlass.range_constexpr(0, NOPE * self.chunks, self.threads):
            i = tid + i0
            if i < NOPE * self.chunks:
                k = i // self.chunks
                c = i % self.chunks
                _cp_async16(
                    w_s + k * self.w_row + self._swizzle(k, c) * 16,
                    w_src + (Int64(k) * RANK + c * 8) * 2,
                )
        _cp_async_commit()
        inv_qs = Float32(1.0)  # BF16 output: unscaled
        if cutlass.const_expr(not self.bf16_out):
            inv_qs = ptx.rcp_rn(ptx.ld_global_nc_f32(q_scale))

        ptx.pdl_wait()
        ptx.pdl_launch_dependents()

        # This tile's q_nope rows; rows past `rows` are zeros (each output row
        # reads only its own query row, and theirs are not stored).
        q_head = q + Int64(head) * q_head_stride * 2
        for i0 in cutlass.range_constexpr(0, self.row_tile * 24, self.threads):
            i = tid + i0
            if i < self.row_tile * 24:
                r = i // 24
                c = i % 24
                row = cutlass.min(row0 + r, rows - 1)
                _cp_async16_or_zero(
                    q_s + r * Q_ROW + c * 16,
                    q_head + Int64(row) * q_token_stride * 2 + c * 16,
                    row0 + r < rows,
                )
        _cp_async_commit()

        # RoPE half (thread r: rows row0 + r + j * threads, pairs [pair0,
        # pair0 + pairs)): positions and q_pe now, cos / sin once the
        # positions land, the products after the MMA.
        ropes = []
        for j in cutlass.range_constexpr(0 if self.bf16_out else self.rope_iters):
            local = tid + j * self.threads
            rope_row = cutlass.min(row0 + local, rows - 1)
            when = (local < self.row_tile) & (row0 + local < rows)
            pos = _ld_s64_if(positions + Int64(rope_row) * 8, when)
            q_pe = self.load_q_pe(q_head, q_token_stride, rope_row, block, when)
            ropes.append((row0 + local, when, pos, q_pe))

        _cp_async_wait_prior()
        ptx.sync_threads()
        kr = lr + 8 * (lj & 1)
        c0 = warp * self.n_tiles
        b_addr = [
            w_s + kr * self.w_row + self._swizzle(kr, c0 + 2 * p + (lj >> 1)) * 16
            for p in range(self.n_tiles // 2)
        ]
        wf = [
            [
                ptx.ldmatrix_x4(b_addr[p] + s * 16 * self.w_row, trans=True)
                for p in range(self.n_tiles // 2)
            ]
            for s in range(NOPE // 16)
        ]
        _cp_async_wait_all()
        ptx.sync_threads()
        cos_sin = [
            self.load_cos_sin(rope, rope_stride, pos, block, when)
            for _, when, pos, _ in ropes
        ]

        # A fragments of row tile i, k-step s: ldmatrix of rows 16 i + lr +
        # 8 (lj & 1) at k chunk 2 s + (lj >> 1). Each output sums its 12
        # k-steps in ascending order from 0 (the BMM's bits).
        a_base = q_s + (lr + 8 * (lj & 1)) * Q_ROW + (lj >> 1) * 16
        zero = Float32(0.0)
        for i0 in cutlass.range_constexpr(0, self.m_tiles, self.group):
            acc = [
                [(zero, zero, zero, zero) for _ in range(self.n_tiles)]
                for _ in range(self.group)
            ]
            for s in cutlass.range_constexpr(NOPE // 16):
                a = [
                    ptx.ldmatrix_x4(a_base + (i0 + i) * 16 * Q_ROW + s * 32)
                    for i in range(self.group)
                ]
                for p in cutlass.range_constexpr(self.n_tiles // 2):
                    b = wf[s][p]
                    for i in cutlass.range_constexpr(self.group):
                        acc[i][2 * p] = ptx.mma_m16n8k16_bf16(
                            a[i], (b[0], b[1]), acc[i][2 * p]
                        )
                        acc[i][2 * p + 1] = ptx.mma_m16n8k16_bf16(
                            a[i], (b[2], b[3]), acc[i][2 * p + 1]
                        )
            # The BMM's BF16 output (scaled, as E4M3 pairs, for the FP8 query)
            # into shared memory.
            for i in cutlass.range_constexpr(self.group):
                for n in cutlass.range_constexpr(self.n_tiles):
                    for h in cutlass.range_constexpr(2):
                        row = (i0 + i) * 16 + g + 8 * h
                        col = (c0 + n) * 8 + 2 * t
                        at = o_s + row * self.o_row + col * self.out_bytes
                        lo, hi = acc[i][n][2 * h], acc[i][n][2 * h + 1]
                        if cutlass.const_expr(self.bf16_out):
                            ptx.st_shared_u32(at, ptx.cvt_rn_bf16x2_f32(lo, hi))
                        else:
                            lo = ptx.bf16_to_f32(ptx.cvt_rn_bf16_f32(lo))
                            hi = ptx.bf16_to_f32(ptx.cvt_rn_bf16_f32(hi))
                            pair = ptx.cvt_rn_satfinite_e4m3x2_f32(
                                ptx.mul_rn(lo, inv_qs), ptx.mul_rn(hi, inv_qs)
                            )
                            ptx.st_shared_b16(at, pair)
        for j in cutlass.range_constexpr(len(ropes)):
            row, when, _, q_pe = ropes[j]
            self.store_rope(
                out, out_stride, out_head_stride, head, block, row, q_pe,
                cos_sin[j], inv_qs, when,
            )  # fmt: skip
        ptx.sync_threads()
        per_row = self.cols * self.out_bytes // 16
        out_head = out + (Int64(head) * out_head_stride + block * self.cols) * (
            self.out_bytes
        )
        for i0 in cutlass.range_constexpr(0, self.row_tile * per_row, self.threads):
            i = tid + i0
            if i < self.row_tile * per_row:
                r = i // per_row
                c = i % per_row
                if row0 + r < rows:
                    words = ptx.ld_shared_v4(o_s + r * self.o_row + c * 16)
                    ptx.st_global_v4(
                        out_head
                        + Int64(row0 + r) * out_stride * self.out_bytes
                        + c * 16,
                        words,
                    )

    @cute.jit
    def load_q_pe(self, q_head: Int64, q_token_stride: Int64, row: Int32, block, when):
        """The BF16 pairs (one word each) of row `row`'s q_pe this CTA ropes."""
        src = q_head + (Int64(row) * q_token_stride + NOPE + 2 * block * self.pairs) * 2
        words = []
        for v in cutlass.range_constexpr(0, self.pairs, 4):
            if cutlass.const_expr(self.pairs - v >= 4):
                words.extend(ptx.ld_global_v4_if(src + v * 4, when))
            else:
                words.extend(_ld_v2_if(src + v * 4, when))
        return words

    @cute.jit
    def load_cos_sin(self, rope: Int64, rope_stride: Int64, pos: Int64, block, when):
        cache = rope + pos * rope_stride * (4 if self.rope_fp32 else 2)
        pair0 = block * self.pairs
        return [
            (
                self.rope_value(cache, pair0 + p, when),
                self.rope_value(cache, ROPE // 2 + pair0 + p, when),
            )
            for p in range(self.pairs)
        ]

    @cute.jit
    def store_rope(
        self,
        out: Int64,
        out_stride: Int64,
        out_head_stride: Int64,
        head: Int32,
        block: Int32,
        row: Int32,
        q_pe,
        cos_sin,
        inv_qs: Float32,
        when,
    ):
        codes = []
        for p in cutlass.range_constexpr(self.pairs):
            c, s = cos_sin[p]
            x0, x1 = ptx.bf16x2_to_f32x2(q_pe[p])
            even = ptx.fma_rn(x0, c, ptx.neg_f32(ptx.mul_rn(x1, s)))
            odd = ptx.fma_rn(x1, c, ptx.mul_rn(x0, s))
            codes.append(
                Uint32(
                    ptx.cvt_rn_satfinite_e4m3x2_f32(
                        ptx.mul_rn(even, inv_qs), ptx.mul_rn(odd, inv_qs)
                    )
                )
            )
        packed = [
            codes[2 * i] | (codes[2 * i + 1] << Uint32(16))
            for i in range(self.pairs // 2)
        ]
        element = (
            Int64(row) * out_stride + Int64(head) * out_head_stride + RANK
        ) + block * self.pairs * 2
        dst = out + element * self.out_bytes
        for v in cutlass.range_constexpr(0, len(packed), 4):
            _st_words_if(dst + v * 4, tuple(packed[v : v + 4]), when)

    @cute.jit
    def rope_value(self, cache: Int64, col: Int32, when) -> Float32:
        value = Float32(0.0)
        if cutlass.const_expr(self.rope_fp32):
            value = ptx.bits_f32(_ld_b32_if(cache + Int64(col) * 4, when))
        else:
            value = ptx.bf16_to_f32(_ld_b16_if(cache + Int64(col) * 2, when))
        return value


# (cols, row tile, warps, row tiles per MMA group) by the most rows they serve,
# swept on GB300 at TP8 per-rank shapes (8 heads; CUDA graph, L2 flushed).
TACTICS: list[tuple[int, tuple[int, int, int, int]]] = [
    (64, (64, 16, 4, 1)),
    (128, (128, 32, 8, 2)),
]
# The FP8 MQA query beats the stock bmm + `fused_q` at every row count up to
# MAX_ROWS; the BF16 product into the head-padded query (where the RoPE half
# already runs beside it) beats the stock bmm up to ABSORB_ROWS.
MAX_ROWS = 128
ABSORB_ROWS = 64
_compiled: dict[tuple, Any] = {}


def _example_args() -> tuple:
    z = Int64(0)
    return (z,) * 11 + (Int32(1), Int32(1), cuda.CUstream(0))


def _get(tactic: tuple[int, int, int, int], rope_fp32: bool, bf16_out: bool = False):
    key = (*tactic, rope_fp32, bf16_out)
    compiled = _compiled.get(key)
    if compiled is None:
        kernel = UkMqaKernel(*tactic, rope_fp32=rope_fp32, bf16_out=bf16_out)
        compiled = _compiled[key] = cute.compile(kernel, *_example_args())
    return compiled


def tactic(rows: int) -> tuple[int, int, int, int]:
    return next(t for most, t in TACTICS if rows <= most)


def supported(q: torch.Tensor, w_uk_t: torch.Tensor, rope_cache: torch.Tensor) -> bool:
    """For `q` [rows, heads, 256] (BF16 q_b output) and `W_UK_T` [heads,
    192, 512]."""
    heads = q.shape[1]
    return (
        heads % 4 == 0  # the stock `fused_q`'s CuTe DSL form, whose RoPE this is
        and q.dtype == torch.bfloat16
        and q.dim() == 3
        and q.shape[2] == NOPE + ROPE
        and q.stride(2) == 1
        and q.stride(0) % 8 == 0
        and q.stride(1) % 8 == 0
        and q.data_ptr() % 16 == 0
        and 1 <= q.shape[0] <= MAX_ROWS
        and w_uk_t.dtype == torch.bfloat16
        and tuple(w_uk_t.shape) == (heads, NOPE, RANK)
        and w_uk_t.is_contiguous()
        and w_uk_t.data_ptr() % 16 == 0
        and rope_cache.dtype in (torch.float32, torch.bfloat16)
        and rope_cache.dim() == 2
        and rope_cache.shape[1] == ROPE
        and rope_cache.stride(1) == 1
    )


def uk_mqa(
    q: torch.Tensor,
    w_uk_t: torch.Tensor,
    positions: torch.Tensor,
    rope_cache: torch.Tensor,
    q_scale: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """The FP8 MQA query [rows, heads, 576] of `q` [rows, heads, 256]."""
    rows, heads = q.shape[:2]
    if out is None:
        out = torch.empty(
            rows, heads, MQA_DIM, dtype=torch.float8_e4m3fn, device=q.device
        )
    assert out.is_contiguous() and out.shape == (rows, heads, MQA_DIM)
    pos = positions[:rows]
    if pos.dtype != torch.int64 or not pos.is_contiguous():
        pos = pos.to(torch.int64).contiguous()
    assert q_scale.dtype == torch.float32 and q_scale.numel() == 1
    fn = _get(tactic(rows), rope_cache.dtype == torch.float32)
    fn(
        Int64(q.data_ptr()),
        Int64(q.stride(0)),
        Int64(q.stride(1)),
        Int64(w_uk_t.data_ptr()),
        Int64(pos.data_ptr()),
        Int64(rope_cache.data_ptr()),
        Int64(rope_cache.stride(0)),
        Int64(q_scale.data_ptr()),
        Int64(out.data_ptr()),
        Int64(out.stride(0)),
        Int64(MQA_DIM),
        Int32(rows),
        Int32(heads),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    return out


def absorb_supported(
    q_nope: torch.Tensor, w_uk_t: torch.Tensor, out: torch.Tensor
) -> bool:
    """For `q_nope` [rows, heads, 192] and `out` [rows, heads, 512] (BF16
    views with unit last strides, e.g. slices of the q_b output and of the
    head-padded query) and `W_UK_T` [heads, 192, 512]."""
    rows, heads = q_nope.shape[:2]
    return (
        q_nope.dtype == torch.bfloat16
        and q_nope.dim() == 3
        and q_nope.shape[2] == NOPE
        and q_nope.stride(2) == 1
        and q_nope.stride(0) % 8 == 0
        and q_nope.stride(1) % 8 == 0
        and q_nope.data_ptr() % 16 == 0
        and 1 <= rows <= MAX_ROWS
        and out.dtype == torch.bfloat16
        and tuple(out.shape) == (rows, heads, RANK)
        and out.stride(2) == 1
        and out.stride(0) % 8 == 0
        and out.stride(1) % 8 == 0
        and out.data_ptr() % 16 == 0
        and w_uk_t.dtype == torch.bfloat16
        and tuple(w_uk_t.shape) == (heads, NOPE, RANK)
        and w_uk_t.is_contiguous()
        and w_uk_t.data_ptr() % 16 == 0
    )


def absorb(q_nope: torch.Tensor, w_uk_t: torch.Tensor, out: torch.Tensor) -> None:
    """`out[t, h] = bf16(q_nope[t, h] @ W_UK_T[h])`, bit for bit the stock
    `torch.bmm(q_nope.transpose(0, 1), W_UK_T, out=out.transpose(0, 1))`."""
    rows, heads = q_nope.shape[:2]
    fn = _get(tactic(rows), False, bf16_out=True)
    z = Int64(0)
    fn(
        Int64(q_nope.data_ptr()),
        Int64(q_nope.stride(0)),
        Int64(q_nope.stride(1)),
        Int64(w_uk_t.data_ptr()),
        z,  # positions, RoPE cache and q_scale: no RoPE half or scale
        z,
        z,
        z,
        Int64(out.data_ptr()),
        Int64(out.stride(0)),
        Int64(out.stride(1)),
        Int32(rows),
        Int32(heads),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


class UkMqa:
    """A layer's plan (built after weight loading): the tactics of the forms it
    runs compiled. `query_rows`: the FP8 MQA query up to that many rows (0
    without that form), for the RoPE cache dtype `rope_fp32`; `absorb_rows`:
    the BF16 `W_UK` product into the head-padded query up to that many rows.
    The kernel reads `W_UK_T` as stored, so a weight update (in place into the
    settled storage) needs nothing here."""

    def __init__(self, query_rows: int, rope_fp32: bool, absorb_rows: int):
        self.query_rows, self.rope_fp32 = query_rows, rope_fp32
        self.absorb_rows = absorb_rows
        smallest = 0
        for most, t in TACTICS:
            # each form's tactics that serve some of its dispatched rows
            if smallest < query_rows:
                _get(t, rope_fp32)
            if smallest < absorb_rows:
                _get(t, False, bf16_out=True)
            smallest = most

    @staticmethod
    def build(attn, fp8_query: bool, absorbs: bool) -> "UkMqa | None":
        """For an MLA layer of GLM-5.4's shapes whose decode step builds the FP8
        MQA query (`fp8_query`) or the BF16 head-padded one (`absorbs`)."""
        from .config import max_rows

        if (
            attn.kv_lora_rank != RANK
            or attn.qk_nope_head_dim != NOPE
            or attn.qk_rope_head_dim != ROPE
            or attn.W_UK_T.dtype != torch.bfloat16
            or tuple(attn.W_UK_T.shape) != (attn.num_local_heads, NOPE, RANK)
        ):
            logger.info_once("GLM Loop UK-MQA: not used (shapes)")
            return None
        config = attn._vllm_config
        query_rows = max_rows(config, "uk_mqa", MAX_ROWS) if fp8_query else 0
        absorb_rows = max_rows(config, "uk_mqa_absorb", ABSORB_ROWS) if absorbs else 0
        if query_rows < 1 and absorb_rows < 1:
            return None
        rope_fp32 = attn.rotary_emb.cos_sin_cache.dtype == torch.float32
        logger.info_once(
            "GLM Loop UK-MQA: the FP8 query up to %d rows, the BF16 W_UK product "
            "up to %d rows",
            max(query_rows, 0),
            max(absorb_rows, 0),
        )
        return UkMqa(query_rows, rope_fp32, absorb_rows)

    def process_weights_after_loading(self) -> None:
        pass

    def covers(
        self, q: torch.Tensor, w_uk_t: torch.Tensor, rope_cache: torch.Tensor
    ) -> bool:
        """Whether `run` takes this FP8 query."""
        return (
            q.shape[0] <= self.query_rows
            and (rope_cache.dtype == torch.float32) == self.rope_fp32
            and supported(q, w_uk_t, rope_cache)
        )

    def run(
        self,
        q: torch.Tensor,
        w_uk_t: torch.Tensor,
        positions: torch.Tensor,
        rope_cache: torch.Tensor,
        q_scale: torch.Tensor,
    ) -> torch.Tensor:
        return uk_mqa(q, w_uk_t, positions, rope_cache, q_scale)

    def absorb_covers(
        self, q_nope: torch.Tensor, w_uk_t: torch.Tensor, out: torch.Tensor
    ) -> bool:
        """Whether `absorb` takes this BF16 product."""
        return q_nope.shape[0] <= self.absorb_rows and absorb_supported(
            q_nope, w_uk_t, out
        )
