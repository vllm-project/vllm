# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP prefill front end in one kernel.

Otherwise a GDP layer's prefill branch runs three kernels before the chunked
prefill kernel:
`_causal_conv1d_fwd_kernel` (conv1d + SiLU over the in_proj rows, writes a
[T, conv_dim] bf16 buffer and the conv-state window), `_splitnorm_kernel`
(re-reads that buffer: value rows copied, key / query rows L2-normalised) and
`_gdp_gates_kernel` (g and beta from a / b). This kernel does all three in
one launch: each CTA reads a [BT, 128] tile of the conv input once (+ a 3-row
halo from the previous tokens or the conv state), stages it in shared memory,
convolves, and writes value / key / query straight to the tensors the prefill
kernel reads; one extra CTA column computes the gates. The [T, conv_dim]
intermediate is never written or re-read.

Bit-identity (checked bitwise against the three kernels by the tests):
* conv: per channel, the conv kernel's statement order: bf16 tap products
  summed in fp32 from +0.0 in tap order (x[t-3] w0, x[t-2] w1, x[t-1] w2,
  x[t] w3), SiLU as acc / (1 + exp(-acc)) in fp32, rounded to bf16;
* key / query: split-norm's l2norm on the bf16-rounded conv output, with the
  same expression DAG and the same register layout along the row (8 contiguous
  bf16 per thread, 16 lanes, one warp per row), so every row has the same
  reduction tree; value rows are the bf16 conv output itself;
* gates: _gdp_gates_kernel's per-element libdevice expressions (same compile
  options: fp fusion on, reflect-ftz off), elementwise;
* conv state: the chunk-0 program of each (sequence, 128-channel tile) reads
  the old window for its halo and then writes positions 0..2 exactly as the
  conv kernel's chunk-0 program does (incl. the short-row shift), after a CTA
  barrier.
Programs are (sequence, BT-token chunk) x (gates | 128-channel tile); a CTA finds
its sequence by a scan over query_start_loc (rows <= MAX_SEQS, else the caller
keeps the three kernels).
"""

from __future__ import annotations

import functools
from collections import deque

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

logger = init_logger(__name__)

# The tile: BT tokens per program (a power of 2, at least 16) and its warps.
BT = 64
WARPS = 4
MAX_SEQS = 64

# The kernel is defined where vLLM has Triton, so that the module imports
# without it. Nothing in the GDP prefill runs without Triton: the conv,
# split-norm and gates kernels this one replaces are Triton kernels too. With
# Triton present, an import or definition error here raises.
if HAS_TRITON:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.extra import libdevice
    from triton.experimental.gluon.language.nvidia.ampere import async_copy

    @gluon.jit
    def _gdc():
        # griddepcontrol.wait, then launch_dependents (as gdp_splitnorm.py)
        gl.inline_asm_elementwise(
            "griddepcontrol.wait; // $0",
            "=r",
            [],
            dtype=gl.int32,
            is_pure=False,
            pack=1,
        )
        gl.inline_asm_elementwise(
            "griddepcontrol.launch_dependents; // $0",
            "=r",
            [],
            dtype=gl.int32,
            is_pure=False,
            pack=1,
        )

    @gluon.jit
    def _front_gates(
        a_ptr,
        s_a,
        b_ptr,
        s_b,
        dtb_ptr,
        nea_ptr,
        g_ptr,
        beta_ptr,
        T,
        row0,
        rowmap_ptr,
        H: gl.constexpr,
        NBH: gl.constexpr,
        HP: gl.constexpr,
        NBP: gl.constexpr,
        GS: gl.constexpr,
        LG: gl.constexpr,
        ROWMAP: gl.constexpr,
    ):
        rows = row0 + gl.arange(0, GS, layout=gl.SliceLayout(1, LG))
        r2 = gl.expand_dims(rows, 1).to(gl.int64)
        rm = gl.expand_dims(rows < T, 1)
        # the output rows: the rows themselves, or their phase-order rows
        if ROWMAP:
            w2 = gl.expand_dims(
                gl.load(rowmap_ptr + rows, mask=rows < T, other=0), 1
            ).to(gl.int64)
        else:
            w2 = r2
        # g = exp(-exp(A_log) * softplus(float(a) + dt_bias)), per element as
        # _gdp_gates_kernel computes it
        h = gl.expand_dims(gl.arange(0, HP, layout=gl.SliceLayout(0, LG)), 0)
        m = rm & (h < H)
        a = gl.load(a_ptr + r2 * s_a + h, mask=m, other=0.0).to(gl.float32)
        x = libdevice.add_rn(a, gl.load(dtb_ptr + h, mask=m, other=0.0))
        sp = gl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))
        decay = libdevice.mul_rn(gl.load(nea_ptr + h, mask=m, other=0.0), sp)
        gl.store(g_ptr + w2 * H + h, libdevice.exp(decay), mask=m)
        # beta = float(bf16(sigmoid(b)))
        j = gl.expand_dims(gl.arange(0, NBP, layout=gl.SliceLayout(0, LG)), 0)
        mb = rm & (j < NBH)
        bv = gl.load(b_ptr + r2 * s_b + j, mask=mb, other=0.0).to(gl.float32)
        sig = gl.div_rn(1.0, 1.0 + libdevice.exp(-bv))
        gl.store(beta_ptr + w2 * NBH + j, sig.to(gl.bfloat16).to(gl.float32), mask=mb)

    @gluon.jit
    def _front_conv(x0, x1, x2, x3, w0, w1, w2, w3):
        # the conv kernel's per-channel statement order
        acc = gl.zeros_like(x0.to(gl.float32)) + (x0 * w0).to(gl.float32)
        acc = acc + (x1 * w1).to(gl.float32)
        acc = acc + (x2 * w2).to(gl.float32)
        acc = acc + (x3 * w3).to(gl.float32)
        acc = acc / (1 + gl.exp(-acc))
        return acc.to(gl.bfloat16)

    @gluon.jit
    def _front_weights(w_ptr, c0, cols):
        wp = w_ptr + (c0 + cols) * 4
        w0 = gl.expand_dims(gl.load(wp), 0)
        w1 = gl.expand_dims(gl.load(wp + 1), 0)
        w2 = gl.expand_dims(gl.load(wp + 2), 0)
        w3 = gl.expand_dims(gl.load(wp + 3), 0)
        return w0, w1, w2, w3

    @gluon.jit
    def _add_chunks(x, y):
        return x + y

    @gluon.jit
    def _front_chunk(qsl_ptr, nseq, pid, BT: gl.constexpr, MAX_SEQS: gl.constexpr):
        # Two lengths per lane. Each warp independently locates this program
        # in the prefix sum of per-sequence tile counts, even for 64 sequences.
        layout: gl.constexpr = gl.BlockedLayout([2], [32], [gl.num_warps()], [0])
        seq = gl.arange(0, MAX_SEQS, layout=layout)
        lo = gl.load(qsl_ptr + seq, mask=seq < nseq, other=0)
        hi = gl.load(qsl_ptr + seq + 1, mask=seq < nseq, other=0)
        counts = (hi - lo + (BT - 1)) // BT
        end = gl.associative_scan(counts, 0, _add_chunks)
        start = end - counts
        # Zero-length and masked sequences have empty intervals. A program
        # past the last tile has no match and gets the sentinel sequence -1.
        hit = (start <= pid) & (pid < end)
        index = gl.sum(gl.where(hit, seq + 1, 0), 0) - 1
        chunk = pid - gl.sum(gl.where(hit, start, 0), 0)
        return index, chunk

    # Slicing off speculative rows changes gate and metadata alignment.
    # Preserve the alignment hints for the wide convolution and state loads.
    @gluon.jit(
        do_not_specialize=["T", "nseq", "s_cidx", "s_a", "s_b"],
        do_not_specialize_on_alignment=[
            "a_ptr",
            "b_ptr",
            "cidx_ptr",
            "hinit_ptr",
            "qsl_ptr",
            "rowmap_ptr",
        ],
    )
    def _front_kernel(
        x_ptr,
        s_x,
        w_ptr,
        cs_ptr,
        s_cs_seq,
        s_cs_dim,
        s_cs_tok,
        num_cache_lines,
        cidx_ptr,
        s_cidx,
        hinit_ptr,
        qsl_ptr,
        nseq,
        v_ptr,
        k_ptr,
        q_ptr,
        a_ptr,
        s_a,
        b_ptr,
        s_b,
        dtb_ptr,
        nea_ptr,
        g_ptr,
        beta_ptr,
        T,
        eps,
        rowmap_ptr,
        NV: gl.constexpr,
        NK: gl.constexpr,
        NQ: gl.constexpr,
        H: gl.constexpr,
        NBH: gl.constexpr,
        HP: gl.constexpr,
        NBP: gl.constexpr,
        BT: gl.constexpr,
        SUB: gl.constexpr,
        L: gl.constexpr,
        LH: gl.constexpr,
        LG: gl.constexpr,
        GS: gl.constexpr,
        NULL_ID: gl.constexpr,
        GATES: gl.constexpr,
        ASYNC_COPY: gl.constexpr,
        PDL: gl.constexpr,
        ROWMAP: gl.constexpr,
        MAX_SEQS: gl.constexpr,
    ):
        if PDL:
            _gdc()
        pid = gl.program_id(0)
        cid = gl.program_id(1)
        if cid == 0:
            # gates of rows [pid * BT, pid * BT + BT) of the flat token range
            if GATES:
                # Keep one copy of the libdevice-heavy gate code.
                for gs in range(BT // GS):
                    _front_gates(
                        a_ptr,
                        s_a,
                        b_ptr,
                        s_b,
                        dtb_ptr,
                        nea_ptr,
                        g_ptr,
                        beta_ptr,
                        T,
                        pid * BT + gs * GS,
                        rowmap_ptr,
                        H,
                        NBH,
                        HP,
                        NBP,
                        GS,
                        LG,
                        ROWMAP,
                    )
        else:
            seq, chunk = _front_chunk(qsl_ptr, nseq, pid, BT, MAX_SEQS)
            if seq >= 0:
                coord = gl.load(cidx_ptr + seq * s_cidx).to(gl.int64)
                if coord != NULL_ID:
                    s_start = gl.load(qsl_ptr + seq)
                    seqlen = gl.load(qsl_ptr + seq + 1) - s_start
                    t_off = chunk * BT
                    c0 = (cid - 1) * 128
                    SH: gl.constexpr = gl.SwizzledSharedLayout(
                        vec=1, per_phase=1, max_phase=1, order=[1, 0]
                    )
                    # rows [BT - 4, BT): tokens t_off - 4 .. t_off - 1 (halo);
                    # rows [BT, 2 BT): tokens t_off .. t_off + BT - 1
                    xs_smem = gl.allocate_shared_memory(gl.bfloat16, [2 * BT, 128], SH)
                    rm = gl.arange(0, BT, layout=gl.SliceLayout(1, L))
                    cols = gl.arange(0, 128, layout=gl.SliceLayout(0, L))
                    c2 = gl.expand_dims(cols, 0)
                    tok = gl.expand_dims(t_off + rm, 1)
                    # Overlap the aligned tile load with the halo and weights.
                    if ASYNC_COPY:
                        async_copy.async_load(
                            xs_smem.slice(BT, BT, dim=0),
                            x_ptr + (s_start + tok).to(gl.int64) * s_x + c0 + c2,
                            mask=(tok < seqlen) & (c2 < 128),
                        )
                        async_copy.commit_group()
                        w0, w1, w2, w3 = _front_weights(w_ptr, c0, cols)
                    # halo / conv-state tiles: [4, 128] in LH
                    hr = gl.expand_dims(
                        gl.arange(0, 4, layout=gl.SliceLayout(1, LH)), 1
                    )
                    hc = gl.expand_dims(
                        gl.arange(0, 128, layout=gl.SliceLayout(0, LH)), 0
                    )
                    cs_base = (
                        cs_ptr + coord * s_cs_seq + (c0 + hc).to(gl.int64) * s_cs_dim
                    )
                    if chunk == 0:
                        hinit = gl.load(hinit_ptr + seq).to(gl.int1)
                        # prior tokens -3 .. -1 = conv-state positions 0 .. 2
                        hmask = (hr >= 1) & (hc < 128) & hinit
                        halo = gl.load(
                            cs_base + (hr - 1) * s_cs_tok, mask=hmask, other=0.0
                        )
                        # the new window (positions 0 .. 2), as the conv
                        # kernel's chunk-0 program builds it
                        src = hr - (3 - seqlen)
                        xmask = (src >= 0) & (src < seqlen) & (hc < 128)
                        newx = gl.load(
                            x_ptr + (s_start + src).to(gl.int64) * s_x + c0 + hc,
                            mask=xmask,
                            other=0.0,
                        )
                        omask = (
                            (coord < num_cache_lines)
                            & ((hr + seqlen) < 3)
                            & (hc < 128)
                            & hinit
                        )
                        old = gl.load(
                            cs_base + (hr + seqlen) * s_cs_tok, mask=omask, other=0.0
                        )
                        neww = gl.where(omask, old, newx)
                    else:
                        hmask = (hr >= 1) & (hc < 128)
                        halo = gl.load(
                            x_ptr
                            + (s_start + t_off - 4 + hr).to(gl.int64) * s_x
                            + c0
                            + hc,
                            mask=hmask,
                            other=0.0,
                        )
                        neww = halo
                    xs_smem.slice(BT - 4, 4, dim=0).store(halo)
                    if ASYNC_COPY:
                        # Each thread waits for its copies. The barrier
                        # below makes the tile visible to all warps.
                        async_copy.wait_group(0)
                    else:
                        main = gl.load(
                            x_ptr + (s_start + tok).to(gl.int64) * s_x + c0 + c2,
                            mask=(tok < seqlen) & (c2 < 128),
                            other=0.0,
                        )
                        xs_smem.slice(BT, BT, dim=0).store(main)
                    gl.barrier()
                    if chunk == 0:
                        gl.store(
                            cs_base + hr * s_cs_tok, neww, mask=(hr < 3) & (hc < 128)
                        )
                    if not ASYNC_COPY:
                        w0, w1, w2, w3 = _front_weights(w_ptr, c0, cols)
                    rs = gl.arange(0, SUB, layout=gl.SliceLayout(1, L))
                    # shifted row windows: smem gathers (16-byte ld.shared; a
                    # slice must start at a multiple of its length)
                    zc = gl.expand_dims(cols * 0, 0)
                    if c0 < NV * 64:
                        for sb in gl.static_range(BT // SUB):
                            y = _front_conv(
                                xs_smem.gather(
                                    gl.expand_dims(BT + sb * SUB - 3 + rs, 1) + zc, 0
                                ),
                                xs_smem.gather(
                                    gl.expand_dims(BT + sb * SUB - 2 + rs, 1) + zc, 0
                                ),
                                xs_smem.gather(
                                    gl.expand_dims(BT + sb * SUB - 1 + rs, 1) + zc, 0
                                ),
                                xs_smem.gather(
                                    gl.expand_dims(BT + sb * SUB + rs, 1) + zc, 0
                                ),
                                w0,
                                w1,
                                w2,
                                w3,
                            )
                            tr = gl.expand_dims(t_off + sb * SUB + rs, 1)
                            if ROWMAP:
                                vrow = gl.load(
                                    rowmap_ptr + s_start + tr,
                                    mask=tr < seqlen,
                                    other=0,
                                ).to(gl.int64)
                            else:
                                vrow = (s_start + tr).to(gl.int64)
                            gl.store(
                                v_ptr + vrow * (NV * 64) + c0 + c2,
                                y,
                                mask=(tr < seqlen) & (c2 < 128),
                            )
                    else:
                        is_k = c0 < NV * 64 + NK * 128
                        for sb in gl.static_range(BT // SUB):
                            y = _front_conv(
                                xs_smem.gather(
                                    gl.expand_dims(BT + sb * SUB - 3 + rs, 1) + zc, 0
                                ),
                                xs_smem.gather(
                                    gl.expand_dims(BT + sb * SUB - 2 + rs, 1) + zc, 0
                                ),
                                xs_smem.gather(
                                    gl.expand_dims(BT + sb * SUB - 1 + rs, 1) + zc, 0
                                ),
                                xs_smem.gather(
                                    gl.expand_dims(BT + sb * SUB + rs, 1) + zc, 0
                                ),
                                w0,
                                w1,
                                w2,
                                w3,
                            )
                            tr = gl.expand_dims(t_off + sb * SUB + rs, 1)
                            xmask = tr < seqlen
                            # split-norm's l2norm (gdp_splitnorm.py), same DAG
                            xs = y.to(gl.float32)
                            square = xs * xs
                            square_sum = gl.expand_dims(
                                gl.sum(gl.where(xmask, square, 0.0), 1), 1
                            )
                            # gl.rsqrt as split-norm's build emits it (rsqrt.approx.ftz;
                            # this kernel is built reflect-ftz off for the gates)
                            rsq = gl.inline_asm_elementwise(
                                "rsqrt.approx.ftz.f32 $0, $1;",
                                "=f,f",
                                [square_sum + eps],
                                dtype=gl.float32,
                                is_pure=True,
                                pack=1,
                            )
                            yn = (xs * rsq).to(gl.bfloat16)
                            if ROWMAP:
                                orow = gl.load(
                                    rowmap_ptr + s_start + tr, mask=xmask, other=0
                                ).to(gl.int64)
                            else:
                                orow = (s_start + tr).to(gl.int64)
                            if is_k:
                                gl.store(
                                    k_ptr + orow * (NK * 128) + (c0 - NV * 64) + c2,
                                    yn,
                                    mask=xmask & (c2 < 128),
                                )
                            else:
                                gl.store(
                                    q_ptr
                                    + orow * (NQ * 128)
                                    + (c0 - NV * 64 - NK * 128)
                                    + c2,
                                    yn,
                                    mask=xmask & (c2 < 128),
                                )


def layouts(warps: int, bt: int):
    """(L, LH, LG, SUB): L = split-norm's row layout (8 bf16 per thread, 16 lanes
    along the 128-wide row, warps along the rows); LH the [4, 128] halo tile; LG
    the gates tile; SUB rows per compute step (two rows per thread)."""
    L = gl.BlockedLayout([1, 8], [2, 16], [warps, 1], [1, 0])
    if warps == 4:
        LH = gl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
    else:
        LH = gl.BlockedLayout([1, 2], [1, 32], [4, 2], [1, 0])
    LG = gl.BlockedLayout([1, 4], [1, 32], [warps, 1], [1, 0])
    # Two pairs of rows per warp amortize addressing and loop expansion
    # without changing which lanes participate in a row's reduction.
    return L, LH, LG, 4 * warps


# ---------------------------------------------------------------------------
# Host side.
# ---------------------------------------------------------------------------
STATS: dict = {}
_LOG_EVERY = 1 << 16
# Interleaved KV cache groups have distinct, step-local count tensors.
_TILES: deque[tuple[torch.Tensor, int, int]] = deque(maxlen=8)


def _count(kind: str) -> None:
    n = STATS[kind] = STATS.get(kind, 0) + 1
    if n % _LOG_EVERY == 0 or (n < _LOG_EVERY and n & (n - 1) == 0):
        logger.info("GDP front-end fusion counters: %s", dict(STATS))


def _tiles(nums8: torch.Tensor, bt: int) -> int:
    """Sum over rows of cdiv(len, bt), from the conv metadata's per-row 8-token
    chunk counts (CPU): cdiv(cdiv(len, 8), bt / 8) == cdiv(len, bt)."""
    for counts, tile_size, tiles in reversed(_TILES):
        if counts is nums8 and tile_size == bt:
            return tiles
    g = bt // 8
    tiles = int(((nums8 + (g - 1)) // g).sum())
    _TILES.append((nums8, bt, tiles))
    return tiles


@functools.cache
def config():
    """Tile geometry, layouts and main tile load policy: the tile's cp.async
    copy on GB200 and GB300 (SM100, SM103)."""
    use_async_copy = any(
        current_platform.is_device_capability(cap) for cap in (100, 103)
    )
    return BT, WARPS, *layouts(WARPS, BT), use_async_copy


def front(
    x: torch.Tensor,
    w: torch.Tensor,
    conv_state: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    nums8: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    neg_exp_a: torch.Tensor,
    nv: int,
    nk: int,
    nq: int,
    num_householder: int,
    eps: float = 1e-6,
    pdl: bool = True,
    phase_rows: torch.Tensor | None = None,
    num_phase_rows: int = 0,
):
    """(value [T, nv, 64], key [T, nk, 128], query [T, nq, 128], g [T, H],
    beta [T, num_householder, H]) as causal_conv1d_fn (SiLU, conv_state updated
    in place) -> split_heads_l2norm -> gdp_gates produce them, in one launch; or
    None (nothing launched, state untouched) when the operands do not qualify.

    With `phase_rows`, write each token directly to its row in the two-phase
    checkpoint layout. The padding between phases stays unwritten."""
    T = x.size(0)
    D = nv * 64 + (nk + nq) * 128
    H = a.size(1) if a.dim() == 2 else -1
    nseq = query_start_loc.numel() - 1
    if not (
        T > 0
        and 1 <= nseq <= MAX_SEQS
        and x.dim() == 2
        and x.size(1) == D
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and tuple(w.shape) == (D, 4)
        and w.is_contiguous()
        and conv_state.dtype == torch.bfloat16
        and conv_state.dim() == 3
        and conv_state.size(1) == D
        and conv_state.size(2) >= 3
        and cache_indices.dtype == torch.int32
        and cache_indices.dim() == 1
        and cache_indices.numel() >= nseq
        and has_initial_state.dtype == torch.bool
        and has_initial_state.is_contiguous()
        and has_initial_state.numel() >= nseq
        and query_start_loc.dtype == torch.int32
        and query_start_loc.is_contiguous()
        and nums8.device.type == "cpu"
        and nums8.numel() == nseq
        and nv % 2 == 0
        # the gates as gdp_gates takes them
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and a.size(0) == T
        and b.dim() == 2
        and b.size(0) == T
        and a.stride(1) == 1
        and b.stride(1) == 1
        and b.size(1) == num_householder * H
        and dt_bias.dtype == torch.float32
        and neg_exp_a.dtype == torch.float32
        and dt_bias.is_contiguous()
        and neg_exp_a.is_contiguous()
        and dt_bias.numel() == H
        and neg_exp_a.numel() == H
        and (
            phase_rows is None
            or (
                phase_rows.dtype == torch.int32
                and phase_rows.is_contiguous()
                and phase_rows.numel() == T
                and phase_rows.device == x.device
                and num_phase_rows >= T
            )
        )
    ):
        _count("declined")
        return None
    bt, warps, L, LH, LG, SUB, use_async_copy = config()
    tiles = _tiles(nums8, bt)
    if tiles < -(-T // bt):
        _count("declined_tiles")
        return None
    nbh = num_householder * H
    s_x, s_a, s_b = x.stride(0), a.stride(0), b.stride(0)
    s_seq, s_dim, s_tok = conv_state.stride()
    ncl = conv_state.size(0)

    rows = T if phase_rows is None else num_phase_rows

    def launch():
        v = x.new_empty((rows, nv, 64))
        k = x.new_empty((rows, nk, 128))
        q = x.new_empty((rows, nq, 128))
        g = torch.empty((rows, H), dtype=torch.float32, device=x.device)
        beta = torch.empty(
            (rows, num_householder, H), dtype=torch.float32, device=x.device
        )
        _front_kernel[(tiles, 1 + D // 128)](
            x,
            s_x,
            w,
            conv_state,
            s_seq,
            s_dim,
            s_tok,
            ncl,
            cache_indices,
            cache_indices.stride(0),
            has_initial_state,
            query_start_loc,
            nseq,
            v,
            k,
            q,
            a,
            s_a,
            b,
            s_b,
            dt_bias,
            neg_exp_a,
            g,
            beta,
            T,
            eps,
            # Any int32 pointer where there is no row map: never read.
            query_start_loc if phase_rows is None else phase_rows,
            NV=nv,
            NK=nk,
            NQ=nq,
            H=H,
            NBH=nbh,
            HP=1 << (H - 1).bit_length(),
            NBP=1 << (nbh - 1).bit_length(),
            BT=bt,
            SUB=SUB,
            L=L,
            LH=LH,
            LG=LG,
            GS=8,
            NULL_ID=NULL_BLOCK_ID,
            GATES=True,
            # Triton can prove cp.async alignment for strides divisible by 16.
            ASYNC_COPY=use_async_copy and s_x % 16 == 0,
            PDL=pdl,
            ROWMAP=phase_rows is not None,
            MAX_SEQS=MAX_SEQS,
            num_warps=warps,
            enable_fp_fusion=True,
            enable_reflect_ftz=False,
            launch_pdl=pdl,
        )
        return v, k, q, g, beta

    _count("calls" if phase_rows is None else "calls_phase_order")
    # A kernel that does not build here raises (Triton compiles it at its
    # first launch, before anything runs).
    return launch()


_PDL: list = [None]


def platform_pdl() -> bool:
    """The conv kernel's own launch_pdl (current_platform.is_arch_support_pdl())."""
    if _PDL[0] is None:
        _PDL[0] = bool(current_platform.is_arch_support_pdl())
    return _PDL[0]
