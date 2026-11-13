# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FC1 + FC2 of a rank's received tokens in one launch on the tensor cores.

For small received batches: one persistent CTA per SM streams the weights of
the experts DispatchSort's tile tables name through a smem ring of 128 rows x
640 K stages; swapped-operand block-scaled UMMAs take the 128 weight rows as
M and up to ``nb`` tokens of one expert as N (rounded up to 8). Every stage
carries its job's B operand: an FC1 stage the K slice of the job's received
NVFP4 rows (copied from the receive slabs through ``perm``), an FC2 stage the
FC1 intermediates of the job's tokens. Each tile of the tables is split into
virtual experts of at most ``nb`` tokens (the same list in every CTA).

Jobs (an FC1 job: 128 rows of w13 over K, 4 stages; an FC2 job: two 128-row
blocks of w2 with one B operand) are claimed from a global counter, all FC1
jobs first. An FC1 job writes its tokens' NVFP4 intermediates (by ``perm``
position), then releases a tagged flag; an FC2 job's staging acquires the 10
flags of its virtual expert. FC2 reduces the router-weighted bf16 rows into
``acc`` (kept zero by Combine).

Warps: 0-3 epilogues (TMEM lane quarters), 4 issues the UMMAs, 5 and 6 stage
the B operands of alternate stages, 7 claims the jobs and issues the weight
copies. Derived from the EP1 ``Ep1WideTc`` kernel.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from . import ptx
from .ep1 import umma
from .layout import (
    HIDDEN,
    INTER,
    LOCAL_EXPERTS,
    NUM_RANKS,
    SF_BYTES,
    SLOTS,
    TILE_M,
    X_BYTES,
    LocalLayout,
    SymmLayout,
    max_num_tiles,
)

ROWS = 128
KC = 640
CHUNKS = KC // 64
A_BYTES = ROWS * KC // 2
SF_ATOM = 512
SFA_BYTES = CHUNKS * SF_ATOM
B_OFF = A_BYTES + SFA_BYTES
STAGE_TX = A_BYTES + SFA_BYTES
NSTAGES = 3
FC1_N = 2 * INTER
FC1_JOBS = FC1_N // ROWS
FC1_STAGES = HIDDEN // KC
# 128-row w2 blocks per FC2 job (with one B operand)
FP = 2
FC2_JOBS = HIDDEN // ROWS // FP
NACC = 4
WARPS = 8
THREADS = WARPS * 32
EPI_WARPS = 4
MMA_WARP = 4
STG_WARP = 5
PROD_WARP = WARPS - 1
TMEM_COLS = 512
SF_COLS = 2 * 4 * CHUNKS
I_ROW = INTER // 2
IS_ROW = INTER // 16
# one stage's K slice of a token: NVFP4 bytes, scale bytes (FC1 and FC2)
SLICE = KC // 2
SLICE_SF = KC // 16
# per virtual expert: one per FC1 job
JOB_FLAGS = FC1_JOBS
# flag words: the last call's tag at 0, the call's first job number, FC2 jobs
# that read their intermediates, the claim counter (128 B apart)
_F_BASE = 16
_F_USED = 32
_F_CLAIM = 80
FLAG_WORDS = 128
QUEUE = 32

_EPI_BAR = 2


def _align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def max_vexperts(max_recv: int, nb: int) -> int:
    """Virtual experts of up to ``max_recv`` received rows."""
    return max_num_tiles(max_recv) + (max_recv * SLOTS + nb - 1) // nb


def job_flag_words(max_recv: int, nb: int = 8) -> int:
    return max_vexperts(max_recv, nb) * JOB_FLAGS


class _Layout:
    """Smem byte offsets for up to ``max_recv`` received rows, ``nb`` tokens
    per virtual expert; with ``own_hint`` the tables are built from the
    received routing of up to that many tokens per source."""

    def __init__(self, max_recv: int, nb: int, own_hint: int):
        assert nb % 8 == 0 and nb <= 32
        self.max_tiles = max_num_tiles(max_recv)
        self.tpt = (self.max_tiles + THREADS - 1) // THREADS
        if own_hint:
            self.rows = NUM_RANKS * own_hint
            self.pairs = self.rows * SLOTS
            self.mw = (self.rows + 31) // 32
            self.npt = (self.pairs + THREADS - 1) // THREADS
            self.nvmax = LOCAL_EXPERTS + (self.pairs + nb - 1) // nb
            assert self.pairs < 1 << 16 and LOCAL_EXPERTS <= THREADS
        else:
            self.nvmax = max_vexperts(max_recv, nb)
            assert self.max_tiles * TILE_M < 1 << 16 and LOCAL_EXPERTS <= 512
        self.sfb_off = B_OFF + nb * SLICE
        # scale atoms of the B operand 16 * nb B apart: their rows nb.. (not
        # read by the UMMA) alias the next K chunk's
        self.sfb_pitch = 16 * nb
        self.stage = _align(
            self.sfb_off + (CHUNKS - 1) * self.sfb_pitch + SF_ATOM, 1024
        )
        ring = NSTAGES * self.stage
        # own tables: the experts' row masks live in the ring while the
        # tables are built
        self.mask = 0
        if own_hint:
            assert LOCAL_EXPERTS * self.mw * 4 <= ring
        # FC1: gate exchange; FC2: per-warp bf16 transpose; two, by job parity
        self.gsz = max(64 * nb * 4, nb * ROWS * 2)
        self.gbuf = ring
        self.alpha = self.gbuf + 2 * self.gsz
        # per virtual expert: expert | first list position << 9 | tokens << 25
        self.vinfo = self.alpha + 2 * LOCAL_EXPERTS * 4
        self.wsum = self.vinfo + self.nvmax * 4
        # own tables: list position of each expert's first pair, then the
        # pairs (row * SLOTS + slot, rows enumerated as source * own_hint +
        # token) by expert, then row
        self.pbase = self.wsum + WARPS * 4
        self.list = self.pbase + (LOCAL_EXPERTS * 4 if own_hint else 0)
        self.queue = _align(self.list + (self.pairs * 2 if own_hint else 0), 16)
        self.bar = _align(self.queue + QUEUE * 4, 8)
        self.nbar = 2 * NSTAGES + 2 * NACC
        # +0 TMEM address, +4 tag, +8 virtual experts, +12 the CTA's first
        # claimed job number, +16 staged FC2 stage per ring slot, +32 jobs in
        # the queue, +36 the call's first job number
        self.misc = self.bar + self.nbar * 8
        self.smem = self.misc + 40
        self.acc_col = 0
        # scales of ring slot ``i`` at ``sfa_col + i * SF_COLS`` (SFA, then
        # SFB): a slot's copies must not wait for the previous stage's UMMAs
        self.sfa_col = NACC * nb
        assert self.sfa_col + NSTAGES * SF_COLS <= TMEM_COLS
        assert self.smem <= 232448, self.smem


def _stage_ptx(nb: int, sfb_off: int, sfb_pitch: int) -> str:
    """One stage's tcgen05 issue as a single block run by the whole warp, one
    elected thread issuing: 10 SFA and 10 SFB scale copies, 10 UMMAs, the
    commits (the same thread must commit what it issued). Operands: stage smem
    address, accumulator, SFA and SFB TMEM addresses, first-UMMA accumulate
    flag, instruction descriptor, slot-free mbarrier, accumulator-full
    mbarrier (committed if nonzero). Descriptors are offsets from one base:
    smem addresses stay below 2^18."""
    cpb = umma.desc_bits(0, 128, umma.SW_NONE)
    ab = umma.desc_bits(16, 512, umma.SW_64B)
    bb = umma.desc_bits(16 * nb, 128, umma.SW_NONE)
    t = [
        "{ .reg .pred e, p, q, r; .reg .b32 l, ta, tb; .reg .b64 ds, da, db;",
        "elect.sync l|e, 0xffffffff; setp.ne.b32 p, $4, 0; setp.eq.b32 q, $4, $4;",
        "setp.ne.and.b32 r, $7, 0, e; cvt.u64.u32 ds, $0; shr.u64 ds, ds, 4;",
    ]
    cp = "tcgen05.cp.cta_group::1.32x128b.warpx4"
    for c in range(CHUNKS):
        t.append(
            f"add.s64 da, ds, {cpb + (A_BYTES + c * SF_ATOM) // 16};"
            f" add.u32 ta, $2, {4 * c}; @e {cp} [ta], da;"
            f" add.s64 db, ds, {cpb + (sfb_off + c * sfb_pitch) // 16};"
            f" add.u32 tb, $3, {4 * c}; @e {cp} [tb], db;"
        )
    mma = "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16"
    for kk in range(CHUNKS):
        t.append(
            f"add.s64 da, ds, {ab + ((kk // 2) * 8192 + (kk % 2) * 32) // 16};"
            f" add.s64 db, ds, {bb + (B_OFF + kk * 32 * nb) // 16};"
            f" add.u32 ta, $2, {4 * kk}; add.u32 tb, $3, {4 * kk};"
            f" @e {mma} [$1], da, db, $5, [ta], [tb], {'p' if kk == 0 else 'q'};"
        )
    commit = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
    t.append(f"@e {commit} [$6]; @r {commit} [$7]; }}")
    return " ".join(t)


@dsl_user_op
def _issue_stage(
    st, acc, sfa, sfb, acc0, idesc, bar, accbar, *, text: str, loc=None, ip=None
):
    ptx._asm(
        None,
        [ptx._i32(v, loc, ip) for v in (st, acc, sfa, sfb, acc0, idesc, bar, accbar)],
        text,
        "r,r,r,r,r,r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _st_release_gpu(addr, v, *, loc=None, ip=None):
    ptx._asm(
        None,
        [ptx._i64(addr, loc, ip), ptx._i32(v, loc, ip)],
        "st.release.gpu.global.b32 [$0], $1;",
        "l,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _ld_v2(addr, *, loc=None, ip=None):
    res = ptx._asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [ptx._i64(addr, loc, ip)],
        "ld.global.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        loc,
        ip,
    )
    return ptx._unpack(res, 2, loc, ip)


@dsl_user_op
def _st_v2(addr, a, b, *, loc=None, ip=None):
    ptx._asm(
        None,
        [ptx._i64(addr, loc, ip), ptx._i32(a, loc, ip), ptx._i32(b, loc, ip)],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _st_u8(addr, v, *, loc=None, ip=None):
    ptx._asm(
        None,
        [ptx._i64(addr, loc, ip), ptx._i32(v, loc, ip)],
        "st.global.u8 [$0], $1;",
        "l,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _ld_f32(addr, *, loc=None, ip=None):
    return Float32(
        ptx._asm(
            T.f32(),
            [ptx._i64(addr, loc, ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def _lds_f32(addr, *, loc=None, ip=None):
    return Float32(
        ptx._asm(
            T.f32(),
            [ptx._i32(addr, loc, ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def _red_v4_bf16x2(addr, a, b, c, d, *, loc=None, ip=None):
    ptx._asm(
        None,
        [ptx._i64(addr, loc, ip)] + [ptx._i32(x, loc, ip) for x in (a, b, c, d)],
        "red.global.add.noftz.v4.bf16x2 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _mbar_arrive(addr, *, loc=None, ip=None):
    ptx._asm(
        None,
        [ptx._i32(addr, loc, ip)],
        "mbarrier.arrive.shared::cta.b64 _, [$0];",
        "r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _sts_release(addr, v, *, loc=None, ip=None):
    ptx._asm(
        None,
        [ptx._i32(addr, loc, ip), ptx._i32(v, loc, ip)],
        "st.release.cta.shared::cta.b32 [$0], $1;",
        "r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _lds_acquire(addr, *, loc=None, ip=None):
    return Int32(
        ptx._asm(
            T.i32(),
            [ptx._i32(addr, loc, ip)],
            "ld.acquire.cta.shared::cta.b32 $0, [$1];",
            "=r,r,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def _vote_all(v, *, loc=None, ip=None):
    return Int32(
        ptx._asm(
            T.i32(),
            [ptx._i32(v, loc, ip)],
            "{ .reg .pred p, q; setp.ne.u32 p, $1, 0;"
            " vote.sync.all.pred q, p, 0xffffffff; selp.u32 $0, 1, 0, q; }",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _shfl_idx_i32(v, src, *, loc=None, ip=None):
    return Int32(
        ptx._asm(
            T.i32(),
            [ptx._i32(v, loc, ip), ptx._i32(src, loc, ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _shfl_up_i32(v, d, *, loc=None, ip=None):
    return Int32(
        ptx._asm(
            T.i32(),
            [ptx._i32(v, loc, ip), ptx._i32(d, loc, ip)],
            "shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _shfl_down_i32(v, d, *, loc=None, ip=None):
    return Int32(
        ptx._asm(
            T.i32(),
            [ptx._i32(v, loc, ip), ptx._i32(d, loc, ip)],
            "shfl.sync.down.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _shfl_bfly_f32(v, mask, *, loc=None, ip=None):
    return Float32(
        ptx._asm(
            T.f32(),
            [ptx._f32(v, loc, ip), ptx._i32(mask, loc, ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _shfl_down_f32(v, d, *, loc=None, ip=None):
    return Float32(
        ptx._asm(
            T.f32(),
            [ptx._f32(v, loc, ip), ptx._i32(d, loc, ip)],
            "shfl.sync.down.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _popc(v, *, loc=None, ip=None):
    return Int32(
        ptx._asm(T.i32(), [ptx._i32(v, loc, ip)], "popc.b32 $0, $1;", "=r,r", loc, ip)
    )


@dsl_user_op
def _red_or_if(addr, v, pred, *, loc=None, ip=None):
    ptx._asm(
        None,
        [ptx._i32(x, loc, ip) for x in (addr, v, pred)],
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p red.shared.or.b32 [$0], $1; }",
        "r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _sts_u16_if(addr, v, pred, *, loc=None, ip=None):
    ptx._asm(
        None,
        [ptx._i32(x, loc, ip) for x in (addr, v, pred)],
        "{ .reg .pred p; .reg .b16 h; setp.ne.b32 p, $2, 0; cvt.u16.u32 h, $1;"
        " @p st.shared.u16 [$0], h; }",
        "r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _lds_u16(addr, *, loc=None, ip=None):
    return Int32(
        ptx._asm(
            T.i32(),
            [ptx._i32(addr, loc, ip)],
            "ld.shared.u16 $0, [$1];",
            "=r,r,~{memory}",
            loc,
            ip,
        )
    )


@cute.jit
def _pick(vals, q):
    """``vals[q]`` for a dynamic index ``q`` into a short list."""
    res = vals[0] * Int32(q == 0)
    for k in cutlass.range_constexpr(1, len(vals)):
        res = res + vals[k] * Int32(q == k)
    return res


@dsl_user_op
def _e2m1x2(lo, hi, *, loc=None, ip=None):
    """Two floats -> one E2M1x2 byte (lo in the low nibble)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [ptx._f32(lo, loc, ip), ptx._f32(hi, loc, ip)],
            "{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, $2, $1; cvt.u32.u8 $0, b; }",
            "=r,f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


class TcGemm:
    """FC1 + FC2 of up to ``max_recv`` received rows in one launch."""

    def __init__(
        self,
        num_ctas: int,
        cap: int,
        max_recv: int,
        nb: int = 32,
        own_hint: int = 0,
        early: bool = False,
        evict_first: bool = True,
    ):
        """``own_hint`` > 0: the tables come from the received routing of up
        to that many tokens per source instead of DispatchSort's tile tables
        (which may then be empty); ``early`` (own tables only): launched at
        DispatchSort's start, it waits for the exchange flags itself instead
        of for DispatchSort; ``evict_first``: the weight copies are L2
        evict-first."""
        self.G = num_ctas
        self.cap = cap
        self.nb = nb
        self.own_hint = own_hint
        self.early = early
        assert own_hint or not early
        self.evict_first = evict_first
        self.sl = SymmLayout(cap)
        self.ll = LocalLayout(cap)
        self.L = _Layout(max_recv, nb, own_hint)
        assert self.L.max_tiles <= self.ll.max_tiles and own_hint <= cap
        self.text = _stage_ptx(nb, self.L.sfb_off, self.L.sfb_pitch)

    @cute.jit
    def __call__(
        self,
        local: Int64,
        rank: Int32,
        lws: Int64,
        tmap13: Int64,
        w13_sf: Int64,
        tmap2: Int64,
        w2_sf: Int64,
        alpha1: Int64,
        alpha2: Int64,
        gs2_ptr: Int64,
        acc: Int64,
        rq: Int64,
        rs: Int64,
        wfl: Int64,
        flags: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            local,
            rank,
            lws,
            tmap13,
            w13_sf,
            tmap2,
            w2_sf,
            alpha1,
            alpha2,
            gs2_ptr,
            acc,
            rq,
            rs,
            wfl,
            flags,
        ).launch(
            grid=[self.G, 1, 1],
            block=[THREADS, 1, 1],
            smem=self.L.smem,
            stream=stream,
            use_pdl=True,
        )

    @cute.jit
    def _claim(self, flags):
        """Lane 0: the next global job number (one claim per CTA past the
        call's last job); other lanes 0."""
        v = Int32(0)
        if cute.arch.lane_idx() == 0:
            v = ptx.atom_add_gpu(flags + _F_CLAIM * 4, 1)
        return v

    @cute.jit
    def _job(self, base, k):
        """This CTA's ``k``-th job (posted by the producer warp): FC1 jobs
        ``c < 10 nu`` are ``(c // 10, c % 10)``, then FC2 jobs, all by
        virtual expert; from ``20 nu`` on: no more jobs."""
        while _lds_acquire(base + self.L.misc + 32) <= k:
            pass
        return ptx.lds_b32(base + self.L.queue + (k % QUEUE) * 4)

    @cute.jit
    def _bar(self, base, i):
        return base + self.L.bar + i * 8

    @cute.jit
    def _info(self, base, v):
        """(local expert, first perm position, tokens) of virtual expert
        ``v``."""
        x = ptx.lds_b32(base + self.L.vinfo + v * 4)
        return x & 511, (x >> 9) & 65535, x >> 25

    @cute.jit
    def _pair(self, lws, base, pos):
        """(received row, expanded index row * SLOTS + slot) of list position
        ``pos``."""
        res = (Int32(0), Int32(0))
        if cutlass.const_expr(self.own_hint):
            p = _lds_u16(base + self.L.list + pos * 2)
            r = p // SLOTS
            q = r // self.own_hint
            row = q * self.cap + r - q * self.own_hint
            res = (row, row * SLOTS + p - r * SLOTS)
        else:
            ex = ptx.ld_b32(lws + self.ll.perm + Int64(pos) * 4)
            res = (ex // SLOTS, ex)
        return res

    @cute.kernel
    def kernel(
        self,
        local: Int64,
        rank: Int32,
        lws: Int64,
        tmap13: Int64,
        w13_sf: Int64,
        tmap2: Int64,
        w2_sf: Int64,
        alpha1: Int64,
        alpha2: Int64,
        gs2_ptr: Int64,
        acc: Int64,
        rq: Int64,
        rs: Int64,
        wfl: Int64,
        flags: Int64,
    ):
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        alloc = cutlass.utils.SmemAllocator()
        smem = alloc.allocate_array(Int32, L.smem // 4, byte_alignment=1024)
        base = smem.toint()

        if tidx == 0:
            for i in cutlass.range_constexpr(NSTAGES):
                ptx.mbar_init(self._bar(base, i), 2)
                ptx.mbar_init(self._bar(base, NSTAGES + i), 1)
            for a in cutlass.range_constexpr(NACC):
                ptx.mbar_init(self._bar(base, 2 * NSTAGES + a), 1)
                ptx.mbar_init(self._bar(base, 2 * NSTAGES + NACC + a), EPI_WARPS)
            for i in cutlass.range_constexpr(NSTAGES):
                ptx.sts_b32(base + L.misc + 16 + 4 * i, 0)
            ptx.sts_b32(base + L.misc + 32, 0)
            ptx.mbar_fence_init()
        if warp == MMA_WARP:
            umma.tmem_alloc(base + L.misc, TMEM_COLS)
        alphas = []
        for k in cutlass.range_constexpr((2 * LOCAL_EXPERTS + THREADS - 1) // THREADS):
            i = cutlass.min(tidx + THREADS * k, 2 * LOCAL_EXPERTS - 1)
            src = alpha1 + Int64(i) * 4
            if i >= LOCAL_EXPERTS:
                src = alpha2 + Int64(i - LOCAL_EXPERTS) * 4
            alphas.append(ptx.ld_b32(src))
        umma.fence_before()
        cute.arch.barrier()
        umma.fence_after()
        if cutlass.const_expr(self.early):
            self._wait_exchange(local, lws)
        else:
            cute.arch.griddepcontrol_wait()

        for k in cutlass.range_constexpr(len(alphas)):
            i = tidx + THREADS * k
            if i < 2 * LOCAL_EXPERTS:
                ptx.sts_b32(base + L.alpha + i * 4, alphas[k])
        if cutlass.const_expr(self.own_hint):
            self._tables_own(local, rank, flags, base)
        else:
            self._tables(lws, flags, base)
        nu = ptx.lds_b32(base + L.misc + 8)
        if warp < EPI_WARPS:
            self._epilogue(local, lws, gs2_ptr, acc, rq, rs, wfl, base, nu)
        if warp == MMA_WARP:
            self._mma(base, nu)
        if warp == STG_WARP or warp == STG_WARP + 1:
            self._stage(local, lws, rq, rs, wfl, flags, base, nu)
        if warp == PROD_WARP:
            self._produce(tmap13, w13_sf, tmap2, w2_sf, flags, base, nu)
        umma.fence_before()
        cute.arch.barrier()
        if warp == MMA_WARP:
            umma.fence_after()
            umma.tmem_dealloc(ptx.lds_b32(base + L.misc), TMEM_COLS)
        if cutlass.const_expr(self.early):
            # complete only after DispatchSort, as Combine's wait assumes
            cute.arch.griddepcontrol_wait()

    @cute.jit
    def _wait_exchange(self, local, lws):
        """Threads 0..NUM_RANKS-1 wait for one source's rows and routing each
        (as DispatchSort does), then the CTA syncs."""
        tidx, _, _ = cute.arch.thread_idx()
        if tidx < NUM_RANKS:
            target = ptx.ld_volatile_b32(lws + self.ll.epoch) + 1
            addr = local + self.sl.disp_cnt + tidx * 4
            while ptx.ld_relaxed_sys(addr) - target < 0:
                pass
            ptx.ld_acquire_sys(addr)
        cute.arch.barrier()

    @cute.jit
    def _tables(self, lws, flags, base):
        """All threads: the call's tag, the CTA's first claimed job number
        (``misc + 12``) and the virtual experts (``vinfo``, count at
        ``misc + 8``): each tile of DispatchSort's tables in chunks of up to
        ``nb`` tokens, in tile order."""
        L, ll = self.L, self.ll
        nb = self.nb
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = tidx % 32
        nt = ptx.ld_b32(lws + ll.ntiles)
        exps = []
        lims = []
        for k in cutlass.range_constexpr(L.tpt):
            t = cutlass.min(tidx * L.tpt + k, L.max_tiles - 1)
            exps.append(ptx.ld_b32(lws + ll.tile_expert + t * 4))
            lims.append(ptx.ld_b32(lws + ll.tile_limit + t * 4))
        ep = Int32(0)
        cbase = Int32(0)
        if tidx == 0:
            ep = ptx.ld_volatile_b32(flags)
            cbase = ptx.ld_volatile_b32(flags + _F_BASE * 4)
        if warp == PROD_WARP and lane == 0:
            ptx.sts_b32(base + L.misc + 12, ptx.atom_add_gpu(flags + _F_CLAIM * 4, 1))
        cnts = []
        own = Int32(0)
        for k in cutlass.range_constexpr(L.tpt):
            t = tidx * L.tpt + k
            c = cutlass.min(lims[k] - t * TILE_M, TILE_M)
            if t >= nt:
                c = Int32(0)
            cnts.append(c)
            own = own + (c + nb - 1) // nb
        x = own
        for d in cutlass.range_constexpr(5):
            y = _shfl_up_i32(x, 1 << d)
            if lane >= (1 << d):
                x = x + y
        if lane == 31:
            ptx.sts_b32(base + L.wsum + warp * 4, x)
        if tidx == 0:
            ptx.sts_b32(base + L.misc + 4, ep + 1)
            ptx.sts_b32(base + L.misc + 36, cbase)
        cute.arch.barrier()
        pre = Int32(0)
        tot = Int32(0)
        for w in cutlass.range_constexpr(WARPS):
            ws = ptx.lds_b32(base + L.wsum + w * 4)
            if w < warp:
                pre = pre + ws
            tot = tot + ws
        vb = x - own + pre
        for k in cutlass.range_constexpr(L.tpt):
            t = tidx * L.tpt + k
            c = cnts[k]
            j = Int32(0)
            while nb * j < c:
                ptx.sts_b32(
                    base + L.vinfo + (vb + j) * 4,
                    exps[k]
                    | ((t * TILE_M + nb * j) << 9)
                    | (cutlass.min(c - nb * j, nb) << 25),
                )
                j += 1
            vb = vb + j
        if tidx == 0:
            ptx.sts_b32(base + L.misc + 8, tot)
        cute.arch.barrier()

    @cute.jit
    def _tables_own(self, local, rank, flags, base):
        """All threads: like ``_tables``, but from the received routing (rows
        ``source * own_hint + token``): a row mask per local expert, then
        chunks of up to ``nb`` of each expert's pairs by row, the experts in
        order, and the pair list (``list``)."""
        L, sl = self.L, self.sl
        nb = self.nb
        hm = self.own_hint
        mw = L.mw
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = tidx % 32
        lo_e = rank * LOCAL_EXPERTS
        ms = [ptx.ld_volatile_b32(local + sl.recv_m + q * 4) for q in range(NUM_RANKS)]
        ids = []
        for k in cutlass.range_constexpr(L.npt):
            p = cutlass.min(tidx + THREADS * k, L.pairs - 1)
            r = p // SLOTS
            q = r // hm
            row = Int64(q * self.cap + r - q * hm)
            ids.append(ptx.ld_b32(local + sl.ids + (row * SLOTS + p - r * SLOTS) * 4))
        ep = Int32(0)
        cbase = Int32(0)
        if tidx == 0:
            ep = ptx.ld_volatile_b32(flags)
            cbase = ptx.ld_volatile_b32(flags + _F_BASE * 4)
        if warp == PROD_WARP and lane == 0:
            ptx.sts_b32(base + L.misc + 12, ptx.atom_add_gpu(flags + _F_CLAIM * 4, 1))
        i = tidx
        while i < LOCAL_EXPERTS * mw:
            ptx.sts_b32(base + L.mask + i * 4, 0)
            i += THREADS
        cute.arch.barrier()
        les = []
        for k in cutlass.range_constexpr(L.npt):
            p = tidx + THREADS * k
            r = cutlass.min(p, L.pairs - 1) // SLOTS
            q = r // hm
            le = ids[k] - lo_e
            ok = Int32(p < L.pairs) * Int32(r - q * hm < _pick(ms, q))
            ok = ok * Int32(le >= 0) * Int32(le < LOCAL_EXPERTS)
            le = le * ok - (1 - ok)
            les.append(le)
            _red_or_if(
                base + L.mask + (cutlass.max(le, 0) * mw + r // 32) * 4,
                1 << (r % 32),
                ok,
            )
        cute.arch.barrier()
        c = Int32(0)
        if tidx < LOCAL_EXPERTS:
            for w in cutlass.range_constexpr(mw):
                c = c + _popc(ptx.lds_b32(base + L.mask + (tidx * mw + w) * 4))
        nv = (c + nb - 1) // nb
        own = (c << 16) | nv
        x = own
        for d in cutlass.range_constexpr(5):
            y = _shfl_up_i32(x, 1 << d)
            if lane >= (1 << d):
                x = x + y
        if lane == 31:
            ptx.sts_b32(base + L.wsum + warp * 4, x)
        if tidx == 0:
            ptx.sts_b32(base + L.misc + 4, ep + 1)
            ptx.sts_b32(base + L.misc + 36, cbase)
        cute.arch.barrier()
        pre = Int32(0)
        tot = Int32(0)
        for w in cutlass.range_constexpr(WARPS):
            ws = ptx.lds_b32(base + L.wsum + w * 4)
            if w < warp:
                pre = pre + ws
            tot = tot + ws
        ex = x - own + pre
        pb = ex >> 16
        vb = ex & 0xFFFF
        if tidx < LOCAL_EXPERTS:
            ptx.sts_b32(base + L.pbase + tidx * 4, pb)
            j = Int32(0)
            while j < nv:
                ptx.sts_b32(
                    base + L.vinfo + (vb + j) * 4,
                    tidx | ((pb + nb * j) << 9) | (cutlass.min(c - nb * j, nb) << 25),
                )
                j += 1
        if tidx == 0:
            ptx.sts_b32(base + L.misc + 8, tot & 0xFFFF)
        cute.arch.barrier()
        for k in cutlass.range_constexpr(L.npt):
            p = tidx + THREADS * k
            le = cutlass.max(les[k], 0)
            r = cutlass.min(p, L.pairs - 1) // SLOTS
            pos = ptx.lds_b32(base + L.pbase + le * 4)
            for w in cutlass.range_constexpr(mw):
                bits = ptx.lds_b32(base + L.mask + (le * mw + w) * 4)
                if r // 32 == w:
                    bits = bits & ((1 << (r % 32)) - 1)
                if r // 32 < w:
                    bits = Int32(0)
                pos = pos + _popc(bits)
            _sts_u16_if(base + L.list + pos * 2, p, Int32(les[k] >= 0))
        cute.arch.barrier()

    @cute.jit
    def _issue(self, s, tmap, row0, z, sfsrc, base):
        """Producer warp: weights of stage ``s`` into ring slot ``s % NSTAGES``:
        128 rows from ``row0`` and 64 B K chunks ``z..`` of ``tmap``, then the
        stage's 10 scale atoms from ``sfsrc``."""
        lane = cute.arch.lane_idx()
        slot = s % NSTAGES
        if s >= NSTAGES:
            self._wait(self._bar(base, NSTAGES + slot), ((s // NSTAGES) + 1) & 1)
        if lane == 0:
            full = self._bar(base, slot)
            dst = base + slot * self.L.stage
            ptx.mbar_expect_tx(full, STAGE_TX)
            ef = self.evict_first
            umma.tma_3d(dst, tmap, Int32(0), row0, Int32(z), full, ef)
            umma.bulk_g2s(dst + A_BYTES, sfsrc, SFA_BYTES, full, ef)
        cute.arch.sync_warp()

    @cute.jit
    def _produce(self, tmap13, w13_sf, tmap2, w2_sf, flags, base, nu):
        """Producer warp: claims the jobs, posts them to the CTA's queue and
        issues their weight stages; the next job is claimed once the current
        one's stages are issued, so CTAs that start late (on SMs DispatchSort
        still held) find jobs. Once out of jobs the CTA triggers Combine's
        launch: every CTA has started by then, so Combine cannot take their
        SMs. Without jobs the CTA's claim advances the call's first job
        number instead. A CTA that read the next call's first job number (it
        started after the last FC2 job advanced it) sees a negative job: its
        claim was past the end."""
        L = self.L
        cbase = ptx.lds_b32(base + L.misc + 36)
        total = nu * (FC1_JOBS + FC2_JOBS)
        nxt = ptx.lds_b32(base + L.misc + 12)
        if nu == 0:  # noqa: SIM102
            if cute.arch.lane_idx() == 0:
                ptx.atom_add_gpu(flags + _F_BASE * 4, 1)
        s = Int32(0)
        k = Int32(0)
        done = Int32(0)
        while done == Int32(0):
            c = _shfl_idx_i32(nxt, 0) - cbase
            if c < 0:
                c = total
            if cute.arch.lane_idx() == 0:
                ptx.sts_b32(base + L.queue + (k % QUEUE) * 4, c)
                _sts_release(base + L.misc + 32, k + 1)
            if c >= total:
                done = Int32(1)
                cute.arch.griddepcontrol_launch_dependents()
            elif c < nu * FC1_JOBS:
                e, _, _ = self._info(base, c // FC1_JOBS)
                row0 = e * FC1_N + (c % FC1_JOBS) * ROWS
                for q in cutlass.range_constexpr(FC1_STAGES):
                    self._issue(
                        s,
                        tmap13,
                        row0,
                        q * (KC // 128),
                        w13_sf + Int64(row0) * (HIDDEN // 16) + q * SFA_BYTES,
                        base,
                    )
                    s += 1
            else:
                g = c - nu * FC1_JOBS
                e, _, _ = self._info(base, g // FC2_JOBS)
                for h in cutlass.range_constexpr(FP):
                    row0 = e * HIDDEN + ((g % FC2_JOBS) * FP + h) * ROWS
                    self._issue(
                        s, tmap2, row0, 0, w2_sf + Int64(row0) * (INTER // 16), base
                    )
                    s += 1
            if c < total:
                nxt = self._claim(flags)
            k += 1

    @cute.jit
    def _wait(self, bar, parity):
        while ptx.mbar_try_wait(bar, parity) == Int32(0):
            pass

    @cute.jit
    def _mma_stage(self, s, a, acc0, last, idesc, taddr, base):
        """MMA warp: the 10 K-64 UMMAs of stage ``s`` into accumulator ``a``
        (``acc0``: the first one accumulates too), then frees the slot and,
        for the job's ``last`` stage, signals the accumulator."""
        slot = s % NSTAGES
        self._wait(self._bar(base, slot), (s // NSTAGES) & 1)
        umma.fence_after()
        sfa = taddr + self.L.sfa_col + slot * SF_COLS
        _issue_stage(
            base + slot * self.L.stage,
            taddr + self.L.acc_col + a * self.nb,
            sfa,
            sfa + 4 * CHUNKS,
            acc0,
            idesc,
            self._bar(base, NSTAGES + slot),
            self._bar(base, 2 * NSTAGES + a) * last,
            text=self.text,
        )

    @cute.jit
    def _mma(self, base, nu):
        """MMA warp: an FC1 job accumulates its 4 stages into one accumulator
        (``NACC`` of them, ``nb`` columns each), an FC2 job each stage into
        its own; N is the virtual expert's token count rounded up to 8."""
        taddr = ptx.lds_b32(base + self.L.misc)
        total = nu * (FC1_JOBS + FC2_JOBS)
        idesc0 = Int32(umma.instr_desc_nvf4(8) & ~(63 << 17))
        s = Int32(0)
        k = Int32(0)
        ka = Int32(0)
        done = Int32(0)
        while done == Int32(0):
            c = self._job(base, k)
            if c >= total:
                done = Int32(1)
            elif c < nu * FC1_JOBS:
                _, _, cnt = self._info(base, c // FC1_JOBS)
                idesc = idesc0 | (((cnt + 7) >> 3) << 17)
                a = ka % NACC
                if ka >= NACC:
                    self._wait(
                        self._bar(base, 2 * NSTAGES + NACC + a),
                        ((ka // NACC) + 1) & 1,
                    )
                q = Int32(0)
                while q < FC1_STAGES:
                    self._mma_stage(
                        s,
                        a,
                        Int32(q > 0),
                        Int32(q == FC1_STAGES - 1),
                        idesc,
                        taddr,
                        base,
                    )
                    s += 1
                    q += 1
                ka += 1
            else:
                _, _, cnt = self._info(base, (c - nu * FC1_JOBS) // FC2_JOBS)
                idesc = idesc0 | (((cnt + 7) >> 3) << 17)
                for h in cutlass.range_constexpr(FP):
                    a = ka % NACC
                    if ka >= NACC:
                        self._wait(
                            self._bar(base, 2 * NSTAGES + NACC + a),
                            ((ka // NACC) + 1) & 1,
                        )
                    self._mma_stage(s, a, Int32(0), Int32(1), idesc, taddr, base)
                    s += 1
                    ka += 1
            k += 1

    @cute.jit
    def _publish(self, s, base, fc2: bool):
        """Staging warp: stage ``s``'s B operand is in place."""
        slot = s % NSTAGES
        ptx.fence_proxy_async_shared()
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == 0:
            if cutlass.const_expr(fc2):
                _sts_release(base + self.L.misc + 16 + 4 * slot, s + 1)
            _mbar_arrive(self._bar(base, slot))

    @cute.jit
    def _stage(self, local, lws, rq, rs, wfl, flags, base, nu):
        """Staging warp ``k``: B operands of stages ``k, k + 2, ...``: the FC1
        stages' K slices of the job's received rows, the FC2 stages' FC1
        intermediates (once the job's FC1 flags carry this call's tag)."""
        sl = self.sl
        warp = cute.arch.thread_idx()[0] // 32
        lane = cute.arch.lane_idx()
        kw = warp - STG_WARP
        tag = ptx.lds_b32(base + self.L.misc + 4)
        total = nu * (FC1_JOBS + FC2_JOBS)
        s = Int32(0)
        k = Int32(0)
        done = Int32(0)
        while done == Int32(0):
            c = self._job(base, k)
            if c >= total:
                done = Int32(1)
            elif c < nu * FC1_JOBS:
                _, start, cnt = self._info(base, c // FC1_JOBS)
                row, _ = self._pair(lws, base, start + cutlass.min(lane, cnt - 1))
                row = Int64(row)
                q = kw
                while q < FC1_STAGES:
                    sq = s + q
                    b = self._load_b(
                        local + sl.x + row * X_BYTES + q * SLICE,
                        local + sl.sf + row * SF_BYTES + q * SLICE_SF,
                    )
                    if sq >= NSTAGES:
                        self._wait(
                            self._bar(base, NSTAGES + sq % NSTAGES),
                            ((sq // NSTAGES) + 1) & 1,
                        )
                    self._store_b(b, lane, cnt, base + (sq % NSTAGES) * self.L.stage)
                    self._publish(sq, base, False)
                    q += 2
                s += FC1_STAGES
            else:
                if (s // FP) % 2 == kw:
                    self._stage_fc2(
                        c - nu * FC1_JOBS, s, rq, rs, wfl, flags, tag, base, nu
                    )
                s += FP
            k += 1

    @cute.jit
    def _load_b(self, src, ssrc):
        """This lane's token's K slice (320 B at ``src``) and its scales (40 B
        at ``ssrc``)."""
        d = []
        for j in cutlass.range_constexpr(SLICE // 16):
            d.append(ptx.ld_v4(src + j * 16))
        sf = []
        for j in cutlass.range_constexpr(SLICE_SF // 8):
            sf.extend(_ld_v2(ssrc + j * 8))
        return d, sf

    @cute.jit
    def _store_b(self, b, c, cnt, st):
        """Column ``c`` (if below ``cnt``) of stage ``st``'s B operand and its
        scale rows from ``_load_b``."""
        d, sf = b
        if c < cnt:
            for j in cutlass.range_constexpr(SLICE // 16):
                ptx.sts_v4(st + B_OFF + j * (16 * self.nb) + c * 16, *d[j])
            for w in cutlass.range_constexpr(CHUNKS):
                ptx.sts_b32(st + self.L.sfb_off + w * self.L.sfb_pitch + c * 16, sf[w])

    @cute.jit
    def _stage_fc2(self, g, s, rq, rs, wfl, flags, tag, base, nu):
        """Staging warp: FC2 job ``g``'s intermediates into stages ``s ..``
        (one per 128-row w2 block of the job, the same B operand)."""
        lane = cute.arch.lane_idx()
        v = g // FC2_JOBS
        _, start, cnt = self._info(base, v)
        fl = wfl + (v * JOB_FLAGS + lane % JOB_FLAGS) * 4
        ok = Int32(0)
        while ok == Int32(0):
            good = Int32(1)
            if ptx.ld_acquire_gpu(fl) != tag:
                good = Int32(0)
            ok = _vote_all(good)
        cute.arch.sync_warp()
        pos = start + cutlass.min(lane, cnt - 1)
        b = self._load_b(rq + Int64(pos) * I_ROW, rs + Int64(pos) * IS_ROW)
        for h in cutlass.range_constexpr(FP):
            sh = s + h
            if sh >= NSTAGES:
                self._wait(
                    self._bar(base, NSTAGES + sh % NSTAGES), ((sh // NSTAGES) + 1) & 1
                )
        for h in cutlass.range_constexpr(FP):
            self._store_b(b, lane, cnt, base + ((s + h) % NSTAGES) * self.L.stage)
        for h in cutlass.range_constexpr(FP):
            self._publish(s + h, base, True)
        if lane == 0:  # noqa: SIM102
            # the call's last FC2 job to read its intermediates advances the
            # tag and the job numbers (every CTA claims once past the last job)
            if ptx.atom_add_gpu(flags + _F_USED * 4, 1) + 1 == nu * FC2_JOBS:
                ptx.st_b32(flags + _F_USED * 4, 0)
                ptx.st_b32(
                    flags + _F_BASE * 4,
                    ptx.lds_b32(base + self.L.misc + 36)
                    + nu * (FC1_JOBS + FC2_JOBS)
                    + self.G,
                )
                ptx.st_b32(flags, tag)

    @cute.jit
    def _epilogue(self, local, lws, gs2_ptr, acc, rq, rs, wfl, base, nu):
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = tidx % 32
        gs2 = ptx.as_f32(ptx.ld_b32(gs2_ptr))
        tag = ptx.lds_b32(base + L.misc + 4)
        tl = ptx.lds_b32(base + L.misc) + ((warp * 32) << 16) + L.acc_col
        total = nu * (FC1_JOBS + FC2_JOBS)
        s = Int32(0)
        k = Int32(0)
        ka = Int32(0)
        done = Int32(0)
        while done == Int32(0):
            c = self._job(base, k)
            gbuf = base + L.gbuf + (k % 2) * L.gsz
            if c >= total:
                done = Int32(1)
            elif c < nu * FC1_JOBS:
                v = c // FC1_JOBS
                jb = c % FC1_JOBS
                e, start, cnt = self._info(base, v)
                al = _lds_f32(base + L.alpha + e * 4)
                ta = self._acc_wait(base, tl, ka)
                # token groups of 4: warps 0-1 (up rows) take the even ones,
                # warps 2-3 (gate rows) the odd ones; slot c of gbuf holds the
                # half of token c the other pair needs
                odd = warp // 2
                g = 1 - odd
                while 4 * g < cnt:
                    x = umma.ld_acc(ta + 4 * g, 4)
                    for i in cutlass.range_constexpr(4):
                        ptx.sts_b32(gbuf + ((4 * g + i) * 64 + tidx % 64) * 4, x[i])
                    g += 2
                cute.arch.barrier(barrier_id=_EPI_BAR, number_of_threads=128)
                g = odd
                while 4 * g < cnt:
                    x = umma.ld_acc(ta + 4 * g, 4)
                    self._fc1_out(x, g, gbuf, start, cnt, jb, al, gs2, rq, rs)
                    g += 2
                self._acc_free(base, ka)
                cute.arch.barrier(barrier_id=_EPI_BAR, number_of_threads=128)
                if tidx == 0:
                    _st_release_gpu(wfl + (v * JOB_FLAGS + jb) * 4, tag)
                s += FC1_STAGES
                ka += 1
            else:
                g = c - nu * FC1_JOBS
                e, start, cnt = self._info(base, g // FC2_JOBS)
                al = _lds_f32(base + L.alpha + (LOCAL_EXPERTS + e) * 4)
                n, p = self._pair(lws, base, start + cutlass.min(lane, cnt - 1))
                twl = _ld_f32(local + self.sl.w + Int64(p) * 4)
                cute.arch.barrier(barrier_id=_EPI_BAR, number_of_threads=128)
                for h in cutlass.range_constexpr(FP):
                    ta = self._acc_wait(base, tl, ka)
                    while _lds_acquire(base + L.misc + 16 + 4 * (s % NSTAGES)) < s + 1:
                        pass
                    jo = (g % FC2_JOBS) * FP + h
                    self._fc2_out(
                        ta,
                        ka,
                        cnt,
                        jo,
                        al,
                        n,
                        twl,
                        gbuf + warp * (self.nb * 64),
                        acc,
                        base,
                    )
                    s += 1
                    ka += 1
            k += 1

    @cute.jit
    def _acc_wait(self, base, tl, ka):
        """Epilogue warps: TMEM address of accumulator use ``ka`` once it is
        full."""
        a = ka % NACC
        self._wait(self._bar(base, 2 * NSTAGES + a), (ka // NACC) & 1)
        umma.fence_after()
        return tl + a * self.nb

    @cute.jit
    def _acc_free(self, base, ka):
        """Epilogue warps: accumulator use ``ka`` is read."""
        umma.fence_before()
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == 0:
            _mbar_arrive(self._bar(base, 2 * NSTAGES + NACC + ka % NACC))

    @cute.jit
    def _fc1_out(self, v, g, gbuf, start, cnt, jb, a1, gs2, rq, rs):
        """Epilogue warps: SwiGLU of intermediates ``64 jb + tidx % 64`` of
        token group ``g`` (``v``: own rows, gbuf: the other half), NVFP4 into
        the intermediates of the tokens' perm positions. The group's 4 tokens
        run without branches so their shuffle and MUFU chains overlap."""
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        odd = tidx // 64
        f = tidx % 64
        hv = []
        for i in cutlass.range_constexpr(4):
            own = ptx.as_f32(v[i]) * a1
            oth = _lds_f32(gbuf + ((4 * g + i) * 64 + f) * 4) * a1
            up = own
            gate = oth
            if odd != 0:
                up = oth
                gate = own
            sig = ptx.rcp(Float32(1.0) + ptx.ex2(gate * Float32(-1.4426950408889634)))
            hv.append(gate * sig * up)
        amaxs = [ptx.absmax(h, Float32(0.0)) for h in hv]
        for o in cutlass.range_constexpr(4):
            amaxs = [cutlass.max(x, _shfl_bfly_f32(x, 1 << o)) for x in amaxs]
        for i in cutlass.range_constexpr(4):
            sfb = ptx.f32_to_e4m3(amaxs[i] * Float32(1.0 / 6.0) * gs2)
            sff = ptx.e4m3_to_f32(sfb)
            qs = cutlass.min(ptx.rcp(sff) * gs2, Float32(3.40282346638528859812e38))
            hq = hv[i] * qs
            hn = _shfl_down_f32(hq, 1)
            byte = _e2m1x2(hq, hn)
            word = byte | (_shfl_down_i32(byte, 2) << 8)
            word = word | (_shfl_down_i32(byte, 4) << 16)
            word = word | (_shfl_down_i32(byte, 6) << 24)
            word8 = _shfl_down_i32(word, 8)
            if lane % 16 == 0 and 4 * g + i < cnt:
                pos = start + 4 * g + i
                _st_v2(rq + Int64(pos) * I_ROW + jb * 32 + (f // 16) * 8, word, word8)
                _st_u8(rs + Int64(pos) * IS_ROW + jb * 4 + f // 16, sfb)

    @cute.jit
    def _fc2_out(self, ta, ka, cnt, jo, a2, n, twl, buf, acc, base):
        """Router-weighted bf16 of the job's tokens' output columns
        ``128 jo + tidx`` (accumulator ``ta``, freed once read) through this
        warp's ``buf`` (token-major, 64 B per token), reduced into ``acc``
        16 B at a time; lane ``c`` holds token ``c``'s received row ``n`` and
        router weight ``twl``."""
        lane = cute.arch.lane_idx()
        warp = cute.arch.thread_idx()[0] // 32
        g = Int32(0)
        while 8 * g < cnt:
            v = umma.ld_acc(ta + 8 * g, 8)
            vals = []
            for i in cutlass.range_constexpr(8):
                wc = ptx.as_f32(_shfl_idx_i32(ptx.as_i32(twl), 8 * g + i))
                vals.append(ptx.as_f32(v[i]) * (a2 * wc))
            vns = [_shfl_down_f32(x, 1) for x in vals]
            if lane % 2 == 0:
                for i in cutlass.range_constexpr(8):
                    ptx.sts_b32(
                        buf + (8 * g + i) * 64 + lane * 2,
                        ptx.pack_bf16x2(vals[i], vns[i]),
                    )
            g += 1
        cute.arch.sync_warp()
        self._acc_free(base, ka)
        r = Int32(0)
        while 32 * r < 4 * cnt:
            it = lane + 32 * r
            nc = _shfl_idx_i32(n, it // 4)
            if it < 4 * cnt:
                x = ptx.lds_v4(buf + it * 16)
                _red_v4_bf16x2(
                    acc
                    + (Int64(nc) * HIDDEN + jo * ROWS + warp * 32 + (it % 4) * 8) * 2,
                    *x,
                )
            r += 1
        cute.arch.sync_warp()


def tensor_maps(w13, w2):
    """TMA descriptors of a layer's w13 and w2 for ``TcGemm``."""
    return (
        umma.sw64_tensor_map(w13, ROWS, KC // 128),
        umma.sw64_tensor_map(w2, ROWS, INTER // 128),
    )
