# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FC1 + FC2 of a rank's received tokens in one launch on the tensor cores.

For small received batches: one persistent CTA per SM streams the weights of
the experts DispatchSort's tile tables name (or of the tables it builds from
the received routing) through a smem ring of 128 rows x 640 K stages;
swapped-operand block-scaled UMMAs take the 128 weight rows as M and up to
`nb` tokens of one expert as N (rounded up to 8). Every stage
carries its job's B operand: an FC1 stage the K slice of the job's received
NVFP4 rows (copied from the receive slabs through `perm`), an FC2 stage the
FC1 intermediates of the job's tokens. Each tile of the tables is split into
virtual experts of at most `nb` tokens (the same list in every CTA).

Jobs (an FC1 job: 128 rows of w13 over K, 4 stages; an FC2 job: two 128-row
blocks of w2 with one B operand) are claimed from a global counter, all FC1
jobs first. An FC1 job writes its tokens' NVFP4 intermediates (by `perm`
position), then releases a tagged flag; an FC2 job's staging acquires the 10
flags of its virtual expert. FC2 reduces the router-weighted bf16 rows into
`acc` (kept zero by Combine). After the Lamport dispatch the received routing,
rows and router weights are read from the landing rows, every word polled
until it landed.

Warps: 0-3 epilogues (TMEM lane quarters), 4 issues the UMMAs, 5 and 6 stage
the B operands of alternate stages, 7 claims the jobs and issues the weight
copies.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint16
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import T, dsl_user_op

from vllm.utils.math_utils import round_up

from . import ptx, umma
from .comm import pick
from .layout import (
    DISPATCH_SENTINEL,
    HIDDEN,
    INTER,
    RECV_M_SET,
    SF_BYTES,
    SLOTS,
    TILE_M,
    X_BYTES,
    EpGeometry,
    LocalLayout,
    SymmLayout,
)

ROWS = 128
KC = 640
CHUNKS = KC // 64
A_BYTES = ROWS * KC // 2
SF_ATOM = 512
SFA_BYTES = CHUNKS * SF_ATOM
B_OFF = A_BYTES + SFA_BYTES
STAGE_TX = A_BYTES + SFA_BYTES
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
SF_COLS = 2 * 4 * CHUNKS
I_ROW = INTER // 2
IS_ROW = INTER // 16
# one stage's K slice of a token: NVFP4 bytes, scale bytes (FC1 and FC2)
SLICE = KC // 2
SLICE_SF = KC // 16
# per virtual expert: one per FC1 job
JOB_FLAGS = FC1_JOBS
# tokens per virtual expert (the UMMA N, at most 32)
NB = 32
# list positions in `vinfo` have 16 bits
POS_LIMIT = 1 << 16
# flag words: the last call's tag at 0, the call's first job number, FC2 jobs
# that read their intermediates, the claim counter (128 B apart)
_F_BASE = 16
_F_USED = 32
_F_CLAIM = 80
FLAG_WORDS = 128
QUEUE = 32
# misc words: TMEM address, the call's tag, virtual experts, the CTA's first
# claimed job number, jobs in the queue, the call's first job number, then
# the staged FC2 stage per ring slot
_M_TMEM = 0
_M_TAG = 1
_M_NV = 2
_M_FIRST = 3
_M_QLEN = 4
_M_CBASE = 5
_M_STAGED = 6

_EPI_BAR = 2
_SMEM = cute.AddressSpace.smem
_GMEM = cute.AddressSpace.gmem


def max_vexperts(geo: EpGeometry, max_recv: int, nb: int, own_hint: int = 0) -> int:
    """Virtual experts of up to `max_recv` received rows, or with `own_hint`
    of the own tables of up to that many tokens per source."""
    if own_hint:
        return geo.local_experts + (geo.num_ranks * own_hint * SLOTS + nb - 1) // nb
    return geo.max_num_tiles(max_recv) + (max_recv * SLOTS + nb - 1) // nb


def job_flag_words(geo: EpGeometry, max_recv: int, own_hint: int) -> int:
    """Job flags of the TcGemms of up to `max_recv` received rows and of own
    tables of up to `own_hint` tokens per source."""
    return JOB_FLAGS * max(
        max_vexperts(geo, max_recv, NB), max_vexperts(geo, max_recv, NB, own_hint)
    )


def max_tokens(geo: EpGeometry) -> int:
    """The most tokens per rank whose received rows' list positions fit
    `POS_LIMIT` (DispatchSort's tables)."""
    t = 0
    while geo.max_num_tiles(geo.num_ranks * (t + 1)) * TILE_M < POS_LIMIT:
        t += 1
    return t


class _Layout:
    """Smem byte offsets for up to `max_recv` received rows, `nb` tokens
    per virtual expert; with `own_hint` the tables are built from the
    received routing of up to that many tokens per source. The weight ring
    has as many stages (`nstages`) as fit in smem and their scales in
    TMEM."""

    def __init__(self, geo: EpGeometry, max_recv: int, nb: int, own_hint: int):
        assert nb % 8 == 0 and nb <= 32
        self.local_experts = geo.local_experts
        self.max_tiles = geo.max_num_tiles(max_recv)
        self.tpt = (self.max_tiles + THREADS - 1) // THREADS
        self.pairs = 0
        if own_hint:
            self.rows = geo.num_ranks * own_hint
            self.pairs = self.rows * SLOTS
            self.mw = (self.rows + 31) // 32
            self.npt = (self.pairs + THREADS - 1) // THREADS
            assert self.pairs < POS_LIMIT and geo.local_experts <= THREADS
        else:
            assert self.max_tiles * TILE_M < POS_LIMIT and geo.local_experts <= 512
        self.nvmax = max_vexperts(geo, max_recv, nb, own_hint)
        self.sfb_off = B_OFF + nb * SLICE
        # scale atoms of the B operand 16 * nb B apart: their rows nb.. (not
        # read by the UMMA) alias the next K chunk's
        self.sfb_pitch = 16 * nb
        self.stage = round_up(
            self.sfb_off + (CHUNKS - 1) * self.sfb_pitch + SF_ATOM, 1024
        )
        # FC1: gate exchange; FC2: per-warp bf16 transpose; two, by job parity
        self.gsz = max(64 * nb * 4, nb * ROWS * 2)
        self.own_hint = own_hint
        self.acc_col = 0
        # scales of ring slot ``i`` at ``sfa_col + i * SF_COLS`` (SFA, then
        # SFB): a slot's copies must not wait for the previous stage's UMMAs
        self.sfa_col = NACC * nb
        cap = umma.smem_capacity()
        n = 2
        while (
            self.sfa_col + (n + 1) * SF_COLS <= umma.TMEM_COLS
            and self._place(n + 1) <= cap
        ):
            n += 1
        self.nstages = n
        assert self._place(n) <= cap, self.smem
        # own tables: the experts' row masks live in the ring while the
        # tables are built
        self.mask = 0
        if own_hint:
            assert geo.local_experts * self.mw * 4 <= n * self.stage

    def _place(self, nstages: int) -> int:
        """The offsets past a ring of `nstages` stages; returns the smem
        size."""
        self.gbuf = nstages * self.stage
        self.alpha = self.gbuf + 2 * self.gsz
        # per virtual expert: expert | first list position << 9 | tokens << 25
        self.vinfo = self.alpha + 2 * self.local_experts * 4
        self.wsum = self.vinfo + self.nvmax * 4
        # own tables: list position of each expert's first pair, then the
        # pairs (row * SLOTS + slot, rows enumerated as source * own_hint +
        # token) by expert, then row
        self.pbase = self.wsum + WARPS * 4
        self.list = self.pbase + (self.local_experts * 4 if self.own_hint else 0)
        self.queue = round_up(self.list + self.pairs * 2, 16)
        self.bar = round_up(self.queue + QUEUE * 4, 8)
        self.nbar = 2 * nstages + 2 * NACC
        self.misc = self.bar + self.nbar * 8
        self.misc_words = _M_STAGED + nstages
        self.smem = self.misc + self.misc_words * 4
        return self.smem


def _stage_ptx(nb: int, sfb_off: int, sfb_pitch: int) -> str:
    """One stage's tcgen05 issue as a single block run by the whole warp, one
    elected thread issuing: 10 SFA and 10 SFB scale copies, 10 UMMAs, the
    commits (the same thread must commit what it issued). Operands: stage smem
    address, accumulator, SFA and SFB TMEM addresses, first-UMMA accumulate
    flag, instruction descriptor, slot-free mbarrier, accumulator-full
    mbarrier (committed if nonzero). Descriptors are offsets from one base:
    smem addresses stay below 2^18. CuTe's `cute.gemm` / `cute.copy` elect
    a thread per instruction, which costs 3-11% here."""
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


@dsl_user_op
def _fence_before(*, loc=None, ip=None):
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC, loc=loc, ip=ip)


@dsl_user_op
def _fence_after(*, loc=None, ip=None):
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC, loc=loc, ip=ip)


def _sptr(addr, dtype=Int32, align=4):
    return cute.make_ptr(dtype, addr, _SMEM, assumed_align=align)


def _gptr(addr, dtype=Int32, align=4):
    return cute.make_ptr(dtype, addr, _GMEM, assumed_align=align)


def _smem(addr, n, dtype=Int32, align=4):
    """The `n` values at smem byte address `addr`."""
    return cute.make_tensor(_sptr(addr, dtype, align), cute.make_layout(n))


def _gmem(addr, shape, dtype=Int32, align=4):
    return cute.make_tensor(_gptr(addr, dtype, align), cute.make_layout(shape))


def _ldg(addr, dtype=Int32, **kw):
    return cute.arch.load(_gptr(addr, dtype), dtype, **kw)


def _atom_inc(addr):
    """Relaxed gpu-scope fetch-and-increment of the global word at `addr`."""
    return cute.arch.atomic_add(_gptr(addr), Int32(1), sem="relaxed", scope="gpu")


def _landed(addr, n=1, stride=4, vec=1, mask=None):
    """Words of the Lamport dispatch's landing rows (`ptx.ld_landed`)."""
    return ptx.ld_landed(addr, mask, n, stride, vec, DISPATCH_SENTINEL)


class TcGemm:
    """FC1 + FC2 of up to `max_recv` received rows in one launch."""

    def __init__(
        self,
        num_ctas: int,
        cap: int,
        geo: EpGeometry,
        max_recv: int,
        own_hint: int = 0,
        evict_first: bool = True,
        lamport: bool = False,
    ):
        """`own_hint` > 0: the tables come from the received routing of up
        to that many tokens per source instead of DispatchSort's tile tables
        (which may then be empty), and the kernel is launched at
        DispatchSort's start: it waits for the exchange flags itself instead
        of for DispatchSort; `evict_first`: the weight copies are L2
        evict-first; `lamport` (with `own_hint`): the rows came by the Lamport
        dispatch, `own_hint` slots per source: every word is read from the
        landing rows, polled until it landed, instead of after the
        exchange."""
        self.G = num_ctas
        self.cap = cap
        self.geo = geo
        self.nb = NB
        self.own_hint = own_hint
        self.early = own_hint > 0
        self.evict_first = evict_first
        self.lamport = lamport
        assert not lamport or own_hint
        self.sl = SymmLayout(cap, geo)
        self.ll = LocalLayout(cap, geo)
        self.L = _Layout(geo, max_recv, NB, own_hint)
        assert self.L.max_tiles <= self.ll.max_tiles and own_hint <= cap
        self.text = _stage_ptx(NB, self.L.sfb_off, self.L.sfb_pitch)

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

    def _misc(self, base):
        return _smem(base + self.L.misc, self.L.misc_words)

    @cute.jit
    def _claim(self, flags):
        """Lane 0: the next global job number (one claim per CTA past the
        call's last job); other lanes 0."""
        v = Int32(0)
        if cute.arch.lane_idx() == 0:
            v = _atom_inc(flags + _F_CLAIM * 4)
        return v

    @cute.jit
    def _job(self, base, k):
        """This CTA's `k`-th job (posted by the producer warp): FC1 jobs
        `c < 10 nu` are `(c // 10, c % 10)`, then FC2 jobs, all by
        virtual expert; from `20 nu` on: no more jobs."""
        qlen = self._misc(base).iterator + _M_QLEN
        while cute.arch.load(qlen, Int32, sem="acquire", scope="cta") <= k:
            pass
        return _smem(base + self.L.queue, QUEUE)[k % QUEUE]

    @cute.jit
    def _bar(self, base, i):
        return _sptr(base + self.L.bar + i * 8, Int64, 8)

    @cute.jit
    def _info(self, base, v):
        """(local expert, first perm position, tokens) of virtual expert
        `v`."""
        x = _smem(base + self.L.vinfo, self.L.nvmax)[v]
        return x & 511, (x >> 9) & 65535, x >> 25

    @cute.jit
    def _pair(self, lws, base, pos):
        """(received row, expanded index row * SLOTS + slot) of list position
        `pos`; with the Lamport dispatch the second is the landing rows' pair
        index instead."""
        res = (Int32(0), Int32(0))
        if cutlass.const_expr(self.lamport):
            p = Int32(_smem(base + self.L.list, self.L.pairs, Uint16, 2)[pos])
            r = p // SLOTS
            q = r // self.own_hint
            res = (q * self.cap + r - q * self.own_hint, p)
        elif cutlass.const_expr(self.own_hint):
            p = Int32(_smem(base + self.L.list, self.L.pairs, Uint16, 2)[pos])
            r = p // SLOTS
            q = r // self.own_hint
            row = q * self.cap + r - q * self.own_hint
            res = (row, row * SLOTS + p - r * SLOTS)
        else:
            ex = _ldg(lws + self.ll.perm + Int64(pos) * 4)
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
        misc = self._misc(base)

        ns = L.nstages
        if tidx == 0:
            for i in cutlass.range_constexpr(ns):
                cute.arch.mbarrier_init(self._bar(base, i), 2)
                cute.arch.mbarrier_init(self._bar(base, ns + i), 1)
            for a in cutlass.range_constexpr(NACC):
                cute.arch.mbarrier_init(self._bar(base, 2 * ns + a), 1)
                cute.arch.mbarrier_init(self._bar(base, 2 * ns + NACC + a), EPI_WARPS)
            for i in cutlass.range_constexpr(ns):
                misc[_M_STAGED + i] = Int32(0)
            misc[_M_QLEN] = Int32(0)
            cute.arch.mbarrier_init_fence()
        if warp == MMA_WARP:
            cute.arch.alloc_tmem(umma.TMEM_COLS, misc.iterator + _M_TMEM)
            cute.arch.relinquish_tmem_alloc_permit()
        alphas = []
        for k in cutlass.range_constexpr(
            (2 * self.geo.local_experts + THREADS - 1) // THREADS
        ):
            i = cutlass.min(tidx + THREADS * k, 2 * self.geo.local_experts - 1)
            src = alpha1 + Int64(i) * 4
            if i >= self.geo.local_experts:
                src = alpha2 + Int64(i - self.geo.local_experts) * 4
            alphas.append(_ldg(src, Float32))
        # the previous call's TcGemm set them; claim before the exchange lands
        if tidx == 0:
            misc[_M_TAG] = _ldg(flags, sem="relaxed", scope="sys") + 1
            misc[_M_CBASE] = _ldg(flags + _F_BASE * 4, sem="relaxed", scope="sys")
        if warp == PROD_WARP:  # noqa: SIM102
            if cute.arch.lane_idx() == 0:
                misc[_M_FIRST] = _atom_inc(flags + _F_CLAIM * 4)
        par = Int32(0)
        if cutlass.const_expr(self.own_hint):
            # the previous Combine set the epoch; read before the exchange lands
            par = _ldg(lws + self.ll.epoch, sem="relaxed", scope="sys") & 1
            mask = _smem(base + L.mask, self.geo.local_experts * L.mw)
            i = tidx
            while i < self.geo.local_experts * L.mw:
                mask[i] = Int32(0)
                i += THREADS
        _fence_before()
        cute.arch.barrier()
        _fence_after()
        if cutlass.const_expr(self.early):
            if cutlass.const_expr(not self.lamport):
                self._wait_exchange(local, lws)
        else:
            cute.arch.griddepcontrol_wait()
        land = local
        if cutlass.const_expr(self.lamport):
            land = local + Int64(par) * self.sl.lset

        alpha = _smem(base + L.alpha, 2 * self.geo.local_experts, Float32)
        for k in cutlass.range_constexpr(len(alphas)):
            i = tidx + THREADS * k
            if i < 2 * self.geo.local_experts:
                alpha[i] = alphas[k]
        if cutlass.const_expr(self.own_hint):
            self._tables_own(local, land, par, rank, base)
        else:
            self._tables(lws, base)
        nu = misc[_M_NV]
        if warp < EPI_WARPS:
            self._epilogue(local, land, lws, gs2_ptr, acc, rq, rs, wfl, base, nu)
        if warp == MMA_WARP:
            self._mma(base, nu)
        if warp == STG_WARP or warp == STG_WARP + 1:
            self._stage(local, land, lws, rq, rs, wfl, flags, base, nu)
        if warp == PROD_WARP:
            self._produce(tmap13, w13_sf, tmap2, w2_sf, flags, base, nu)
        _fence_before()
        cute.arch.barrier()
        if warp == MMA_WARP:
            _fence_after()
            cute.arch.dealloc_tmem(
                cute.arch.retrieve_tmem_ptr(Float32, 16, misc.iterator + _M_TMEM),
                umma.TMEM_COLS,
            )
        if cutlass.const_expr(self.early):
            # complete only after DispatchSort, as Combine's wait assumes
            cute.arch.griddepcontrol_wait()

    @cute.jit
    def _wait_exchange(self, local, lws):
        """Thread q < num_ranks waits for source q's rows and routing
        (as DispatchSort does), then the CTA syncs."""
        tidx, _, _ = cute.arch.thread_idx()
        if tidx < self.geo.num_ranks:
            target = _ldg(lws + self.ll.epoch, sem="relaxed", scope="sys") + 1
            cnt = _gptr(local + self.sl.disp_cnt + tidx * 4)
            while cute.arch.load(cnt, Int32, sem="relaxed", scope="sys") - target < 0:
                pass
            cute.arch.load(cnt, Int32, sem="acquire", scope="sys")
        cute.arch.barrier()

    @cute.jit
    def _tables(self, lws, base):
        """All threads: the virtual experts (`vinfo`, their count in
        `misc`): each tile of DispatchSort's tables in chunks of up to `nb`
        tokens, in tile order."""
        L, ll = self.L, self.ll
        nb = self.nb
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = tidx % 32
        misc = self._misc(base)
        wsum = _smem(base + L.wsum, WARPS)
        vinfo = _smem(base + L.vinfo, L.nvmax)
        nt = _ldg(lws + ll.ntiles)
        exps = []
        lims = []
        for k in cutlass.range_constexpr(L.tpt):
            t = cutlass.min(tidx * L.tpt + k, L.max_tiles - 1)
            exps.append(_ldg(lws + ll.tile_expert + t * 4))
            lims.append(_ldg(lws + ll.tile_limit + t * 4))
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
            y = cute.arch.shuffle_sync_up(x, 1 << d)
            if lane >= (1 << d):
                x = x + y
        if lane == 31:
            wsum[warp] = x
        cute.arch.barrier()
        pre = Int32(0)
        tot = Int32(0)
        for w in cutlass.range_constexpr(WARPS):
            ws = wsum[w]
            if w < warp:
                pre = pre + ws
            tot = tot + ws
        vb = x - own + pre
        for k in cutlass.range_constexpr(L.tpt):
            t = tidx * L.tpt + k
            c = cnts[k]
            j = Int32(0)
            while nb * j < c:
                vinfo[vb + j] = (
                    exps[k]
                    | ((t * TILE_M + nb * j) << 9)
                    | (cutlass.min(c - nb * j, nb) << 25)
                )
                j += 1
            vb = vb + j
        if tidx == 0:
            misc[_M_NV] = tot
        cute.arch.barrier()

    @cute.jit
    def _tables_own(self, local, land, par, rank, base):
        """All threads: like `_tables`, but from the received routing (rows
        `source * own_hint + token`): a row mask per local expert, then
        chunks of up to `nb` of each expert's pairs by row, the experts in
        order, and the pair list (`list`). The Lamport dispatch sends every
        row (-1 ids past a source's tokens) into the landing set `land`."""
        L, sl = self.L, self.sl
        nb = self.nb
        hm = self.own_hint
        mw = L.mw
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = tidx % 32
        misc = self._misc(base)
        mask = _smem(base + L.mask, self.geo.local_experts * mw)
        wsum = _smem(base + L.wsum, WARPS)
        vinfo = _smem(base + L.vinfo, L.nvmax)
        pbase = _smem(base + L.pbase, self.geo.local_experts)
        plist = _smem(base + L.list, L.pairs, Uint16, 2)
        lo_e = rank * self.geo.local_experts
        ms = []
        ids = []
        if cutlass.const_expr(self.lamport):
            on = Int32(0)
            for k in cutlass.range_constexpr(L.npt):
                on = on | (Int32(tidx + THREADS * k < L.pairs) << k)
            ids = _landed(land + sl.lids + tidx * 4, L.npt, THREADS * 4, 1, on)
        else:
            rm = local + sl.recv_m + par * RECV_M_SET
            ms = [
                _ldg(rm + q * 4, sem="relaxed", scope="sys")
                for q in range(self.geo.num_ranks)
            ]
            lids = local + sl.ids + Int64(par) * sl.ids_set
            for k in cutlass.range_constexpr(L.npt):
                p = cutlass.min(tidx + THREADS * k, L.pairs - 1)
                r = p // SLOTS
                q = r // hm
                row = Int64(q * self.cap + r - q * hm)
                ids.append(_ldg(lids + (row * SLOTS + p - r * SLOTS) * 4))
        les = []
        for k in cutlass.range_constexpr(L.npt):
            p = tidx + THREADS * k
            r = cutlass.min(p, L.pairs - 1) // SLOTS
            q = r // hm
            le = ids[k] - lo_e
            ok = Int32(p < L.pairs)
            if cutlass.const_expr(not self.lamport):
                ok = ok * Int32(r - q * hm < pick(ms, q))
            ok = ok * Int32(le >= 0) * Int32(le < self.geo.local_experts)
            le = le * ok - (1 - ok)
            les.append(le)
            if ok != 0:
                cute.arch.red(
                    mask.iterator + (le * mw + r // 32),
                    Int32(1) << (r % 32),
                    op="or",
                    dtype="b32",
                    sem="relaxed",
                    scope="cta",
                )
        cute.arch.barrier()
        c = Int32(0)
        if tidx < self.geo.local_experts:
            for w in cutlass.range_constexpr(mw):
                c = c + cute.arch.popc(mask[tidx * mw + w])
        nv = (c + nb - 1) // nb
        own = (c << 16) | nv
        x = own
        for d in cutlass.range_constexpr(5):
            y = cute.arch.shuffle_sync_up(x, 1 << d)
            if lane >= (1 << d):
                x = x + y
        if lane == 31:
            wsum[warp] = x
        cute.arch.barrier()
        pre = Int32(0)
        tot = Int32(0)
        for w in cutlass.range_constexpr(WARPS):
            ws = wsum[w]
            if w < warp:
                pre = pre + ws
            tot = tot + ws
        ex = x - own + pre
        pb = ex >> 16
        vb = ex & 0xFFFF
        if tidx < self.geo.local_experts:
            pbase[tidx] = pb
            j = Int32(0)
            while j < nv:
                vinfo[vb + j] = (
                    tidx | ((pb + nb * j) << 9) | (cutlass.min(c - nb * j, nb) << 25)
                )
                j += 1
        if tidx == 0:
            misc[_M_NV] = tot & 0xFFFF
        cute.arch.barrier()
        for k in cutlass.range_constexpr(L.npt):
            p = tidx + THREADS * k
            le = cutlass.max(les[k], 0)
            r = cutlass.min(p, L.pairs - 1) // SLOTS
            pos = pbase[le]
            for w in cutlass.range_constexpr(mw):
                bits = mask[le * mw + w]
                if r // 32 == w:
                    bits = bits & ((1 << (r % 32)) - 1)
                if r // 32 < w:
                    bits = Int32(0)
                pos = pos + cute.arch.popc(bits)
            if les[k] >= 0:
                plist[pos] = Uint16(p)
        cute.arch.barrier()

    @cute.jit
    def _issue(self, s, tmap, row0, z, sfsrc, base):
        """Producer warp: weights of stage `s` into ring slot `s % nstages`:
        128 rows from `row0` and 64 B K chunks `z..` of `tmap`, then the
        stage's 10 scale atoms from `sfsrc`."""
        lane = cute.arch.lane_idx()
        ns = self.L.nstages
        slot = s % ns
        if s >= ns:
            self._wait(self._bar(base, ns + slot), ((s // ns) + 1) & 1)
        if lane == 0:
            full = self._bar(base, slot)
            dst = base + slot * self.L.stage
            cute.arch.mbarrier_arrive_and_expect_tx(full, STAGE_TX)
            ef = self.evict_first
            fb = full.toint()
            umma.tma_3d(dst, tmap, Int32(0), row0, Int32(z), fb, ef)
            umma.bulk_g2s(dst + A_BYTES, sfsrc, SFA_BYTES, fb, ef)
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
        misc = self._misc(base)
        queue = _smem(base + self.L.queue, QUEUE)
        cbase = misc[_M_CBASE]
        total = nu * (FC1_JOBS + FC2_JOBS)
        nxt = misc[_M_FIRST]
        if nu == 0:  # noqa: SIM102
            if cute.arch.lane_idx() == 0:
                _atom_inc(flags + _F_BASE * 4)
        s = Int32(0)
        k = Int32(0)
        done = Int32(0)
        while done == Int32(0):
            c = cute.arch.shuffle_sync(nxt, 0) - cbase
            if c < 0:
                c = total
            if cute.arch.lane_idx() == 0:
                queue[k % QUEUE] = c
                cute.arch.store(
                    misc.iterator + _M_QLEN, k + 1, sem="release", scope="cta"
                )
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
        while Int32(cute.arch.mbarrier_try_wait(bar, parity)) == 0:
            pass

    @cute.jit
    def _mma_stage(self, s, a, acc0, last, idesc, taddr, base):
        """MMA warp: the 10 K-64 UMMAs of stage `s` into accumulator `a`
        (`acc0`: the first one accumulates too), then frees the slot and,
        for the job's `last` stage, signals the accumulator."""
        ns = self.L.nstages
        slot = s % ns
        self._wait(self._bar(base, slot), (s // ns) & 1)
        _fence_after()
        sfa = taddr + self.L.sfa_col + slot * SF_COLS
        _issue_stage(
            base + slot * self.L.stage,
            taddr + self.L.acc_col + a * self.nb,
            sfa,
            sfa + 4 * CHUNKS,
            acc0,
            idesc,
            self._bar(base, ns + slot).toint(),
            self._bar(base, 2 * ns + a).toint() * last,
            text=self.text,
        )

    @cute.jit
    def _mma(self, base, nu):
        """MMA warp: an FC1 job accumulates its 4 stages into one accumulator
        (`NACC` of them, `nb` columns each), an FC2 job each stage into
        its own; N is the virtual expert's token count rounded up to 8."""
        taddr = self._misc(base)[_M_TMEM]
        ns = self.L.nstages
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
                        self._bar(base, 2 * ns + NACC + a),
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
                for _h in cutlass.range_constexpr(FP):
                    a = ka % NACC
                    if ka >= NACC:
                        self._wait(
                            self._bar(base, 2 * ns + NACC + a),
                            ((ka // NACC) + 1) & 1,
                        )
                    self._mma_stage(s, a, Int32(0), Int32(1), idesc, taddr, base)
                    s += 1
                    ka += 1
            k += 1

    @cute.jit
    def _publish(self, s, base, fc2: bool):
        """Staging warp: stage `s`'s B operand is in place."""
        slot = s % self.L.nstages
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == 0:
            if cutlass.const_expr(fc2):
                cute.arch.store(
                    self._misc(base).iterator + (_M_STAGED + slot),
                    s + 1,
                    sem="release",
                    scope="cta",
                )
            cute.arch.mbarrier_arrive(self._bar(base, slot))

    @cute.jit
    def _stage(self, local, land, lws, rq, rs, wfl, flags, base, nu):
        """Staging warp `k`: B operands of stages `k, k + 2, ...`: the FC1
        stages' K slices of the job's received rows, the FC2 stages' FC1
        intermediates (once the job's FC1 flags carry this call's tag)."""
        sl = self.sl
        xs = local + sl.x
        sfs = local + sl.sf
        if cutlass.const_expr(self.lamport):
            xs = land + sl.lx
            sfs = land + sl.lsf
        warp = cute.arch.thread_idx()[0] // 32
        lane = cute.arch.lane_idx()
        kw = warp - STG_WARP
        ns = self.L.nstages
        tag = self._misc(base)[_M_TAG]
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
                row, ex = self._pair(lws, base, start + cutlass.min(lane, cnt - 1))
                if cutlass.const_expr(self.lamport):
                    row = ex // SLOTS
                row = Int64(row)
                q = kw
                while q < FC1_STAGES:
                    sq = s + q
                    b = self._load_b(
                        xs + row * X_BYTES + q * SLICE,
                        sfs + row * SF_BYTES + q * SLICE_SF,
                        self.lamport,
                    )
                    if sq >= ns:
                        self._wait(self._bar(base, ns + sq % ns), ((sq // ns) + 1) & 1)
                    self._store_b(b, lane, cnt, base + (sq % ns) * self.L.stage)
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
    def _load_b(self, src, ssrc, landed: bool = False):
        """This lane's token's K slice (320 B at `src`) and its scales (40 B
        at `ssrc`); `landed`: from Lamport landing rows, polled."""
        d = cute.make_rmem_tensor((4, SLICE // 16), Int32)
        if cutlass.const_expr(landed):
            v = _landed(src, SLICE // 16, 16, 4)
            for j in cutlass.range_constexpr(SLICE // 16):
                for i in cutlass.range_constexpr(4):
                    d[i, j] = v[4 * j + i]
        else:
            cute.autovec_copy(_gmem(src, (4, SLICE // 16), align=16), d)
        sf = cute.make_rmem_tensor(SLICE_SF // 4, Int32)
        if cutlass.const_expr(landed):
            v = _landed(ssrc, SLICE_SF // 8, 8, 2)
            for i in cutlass.range_constexpr(SLICE_SF // 4):
                sf[i] = v[i]
        else:
            cute.autovec_copy(_gmem(ssrc, SLICE_SF // 4, align=8), sf)
        return d, sf

    @cute.jit
    def _store_b(self, b, c, cnt, st):
        """Column `c` (if below `cnt`) of stage `st`'s B operand and its
        scale rows from `_load_b`: 16 B K columns `nb` columns apart, the
        scale rows `sfb_pitch` apart."""
        d, sf = b
        if c < cnt:
            dst = cute.make_tensor(
                _sptr(st + B_OFF + c * 16, align=16),
                cute.make_layout((4, SLICE // 16), stride=(1, 4 * self.nb)),
            )
            cute.autovec_copy(d, dst)
            sfd = cute.make_tensor(
                _sptr(st + self.L.sfb_off + c * 16),
                cute.make_layout(SLICE_SF // 4, stride=self.L.sfb_pitch // 4),
            )
            cute.autovec_copy(sf, sfd)

    @cute.jit
    def _stage_fc2(self, g, s, rq, rs, wfl, flags, tag, base, nu):
        """Staging warp: FC2 job `g`'s intermediates into stages `s ..`
        (one per 128-row w2 block of the job, the same B operand)."""
        lane = cute.arch.lane_idx()
        ns = self.L.nstages
        v = g // FC2_JOBS
        _, start, cnt = self._info(base, v)
        fl = _gptr(wfl + (v * JOB_FLAGS + lane % JOB_FLAGS) * 4)
        ok = Int32(0)
        while ok == Int32(0):
            got = cute.arch.load(fl, Int32, sem="acquire", scope="gpu")
            ok = Int32(cute.arch.vote_all_sync(got == tag))
        cute.arch.sync_warp()
        pos = start + cutlass.min(lane, cnt - 1)
        b = self._load_b(rq + Int64(pos) * I_ROW, rs + Int64(pos) * IS_ROW)
        for h in cutlass.range_constexpr(FP):
            sh = s + h
            if sh >= ns:
                self._wait(self._bar(base, ns + sh % ns), ((sh // ns) + 1) & 1)
        for h in cutlass.range_constexpr(FP):
            self._store_b(b, lane, cnt, base + ((s + h) % ns) * self.L.stage)
        for h in cutlass.range_constexpr(FP):
            self._publish(s + h, base, True)
        if lane == 0:  # noqa: SIM102
            # the call's last FC2 job to read its intermediates advances the
            # tag and the job numbers (every CTA claims once past the last job)
            if _atom_inc(flags + _F_USED * 4) + 1 == nu * FC2_JOBS:
                cute.arch.store(_gptr(flags + _F_USED * 4), Int32(0))
                cute.arch.store(
                    _gptr(flags + _F_BASE * 4),
                    self._misc(base)[_M_CBASE] + nu * (FC1_JOBS + FC2_JOBS) + self.G,
                )
                cute.arch.store(_gptr(flags), tag)

    @cute.jit
    def _epilogue(self, local, land, lws, gs2_ptr, acc, rq, rs, wfl, base, nu):
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = tidx % 32
        misc = self._misc(base)
        alpha = _smem(base + L.alpha, 2 * self.geo.local_experts, Float32)
        gs2 = _ldg(gs2_ptr, Float32)
        tag = misc[_M_TAG]
        tl = misc[_M_TMEM] + ((warp * 32) << 16) + L.acc_col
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
                al = alpha[e]
                ta = self._acc_wait(base, tl, ka)
                # token groups of 4: warps 0-1 (up rows) take the even ones,
                # warps 2-3 (gate rows) the odd ones; slot c of gbuf holds the
                # half of token c the other pair needs
                gb = _smem(gbuf, L.gsz // 4)
                odd = warp // 2
                g = 1 - odd
                while 4 * g < cnt:
                    x = umma.ld_acc(ta + 4 * g, 4)
                    for i in cutlass.range_constexpr(4):
                        gb[(4 * g + i) * 64 + tidx % 64] = x[i]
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
                    cute.arch.store(
                        _gptr(wfl + (v * JOB_FLAGS + jb) * 4),
                        tag,
                        sem="release",
                        scope="gpu",
                    )
                s += FC1_STAGES
                ka += 1
            else:
                g = c - nu * FC1_JOBS
                e, start, cnt = self._info(base, g // FC2_JOBS)
                al = alpha[self.geo.local_experts + e]
                n, p = self._pair(lws, base, start + cutlass.min(lane, cnt - 1))
                if cutlass.const_expr(self.lamport):
                    twl = ptx.as_f32(_landed(land + self.sl.lw + Int64(p) * 4)[0])
                else:
                    twl = _ldg(local + self.sl.w + Int64(p) * 4, Float32)
                cute.arch.barrier(barrier_id=_EPI_BAR, number_of_threads=128)
                for h in cutlass.range_constexpr(FP):
                    ta = self._acc_wait(base, tl, ka)
                    staged = misc.iterator + (_M_STAGED + s % L.nstages)
                    while (
                        cute.arch.load(staged, Int32, sem="acquire", scope="cta")
                        < s + 1
                    ):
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
        """Epilogue warps: TMEM address of accumulator use `ka` once it is
        full."""
        a = ka % NACC
        self._wait(self._bar(base, 2 * self.L.nstages + a), (ka // NACC) & 1)
        _fence_after()
        return tl + a * self.nb

    @cute.jit
    def _acc_free(self, base, ka):
        """Epilogue warps: accumulator use `ka` is read."""
        _fence_before()
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == 0:
            cute.arch.mbarrier_arrive(
                self._bar(base, 2 * self.L.nstages + NACC + ka % NACC)
            )

    @cute.jit
    def _fc1_out(self, v, g, gbuf, start, cnt, jb, a1, gs2, rq, rs):
        """Epilogue warps: SwiGLU of intermediates `64 jb + tidx % 64` of
        token group `g` (`v`: own rows, gbuf: the other half), NVFP4 into
        the intermediates of the tokens' perm positions. The group's 4 tokens
        run without branches so their shuffle and MUFU chains overlap."""
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        odd = tidx // 64
        f = tidx % 64
        other = _smem(gbuf, self.L.gsz // 4, Float32)
        hv = []
        for i in cutlass.range_constexpr(4):
            own = ptx.as_f32(v[i]) * a1
            oth = other[(4 * g + i) * 64 + f] * a1
            up = own
            gate = oth
            if odd != 0:
                up = oth
                gate = own
            e = cute.math.exp2(
                gate * Float32(-1.4426950408889634), approx=True, ftz=True
            )
            sig = cute.arch.rcp_approx(Float32(1.0) + e)
            hv.append(gate * sig * up)
        amaxs = [cute.math.absf(h) for h in hv]
        for o in cutlass.range_constexpr(4):
            amaxs = [
                cutlass.max(x, cute.arch.shuffle_sync_bfly(x, 1 << o)) for x in amaxs
            ]
        for i in cutlass.range_constexpr(4):
            sfb = ptx.f32_to_e4m3(amaxs[i] * Float32(1.0 / 6.0) * gs2)
            sff = ptx.e4m3_to_f32(sfb)
            qs = cutlass.min(
                cute.arch.rcp_approx(sff) * gs2, Float32(3.40282346638528859812e38)
            )
            hq = hv[i] * qs
            hn = cute.arch.shuffle_sync_down(hq, 1)
            byte = _e2m1x2(hq, hn)
            word = byte | (cute.arch.shuffle_sync_down(byte, 2) << 8)
            word = word | (cute.arch.shuffle_sync_down(byte, 4) << 16)
            word = word | (cute.arch.shuffle_sync_down(byte, 6) << 24)
            word8 = cute.arch.shuffle_sync_down(word, 8)
            if lane % 16 == 0 and 4 * g + i < cnt:
                pos = start + 4 * g + i
                q = cute.make_rmem_tensor(2, Int32)
                q[0] = word
                q[1] = word8
                cute.autovec_copy(
                    q,
                    _gmem(
                        rq + Int64(pos) * I_ROW + jb * 32 + (f // 16) * 8, 2, align=8
                    ),
                )
                cute.arch.store(
                    _gptr(rs + Int64(pos) * IS_ROW + jb * 4 + f // 16, Uint8, 1),
                    Uint8(sfb),
                )

    @cute.jit
    def _fc2_out(self, ta, ka, cnt, jo, a2, n, twl, buf, acc, base):
        """Router-weighted bf16 of the job's tokens' output columns
        `128 jo + tidx` (accumulator `ta`, freed once read) through this
        warp's `buf` (token-major, 64 B per token), reduced into `acc`
        16 B at a time; lane `c` holds token `c`'s received row `n` and
        router weight `twl`."""
        lane = cute.arch.lane_idx()
        warp = cute.arch.thread_idx()[0] // 32
        bw = _smem(buf, self.nb * 16)
        g = Int32(0)
        while 8 * g < cnt:
            v = umma.ld_acc(ta + 8 * g, 8)
            vals = []
            for i in cutlass.range_constexpr(8):
                wc = cute.arch.shuffle_sync(twl, 8 * g + i)
                vals.append(ptx.as_f32(v[i]) * (a2 * wc))
            vns = [cute.arch.shuffle_sync_down(x, 1) for x in vals]
            if lane % 2 == 0:
                for i in cutlass.range_constexpr(8):
                    bw[(8 * g + i) * 16 + lane // 2] = ptx.pack_bf16x2(vals[i], vns[i])
            g += 1
        cute.arch.sync_warp()
        self._acc_free(base, ka)
        v4 = ir.VectorType.get([4], Int32.mlir_type)
        r = Int32(0)
        while 32 * r < 4 * cnt:
            it = lane + 32 * r
            nc = cute.arch.shuffle_sync(n, it // 4)
            if it < 4 * cnt:
                x = cute.arch.load(_sptr(buf + it * 16, align=16), v4)
                cute.arch.red(
                    _gptr(
                        acc
                        + (Int64(nc) * HIDDEN + jo * ROWS + warp * 32 + (it % 4) * 8)
                        * 2,
                        align=16,
                    ),
                    x,
                    op="add",
                    dtype="bf16x2",
                    sem="relaxed",
                    scope="gpu",
                )
            r += 1
        cute.arch.sync_warp()


def tensor_maps(w13, w2):
    """TMA descriptors of a layer's w13 and w2 for `TcGemm`."""
    return (
        umma.sw64_tensor_map(w13, ROWS, KC // 128),
        umma.sw64_tensor_map(w2, ROWS, INTER // 128),
    )
