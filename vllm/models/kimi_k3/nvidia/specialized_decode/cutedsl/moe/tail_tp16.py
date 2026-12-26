# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""FastTail7: the TP16 MoE tail for 5..8 published rows, bit-identical to the default
WaveMoeTailExact.

Each CTA polls the 16 latent / RS mailbox sources of its tokens and sums them in source
order from +0 in one
inline-PTX block (poll_seg_shared). The RMS square sums use add.rn.f32.bf16 (exact). The
normalize step uses the
compensated inverse with a div.rn fallback for tiny and nonfinite totals; tokens past
the batch get a total of 1
and a +0 input.

GEMV operands: prepare packs the weights as zero-padded row-pair tiles
(`[row pair][slice][quad][vlane][4][2]`: one
word holds a column of two rows), loaded by one bulk TMA copy per CTA; slice 0 enters
registers during the RMS
exchange and slice 1 after the GEMV's x loads. The normalized input is stored as
token-pair words (token 2 tp and
2 tp + 1 of one column), so one (weight, x) register pair feeds 4 FMAs with static half
selectors. Each FMA chain
runs over (slice, column) in the default kernel's order and the butterfly keeps its lane
tree; row-pair / token-pair
slots are XOR-swizzled by lane bits 3 / 2 (address-only), so butterfly stages 8 and 4
need no selects and stages 2
and 1 resolve the half selectors with selects. Virtual lanes 28..31 have literal +0 in
both operands, so their FMA
chains stay +0 even if real inputs contain nonfinite values. The owner rounds its GEMV
total and adds the RS value
with a native BF16 add (exact for all BF16 input pairs, including nonfinite values and
signed zero).

Each poller stores its raw BF16 sums right after its T push and arrives on a CTA-local
mbarrier (bar + 3); 224
normalize threads wait on it, each sums one token's T values, and adjacent lanes
exchange the two inverses.
"""

import os

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64

import vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives as prim
import vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.watchdog as wd
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    alloc,
    asm,
    bf16,
    bits_float,
    copy_g2s,
    init_barriers,
    inv_rms,
    launch,
    load_words,
    pack_pair,
    round_pair_square,
    smem_words,
    store_shared_words,
    store_words,
    thread,
    view,
    wait,
)

CAP, H, SHARD, TP = 64, 3584, 448, 16
SENT = 0x80000000
XSWAP = 1  # column c of a token-pair x word group sits in slot c ^ XSWAP


@asm()
def store_shared_u16(pointer, value):
    return (
        "{ .reg .b16 h; cvt.u16.u32 h, $1; st.shared.b16 [$0], h; }",
        "r,r,~{memory}",
        (pointer, Uint32(value)),
    )


@asm(Float32, pure=True)
def add_bf16(word, c, *, high=False):
    """One BF16 half of `word` + FP32 `c` (add.rn.f32.bf16): the BF16 value is exact in
    FP32, so this is the FP32
    add c + x with one rounding, without unpacking."""
    half = "h" if high else "l"
    code = f"{{ .reg .b16 l,h; mov.b32 {{l,h}},$1; add.rn.f32.bf16 $0,{half},$2; }}"
    return code, "=f,r,f", (Uint32(word), Float32(c))


@asm(Uint32, pure=True)
def owner_bf16(total, rs_word):
    """Round the GEMV total, add the already-rounded RS value in BF16, return its bits."""
    code = (
        "{ .reg .b16 y, l, r; cvt.rn.bf16.f32 y, $1; mov.b32 {l,r}, $2; "
        "add.rn.bf16 y, y, r; cvt.u32.u16 $0, y; }"
    )
    return code, "=r,f,r", (Float32(total), Uint32(rs_word))


@asm(Float32, pure=True)
def fma_bf16_sel(a, b, c, *, a_high=False, b_high=False):
    """fma.rn.f32.bf16 with independent half selectors for the two BF16 operands."""
    code = "{ .reg .b16 al,ah,bl,bh; mov.b32 {al,ah},$1; mov.b32 {bl,bh},$2; "
    code += (
        f"fma.rn.f32.bf16 $0,a{'h' if a_high else 'l'},b{'h' if b_high else 'l'},$3; }}"
    )
    return code, "=f,r,r,f", (Uint32(a), Uint32(b), Float32(c))


@asm(Uint32)
def mapa_shared(pointer, peer):
    """Peer CTA's shared::cluster address of a local shared pointer (side effects:
    computed where it stands)."""
    return "mapa.shared::cluster.u32 $0, $1, $2;", "=r,r,r", (pointer, Int32(peer))


@asm()
def st_async_mapped(dst, value, barrier):
    """One 4-byte st.async to a pre-mapped peer address, completing on the pre-mapped
    `barrier`."""
    code = "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [$0], $1, [$2];"
    return code, "r,f,r,~{memory}", (Uint32(dst), Float32(value), Uint32(barrier))


@asm(Int32)
def pin_i32(value):
    """Identity with side effects on a 32-bit value: materialized where it stands."""
    return "mov.b32 $0, $1;", "=r,r", (Int32(value),)


@asm(Int64)
def pin_i64(value):
    """Identity with side effects on a 64-bit value: materialized here."""
    return "mov.b64 $0, $1;", "=l,l", (Int64(value),)


@asm(Int32)
def try_wait_hint(barrier, hint):
    """Phase-0 parity probe (acquire.cluster) with a suspend-time hint in ns."""
    code = "{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[$1],0,$2; selp.u32 $0,1,0,p; }"
    return code, "=r,r,r,~{memory}", (barrier, Uint32(hint))


@cute.jit
def wait_hint(barrier):
    done = try_wait_hint(barrier, 1000000)
    wd_t41 = wd.start()
    while done == 0:
        done = try_wait_hint(barrier, 1000000)
        wd.check(wd_t41, "moe.tail_tp16.wait_hint", seen=done, address=wd.addr(barrier))
    wd.passed("moe.tail_tp16.wait_hint")


def poll_load(pointer):
    """One 16-byte volatile load of a mailbox fragment."""
    return load_words(pointer, count=4, volatile=True, word_type="u32")


@cute.jit
def exact_inverse_fast_first(total, eps):
    # The compensated path equals the div.rn path for normal finite totals; tiny,
    # nonfinite and NaN totals take
    # div.rn (rare branch).
    result = inv_rms(total, eps, m8=True)
    if (
        (total < Float32(2.0**-114))
        | (total >= Float32(float("inf")))
        | (total != total)
    ):
        result = inv_rms(total, eps)
    return result


@asm((Float32,) * 8 + (Uint64,))
def poll_seg_shared(
    active,
    base,
    stride_bytes,
    words,
    segs=(0, 4, 8, 12),
    prewait=True,
    batched=False,
    loop_all=False,
):
    """Sum sources 0..15 of the lane's mailbox fragment in order (add.rn.f32.bf16 per
    BF16 half, from +0), in
    segments starting at `segs`. words: the 16 first-pass fragments, 4 words each;
    source k is reloaded from
    base + k * stride_bytes while any of its words is the sentinel.

    Main path, per segment g: if no active lane of the warp has a fragment of g
    unpublished (vote.any), add g in
    place. Otherwise enter one slow block shared by all segments (bra.uni, with the
    segment index): it computes the
    lane's pending mask and the warp's OR (redux); with `prewait` it reloads every
    pending fragment until at most one
    source is pending in the warp; it then waits for the pending sources in order
    (per-lane predicated ld.volatile
    reloads, vote.any exit), adds each segment once its waits are done, skipping
    segments the main path already
    added, and jumps from the last pending source's wait into the straight-line suffix
    sum. Every column adds
    sources 0..15 in order from +0 exactly once. Requires a converged full warp; lanes
    with active == 0 never wait
    (their sums are unused). Outputs: $0..$7 the sums, $8 clock64 at the last wait's
    exit (0 if none)."""
    n = len(words) // 4
    w = lambda s, j: f"x{s}_{j}"  # noqa: E731
    # $0..$7 sums, $8 last-wait clock64, $9 base, $10 stride, $11 active, $12.. words
    W0 = 12
    starts = list(segs) + [n]
    G = len(starts) - 1

    def adds(s):
        return "".join(
            f"mov.b32 {{l,h}}, {w(s, j)}; add.rn.f32.bf16 ${2 * j}, l, ${2 * j}; "
            f"add.rn.f32.bf16 ${2 * j + 1}, h, ${2 * j + 1}; "
            for j in range(4)
        )

    def dirty(s, d):
        return f"setp.eq.u32 {d}, {w(s, 0)}, 0x80000000; " + "".join(
            f"setp.eq.or.u32 {d}, {w(s, j)}, 0x80000000, {d}; " for j in range(1, 4)
        )

    code = "{ .reg .pred q, d, m, act; .reg .b16 l, h; .reg .b32 t, pm, wm, gi; .reg .b64 a; "
    code += ".reg .b32 " + ", ".join(w(s, j) for s in range(n) for j in range(4)) + "; "
    code += "".join(
        f"mov.b32 {w(s, j)}, ${W0 + 4 * s + j}; " for s in range(n) for j in range(4)
    )
    if wd.ENABLED:  # K31_WATCHDOG=1 only (debug): spin start for the wait loops below
        code += ".reg .b64 wdt0; mov.u64 wdt0, %globaltimer; "
    code += "mov.u64 $8, 0; setp.ne.u32 act, $11, 0; " + "".join(
        f"mov.f32 ${i}, 0f00000000; " for i in range(8)
    )
    for g in range(G):  # main path: no taken branch when nothing is pending
        code += "setp.ne.u32 m, 0, 0; "
        for s in range(starts[g], starts[g + 1]):
            code += dirty(s, "d") + "or.pred m, m, d; "
        code += f"and.pred m, m, act; vote.sync.any.pred q, m, 0xffffffff; @q mov.u32 gi, {g}; @q bra.uni FTS_SLOW; "
        code += "".join(adds(s) for s in range(starts[g], starts[g + 1]))
    code += "bra.uni FTS_END; "
    code += "FTS_SLOW: mov.b32 pm, 0; "
    for s in range(n):
        code += dirty(s, "d") + f"selp.b32 t, {1 << s}, 0, d; or.b32 pm, pm, t; "
    code += "selp.b32 t, 0xffffffff, 0, act; and.b32 pm, pm, t; redux.sync.or.b32 wm, pm, 0xffffffff; "
    if prewait:
        # K31_TAILPOLL=3 (loop_all): the batched re-poll runs until nothing is pending, then
        # the segments from gi on are added straight-line (no ordered-wait chain). Bitwise.
        lim = 0 if loop_all else 1
        code += f"popc.b32 t, wm; setp.le.u32 q, t, {lim}; @q bra.uni FTS_PWE; FTS_PW: "
        if batched:
            # K31_TAIL_REPOLL=1 (TAIL-3 form): issue the reloads of all pending
            # sources before testing any, so a pass costs ~one L2 round trip instead
            # of one per pending source (32 at TP32). Polling schedule only: same
            # adds, same order.
            for s in range(n):
                code += (
                    f"and.b32 t, pm, {1 << s}; setp.ne.b32 m, t, 0; mul.lo.u64 a, $10, {s}; add.u64 a, a, $9; "
                    f"@m ld.volatile.global.v4.u32 {{{w(s, 0)}, {w(s, 1)}, {w(s, 2)}, {w(s, 3)}}}, [a]; "
                )
            for s in range(n):
                code += (
                    f"and.b32 t, pm, {1 << s}; setp.ne.b32 m, t, 0; "
                    + dirty(s, "d")
                    + f"and.pred m, m, d; @!m and.b32 pm, pm, {~(1 << s) & 0xFFFFFFFF}; "
                )
        else:
            for s in range(n):
                code += (
                    f"and.b32 t, pm, {1 << s}; setp.ne.b32 m, t, 0; mul.lo.u64 a, $10, {s}; add.u64 a, a, $9; "
                    f"@m ld.volatile.global.v4.u32 {{{w(s, 0)}, {w(s, 1)}, {w(s, 2)}, {w(s, 3)}}}, [a]; "
                    + dirty(s, "d")
                    + f"and.pred m, m, d; @!m and.b32 pm, pm, {~(1 << s) & 0xFFFFFFFF}; "
                )
        code += (
            f"redux.sync.or.b32 wm, pm, 0xffffffff; popc.b32 t, wm; setp.gt.u32 q, t, {lim}; "
            + wd.ptx("moe.tail_tp16.poll_seg.prewait", "wdt0", seen="wm")
            + "@q bra.uni FTS_PW; "
            "FTS_PWE: "
        )
    if loop_all:
        for g in range(G):
            code += f"setp.eq.u32 q, gi, {g}; @q bra.uni FTS_SUM{g}; "
    for g in range(G if not loop_all else 0):
        # segments before the entry segment gi were added on the main path
        code += f"setp.gt.u32 q, gi, {g}; @q bra.uni FTS_K{g + 1}; "
        for s in range(starts[g], starts[g + 1]):
            code += (
                f"and.b32 t, wm, {1 << s}; setp.eq.b32 q, t, 0; @q bra.uni FTS_D{s}; "
                f"and.b32 t, pm, {1 << s}; setp.ne.b32 m, t, 0; mul.lo.u64 a, $10, {s}; add.u64 a, a, $9; "
                f"FTS_L{s}: @m ld.volatile.global.v4.u32 {{{w(s, 0)}, {w(s, 1)}, {w(s, 2)}, {w(s, 3)}}}, [a]; "
                + dirty(s, "d")
                + "and.pred m, m, d; vote.sync.any.pred q, m, 0xffffffff; "
                + wd.ptx("moe.tail_tp16.poll_seg.wait", "wdt0", "a", str(s), seen="pm")
                + f"@q bra.uni FTS_L{s}; "
                f"mov.u64 $8, %clock64; "
            )
            if s + 1 < n:
                code += f"shr.b32 t, wm, {s + 1}; setp.eq.b32 q, t, 0; @q bra.uni FTS_SUM{g}; "
            else:
                code += f"bra.uni FTS_SUM{g}; "
            code += f"FTS_D{s}: "
        code += (
            "".join(adds(s) for s in range(starts[g], starts[g + 1]))
            + f"FTS_K{g + 1}: "
        )
    code += "bra.uni FTS_END; "
    for g in range(G):  # SUM_g: segments g.. in order, straight-line
        code += f"FTS_SUM{g}: " + "".join(
            adds(s) for s in range(starts[g], starts[g + 1])
        )
    code += "FTS_END: }"
    cons = ",".join(
        ["=f"] * 8 + ["=l", "l", "l", "r"] + ["r"] * len(words) + ["~{memory}"]
    )
    return (
        code,
        cons,
        (base, Int64(stride_bytes), Int32(active)) + tuple(Uint32(x) for x in words),
    )


@asm()
def set_max_registers(count, *, increase):
    op = "inc" if increase else "dec"
    return f"setmaxnreg.{op}.sync.aligned.u32 {count};", "", ()


@asm((Uint32,) * 64)
def poll_words16(active, base, stride_bytes, words):
    """B'' poll warp: batched re-poll of 16 fragments (base + s * stride) until none holds the
    sentinel (lanes with active == 0 never wait); returns the 64 landed words. Whole warp."""
    n = 16
    w = lambda s, j: f"x{s}_{j}"  # noqa: E731
    code = "{ .reg .pred m, d, q, act; .reg .b32 t, pm, wm; .reg .b64 a; "
    code += ".reg .b32 " + ", ".join(w(s, j) for s in range(n) for j in range(4)) + "; "
    code += "".join(f"mov.b32 {w(s, j)}, ${67 + 4 * s + j}; " for s in range(n) for j in range(4))
    code += "setp.ne.u32 act, $66, 0; mov.b32 pm, 0; "

    def dirty(s):
        return f"setp.eq.u32 d, {w(s, 0)}, 0x80000000; " + "".join(
            f"setp.eq.or.u32 d, {w(s, j)}, 0x80000000, d; " for j in range(1, 4))

    for s in range(n):
        code += dirty(s) + f"selp.b32 t, {1 << s}, 0, d; or.b32 pm, pm, t; "
    code += "selp.b32 t, 0xffffffff, 0, act; and.b32 pm, pm, t; redux.sync.or.b32 wm, pm, 0xffffffff; "
    code += "setp.eq.u32 q, wm, 0; @q bra.uni PW_END; PW_L: "
    for s in range(n):
        code += (f"and.b32 t, pm, {1 << s}; setp.ne.b32 m, t, 0; mul.lo.u64 a, $65, {s}; add.u64 a, a, $64; "
                 f"@m ld.volatile.global.v4.u32 {{{w(s, 0)}, {w(s, 1)}, {w(s, 2)}, {w(s, 3)}}}, [a]; ")
    for s in range(n):
        code += (f"and.b32 t, pm, {1 << s}; setp.ne.b32 m, t, 0; " + dirty(s)
                 + f"and.pred m, m, d; @!m and.b32 pm, pm, {~(1 << s) & 0xFFFFFFFF}; ")
    code += "redux.sync.or.b32 wm, pm, 0xffffffff; setp.ne.u32 q, wm, 0; @q bra.uni PW_L; PW_END: "
    code += "".join(f"mov.b32 ${4 * s + j}, {w(s, j)}; " for s in range(n) for j in range(4)) + "}"
    cons = ",".join(["=r"] * 64 + ["l", "l", "r"] + ["r"] * 64 + ["~{memory}"])
    return code, cons, (base, Int64(stride_bytes), Int32(active)) + tuple(Uint32(x) for x in words)


class FastTail7:
    """`tp` 16 (served) or 32 (k31-gb300 TP32-D): at TP32 the kernel polls 32 latent / RS
    sources in one pass (segments of 8, sums in source order 0..31 from +0), the 224-row
    up shard takes four 64-row clusters (grid 64) and the last cluster's tau = 1 CTAs
    (rows 224..255, zero-padded weights) neither poll RS nor write. TP16 compiles to the
    same code as before."""

    threads, cluster = 256, 16

    def __init__(self, batch, tp=TP, boundary=False):
        assert 4 < batch <= 8
        assert tp in (16, 32)
        self.batch, self.tp = batch, tp
        self.shard = 7168 // tp
        self.clusters = -(-self.shard // 64)  # 7 at TP16, 4 at TP32
        self.grid = 16 * self.clusters
        # Rows past the shard (TP32: the last cluster's upper 32 rows) exist.
        self.ragged = self.clusters * 64 != self.shard
        # K31_TP32_TAIL_NOWAIT=1 (diagnostic only; wrong sums): TP32 polls never wait,
        # to tell a missing publication from a hang elsewhere.
        self.nowait = tp == 32 and os.environ.get("K31_TP32_TAIL_NOWAIT") == "1"
        # K31_TAIL_REPOLL: batched prewait re-poll (TAIL-3; polling schedule only,
        # bitwise). Default on (dev b248aebfe0; K31_TAIL_REPOLL=0 opts out).
        self.repoll = os.environ.get("K31_TAIL_REPOLL", "1") == "1"
        # K31_TAILPOLL=3 (TAILPOLL u3): with REPOLL, re-poll until nothing is pending, then
        # add straight-line (bitwise; in-step -0.10 / -0.11 ms at 78K / d84 on BASE 4).
        self.loop_all = self.repoll and os.environ.get("K31_TAILPOLL", "0") == "3"
        # K31_TAILPOLL_WIDE=3 (TAILPOLL B''; TP32 only): 512 threads. Poll warp 8 + w sums
        # sources 0..15 of main warp w's fragments in order from +0 and hands the partial over
        # (SMEM + mbarrier); warp w waits sources 16..31 (16 loads per lane instead of 32) and
        # adds them in order onto it: the served add sequence (bitwise). setmaxnreg 168 / 88.
        self.split1 = tp == 32 and os.environ.get("K31_TAILPOLL_WIDE", "3") == "3"  # default on at TP32 (bench -0.046 ms; BASE 7 AL PASS)
        # K31_SEAM_REARM (ROLE-SEAM S2, bitwise; same stores, same parity, same kernel): at TP32 the main warps
        # re-arm the 1.8 MB sentinel block after this rank's AG_C multicast ("late", default; off the wait->post
        # chain; seam_s2a/s2b -0.03 ms/step) instead of before the polls ("early", the pre-BASE-10 order and the TP16
        # default). The re-armed parity is next written two layers later, except at the step wrap (92 MoE layers,
        # 92 % 3 = 2): the first and last MoE layers re-arm a parity the NEXT layer writes (one-layer gap), so they
        # (boundary=True) keep the early order and no remote push can race the re-arm (review of dfa3f21a0c).
        # (At TP32 wide-poll the poll warps call launch_dependents before this re-arm; the dependents' ordering
        # comes from grid completion + griddepcontrol.wait, not from the re-arm's position.)
        self.rearm_late = tp == 32 and not boundary and os.environ.get("K31_SEAM_REARM", "late") == "late"
        self.wide_hi, self.wide_lo = 168, 88
        if self.split1:
            self.threads = 512
        self.smem = 116 * 1024  # one CTA per SM, as the default kernel
        # Byte offsets: x, token-pair inputs [2 token pairs][2 slices][2 quads][32
        # vlanes][4] words | t, T partials
        # [4 tokens][16] F32 | cell, GEMV partials [8][32] F32 | rs, RS sums [32] F32 |
        # bar, 4 mbarriers | obuf,
        # owner output [32] BF16 | w, the 64 KiB weight tile | raw, raw latent sums [4
        # tokens][448] BF16.
        self.layout = dict(
            x=16384, t=3584, cell=3840, rs=4864, bar=4992, obuf=5120, w=32768, raw=98304,
            bar2=6144, hand=101888,  # B'': 8 hand-off mbarriers, 8 KB of FP32 partials
        )

    @cute.jit
    def __call__(self, *args):
        launch(
            self.kernel,
            args,
            self.grid,
            self.threads,
            cluster=self.cluster,
            preferred_smem_carveout=100,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def rearm(self, latent, rs, parity, wrap, gtid):
        """Re-arm exactly rows [0, wrap) of every source of `parity`, using 16-byte
        sentinel stores.

        Threads index [source, eight rows, fragment] (fixed eight-row slots, so every
        CTA takes part, also for 5..7
        rows) and skip rows >= wrap, including at the step boundary.
        """
        fill = (Uint32(SENT),) * 4
        nth = self.grid * 256  # the 256 main threads re-arm
        tp, shard = self.tp, self.shard
        frags = shard // 8
        for j in cutlass.range_constexpr(-(-tp * 8 * 448 // nth)):
            i = gtid + j * nth
            s, t, f = i // (8 * 448), (i // 448) % 8, i % 448
            if cutlass.const_expr((j + 1) * nth <= tp * 8 * 448):
                if t < wrap:
                    store_words(
                        latent.iterator + ((parity * tp + s) * CAP + t) * H + 8 * f,
                        fill,
                    )
            else:
                if (t < wrap) & (i < tp * 8 * 448):
                    store_words(
                        latent.iterator + ((parity * tp + s) * CAP + t) * H + 8 * f,
                        fill,
                    )
        for j in cutlass.range_constexpr(-(-tp * 8 * frags // nth)):
            i = gtid + j * nth
            if i < tp * 8 * frags:
                s, t, f = i // (8 * frags), (i // frags) % 8, i % frags
                if t < wrap:
                    store_words(
                        rs.iterator + ((parity * tp + s) * CAP + t) * shard + 8 * f,
                        fill,
                    )

    @cute.kernel
    def kernel(self, args):
        sm = alloc(cutlass.utils.SmemAllocator(), Uint8, self.smem, 128).iterator
        if cutlass.const_expr(self.split1):
            warp = thread()[1]
            if warp >= 8:
                set_max_registers(self.wide_lo, increase=False)
                cute.arch.cluster_arrive_relaxed()
                self.split_init(sm)
                cute.arch.sync_threads()
                self.split_poll(args, sm)
                cute.arch.cluster_wait()
                cute.arch.sync_threads()
                cute.arch.griddepcontrol_launch_dependents()
                cute.arch.griddepcontrol_wait()
            else:
                set_max_registers(self.wide_hi, increase=True)
                self.body(args, sm)
        else:
            self.body(args, sm)

    @cute.jit
    def body(self, args, sm):
        latent, rs, weight, gamma = args[0:4]  # args[4] is an unused int64 buffer
        output_mc, par, rank, rearm_par, wrap, eps = args[5:11]
        tid, warp, lane, block = thread()
        q = cute.arch.block_idx_in_cluster()
        batch = self.batch
        chunk, tau = q // 2, q % 2
        rows0 = block // 16 * 64  # the cluster's 64 shard rows
        owner = chunk < batch
        tl, h = warp // 2, warp % 2  # polling role: token 4 tau + tl, slice 2 chunk + h
        token = 4 * tau + tl
        token_valid = token < batch
        tp, shard = self.tp, self.shard
        # TP32: rows past the shard (last cluster, tau = 1) have no RS and no output.
        rows_valid = rows0 + 32 * tau < shard
        L = self.layout
        xs = view(sm, L["x"], BFloat16, 4 * 512).iterator
        rx_buf = view(sm, L["raw"], BFloat16, 4 * 448).iterator
        tsum = view(sm, L["t"], Float32, 64)
        cells = view(sm, L["cell"], Float32, 256)
        rs_sum = view(sm, L["rs"], Float32, 32)
        bar = view(sm, L["bar"], Uint64, 4).iterator
        obuf = view(sm, L["obuf"], BFloat16, 32).iterator
        wsm = view(sm, L["w"], BFloat16, 64 * 512).iterator
        tile = weight.iterator + (block // 16 * 8 + chunk) * 32768
        ntok = min(4, batch - 4 * tau)  # valid tokens of this CTA
        if tid == 0:
            # raw sums stored: every thread arrives (CTA-local)
            cute.arch.mbarrier_init(bar + 3, 256)
            init_barriers(bar, 3)
            # T_p of its tokens from 16 CTAs
            cute.arch.mbarrier_arrive_and_expect_tx(bar, TP * ntok * 4)
            size = cutlass.select_(owner, Int32(1024), Int32(0))  # 8 chunks x 32 rows
            cute.arch.mbarrier_arrive_and_expect_tx(bar + 1, size)
            cute.arch.mbarrier_arrive_and_expect_tx(bar + 2, 64 * 512 * 2)
            # Issue in the initialization branch, before unrelated per-thread address
            # work.
            copy_g2s(wsm, tile, size=65536, barrier=bar + 2, evict_first=True)
        cute.arch.cluster_arrive_relaxed()
        p = lane % 16
        wp = cute.make_rmem_tensor(64, Uint32)  # [16 i + 8 v + 4 hh + k]
        # Pad both operands with literal +0: virtual lanes 28..31 stay +0 through every
        # FMA.
        store_shared_words(xs + tid * 8, (Uint32(0),) * 4)
        cute.arch.sync_threads()
        # Poll roles; `col` is the fragment's column within the chunk (0..447).
        rs_lane = (h == 1) & (tl == 0) & (lane >= 28) & owner
        if cutlass.const_expr(self.ragged):
            rs_lane = rs_lane & rows_valid
        lat = (lane < 28) | (h == 0)
        group = lane  # h == 0: slice A group L (L < 28), slice B group L - 28 (L >= 28)
        col = 8 * lane
        if h == 1:
            group = cutlass.select_(lane < 24, lane + 4, lane - 24)
            col = 224 + 8 * group
        active = (lat & token_valid) | rs_lane
        slot = par * tp * CAP
        rs_j = lane - 28
        lat_ptr = latent.iterator + (slot + token) * H + 448 * chunk + col
        rs_ptr = (
            rs.iterator + (slot + chunk) * shard + rows0 + 32 * tau + 8 * max(rs_j, 0)
        )
        ptr = lat_ptr if lat else rs_ptr
        stride = CAP * (H if lat else shard)
        # Normalize role: thread n < 224 takes token pair n // 112 and four columns of
        # the chunk; the seven full
        # warps visit the x quad/vlane slots in storage order.
        n_act = tid < 224
        n_tp = cutlass.select_(tid >= 112, Int32(1), Int32(0))
        n_m = tid - 112 * n_tp
        n_hh = cutlass.select_(n_m >= 56, Int32(1), Int32(0))
        n_i = n_m - 56 * n_hh
        n_quad = cutlass.select_(n_i >= 28, Int32(1), Int32(0))
        n_m = 56 * n_hh + 2 * (n_i - 28 * n_quad) + n_quad
        gq = cute.make_rmem_tensor(2, Uint32)
        if n_act:
            gw2 = load_words(gamma.iterator + 448 * chunk + 4 * n_m, count=2)
            for k in cutlass.range_constexpr(2):
                gq[k] = gw2[k]
        va = cute.make_rmem_tensor((tp, 4), Uint32)
        nsrc, hi = (16, 16) if self.split1 else (tp, 0)
        if active:
            for s in cutlass.range_constexpr(nsrc):
                wa = poll_load(ptr + (hi + s) * stride)
                for k in cutlass.range_constexpr(4):
                    va[s, k] = wa[k]
        # Data-independent addresses, before the poll: T push targets, GEMV partial push
        # targets, the output
        # fragment's multicast address.
        t_peer = 2 * (lane % 8) + tau
        t_dst = mapa_shared(tsum.iterator + tl * TP + 2 * chunk + h, t_peer)
        t_bar = mapa_shared(bar, t_peer)
        # Lane p's final destination: row 4 (lane // 16) + 2 p3 + p1, token 2 p2 + p0 (p
        # bits).
        d_row = 4 * (lane // 16) + 2 * ((p >> 3) & 1) + ((p >> 1) & 1)
        d_tok = 2 * ((p >> 2) & 1) + (p & 1)
        p_peer = 2 * (4 * tau + d_tok) + warp // 4
        p_dst = mapa_shared(
            cells.iterator + 32 * chunk + 8 * (warp % 4) + d_row, p_peer
        )
        p_bar = mapa_shared(bar + 1, p_peer)
        o_addr = pin_i64(
            output_mc
            + Int64(chunk * 7168 + rank * shard + rows0 + 32 * tau + 8 * lane) * 2
        )
        if cutlass.const_expr(not self.rearm_late):
            self.rearm(latent, rs, rearm_par, wrap, block * 256 + tid)
        acc = cute.make_rmem_tensor(8, Float32)
        acc.fill(0)
        # Whole warp, converged (bra.uni / vote.sync inside poll_seg_shared).
        poll_active = cutlass.select_(active, Int32(1), Int32(0))
        if cutlass.const_expr(self.nowait):
            poll_active = Int32(0)
        if cutlass.const_expr(self.split1):
            # B'': wait sources 16..31 (words), then add them in order onto poll warp 8 +
            # warp's in-order partial over sources 0..15 (the served add sequence).
            got = poll_words16(poll_active, ptr + 16 * stride, Int64(stride) * Int64(2),
                               [va[s, k] for s in range(16) for k in range(4)])
            bar2 = view(sm, L["bar2"], Uint64, 8).iterator
            hand = view(sm, L["hand"], Float32, 256 * 8).iterator + (warp * 32 + lane) * 8
            wait(bar2 + warp, 0, scope="cta")
            for k in cutlass.range_constexpr(8):
                acc[k] = hand[k]
            for s in cutlass.range_constexpr(16):
                for j in cutlass.range_constexpr(4):
                    acc[2 * j] = add_bf16(got[4 * s + j], acc[2 * j])
                    acc[2 * j + 1] = add_bf16(got[4 * s + j], acc[2 * j + 1], high=True)
        else:
            sums = poll_seg_shared(
                poll_active,
                ptr,
                Int64(stride) * Int64(2),
                [va[s, k] for s in range(tp) for k in range(4)],
                segs=tuple(range(0, tp, 8)) if tp > 16 else (0, 8),
                prewait=True,
                batched=self.repoll,
                loop_all=self.loop_all,
            )
            for k in cutlass.range_constexpr(8):
                acc[k] = sums[k]
        cute.arch.sync_warp()
        # BF16 latent words and the group's square sum (the default kernel's
        # latent_words); RS lanes: its rs_words.
        xw = cute.make_rmem_tensor(4, Uint32)
        s2 = Float32(0)
        for j in cutlass.range_constexpr(4):
            xw[j] = pack_pair(acc[2 * j], acc[2 * j + 1])
            sq = round_pair_square(xw[j])
            # s2 + BF16 square with one FP32 rounding, as s2 += bf16(sq) without the
            # unpack
            s2 = add_bf16(sq, s2)
            s2 = add_bf16(sq, s2, high=True)
        leaf = cutlass.select_((h == 0) | (lane < 24), s2, Float32(0))
        # T_p: warp_sum's butterfly tree (lane j + lane j^16, then ^8, ^4, ^2, ^1).
        tq = prim.warp_sum(leaf)
        # Peers arrived at entry; their barriers are initialized before the T pushes
        # write them.
        cute.arch.cluster_wait()
        if token_valid & (lane < 8):
            st_async_mapped(t_dst, tq, t_bar)
        # Raw BF16 sums for the token-pair normalize (slice B groups 0..3 are stored by
        # h = 0 lanes 28..31).
        if token_valid & ((h == 0) | (lane < 24)):
            store_shared_words(rx_buf + (tl * 448 + col), [xw[j] for j in range(4)])
        cute.arch.mbarrier_arrive(bar + 3)  # release: this thread's raw store
        if rs_lane:  # read by the owner after the CTA barrier below; off the T path
            for k in cutlass.range_constexpr(8):
                rs_sum[8 * rs_j + k] = Float32(BFloat16(acc[k]))
        self.load_weights(wsm, wp, bar, warp, lane, p, halves=(0,))
        r0 = cute.make_rmem_tensor(2, Uint32)
        r1 = cute.make_rmem_tensor(2, Uint32)
        # x element offset of this thread's 4 words: [n_tp][slice][quad][vlane][4]
        hh_n = cutlass.select_(n_m >= 56, Int32(1), Int32(0))
        n_slot = pin_i32(
            ((((n_tp * 2 + hh_n) * 2 + (n_m & 1)) * 32 + ((n_m - 56 * hh_n) >> 1)) * 4)
            * 2
        )
        if n_act:
            # Raw sums of all 8 warps stored (CTA-local arrivals, acquire.cta).
            wait(bar + 3, scope="cta")
            w0 = smem_words(rx_buf + (2 * n_tp) * 448 + 4 * n_m, count=2)
            w1 = smem_words(rx_buf + (2 * n_tp + 1) * 448 + 4 * n_m, count=2)
            for k in cutlass.range_constexpr(2):
                r0[k] = w0[k]
                r1[k] = w1[k]
        wait_hint(bar)
        cute.arch.sync_warp()
        if n_act:
            # Each lane sums one token's 16 T values (token 2 n_tp + (lane & 1)); lane ^
            # 1 has the other token's.
            tw = []
            e_t = lane & 1
            for q4 in cutlass.range_constexpr(4):
                tw += list(smem_words(tsum.iterator + (2 * n_tp + e_t) * TP + 4 * q4))
            tot = Float32(0)
            for pp in cutlass.range_constexpr(TP):
                tot += bits_float(tw[pp])
            if cutlass.const_expr(batch < 8):
                # Tokens past the batch: their T slots are never written; keep the
                # inverse off its rare path.
                tot = cutlass.select_(4 * tau + 2 * n_tp + e_t < batch, tot, Float32(1))
            mine = exact_inverse_fast_first(tot, eps)
            # lane ^ 1: the pair's other token
            other = cute.arch.shuffle_sync_bfly(mine, 1)
            inv = [
                cutlass.select_(e_t == 0, mine, other),
                cutlass.select_(e_t == 0, other, mine),
            ]
            words = []
            for k in cutlass.range_constexpr(4):
                v0 = (
                    bf16(r0[k // 2], k % 2 == 1) * inv[0] * bf16(gq[k // 2], k % 2 == 1)
                )
                v1 = (
                    bf16(r1[k // 2], k % 2 == 1) * inv[1] * bf16(gq[k // 2], k % 2 == 1)
                )
                # tokens past the batch: +0 (never pushed)
                if cutlass.const_expr(batch < 8):
                    v0 = cutlass.select_(4 * tau + 2 * n_tp < batch, v0, Float32(0))
                    v1 = cutlass.select_(4 * tau + 2 * n_tp + 1 < batch, v1, Float32(0))
                # low half token 2 tp, high half token 2 tp + 1
                words.append(pack_pair(v0, v1))
            store_shared_words(xs + n_slot, [words[j ^ XSWAP] for j in range(4)])
        cute.arch.sync_threads()
        # GEMV: chains [8 i + 2 t + v] over (hh, k, e) in the default kernel's
        # front_gemv order.
        gacc = cute.make_rmem_tensor(32, Float32)
        gacc.fill(0)
        self.gemv_tpair(wp, xs, gacc, p, wsm, bar, warp, lane)
        cute.arch.sync_warp()
        # Level l^16 is local; zero-padded operands make virtual lanes 28..31 exactly
        # +0.
        # Then scatter_reduce's offsets 8, 4, 2, 1 in each half.
        for d in cutlass.range_constexpr(16):
            upper = gacc[2 * d + 1]
            gacc[d] = gacc[2 * d] + upper
        for stage in cutlass.range_constexpr(4):
            distance = 8 >> stage
            if cutlass.const_expr(distance >= 4):
                # slot bits 3, 2 are XOR-swizzled by p bits 3, 2: keep [0, D), send [D,
                # 2D) to lane ^ D
                for d in cutlass.range_constexpr(distance):
                    gacc[d] = gacc[d] + cute.arch.shuffle_sync_bfly(
                        gacc[d + distance], distance
                    )
            else:
                # slot bits 1, 0 are the static half selectors (row bit 0, token bit 0):
                # pick by lane bit
                up = (lane & distance) != 0
                for d in cutlass.range_constexpr(distance):
                    send = cutlass.select_(up, gacc[d], gacc[d + distance])
                    keep = cutlass.select_(up, gacc[d + distance], gacc[d])
                    gacc[d] = keep + cute.arch.shuffle_sync_bfly(send, distance)
        value = gacc[0]
        t = 4 * tau + (2 * ((p >> 2) & 1) + (p & 1))
        output_valid = t < batch
        if output_valid:
            st_async_mapped(p_dst, value, p_bar)
        if owner & (warp == 0):
            # TP32 rows past the shard: the owner still waits for its partials (no
            # peer may write a CTA's shared memory after it exits), but writes nothing.
            wait_hint(bar + 1)
            cute.arch.sync_warp()
            # the default owner: chunk-ordered sum, BF16, + RS sum, BF16 (-0 -> +0),
            # multicast
            total = Float32(0)
            for c in cutlass.range_constexpr(8):
                total += cells[32 * c + lane]
            half = owner_bf16(total, prim.float_bits(rs_sum[lane]))
            half = cutlass.select_(half == Uint32(0x8000), Uint32(0), half)
            store_shared_u16(obuf + lane, half)
            cute.arch.sync_warp()
            if cutlass.const_expr(self.ragged):
                if (lane < 4) & rows_valid:
                    words = smem_words(obuf + 8 * lane)
                    prim.multicast_words(o_addr, words)
            else:
                if lane < 4:
                    words = smem_words(obuf + 8 * lane)
                    prim.multicast_words(o_addr, words)
        if cutlass.const_expr(self.rearm_late):
            self.rearm(latent, rs, rearm_par, wrap, block * 256 + tid)
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()

    @cute.jit
    def split_init(self, sm):
        """Poll warp 8 inits the 8 hand-off mbarriers (poll warp 8 + w -> main warp w)."""
        warp, lane = thread()[1], thread()[2]
        if warp == 8:
            if lane < 8:
                cute.arch.mbarrier_init(view(sm, self.layout["bar2"], Uint64, 8).iterator + lane, 32)
            cute.arch.mbarrier_init_fence()

    @cute.jit
    def roles(self, args, warp, lane):
        """The (ptr, stride, active) of `warp`'s fragment for this lane (as the main body)."""
        latent, rs = args[0:2]
        par = args[6]
        q = cute.arch.block_idx_in_cluster()
        block = thread()[3]
        batch, tp, shard = self.batch, self.tp, self.shard
        chunk, tau = q // 2, q % 2
        rows0 = block // 16 * 64
        owner = chunk < batch
        tl, h = warp // 2, warp % 2
        token = 4 * tau + tl
        token_valid = token < batch
        rows_valid = rows0 + 32 * tau < shard
        rs_lane = (h == 1) & (tl == 0) & (lane >= 28) & owner
        if cutlass.const_expr(self.ragged):
            rs_lane = rs_lane & rows_valid
        lat = (lane < 28) | (h == 0)
        col = 8 * lane
        if h == 1:
            group = cutlass.select_(lane < 24, lane + 4, lane - 24)
            col = 224 + 8 * group
        active = (lat & token_valid) | rs_lane
        slot = par * tp * CAP
        rs_j = lane - 28
        lat_ptr = latent.iterator + (slot + token) * H + 448 * chunk + col
        rs_ptr = rs.iterator + (slot + chunk) * shard + rows0 + 32 * tau + 8 * max(rs_j, 0)
        ptr = lat_ptr if lat else rs_ptr
        stride = CAP * (H if lat else shard)
        return ptr, stride, active

    @cute.jit
    def split_poll(self, args, sm):
        """B'' poll warp 8 + w: sources 0..15 of main warp w's fragments, in order from +0
        (the served poll on 16 sources), partial handed to warp w."""
        tid, warp, lane, _ = thread()
        w = warp - 8
        ptr, stride, active = self.roles(args, w, lane)
        bar2 = view(sm, self.layout["bar2"], Uint64, 8).iterator
        hand = view(sm, self.layout["hand"], Float32, 256 * 8).iterator + (w * 32 + lane) * 8
        va = cute.make_rmem_tensor((16, 4), Uint32)
        if active:
            for s in cutlass.range_constexpr(16):
                wa = poll_load(ptr + s * stride)
                for k in cutlass.range_constexpr(4):
                    va[s, k] = wa[k]
        sums = poll_seg_shared(cutlass.select_(active, Int32(1), Int32(0)), ptr, Int64(stride) * Int64(2),
                               [va[s, k] for s in range(16) for k in range(4)], segs=(0, 8), prewait=True,
                               batched=self.repoll, loop_all=self.loop_all)
        for k in cutlass.range_constexpr(8):
            hand[k] = sums[k]
        cute.arch.mbarrier_arrive(bar2 + w)

    @cute.jit
    def load_weights(
        self,
        wsm,
        wp,
        bar,
        warp,
        lane,
        p,
        halves: cutlass.Constexpr = (0, 1),
        wait_tile=True,
    ):
        """TMA tile -> registers. Row-pair tile
        `[32 row pairs][2 slices][2 quads][32 vlanes][4 columns][2 rows]`:
        word j of (pair, slice, vlane) holds column j of both rows. wp[8 ((ip 2 + v) 2 +
        hh) + j] for rows 2 ip,
        2 ip + 1 of the half-warp."""
        if cutlass.const_expr(wait_tile):
            wait(bar + 2)
        sr = (p >> 3) & 1  # slot ip holds row pair ip ^ sr
        for ip in cutlass.range_constexpr(2):
            for v in cutlass.range_constexpr(2):
                for hh in halves:
                    for q in cutlass.range_constexpr(2):
                        wword = smem_words(
                            wsm
                            + (
                                (
                                    ((4 * warp + 2 * (lane // 16) + (ip ^ sr)) * 2 + hh)
                                    * 2
                                    + q
                                )
                                * 32
                                + p
                                + 16 * v
                            )
                            * 8
                        )
                        for k in cutlass.range_constexpr(4):
                            wp[8 * ((ip * 2 + v) * 2 + hh) + 4 * q + k] = wword[k]

    @cute.jit
    def gemv_tpair(self, wp, xs, gacc, p, wsm, bar, warp, lane):
        """Token-pair GEMV. Slot s = 8 ips + 4 tps + 2 i0 + t0 (accumulator 2 s + v)
        holds row 2 (ips ^ sr) + i0 and
        token 2 (tps ^ st) + t0 of the half-warp, sr = p bit 3, st = p bit 2: logical
        destination s ^ (p & 12).
        Each chain still runs over (hh, column 0..7) in the default kernel's order."""
        st = (p >> 2) & 1
        # [v][hh][tps] -> 8 words in slot order (column c in word c ^ XSWAP); x words
        # [token pair][slice][quad][vlane][4].
        xall = [
            [
                [
                    list(
                        smem_words(
                            xs
                            + (((((tps ^ st) * 2 + hh) * 2 + 0) * 32 + p + 16 * v) * 4)
                            * 2
                        )
                    )
                    + list(
                        smem_words(
                            xs
                            + (((((tps ^ st) * 2 + hh) * 2 + 1) * 32 + p + 16 * v) * 4)
                            * 2
                        )
                    )
                    for tps in range(2)
                ]
                for hh in range(2)
            ]
            for v in range(2)
        ]
        # Weight slice hh = 1 enters registers after the x loads.
        self.load_weights(wsm, wp, bar, warp, lane, p, halves=(1,), wait_tile=False)
        for hh in cutlass.range_constexpr(2):
            for c in cutlass.range_constexpr(8):
                for ips in cutlass.range_constexpr(2):
                    for tps in cutlass.range_constexpr(2):
                        for i0 in cutlass.range_constexpr(2):
                            for t0 in cutlass.range_constexpr(2):
                                for v in cutlass.range_constexpr(2):
                                    w = wp[8 * ((ips * 2 + v) * 2 + hh) + c]
                                    x = xall[v][hh][tps][c ^ XSWAP]
                                    a = 2 * (8 * ips + 4 * tps + 2 * i0 + t0) + v
                                    gacc[a] = fma_bf16_sel(
                                        w, x, gacc[a], a_high=i0 == 1, b_high=t0 == 1
                                    )
