# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``draft_post``: one layer of the Kimi-K3.1 release DSpark draft (a Qwen3 GQA
decoder layer with a dense SwiGLU MLP, TP8) from its attention output to the
next layer's normed input, in one launch -- o_proj, its TP all-reduce, the
residual add + post-attention RMSNorm, gate_up, SiLU-and-mul, down, its TP
all-reduce, the residual add + the next RMSNorm (the next layer's
input_layernorm, or the model's final norm) -- and, with ``pre``, the next
layer's head: its qkv GEMV, q / k RMSNorm, RoPE and the bf16 KV insert.

One launch a layer and rank, ``BLOCKS`` x ``THREADS``, S <= ``MAX_S`` rows:

    workers (CTAs 0 .. 223), every weight load issued at the start (the
    attention rows', o_proj's, then gate_up's: loads return in order):
        o_proj (448 x 16 rows, K = 768 a rank, two a worker) -> bf16 partials
        as 16 B words to every rank's AR1 region (this rank's slot); every
        reducer's MSQ1 -> rstd, RES x rstd x post_attention_layernorm -> the
        LDS x rows; gate_up (8 gate + 8 up rows a task, one a worker, K =
        7168; past 8 rows the x rows a K half at a time, the weights read
        once) -> bf16(bf16(silu(gate)) x up) -> ACT, a flag (GURDY) a task;
        every GURDY -> ACT in LDS (its loads before the down weights'); down
        (448 x 16 rows, K = I, two a worker) -> AR2 words
    reducers (CTAs 224 .. 255, no weights in flight while they poll), 224
    columns each:
        the 8 ranks' AR1 words summed in rank order -> bf16, + the residual ->
        bf16 RES and its sum of squares a token (MSQ1); later AR2 + RES ->
        ``res_out`` and MSQ2; without ``pre`` every MSQ2 -> rstd -> ``out`` =
        res_out x rstd x the next norm's weight
    with ``pre``, every CTA: qkv task bid (64 row groups x 4 K slices) on the
    normed res_out -> f32 partials; CTAs 240 .. 255 a head each (``finish_head``)

The rounding follows the stock ops: the partials and the reduced sums are bf16
(as the GEMMs' and the custom all-reduce's outputs), the residual adds round to
bf16, the act is bf16(bf16(silu(g)) * u). The GEMV accumulation order is not
hipBLASLt's, so the result is close, not bit-equal.

The AR regions hold the sentinel (all ones) where unwritten: a pusher stores
plain bf16-pair words (``sent_word``), the reducer polls them off the
sentinel and re-arms them. They alternate by the launch's parity.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T, as_ir_value

from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import step_tag
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.debug import (
    region_ids,
    stamp,
    stamp_begin,
    stamp_flush,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_DEV,
    CM_NT,
    CM_SYS,
    bf2_f32,
    bf16_pair,
    bf16_round,
    hw_exp2,
    hw_rsq,
    ld_i32,
    lds_bytes,
    load_ptr64,
    mfma_bf16,
    row_sum,
    rsrc,
    traced,
    uniform,
    wave_sum,
    xshfl,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import (
    BLOCKS,
    LDS_BYTES,
    THREADS,
    WAVES,
    KernelAbi,
    key_tuple,
    pair_layout,
    source_digest,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ranks import peer_bases
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.sync import (
    Mailbox,
    _noted,
    poll_sent,
    preg,
    publish,
    sent_word,
    shift,
    sreg,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import gemv
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

TP = 8
HIDDEN = 7168
HEAD_DIM = 64
Q_HEADS = 12  # a rank's
KV_HEADS = 2  # a rank's
OK = Q_HEADS * HEAD_DIM  # o_proj's K a rank: 768
ROWS = gemv.ROWS  # 16 weight rows a GEMV task
LDS_PAD = gemv.LDS_PAD
NW = 224  # worker CTAs
NR = BLOCKS - NW  # reducer CTAs: 32
COLS = HIDDEN // NR  # 224 columns a reducer
PAIRS = COLS // 2  # 112
OTASKS = HIDDEN // ROWS  # o_proj / down tasks: 448, two a worker
# the rows an MFMA's B operand holds; past ``gemv.tile_rows(HIDDEN)`` (8) the
# gate_up x rows are in LDS a K half at a time (``gu_split``)
MAX_S = 16
GU_HALF = HIDDEN // 2
LOG2E = 1.4426950408889634
# a step's draft launches, for the AR regions' parity (``launch_parity``)
LAUNCH_SLOTS = 8

QKV_ROWS = (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM  # qkv_proj's rows a rank: 1024
KSPLIT = 4  # the qkv GEMV's K slices: 64 row groups x 4 = a task a CTA
QK_K = HIDDEN // KSPLIT  # 1792
NHEAD = Q_HEADS + 2 * KV_HEADS  # q, k, v heads a rank: 16 (a finisher CTA each)
HEAD0 = BLOCKS - NHEAD  # the finisher CTAs: 240 .. 255

# timeline points: 0 start, 1 o_proj pushed, 2 AR1 reduced, 3 rstd1, 4 x
# built, 5 act stored, 6 ACT ready, 7 act in LDS, 8 down pushed, 9 AR2
# reduced, 10 out written / rstd2, 11 qkv partial stored, 12 head done
TL_POINTS = 13

REGIONS = ("ar1", "ar2", "msq1", "msq2", "gurdy", "qkvrdy")

assert NR * COLS == HIDDEN and OTASKS == 2 * NW and MAX_S * PAIRS <= 4 * THREADS
assert gemv.tile_rows(GU_HALF) >= MAX_S and GU_HALF % gemv.KCH == 0
assert NR * MAX_S <= THREADS and MAX_S <= gemv.TILE
assert QKV_ROWS // ROWS * KSPLIT == BLOCKS and QK_K % 128 == 0 and HEAD0 >= NW

# this file and the mono sources it calls into (outside its directory, so
# FlyDSL does not key them); not in the target kernels' ``source_digest(".")``
_SOURCES = hashlib.sha256(
    Path(__file__).read_bytes()
    + source_digest("common", "stages/gemv.py", "attention/kda.py", "abi.py").encode()
).hexdigest()[:16]
_STREAM = fx.Stream(None)


@dataclass(frozen=True)
class DraftPostBuild:
    tokens: int  # S
    inter: int  # gate / up rows a rank (the MLP's intermediate size / TP)
    eps: float = 1e-6  # post_attention_layernorm
    out_eps: float = 1e-6  # the next norm (input_layernorm / the final norm)
    # this layer's tail (o_proj .. the next norm); off: the draft's first
    # launch, whose residual is the input embeddings (``res_in``)
    post: bool = True
    # the next layer's head in this launch (``stage_pre``): its qkv GEMV, the q
    # / k RMSNorm (``qk_eps``), RoPE and the bf16 K / V insert into its cache,
    # the q rows out; off: ``out`` gets the normed rows
    pre: bool = False
    qk_eps: float = 1e-6
    # the first launch gathers the embeddings itself: ``res_in`` is the
    # replicated table [V, 7168], ``ids`` the rows' token ids, ``res_out``
    # gets the rows (the first tail launch's residual)
    embed: bool = False
    timeline: bool = False  # per-CTA stamps of the TL points into ``tl``
    # The draft cache is BF16: the field exists for the key's callers and
    # must stay False.
    kv_fp8: bool = False


def gu_tasks(inter: int) -> int:
    """gate_up tasks: 8 gate rows + their 8 up rows each."""
    return inter // 8


def gu_split(s: int) -> bool:
    """gate_up's x rows a K half at a time: S rows of 7168 exceed a tile."""
    return s > gemv.tile_rows(HIDDEN)


def check(key: DraftPostBuild) -> None:
    assert 1 <= key.tokens <= MAX_S, key.tokens
    assert key.inter % 128 == 0 and gu_tasks(key.inter) == NW, key.inter
    assert not key.kv_fp8, "the draft cache is BF16"
    assert key.post or key.pre, "a launch with neither part"
    assert not (key.embed and key.post), "the embeddings: the first launch only"


def ar_half_pairs() -> int:
    """One AR region of one parity, in words:
    ``[src rank][token][column pair]``, MAX_S tokens."""
    return TP * MAX_S * HIDDEN // 2


def peer_layout() -> dict:
    """One parity's AR regions: name -> (byte offset, bytes), a bf16-pair word
    a (src rank, token, column pair), the sentinel where unwritten."""
    n = ar_half_pairs() * 4
    return {"ar1": (0, n), "ar2": (-(-n // 4096) * 4096, n)}


def peer_half_bytes() -> int:
    lay = peer_layout()
    return -(-max(o + n for o, n in lay.values()) // 4096) * 4096


def peer_bytes() -> int:
    """Both parities."""
    return 2 * peer_half_bytes()


def scratch_layout(key: DraftPostBuild) -> dict:
    """The mailboxes (tagged pairs), then the plain rows other CTAs read."""
    s = key.tokens
    lay = pair_layout(
        (
            ("msq1", NR * s),
            ("msq2", NR * s),
            ("gurdy", gu_tasks(key.inter)),
            ("qkvrdy", BLOCKS),
        ),
        align=256,
    )
    end = max(o + n for o, n in lay.values())
    for name, nbytes in (
        ("res", s * HIDDEN * 2),
        ("act", s * key.inter * 2),
        # the qkv GEMV's f32 partials: [task][row][token]
        ("qkvp", BLOCKS * ROWS * s * 4),
    ):
        end = -(-end // 256) * 256
        lay[name] = (end, nbytes)
        end += nbytes
    return lay


def scratch_bytes(key: DraftPostBuild) -> int:
    return max(o + n for o, n in scratch_layout(key).values())


def max_scratch_bytes(inter: int) -> int:
    return scratch_bytes(DraftPostBuild(tokens=MAX_S, inter=inter))


def launch_parity(epoch, slot):
    """The AR regions' half for this launch: the draft's launches alternate."""
    e = uniform(ld_i32(epoch, 0))
    return (e * LAUNCH_SLOTS + slot) % 2


# ---------------------------------------------------------------- stages
def wloads(lane, wave, w, nbytes, row_of, k, live):
    """This wave's operands of a 16-row weight task (row-major, K = ``k``,
    ``nbytes`` the weight's size): ``row_of(r)`` the weight row of task row r
    = lane % 16, a lane 64 B of its row a chunk (``gemv.loads``' layout).
    Off ``live`` every load is past the buffer's end: zeros, no memory
    request (a reducer's)."""
    per, n = gemv.chunks(k)
    r_w = rsrc(w, nbytes)
    row = row_of(lane % ROWS)
    g = lane // ROWS
    oob = fx.Int32(nbytes // 4)
    out = []
    for i in range(per):
        ch = fx.min(wave + WAVES * i, n - 1)
        base = live.select((row * k + ch * gemv.KCH + g * 8) // 2, oob)
        out.append(
            [
                fx.Vector(
                    bo.buffer_load(
                        r_w,
                        base + 16 * q,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_NT,
                    )
                )
                for q in range(4)
            ]
        )
    return out


@traced
def push_partial(c, acc, task, peers):
    """A GEMV task's 16 rows x S tokens (this wave's accumulator, summed over
    the waves) -> bf16 pair words (``sent_word``) at every rank's AR region,
    this rank's slot: a thread 8 rows of a token, one 16 B store a peer."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    if tid < s * 2:
        tt = tid // 2
        r0 = 8 * (tid % 2)
        v = [bf16_round(row_sum(red, r0 + j, tt)) for j in range(8)]
        words = fx.Vector.from_elements(
            [sent_word(bf16_pair(v[2 * k], v[2 * k + 1])) for k in range(4)],
            fx.Int32,
        )
        at = ((c["rank"] * s + tt) * HIDDEN + task * ROWS + r0) // 2
        for p in range_constexpr(TP):
            bo.buffer_store(words, rsrc(peers[p].value), at, cache_modifier=CM_SYS)
    gpu.barrier()


@traced
def store_act(c, acc, task, inter, prefetch, nloads):
    """gate_up task ``task``'s rows (0 .. 7 gate 8 task .., 8 .. 15 their up
    rows) x S tokens -> bf16 gate / up (the GEMM's output) -> bf16(bf16(silu(
    gate)) x up) (vLLM's SiluAndMul) -> ACT [S, I] (device scope), then
    ``prefetch()`` (``nloads`` loads per thread, returned). The private stack
    uses one sentinel per pair. Plain ACT rows need a separate flag
    after draining the stores while leaving the newer prefetch in flight."""
    tagged = c.get("tagged_qkv", False)
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    if tid < s * 4:
        tt = tid // 4
        j0 = 2 * (tid % 4)
        act = []
        for j in range_constexpr(2):
            g = bf16_round(row_sum(red, j0 + j, tt))
            u = bf16_round(row_sum(red, 8 + j0 + j, tt))
            e2 = hw_exp2(g * fx.Float32(-LOG2E))
            act.append(bf16_round(g / (fx.Float32(1.0) + e2)) * u)
        if const_expr(tagged):
            bo.buffer_store(
                sent_word(bf16_pair(act[0], act[1])),
                rsrc(_noted(c["act"], "put")),
                (tt * inter + 8 * task + j0) // 2,
                cache_modifier=CM_DEV,
            )
        else:
            bo.buffer_store(
                bf16_pair(act[0], act[1]),
                rsrc(c["act"]),
                (tt * inter + 8 * task + j0) // 2,
                cache_modifier=CM_DEV,
            )
    rocdl.sched_barrier(0)
    ops = prefetch()
    rocdl.sched_barrier(0)
    if const_expr(not tagged):
        rocdl.s_waitcnt(vmcnt=nloads)
        gpu.barrier()
        if tid == 0:
            c["put"](c["gurdy"], task, fx.Int32(1))
    return ops


@traced
def reduce_add(c, r, own, res_in, res_cm, res_dst, msq):
    """Reducer ``r``'s 224 columns, a (token, column pair) item a thread a
    round: the 8 ranks' words at ``own`` summed in rank order -> bf16, + the
    residual ``res_in`` -> bf16 -> ``res_dst``; the token's sum of squares ->
    MSQ pair (r, t) once every item's store has drained. Returns each round's
    (live, token, column, value pair)."""
    s, tid = c["S"], c["tid"]
    n = s * PAIRS
    items = []
    for i in range_constexpr(-(-n // THREADS)):
        idx = tid + THREADS * i
        e = fx.min(idx, n - 1)
        items.append((idx, idx < n, e // PAIRS, r * COLS + 2 * (e % PAIRS)))
    # the residual words first (they return ahead of the poll), then every
    # round's words in one poll: a word is read (and re-armed) by its one
    # live thread
    res_w = [
        fx.Int32(
            bo.buffer_load(
                rsrc(res_in),
                (t * HIDDEN + col) // 2,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=res_cm,
            )
        )
        for _, _, t, col in items
    ]
    ws = poll_sent(
        c["mb"],
        own,
        [
            ((src * s + t) * HIDDEN + col) // 2
            for _, _, t, col in items
            for src in range(TP)
        ],
        lives=[live for _, live, _, _ in items for _ in range(TP)],
    )
    out = []
    for i in range_constexpr(len(items)):
        idx, live, t, col = items[i]
        lo, hi = bf2_f32(ws[TP * i])
        for src in range_constexpr(1, TP):
            a0, a1 = bf2_f32(ws[TP * i + src])
            lo = lo + a0
            hi = hi + a1
        r0, r1 = bf2_f32(res_w[i])
        n0 = bf16_round(bf16_round(lo) + r0)
        n1 = bf16_round(bf16_round(hi) + r1)
        if live:
            bo.buffer_store(
                bf16_pair(n0, n1),
                rsrc(res_dst),
                (t * HIDDEN + col) // 2,
                cache_modifier=CM_DEV,
            )
            fx.ptr_store(n0 * n0 + n1 * n1, c["sq"] + idx)
        out.append((live, t, col, n0, n1))
    row_squares(c, r, msq)
    return out


@traced
def row_squares(c, r, msq):
    """The items' squares in LDS ``sq`` -> a sum a token (in column order) ->
    MSQ pair (r, t), after every thread's stores drained."""
    s, tid = c["S"], c["tid"]
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if tid < s:
        tot = fx.ptr_load(c["sq"] + tid * PAIRS)
        for p in range_constexpr(1, PAIRS):
            tot = tot + fx.ptr_load(c["sq"] + (tid * PAIRS + p))
        c["put"](msq, r * s + tid, tot)
    gpu.barrier()


@traced
def norm_parts(c, r, src, msq, ids=None, rows_out=None):
    """Reducer ``r``'s 224 columns of the S rows of ``src`` (no all-reduce: the
    draft's first launch, the embeddings): their sum of squares a token -> MSQ
    pair (r, t). With ``ids`` ``src`` is the embedding table, row ``ids[t]``,
    and the columns are also stored to ``rows_out`` [S, 7168] (device
    scope)."""
    s, tid = c["S"], c["tid"]
    n = s * PAIRS
    for i in range_constexpr((n + THREADS - 1) // THREADS):
        idx = tid + THREADS * i
        e = fx.min(idx, n - 1)
        t = e // PAIRS
        col = r * COLS + 2 * (e % PAIRS)
        row = t if ids is None else ld_i32(ids, t)
        w = fx.Int32(
            bo.buffer_load(
                rsrc(src), (row * HIDDEN + col) // 2, vec_width=1, dtype=T.i32
            )
        )
        r0, r1 = bf2_f32(w)
        if idx < n:
            fx.ptr_store(r0 * r0 + r1 * r1, c["sq"] + idx)
            if const_expr(ids is not None):
                bo.buffer_store(
                    w, rsrc(rows_out), (t * HIDDEN + col) // 2, cache_modifier=CM_DEV
                )
    row_squares(c, r, msq)


@traced
def wait_rstd(c, msq, eps):
    """Every reducer's MSQ pair of every token -> rstd a token in LDS."""
    s, tid = c["S"], c["tid"]
    n = NR * s
    if tid < n:
        v = c["poll"]([(msq, tid, 1)])[0][0]
        fx.ptr_store(v.bitcast(fx.Float32), c["sq"] + tid)
    gpu.barrier()
    if tid < s:
        tot = fx.ptr_load(c["sq"] + tid)
        for r in range_constexpr(1, NR):
            tot = tot + fx.ptr_load(c["sq"] + (r * s + tid))
        fx.ptr_store(
            hw_rsq(tot * fx.Float32(1.0 / HIDDEN) + fx.Float32(eps)), c["rstd"] + tid
        )
    gpu.barrier()


def _f8(v):
    """Four packed bf16-pair words -> eight f32."""
    out = []
    for j in range(4):
        lo, hi = bf2_f32(v[j])
        out += [lo, hi]
    return out


def _w4(f):
    """Eight f32 -> four packed bf16-pair words."""
    return fx.Vector.from_elements(f, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)


@traced
def build_x(c, src, w_norm, k0=0, kn=HIDDEN, cm=CM_DEV):
    """Columns k0 .. k0 + kn of the S rows of ``src`` [S, 7168] x rstd x
    ``w_norm`` -> bf16 LDS x rows (``kn + LDS_PAD`` a row), 8 columns a
    thread; ``cm`` CM_DEV when this launch's CTAs wrote ``src``."""
    s, tid = c["S"], c["tid"]
    words = s * kn // 8
    xrow = kn + LDS_PAD
    for i in range_constexpr((words + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, words - 1)
        t = e // (kn // 8)
        k = e % (kn // 8) * 8
        v = fx.Vector(
            bo.buffer_load(
                rsrc(src),
                (t * HIDDEN + k0 + k) // 2,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=cm,
            )
        )
        w = fx.Vector(
            bo.buffer_load(rsrc(w_norm), (k0 + k) // 2, vec_width=4, dtype=T.i32)
        )
        rs = fx.ptr_load(c["rstd"] + t)
        xv, wv = _f8(v), _f8(w)
        x = _w4([xv[j] * rs * wv[j] for j in range(8)])
        if tid + THREADS * i < words:
            fx.ptr_store(x, c["xl"] + (t * xrow + k) // 2)
    gpu.barrier()


def gu_mfmas(lane, wave, xl, s, ops, c0, c1, acc):
    """``gemv.mfmas`` of gate_up (K = 7168) over its chunks c0 .. c1 - 1 only,
    the LDS x rows holding those columns (``build_x`` of that K range): a
    wave's chunks in the same order, a chunk off the range adds a zero."""
    per, _ = gemv.chunks(HIDDEN)
    xrow = (c1 - c0) * gemv.KCH + LDS_PAD
    g = lane // ROWS
    t = fx.min(lane % ROWS, s - 1)
    for i in range(per):
        lo, hi = WAVES * i, WAVES * i + WAVES - 1  # step i's chunks over the waves
        if hi < c0 or lo >= c1:
            continue
        ch = wave + WAVES * i
        live = (ch >= c0) & (ch < c1)
        kk = live.select(ch - c0, fx.Int32(0)) * gemv.KCH + g * 8
        for q in range(4):
            xb = fx.Vector(
                fx.ptr_load(
                    xl + (t * xrow + kk + 32 * q) // 2,
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            )
            if lo < c0 or hi >= c1:
                xb = fx.Vector.from_elements(
                    [live.select(xb[d], fx.Int32(0)) for d in range(4)], fx.Int32
                )
            acc = mfma_bf16(
                ops[i][q].bitcast(fx.BFloat16), xb.bitcast(fx.BFloat16), acc
            )
    return acc


def row_loads(c, src, k, cm=0):
    """The S rows [S, k] bf16 at ``src``, 16 B a thread a round (a plain Python
    function: the loads issue where it is called)."""
    s, tid = c["S"], c["tid"]
    words = s * k // 8
    return [
        fx.Vector(
            bo.buffer_load(
                rsrc(src),
                fx.min(tid + THREADS * i, words - 1) * 4,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=cm,
            )
        )
        for i in range(-(-words // THREADS))
    ]


@traced
def rows_store(c, loaded, k):
    """``row_loads``' rows -> LDS rows of ``k + LDS_PAD``."""
    s, tid = c["S"], c["tid"]
    words = s * k // 8
    for i in range_constexpr((words + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, words - 1)
        t = e // (k // 8)
        kk = e % (k // 8) * 8
        if tid + THREADS * i < words:
            fx.ptr_store(loaded[i], c["xl"] + (t * (k + LDS_PAD) + kk) // 2)
    gpu.barrier()


@traced
def store_part(c, acc, task):
    """A qkv task's 16 rows x S tokens, f32 -> QKVP ``[task][row][token]`` (device
    scope), then its flag."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    if tid < s * ROWS:
        r = tid % ROWS
        tt = tid // ROWS
        bo.buffer_store(
            row_sum(red, r, tt),
            rsrc(c["qkvp"]),
            (task * ROWS + r) * s + tt,
            cache_modifier=CM_DEV,
        )
    publish(c["put"], c["qkvrdy"], task, fx.Int32(1), tid == 0)


def global_store(addr, word):
    """One i32 at the 64-bit global address ``addr`` (a cache past 4 GiB from
    its base: a buffer store's offset is 32 bits)."""
    ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), as_ir_value(fx.Int64(addr)))
    llvm.StoreOp(as_ir_value(fx.Int32(word)), ptr.result, alignment=4)


def ld_bf(ptr, e):
    """bf16 element ``e`` (traced) of a buffer as f32."""
    w = fx.Int32(bo.buffer_load(rsrc(ptr), e // 2, vec_width=1, dtype=T.i32))
    return ((e % 2) == 1).select(bf2_f32(w)[1], bf2_f32(w)[0])


@traced
def finish_head(c, key, a, h):
    """Head ``h`` (0 .. 11 q, 12 / 13 k, 14 / 15 v) of the next layer: its
    16 partial tasks (4 row groups x 4 K slices) summed in slice order -> bf16
    (the qkv GEMM's output); q / k: RMSNorm (bf16(bf16(x rstd) w), as vLLM's
    rms_norm) and neox RoPE (bf16(bf16(x cos) -/+ bf16(y sin)), as vLLM's
    rotary_embedding on bf16); q -> ``q_out`` [S, 12, 64], k / v -> the draft
    cache at the token's slot (none for a pad row's -1). Thread: token =
    wave (+ 8 a round), dim = lane."""
    s, tid, wave = c["S"], c["tid"], c["wave"]
    if tid < 16:
        c["poll"]([(c["qkvrdy"], 16 * h + tid, 1)])
    gpu.barrier()
    for tg in range(-(-s // WAVES)):
        finish_head_rows(c, key, a, h, wave + WAVES * tg)


@traced
def finish_head_rows(c, key, a, h, tw):
    s, lane = c["S"], c["lane"]
    t = fx.min(tw, s - 1)
    live = tw < s
    d = lane
    rg = 4 * h + d // ROWS
    r = d % ROWS
    if const_expr(c.get("tagged_qkv", False)):
        # One coherent (FP32, tag) pair per split. Do not reassociate the sum.
        words = c["poll"](
            [
                (c["qkvp"], ((rg * KSPLIT + i) * s + t) * ROWS + r, 1)
                for i in range(KSPLIT)
            ],
            batch=KSPLIT,
        )
        v = fx.Float32(0.0)
        for q in range_constexpr(KSPLIT):
            v = v + words[q][0].bitcast(fx.Float32)
    else:
        v = fx.Float32(0.0)
        for q in range_constexpr(KSPLIT):
            v = v + fx.Float32(
                bo.buffer_load(
                    rsrc(c["qkvp"]),
                    ((rg * KSPLIT + q) * ROWS + r) * s + t,
                    vec_width=1,
                    dtype=T.f32,
                    cache_modifier=CM_DEV,
                )
            )
    v = bf16_round(v)
    is_q = h < Q_HEADS
    is_v = h >= Q_HEADS + KV_HEADS
    wn = is_q.select(ld_bf(a["w_qn"], d), ld_bf(a["w_kn"], d))
    ss = wave_sum(v * v)
    rs = hw_rsq(ss * fx.Float32(1.0 / HEAD_DIM) + fx.Float32(key.qk_eps))
    n = bf16_round(bf16_round(v * rs) * wn)
    write_head_rows(key, a, h, t, live, d, is_q, is_v, v, n)


@traced
def write_head_rows(key, a, h, t, live, d, is_q, is_v, v, n):
    """Apply this position's RoPE, then publish Q and KV."""
    pos = ld_i32(a["positions"], 2 * t)
    j = d % (HEAD_DIM // 2)
    cs = ld_bf(a["cos_sin"], pos * HEAD_DIM + j)
    sn = ld_bf(a["cos_sin"], pos * HEAD_DIM + HEAD_DIM // 2 + j)
    p = xshfl(n, 32)
    xc = bf16_round(n * cs)
    ys = bf16_round(p * sn)
    o = is_v.select(
        v, (d < HEAD_DIM // 2).select(bf16_round(xc - ys), bf16_round(xc + ys))
    )
    word = bf16_pair(o, xshfl(o, 1)).bitcast(fx.Int32)
    even = (d % 2) == 0
    if is_q & live & even:
        # An in-launch SWA consumer can be on another CU.
        offset = ((t * Q_HEADS + h) * HEAD_DIM + d) // 2
        if const_expr(a.get("in_stack") is not None):
            bo.buffer_store(word, rsrc(a["q_out"]), offset, cache_modifier=CM_DEV)
        else:
            bo.buffer_store(word, rsrc(a["q_out"]), offset)
    slot = ld_i32(a["slots"], 2 * t)
    if ~is_q & live & even & (slot >= 0):
        kvh = (h - Q_HEADS) % KV_HEADS
        blk = fx.Int64(slot // a["kv_bs"])
        off = fx.Int64(slot % a["kv_bs"])
        e = (
            blk * fx.Int64(a["kv_s0"])
            + fx.Int64(kvh) * fx.Int64(a["kv_s1"])
            + off * fx.Int64(a["kv_s2"])
            + fx.Int64(d + is_v.select(fx.Int32(HEAD_DIM), fx.Int32(0)))
        )
        if const_expr(a.get("in_stack") is not None):
            # One token per wave. Rebase to its page before the 32-bit buffer
            # offset, since the cache may extend beyond four GiB.
            base = (
                fx.Int64(uniform(slot) // a["kv_bs"]) * fx.Int64(a["kv_s0"])
                + fx.Int64(kvh) * fx.Int64(a["kv_s1"])
                + fx.Int64(uniform(slot) % a["kv_bs"]) * fx.Int64(a["kv_s2"])
            )
            col = d + is_v.select(fx.Int32(HEAD_DIM), fx.Int32(0))
            # Strides count cache elements. The resource points to bytes,
            # while buffer_store indexes the dwords in the current slot.
            origin = a["kv"] + base * fx.Int64(2)
            bo.buffer_store(word, rsrc(origin), col // 2, cache_modifier=CM_DEV)
        else:
            global_store(a["kv"] + e * 2, word)


@traced
def stage_pre(c, key, a):
    """The next layer's head on every CTA: qkv task bid (row group bid / 4, K
    slice bid % 4; its weights in flight over the MSQ2 wait), the slice's
    normed rows (``a["src"]`` x rstd x the next input_layernorm) in LDS, the
    f32 partial -> QKVP; then the finisher CTAs' heads."""
    s, lane, wave, bid = c["S"], c["lane"], c["wave"], c["bid"]
    rg = bid // KSPLIT
    q = bid % KSPLIT
    ops = gemv.loads(lane, wave, a["w_qkv"], rg * ROWS, QK_K, ldk=HIDDEN, k0=q * QK_K)
    wait_rstd(c, c["msq2"], key.out_eps)
    stamp(c["tl_on"], c["tls"], c["tid"], 10)
    build_x(c, a["src"], a["w_nn"], q * QK_K, QK_K, a["src_cm"])
    acc = gemv.mfmas(lane, wave, c["xl"], QK_K + LDS_PAD, QK_K, s, ops)
    store_part(c, acc, bid)
    stamp(c["tl_on"], c["tls"], c["tid"], 11)
    if bid >= HEAD0:
        finish_head(c, key, a, bid - HEAD0)
    stamp(c["tl_on"], c["tls"], c["tid"], 12)


@traced
def wait_flags(c, flags, n):
    if c["tid"] < n:
        c["poll"]([(flags, c["tid"], 1)])
    gpu.barrier()


# ---------------------------------------------------------------- the launch
ABI = KernelAbi(
    (
        "attn",
        "res_in",
        "w_o",
        "w_pn",
        "w_gu",
        "w_d",
        "w_nn",
        "res_out",
        "out",
        "w_qkv",
        "w_qn",
        "w_kn",
        "cos_sin",
        "positions",
        "slots",
        "kv",
        "kv_s0",
        "kv_s1",
        "kv_s2",
        "kv_bs",
        "k_scale",  # unused, kept in the kernel ABI
        "v_scale",  # unused, kept in the kernel ABI
        "q_out",
        "tl",
        "ids",
        "scratch",
        "peers",
        "rank",
        "epoch",
        "slot",
        "health",
        "alarm",
    )
)

_BUILDS: dict = {}


def build(key: DraftPostBuild):
    if key in _BUILDS:
        return _BUILDS[key]
    check(key)
    s, inter = key.tokens, key.inter
    lay = scratch_layout(key)
    play = peer_layout()
    half = peer_half_bytes()
    xk = GU_HALF if gu_split(s) else HIDDEN
    xwords = max(
        s * (xk + LDS_PAD) // 2,
        s * (inter + LDS_PAD) // 2,
        s * (OK + LDS_PAD) // 2,
        s * (QK_K + LDS_PAD) // 2,
    )

    @fx.struct
    class Lds:
        red: fx.Array[fx.Float32, WAVES * 64 * 4, 16]
        sq: fx.Array[fx.Float32, MAX_S * PAIRS, 16]
        rstd: fx.Array[fx.Float32, 16, 16]
        tls: fx.Array[fx.Int64, TL_POINTS, 16]
        xl: fx.Array[fx.Int32, xwords, 16]

    assert lds_bytes(Lds) <= LDS_BYTES, lds_bytes(Lds)

    keyed = key_tuple(key, _SOURCES)
    name = f"k3_dspark_post_s{s}_i{inter}_p{int(key.post)}{int(key.pre)}"
    name += "_e" if key.embed else ""
    name += "_t" if key.timeline else ""

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def draft_post(
        attn: Int64,
        res_in: Int64,
        w_o: Int64,
        w_pn: Int64,
        w_gu: Int64,
        w_d: Int64,
        w_nn: Int64,
        res_out: Int64,
        out: Int64,
        w_qkv: Int64,
        w_qn: Int64,
        w_kn: Int64,
        cos_sin: Int64,
        positions: Int64,
        slots: Int64,
        kv: Int64,
        kv_s0: Int32,
        kv_s1: Int32,
        kv_s2: Int32,
        kv_bs: Int32,
        k_scale: Int64,
        v_scale: Int64,
        q_out: Int64,
        tl: Int64,
        ids: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        slot: Int32,
        health: Int64,
        alarm: Int64,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane = tid % 64
        wave = tid // 64
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(Lds).peek()
        mb = Mailbox(step_tag(epoch, slot) - 1, health, alarm, region_ids(REGIONS))
        par = launch_parity(epoch, slot)
        bases = peer_bases(peers, TP)
        own = load_ptr64(peers, rank)
        peer = {}
        for region in ("ar1", "ar2"):
            off = play[region][0]
            peer[region] = [
                shift(preg(b, off, region), fx.Int64(par) * half) for b in bases
            ]
            peer[region + "_own"] = shift(preg(own, off, region), fx.Int64(par) * half)
        c = {
            "S": s,
            "tid": tid,
            "bid": bid,
            "lane": lane,
            "wave": wave,
            "rank": rank,
            "mb": mb,
            "put": mb.put,
            "poll": mb.poll,
            "red": lds.red.ptr,
            "sq": lds.sq.ptr,
            "rstd": lds.rstd.ptr,
            "xl": lds.xl.ptr,
            "act": scratch + fx.Int64(lay["act"][0]),
            "qkvp": scratch + fx.Int64(lay["qkvp"][0]),
            "msq2": sreg(scratch, lay["msq2"][0], "msq2"),
            "qkvrdy": sreg(scratch, lay["qkvrdy"][0], "qkvrdy"),
            "gurdy": sreg(scratch, lay["gurdy"][0], "gurdy"),
        }
        res = scratch + fx.Int64(lay["res"][0])
        msq1 = sreg(scratch, lay["msq1"][0], "msq1")
        msq2 = c["msq2"]
        is_red = bid >= NW
        is_w = bid < NW
        rb = bid - NW  # a reducer's index
        on, tls = key.timeline, lds.tls.ptr
        c["tl_on"], c["tls"] = on, tls
        stamp_begin(on, tls, tid, TL_POINTS)

        if const_expr(key.post):
            # ---- workers: the attention rows and o_proj's two tasks first;
            # the gate_up weights only after them (every CU's loads share the
            # memory, an earlier gate_up issue holds o_proj back); the
            # reducers issue none (their AR polls would wait behind them)
            o_n = HIDDEN * OK * 2
            g_n = 2 * inter * HIDDEN * 2
            d_n = HIDDEN * inter * 2
            al = row_loads(c, attn, OK)
            rocdl.sched_barrier(0)
            oops = wloads(lane, wave, w_o, o_n, lambda r: bid * ROWS + r, OK, is_w)
            oops1 = wloads(
                lane, wave, w_o, o_n, lambda r: (bid + NW) * ROWS + r, OK, is_w
            )
            if is_w:
                rows_store(c, al, OK)
                acc_o = gemv.mfmas(lane, wave, c["xl"], OK + LDS_PAD, OK, s, oops)
                push_partial(c, acc_o, bid, peer["ar1"])
                acc_o1 = gemv.mfmas(lane, wave, c["xl"], OK + LDS_PAD, OK, s, oops1)
                push_partial(c, acc_o1, bid + NW, peer["ar1"])
            stamp(on, tls, tid, 1)

            # ---- reducers: AR1 + residual -> RES, MSQ1
            if is_red:
                reduce_add(c, rb, peer["ar1_own"], res_in, 0, res, msq1)
            stamp(on, tls, tid, 2)

            # ---- workers: the gate_up weights in flight over the MSQ1 wait,
            # the normed rows, gate_up -> ACT; the down weights in flight
            # from right after the gate_up MFMAs
            if is_w:
                gops = wloads(
                    lane,
                    wave,
                    w_gu,
                    g_n,
                    lambda r: (r < 8).select(8 * bid + r, inter + 8 * bid + r - 8),
                    HIDDEN,
                    is_w,
                )
                wait_rstd(c, msq1, key.eps)
                stamp(on, tls, tid, 3)
                if const_expr(gu_split(s)):
                    hc = GU_HALF // gemv.KCH
                    build_x(c, res, w_pn, 0, GU_HALF)
                    stamp(on, tls, tid, 4)
                    acc_g = gu_mfmas(
                        lane, wave, c["xl"], s, gops, 0, hc,
                        fx.Vector.filled(4, 0.0, fx.Float32),
                    )  # fmt: skip
                    gpu.barrier()
                    build_x(c, res, w_pn, GU_HALF, GU_HALF)
                    acc_g = gu_mfmas(lane, wave, c["xl"], s, gops, hc, 2 * hc, acc_g)
                else:
                    build_x(c, res, w_pn)
                    stamp(on, tls, tid, 4)
                    acc_g = gemv.mfmas(
                        lane, wave, c["xl"], HIDDEN + LDS_PAD, HIDDEN, s, gops
                    )
                dops, dops1 = store_act(
                    c,
                    acc_g,
                    bid,
                    inter,
                    lambda: (
                        wloads(
                            lane, wave, w_d, d_n, lambda r: bid * ROWS + r, inter, is_w
                        ),
                        wloads(
                            lane,
                            wave,
                            w_d,
                            d_n,
                            lambda r: (bid + NW) * ROWS + r,
                            inter,
                            is_w,
                        ),
                    ),
                    2 * 4 * gemv.chunks(inter)[0],
                )
                stamp(on, tls, tid, 5)

                # ---- down: every task's ACT, then both down tasks
                wait_flags(c, c["gurdy"], gu_tasks(inter))
                stamp(on, tls, tid, 6)
                actl = row_loads(c, c["act"], inter, CM_DEV)
                rows_store(c, actl, inter)
                stamp(on, tls, tid, 7)
                acc_d = gemv.mfmas(lane, wave, c["xl"], inter + LDS_PAD, inter, s, dops)
                push_partial(c, acc_d, bid, peer["ar2"])
                acc_d1 = gemv.mfmas(
                    lane, wave, c["xl"], inter + LDS_PAD, inter, s, dops1
                )
                push_partial(c, acc_d1, bid + NW, peer["ar2"])
                stamp(on, tls, tid, 8)

            # ---- reducers: AR2 + RES -> res_out, MSQ2 (-> out)
            if is_red:
                items = reduce_add(c, rb, peer["ar2_own"], res, CM_DEV, res_out, msq2)
                stamp(on, tls, tid, 9)
                if const_expr(not key.pre):
                    wait_rstd(c, msq2, key.out_eps)
                    stamp(on, tls, tid, 10)
                    for live, t, col, m0, m1 in items:
                        w = fx.Int32(
                            bo.buffer_load(
                                rsrc(w_nn), col // 2, vec_width=1, dtype=T.i32
                            )
                        )
                        w0, w1 = bf2_f32(w)
                        rs = fx.ptr_load(c["rstd"] + t)
                        if live:
                            bo.buffer_store(
                                bf16_pair(m0 * rs * w0, m1 * rs * w1),
                                rsrc(out),
                                (t * HIDDEN + col) // 2,
                            )
        else:
            # ---- the draft's first launch: the embeddings' sums of squares
            if is_red:
                if const_expr(key.embed):
                    norm_parts(c, rb, res_in, msq2, ids, res_out)
                else:
                    norm_parts(c, rb, res_in, msq2)

        if const_expr(key.pre):
            stage_pre(
                c,
                key,
                {
                    "src": res_out if key.post or key.embed else res_in,
                    "src_cm": CM_DEV if key.post or key.embed else 0,
                    "w_nn": w_nn,
                    "w_qkv": w_qkv,
                    "w_qn": w_qn,
                    "w_kn": w_kn,
                    "cos_sin": cos_sin,
                    "positions": positions,
                    "slots": slots,
                    "kv": kv,
                    "kv_s0": kv_s0,
                    "kv_s1": kv_s1,
                    "kv_s2": kv_s2,
                    "kv_bs": kv_bs,
                    "q_out": q_out,
                },
            )
        stamp_flush(on, tls, tl, tid, bid, TL_POINTS)

    @flyc.jit
    def launch(
        attn: Int64,
        res_in: Int64,
        w_o: Int64,
        w_pn: Int64,
        w_gu: Int64,
        w_d: Int64,
        w_nn: Int64,
        res_out: Int64,
        out: Int64,
        w_qkv: Int64,
        w_qn: Int64,
        w_kn: Int64,
        cos_sin: Int64,
        positions: Int64,
        slots: Int64,
        kv: Int64,
        kv_s0: Int32,
        kv_s1: Int32,
        kv_s2: Int32,
        kv_bs: Int32,
        k_scale: Int64,
        v_scale: Int64,
        q_out: Int64,
        tl: Int64,
        ids: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        slot: Int32,
        health: Int64,
        alarm: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        draft_post(
            attn,
            res_in,
            w_o,
            w_pn,
            w_gu,
            w_d,
            w_nn,
            res_out,
            out,
            w_qkv,
            w_qn,
            w_kn,
            cos_sin,
            positions,
            slots,
            kv,
            kv_s0,
            kv_s1,
            kv_s2,
            kv_bs,
            k_scale,
            v_scale,
            q_out,
            tl,
            ids,
            scratch,
            peers,
            rank,
            epoch,
            slot,
            health,
            alarm,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    ABI.check(draft_post, launch)
    _BUILDS[key] = launch
    return launch


def _ptr(t) -> int:
    return 0 if t is None else t.data_ptr()


def draft_post_launch(
    key: DraftPostBuild,
    *,
    res_in,
    w_nn,
    scratch,
    peers,
    rank: int,
    epoch,
    slot: int,
    health,
    alarm: int,
    attn=None,
    w_o=None,
    w_pn=None,
    w_gu=None,
    w_d=None,
    res_out=None,
    out=None,
    pre=None,
    tl=None,
    ids=None,
):
    """Host launcher. With ``key.post``: ``attn`` [S, 768] bf16 (o_proj's
    input), ``res_in`` / ``res_out`` [S, 7168] bf16 (``res_in`` is not
    written), the layer's weights as vLLM holds them (o_proj [7168, 768],
    gate_up [2 I, 7168], down [7168, I], the norms [7168]) and, without
    ``key.pre``, ``out`` [S, 7168]. Without ``key.post`` ``res_in`` is the
    embeddings. With ``key.pre``, ``pre`` holds the next layer's ``w_qkv``
    [1024, 7168], ``w_qn`` / ``w_kn`` [64], ``cos_sin`` [P, 64] bf16,
    ``positions`` / ``slots`` [S] int64, ``kv`` (its cache, logical [blocks,
    2, block_size, 128] bf16) and ``q_out`` [S, 12, 64]; ``w_nn`` is its
    input_layernorm. ``peers`` is the TP table of the draft's peer buffer
    (``peer_bytes``), ``scratch`` at least ``scratch_bytes(key)``."""
    import torch

    s = key.tokens
    shapes: list[tuple[torch.Tensor, tuple[int, ...]]] = [(w_nn, (HIDDEN,))]
    if key.embed:
        assert (
            res_in.dim() == 2 and res_in.shape[1] == HIDDEN and res_in.is_contiguous()
        )
        assert res_in.numel() * 2 < 2**32 and ids.dtype == torch.int32
        shapes += [(ids, (s,)), (res_out, (s, HIDDEN))]
    else:
        shapes.append((res_in, (s, HIDDEN)))
    if key.post:
        shapes += [
            (attn, (s, OK)),
            (res_out, (s, HIDDEN)),
            (w_o, (HIDDEN, OK)),
            (w_gu, (2 * key.inter, HIDDEN)),
            (w_d, (HIDDEN, key.inter)),
            (w_pn, (HIDDEN,)),
        ]
        if not key.pre:
            shapes.append((out, (s, HIDDEN)))
    kv_st = (0, 0, 0, 1)
    if key.pre:
        p = pre
        kv = p["kv"]
        assert (
            kv.dtype == torch.bfloat16
            and kv.dim() == 4
            and kv.shape[1] == KV_HEADS
            and kv.shape[3] == 2 * HEAD_DIM
        ), (kv.dtype, tuple(kv.shape))
        assert kv.stride(3) == 1 and max(kv.stride(i) for i in range(3)) < 2**31
        kv_st = (kv.stride(0), kv.stride(1), kv.stride(2), kv.shape[2])
        assert (
            p["cos_sin"].dtype == torch.bfloat16 and p["cos_sin"].shape[1] == HEAD_DIM
        )
        assert p["positions"].dtype == torch.int64 and p["slots"].dtype == torch.int64
        shapes += [
            (p["w_qkv"], (QKV_ROWS, HIDDEN)),
            (p["w_qn"], (HEAD_DIM,)),
            (p["w_kn"], (HEAD_DIM,)),
            (p["positions"], (s,)),
            (p["slots"], (s,)),
            (p["q_out"], (s, Q_HEADS, HEAD_DIM)),
            (p["cos_sin"], tuple(p["cos_sin"].shape)),
        ]
    for t, shape in shapes:
        assert tuple(t.shape) == shape and t.is_contiguous(), (tuple(t.shape), shape)
    p = pre or {}
    f = build(key)
    _run_compiled(
        f,
        _ptr(attn),
        res_in.data_ptr(),
        _ptr(w_o),
        _ptr(w_pn),
        _ptr(w_gu),
        _ptr(w_d),
        w_nn.data_ptr(),
        _ptr(res_out),
        _ptr(out),
        _ptr(p.get("w_qkv")),
        _ptr(p.get("w_qn")),
        _ptr(p.get("w_kn")),
        _ptr(p.get("cos_sin")),
        _ptr(p.get("positions")),
        _ptr(p.get("slots")),
        _ptr(p.get("kv")),
        *kv_st,
        0,
        0,
        _ptr(p.get("q_out")),
        _ptr(tl),
        _ptr(ids),
        scratch.data_ptr(),
        peers.data_ptr(),
        rank,
        epoch.data_ptr(),
        slot,
        health.data_ptr(),
        alarm,
        torch.cuda.current_stream(),
    )
