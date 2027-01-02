# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Geometry of the DeepSeek-V4.1 attention mega kernel: model widths, a TP
rank's share of them, task counts and the scratch (mailbox) layout."""

from dataclasses import dataclass

from ..common.arch import GFX942
from ..common.plan import BLOCKS

HIDDEN = 5120
Q_RANK = 1280
KV_DIM = 512
QKV_ROWS = Q_RANK + KV_DIM  # 1792
HEAD_DIM = 512
NOPE = 448
ROPE = 64
HALF = ROPE // 2
N_HEADS = 64
O_GROUPS = 8
O_RANK = 1024
WINDOW = 128
TOPK = 512
EPS = 1e-20

ROWS = 16  # GEMV rows a task
# The tokens a GEMV pass takes, at most an MFMA's N (16). A gfx942 pass takes 6
# tokens, as the seam and MoE stages do (``stages.gemv.TILE``), so that K1's x
# tiles and K2's wo_a and wo_b tiles stay within its 64 KB of LDS. A 256-CTA
# fast build (``layer.MonoBuild.fast_256``) aliases K1's q tile onto x and
# serializes K2's wo_b on one accumulator set, fitting 12 tokens (`TILE_256`).
TILE = 6 if GFX942 else 16
TILE_256 = 12
HEAD_TILE = 16  # heads an attention MFMA takes
WOA_ROWS = 32  # a wo_a task's rows: one MX group of its output
MAX_TOKENS = 48

# KV record (V4 fp8_ds_mla): 576 B data rows (448 e4m3 | 64 bf16), then 8 B of
# scales a token (7 UE8M0 + pad) after the block's rows
DATA = 576
# A plain fp8 KV row (--kv-cache-dtype fp8_e4m3): all 512 dims e4m3, RoPE
# dims included, under one per-tensor scale; the block's rows back to back
PLAIN_ROW = 512
# log2(448): softmax p is scaled by 2^P_SHIFT before its e4m3 quant, so a
# chunk's largest p lands on e4m3's largest value
P_SHIFT = 8.807354922057604

# attention: a split is 16 keys; a token has at most TOPK + WINDOW keys
BK = 16
SPLITS = 64  # split slots a (token, head tile): 1024 keys >= TOPK + WINDOW
COLS = 32  # PV columns a group (one MX group of the output)
GROUPS = HEAD_DIM // COLS  # 16

PAIR = 8  # a mailbox (value, tag) pair
# A tuned build (``layer.MonoBuild.tuned``) publishes the flags every CTA polls
# (XRDY, QRDY, CRDY, ARDY) into COPIES copies on lines of their own, and CTA b
# polls copy b % COPIES: 256 CTAs spinning on one region's lines serialize.
COPIES = 8
COPIES_256 = 16
# The heads a combine unit of K2's back merges: 8 (a wave a head); a gfx942
# fast build (``back.BackBuild.fast``) 1 (256 threads, a RoPE pair a lane: a
# wave a SIMD), so a SIMD's VALU work is an eighth of a generic unit's
COMB_HEADS = 8
COMB_HEADS_FAST = 1
# A gfx942 fast build's (``back.BackBuild.fast``) wo_a task: one 16-row MFMA
# tile, its four K-quarter chains on waves 0 .. 3 (the generic task's tile, the
# same sums), half the MFMA work a SIMD of a generic 32-row task. Its output
# goes out as bf16 (``yb``) and wo_b quantizes the rows it takes to vLLM's
# MXFP8 itself, bit for bit the generic X8B.
WOA_ROWS_FAST = ROWS
# Tuned, from this many rows at widths ending in a partial token tile: wo_a's
# ready flags a (task, token tile), wo_b taking a tile once every task
# published it (TP2: 18 / 24 rows measured a loss; TP4: 24 a gain, 18 a loss).
ARDY_MIN_S = 30
ARDY_MIN_S_TP4 = 20


def flag_stride(n: int) -> int:
    """Pairs a copy of an n-flag region: whole 128 B lines."""
    return -(-n // 16) * 16


def flag_copy(c, bid, stride):
    """The first pair of the flag copy CTA `bid` polls (generic: 0). A
    context's `copies` (K2's back: a tuned or a fast build) overrides its
    `tuned`."""
    return bid % COPIES * stride if c.get("copies", c["tuned"]) else 0


def fast_copies(c) -> int:
    """Flag copy count of a build (16 for 256-CTA gfx942 fast builds, else 8)."""
    return COPIES_256 if c.get("fast_256", False) else COPIES


def fast_copy(c, bid, stride):
    """`flag_copy` for a build that takes replicated flag copies (`c["fast_256"]`
    uses `COPIES_256`; tuned / MI300X TP8 fast builds use `COPIES`)."""
    if c.get("fast_256", False):
        return bid % COPIES_256 * stride
    return bid % COPIES * stride if c.get("copies", c["tuned"]) else 0


def on_copy(copy, i):
    """Flag `i` of the copy at pair `copy` (`flag_copy`)."""
    return i if isinstance(copy, int) and copy == 0 else copy + i


def ardy_tiles(s: int, tuned: bool = False, tp: int = 2) -> int:
    """Token tiles wo_a publishes ready flags for (1: one flag a task)."""
    nt = len(token_tiles(s))
    min_s = ARDY_MIN_S_TP4 if tp == 4 else ARDY_MIN_S
    return nt if tuned and nt > 1 and s >= min_s and s % TILE != 0 else 1


def cdiv(a, b):
    return -(-a // b)


def round_up(a, b):
    return cdiv(a, b) * b


@dataclass(frozen=True, slots=True)
class Dims:
    tp: int

    def __post_init__(self):
        assert self.tp in (2, 4, 8), self.tp

    @property
    def heads(self) -> int:
        return N_HEADS // self.tp

    @property
    def head_tiles(self) -> int:
        """16-head MFMA tiles a rank: TP8's 8 heads take one, half of it
        padding (`heads_pad`)."""
        return cdiv(self.heads, HEAD_TILE)

    @property
    def heads_pad(self) -> int:
        """The heads the split stage's LDS and MFMAs hold: whole head tiles.
        The padded heads' columns are computed (each head is its own score
        maximum and its own PV column) but never stored."""
        return self.head_tiles * HEAD_TILE

    @property
    def groups(self) -> int:
        return O_GROUPS // self.tp

    @property
    def group_k(self) -> int:
        """wo_a's K a group: its eight heads' outputs."""
        return self.heads // self.groups * HEAD_DIM  # 4096

    @property
    def o_rows(self) -> int:
        return self.groups * O_RANK

    @property
    def q_rows(self) -> int:
        return self.heads * HEAD_DIM

    @property
    def wqb_tasks(self) -> int:
        return self.q_rows // ROWS

    @property
    def woa_tasks(self) -> int:
        return self.o_rows // WOA_ROWS

    @property
    def wob_tasks(self) -> int:
        return HIDDEN // ROWS  # 320


WQKV_TASKS = QKV_ROWS // ROWS  # 112
WQKV_KPARTS = 2  # wqkv's K split: 224 (row tile, K half) parts
KEYS = TOPK + WINDOW  # a token's attention keys at most


def token_tiles(s, fast_256: bool = False):
    tile = TILE_256 if fast_256 else TILE
    return [(t0, min(tile, s - t0)) for t0 in range(0, s, tile)]


def tile_rows(s, fast_256: bool = False):
    return min(s, TILE_256 if fast_256 else TILE)


def pair_layout(items, start=0, align=256):
    out, off = {}, start
    for name, pairs in items:
        off = round_up(off, align)
        out[name] = (off, pairs * PAIR)
        off += pairs * PAIR
    return out


def byte_layout(items, start=0, align=256):
    out, off = {}, start
    for name, nbytes in items:
        off = round_up(off, align)
        out[name] = (off, nbytes)
        off += nbytes
    return out


def front_scratch(s: int, d: Dims, tuned: bool = False, fast_256: bool = False) -> dict:
    """K1's scratch regions -> (byte offset, bytes): published data (plain
    words behind a flag) and mailbox pairs (`tuned`: `COPIES` copies;
    `fast_256`: `COPIES_256` copies on the 256-CTA gfx942 layout)."""
    nc = COPIES_256 if fast_256 else (COPIES if tuned else 1)
    xrdy = WQKV_KPARTS * s  # a flag a (token, K half)
    return byte_layout(
        [
            ("x8", s * HIDDEN),  # e4m3 words (S > 16: quantized once, shared)
            ("x8s", s * HIDDEN // 32 * 4),  # an i32 code a group
            ("xrdy", (nc * flag_stride(xrdy) if nc > 1 else xrdy) * PAIR),
            ("qkvp", WQKV_KPARTS * s * QKV_ROWS * PAIR),
            ("qx8", s * Q_RANK),  # e4m3 words
            ("qx8s", s * Q_RANK // 32 * 4),  # an i32 code a group
            ("qrdy", (nc * flag_stride(s) if nc > 1 else s) * PAIR),
        ]
    )


def index_qx_bytes(s: int) -> int:
    """The bytes of an index source's QX8B region: QX8's E8M0 group codes,
    row-major [s, Q_RANK / 32]."""
    return s * Q_RANK // 32


def back_scratch(
    s: int,
    d: Dims,
    start: int = 0,
    tuned: bool = False,
    fast: bool = False,
    fast_256: bool = False,
) -> dict:
    """K2's scratch regions, laid out past `start`: published data (plain)
    and flag pairs (`tuned`, `fast`: MI300X TP8 304-CTA build, or `fast_256`:
    gfx942 256-CTA build with `COPIES_256` copies and halved combine units)."""
    assert not (fast and fast_256)
    ck = (
        64 if GFX942 or (d.head_tiles == 2 and s * cdiv(KEYS, 64) <= 256) else 128
    )  # back.chunk_keys
    nchunk = cdiv(KEYS, ck)
    if fast_256:
        # a (token, head group, dims half) a combine unit (`back.comb_halves`)
        crdy = s * d.heads // 4
        nt = len(token_tiles(s, True))
        woa_split = nt > 1 and d.woa_tasks * nt <= BLOCKS
        ntu = nt if woa_split else ardy_tiles(s, True, d.tp)
        ardy = COPIES_256 * ntu * d.woa_tasks
        crdy_pairs = COPIES_256 * flag_stride(crdy)
    else:
        copies = fast or tuned
        crdy = s * d.heads // (COMB_HEADS_FAST if fast else COMB_HEADS)
        ardy = (
            COPIES * (ardy_tiles(s, True, d.tp) if tuned else 1) if copies else 1
        ) * (d.o_rows // WOA_ROWS_FAST if fast else d.woa_tasks)
        crdy_pairs = COPIES * flag_stride(crdy) if copies else crdy
    return byte_layout(
        [
            ("part", s * nchunk * d.heads * HEAD_DIM * 2),  # bf16 partials
            ("pstat", s * nchunk * d.heads * 8),  # (max, sum) f32
            ("srdy", s * nchunk * PAIR),
            ("xo", s * d.q_rows),  # e4m3 words
            ("xos", s * d.q_rows // 32 * 4),  # an i32 code a group
            ("crdy", crdy_pairs * PAIR),
            ("x8b", s * d.o_rows),
            ("x8bs", s * d.o_rows // 32 * 4),
            ("ardy", ardy * PAIR),
        ]
        # a fast build's wo_a output, bf16 (``WOA_ROWS_FAST``)
        + ([("yb", s * d.o_rows * 2)] if fast else []),
        start=start,
    )


def front_end(s: int, d: Dims) -> int:
    """Where K2's regions start: past K1's, which share the launch tag."""
    return round_up(max(o + n for o, n in front_scratch(s, d).values()), 256)


def scratch_bytes(s: int, d: Dims) -> int:
    b = back_scratch(s, d, start=front_end(s, d))
    return round_up(max(o + n for o, n in b.values()), 4096)
