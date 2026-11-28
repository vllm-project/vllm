# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Geometry and buffer layout of the Qwen4 MoE megakernel workspace."""

import os
from dataclasses import dataclass
from functools import cached_property

HIDDEN = 2560
INTER = 640
TOPK = 10
# Routing slots per token in the exchanged tables.
SLOTS = TOPK
NUM_EXPERTS = 512
# EP size the kernels are built for; FC2 direct-write bases hold 8 sources.
NUM_RANKS = int(os.environ.get("Q4MOE_NUM_RANKS", "4"))
assert NUM_RANKS in (2, 4, 8), NUM_RANKS
LOCAL_EXPERTS = NUM_EXPERTS // NUM_RANKS
GEMM_EXPERTS = LOCAL_EXPERTS
SF_VEC = 16
X_BYTES = HIDDEN // 2
SF_BYTES = HIDDEN // SF_VEC
ROW_BYTES = HIDDEN * 2
TILE_M = 128
# Sort tables are sized for 32 lanes x (SORT_EXPERTS // 32) experts >=
# GEMM_EXPERTS; DispatchSort needs at least SORT_EXPERTS threads.
SORT_EXPERTS = (GEMM_EXPERTS + 31) // 32 * 32
# Token chunks of the chunked combine (push and reduce overlap per chunk).
MAX_CHUNKS = 16
# Landing rows per source of the Lamport combine (tokens per rank): the
# default and largest LAMPORT_MAX switch point.
LAMPORT_ROWS = 512
# Bytes between the two epoch-parity sets of `recv_m` and `rhist`.
RECV_M_SET = 64
RHIST_SET = NUM_EXPERTS * 4
assert RECV_M_SET >= NUM_RANKS * 4 and RHIST_SET >= NUM_RANKS * LOCAL_EXPERTS * 4
# Streaming dispatch: local-expert groups with their own arrival flag; push
# segments are (group, remote destination) pairs.
MAX_GROUPS = 64
MAX_SEGS = MAX_GROUPS * (NUM_RANKS - 1)
# Counters and flags get a line of their own: they take atomics or polls,
# often from every CTA or rank at once.
LINE = 128
# DispatchSort / Combine CTAs with a slot in the (debug) phase trace.
TRACE_CTAS = 256


def _align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def _pack(*regions: tuple[str, int, int]) -> tuple[dict[str, int], int]:
    """Offsets of consecutive `(name, bytes, alignment)` regions, and the end
    of the last one."""
    offs: dict[str, int] = {}
    end = 0
    for name, size, align in regions:
        offs[name] = _align(end, align)
        end = offs[name] + size
    return offs, end


def max_num_tiles(num_tokens: int, tile: int = TILE_M) -> int:
    pairs = num_tokens * SLOTS
    if pairs <= GEMM_EXPERTS:
        return pairs
    return (pairs + (tile - 1) * GEMM_EXPERTS) // tile


# SymmLayout's signal block, offsets from `SymmLayout.meta`.
_META, _META_BYTES = _pack(
    ("recv_m", 2 * RECV_M_SET, LINE),
    ("disp_cnt", NUM_RANKS * 4, LINE),
    ("comb_cnt", NUM_RANKS * 4, LINE),
    ("rout_flag", NUM_RANKS * 4, LINE),
    ("chunk_flag", MAX_CHUNKS * NUM_RANKS * 4, LINE),
    ("grp_flag", MAX_GROUPS * NUM_RANKS * 4, LINE),
    ("call_m", (NUM_RANKS + 1) * 4, LINE),
    ("rhist", 2 * RHIST_SET, LINE),
)


@dataclass(frozen=True)
class SymmLayout:
    """Byte offsets inside one rank's symmetric buffer.

    Slabs indexed `[src_rank][token]` are written by the source rank:
    `x`/`sf` hold the NVFP4 token, `ids`/`w` its routing. `comb` is
    indexed `[expert_rank][token]` and receives the expert rank's partial
    sum of this rank's token. Counters are monotonic and compared to
    `(epoch + 1) * num_ctas`.

    Every source writes `ids`, `recv_m` and `rhist` to all ranks, also to
    those it does not wait for in the Lamport combine: these have two sets
    indexed by epoch parity. A set is rewritten two calls later, after the
    exchange that follows the reader's combine.
    """

    cap: int

    def __post_init__(self):
        rows = NUM_RANKS * self.cap
        regions = [
            ("x", self.x, rows * X_BYTES),
            ("sf", self.sf, rows * SF_BYTES),
            ("ids", self.ids, rows * SLOTS * 4),
            ("w", self.w, rows * SLOTS * 4),
            ("comb", self.comb, rows * ROW_BYTES),
            ("meta", self.meta, _META_BYTES),
            ("lcomb", self.lcomb, NUM_RANKS * self.lrows * ROW_BYTES),
            ("ids set 1", self.ids + self.ids_set, rows * SLOTS * 4),
            ("end", self.nbytes, 0),
        ]
        for (a, off_a, size_a), (b, off_b, _) in zip(regions, regions[1:]):
            assert off_a + size_a <= off_b, (a, off_a, size_a, b, off_b)

    @property
    def x(self) -> int:
        return 0

    @property
    def sf(self) -> int:
        return self.x + NUM_RANKS * self.cap * X_BYTES

    @property
    def ids(self) -> int:
        return self.sf + NUM_RANKS * self.cap * SF_BYTES

    @property
    def ids_set(self) -> int:
        # the second set follows the Lamport landing rows
        return _align(self.lcomb + NUM_RANKS * self.lrows * ROW_BYTES, 4096) - self.ids

    @property
    def w(self) -> int:
        return self.ids + NUM_RANKS * self.cap * SLOTS * 4

    @property
    def comb(self) -> int:
        return _align(self.w + NUM_RANKS * self.cap * SLOTS * 4, 4096)

    @property
    def meta(self) -> int:
        return self.comb + NUM_RANKS * self.cap * ROW_BYTES

    @property
    def recv_m(self) -> int:
        # [2][NUM_RANKS], RECV_M_SET bytes apart
        return self.meta + _META["recv_m"]

    @property
    def disp_cnt(self) -> int:
        return self.meta + _META["disp_cnt"]

    @property
    def comb_cnt(self) -> int:
        return self.meta + _META["comb_cnt"]

    @property
    def rout_flag(self) -> int:
        # [NUM_RANKS]: epoch + 1 once the source rank's routing rows landed
        # (streaming dispatch; token rows follow per expert group)
        return self.meta + _META["rout_flag"]

    @property
    def chunk_flag(self) -> int:
        # [MAX_CHUNKS][NUM_RANKS]: epoch + 1 once the source rank's combine
        # rows of a token chunk have landed
        return self.meta + _META["chunk_flag"]

    @property
    def grp_flag(self) -> int:
        # [MAX_GROUPS][NUM_RANKS]: epoch + 1 once the source rank's token rows
        # whose lowest local expert here is in the group have landed
        return self.meta + _META["grp_flag"]

    @property
    def call_m(self) -> int:
        # [NUM_RANKS] tokens per source of the running call, then its epoch
        # parity: this rank's DispatchSort's copies for its Combine (the
        # Lamport combine advances the epoch at its start); Combine's first
        # loads are slower from the private workspace
        return self.meta + _META["call_m"]

    @property
    def rhist(self) -> int:
        # [2][NUM_RANKS][LOCAL_EXPERTS]: the source rank's pairs per local
        # expert here (sent by DispatchSort's counting warp)
        return self.meta + _META["rhist"]

    @property
    def lrows(self) -> int:
        return min(self.cap, LAMPORT_ROWS)

    @property
    def lcomb(self) -> int:
        # [expert_rank][lrows] Lamport combine landing rows, each 16 B armed
        # with -1 words until the expert rank's partial lands
        return _align(self.meta + _META_BYTES, 4096)

    @property
    def nbytes(self) -> int:
        return self.ids + self.ids_set + NUM_RANKS * self.cap * SLOTS * 4


@dataclass(frozen=True)
class LocalLayout:
    """Byte offsets inside one rank's private int32 workspace."""

    cap: int

    @property
    def max_tiles(self) -> int:
        # even: FC1's tile pairs write a row-less tile past an odd last one
        return _align(max_num_tiles(NUM_RANKS * self.cap), 2)

    @property
    def max_perm(self) -> int:
        return self.max_tiles * TILE_M

    @cached_property
    def _off(self) -> dict[str, int]:
        cap = self.cap
        offs, end = _pack(
            ("epoch", 4, LINE),
            # Combine CTA arrivals
            ("done", 4, LINE),
            ("ntiles", 4, LINE),
            # epoch + 1 once DispatchSort wrote the tile tables
            ("tables_ready", 4, LINE),
            # [2][SORT_EXPERTS], indexed by epoch parity
            ("counts", 2 * SORT_EXPERTS * 4, LINE),
            # DispatchSort / Combine CTA arrivals
            ("arrive0", 4, LINE),
            ("arrive1", 4, LINE),
            # Combine work cursor (chunked row claims)
            ("push_head", 4, LINE),
            # chunked combine: reduce cursor, completed chunks, completed push
            # units per token chunk ([MAX_CHUNKS], LINE apart)
            ("reduce_head", 4, LINE),
            ("chunks_done", 4, LINE),
            ("chunk_cnt", MAX_CHUNKS * LINE, LINE),
            ("tile_expert", self.max_tiles * 4, LINE),
            ("tile_limit", self.max_tiles * 4, LINE),
            ("perm", self.max_perm * 4, LINE),
            # [NUM_RANKS * cap] local expert count of each received token row
            ("rlocal", NUM_RANKS * cap * 4, LINE),
            # [2 kernels][TRACE_CTAS][8] int64 phase timestamps (debug only)
            ("trace", 2 * TRACE_CTAS * 8 * 8, LINE),
            # Streaming dispatch (sender side): push cursor, push CTA arrivals
            ("push_ctl", 4, LINE),
            ("push_arrive", 4, LINE),
            # next FC1 tile when the push runs in FC1's first CTAs
            ("fc1_ctr", 4, LINE),
            # [cap] int64: lowest-local-expert group per remote destination, 8
            # bits each
            ("tkey", cap * 8, LINE),
            # [2][MAX_SEGS] rows per push segment and scatter cursors, indexed
            # by epoch parity
            ("seg_cnt", 2 * MAX_SEGS * 4, LINE),
            ("seg_cur", 2 * MAX_SEGS * 4, LINE),
            # [MAX_SEGS] pushed units per segment, LINE apart
            ("seg_done", MAX_SEGS * LINE, LINE),
            # (token << 9 | segment) per pushed row, segments padded to 4 rows
            ("push_list", ((NUM_RANKS - 1) * cap + 4 * MAX_SEGS) * 4, LINE),
            # [cap] this rank's quantized rows (x then scales), DispatchPush
            # source
            ("stage", cap * (X_BYTES + SF_BYTES), LINE),
            # [NUM_EXPERTS] this rank's pairs per expert (DispatchSort's
            # counting warps; cleared by the warp that forwards them)
            ("send_hist", NUM_EXPERTS * 4, LINE),
            # DispatchSort CTAs whose pairs are in send_hist
            ("hist_arrive", 4, LINE),
        )
        return {**offs, "nbytes": _align(end, LINE)}

    @property
    def epoch(self) -> int:
        return self._off["epoch"]

    @property
    def done(self) -> int:
        return self._off["done"]

    @property
    def ntiles(self) -> int:
        return self._off["ntiles"]

    @property
    def tables_ready(self) -> int:
        return self._off["tables_ready"]

    @property
    def counts(self) -> int:
        return self._off["counts"]

    @property
    def arrive0(self) -> int:
        return self._off["arrive0"]

    @property
    def arrive1(self) -> int:
        return self._off["arrive1"]

    @property
    def push_head(self) -> int:
        return self._off["push_head"]

    @property
    def reduce_head(self) -> int:
        return self._off["reduce_head"]

    @property
    def chunks_done(self) -> int:
        return self._off["chunks_done"]

    @property
    def chunk_cnt(self) -> int:
        return self._off["chunk_cnt"]

    @property
    def tile_expert(self) -> int:
        return self._off["tile_expert"]

    @property
    def tile_limit(self) -> int:
        return self._off["tile_limit"]

    @property
    def perm(self) -> int:
        return self._off["perm"]

    @property
    def rlocal(self) -> int:
        return self._off["rlocal"]

    @property
    def trace(self) -> int:
        return self._off["trace"]

    @property
    def push_ctl(self) -> int:
        return self._off["push_ctl"]

    @property
    def push_arrive(self) -> int:
        return self._off["push_arrive"]

    @property
    def fc1_ctr(self) -> int:
        return self._off["fc1_ctr"]

    @property
    def tkey(self) -> int:
        return self._off["tkey"]

    @property
    def seg_cnt(self) -> int:
        return self._off["seg_cnt"]

    @property
    def seg_cur(self) -> int:
        return self._off["seg_cur"]

    @property
    def seg_done(self) -> int:
        return self._off["seg_done"]

    @property
    def push_list(self) -> int:
        return self._off["push_list"]

    @property
    def stage(self) -> int:
        return self._off["stage"]

    @property
    def send_hist(self) -> int:
        return self._off["send_hist"]

    @property
    def hist_arrive(self) -> int:
        return self._off["hist_arrive"]

    @property
    def nbytes(self) -> int:
        return self._off["nbytes"]
