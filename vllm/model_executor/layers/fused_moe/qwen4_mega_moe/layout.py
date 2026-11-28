# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Geometry and buffer layout of the Qwen4 MoE megakernel workspace."""

import os
from dataclasses import dataclass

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
# GEMM_EXPERTS; DispatchSort and Combine need at least SORT_EXPERTS threads.
SORT_EXPERTS = max(160, (GEMM_EXPERTS + 31) // 32 * 32)
# Token chunks of the chunked combine (push and reduce overlap per chunk).
MAX_CHUNKS = 16
# Landing rows per source of the Lamport combine (tokens per rank): the
# default and largest LAMPORT_MAX switch point.
LAMPORT_ROWS = 512
# Bytes between the two epoch-parity sets of `recv_m` and `rhist`.
RECV_M_SET = 64
RHIST_SET = NUM_EXPERTS * 4
# Streaming dispatch: local-expert groups with their own arrival flag; push
# segments are (group, remote destination) pairs.
MAX_GROUPS = 64
MAX_SEGS = MAX_GROUPS * (NUM_RANKS - 1)


def _align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def max_num_tiles(num_tokens: int, tile: int = TILE_M) -> int:
    pairs = num_tokens * SLOTS
    if pairs <= GEMM_EXPERTS:
        return pairs
    return (pairs + (tile - 1) * GEMM_EXPERTS) // tile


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
        return self.meta

    @property
    def disp_cnt(self) -> int:
        return self.meta + 128

    @property
    def comb_cnt(self) -> int:
        return self.meta + 256

    @property
    def rout_flag(self) -> int:
        # [NUM_RANKS]: epoch + 1 once the source rank's routing rows landed
        # (streaming dispatch; token rows follow per expert group)
        return self.meta + 384

    @property
    def chunk_flag(self) -> int:
        # [MAX_CHUNKS][NUM_RANKS]: epoch + 1 once the source rank's combine
        # rows of a token chunk have landed
        return self.meta + 512

    @property
    def grp_flag(self) -> int:
        # [MAX_GROUPS][NUM_RANKS]: epoch + 1 once the source rank's token rows
        # whose lowest local expert here is in the group have landed
        return self.meta + 1024

    @property
    def call_m(self) -> int:
        # [NUM_RANKS] tokens per source of the running call, then its epoch
        # parity: this rank's DispatchSort's copies for its Combine (the
        # Lamport combine advances the epoch at its start); Combine's first
        # loads are slower from the private workspace
        return self.meta + 3072

    @property
    def rhist(self) -> int:
        # [2][NUM_RANKS][LOCAL_EXPERTS]: the source rank's pairs per local
        # expert here (sent by DispatchSort's counting warp)
        return self.meta + 4096

    @property
    def lrows(self) -> int:
        return min(self.cap, LAMPORT_ROWS)

    @property
    def lcomb(self) -> int:
        # [expert_rank][lrows] Lamport combine landing rows, each 16 B armed
        # with -1 words until the expert rank's partial lands
        return _align(self.rhist + 2 * RHIST_SET, 4096)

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

    @property
    def epoch(self) -> int:
        return 0

    @property
    def done(self) -> int:
        return 256

    @property
    def ntiles(self) -> int:
        return 384

    @property
    def tables_ready(self) -> int:
        # epoch + 1 once DispatchSort wrote the tile tables
        return 448

    @property
    def counts(self) -> int:
        # [2][SORT_EXPERTS], indexed by epoch parity
        return 512

    @property
    def arrive0(self) -> int:
        return 512 + 2 * SORT_EXPERTS * 4

    @property
    def arrive1(self) -> int:
        return self.arrive0 + 128

    @property
    def push_head(self) -> int:
        # Combine work cursor (chunked row claims)
        return self.arrive0 + 400

    # Chunked-combine counters, one 128 B line each: they take atomics from
    # every warp at once.
    @property
    def red_head(self) -> int:
        return self.arrive0 + 512

    @property
    def chunks_done(self) -> int:
        return self.arrive0 + 640

    @property
    def chunk_cnt(self) -> int:
        # [MAX_CHUNKS] completed push units per token chunk, 128 B apart
        return self.arrive0 + 768

    @property
    def tile_expert(self) -> int:
        return self.chunk_cnt + MAX_CHUNKS * 128

    @property
    def tile_limit(self) -> int:
        return self.tile_expert + _align(self.max_tiles * 4, 128)

    @property
    def perm(self) -> int:
        return self.tile_limit + _align(self.max_tiles * 4, 128)

    @property
    def rlocal(self) -> int:
        # [NUM_RANKS * cap] local expert count of each received token row
        return self.perm + _align(self.max_perm * 4, 128)

    @property
    def trace(self) -> int:
        # [2 kernels][256 CTAs][8] int64 phase timestamps (debug only)
        return self.rlocal + _align(NUM_RANKS * self.cap * 4, 128)

    # Streaming dispatch (sender side).
    @property
    def push_ctl(self) -> int:
        # push cursor at +0, push CTA arrivals at +128
        return self.trace + 2 * 256 * 8 * 8

    @property
    def fc1_ctr(self) -> int:
        # next FC1 tile when the push runs in FC1's first CTAs
        return self.push_ctl + 256

    @property
    def tkey(self) -> int:
        # [cap] int64: lowest-local-expert group per remote destination, 8 bits
        # each
        return self.push_ctl + 384

    @property
    def seg_cnt(self) -> int:
        # [2][MAX_SEGS] rows per push segment, indexed by epoch parity
        return self.tkey + _align(self.cap * 8, 128)

    @property
    def seg_cur(self) -> int:
        # [2][MAX_SEGS] scatter cursors, indexed by epoch parity
        return self.seg_cnt + 2 * MAX_SEGS * 4

    @property
    def seg_done(self) -> int:
        # [MAX_SEGS] pushed units per segment, 128 B apart
        return self.seg_cur + 2 * MAX_SEGS * 4

    @property
    def push_list(self) -> int:
        # (token << 9 | segment) per pushed row, segments padded to 4 rows
        return self.seg_done + MAX_SEGS * 128

    @property
    def stage(self) -> int:
        # [cap] this rank's quantized rows (x then scales), DispatchPush source
        return self.push_list + _align(
            ((NUM_RANKS - 1) * self.cap + 4 * MAX_SEGS) * 4, 128
        )

    @property
    def send_hist(self) -> int:
        # [NUM_EXPERTS] this rank's pairs per expert (DispatchSort's counting
        # warps; cleared by the warp that forwards them)
        return _align(self.stage + self.cap * (X_BYTES + SF_BYTES), 128)

    @property
    def hist_arrive(self) -> int:
        # DispatchSort CTAs whose pairs are in send_hist
        return self.send_hist + NUM_EXPERTS * 4

    @property
    def nbytes(self) -> int:
        return self.hist_arrive + 128
