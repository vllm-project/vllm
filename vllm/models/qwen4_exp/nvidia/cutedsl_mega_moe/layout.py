# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Geometry and buffer layout of the Qwen4 MoE megakernel workspace."""

from dataclasses import dataclass
from functools import cached_property

from vllm.utils.math_utils import round_up

HIDDEN = 2560
INTER = 640
TOPK = 10
# Routing slots per token in the exchanged tables.
SLOTS = TOPK
NUM_EXPERTS = 512
# EP sizes the kernels are built for; FC2 direct-write bases hold 8 sources.
EP_SIZES = (2, 4, 8)
SF_VEC = 16
X_BYTES = HIDDEN // 2
SF_BYTES = HIDDEN // SF_VEC
ROW_BYTES = HIDDEN * 2
TILE_M = 128
# Token chunks of the chunked combine (push and reduce overlap per chunk).
MAX_CHUNKS = 16
# Landing rows per source of the Lamport combine: it runs up to this many
# tokens per rank.
LAMPORT_ROWS = 512
# Landing rows (all sources) of the Lamport dispatch per epoch parity: it runs
# while num_ranks x its token slots per source fit.
LAMPORT_DISPATCH_ROWS = 512
# Words of the Lamport dispatch landing rows are armed with 0x88888888: no
# NVFP4 word with -0 elements written as +0 takes it, nor a scale word (E4M3
# scales are non-negative: `a1_gscale` > 0); the dispatch sends an expert id
# equal to it as -1 and a router weight equal to it one ulp off.
DISPATCH_SENTINEL = -0x77777778
# Bytes between the two epoch-parity sets of `recv_m` and `rhist`.
RECV_M_SET = 64
RHIST_SET = NUM_EXPERTS * 4
# Streaming dispatch: local-expert groups with their own arrival flag.
MAX_GROUPS = 64
# Tokens per rank: the streaming dispatch's push list packs a token's index
# above its 9-bit segment in an int32.
MAX_CAPACITY = 1 << 22
# Counters and flags get a line of their own: they take atomics or polls,
# often from every CTA or rank at once.
LINE = 128


def _pack(*regions: tuple[str, int, int]) -> tuple[dict[str, int], int]:
    """Offsets of consecutive `(name, bytes, alignment)` regions, and the end
    of the last one."""
    offs: dict[str, int] = {}
    end = 0
    for name, size, align in regions:
        offs[name] = round_up(end, align)
        end = offs[name] + size
    return offs, end


@dataclass(frozen=True)
class EpGeometry:
    """The EP size the kernels are compiled for: every rank owns
    `local_experts` consecutive experts."""

    num_ranks: int

    def __post_init__(self):
        if self.num_ranks not in EP_SIZES:
            raise ValueError(
                f"qwen4_mega_moe runs on {', '.join(map(str, EP_SIZES))} EP "
                f"ranks, got {self.num_ranks}"
            )
        assert self.num_ranks * 4 <= RECV_M_SET
        assert self.num_ranks * self.local_experts * 4 <= RHIST_SET

    @property
    def local_experts(self) -> int:
        return NUM_EXPERTS // self.num_ranks

    @property
    def sort_experts(self) -> int:
        """Sort tables are sized for 32 lanes x (`sort_experts` // 32) experts
        >= `local_experts`; DispatchSort needs at least `sort_experts`
        threads."""
        return (self.local_experts + 31) // 32 * 32

    @property
    def max_segs(self) -> int:
        """Streaming dispatch push segments: (group, remote destination)
        pairs."""
        return MAX_GROUPS * (self.num_ranks - 1)

    def max_num_tiles(self, num_tokens: int, tile: int = TILE_M) -> int:
        pairs = num_tokens * SLOTS
        if pairs <= self.local_experts:
            return pairs
        return (pairs + (tile - 1) * self.local_experts) // tile


@dataclass(frozen=True)
class SymmLayout:
    """Byte offsets inside one rank's symmetric buffer.

    Slabs indexed `[src_rank][token]` are written by the source rank:
    `x`/`sf` hold the NVFP4 token and `w` its routing weights (on the ranks
    of its experts), `ids` its experts (on every rank). `comb` is
    indexed `[expert_rank][token]` and receives the expert rank's partial
    sum of this rank's token. The counters `disp_cnt` and `comb_cnt` take
    one signal per source and call: they are monotonic and compared to
    `epoch + 1`. The epoch, the counters and the flags compared to it are
    int64: a flag that only some calls set must not wrap around to look
    ready.

    Every source writes `ids`, `recv_m` and `rhist` to all ranks, also to
    those it does not wait for in the Lamport combine: these have two sets
    indexed by epoch parity. A set is rewritten two calls later, after the
    exchange that follows the reader's combine.

    The Lamport dispatch writes the same rows into armed landing rows
    `l*` instead, by epoch parity, and sends no signal: its readers poll
    every word and the combine re-arms them. A set is rewritten two calls
    later, by a source that has read the reader's routing rows of the call
    in between (sent after the reader's combine).
    """

    cap: int
    geo: EpGeometry

    def __post_init__(self):
        rows = self.geo.num_ranks * self.cap
        regions = [
            ("x", self.x, rows * X_BYTES),
            ("sf", self.sf, rows * SF_BYTES),
            ("ids", self.ids, rows * SLOTS * 4),
            ("w", self.w, rows * SLOTS * 4),
            ("comb", self.comb, rows * ROW_BYTES),
            ("meta", self.meta, self._meta["nbytes"]),
            ("lcomb", self.lcomb, self.geo.num_ranks * self.lrows * ROW_BYTES),
            ("ids set 1", self.ids + self.ids_set, rows * SLOTS * 4),
            ("lx", self.lx, LAMPORT_DISPATCH_ROWS * X_BYTES),
            ("lsf", self.lsf, LAMPORT_DISPATCH_ROWS * SF_BYTES),
            ("lids", self.lids, LAMPORT_DISPATCH_ROWS * SLOTS * 4),
            ("lw", self.lw, LAMPORT_DISPATCH_ROWS * SLOTS * 4),
            ("l* set 1", self.lx + self.lset, self.lset),
            ("end", self.nbytes, 0),
        ]
        for (a, off_a, size_a), (b, off_b, _) in zip(regions, regions[1:]):
            assert off_a + size_a <= off_b, (a, off_a, size_a, b, off_b)

    @cached_property
    def _meta(self) -> dict[str, int]:
        """The signal block's offsets from `meta`, and its size."""
        n = self.geo.num_ranks
        offs, end = _pack(
            ("recv_m", 2 * RECV_M_SET, LINE),
            ("disp_cnt", n * 8, LINE),
            ("comb_cnt", n * 8, LINE),
            ("rout_flag", n * 8, LINE),
            ("chunk_flag", MAX_CHUNKS * n * 8, LINE),
            ("grp_flag", MAX_GROUPS * n * 8, LINE),
            ("call_m", (n + 1) * 4, LINE),
            ("rhist", 2 * RHIST_SET, LINE),
        )
        return {**offs, "nbytes": end}

    @property
    def x(self) -> int:
        return 0

    @property
    def sf(self) -> int:
        return self.x + self.geo.num_ranks * self.cap * X_BYTES

    @property
    def ids(self) -> int:
        return self.sf + self.geo.num_ranks * self.cap * SF_BYTES

    @property
    def ids_set(self) -> int:
        # the second set follows the Lamport landing rows
        lcomb_end = self.lcomb + self.geo.num_ranks * self.lrows * ROW_BYTES
        return round_up(lcomb_end, 4096) - self.ids

    @property
    def w(self) -> int:
        return self.ids + self.geo.num_ranks * self.cap * SLOTS * 4

    @property
    def comb(self) -> int:
        return round_up(self.w + self.geo.num_ranks * self.cap * SLOTS * 4, 4096)

    @property
    def meta(self) -> int:
        return self.comb + self.geo.num_ranks * self.cap * ROW_BYTES

    @property
    def recv_m(self) -> int:
        # [2][num_ranks], RECV_M_SET bytes apart
        return self.meta + self._meta["recv_m"]

    @property
    def disp_cnt(self) -> int:
        return self.meta + self._meta["disp_cnt"]

    @property
    def comb_cnt(self) -> int:
        return self.meta + self._meta["comb_cnt"]

    @property
    def rout_flag(self) -> int:
        # [num_ranks]: epoch + 1 once the source rank's routing rows landed
        # (streaming dispatch; token rows follow per expert group)
        return self.meta + self._meta["rout_flag"]

    @property
    def chunk_flag(self) -> int:
        # [MAX_CHUNKS][num_ranks]: epoch + 1 once the source rank's combine
        # rows of a token chunk have landed
        return self.meta + self._meta["chunk_flag"]

    @property
    def grp_flag(self) -> int:
        # [MAX_GROUPS][num_ranks]: epoch + 1 once the source rank's token rows
        # whose lowest local expert here is in the group have landed
        return self.meta + self._meta["grp_flag"]

    @property
    def call_m(self) -> int:
        # [num_ranks] tokens per source of the running call, then its epoch
        # parity: this rank's DispatchSort's copies for its Combine (the
        # Lamport combine advances the epoch at its start); Combine's first
        # loads are slower from the private workspace
        return self.meta + self._meta["call_m"]

    @property
    def rhist(self) -> int:
        # [2][num_ranks][local_experts]: the source rank's pairs per local
        # expert here (sent by DispatchSort's counting warp)
        return self.meta + self._meta["rhist"]

    @property
    def lrows(self) -> int:
        return min(self.cap, LAMPORT_ROWS)

    @property
    def lcomb(self) -> int:
        # [expert_rank][lrows] Lamport combine landing rows, each 16 B armed
        # with -1 words until the expert rank's partial lands
        return round_up(self.meta + self._meta["nbytes"], 4096)

    @property
    def lx(self) -> int:
        # [2][LAMPORT_DISPATCH_ROWS] Lamport dispatch landing rows by epoch
        # parity, `lset` apart, row `src * slots + token`: NVFP4 x here, its
        # scales, routing ids and router weights in `lsf`, `lids` and `lw`
        return round_up(
            self.ids + self.ids_set + self.geo.num_ranks * self.cap * SLOTS * 4, 4096
        )

    @property
    def lsf(self) -> int:
        return self.lx + LAMPORT_DISPATCH_ROWS * X_BYTES

    @property
    def lids(self) -> int:
        return self.lsf + LAMPORT_DISPATCH_ROWS * SF_BYTES

    @property
    def lw(self) -> int:
        return self.lids + LAMPORT_DISPATCH_ROWS * SLOTS * 4

    @property
    def lset(self) -> int:
        return LAMPORT_DISPATCH_ROWS * (X_BYTES + SF_BYTES + 2 * SLOTS * 4)

    @property
    def nbytes(self) -> int:
        return self.lx + 2 * self.lset


@dataclass(frozen=True)
class LocalLayout:
    """Byte offsets inside one rank's private int32 workspace."""

    cap: int
    geo: EpGeometry

    @property
    def max_tiles(self) -> int:
        # even: FC1's tile pairs write a row-less tile past an odd last one
        return round_up(self.geo.max_num_tiles(self.geo.num_ranks * self.cap), 2)

    @property
    def max_perm(self) -> int:
        return self.max_tiles * TILE_M

    @cached_property
    def _off(self) -> dict[str, int]:
        cap = self.cap
        n, max_segs = self.geo.num_ranks, self.geo.max_segs
        offs, end = _pack(
            ("epoch", 8, LINE),
            # Combine CTA arrivals
            ("done", 4, LINE),
            ("ntiles", 4, LINE),
            # epoch + 1 once DispatchSort wrote the tile tables
            ("tables_ready", 8, LINE),
            # [2][sort_experts], indexed by epoch parity
            ("counts", 2 * self.geo.sort_experts * 4, LINE),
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
            # [num_ranks * cap] local expert count of each received token row
            ("rlocal", n * cap * 4, LINE),
            # Streaming dispatch (sender side): push cursor, push CTA arrivals
            ("push_ctl", 4, LINE),
            ("push_arrive", 4, LINE),
            # next FC1 tile when the push runs in FC1's first CTAs
            ("fc1_ctr", 4, LINE),
            # [cap] int64: lowest-local-expert group per remote destination, 8
            # bits each
            ("tkey", cap * 8, LINE),
            # [2][max_segs] rows per push segment and scatter cursors, indexed
            # by epoch parity
            ("seg_cnt", 2 * max_segs * 4, LINE),
            ("seg_cur", 2 * max_segs * 4, LINE),
            # [max_segs] pushed units per segment, LINE apart
            ("seg_done", max_segs * LINE, LINE),
            # (token << 9 | segment) per pushed row, segments padded to 4 rows
            ("push_list", ((n - 1) * cap + 4 * max_segs) * 4, LINE),
            # [cap] this rank's quantized rows (x then scales), DispatchPush
            # source
            ("stage", cap * (X_BYTES + SF_BYTES), LINE),
            # [NUM_EXPERTS] this rank's pairs per expert (DispatchSort's
            # counting warps; cleared by the warp that forwards them)
            ("send_hist", NUM_EXPERTS * 4, LINE),
            # DispatchSort CTAs whose pairs are in send_hist
            ("hist_arrive", 4, LINE),
            # [cap][TOPK] experts of this rank's tokens when DispatchSort
            # routes them, for Combine
            ("topk_ids", cap * TOPK * 4, LINE),
        )
        return {**offs, "nbytes": round_up(end, LINE)}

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
    def topk_ids(self) -> int:
        return self._off["topk_ids"]

    @property
    def nbytes(self) -> int:
        return self._off["nbytes"]
