# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which kernels a Qwen4 MoE megakernel call runs.

The variants switch at token counts per rank of the largest rank's batch
(the hint) that every EP rank agrees on. `SWITCH_POINTS` holds the defaults,
a `Tuning` the values of one workspace and `select_variants` turns a tuning
and a hint into the call's `Variants`. Pure Python: no CUDA needed.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from .layout import EP_SIZES, LAMPORT_DISPATCH_ROWS

OFF = 1 << 30

# Kernel variant switch points in tokens per rank, per EP size where they
# differ. A workspace's `overrides` replace them by name; a `*_MIN` of `OFF`
# or a `*_MAX`, `SMALL_*` or TINY_SORT of 0 turns its variant off.
SWITCH_POINTS: dict[str, int | dict[int, int]] = {
    # Up to 256 received tokens DispatchSort does not sort and TcGemm builds
    # its expert tables from the received routing; on DEP8 up to 512, which
    # pays only with the Lamport dispatch.
    "TINY_SORT": {2: 128, 4: 64, 8: 64},
    # Up to these sizes (and TINY_SORT, with the Lamport combine) the Lamport
    # dispatch: every token slot of TcGemm's own tables goes into the
    # receivers' landing rows without exchange signals; TcGemm polls them.
    "LAMPORT_DISPATCH_MAX": {2: 112, 4: 64, 8: 64},
    # DispatchSort / Combine on small_ctas CTAs up to these, then one per SM
    "SMALL_DISPATCH": {2: 2048, 4: 1920, 8: 1664},
    "SMALL_COMBINE": 112,
    # Combine claims rows from an atomic cursor instead of a fixed stride (the
    # chunked combine always does); DEP8: with the direct writes.
    "COMBINE_DYN_MIN": {2: 1280, 4: 1024, 8: 192},
    # Rows with a single local expert go from the FC2 epilogue straight to the
    # home rank's combine slot (skip acc and the Combine push). Without them
    # the flat combine up to LAMPORT_ROWS is Lamport, which wins below these
    # sizes; on DEP2 the direct writes never pay.
    "DIRECT_MIN": {2: OFF, 4: 513, 8: 192},
    # Combine reduces token chunks while later chunks are still being pushed.
    "CHUNKED_MIN": {2: 3584, 4: 3456, 8: 3072},
    # The streaming dispatch does not pay off with a single peer; below these
    # sizes the non-streaming path (tile pairs, exact FC1 prefetch) wins, also
    # with skewed routing.
    "STREAM_MIN": {2: OFF, 4: 6400, 8: 5120},
    # The GEMMs load their weights L2 evict-first so the weight stream does
    # not push FC1's output out of L2.
    "EVICT_FIRST_MAX": 6144,
    # DispatchSort (with PDL) launches FC1 right after its own grid dependency
    # wait instead of after the exchange; only above TcGemm, with the small
    # DispatchSort.
    "EARLY_TRIGGER_MAX": {2: 768, 4: 1920, 8: 768},
    # Without the streaming dispatch, FC1 runs on (2, 1) clusters that take
    # tile pairs (2i, 2i + 1) and share the weight stages of same-expert pairs
    # by TMA multicast; DispatchSort lists the experts with an even tile count
    # first.
    "FC1_PAIR_MIN": {2: 385, 4: 1536, 8: 736},
    # One TcGemm launch (FC1 + FC2 with the weights as the UMMA M) replaces FC1
    # and FC2 up to this many tokens per rank: past about 20 rows per local
    # expert its jobs of up to 32 tokens start reading the weights twice, hot
    # experts much earlier. The bounds must hold with skewed routing (max /
    # mean expert load 19); uniform routing alone would allow DEP2 448 and
    # DEP4 192. TcGemm's tables are sized for this value at creation.
    "TC_MAX": {2: 432, 4: 176, 8: 104},
    # The flat combine reduces each token on two warps (column halves): one
    # round of loads instead of two; DEP8: the whole flat combine.
    "REDUCE_SPLIT_MAX": {2: 640, 4: 512, 8: 3071},
    "FEW_CTAS_MAX": 16,
    # One FC1 warp loads the A scales with 16 B loads instead of 4 B LDGSTS
    # per scale atom; it pays once the experts get about 140 rows each (7168
    # received tokens).
    "FC1_SFA_WARP_MIN": {n: 7168 // n for n in EP_SIZES},
}

# TcGemm's own tables are built for up to these many tokens per source.
TC_OWN_HINTS = (8, 16, 32, 64, 128)


def _own_rows(hint: int) -> int:
    """Rows per source of TcGemm's own tables for `hint` tokens per rank."""
    return next(b for b in TC_OWN_HINTS if hint <= b)


_NO_TINY_SORT = (
    "qwen4_mega_moe: up to TINY_SORT tokens per rank DispatchSort does not "
    "sort and TcGemm builds its own expert tables, so TINY_SORT must not "
    f"exceed TC_MAX nor the {TC_OWN_HINTS[-1]} tokens TcGemm's own tables are "
    "built for; a one-CTA sort for these sizes is not implemented. Override "
    "TINY_SORT with 0 to sort them with all DispatchSort CTAs instead."
)


@dataclass(frozen=True)
class Tuning:
    """What picks a call's kernels: the switch points of `SWITCH_POINTS`
    (token counts per rank, by lower-case name), the Lamport combine's bound
    (at most its landing rows per source) and the CTA counts and chunking of
    DispatchSort and Combine. Tests and benchmarks assign a
    `dataclasses.replace` of a workspace's `tuning`."""

    tiny_sort: int
    lamport_dispatch_max: int
    small_dispatch: int
    small_combine: int
    combine_dyn_min: int
    direct_min: int
    chunked_min: int
    stream_min: int
    evict_first_max: int
    early_trigger_max: int
    fc1_pair_min: int
    tc_max: int
    reduce_split_max: int
    few_ctas_max: int
    fc1_sfa_warp_min: int
    lamport_max: int
    # CTAs of the small DispatchSort and Combine; up to few_ctas_max they run
    # on few_ctas CTAs: fewer arrivals to count, more SMs free for TcGemm.
    small_ctas: int = 48
    few_ctas: int = 8
    # token chunks and reduce warps per CTA of the chunked combine
    num_chunks: int = 8
    reduce_warps: int = 3

    def __post_init__(self):
        if self.tiny_sort > min(self.tc_max, TC_OWN_HINTS[-1]):
            raise ValueError(_NO_TINY_SORT)


def default_tuning(
    num_ranks: int, overrides: Mapping[str, int], lamport_max: int
) -> Tuning:
    """`SWITCH_POINTS` of the EP size with `overrides` (by upper-case name)
    applied."""
    unknown = overrides.keys() - SWITCH_POINTS.keys()
    if unknown:
        raise ValueError(
            f"qwen4_mega_moe: unknown switch points {sorted(unknown)}; "
            f"known: {sorted(SWITCH_POINTS)}"
        )
    points = {}
    for name, default in SWITCH_POINTS.items():
        if isinstance(default, dict):
            default = default[num_ranks]
        points[name.lower()] = int(overrides.get(name, default))
    tuning = Tuning(**points, lamport_max=lamport_max)
    check_landing_rows(tuning, num_ranks)
    return tuning


def check_landing_rows(tuning: Tuning, num_ranks: int) -> None:
    """Rejects a tuning whose Lamport dispatch sends `num_ranks` sources more
    token slots than it has landing rows."""
    top = min(tuning.lamport_dispatch_max, tuning.tiny_sort)
    if top > 0 and num_ranks * _own_rows(top) > LAMPORT_DISPATCH_ROWS:
        raise ValueError(
            f"qwen4_mega_moe: the Lamport dispatch up to {top} tokens per "
            f"rank needs {num_ranks} x {_own_rows(top)} landing rows, "
            f"more than the {LAMPORT_DISPATCH_ROWS} of the workspace; lower "
            "LAMPORT_DISPATCH_MAX."
        )


@dataclass(frozen=True)
class Variants:
    """The kernels of one call; `select_variants` derives them."""

    # DispatchSort does not sort and TcGemm builds its expert tables from the
    # received routing, for up to tc_own_hint tokens per source
    own_tables: bool
    tc_own_hint: int
    # DispatchSort / Combine on small_ctas (few_ctas) CTAs, not one per SM
    small_dispatch: bool
    small_combine: bool
    few_ctas: bool
    stream: bool
    # one TcGemm launch instead of FC1 and FC2
    tc: bool
    # FC2 copies rows with one local expert straight to the home rank
    direct: bool
    # FC1 tile pairs (and DispatchSort's even-first tile order)
    pair: bool
    # DispatchSort launches FC1 before the exchange
    early_trigger: bool
    evict_first: bool
    sfa_warp: bool
    chunked: bool
    # Combine claims rows from an atomic cursor
    dyn: bool
    reduce_split: bool
    lamport: bool
    # > 0: the Lamport dispatch of this many token slots per source (TcGemm's
    # own-table rows); the Lamport combine re-arms its landing rows
    lamport_rows: int


def select_variants(tuning: Tuning, hint: int) -> Variants:
    """The kernels of a call whose largest rank has `hint` tokens."""
    t = tuning
    own = hint <= t.tiny_sort
    small_dispatch = own or hint <= t.small_dispatch
    stream = not small_dispatch and hint >= t.stream_min
    # TcGemm does not push the streaming dispatch's rows; own tables imply tc
    # (tiny_sort <= tc_max).
    tc = not stream and hint <= t.tc_max
    small_combine = hint <= t.small_combine
    chunked = not small_combine and hint >= t.chunked_min
    dyn = chunked or hint >= t.combine_dyn_min
    direct = not tc and hint >= t.direct_min
    lamport = not (dyn or direct) and hint <= t.lamport_max
    own_hint = _own_rows(hint) if own else 0
    return Variants(
        own_tables=own,
        tc_own_hint=own_hint,
        small_dispatch=small_dispatch,
        small_combine=small_combine,
        few_ctas=hint <= t.few_ctas_max and (small_dispatch or small_combine),
        stream=stream,
        tc=tc,
        direct=direct,
        pair=not stream and not tc and hint >= t.fc1_pair_min,
        # The early trigger pays only for FC1: launched before the exchange,
        # its guessed prefetch overlaps it (waiting for the tile tables would
        # not). TcGemm has no guessed prefetch.
        early_trigger=not tc and small_dispatch and hint <= t.early_trigger_max,
        evict_first=hint <= t.evict_first_max,
        sfa_warp=not tc and hint >= t.fc1_sfa_warp_min,
        chunked=chunked,
        dyn=dyn,
        reduce_split=not chunked and hint <= t.reduce_split_max,
        lamport=lamport,
        lamport_rows=(
            own_hint if lamport and 0 < hint <= t.lamport_dispatch_max else 0
        ),
    )
