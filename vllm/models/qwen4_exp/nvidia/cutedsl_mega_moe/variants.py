# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which kernels a Qwen4 MoE megakernel call runs.

The variants switch at token counts per rank of the largest rank's batch
(the hint) that every EP rank agrees on. `SWITCH_POINTS` holds the switch
points, a `Tuning` those of one EP size and `select_variants` turns a tuning
and a hint into the call's `Variants`. Pure Python: no CUDA needed.
"""

from dataclasses import dataclass

from .layout import EP_SIZES, LAMPORT_DISPATCH_ROWS

OFF = 1 << 30

# Kernel variant switch points in tokens per rank, per EP size where they
# differ. A `*_MIN` of `OFF` or a `*_MAX`, `SMALL_*` or TINY_SORT of 0 turns its
# variant off.
SWITCH_POINTS: dict[str, int | dict[int, int]] = {
    # DispatchSort does not sort and launches TcGemm at its start; TcGemm
    # builds its expert tables from the received routing.
    "TINY_SORT": {2: 128, 4: 64, 8: 64},
    # Lamport dispatch (with TINY_SORT and the Lamport combine): every token
    # slot of TcGemm's own tables goes into the receivers' armed landing rows
    # without exchange signals; TcGemm polls them.
    "LAMPORT_DISPATCH_MAX": {2: 112, 4: 64, 8: 64},
    # The Lamport dispatch that routes the tokens launches TcGemm after its
    # tokens instead of at its start, so the shared expert's down projection
    # gets SMs before TcGemm's persistent CTAs (else it runs next to Combine).
    "LATE_TRIGGER_MIN": {2: 49, 4: 57, 8: OFF},
    "LATE_TRIGGER_MAX": {2: 64, 4: 64, 8: 0},
    # DispatchSort / Combine on `small_ctas` CTAs up to these, then one per
    # SM: fewer CTA arrivals to count, more SMs left to the GEMMs. DEP2's
    # DispatchSort, which routes the tokens, is faster on all SMs above TC_MAX.
    "SMALL_DISPATCH": {2: 432, 4: 1920, 8: 1664},
    "SMALL_COMBINE": 112,
    # Combine claims rows from an atomic cursor instead of a fixed stride
    # (the chunked combine always does), so CTAs that push faster take more.
    "COMBINE_DYN_MIN": {2: 1280, 4: 1024, 8: 192},
    # FC2 writes rows with a single local expert straight into the home
    # rank's combine slot (no acc row, no Combine push); this rules out the
    # Lamport combine.
    "DIRECT_MIN": {2: OFF, 4: 513, 8: 192},
    # Combine reduces token chunks while later chunks are still being pushed.
    "CHUNKED_MIN": {2: 3584, 4: 3456, 8: 3072},
    # Streaming dispatch: FC1's first CTAs push the token rows while the tiles
    # of the expert groups that arrived run; it gives up FC1's tile pairs and
    # exact weight prefetch.
    "STREAM_MIN": {2: OFF, 4: 6400, 8: 5120},
    # The GEMMs load their weights L2 evict-first so the weight stream does
    # not push FC1's output out of L2 before FC2 reads it.
    "EVICT_FIRST_MAX": 6144,
    # DispatchSort (with PDL) launches FC1 right after its own grid dependency
    # wait instead of after the exchange, so FC1's guessed weight prefetch
    # overlaps the exchange (TcGemm has none); with the small DispatchSort.
    "EARLY_TRIGGER_MAX": {2: 768, 4: 1920, 8: 768},
    # FC1 on (2, 1) clusters that take tile pairs (2i, 2i + 1) and share the
    # weight stages of same-expert pairs by TMA multicast; DispatchSort lists
    # the experts with an even tile count first. Not when streaming.
    "FC1_PAIR_MIN": {2: 385, 4: 1536, 8: 736},
    # One TcGemm launch (FC1 + FC2 with the weights as the UMMA M) instead of
    # FC1 and FC2 while its jobs of up to 32 tokens of one expert read each
    # expert's weights about once, also with skewed routing. TcGemm's tables
    # are sized for this value at creation.
    "TC_MAX": {2: 432, 4: 176, 8: 104},
    # The flat combine reduces each token on two warps (column halves): one
    # round of loads instead of two.
    "REDUCE_SPLIT_MAX": {2: 640, 4: 512, 8: 3071},
    # The small DispatchSort / Combine on `few_ctas` CTAs up to this.
    "FEW_CTAS_MAX": 16,
    # One FC1 warp loads the A scales with 16 B loads instead of 4 B LDGSTS
    # per scale atom, for experts with many rows.
    "FC1_SFA_WARP_MIN": {n: 7168 // n for n in EP_SIZES},
    # FC2's clusters take contiguous M ranges for one N tile pair at a time
    # and keep an expert's B tile in smem over its consecutive M tiles.
    "FC2_B_RUNS_MIN": {2: 3584, 4: 3072, 8: OFF},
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
    "built for; a one-CTA sort for these sizes is not implemented. Set "
    "TINY_SORT to 0 in SWITCH_POINTS to sort them with all DispatchSort CTAs "
    "instead."
)


@dataclass(frozen=True)
class Tuning:
    """What picks a call's kernels: the switch points of `SWITCH_POINTS`
    (token counts per rank, by lower-case name), the Lamport combine's bound
    (at most its landing rows per source) and the CTA counts and chunking of
    DispatchSort and Combine."""

    tiny_sort: int
    lamport_dispatch_max: int
    late_trigger_min: int
    late_trigger_max: int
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
    fc2_b_runs_min: int
    lamport_max: int
    # CTAs of the small DispatchSort and Combine (few_ctas up to few_ctas_max)
    small_ctas: int = 48
    few_ctas: int = 8
    # token chunks and reduce warps per CTA of the chunked combine
    num_chunks: int = 8
    reduce_warps: int = 3

    def __post_init__(self):
        if self.tiny_sort > min(self.tc_max, TC_OWN_HINTS[-1]):
            raise ValueError(_NO_TINY_SORT)


def default_tuning(num_ranks: int, lamport_max: int) -> Tuning:
    """`SWITCH_POINTS` of the EP size."""
    points = {}
    for name, default in SWITCH_POINTS.items():
        if isinstance(default, dict):
            default = default[num_ranks]
        points[name.lower()] = default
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
    """The kernels of one call (the variants of `SWITCH_POINTS`; `tc`:
    TC_MAX, `dyn`: COMBINE_DYN_MIN, `pair`: FC1_PAIR_MIN, `own_tables`:
    TINY_SORT, `lamport`: the Lamport combine up to `lamport_max`);
    `select_variants` derives them."""

    own_tables: bool
    # rows per source of TcGemm's own tables
    tc_own_hint: int
    small_dispatch: bool
    small_combine: bool
    few_ctas: bool
    stream: bool
    tc: bool
    direct: bool
    pair: bool
    early_trigger: bool
    evict_first: bool
    sfa_warp: bool
    fc2_b_runs: bool
    chunked: bool
    dyn: bool
    reduce_split: bool
    lamport: bool
    # > 0: the Lamport dispatch of this many token slots per source (TcGemm's
    # own-table rows); the Lamport combine re-arms its landing rows
    lamport_rows: int
    # LATE_TRIGGER_*: a Lamport dispatch that routes launches TcGemm late
    late_trigger: bool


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
    lamport_rows = own_hint if lamport and 0 < hint <= t.lamport_dispatch_max else 0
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
        early_trigger=not tc and small_dispatch and hint <= t.early_trigger_max,
        evict_first=hint <= t.evict_first_max,
        sfa_warp=not tc and hint >= t.fc1_sfa_warp_min,
        fc2_b_runs=not tc and hint >= t.fc2_b_runs_min,
        chunked=chunked,
        dyn=dyn,
        reduce_split=not chunked and hint <= t.reduce_split_max,
        lamport=lamport,
        lamport_rows=lamport_rows,
        late_trigger=lamport_rows > 0
        and t.late_trigger_min <= hint <= t.late_trigger_max,
    )
