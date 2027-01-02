# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Op-level tests of the GLM-5.3-Flash MonoKernel on CDNA4 and gfx942, one process
a TP rank.

Every stage of a launch is compared, on the kernel's own input to that stage,
with the fp64 math of `reference.py` (no vLLM op, no activation quantization),
and vLLM's op for the stage runs on the same input beside it. A stage passes
when the MonoKernel's relative L2 error to fp64 is below the bound's `ref` and,
where vLLM has the stage, at most `vllm` times vLLM's own error. Each test
prints its table of errors (run with `-s`). Bounds and widths are below."""

import pytest
import torch

from tests.utils import multi_process_parallel

from . import _dsa, _ffn, _index_query, _kda, _moe, _request_rows
from ._ffn import _on_cdna4, _on_gfx942
from .reference import Bound

GFX942 = _on_gfx942()
pytestmark = pytest.mark.skipif(
    not (_on_cdna4() or GFX942), reason="the Flash MonoKernel targets CDNA4 and gfx942"
)


# Step widths M (tokens a launch). The FFN's down stage runs out of LDS at 16 TP2
# rows (at 16 rows on gfx942's 64 KiB), the KDA layer at 8 rows on gfx942, and the
# sparse-attention TP2 layer serves at most 4 (`TP_MAX_WIDTH`).
M_FFN = (2, 4, 8) if GFX942 else (2, 4, 8, 16)
M_FFN_TP2 = (2, 4, 8)
M_LAYER = (2, 4, 8)
M_KDA = (2, 4) if GFX942 else M_LAYER
M_DSA_TP2 = (2, 4)
M_DSA = (2, 4) if GFX942 else M_LAYER
# gfx942's wide launch, an MTP verify step of 6 tokens a request: 1 to 4 requests
M_WIDE = (6, 12, 18, 24)
# a served step's sparse-attention launches and the pool limit they are built for
SERVED_DSA = (_request_rows.CHAIN.count("d"), _request_rows.SERVED_POOLS)


def _m_verify(tpr: int) -> tuple[int, ...]:
    """Widths of an MTP verify step: 1, 2 or 4 requests of `tpr` tokens, up to 8."""
    return tuple(r * tpr for r in (1, 2, 4) if r * tpr <= 8)


# Bounds, relative L2 to fp64 on the stage's own input. One bf16 rounding of a
# tensor is ~1.6e-3 of it, so a bf16 stage that rounds a few times sits at a few
# 1e-3: `ref` is 1e-2 unless noted. `vllm` is the most the
# MonoKernel's error may be over vLLM's on the same input.
FFN_HALF = {
    # fp32 on both sides: both sit at fp32 rounding (~1e-7), too low for a ratio
    "post mix": Bound(1e-5),
    "comb mix": Bound(1e-5),
    "FFN input": Bound(1e-2, 1.1),
    # experts take MXFP8 inputs (E4M3 a value, E8M0 a 32-block): ~3.5% a GEMM;
    # FP8 per 128 with an f32 scale on gfx942
    "MoE": Bound(1e-1),
    # the same MoE with the inputs rounded as the kernel does: what is left
    "MoE (MXFP8 inputs)": Bound(1e-2),
    "MoE (FP8 inputs)": Bound(1e-2),
}
FFN_TOL = {"residual": Bound(1e-2, 1.1), **FFN_HALF}
KDA_TOL = {
    "attention input": Bound(1e-2, 1.1),
    "projection": Bound(1e-2, 1.1),
    "gates": Bound(1e-2, 1.1),
    "KDA output": Bound(1e-2, 1.1),
    "conv state": Bound(1e-2, 1.1),
    "recurrent state": Bound(1e-2, 1.1),
    # an MTP verify step, against vLLM's spec-decode ops (no fp64 model of it)
    "KDA output vs vLLM": Bound(2e-2),
    "conv state vs vLLM": Bound(1e-2),
    "recurrent state vs vLLM": Bound(1e-3),
    # on gfx942, from each accepted count in turn: the worst of the step's slots
    "conv slot vs vLLM (worst)": Bound(1e-2),
    "rec slot vs vLLM (worst)": Bound(1e-3),
    **FFN_TOL,
}
KDA_STEPS = (64, 1024)
KDA_STEPS_TOL = {
    f"{s} state, {n} steps": Bound(1e-2, 1.1)
    for s in ("conv", "recurrent")
    for n in KDA_STEPS
}
DSA_TOL = {
    "attention input": Bound(1e-2, 1.1),
    "q_a | kv_a": Bound(1e-2),
    "index k": Bound(1e-2),
    # fp32 out of the GEMM, no bf16 rounding
    "index head weights": Bound(1e-4),
    "index gate": Bound(1e-2),
    "q_a norm": Bound(1e-2),
    # an e4m3 cache row is ~3% off its value (3 mantissa bits)
    "KV cache row (worst)": Bound(6e-2),
    "kpool tail vs vLLM": Bound(1e-2),
    "index cache vs vLLM": Bound(2e-2),
    "new pool vs vLLM (worst)": Bound(3e-2),
    "q_b": Bound(1e-2),
    "index q vs vLLM": Bound(3e-2),
    "index weights vs vLLM": Bound(1e-2),
    "q_lat (W_UK)": Bound(1e-2),
    # fp32 dot products of exact FP8 values
    "pool scores (worst row)": Bound(1e-4),
    "index top-512 miss": Bound(1e-1),
    "attention (worst row)": Bound(2e-2),
    **FFN_TOL,
}
# vLLM's experts take MXFP4 inputs on CDNA4; on gfx942 both quantize FP8 per 128
MOE_TOL = {**FFN_TOL, "MoE": Bound(1e-1, 1.1 if GFX942 else 1.25)}


def _ready(tp: int, tpr: int = 1) -> None:
    # of the verify steps gfx942 builds those of 6 tokens a request, at TP4
    if GFX942 and (tp == 2 or (tpr > 1 and (tp, tpr) != (4, 6))):
        pytest.skip("not built for gfx942")
    if torch.accelerator.device_count() < tp:
        pytest.skip(f"needs {tp} GPUs")
    pytest.importorskip("flydsl")


@pytest.mark.parametrize(
    "tp, separate, widths",
    [
        (2, True, M_FFN_TP2),
        (4, False, M_FFN),
        (4, True, M_FFN),
        (8, False, M_FFN),
    ],
)
def test_ffn_layer_vs_fp64(
    monkeypatch: pytest.MonkeyPatch, tp: int, separate: bool, widths: tuple
):
    """The FFN half (mHC post and pre, RMSNorm, router, top-8, MXFP4 or block-FP8
    experts with the shared one fused or `separate`, MoE TP reduce) against fp64
    and vLLM's mHC ops (`FFN_TOL`); routing is exactly fp64's top 8. Then a NaN
    padding row stays in its row and 300 graph replays are bit-exact."""
    _ready(tp)
    check = _ffn._worker(_ffn._check, separate, widths, FFN_TOL)
    multi_process_parallel(monkeypatch, tp, 1, check)


wide = pytest.mark.skipif(not GFX942, reason="gfx942's wide launch")


@wide
@pytest.mark.parametrize("separate", [False, True])
def test_ffn_layer_of_a_verify_step_vs_fp64(
    monkeypatch: pytest.MonkeyPatch, separate: bool
):
    """`test_ffn_layer_vs_fp64` in MTP verify steps of 6 tokens a request, 1 to 4
    requests (the expert-major MoE of the wide launch)."""
    _ready(4, 6)
    check = _ffn._worker(_ffn._check, separate, M_WIDE, FFN_TOL, 6)
    multi_process_parallel(monkeypatch, 4, 1, check)


@wide
@pytest.mark.parametrize("kda", [False, True], ids=["ffn", "kda"])
def test_rows_on_shared_experts_do_not_depend_on_their_number(
    monkeypatch: pytest.MonkeyPatch, kda: bool
):
    """Rows of an 18-row verify step that are copies of one row, ten, eleven and
    all eighteen of them: each gives the bytes of its row in a 6-row launch. The
    wide MoE reads an expert once for at most ten of the rows that pick it, so ten
    rows are its edge and the eleventh is the first row of a second read. `kda`:
    the FFN half of the KDA launch."""
    _ready(4, 6)
    check = _ffn._worker(_request_rows._check_shared, kda)
    multi_process_parallel(monkeypatch, 4, 1, check)


@wide
@pytest.mark.parametrize("width", [18, pytest.param(24, marks=pytest.mark.optional)])
@pytest.mark.parametrize("kind", ["ffn", "kda", "dsa"])
def test_verify_step_whose_rows_share_no_expert(
    monkeypatch: pytest.MonkeyPatch, kind: str, width: int
):
    """A verify step of 18 or 24 rows whose rows pick experts of their own, in the
    FFN-only, the KDA and the sparse-attention launch: the wide MoE's up/gate stage
    then has more tasks than its workgroups take in one pass over the rows. Its
    FFN half against fp64 (`FFN_HALF`), and each request against its 6-row launch,
    byte for byte."""
    _ready(4, 6)
    check = _ffn._worker(_request_rows._check_apart, kind, width, FFN_HALF)
    multi_process_parallel(monkeypatch, 4, 1, check)


@pytest.mark.parametrize("early_out", [False, True])
def test_stalled_rank_reports_expiry(monkeypatch: pytest.MonkeyPatch, early_out: bool):
    """A rank stalled in an FFN launch: the others' waits expire and say so. The
    step before, the same launch not stalled, sets no error word."""
    _ready(4)
    multi_process_parallel(
        monkeypatch, 4, 1, _ffn._worker(_ffn._check_fault, early_out)
    )


@wide
@pytest.mark.parametrize("early_out", [False, True])
@pytest.mark.parametrize("width", [12, 18])
def test_stalled_rank_in_a_verify_step_reports_expiry(
    monkeypatch: pytest.MonkeyPatch, width: int, early_out: bool
):
    """`test_stalled_rank_reports_expiry` in a verify step of two and of three
    requests of 6 tokens (one row group and two): the wide launch's up/gate, mid
    quant and down stages wait on what the stalled step left."""
    _ready(4, 6)
    check = _ffn._worker(_ffn._check_fault, early_out, width, 6)
    multi_process_parallel(monkeypatch, 4, 1, check)


@wide
@pytest.mark.parametrize("early_out", [False, True])
@pytest.mark.parametrize("width", [6, 12, 18])
def test_stalled_rank_in_a_kda_verify_step_reports_expiry(
    monkeypatch: pytest.MonkeyPatch, width: int, early_out: bool
):
    """`test_stalled_rank_reports_expiry` in the KDA launch of a verify step of 6
    tokens a request. Its first wait on a peer is the seam's, for the stalled
    rank's o_proj part; the attention's own stages wait within a rank."""
    _ready(4, 6)
    check = _ffn._worker(_ffn._check_fault, early_out, width, 6, True)
    multi_process_parallel(monkeypatch, 4, 1, check)


def test_late_rank_is_waited_for(monkeypatch: pytest.MonkeyPatch):
    """A rank 10 s late: the others wait it out and nothing expires."""
    _ready(4)
    multi_process_parallel(monkeypatch, 4, 1, _ffn._worker(_ffn._check_slow_rank))


def test_stalled_rank_in_sparse_attention_reports_expiry(
    monkeypatch: pytest.MonkeyPatch,
):
    """A rank stalled in a sparse-attention launch: waits expire, no fault; the
    step before, not stalled, no wait expires."""
    _ready(4)
    multi_process_parallel(monkeypatch, 4, 1, _ffn._worker(_dsa._check_fault))


@wide
@pytest.mark.parametrize(
    "width, served",
    [
        pytest.param(6, None, id="6"),
        pytest.param(12, None, id="12"),
        pytest.param(18, None, id="18"),
        pytest.param(18, SERVED_DSA, id="18-served"),
    ],
)
def test_stalled_rank_in_a_sparse_verify_step_reports_expiry(
    monkeypatch: pytest.MonkeyPatch, width: int, served: tuple[int, int] | None
):
    """`test_stalled_rank_in_sparse_attention_reports_expiry` in the wide launch of
    a verify step of 6 tokens a request (above 6 rows the last request pads).
    `18-served`: three whole requests of long contexts in a served step's launches
    (`SERVED_DSA`): four scoring rounds to wait in, the stall in the first launch."""
    _ready(4, 6)
    check = _ffn._worker(_dsa._check_fault, 6, width, served)
    multi_process_parallel(monkeypatch, 4, 1, check)


@pytest.mark.parametrize("tpr", [1, 6] if GFX942 else [1])
@pytest.mark.parametrize("live", [0.0, 0.02, 0.5])
def test_sparse_attention_selects_through_tied_scores(
    monkeypatch: pytest.MonkeyPatch, live: float, tpr: int
):
    """Top-512 selection when thousands of pools tie at the threshold; `tpr` 6:
    gfx942's verify step, which has a pool select of its own."""
    _ready(4)
    check = _ffn._worker(_dsa._check_ties, live, tpr)
    multi_process_parallel(monkeypatch, 4, 1, check)


@pytest.mark.skipif(not GFX942, reason="gfx942's verify step has its own pool select")
def test_verify_step_selects_pools_of_one_score_bin(monkeypatch: pytest.MonkeyPatch):
    """Top-512 selection of a verify step whose rows' pools score within a 128th
    of each other: the select's second histogram, built where its first was."""
    _ready(4)
    check = _ffn._worker(_dsa._check_ties, 1.0, 6, 2.0**-7)
    multi_process_parallel(monkeypatch, 4, 1, check)


@pytest.mark.parametrize(
    "tp, dim_first, saturate, tpr",
    [
        (2, False, False, 1),
        (4, False, False, 1),
        (4, True, False, 1),
        (8, False, False, 1),
        (4, False, True, 1),
        (4, False, False, 2),
        (4, True, False, 4),
        (8, False, False, 6),
    ]
    # gfx942's verify steps (`M_WIDE`), with either conv state layout
    + ([(4, False, False, 6), (4, True, False, 6)] if GFX942 else []),
)
def test_kda_layer_vs_fp64(
    monkeypatch: pytest.MonkeyPatch,
    tp: int,
    dim_first: bool,
    saturate: bool,
    tpr: int,
):
    """The whole KDA layer (attention-side mHC, in-projection, gates, short conv,
    gated delta rule, gated RMSNorm, both state updates, o_proj TP reduce) and
    the FFN half against fp64 and vLLM's ops (`KDA_TOL`), the conv state
    `dim_first` or width-first, `saturate`: gates far past the sigmoid's range.
    `tpr` > 1: an MTP verify step, `tpr` tokens a request, its short conv, delta
    rule, gated RMSNorm and states against vLLM's spec-decode ops, then on
    gfx942 every state slot it writes from each accepted count 1..`tpr`."""
    _ready(tp, tpr)
    widths = M_KDA if tpr == 1 else M_WIDE if GFX942 else _m_verify(tpr)
    check = _ffn._worker(_kda._check, dim_first, saturate, tpr, widths, KDA_TOL)
    multi_process_parallel(monkeypatch, tp, 1, check)


@wide
@pytest.mark.parametrize(
    "dim_first, accs",
    [
        pytest.param(False, (1, 6), id="width-first-1-6"),
        pytest.param(False, (6, 1), id="width-first-6-1"),
        pytest.param(True, (1, 6), id="dim-first-1-6"),
        pytest.param(True, (6, 1), id="dim-first-6-1"),
    ],
)
def test_kda_verify_step_of_two_live_requests(
    monkeypatch: pytest.MonkeyPatch, dim_first: bool, accs: tuple[int, int]
):
    """A 12-row verify step whose two requests are both live (`test_kda_layer_vs_fp64`
    pads the last request of a step) and start from 1 and from 6 accepted tokens, in
    either order: the KDA layer against vLLM's spec-decode ops and fp64."""
    _ready(4, 6)
    check = _ffn._worker(_kda._check, dim_first, False, 6, (12,), KDA_TOL, accs)
    multi_process_parallel(monkeypatch, 4, 1, check)


@wide
def test_kda_served_verify_step_vs_fp64(monkeypatch: pytest.MonkeyPatch):
    """`test_kda_layer_vs_fp64` at 18 rows, three live requests, on the launch a
    served step runs: built with early-out polls for the step's KDA launches
    (`_request_rows.CHAIN`), the conv state width-first; the step's next launch,
    in the other peer slot, gives the first one's bytes."""
    _ready(4, 6)
    args = (False, False, 6, (18,), KDA_TOL, (1, 6, 3), _request_rows.CHAIN.count("k"))
    multi_process_parallel(monkeypatch, 4, 1, _ffn._worker(_kda._check, *args))


def test_kda_state_over_many_steps(monkeypatch: pytest.MonkeyPatch):
    """One request's KDA state error after 64 and 1024 steps, against vLLM's."""
    _ready(4)
    check = _ffn._worker(_kda._check_steps, KDA_STEPS, KDA_STEPS_TOL)
    multi_process_parallel(monkeypatch, 4, 1, check)


# gfx942 serves bf16 projections and a bf16 KV cache, and verify steps of one
# request of 6 tokens
DSA_CASES = (
    [(4, "bf16", 1, False), (8, "bf16", 1, False), (4, "bf16", 6, False)]
    if GFX942
    else [
        (2, "mixed", 1, False),
        (4, "fp8", 1, False),
        (4, "bf16", 1, False),
        (8, "mixed", 1, False),
        (4, "mixed", 1, True),
        (8, "mixed", 1, True),
        (4, "fp8", 2, False),
        (4, "mixed", 4, False),
        (8, "mixed", 6, False),
        (8, "mixed", 6, True),
    ]
)


@pytest.mark.parametrize("tp, fmt, tpr, kv_fp8", DSA_CASES)
def test_dsa_layer_vs_fp64(
    monkeypatch: pytest.MonkeyPatch, tp: int, fmt: str, tpr: int, kv_fp8: bool
):
    """The whole sparse-attention layer (projections, norms, MLA and kpool index
    caches, index query, pool scores, top-512 selection, sparse attention, o_proj
    TP reduce) and the FFN half against fp64 (`DSA_TOL`; kpool and the FWHT index
    query against vLLM's kernels), weights `fmt`, `kv_fp8`: an e4m3 MLA cache as
    `--kv-cache-dtype fp8_e4m3` gives. The selection is checked exactly. `tpr` >
    1: an MTP verify step, `tpr` tokens a request."""
    _ready(tp)
    widths = M_DSA_TP2 if tp == 2 else M_DSA
    if tpr > 1:
        widths = M_WIDE if GFX942 else _m_verify(tpr)
    check = _ffn._worker(_dsa._check, _dsa.FORMATS[fmt], tpr, kv_fp8, widths, DSA_TOL)
    multi_process_parallel(monkeypatch, tp, 1, check)


# gfx942's verify step scores a workgroup's tile of every row at once, 65,536 pools
# a round: at 300k tokens a second round; `fits`: a 128k step in a launch built for
# 300k, one round
LONG_VERIFY = [
    pytest.param(6, _dsa.LONGEST_LENS, 0, id="verify"),
    pytest.param(6, _dsa.LONG_LENS[1:2], _dsa.LONGEST_LENS[0], id="verify-fits"),
]


@pytest.mark.parametrize(
    "tpr, lens, max_len",
    [pytest.param(1, _dsa.LONG_LENS, 0, id="decode")] + (LONG_VERIFY if GFX942 else []),
)
def test_dsa_layer_long_rows(
    monkeypatch: pytest.MonkeyPatch, tpr: int, lens: tuple, max_len: int
):
    """As above at histories of 128k tokens (no tail, a 1-token tail) and 200k; on
    gfx942 also verify steps (`LONG_VERIFY`)."""
    _ready(4)
    fmt = _dsa.FORMATS["bf16" if GFX942 else "mixed"]
    widths = M_DSA if tpr == 1 else M_WIDE
    check = _ffn._worker(_dsa._check, fmt, tpr, False, widths, DSA_TOL, lens, max_len)
    multi_process_parallel(monkeypatch, 4, 1, check)


@pytest.mark.skipif(not GFX942, reason="gfx942's verify step")
def test_dsa_served_verify_step_vs_fp64(monkeypatch: pytest.MonkeyPatch):
    """As above on the launch a served step of three requests runs: whole requests
    of long contexts, the launch built with early-out polls for a served step's
    launches and pool limit (`SERVED_DSA`) and issued that many times a step, every
    time with the same outputs."""
    _ready(4, 6)
    lens = (*_dsa.LONGEST_LENS, *_dsa.LONG_LENS)
    args = (_dsa.FORMATS["bf16"], 6, False, (18,), DSA_TOL, lens, 0, False, SERVED_DSA)
    multi_process_parallel(monkeypatch, 4, 1, _ffn._worker(_dsa._check, *args))


@pytest.mark.skipif(not GFX942, reason="gfx942's index query is E4M3FNUZ")
def test_index_query_bytes_are_vllms(monkeypatch: pytest.MonkeyPatch):
    """A plain decode step on a query weight that makes the query before the
    rotation exact: every byte of the launch's FP8 index query is the byte vLLM's
    `fwht128_quant_fp8` writes for the same vector, none of them 0x80 (NaN as
    E4M3FNUZ), and every head weight carries vLLM's scale. The step must hold
    components that round to -0 and bytes of the smallest FP8 step."""
    _ready(4)
    check = _ffn._worker(_index_query._check, 4, 1)
    multi_process_parallel(monkeypatch, 4, 1, check)


@pytest.mark.skipif(not GFX942, reason="gfx942's verify step")
@pytest.mark.parametrize(
    "width, served",
    [
        pytest.param(6, None, id="6"),
        pytest.param(12, None, id="12"),
        pytest.param(18, None, id="18"),
        pytest.param(18, SERVED_DSA, id="18-served"),
        pytest.param(24, None, id="24", marks=pytest.mark.optional),
    ],
)
def test_index_query_bytes_of_a_verify_step_are_vllms(
    monkeypatch: pytest.MonkeyPatch, width: int, served: tuple[int, int] | None
):
    """As above in MTP verify steps of one to four requests. `18-served`: the
    launch built for a served step's launches and pool limit (`SERVED_DSA`) and
    issued that many times."""
    _ready(4, 6)
    check = _ffn._worker(_index_query._check, width, 6, served)
    multi_process_parallel(monkeypatch, 4, 1, check)


@pytest.mark.skipif(not GFX942, reason="gfx942's verify step")
def test_dsa_verify_step_bounds_its_tail_slots(monkeypatch: pytest.MonkeyPatch):
    """gfx942's verify step of the sparse-attention layer whose kpool tail slots lie
    past the tail cache stashes nothing, in the cache or after it (vLLM's bound)."""
    _ready(4)
    check = _ffn._worker(_dsa._check_stray_tail, _dsa.FORMATS["bf16"], 6)
    multi_process_parallel(monkeypatch, 4, 1, check)


@pytest.mark.skipif(not GFX942, reason="gfx942's verify step")
@pytest.mark.parametrize(
    "lens",
    [_dsa.LENS[1::-1], _dsa.LENS[:2], _dsa.LENS[:3:2]],
    ids=["short-first", "long-first", "across"],
)
def test_dsa_verify_step_of_a_short_and_a_long_request(
    monkeypatch: pytest.MonkeyPatch, lens: tuple
):
    """gfx942's verify step as two requests are served: 12 rows, no padding request,
    one request below the 2,048 tokens a row attends to in full and one above, in
    both orders; `across`: the second request's rows end on both sides of them,
    four below and two at 512 pools and a tail. A workgroup's split tasks are of
    rows without and with a selection."""
    _ready(4)
    fmt = _dsa.FORMATS["bf16"]
    check = _ffn._worker(_dsa._check, fmt, 6, False, (12,), DSA_TOL, lens, 0, False)
    multi_process_parallel(monkeypatch, 4, 1, check)


@pytest.mark.skipif(not GFX942, reason="gfx942's verify step")
@pytest.mark.parametrize("writer", _dsa.HELD)
def test_dsa_verify_step_with_a_late_wave_in_an_index_query_task(
    monkeypatch: pytest.MonkeyPatch, writer: str
):
    """A wave that falls behind its workgroup in an index-query task still reads
    the rows the other waves read: the workgroup's next task (a row's pool select,
    or a pool-scoring tile of a long second request) waits for it. `18-select`: a
    step of three requests, where the task stages its rows in two groups and the
    second group waits for it too."""
    _ready(4)
    check = _ffn._worker(_dsa._check_held_wave, writer)
    multi_process_parallel(monkeypatch, 4, 1, check)


@wide
@pytest.mark.parametrize(
    "width", [12, 18, pytest.param(24, marks=pytest.mark.optional)]
)
@pytest.mark.parametrize(
    "kind",
    [
        "ffn",
        "kda",
        "dsa",
        "dsa-select",
        "dsa-long",
        pytest.param("dsa-orders", marks=pytest.mark.optional),
        pytest.param("dsa-second", marks=pytest.mark.optional),
    ],
)
def test_request_rows_do_not_depend_on_the_step(
    monkeypatch: pytest.MonkeyPatch, kind: str, width: int
):
    """A request of a verify step alone in the 6-row launch and in a `width`-row
    step, byte for byte: among other requests at every position, and (FFN half,
    KDA layer) with every request of the step a copy of it; the sparse-attention
    layer rotates the step's requests through the positions, again (`dsa-select`)
    with pool scores that take its select past its first path, and (`dsa-long`)
    with the histories of tens of thousands of tokens served requests have;
    `dsa-orders` takes every ordered choice of the step's requests among four,
    two that select nothing and one each of one and of two scoring rounds;
    `dsa-second` takes histories whose second scoring round reaches the tiles a
    one-request launch's select workgroups exchange. A replaced row must not
    match."""
    _ready(4, 6)
    check = _ffn._worker(_request_rows.CHECKS[kind], width)
    multi_process_parallel(monkeypatch, 4, 1, check)


@wide
def test_verify_steps_follow_each_other_whatever_their_widths(
    monkeypatch: pytest.MonkeyPatch,
):
    """Whole verify steps of one, two and three requests in turn, in every
    succession of the three widths, on the runtimes, sparse caches and KDA states
    a service keeps alive together: every launch of every step gives a request
    the bytes of the same step issued one request at a time, and the caches and
    states end the same."""
    _ready(4, 6)
    check = _ffn._worker(_request_rows._check_succession)
    multi_process_parallel(monkeypatch, 4, 1, check)


def test_a_served_steps_launches_are_the_checkpoints_layers():
    """The launches of a served step as these tests issue them
    (`_request_rows.CHAIN`) are the checkpoint's kernel layers in their order."""
    from transformers import Glm5NextTextConfig

    from vllm.models.glm5next.amd.specialized_decode.runtime import spec
    from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

    config = get_hf_file_to_dict("config.json", _moe.MODEL)
    assert config is not None, f"no config.json for {_moe.MODEL}"
    hf = Glm5NextTextConfig.from_dict(config["text_config"])
    chain = "".join(
        "k" if hf.layer_types[i] == "linear_attention" else "d"
        for i in spec.kernel_layers(hf)
    )
    assert chain == _request_rows.CHAIN


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_ffn_vs_fp64_and_glm5next_moe(monkeypatch: pytest.MonkeyPatch, tp: int):
    """The FFN half against fp64 and vLLM's own `Glm5NextMoE` built from the model
    config through `process_weights_after_loading`, AITER MoE with the shared
    expert fused, on random weights (`MOE_TOL`)."""
    _ready(tp)
    multi_process_parallel(monkeypatch, tp, 1, _moe._worker(M_LAYER, MOE_TOL))


@pytest.mark.parametrize("tp", [4])
def test_ffn_vs_glm5next_moe_real_weights(monkeypatch: pytest.MonkeyPatch, tp: int):
    """As above on one MoE layer of the cached checkpoint: the per-row MoE error
    at most `MOE_TOL` times vLLM's, median and p90."""
    from vllm.transformers_utils.repo_utils import hf_api

    _ready(tp)
    try:
        hf_api().snapshot_download(_moe.MODEL, local_files_only=True)
    except Exception:
        pytest.skip(f"{_moe.MODEL} is not cached")
    multi_process_parallel(monkeypatch, tp, 1, _moe._worker(M_LAYER, MOE_TOL, True))
