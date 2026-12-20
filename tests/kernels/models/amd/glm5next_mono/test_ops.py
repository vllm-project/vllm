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

from . import _dsa, _ffn, _kda, _moe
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
    **FFN_TOL,
}
KDA_STEPS = (64, 1024)
KDA_STEPS_TOL = {
    f"{s} state, {n} steps": Bound(1e-2, 1.1)
    for s in ("conv", "recurrent")
    for n in KDA_STEPS
}
KDA_ACC_TOL = {
    **{f"conv state, {a} accepted": Bound(1e-2, 1.1) for a in range(1, 5)},
    **{
        f"recurrent state, slot {j}, {a} accepted": Bound(1e-2, 1.1)
        for j in range(4)
        for a in range(1, 5)
    },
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


def _ready(tp: int) -> None:
    if GFX942 and tp == 2:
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


@pytest.mark.parametrize("early_out", [False, True])
def test_stalled_rank_reports_expiry(monkeypatch: pytest.MonkeyPatch, early_out: bool):
    """A rank stalled in an FFN launch: the others' waits expire and say so."""
    _ready(4)
    multi_process_parallel(
        monkeypatch, 4, 1, _ffn._worker(_ffn._check_fault, early_out)
    )


def test_late_rank_is_waited_for(monkeypatch: pytest.MonkeyPatch):
    """A rank 10 s late: the others wait it out and nothing expires."""
    _ready(4)
    multi_process_parallel(monkeypatch, 4, 1, _ffn._worker(_ffn._check_slow_rank))


def test_stalled_rank_in_sparse_attention_reports_expiry(
    monkeypatch: pytest.MonkeyPatch,
):
    """A rank stalled in a sparse-attention launch: waits expire, no fault."""
    _ready(4)
    multi_process_parallel(monkeypatch, 4, 1, _ffn._worker(_dsa._check_fault))


@pytest.mark.parametrize("live", [0.0, 0.02, 0.5])
def test_sparse_attention_selects_through_tied_scores(
    monkeypatch: pytest.MonkeyPatch, live: float
):
    """Top-512 selection when thousands of pools tie at the threshold."""
    _ready(4)
    multi_process_parallel(monkeypatch, 4, 1, _ffn._worker(_dsa._check_ties, live))


def _verify_widths(widths: tuple[int, ...], tpr: int) -> tuple[int, ...]:
    if tpr == 1:
        return widths
    out = tuple(r * tpr for r in (1, 2, 4) if r * tpr <= max(widths))
    if not out:
        pytest.skip(f"no step width holds {tpr} rows a request")
    return out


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
        (8, False, False, 2),
        (8, False, False, 6),
    ],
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
    `dim_first` or width-first, `saturate`: gates far past the sigmoid's range,
    `tpr` > 1: an MTP verify step, `tpr` rows a request."""
    _ready(tp)
    widths = _verify_widths(M_KDA, tpr)
    check = _ffn._worker(_kda._check, dim_first, saturate, widths, KDA_TOL, tpr)
    multi_process_parallel(monkeypatch, tp, 1, check)


def test_kda_state_over_many_steps(monkeypatch: pytest.MonkeyPatch):
    """One request's KDA state error after 64 and 1024 steps, against vLLM's."""
    _ready(4)
    check = _ffn._worker(_kda._check_steps, KDA_STEPS, KDA_STEPS_TOL)
    multi_process_parallel(monkeypatch, 4, 1, check)


@pytest.mark.parametrize("tpr, width", [(2, 4), (4, 4)] + ([] if GFX942 else [(4, 8)]))
def test_kda_verify_state_by_accepted_count(
    monkeypatch: pytest.MonkeyPatch, tpr: int, width: int
):
    """KDA verify-step state for each accepted count of the previous step."""
    _ready(4)
    check = _ffn._worker(_kda._check_accepted, tpr, width, KDA_ACC_TOL)
    multi_process_parallel(monkeypatch, 4, 1, check)


# gfx942 serves bf16 projections and a bf16 KV cache
DSA_CASES = (
    [
        (4, "bf16", False, 1),
        (8, "bf16", False, 1),
        (4, "bf16", False, 2),
        (4, "bf16", False, 4),
        (8, "bf16", False, 2),
    ]
    if GFX942
    else [
        (2, "mixed", False, 1),
        (4, "fp8", False, 1),
        (4, "bf16", False, 1),
        (8, "mixed", False, 1),
        (4, "mixed", True, 1),
        (8, "mixed", True, 1),
        (4, "fp8", False, 2),
        (4, "mixed", False, 4),
        (8, "mixed", False, 6),
        (8, "mixed", True, 6),
    ]
)


@pytest.mark.parametrize("tp, fmt, kv_fp8, tpr", DSA_CASES)
def test_dsa_layer_vs_fp64(
    monkeypatch: pytest.MonkeyPatch, tp: int, fmt: str, kv_fp8: bool, tpr: int
):
    """The whole sparse-attention layer (projections, norms, MLA and kpool index
    caches, index query, pool scores, top-512 selection, sparse attention, o_proj
    TP reduce) and the FFN half against fp64 (`DSA_TOL`; kpool and the FWHT index
    query against vLLM's kernels), weights `fmt`, `kv_fp8`: an e4m3 MLA cache as
    `--kv-cache-dtype fp8_e4m3` gives, `tpr` > 1: an MTP verify step. The
    selection is checked exactly."""
    _ready(tp)
    widths = _verify_widths(M_DSA_TP2 if tp == 2 else M_DSA, tpr)
    fmt_ = _dsa.FORMATS[fmt]
    check = _ffn._worker(_dsa._check, fmt_, kv_fp8, widths, DSA_TOL, _dsa.LENS, tpr)
    multi_process_parallel(monkeypatch, tp, 1, check)


def test_dsa_layer_long_rows(monkeypatch: pytest.MonkeyPatch):
    """As above at histories of 128k tokens (no tail, a 1-token tail) and 200k."""
    _ready(4)
    fmt = _dsa.FORMATS["bf16" if GFX942 else "mixed"]
    check = _ffn._worker(_dsa._check, fmt, False, M_DSA, DSA_TOL, _dsa.LONG_LENS)
    multi_process_parallel(monkeypatch, 4, 1, check)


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
