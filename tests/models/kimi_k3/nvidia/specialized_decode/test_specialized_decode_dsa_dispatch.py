# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 specialized decode, DSA / MLA family (CPU): the folded shape tables of
`cutedsl.dsa` / `cutedsl.mla` (formerly environment switches), the query overlap
topology choice, the FlashInfer sparse MLA kernel choice, and the generic DCP decode
top-k hook surface the K3.1 DcpExchange plugs into (`sparse_attn_indexer.
DCP_DECODE_TOPK_HOOKS`, `SparseMLACommonImpl.dcp_local_topk_counts`). No kernel
compiles."""

import re
from pathlib import Path

import pytest

pytest.importorskip("cutlass")

from vllm.models.kimi_k3.nvidia import dsa_kernels  # noqa: E402
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.policy import (  # noqa: E402,E501
    batch_table,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import (  # noqa: E402
    attn_fi,
    front,
    indexer_fp4,
    overlap,
    prepared,
    topk_exchange,
    wide,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.mla import (  # noqa: E402
    dcp,
    query,
)

CUTEDSL = Path(prepared.__file__).parents[1]
# Upstream's own opt-in switch (#69998, declared in vllm/envs.py, default off; see
# tests/models/kimi_k3/test_k31_no_env_switches.py ALLOWED) is not a K3.1 knob.
UPSTREAM = ("VLLM_KIMI_K3_LOW_LATENCY_DECODE",)
READ = re.compile(
    r"os\.environ|getenv\(|\benvs\.(?!(?:" + "|".join(UPSTREAM) + r")\b)[A-Z]"
)


@pytest.mark.parametrize(
    "root",
    [CUTEDSL / "dsa", CUTEDSL / "mla", Path(dsa_kernels.__file__).parent],
    ids=["dsa", "mla", "dsa_kernels"],
)
def test_no_env_reads(root):
    """The DSA / MLA decode kernels, their tables and the DSA CUDA extensions read
    no environment variable: the shipped knobs are folded into the tables below,
    and the extensions build under `$VLLM_CACHE_ROOT` (vllm.utils.jit_extension)."""
    for path in sorted(root.rglob("*")):
        if path.suffix in (".py", ".cu", ".cuh") and not path.name.startswith("._"):
            assert not READ.search(path.read_text(errors="replace")), path


def test_folded_tables():
    """The served values of the former switches: K31DSC_FRONT_EARLY,
    K31PL_SCORE_EARLY, K31PL_DV_SPREAD, K31DSC_CORE_SPREAD, K31_DSA_EARLY_FORK,
    K31_DSA_LOCAL_LATE, K31DSC_WIDE_SCORER, K31CH_QUERY_OVERLAP (dcp_rubin) and
    VLLM_KIMI_K3_DSA_LL64."""
    assert batch_table(front.FRONT_EARLY[10, 7]) == batch_table("8-24:3,32-48:1")
    assert batch_table(indexer_fp4.SCORE_EARLY[10, 7]) == {8: 3}
    assert set(front.FRONT_EARLY) == set(indexer_fp4.SCORE_EARLY) == {(10, 7)}
    assert dcp.DV_SPREAD == {8: 1}
    assert set(prepared.CORE_SPREAD) == {8, 16, 24, 32, 40, 48}
    assert prepared.EARLY_FORK_WITHOUT_MERGE is True
    assert set(prepared.LOCAL_LATE) == set(range(65, 161))
    assert set(batch_table(wide.WIDE_SCORER)) == set(range(65, 129))
    assert overlap.QUERY_OVERLAP["dcp_rubin"] == "1-48:front,49-320:fork"
    assert topk_exchange.LL64 is True


@pytest.mark.parametrize("cap", [(10, 0), (10, 3), (10, 7)])
def test_early_issue_rubin_only(monkeypatch, cap):
    """The served FRONT_EARLY / SCORE_EARLY rows apply on Rubin only; other devices
    keep the stock issue order at every row."""
    import torch

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: cap)
    rubin = cap == (10, 7)
    assert front.front_early(8, 0) == (3 if rubin else 0)
    assert front.front_early(40, 0) == (1 if rubin else 0)
    assert front.front_early(4, 0) == 0
    assert indexer_fp4.score_early(8, 0) == (3 if rubin else 0)
    assert indexer_fp4.score_early(16, 0) == 0


@pytest.mark.parametrize(
    "batch,kwargs,mode",
    [
        (8, dict(dcp=True, rubin=True), "front"),  # dcp_rubin up to 48 rows
        (48, dict(dcp=True, rubin=True), "front"),
        (49, dict(dcp=True, rubin=True), "fork"),
        (64, dict(dcp=True), "front"),  # GB300 DCP: front everywhere
        (8, dict(dcp=True, split=True), "fork"),  # the split query's own table
        (8, dict(dcp=True, split=True, rubin=True), "fork"),
        (8, dict(rubin=True), "late_front"),  # TP: Rubin has no own table
        (8, dict(wide=True), "fork"),  # TP1 (DEP): the split query
    ],
)
def test_overlap_topology(batch, kwargs, mode):
    assert overlap.overlap_for(batch, **kwargs) == mode


def test_late_fork_rubin_dcp_only():
    assert overlap.late_fork(8, rubin=True, dcp=True)
    assert not overlap.late_fork(8, rubin=False, dcp=True)
    assert not overlap.late_fork(8, rubin=True, dcp=False)
    assert not overlap.late_fork(65, rubin=True, dcp=True)


def test_fi_kernels(monkeypatch):
    """FlashInfer's kernels only: trtllm-gen alone where prims_ts cannot be planned
    (SM107), prims_ts alone on nvfp4_ds_mla; the parked specialized sparse decode
    (attn_sparse) is not offered."""
    import vllm.utils.flashinfer as flashinfer

    monkeypatch.setattr(flashinfer, "prims_ts_sparse_mla_format_error", lambda f: None)
    assert attn_fi.fi_kernels("fp8") == attn_fi.KERNELS
    monkeypatch.setattr(
        flashinfer, "prims_ts_sparse_mla_format_error", lambda f: "no prims_ts"
    )
    assert attn_fi.fi_kernels("fp8") == ("trtllm",)
    assert attn_fi.fi_kernels("nvfp4_ds_mla") == ("prims_ts",)


def test_kernel_for_tables():
    """A "rows:kernel" table (the SP decode's Rubin kernels) or the measured
    FlashInfer choice per topology."""
    assert attn_fi.kernel_for(70, True, "64-:km") == "km"
    assert attn_fi.kernel_for(10, True, "64-:km") == "trtllm"
    both = attn_fi.KERNELS
    assert attn_fi.kernel_for(10, True, both) == "prims_ts"
    assert attn_fi.kernel_for(25, True, both) == "trtllm"
    assert attn_fi.kernel_for(8, False, both, heads=128) == "trtllm"
    assert attn_fi.kernel_for(8, False, both, heads=96) == "prims_ts"


def test_mla_query_tiling_any_heads():
    """The tiled MLA query's crossover per local head count; head counts without an
    entry (the split query's TP1 heads) tile from 4 rows."""
    assert query.tiled_from(12) == 4
    assert query.tiled_from(6) == 6
    assert query.tiled_from(96) == 4


def test_dcp_decode_topk_hooks_default_empty():
    """No backend selected: the stock indexer op and sparse MLA layer see no DCP
    decode top-k hook."""
    from vllm.model_executor.layers import sparse_attn_indexer as op
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        SparseMLACommonImpl,
    )

    assert op.DCP_DECODE_TOPK_HOOKS == {}
    assert SparseMLACommonImpl.dcp_local_topk_counts is None


def test_register_dcp_decode_topk_hook(monkeypatch):
    from vllm.model_executor.layers import sparse_attn_indexer as op

    monkeypatch.setattr(op, "DCP_DECODE_TOPK_HOOKS", {})

    def active(rows):
        return rows <= 8

    def run(logits, decode, out):
        return True

    op.SparseAttnIndexer.register_dcp_decode_topk_hook("layers.3.indexer", active, run)
    assert op.DCP_DECODE_TOPK_HOOKS["layers.3.indexer"] == (active, run)


def test_dsa_core_variants():
    """The DSA sparse core's variant table: one table for q2-q8 (rows are tokens),
    none for q1 (FlashInfer's chain)."""
    from vllm.models.kimi_k3.nvidia.dsa_kernels.dsa_core import decode

    assert set(decode.VARIANT) == set(range(2, 9))
    table = batch_table(decode.VARIANT[8])
    assert decode.parse_variant(table[8]) == (2, 16, 3)
    assert decode.parse_variant(table[24]) == (1, 16, 4)
    assert decode.parse_variant(table[48]) == (1, 32, 4)
    assert max(table) == decode.ROWS
    with pytest.raises(ValueError):
        decode.parse_variant("3x16")


def test_dcp_exchange_keeps_merge_at_dcp16():
    from vllm.models.kimi_k3.nvidia.dsa_kernels.dcp_exchange import decode

    assert decode.MERGE_DCP == frozenset({16})
