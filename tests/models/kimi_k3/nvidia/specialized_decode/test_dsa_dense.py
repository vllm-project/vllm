# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the wire choice on both halves and the row-stride invariant."""

from inspect import signature
from types import SimpleNamespace as NS


def check_dispatch(indexer, ex, patch):
    tensor = NS(shape=(1,), stride=lambda: (1,))
    device = NS(index=0)
    group = object()
    common = {"world": 8, "rank": 1, "local_topk": 384, "recv": NS(device=device)}
    base = NS(**common, rows=128, _group=group, dense=False)
    base._dense_view = base._wide_dense_view = None
    init = ex.TopkExchange
    base.dense_view = lambda: init.dense_view(base)
    base.wide_dense_view = lambda: init.wide_dense_view(base)

    def new_view(pg, dev, world, rank, rows, n, *, dense):
        assert pg is group and dev is device
        assert (world, rank, n, dense) == (8, 1, 384, True) and rows in (24, 54)
        return NS(**common, rows=rows, dense=True)

    sig = signature(ex.compile_merge)
    patch(ex, "TopkExchange", new_view)
    patch(ex, "compile_merge", lambda *a, **kw: sig.bind(*a, **kw).arguments)
    patch(ex, "LL64", True)
    patch(ex, "DIGITS_HALF", True)
    patch(ex, "index_planes", lambda: 1)
    patch(indexer, "compile_indexer", lambda *a, **kw: (None, kw))
    op = object.__new__(indexer.FusedIndexer)
    vars(op).update(
        c2_rows=(),
        compact_rows=(),
        parallel_rows=(),
        early_rope_rows=(),
        paired_wait_rows=(),
        quad_rows=(),
        score_rows=(),
        standalone_tp8=True,
        packed=True,
        f32=False,
        device=device,
        exchange=base,
        workspace=NS(world_size=8, rank=1, max_rows=128, topk=2048, local_topk=384),
        indexer=NS(topk_tokens=2048, dcp_world_size=8),
        topk=384,
        ctas=152,
        planes=1,
        page=1280,
        pitch=131072,
        fp4=False,
        keys=tensor,
        scales=tensor,
        logits=tensor,
        tops=tensor,
    )

    def check(b, q, ids, want):
        local, merge = indexer.FusedIndexer.compile_exchange(op, b * q, q, ids)
        assert local["dense_wire"] == merge.kernel["dense"] == want
        view = base._dense_view if b <= 4 else base._wide_dense_view
        assert merge.exchange is (view if want else base)
        if want:
            for field in ("digits", "settle_all", "stage_pages", "score_windows"):
                assert merge.kernel[field]
            assert not merge.kernel["parallel_init"]
            assert merge.kernel["early_attention"] == (b in (1, 3))

    for b in (4, 2, 5, 3, 1, 4, 6, 7, 8, 9):
        for q in (1, 6, 8):
            for ids in (False, True):
                check(b, q, ids, q == 6 and not ids)
    dense, wide = base._dense_view, base._wide_dense_view
    assert (dense.rows, wide.rows) == (24, 54)
    for obj, key, value in (
        (op, "standalone_tp8", False),
        (op, "planes", 2),
        (op, "page", 64),
        (op, "ctas", 148),
        (ex, "LL64", False),
        (ex, "DIGITS_HALF", False),
    ):
        old = getattr(obj, key)
        patch(obj, key, value)
        for b in (2, 3, 4):
            check(b, 6, False, False)
        patch(obj, key, old)
    assert base._dense_view is dense and base._wide_dense_view is wide


def test_dense_dispatch(monkeypatch):
    import pytest

    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import (
        indexer,
        topk_exchange,
    )

    check_dispatch(indexer, topk_exchange, monkeypatch.setattr)
