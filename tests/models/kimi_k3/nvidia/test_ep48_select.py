# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the hybrid DSA policy without compiling a device kernel."""

from types import SimpleNamespace as NS

import pytest

pytest.importorskip("cutlass")

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import (  # noqa: E402
    indexer,
    topk_exchange,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import hybrid  # noqa: E402

@pytest.mark.parametrize("q", [6, 8])
def test_hybrid_c2(monkeypatch, q):
    monkeypatch.setattr(hybrid, "_fold_parallel", lambda rt: object())
    monkeypatch.setattr(hybrid, "_gb300_hybrid", lambda rt, dp: rt.dp in dp)
    monkeypatch.setattr(hybrid, "_dsa_c2_rows", lambda rt: (66, 72))
    fmt = NS(name="nvfp4")
    moe = NS(use_mega_moe=True, experts=NS(weight_format=fmt))
    layer = NS(is_moe_layer=True, mlp=moe)
    rt = NS(q=q, wide=range(q, 17 * q, q), layers=[layer] * 92, dp=6)
    expected = (54, 60, 66, 72, 78, 84, 90, 96) if q == 6 else (64, 80, 88, 96, 120)
    assert sorted(hybrid._hybrid_c2_rows(rt)) == list(expected)
    fallback = (66, 72) if q == 6 else ()
    rt.dp = 8
    assert hybrid._hybrid_c2_rows(rt) == fallback
    rt.dp = 6
    fmt.name = "mxfp4"
    assert hybrid._hybrid_c2_rows(rt) == fallback


@pytest.mark.parametrize("q", [6, 8])
def test_c2_exchange(monkeypatch, q):
    monkeypatch.setattr(indexer, "compile_indexer", lambda *a, **kw: (None, kw))
    monkeypatch.setattr(topk_exchange, "ExchangeMerge", lambda *a, **kw: kw["preload"])
    tensor = NS(shape=(), stride=lambda: ())
    obj = object.__new__(indexer.FusedIndexer)
    vars(obj).update(
        keys=tensor,
        scales=tensor,
        logits=tensor,
        tops=tensor,
        device=NS(index=0),
        pitch=1,
        exchange=NS(world=8, rows=128),
        topk=384,
        ctas=152,
        page=1,
        fp4=False,
        f32=False,
        packed=True,
        planes=1,
        parallel_rows=(),
        early_rope_rows=(),
        paired_wait_rows=(),
        quad_rows=(),
        score_rows=(),
        c2_rows=(54, 60, 66, 72, 78, 84, 90, 96) if q == 6 else (64, 80, 88, 96, 120),
        compact_rows=tuple(range(72, 129, 8)) if q == 8 else (),
        standalone_tp8=False,
        workspace=None,
        indexer=NS(topk_tokens=2048, dcp_world_size=8),
    )
    for rows in range(q, 17 * q, q):
        for emit in (False, True):
            args, preload = indexer.FusedIndexer.compile_exchange(obj, rows, q, emit)
            legacy = q == 6 and rows in (66, 72)
            assert args["hybrid_c2"] == (legacy or (rows in obj.c2_rows and not emit))
            widths = (9, 12, 14) if q == 8 else ()
            assert args["rank_short"] == (not emit and rows // q in widths)
            assert preload == (q == 8 and rows >= 96)
