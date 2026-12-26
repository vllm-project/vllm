# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check EP48 k5 and k7 query and indexer specialization without compiling GPU code."""

from contextlib import nullcontext
from inspect import signature
from types import SimpleNamespace as NS

import pytest
import torch


@pytest.mark.parametrize("q,hybrid", [(8, True), (8, False), (6, True), (6, False)])
def test_ep48_dsa_dispatch(monkeypatch, q, hybrid):
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import (
        indexer,
        prepared,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import (
        topk_exchange as ex,
    )

    class QueryGrid(Exception):
        pass

    def wait(*args):
        raise QueryGrid(args[-1])

    monkeypatch.setattr(prepared, "compile_wait", wait)
    monkeypatch.setattr(prepared, "compile_tile_wait", lambda *_: wait("tile"))
    monkeypatch.setattr(prepared, "QUERY_WAIT_WIDE_FROM", 1 << 30)
    monkeypatch.setattr(torch.accelerator, "device_index", lambda _: nullcontext())
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: NS(multi_processor_count=152)
    )
    monkeypatch.setattr(indexer, "compile_indexer", lambda *a, **kw: (None, kw))
    merge_signature = signature(ex.compile_merge)

    def capture_preload(*args, **kwargs):
        config = merge_signature.bind(*args, **kwargs).arguments
        if config["parallel_init"]:
            assert config["digits"] and config["settle_all"] and config["stage_pages"]
            assert not config["preload"] and not config["delayed"]
            return "parallel"
        return config["preload"], config["delayed"]

    monkeypatch.setattr(ex, "compile_merge", capture_preload)
    monkeypatch.setattr(ex, "merge_select", lambda *args: "radix")
    monkeypatch.setattr(ex, "index_planes", lambda: 1)
    monkeypatch.setattr(ex, "LL64", True)

    dev = torch.device("cuda", 0)
    buf = torch.empty(1)
    exchange = NS(world=8, rank=0, rows=160, local_topk=384, recv=NS(device=dev))
    exchange.hybrid_dense_view = lambda: exchange
    workspace = NS(world_size=8, rank=0, max_rows=160, topk=2048, local_topk=384)
    op = object.__new__(indexer.FusedIndexer)
    vars(op).update(
        compact_rows=((42,) if q == 6 else tuple(range(72, 129, 8))) if hybrid else (),
        c2_rows=(64, 80, 88, 96, 120) if hybrid and q == 8 else (),
        tile_rows=(72, 96) if hybrid and q == 6 else (),
        standalone_tp8=False,
        parallel_rows=(),
        early_rope_rows=(),
        paired_wait_rows=(),
        quad_rows=(),
        score_rows=(),
        packed=True,
        f32=False,
        exchange=exchange,
        workspace=workspace,
        box=NS(q_heads=128, cap=160),
        heads=12,
        dcp=8,
        fp8=True,
        wire_wait={},
        device=dev,
        logits=buf,
        keys=buf,
        scales=buf,
        tops=buf,
        topk=384,
        ctas=152,
        pitch=262144,
        page=64,
        fp4=True,
        planes=1,
        indexer=NS(topk_tokens=2048, dcp_world_size=8),
    )
    for b in range(1, 18):
        rows = b * q
        op.overlaps = {(rows, q): "fork"}
        op.pitches = {rows: op.pitch}
        wide = hybrid and q == 8 and 12 <= b <= 16
        with pytest.raises(QueryGrid) as exc:
            prepared.PreparedDsa.compile_overlap(op, rows, q, None)
        tiled = hybrid and q == 6 and b in (12, 16)
        assert exc.value.args == ("tile" if tiled else 152 if wide else 32,)
        for ids in (False, True):
            local, merge = indexer.FusedIndexer.compile_exchange(op, rows, q, ids)
            assert local["hybrid_c2"] == (
                hybrid and q == 8 and not ids and b in (8, 10, 11, 12, 15)
            )
            active = local["hybrid_compact"] and local["refine_bound"]
            compact = (q == 8 and 9 <= b <= 16) or (q == 6 and b == 7)
            assert active == (hybrid and compact and not ids)
            assert merge.kernel == (wide and not ids, False)
            assert not local["bounded"]
            old = op.c2_rows
            if hybrid and q == 6:
                op.c2_rows = tuple(range(54, 97, 6))
            op.page = 1280
            local, merge = indexer.FusedIndexer.compile_exchange(op, rows, q, ids)
            tested = (16,) if q == 6 else (9, 12)
            assert local["bounded"] == (hybrid and not ids and b in tested)
            assert merge.kernel == (
                wide and not ids,
                hybrid and not ids and 9 <= b <= 16,
            )
            legacy = hybrid and q == 8 and not ids and b in (9, 12, 14)
            assert local["rank_short"] == legacy
            op.parallel_rows = (rows,)
            monkeypatch.setattr(ex, "DIGITS_HALF", False)
            local, merge = indexer.FusedIndexer.compile_exchange(op, rows, q, ids)
            assert local["bounded"] == (hybrid and not ids and b in tested)
            ranked = hybrid and q == 8 and not ids and b in (13, 16)
            assert local["rank_short"] == (legacy or ranked)
            assert merge.select == ("radix" if ids else "digits")
            assert merge.kernel == ((False, False) if ids else "parallel")
            op.ctas = 148
            local, fallback = indexer.FusedIndexer.compile_exchange(op, rows, q, ids)
            assert not local["rank_short"]
            assert fallback.kernel != "parallel"
            op.ctas = 152
            op.parallel_rows = ()
            op.page = 64
            op.c2_rows = old


@pytest.mark.parametrize("q", [6, 8])
def test_prefetched_score_schedule(monkeypatch, q):
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import indexer

    monkeypatch.setattr(indexer, "SCORE_PREFETCH", True)
    for b in range(1, 18):
        rows = q * b
        enabled = indexer._warp_schedule(rows, q, 384, True, ())
        assert enabled == (2 <= b <= 9 and (q != 8 or b != 4))
        assert not indexer._warp_schedule(rows, q, 384, False, (rows,))
        assert not indexer._warp_schedule(rows, q, 192, True, ())
        score = indexer.IndexerScore(rows, q, 152, 0, 131072, warp_schedule=enabled)
        assert score.prefetch and score.warp_schedule == enabled
        for ctas, fp4 in [(148, False), (152, True)]:
            other = indexer.IndexerScore(
                rows, q, ctas, 0, 131072, fp4=fp4, warp_schedule=enabled
            )
            assert not other.warp_schedule

    monkeypatch.setattr(indexer, "SCORE_PREFETCH", False)
    assert indexer._warp_schedule(3 * q, q, 384, False, (3 * q,))
    assert not indexer._warp_schedule(3 * q, q, 384, True, ())


def test_dcp8_single_item_score_dispatch(monkeypatch):
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import indexer

    monkeypatch.setattr(indexer, "SCORE_PREFETCH", True)
    op = object.__new__(indexer.FusedIndexer)
    op.indexer = NS(dcp_world_size=8, topk_tokens=2048)
    op.standalone_tp8 = op.packed = True
    op.ctas, op.topk, op.page, op.planes = 152, 384, 1280, 1
    op.fp4 = op.f32 = False
    op.pitch = 131072
    op.logits = op.keys = op.scales = op.tops = torch.empty(1)
    op.hold = op.score_rows = op.parallel_rows = ()
    op.device = torch.device("cuda", 0)
    op.ids = None

    class Dispatch(Exception):
        pass

    def stop(name):
        def record(*args, **kwargs):
            if name != "generic":
                assert kwargs["warp_schedule"] == (args[0] != 6)
                assert not kwargs["fp4"] and not kwargs["f32"]
            raise Dispatch(name)

        return record

    # Stop at the class choice before lowering any CUDA code.
    monkeypatch.setattr(indexer, "compile_indexer", indexer.compile_indexer.__wrapped__)
    monkeypatch.setattr(indexer, "IndexerScore", stop("generic"))
    monkeypatch.setattr(indexer, "SingleItemIndexerScore", stop("single"))
    monkeypatch.setattr(indexer, "StreamingIndexerScore", stop("stream"))
    for q in (1, 5, 6, 8):
        for rows in range(q, q * 17, q):
            want = "generic"
            if q == 6 and rows in (6, 12, 18, 24):
                want = "single" if rows == 12 else "stream"
            with pytest.raises(Dispatch, match=want):
                op.compile(rows, q)

    for field, value in dict(
        standalone_tp8=False,
        packed=False,
        ctas=148,
        topk=256,
        page=64,
        planes=2,
        fp4=True,
        f32=True,
        pitch=131584,
    ).items():
        with monkeypatch.context() as scope:
            scope.setattr(op, field, value)
            for rows in (12, 18, 24):
                with pytest.raises(Dispatch, match="generic"):
                    op.compile(rows, 6)
    monkeypatch.setattr(indexer, "SCORE_PREFETCH", False)
    for rows in (12, 18, 24):
        with pytest.raises(Dispatch, match="generic"):
            op.compile(rows, 6)


@pytest.mark.parametrize(
    "q,rows,cap",
    [(6, (78, 84, 90), 96), (8, (80, 88), 96), (8, (80, 88), 128)],
)
@pytest.mark.parametrize("interleave", [1, 2])
def test_cache_preparation_before_forward(monkeypatch, q, rows, cap, interleave):
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia import dsa
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import prepared

    def no_context():
        pytest.fail("cache preparation precedes forward context installation")

    monkeypatch.setattr(dsa, "get_forward_context", no_context)
    idx = object.__new__(dsa.KimiK3DSAIndexer)
    torch.nn.Module.__init__(idx)
    idx._parallel_config = NS(cp_kv_cache_interleave_size=interleave)
    idx._cp_kv_cache_interleave_size = None
    idx.k_cache = NS(kv_cache=None)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: NS(multi_processor_count=152)
    )
    monkeypatch.setattr(prepared, "QUERY_WAIT_WIDE_FROM", 1 << 30)
    monkeypatch.setattr(prepared, "hyb_rep_shape", lambda *_: False)
    monkeypatch.setattr(prepared, "layout", lambda _: None)
    monkeypatch.setattr(prepared, "fused_indexer_unsupported", lambda *_: False)
    monkeypatch.setattr(prepared, "bf16_dsa_exchange", lambda *a, **kw: False)
    monkeypatch.setattr(prepared, "compile_core", lambda *a, **kw: None)
    monkeypatch.setattr(
        prepared, "FusedIndexer", lambda *a, **kw: NS(warp_max_scores={}, **kw)
    )
    shapes = [(r, q) for r in rows]
    buf = torch.empty(1)
    stage = NS(local_topk=384, dcp_ids=None, dcp_valid=buf, dcp_rows=buf)
    box = NS(
        cap=cap,
        q_heads=128,
        q_mc=True,
        mailbox=lambda _: NS(format="bf16"),
        q=torch.empty((2, cap, 128, 576), dtype=torch.uint8),
    )
    op = NS(
        indexer=idx,
        indexer_stage=stage,
        query_stage=NS(weights=(None,) * 5),
        box=box,
        exchange=NS(rows=cap), fp8=True, nvfp4=False,
        device=torch.device("cuda", 0),
        logits_dtype=torch.bfloat16,
        heads=12,
        dcp=8,
        standalone_tp8=False, ax08_default=True,
        shapes=shapes,
        split=dict.fromkeys(shapes, True),
        overlaps=dict.fromkeys(shapes, "fork"),
        cores=dict.fromkeys(shapes, "prims_ts"),
        cores_ab={},
        pitches=dict.fromkeys(rows, 3808),
        pair_rows=rows,
        parallel_rows=rows,
        compact_rows=rows if q == 8 else (),
        tile_rows=(),
        score_rows=rows, c2_rows=rows,
        held=lambda _: (),
        pushes=lambda *_: False,
        after_front=set(),
        kernels={},
        overlap_kernels={},
        compile_overlap=lambda *a, **kw: None,
    )
    prepared.PreparedDsa.prepare_cache(op, torch.empty(1, 1280, dtype=torch.uint8))
    assert idx._cp_kv_cache_interleave_size is None
    enabled = stage.fused.quad_rows if q == 8 else stage.fused.paired_wait_rows
    assert enabled == (set(rows) if interleave == 1 else set())
