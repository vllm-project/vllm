# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Concise parametrized CPU unit tests for PR-2 sparse Top-K offloading."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import vllm.config as vc
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload as lw
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.ddr_arena as lw_a
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.metadata as lw_m
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.mover as lw_mv
import vllm.v1.core.kv_cache_utils as kvu
import vllm.v1.core.single_type_kv_cache_manager as st_m
import vllm.v1.kv_cache_interface as kvi
from tests.v1.kv_connector.unit.utils import as_single_stage, create_scheduler
from vllm import SamplingParams
from vllm.forward_context import ForwardContext
from vllm.utils.hashing import sha256
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request


@pytest.fixture(scope="module")
def opt_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    d = tmp_path_factory.mktemp("opt_pr2")
    raw = (
        '{"architectures":["OPTForCausalLM"],"model_type":"opt","hidden_size":64,'
        '"ffn_dim":128,"num_hidden_layers":3,"num_attention_heads":2,'
        '"word_embed_proj_dim":64,"vocab_size":1000,"max_position_embeddings":2048}'
    )
    (d / "config.json").write_text(raw, encoding="utf-8")
    return str(d)


def _vcfg(mdir: str, **o: Any) -> vc.VllmConfig:
    bs, mlen = o.get("bs", 16), o.get("mlen", 128)
    cc = vc.CacheConfig(block_size=bs, enable_prefix_caching=True)
    cc.kv_cache_layout = (o.get("layout") or KVCacheLayout.LBNHC).name
    mc = vc.ModelConfig(
        model=mdir,
        dtype=torch.float16,
        skip_tokenizer_init=True,
        enforce_eager=True,
        max_model_len=mlen,
    )
    if (topk := o.get("index_topk")) is not None:
        mc.hf_text_config.index_topk = topk
    sc = vc.SchedulerConfig(
        max_num_seqs=8,
        max_num_batched_tokens=o.get("mbt", mlen),
        max_model_len=mlen,
        is_encoder_decoder=False,
        enable_chunked_prefill=True,
        async_scheduling=o.get("async_s", False),
    )
    ktc = vc.KVTransferConfig(
        kv_connector="LayerwiseOffloadConnector",
        kv_role="kv_both",
        kv_connector_extra_config=dict(o.get("extra") or {}),
    )
    return vc.VllmConfig(
        model_config=mc,
        cache_config=cc,
        device_config=vc.DeviceConfig(device="cpu"),
        parallel_config=vc.ParallelConfig(tensor_parallel_size=1),
        scheduler_config=sc,
        kv_transfer_config=ktc,
    )


def _sp(bs: int = 16, h: int = 2, d: int = 8) -> kvi.AttentionSpec:
    return kvi.AttentionSpec(
        block_size=bs, num_kv_heads=h, head_size=d, dtype=torch.float16
    )


def _grp(
    names: list[str], sp: Any, role: kvi.KVCacheGroupRole = kvi.KVCacheGroupRole.DEFAULT
) -> kvi.KVCacheGroup:
    mc = st_m.FullAttentionManager.config()
    return kvi.KVCacheGroup.from_layers(
        {ln: kvi.KVCacheLayerConfig(mc, sp) for ln in names}, role=role
    )


def _kvc(groups: list[kvi.KVCacheGroup], nb: int = 8) -> kvi.KVCacheConfig:
    return as_single_stage(
        kvi.KVCacheConfig(num_blocks=nb, kv_cache_tensors=[], kv_cache_groups=groups)
    )


def _req(rid: str, toks: list[int], *, bs: int = 16, max_t: int = 1) -> Request:
    return Request(
        request_id=rid,
        prompt_token_ids=toks,
        sampling_params=SamplingParams(max_tokens=max_t, min_tokens=0),
        pooling_params=None,
        block_hasher=kvu.get_request_block_hasher(bs, sha256),
    )


def _ack(
    sched: Any, out: Any, rid: str, sampled: list[list[int]] | None = None
) -> None:
    meta = out.kv_connector_metadata
    cids = [p.commit_id for p in meta.group_saves.values() if p.commit_id >= 0]
    w_meta = lw_m.LayerwiseOffloadWorkerMetadata(dict.fromkeys(cids, 1))
    sched.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=[rid],
            sampled_token_ids=sampled or [],
            kv_connector_output=KVConnectorOutput(kv_connector_worker_meta=w_meta),
        ),
    )


def _worker(
    opt_dir: str,
    monkeypatch: pytest.MonkeyPatch,
    layers: list[str],
    extra: dict[str, Any],
    *,
    bs: int = 16,
    nb: int = 8,
    heads: int = 2,
    hdim: int = 8,
    idx_layers: tuple[str, ...] = ("layers.0.indexer.k_cache",),
) -> tuple[Any, dict[str, torch.Tensor]]:
    from vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.worker import (
        LayerwiseOffloadWorker,
    )

    monkeypatch.setattr(lw_a, "PIN_MEMORY", False)
    vcfg = _vcfg(opt_dir, bs=bs, mlen=64, extra=extra)
    grps = [_grp(layers, _sp(bs, heads, hdim))]
    if idx_layers:
        idx_sp = kvi.MLAAttentionSpec(
            block_size=bs, num_kv_heads=1, head_size=8, dtype=torch.float16
        )
        grps.append(
            _grp(list(idx_layers), idx_sp, kvi.KVCacheGroupRole.HISPARSE_INDEXER)
        )
    kc = _kvc(grps, nb=nb)
    w = LayerwiseOffloadWorker(
        vcfg, kc, lw.LayerwiseOffloadConfig.from_vllm_config(vcfg)
    )
    caches: dict[str, torch.Tensor] = {
        ln: torch.zeros((nb, heads, bs, hdim * 2), dtype=torch.float16) for ln in layers
    }
    for iln in idx_layers:
        caches[iln] = torch.zeros((nb, bs, 8), dtype=torch.float16)
    w.register_kv_caches(caches)
    return w, caches


def _fill_golden(w: Any, layers: list[str], ddr_slots: list[int]) -> torch.Tensor:
    first = w.arena.layers[layers[0]].view_4d
    nb, h, s, c = len(ddr_slots), *first.shape[1:]
    golden = torch.arange(1, nb * h * s * c + 1, dtype=torch.uint8).view(nb, h, s, c)
    for ln in layers:
        buf = w.arena.layers[ln].view_4d
        for i, d_slot in enumerate(ddr_slots):
            buf[d_slot].copy_(golden[i])
    return golden


@pytest.mark.cpu_test
@pytest.mark.parametrize("reuse", [False, True])
def test_pr2_four_quadrant_reuse_x_sparse(opt_dir: str, reuse: bool) -> None:
    """Verify Reuse x Sparse quadrants: standalone ext hit & B-room sparse reload."""
    kvu.init_none_hash(sha256)
    bs = 16
    ex: dict[str, Any] = {
        "enable_layerwise_reuse": reuse,
        "enable_sparse_load": True,
        "sparse_min_history_tokens": 16 if reuse else 32,
        "sparse_producer_map": {"layers.0.self_attn": "layers.0.indexer.k_cache"},
        "num_ddr_blocks": 12,
    }
    if reuse:
        ex["num_layerwise_rooms"] = 2
    vcfg = _vcfg(
        opt_dir, bs=bs, mlen=128, mbt=10 if reuse else 64, index_topk=8, extra=ex
    )
    kc = _kvc([_grp(["layers.0.self_attn"], _sp(bs))], nb=8)
    sched = create_scheduler(vcfg, num_blocks=8, kv_cache_config=kc)
    conn = sched.connector
    assert isinstance(conn, lw.LayerwiseOffloadConnector) and conn.scheduler_manager
    sm = conn.scheduler_manager

    if not reuse:
        assert not sm.config.reload_chunk_history and 0 in sm._sparse_capable_gpu_groups
        r_seed = _req("r_seed", list(range(100, 133)), bs=bs)
        sched.add_request(r_seed)
        _ack(sched, sched.schedule(), "r_seed")
        conn.request_finished(r_seed, [])
        sched.kv_cache_manager.free(r_seed)
        assert sched.kv_cache_manager.block_pool.reset_prefix_cache() is True

        probe = _req(
            "r_ext_sp", list(range(100, 132)) + [901, 902, 903, 904], bs=bs, max_t=2
        )
        sched.add_request(probe)
        o1 = sched.schedule()
        m1 = o1.kv_connector_metadata
        assert isinstance(m1, lw_m.LayerwiseOffloadMetadata)
        assert m1.group_loads[0].has_sparse_spans
        assert sm._req_states["r_ext_sp"].sparse_ext_ranges == {0: (0, 2)}
        _ack(sched, o1, "r_ext_sp", sampled=[[200]])

        o2 = sched.schedule()
        m2 = o2.kv_connector_metadata
        assert isinstance(m2, lw_m.LayerwiseOffloadMetadata)
        assert not m2.group_loads[0].has_sparse_spans
        assert m2.group_loads[0].request_spans[0].force_full is True
        assert 0 not in sm._req_states["r_ext_sp"].sparse_ext_ranges
        return

    req = _req("r_reuse_sp", list(range(200, 232)), bs=bs)
    sched.add_request(req)
    _ack(sched, sched.schedule(), "r_reuse_sp")
    _ack(sched, sched.schedule(), "r_reuse_sp")
    o3 = sched.schedule()
    m3 = o3.kv_connector_metadata
    assert isinstance(m3, lw_m.LayerwiseOffloadMetadata)
    assert m3.group_loads[0].has_sparse_spans
    assert m3.group_loads[0].request_spans[0].history_tokens == 20
    assert m3.group_loads[0].partial_h2d_token_ranges
    assert m3.group_saves[0].partial_d2h_token_ranges


@pytest.mark.cpu_test
def test_pr2_route_selector_and_mixed_batch_partition(
    opt_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify RouteSelector & Table-3 mixed FULL_EARLY + SPARSE GroupLoadPlan."""
    cfg = lw.LayerwiseOffloadConfig(
        enable_sparse_load=True,
        sparse_min_history_tokens=64,
        sparse_min_total_tokens=96,
        sparse_auto_full_when_topk_covers_history=True,
    )
    sel = lw.RouteSelector(cfg, index_topk=32)
    g_main = SimpleNamespace(role=lw.OffloadGroupRole.MAIN)
    g_sw = SimpleNamespace(role=lw.OffloadGroupRole.SLIDING_WINDOW)
    base_kw = dict(
        history_tokens=80,
        query_tokens=20,
        added_pages=2,
        expected_pages=2,
        is_sparse_group=True,
    )
    assert not sel.should_force_full(g_main, **base_kw)
    for bad in (
        (g_sw, {}),
        (g_main, {"is_sparse_group": False}),
        (g_main, {"materialize_for_decode": True}),
        (g_main, {"added_pages": 1}),
        (g_main, {"history_tokens": 32}),
        (g_main, {"query_tokens": 4}),
    ):
        assert sel.should_force_full(bad[0], **{**base_kw, **bad[1]})

    ln, idx_ln = "layers.0.self_attn", "layers.0.indexer.k_cache"
    ex = dict(
        enable_sparse_load=True,
        sparse_init_blocks=1,
        sparse_local_blocks=1,
        collect_sparse_popcount_stats=True,
        sparse_producer_map={ln: idx_ln},
        num_ddr_blocks=8,
    )
    w, caches = _worker(opt_dir, monkeypatch, [ln], ex, bs=16, nb=6, heads=2, hdim=8)
    try:
        # 1 FULL_EARLY block (ddr=0 -> gpu=1) + 3 SPARSE blocks (ddr=1..3 -> gpu=2..4).
        golden = _fill_golden(w, [ln], [0, 1, 2, 3])
        spans = [
            lw_m.RequestLoadSpan(
                "r_full", 0, 1, history_tokens=16, query_tokens=1, force_full=True
            ),
            lw_m.RequestLoadSpan(
                "r_sp", 1, 4, history_tokens=48, query_tokens=2, force_full=False
            ),
        ]
        md = lw_m.LayerwiseOffloadMetadata(
            step_seq=1,
            group_loads={
                0: lw_m.GroupLoadPlan(
                    0, [0, 1, 2, 3], [1, 2, 3, 4], request_spans=spans
                )
            },
            scheduled_req_tokens={"r_full": (16, 1), "r_sp": (48, 2)},
        )
        w.bind_connector_metadata(md)
        w.start_load_kv(ForwardContext({}, {}, {}), request_ids=["r_full", "r_sp"])
        assert ln in w._full_partition_launched
        assert torch.equal(caches[ln][1].view(torch.uint8), golden[0])
        assert torch.count_nonzero(caches[ln][2:5]) == 0

        # Middle SPARSE block (logical 1 -> gpu 3): tokens 16, 17 selected (all heads).
        topk = torch.full((3, 2), -1, dtype=torch.int32)
        topk[1:, 0] = 16
        topk[2:, 1] = 17
        w.on_indexer_topk_ready(idx_ln, topk, None)
        w.wait_for_layer_load(ln)

        sp_u8 = caches[ln][2:5].view(torch.uint8)
        assert torch.equal(sp_u8[0], golden[1])  # mandatory init block 0
        assert torch.equal(sp_u8[2], golden[3])  # mandatory local block 2
        assert torch.equal(sp_u8[1, :, :2], golden[2, :, :2])
        assert torch.count_nonzero(sp_u8[1, :, 2:]) == 0
        # 2 mandatory blocks * 32 states + 2 selected * 2 heads = 68 copied states.
        assert (
            w.sparse_mover is not None
            and w.sparse_mover.total_sparse_states_copied == 68
        )
    finally:
        w.shutdown()


@pytest.mark.cpu_test
def test_pr2_sparse_topology_deltas_yoco_and_certification(opt_dir: str) -> None:
    """Verify Delta routing, producer conflict validation, YOCO & FlashMLA cert."""
    kvu_caches = {
        "layers.0.indexer.k_cache": torch.empty(1),
        "layers.0.self_attn": torch.empty(1),
        "layers.1.self_attn": torch.empty(1),
        "layers.2.self_attn": torch.empty(1),
        "layers.2.alias": torch.empty(1),
    }
    buf_shared = torch.zeros(4, dtype=torch.int32)
    buf_other = torch.zeros(4, dtype=torch.int32)

    class _SparseMod:
        _layerwise_sparse_partial_certified_cls_ = True
        num_kv_heads = 4
        topk_indices_buffer = buf_shared

    attn_layers = {
        "layers.0.indexer.k_cache": SimpleNamespace(topk_indices_buffer=buf_shared),
        "layers.0.self_attn": _SparseMod(),
        "layers.1.self_attn": _SparseMod(),
        "layers.2.self_attn": _SparseMod(),
        "layers.2.alias": _SparseMod(),
    }
    pmap = {
        "layers.0.self_attn": "layers.0.indexer.k_cache",
        "layers.1.self_attn": "layers.0.indexer.k_cache",
        "layers.2.self_attn": "layers.0.indexer.k_cache",
        "layers.2.alias": "layers.0.indexer.k_cache",
    }
    cfg = lw.LayerwiseOffloadConfig(enable_sparse_load=True, sparse_producer_map=pmap)
    topo = lw.build_sparse_topology(
        _vcfg(opt_dir),
        kvu_caches,
        cfg,
        {"layers.2.alias": "layers.2.self_attn"},
        attn_layers,
    )
    assert (
        topo.by_consumer["layers.0.self_attn"].bus_kind == lw.SparseBusKind.SPARSE_LATE
    )
    assert (
        topo.by_consumer["layers.1.self_attn"].bus_kind == lw.SparseBusKind.SPARSE_EARLY
    )
    assert topo.by_consumer["layers.2.self_attn"].delta_units == 2

    # Disjoint YOCO shared buffer or producer mismatch falls back to dense.
    attn_layers["layers.2.alias"].topk_indices_buffer = buf_other
    topo_yoco_bad = lw.build_sparse_topology(
        _vcfg(opt_dir),
        kvu_caches,
        replace(
            cfg,
            sparse_producer_map={
                k: v for k, v in pmap.items() if k != "layers.2.alias"
            },
        ),
        {"layers.2.alias": "layers.2.self_attn"},
        attn_layers,
    )
    assert "layers.2.self_attn" not in topo_yoco_bad.by_consumer

    attn_layers["layers.2.alias"].topk_indices_buffer = buf_other
    for bad_map, bad_layers in (
        ({"layers.0.self_attn": "layers.2.indexer.k_cache"}, attn_layers),
        (
            {"layers.0.self_attn": "layers.0.indexer.k_cache"},
            {
                "layers.0.self_attn": SimpleNamespace(topk_indices_buffer=buf_other),
                "layers.0.indexer.k_cache": SimpleNamespace(
                    topk_indices_buffer=buf_shared
                ),
            },
        ),
        (
            {"layers.1.self_attn": "layers.0.indexer.k_cache"},
            {
                "layers.0.indexer.k_cache": SimpleNamespace(
                    topk_indices_buffer=buf_shared
                ),
                "layers.1.indexer.k_cache": SimpleNamespace(
                    topk_indices_buffer=buf_shared
                ),
                "layers.1.self_attn": SimpleNamespace(topk_indices_buffer=buf_shared),
            },
        ),
    ):
        with pytest.raises(ValueError):
            lw.build_sparse_topology(
                _vcfg(opt_dir),
                kvu_caches,
                replace(cfg, sparse_producer_map=bad_map),
                {},
                bad_layers,
            )

    class _FlashStub:
        __module__ = "vllm.v1.attention.backends.mla.flashmla_sparse"
        __qualname__ = "FlashMLASparseImpl"

        def __init__(self, dt: Any, mixed: bool) -> None:
            self.kv_cache_dtype, self.fp8_use_mixed_batch = dt, mixed

    _FlashStub.__name__ = "FlashMLASparseImpl"
    vcfg = _vcfg(opt_dir)
    lw.certify_sparse_partial_residency(
        vcfg,
        ["l.bf16", "l.fp8_ok"],
        {
            "l.bf16": SimpleNamespace(impl=_FlashStub("bfloat16", False)),
            "l.fp8_ok": SimpleNamespace(impl=_FlashStub("fp8", True)),
        },
    )
    with pytest.raises(ValueError, match="FlashMLASparseImpl"):
        lw.certify_sparse_partial_residency(
            vcfg,
            ["l.fp8_bad"],
            {"l.fp8_bad": SimpleNamespace(impl=_FlashStub("fp8", False))},
        )


@pytest.mark.cpu_test
def test_pr2_worker_delta_ge_b_deferred_bundle_and_fallbacks(
    opt_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Delta>=B deferred sparse dispatch & dynamic hole-unsafe fallbacks."""
    layers = [f"layers.{i}.self_attn" for i in range(3)]
    idx_ln = "layers.0.indexer.k_cache"
    ex = dict(
        enable_layerwise_reuse=True,
        num_layerwise_rooms=2,
        prefetch_window_layers=1,
        enable_sparse_load=True,
        sparse_producer_map={layers[2]: idx_ln},
        num_ddr_blocks=8,
    )
    w, caches = _worker(opt_dir, monkeypatch, layers, ex, bs=16, nb=6, heads=2, hdim=8)
    try:
        golden = _fill_golden(w, [layers[2]], [1])
        sp = [
            lw_m.RequestLoadSpan(
                "r0", 0, 1, history_tokens=32, query_tokens=1, force_full=False
            )
        ]
        md = lw_m.LayerwiseOffloadMetadata(
            step_seq=1,
            group_loads={0: lw_m.GroupLoadPlan(0, [1], [2], request_spans=sp)},
            scheduled_req_tokens={"r0": (32, 1)},
        )
        w.bind_connector_metadata(md)
        w.start_load_kv(ForwardContext({}, {}, {}), request_ids=["r0"])

        # Top-K arrives at layer 0 while layers 0/1 hold room -> layers.2 deferred.
        topk = torch.tensor([[3]], dtype=torch.int32)
        w.on_indexer_topk_ready(idx_ln, topk, None)
        bundle = w._deferred_sparse_loads.get(layers[2])
        assert bundle is not None and bundle.mask_slot.pending_consumers == 1
        assert torch.count_nonzero(caches[layers[2]][2]) == 0

        for i in (0, 1):
            w.wait_for_layer_write(layers[i])
            w.wait_for_layer_load(layers[i])
            w.save_kv_layer(layers[i], caches[layers[i]], None)  # type: ignore[arg-type]
        assert layers[2] not in w._deferred_sparse_loads
        w.wait_for_layer_load(layers[2])
        assert bundle.mask_slot.pending_consumers == 0
        sp_u8 = caches[layers[2]][2].view(torch.uint8)
        assert torch.equal(sp_u8[:, 3], golden[0, :, 3])
        assert (
            torch.count_nonzero(sp_u8[:, :3]) == 0
            and torch.count_nonzero(sp_u8[:, 4:]) == 0
        )
        w.clear_connector_metadata()

        # Fallbacks: (1) dense_mha route, (2) missing batch req ids, (3) Top-K skipped.
        ex_fb = {
            **ex,
            "enable_layerwise_reuse": False,
            "sparse_producer_map": {layers[0]: idx_ln},
        }
        w_fb, c_fb = _worker(opt_dir, monkeypatch, [layers[0]], ex_fb, bs=16, nb=6)
        try:
            g_fb = _fill_golden(w_fb, [layers[0]], [1])
            w_fb.bind_connector_metadata(
                lw_m.LayerwiseOffloadMetadata(
                    step_seq=1,
                    group_loads={0: lw_m.GroupLoadPlan(0, [1], [2], request_spans=sp)},
                    scheduled_req_tokens={"r0": (32, 1), "r1": (16, 1)},
                )
            )
            dense_meta = {
                layers[0]: SimpleNamespace(prefill=SimpleNamespace(route="dense_mha"))
            }
            w_fb.on_indexer_topk_ready(idx_ln, topk, dense_meta)
            assert layers[0] in w_fb._hole_unsafe_consumers
            assert torch.equal(c_fb[layers[0]][2].view(torch.uint8), g_fb[0])
            w_fb.clear_connector_metadata()

            c_fb[layers[0]].zero_()
            w_fb.bind_connector_metadata(
                lw_m.LayerwiseOffloadMetadata(
                    step_seq=2,
                    group_loads={0: lw_m.GroupLoadPlan(0, [1], [2], request_spans=sp)},
                    scheduled_req_tokens={"r0": (32, 1), "r1": (16, 1)},
                )
            )
            w_fb.on_indexer_topk_ready(idx_ln, topk, None)
            assert layers[0] in w_fb._hole_unsafe_consumers
            w_fb.clear_connector_metadata()

            c_fb[layers[0]].zero_()
            w_fb.bind_connector_metadata(md)
            w_fb.wait_for_layer_load(layers[0])
            assert torch.equal(c_fb[layers[0]][2].view(torch.uint8), g_fb[0])
            w_fb.clear_connector_metadata()
        finally:
            w_fb.shutdown()
    finally:
        w.shutdown()


@pytest.mark.cpu_test
def test_pr2_row_to_span_tier1_and_tier2(
    opt_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Tier-1 GPU (shardq + split_ratio) & Tier-2 CPU row_to_span mapping."""
    ln = "layers.0.self_attn"
    ex = dict(
        enable_sparse_load=True,
        sparse_producer_map={ln: "layers.0.indexer.k_cache"},
        num_ddr_blocks=8,
    )
    w, _ = _worker(opt_dir, monkeypatch, [ln], ex, bs=16, nb=6)
    try:
        sp = [
            lw_m.RequestLoadSpan(
                "r_full", 0, 1, history_tokens=16, query_tokens=1, force_full=True
            ),
            lw_m.RequestLoadSpan(
                "r_sp",
                1,
                2,
                history_tokens=32,
                query_tokens=2,
                force_full=False,
                first_logical_block=1,
            ),
        ]
        plan = lw_m.GroupLoadPlan(0, [0, 1], [4, 5], request_spans=sp)
        md = lw_m.LayerwiseOffloadMetadata(
            step_seq=1,
            group_loads={0: plan},
            scheduled_req_tokens={"r_full": (16, 1), "r_sp": (32, 2)},
        )
        w.bind_connector_metadata(md)
        sp_spans = [(sp[1], 0)]
        # Tier-1 with shardq (1 decode r_full + 2 prefill r_sp) & split_r=2.
        bt = torch.tensor([[0, 8, 9, 0], [0, 0, 10, 11]], dtype=torch.int32)
        c_meta = SimpleNamespace(
            req_id_per_token=torch.tensor([0, 1, 1], dtype=torch.int32),
            block_table=bt,
            shardq=SimpleNamespace(
                num_decode_tokens=1,
                attn_metadata=SimpleNamespace(
                    req_id_per_token=torch.tensor([1, 1], dtype=torch.int32)
                ),
            ),
        )
        r2s_t1 = w._build_row_to_span_tensor(
            4,
            plan,
            sp_spans,
            c_meta,
            torch.device("cpu"),
            kernel_split_ratio=2,
            kernel_block_stride=2,
        )
        assert r2s_t1 is not None and r2s_t1.tolist() == [-1, 0, 0, -1]

        # Tier-2 via request_ids order.
        w.start_load_kv(ForwardContext({}, {}, {}), request_ids=["r_full", "r_sp"])
        r2s_t2 = w._build_row_to_span_tensor(
            3, plan, sp_spans, None, torch.device("cpu")
        )
        assert r2s_t2 is not None and r2s_t2.tolist() == [-1, 0, 0]
        w.clear_connector_metadata()
    finally:
        w.shutdown()


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("sem", "kv_major", "s_bs"),
    [
        (lw.TopKIndexSemantics.TOKEN_ROW, False, None),
        (lw.TopKIndexSemantics.COMPRESSED_STATE_ROW, False, None),
        (lw.TopKIndexSemantics.BLOCK_KV_HEAD, False, 8),
        (lw.TopKIndexSemantics.BLOCK_KV_HEAD, True, 8),
    ],
)
def test_pr2_bitmap_and_sparse_mover_exactness(
    sem: lw.TopKIndexSemantics, kv_major: bool, s_bs: int | None
) -> None:
    """Verify bit-exact scatter, mandatory spans, sign bit 31/63 & SparseLayerMover."""
    nb_ddr, nb_gpu, nh, ns, sb, bs = 4, 4, 4, 64, 16, 16
    spec = lw_a.LayerLayoutSpec(
        layer_name="layers.0.self_attn",
        group_id=0,
        role=lw.OffloadGroupRole.MAIN,
        block_size=bs,
        tokens_per_state=1 if sem == lw.TopKIndexSemantics.TOKEN_ROW else bs,
        num_heads=nh,
        num_states=ns,
        state_bytes=sb,
        unpadded_page_bytes=nh * ns * sb,
        page_size_bytes=nh * ns * sb,
        dtype=torch.uint8,
        kv_head_major_slots=kv_major,
    )
    ddr = (
        torch.arange(1, nb_ddr * nh * ns * sb + 1, dtype=torch.uint8).view(
            nb_ddr, nh, ns, sb
        )
        % 250
        + 1
    )
    gpu = torch.zeros((nb_gpu, nh, ns, sb), dtype=torch.uint8)
    view = lw_mv.GPULayerTransferView(spec, (lw_mv.PlanePair4D(gpu, ddr),))
    sp_mover = lw.SparseLayerMover(lw_mv.LayerBatchMover(torch.device("cpu")))

    span = lw_m.RequestLoadSpan(
        "r", 0, 3, history_tokens=48, query_tokens=1, force_full=False
    )
    mask = torch.zeros((3, nh, 2), dtype=torch.int32)
    # Test mandatory sink block 0 & local block 2, plus sign bits 31 and 63 in block 1!
    lw.fill_mandatory_spans_i32(
        mask, [(span, 0)], num_states=ns, block_size=bs, init_blocks=1, local_blocks=1
    )
    if sem == lw.TopKIndexSemantics.BLOCK_KV_HEAD:
        # sub_blk 2 (page 1, states 0..32) kvh=0; sub_blk 3 (32..64) kvh=1.
        topk = torch.tensor([[2 * 2 + 0, 3 * 2 + 1]], dtype=torch.int32)
    else:
        # Select state 31 (word 0 sign bit) and 63 (word 1 sign bit) in page 1.
        topk = torch.tensor([[64 + 31, 64 + 63]], dtype=torch.int32)
    lw.scatter_topk_to_bitmap_i32(
        topk,
        mask,
        row_to_span=torch.tensor([0], dtype=torch.int32),
        sparse_spans=[(span, 0)],
        spec=spec,
        semantics=sem,
        sparse_block_size=s_bs,
        num_kv_heads_encoded=2 if sem == lw.TopKIndexSemantics.BLOCK_KV_HEAD else 1,
    )
    assert lw.popcount_state_mask_i32(mask) == (
        2 * nh * ns
        + (2 * 32 * 2 if sem == lw.TopKIndexSemantics.BLOCK_KV_HEAD else 2 * nh)
    )
    ev = sp_mover.launch_sparse_h2d(view, [1, 2, 3], [0, 1, 2], mask, urgent=True)
    assert ev is not None
    assert torch.equal(gpu[0], ddr[1]) and torch.equal(gpu[2], ddr[3])

    if sem == lw.TopKIndexSemantics.BLOCK_KV_HEAD:
        # kvh=0 maps to slots (0, 1) when kv_major=True, or (0, 2) when kv_major=False.
        slots_0 = (0, 1) if kv_major else (0, 2)
        slots_1 = (2, 3) if kv_major else (1, 3)
        for h_i in slots_0:
            assert torch.equal(gpu[1, h_i, :32], ddr[2, h_i, :32])
            assert torch.count_nonzero(gpu[1, h_i, 32:]) == 0
        for h_i in slots_1:
            assert torch.count_nonzero(gpu[1, h_i, :32]) == 0
            assert torch.equal(gpu[1, h_i, 32:], ddr[2, h_i, 32:])
    else:
        assert int(mask[1, 0, 0]) == -2147483648 and int(mask[1, 0, 1]) == -2147483648
        for st in (31, 63):
            assert torch.equal(gpu[1, :, st], ddr[2, :, st])
        assert torch.count_nonzero(gpu[1, :, :31]) == 0
        assert torch.count_nonzero(gpu[1, :, 32:63]) == 0


@pytest.mark.cpu_test
def test_pr2_glm52_shared_indexer_topology_and_row_sparse_cert(opt_dir: str) -> None:
    import vllm.models.deepseek_v32.attention as ds_attn

    def _ds(cls: type, **kw: Any) -> Any:
        o = object.__new__(cls)
        torch.nn.Module.__init__(o)
        for k, v in kw.items():
            setattr(o, k, v)
        return o

    buf = torch.zeros(4, dtype=torch.int32)
    p0, p1 = "layers.0.self_attn.indexer.k_cache", "layers.1.self_attn.indexer.k_cache"
    m0 = _ds(
        ds_attn.DeepseekV32Attention,
        use_sparse=True,
        indexer=_ds(
            ds_attn.DeepseekV32Indexer,
            k_cache=SimpleNamespace(prefix=p0),
            topk_indices_buffer=buf,
        ),
        topk_indices_buffer=buf,
    )
    m1 = _ds(
        ds_attn.DeepseekV32Attention,
        use_sparse=True,
        indexer=_ds(
            ds_attn.DeepseekV32Indexer,
            k_cache=SimpleNamespace(prefix=p1),
            topk_indices_buffer=buf,
        ),
        topk_indices_buffer=buf,
    )
    m2 = _ds(
        ds_attn.DeepseekV32Attention,
        use_sparse=True,
        indexer=None,
        topk_indices_buffer=buf,
    )
    m3 = _ds(
        ds_attn.DeepseekV32Attention,
        use_sparse=True,
        indexer=None,
        topk_indices_buffer=buf,
    )
    kvc = {
        k: torch.empty(1)
        for k in (
            p0,
            p1,
            "layers.0.self_attn",
            "layers.1.self_attn",
            "layers.2.self_attn",
            "layers.3.self_attn",
        )
    }
    attn_ls = {f"layers.{i}.self_attn": m for i, m in enumerate((m0, m1, m2, m3))}
    topo = lw.build_sparse_topology(
        _vcfg(opt_dir),
        kvc,
        lw.LayerwiseOffloadConfig(enable_sparse_load=True),
        {},
        attn_ls,
    )
    for ln, exp_d, exp_bus, exp_p in (
        ("layers.0.self_attn", 0, lw.SparseBusKind.SPARSE_LATE, p0),
        ("layers.1.self_attn", 0, lw.SparseBusKind.SPARSE_LATE, p1),
        ("layers.2.self_attn", 1, lw.SparseBusKind.SPARSE_EARLY, p1),
        ("layers.3.self_attn", 2, lw.SparseBusKind.SPARSE_EARLY, p1),
    ):
        b = topo.by_consumer[ln]
        assert (b.delta_units, b.bus_kind, b.producer_layer, b.semantics) == (
            exp_d,
            exp_bus,
            exp_p,
            lw.TopKIndexSemantics.TOKEN_ROW,
        )

    b_mod = "vllm.v1.attention.backends.mla."
    for sub_m, cls_n in (
        ("flashattn_mla_sparse", "FlashAttnMLASparseImpl"),
        ("flashattn_mla_sparse", "FlashAttnMLASparseFA4Impl"),
        ("flashinfer_mla_sparse", "FlashInferMLASparseImpl"),
        ("flashinfer_mla_sparse_sm90", "FlashInferMLASparseSM90Impl"),
        ("flashinfer_mla_sparse_sm120", "FlashInferMLASparseSM120Impl"),
    ):
        icls = type(cls_n, (), {"__module__": f"{b_mod}{sub_m}"})
        assert lw.is_layer_sparse_partial_certified(
            "l.0", SimpleNamespace(impl=icls())
        )[0]
        bad_i = icls()
        bad_i.is_nope_mla, bad_i.need_to_return_lse_for_decode = True, True
        assert not lw.is_layer_sparse_partial_certified(
            "l.0", SimpleNamespace(impl=bad_i)
        )[0]


@pytest.mark.cpu_test
def test_pr2_route_hit_ratio_piecewise_rules_and_pinned_ptr_isolation(
    tmp_path: Any, opt_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    sp_m = kvi.AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16, max_tp_shards=1
    )
    grp_m = lw_a.OffloadGroupLayout(0, 0, lw.OffloadGroupRole.MAIN, 16, True, 512, {})
    rs_min = lw.RouteSelector(
        lw.LayerwiseOffloadConfig(
            enable_sparse_load=True,
            sparse_min_history_tokens=16,
            sparse_min_hit_ratio=0.5,
        )
    )
    for h, q, ff in ((512, 3584, True), (3584, 512, False), (512, 512, False)):
        assert (
            rs_min.should_force_full(
                grp_m,
                history_tokens=h,
                query_tokens=q,
                added_pages=1,
                expected_pages=1,
                is_sparse_group=True,
            )
            is ff
        )

    rules = lw.parse_route_threshold_rules(
        [
            {"min_total_tokens": 0, "max_total_tokens": 2048, "force_full": True},
            {
                "min_total_tokens": 2049,
                "min_hit_ratio": 0.2,
                "max_hit_ratio": 0.6,
                "force_full": False,
            },
        ]
    )
    rs_rules = lw.RouteSelector(
        lw.LayerwiseOffloadConfig(
            enable_sparse_load=True,
            sparse_min_history_tokens=16,
            sparse_min_hit_ratio=0.5,
            sparse_route_rules=rules,
            sparse_auto_full_when_topk_covers_history=True,
        ),
        index_topk=256,
    )
    for h, q, ff in (
        (1024, 1024, True),
        (1024, 2048, False),
        (512, 4096, True),
        (256, 4096, True),
    ):
        assert (
            rs_rules.should_force_full(
                grp_m,
                history_tokens=h,
                query_tokens=q,
                added_pages=1,
                expected_pages=1,
                is_sparse_group=True,
            )
            is ff
        )

    rs_auto_off = lw.RouteSelector(
        lw.LayerwiseOffloadConfig(
            enable_sparse_load=True,
            sparse_min_history_tokens=16,
            sparse_route_rules=lw.parse_route_threshold_rules([{"force_full": False}]),
            sparse_auto_full_when_topk_covers_history=False,
        ),
        index_topk=256,
    )
    for h, q, ff in ((256, 4096, False), (0, 4096, True), (512, 0, False)):
        assert (
            rs_auto_off.should_force_full(
                grp_m,
                history_tokens=h,
                query_tokens=q,
                added_pages=1,
                expected_pages=1,
                is_sparse_group=True,
            )
            is ff
        )
    vc_r = _vcfg(
        opt_dir,
        extra={
            "enable_sparse_load": True,
            "sparse_min_history_tokens": 16,
            "sparse_min_hit_ratio": 0.3,
            "sparse_route_rules": [{"min_total_tokens": 2000, "force_full": True}],
        },
    )
    cfg_r = lw.LayerwiseOffloadConfig.from_vllm_config(vc_r)
    assert cfg_r.sparse_min_hit_ratio == 0.3 and len(cfg_r.sparse_route_rules) == 1
    assert not lw.RouteSelector(cfg_r).should_force_full(
        grp_m,
        history_tokens=300,
        query_tokens=700,
        added_pages=1,
        expected_pages=1,
        is_sparse_group=True,
    )

    with pytest.raises(ValueError):
        lw.RouteThresholdRule(min_total_tokens=True)  # type: ignore[arg-type]
    for bad_cfg in (
        {"sparse_min_hit_ratio": True},
        {"sparse_min_hit_ratio": float("nan")},
        {"sparse_min_hit_ratio": 1.2},
        {"sparse_route_rules": lw.RouteThresholdRule()},
    ):
        with pytest.raises(ValueError):
            lw.LayerwiseOffloadConfig(**bad_cfg)  # type: ignore[arg-type]
    for bad_r in (
        [{"unknown": 1}],
        [{"min_hit_ratio": True}],
        [{"min_hit_ratio": float("nan")}],
        [{"min_hit_ratio": -0.1}],
        [{"min_hit_ratio": 0.7, "max_hit_ratio": 0.3}],
        [{"min_total_tokens": 100, "max_total_tokens": 50}],
    ):
        with pytest.raises(ValueError):
            lw.parse_route_threshold_rules(bad_r)

    # Shared + private pinned_host_ptrs isolation using real host_registration_ranges.
    regs: list[Any] = []
    orig_sor = lw_a.SharedOffloadRegion

    def _cap_sor(*a: Any, **kw: Any) -> Any:
        r = orig_sor(*a, **kw)
        regs.append(r)
        return r

    monkeypatch.setattr(lw_a, "SharedOffloadRegion", _cap_sor)
    monkeypatch.setattr(lw_a, "PIN_MEMORY", True)
    monkeypatch.setattr(lw_a, "pin_tensor", lambda _t: None)
    monkeypatch.setattr(lw_a, "unpin_tensor", lambda _t: None)
    sp_p = kvi.AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16, max_tp_shards=8
    )
    kvc = as_single_stage(
        kvi.KVCacheConfig(
            4,
            [],
            [
                kvi.KVCacheGroup.from_layers(
                    {
                        "l.0.mla": kvi.KVCacheLayerConfig(
                            st_m.FullAttentionManager.config(), sp_m
                        )
                    }
                ),
                kvi.KVCacheGroup.from_layers(
                    {
                        "l.1.gqa": kvi.KVCacheLayerConfig(
                            st_m.FullAttentionManager.config(), sp_p
                        )
                    }
                ),
            ],
        )
    )
    ex = {
        "num_ddr_blocks": 2,
        "share_tp_replicated_ddr": True,
        "ddr_share_scope": "tp",
        "shm_path": str(tmp_path),
    }
    vc0 = _vcfg(opt_dir, extra=ex)
    cfg = lw.LayerwiseOffloadConfig.from_vllm_config(vc0)
    plan = lw_a.compute_ddr_sizing(vc0, kvc, cfg)
    b_bar, b1, b2, slots = (
        threading.Barrier(2, timeout=10.0),
        threading.Barrier(2, timeout=10.0),
        threading.Barrier(2, timeout=10.0),
        [None, None],
    )

    def _ctx(r: int) -> lw.TPSyncContext:
        def _ag(obj: Any) -> list[Any]:
            slots[r] = obj
            b1.wait()
            out = list(slots)
            b2.wait()
            return out

        return lw.TPSyncContext(r, 2, "p2", 0, 0, "h:1:1", lambda: b_bar.wait(), _ag)

    g_c = {
        "l.0.mla": torch.zeros((4, 2, 16, 16), dtype=torch.float16),
        "l.1.gqa": torch.zeros((4, 2, 16, 16), dtype=torch.float16),
    }
    with ThreadPoolExecutor(2) as pool:
        arenas = list(
            pool.map(lambda r: lw_a.DDRArena(plan, cfg, g_c, tp_sync=_ctx(r)), range(2))
        )
    try:
        for a in arenas:
            sh_p = a.layers["l.0.mla"].pinned_host_ptrs
            pr_p = a.layers["l.1.gqa"].pinned_host_ptrs
            assert sh_p and pr_p and sh_p != pr_p
            assert sh_p[0] == int(a._shared_backing_u8.data_ptr())  # type: ignore[union-attr]
            assert pr_p[0] == int(a._backing_u8.data_ptr())  # type: ignore[union-attr]
            assert set(sh_p).isdisjoint(pr_p)
    finally:
        for a in arenas:
            a.close()
    assert len(regs) == 2 and all(r is not None and r.mmap_obj is None for r in regs)
