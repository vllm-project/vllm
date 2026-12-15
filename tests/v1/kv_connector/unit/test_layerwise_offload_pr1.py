# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Concise parametrized CPU unit tests for PR-1 LayerwiseOffloadConnector."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import vllm.config as vc
import vllm.config.compilation as vcc
import vllm.config.vllm as vcv
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload as lw
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.builder as lw_b
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.config as lw_c
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.ddr_arena as lw_a
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.metadata as lw_m
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.mover as lw_mv
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.scheduler as lw_s
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.slot_gate as lw_g
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.worker as lw_w
import vllm.model_executor.layers.attention.kv_transfer_utils as ktu
import vllm.v1.core.kv_cache_utils as kvu
import vllm.v1.core.single_type_kv_cache_manager as st_m
import vllm.v1.kv_cache_interface as kvi
from tests.v1.kv_connector.unit.utils import as_single_stage, create_scheduler
from vllm import SamplingParams
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorRole,
    SupportsHMA,
)
from vllm.forward_context import ForwardContext
from vllm.model_executor.layers.attention.attention import Attention
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.utils.hashing import sha256
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request


@pytest.fixture(scope="module")
def opt_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    d = tmp_path_factory.mktemp("opt_tiny")
    raw = (
        '{"architectures":["OPTForCausalLM"],"model_type":"opt","hidden_size":64,'
        '"ffn_dim":128,"num_hidden_layers":2,"num_attention_heads":2,'
        '"word_embed_proj_dim":64,"vocab_size":1000,"max_position_embeddings":2048}'
    )
    (d / "config.json").write_text(raw, encoding="utf-8")
    return str(d)


def _vcfg(mdir: str, **o: Any) -> vc.VllmConfig:
    bs, mlen = o.get("bs", 16), o.get("mlen", 512)
    cc = vc.CacheConfig(block_size=bs, enable_prefix_caching=True)
    cc.kv_cache_layout = (o.get("layout") or KVCacheLayout.LBNHC).name
    mc = vc.ModelConfig(
        model=mdir,
        dtype=torch.float16,
        skip_tokenizer_init=True,
        enforce_eager=o.get("eager", True),
        max_model_len=mlen,
    )
    sc = vc.SchedulerConfig(
        max_num_seqs=8,
        max_num_batched_tokens=o.get("mbt", mlen),
        max_model_len=mlen,
        is_encoder_decoder=False,
        enable_chunked_prefill=True,
        async_scheduling=o.get("async_s", False),
    )
    ktc = o.get("ktc") or vc.KVTransferConfig(
        kv_connector="LayerwiseOffloadConnector",
        kv_role="kv_both",
        kv_connector_extra_config=dict(o.get("extra") or {}),
    )
    return vc.VllmConfig(
        model_config=mc,
        cache_config=cc,
        device_config=vc.DeviceConfig(device="cpu"),
        parallel_config=vc.ParallelConfig(tensor_parallel_size=o.get("ws", 1)),
        scheduler_config=sc,
        kv_transfer_config=ktc,
        compilation_config=o.get("comp") or vc.CompilationConfig(),
    )


def _sp(bs: int = 16, h: int = 2, d: int = 8) -> kvi.AttentionSpec:
    return kvi.AttentionSpec(
        block_size=bs, num_kv_heads=h, head_size=d, dtype=torch.float16
    )


def _kvc(groups: list[kvi.KVCacheGroup], nb: int = 8) -> kvi.KVCacheConfig:
    kvc = kvi.KVCacheConfig(num_blocks=nb, kv_cache_tensors=[], kv_cache_groups=groups)
    return as_single_stage(kvc)


def _grp(
    names: list[str], sp: Any, mcls: type = st_m.FullAttentionManager, **mkw: Any
) -> kvi.KVCacheGroup:
    role = mkw.pop("role", kvi.KVCacheGroupRole.DEFAULT)
    mc = mcls.config(**mkw)
    return kvi.KVCacheGroup.from_layers(
        {ln: kvi.KVCacheLayerConfig(mc, sp) for ln in names}, role=role
    )


def _req(rid: str, toks: list[int], *, bs: int = 16, **sk: Any) -> Request:
    sp = SamplingParams(max_tokens=sk.get("max_t", 1), min_tokens=sk.get("min_t", 0))
    return Request(
        request_id=rid,
        prompt_token_ids=toks,
        sampling_params=sp,
        pooling_params=None,
        block_hasher=kvu.get_request_block_hasher(bs, sha256),
    )


def _cout(cid: int) -> KVConnectorOutput:
    return KVConnectorOutput(
        kv_connector_worker_meta=lw_m.LayerwiseOffloadWorkerMetadata({cid: 1})
    )


def _ack(
    sched: Any, out: Any, rid: str, cid: int, sampled: list[list[int]] | None = None
) -> None:
    mro = ModelRunnerOutput([rid], sampled or [], kv_connector_output=_cout(cid))
    sched.update_from_output(out, mro)


def _mod(cls: type, **attrs: Any) -> Any:
    obj = object.__new__(cls)
    for k in (
        "hisparse_cache",
        "indexer",
        "kv_sharing_target_layer_name",
        "attn_backend",
        "impl",
    ):
        setattr(obj, k, None)
    for k in ("writes_shared_kv_cache", "kv_cache_update_bypass"):
        setattr(obj, k, False)
    for k, v in attrs.items():
        setattr(obj, k, v)
    return obj


@pytest.mark.cpu_test
def test_pr1_config_validation_and_vllm_post_init(
    opt_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cls = KVConnectorFactory.get_connector_class_by_name("LayerwiseOffloadConnector")
    assert cls is lw.LayerwiseOffloadConnector and issubclass(cls, SupportsHMA)
    assert cls.requires_split_kv_write_ops({})

    d_cfg = lw.LayerwiseOffloadConfig.from_vllm_config(_vcfg(opt_dir))
    assert d_cfg.num_layerwise_rooms == 3 and not d_cfg.any_layerwise_reuse
    c_gb = lw.LayerwiseOffloadConfig.from_vllm_config(
        _vcfg(opt_dir, extra={"ddr_capacity_gb": 0.5})
    )
    assert c_gb.ddr_capacity_bytes == int(0.5 * (1 << 30))

    sp = _sp()
    idx_r = kvi.KVCacheGroupRole.HISPARSE_INDEXER
    for args, expected_role in (
        (("l", sp, st_m.FullAttentionManager), lw.OffloadGroupRole.MAIN),
        (("l.k", sp, st_m.FullAttentionManager, idx_r), lw.OffloadGroupRole.INDEXER),
        (("l", sp, st_m.SlidingWindowManager), lw.OffloadGroupRole.SLIDING_WINDOW),
    ):
        assert lw.classify_layer_role(*args) == expected_role
    with pytest.raises(ValueError, match="CircularBufferManager"):
        lw.classify_layer_role("l", sp, st_m.CircularBufferManager)
    r_cfg = lw.LayerwiseOffloadConfig(
        enable_layerwise_reuse=True,
        enable_indexer_layerwise_reuse=True,
        enable_swa_layerwise_reuse=True,
        reload_chunk_history=True,
        strict_admission_backpressure=True,
    )
    assert d_cfg.rooms_for_role(lw.OffloadGroupRole.MAIN) is None
    for role in lw.OffloadGroupRole:
        assert r_cfg.rooms_for_role(role) == 3

    b_1 = dict(
        num_layerwise_rooms=1,
        num_indexer_rooms=1,
        num_swa_rooms=1,
        prefetch_window_layers=0,
        ddr_capacity_bytes=0,
        num_ddr_blocks=0,
        independent_layers=[-1],
    )
    b_2 = (
        {"enable_layerwise_reuse": True, "reload_chunk_history": False},
        {"reload_chunk_history": True, "strict_admission_backpressure": False},
    )
    for bad_ex in [*({k: v} for k, v in b_1.items()), *b_2]:
        with pytest.raises(ValueError):
            lw.LayerwiseOffloadConfig.from_vllm_config(_vcfg(opt_dir, extra=bad_ex))

    assert lw_c.is_cpu_attn_backend(
        "vllm.v1.attention.backends.cpu_attn.CPUAttentionBackend"
    )
    ns = SimpleNamespace

    def _chk(attr: str, val: Any) -> None:
        stub = ns(parallel_config=None, speculative_config=None, attention_config=None)
        setattr(stub, attr, val)
        with pytest.raises(ValueError):
            lw_c.validate_common_vllm_config(stub)  # type: ignore[arg-type]

    p0 = {
        "prefill_context_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "use_ubatching": False,
        "num_ubatches": 1,
        "world_size": 1,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "distributed_executor_backend": "mp",
    }
    s0 = {"method": None, "num_speculative_tokens": 0, "prefill_context_kv_only": False}
    ext = {"world_size": 2, "distributed_executor_backend": "external_launcher"}
    for ov in (
        {"prefill_context_parallel_size": 2},
        {"decode_context_parallel_size": 2},
        {"use_ubatching": True},
        ext,
    ):
        _chk("parallel_config", ns(**{**p0, **ov}))
    _chk(
        "speculative_config", ns(**{**s0, "method": "mtp", "num_speculative_tokens": 1})
    )
    _chk("speculative_config", ns(**{**s0, "prefill_context_kv_only": True}))
    _chk(
        "attention_config",
        ns(hisparse_config=object(), backend=None, backend_per_kind={}),
    )
    _chk("attention_config", vc.AttentionConfig(backend="CPU_ATTN"))
    _chk(
        "attention_config",
        vc.AttentionConfig(backend_per_kind={"full_attention": "CPU_ATTN"}),
    )

    lw_e = {"kv_connector": "LayerwiseOffloadConnector", "kv_role": "kv_both"}
    for sib in (
        "MultiConnector",
        "LayerwiseOffloadConnector",
        "SharedStorageConnector",
        "ExampleConnector",
    ):
        conns = [{"kv_connector": sib, "kv_role": "kv_both"}]
        if sib != "MultiConnector":
            conns = [lw_e, conns[0]]
        ktc_m = vc.KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"connectors": conns},
        )
        with pytest.raises(ValueError):
            lw.LayerwiseOffloadConfig.from_vllm_config(_vcfg(opt_dir, ktc=ktc_m))

    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
    monkeypatch.setattr(vcv.current_platform, "support_static_graph_mode", lambda: True)
    pc_kw = dict.fromkeys(
        (
            "fuse_attn_quant",
            "fuse_rope_kvcache_cat_mla",
            "fuse_rope_kvcache",
            "fuse_qk_norm_rope_kvcache",
        ),
        True,
    )
    comp = vc.CompilationConfig(
        cudagraph_mode=vc.CUDAGraphMode.FULL_DECODE_ONLY,
        use_inductor_graph_partition=True,
        pass_config=vcc.PassConfig(**pc_kw),
    )
    cc_c = _vcfg(opt_dir, eager=False, comp=comp).compilation_config
    pc = cc_c.pass_config
    assert cc_c.cudagraph_mode == vc.CUDAGraphMode.PIECEWISE
    assert not cc_c.use_breakable_cudagraph and not cc_c.use_inductor_graph_partition
    assert not (pc.fuse_attn_quant or pc.fuse_rope_kvcache_cat_mla)
    assert not (pc.fuse_rope_kvcache or pc.fuse_qk_norm_rope_kvcache)


@pytest.mark.cpu_test
@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.BLHNC])
def test_pr1_builder_coloring_yoco_and_hma(opt_dir: str, layout: KVCacheLayout) -> None:
    with pytest.raises(ValueError, match="target_rooms"):
        lw.color_rotated_layers(["layers.0.self_attn"], target_rooms=1)

    n_rooms, l2r = lw.color_rotated_layers(
        [f"layers.{i}.self_attn" for i in range(6)],
        target_rooms=3,
        independent_layers=(0, 5),
        shared_kv_layers={"layers.4.self_attn": "layers.1.self_attn"},
    )
    assert l2r["layers.0.self_attn"] == 0 and l2r["layers.5.self_attn"] == 1
    r1, r2, r3 = (l2r[f"layers.{i}.self_attn"] for i in (1, 2, 3))
    assert n_rooms == 5 and r1 not in {r2, r3}

    t1, t2 = torch.zeros(4, dtype=torch.float16), torch.zeros(4, dtype=torch.float16)
    with pytest.raises(ValueError, match="contradicts bound tensors"):
        lw_b.resolve_shared_kv_layers(
            _vcfg(opt_dir),
            lw.LayerwiseOffloadConfig(
                kv_sharing_map={"layers.2.self_attn": "layers.0.self_attn"}
            ),
            kv_caches={"layers.2.self_attn": t1, "layers.0.self_attn": t2},
            attn_layers={},
        )

    ex = dict(enable_layerwise_reuse=True, num_layerwise_rooms=2, num_ddr_blocks=32)
    vcfg = _vcfg(opt_dir, mlen=128, layout=layout, extra=ex)
    vcfg.scheduler_config.disable_hybrid_kv_cache_manager = False
    builder = lw.LayerwiseKVCacheConfigBuilder()
    f_cfg, swa_cfg, sp = (
        st_m.FullAttentionManager.config(),
        st_m.SlidingWindowManager.config(sliding_window=32),
        _sp(16),
    )
    lcfgs = {
        f"layers.{i}.self_attn": kvi.KVCacheLayerConfig(f_cfg if i < 4 else swa_cfg, sp)
        for i in range(8)
    }
    groups = builder.get_kv_cache_groups(vcfg, lcfgs)
    assert len(groups) == 2
    m_sp = kvi.MambaSpec(shapes=((32, 32),), dtypes=(torch.float16,), block_size=16)
    m_cfg = st_m.MambaManager.config()
    m_lcfgs = {
        f"layers.{i}.{'mamba' if i >= 4 else 'self_attn'}": kvi.KVCacheLayerConfig(
            m_cfg if i >= 4 else f_cfg, m_sp if i >= 4 else sp
        )
        for i in range(8)
    }
    assert len(builder.get_kv_cache_groups(vcfg, m_lcfgs)) > 2
    kv_cfg = builder.get_kv_cache_config_from_groups(vcfg, groups, num_blocks=4)
    kv_cfg.hash_block_size = 8
    sched = lw_s.LayerwiseOffloadScheduler(
        vcfg, kv_cfg, lw.LayerwiseOffloadConfig.from_vllm_config(vcfg)
    )
    assert sched.hash_block_size == 8 and len(kv_cfg.kv_cache_tensors) > 0

    for bad_grps, msg in (
        ([_grp(["l.c"], sp, st_m.CircularBufferManager)], "CircularBufferManager"),
        ([replace(groups[0], host_resident=True)], "host_resident"),
    ):
        with pytest.raises(ValueError, match=msg):
            builder.get_kv_cache_config_from_groups(vcfg, bad_grps, num_blocks=4)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "kind", ["2d", "3d_mla", "4d_split", "5d", "packed_indexer_fp8"]
)
def test_pr1_ddr_arena_and_mover_layouts(
    opt_dir: str, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lw_a, "PIN_MEMORY", False)
    bs, nb, heads = 16, 4, 2
    ex = {"ddr_capacity_bytes": 4 * (1 << 20), "num_ddr_blocks": None}
    vcfg = _vcfg(opt_dir, bs=bs, extra=ex)
    cfg = lw.LayerwiseOffloadConfig.from_vllm_config(vcfg)
    is_idx = kind == "packed_indexer_fp8"
    lname = "layers.0.indexer.k_cache" if is_idx else "layers.0.self_attn"
    if kind == "3d_mla":
        sp: kvi.AttentionSpec = kvi.MLAAttentionSpec(
            block_size=bs, num_kv_heads=1, head_size=8, dtype=torch.float16
        )
        gpu_kv = torch.arange(nb * bs * 8, dtype=torch.float16).view(nb, bs, 8)
    elif is_idx:
        sp = kvi.MLAAttentionSpec(
            block_size=bs, num_kv_heads=1, head_size=132, dtype=torch.uint8
        )
        gpu_kv = torch.randint(1, 250, (nb * 2, 1, 8, 132), dtype=torch.uint8)
    else:
        sp = _sp(bs, heads, 8)
        if kind == "2d":
            gpu_kv = torch.randint(1, 250, (nb, sp.page_size_bytes), dtype=torch.uint8)
        elif kind == "4d_split":
            gpu_kv = torch.arange(nb * 2 * heads * 8 * 16, dtype=torch.float16)
            gpu_kv = gpu_kv.view(nb * 2, heads, 8, 16)
        else:
            gpu_kv = torch.arange(2 * nb * heads * bs * 8, dtype=torch.float16)
            gpu_kv = gpu_kv.view(2, nb, heads, bs, 8)

    idx_r = kvi.KVCacheGroupRole.HISPARSE_INDEXER
    role = idx_r if is_idx else kvi.KVCacheGroupRole.DEFAULT
    st = kvi.KVCacheStage(bytes_per_block=sp.page_size_bytes, layers=frozenset({lname}))
    kv_cfg = kvi.KVCacheConfig(nb, [], [_grp([lname], sp, role=role)], [st])
    sizing = lw_a.compute_ddr_sizing(vcfg, kv_cfg, cfg, stage_layers=frozenset({lname}))
    assert (
        sizing.num_ddr_blocks
        == lw_a.compute_ddr_sizing(vcfg, kv_cfg, cfg).num_ddr_blocks
    )
    live_kv = (
        torch.empty((nb * 2, heads, 8, 16), dtype=torch.float16)
        if kind == "4d_split"
        else None
    )
    orig = gpu_kv.clone()
    arena = lw_a.DDRArena(sizing, cfg, {lname: gpu_kv})
    mover = lw_mv.LayerBatchMover(torch.device("cpu"))
    bglv = lw_mv.build_gpu_layer_view
    try:
        view = bglv(gpu_kv, arena.layers[lname], live_kv=live_kv)
        ev_d2h = mover.launch_blocks_transfer(view, [1, 2], [0, 3], is_h2d=False)
        assert ev_d2h is not None and mover.total_d2h_bytes > 0
        gpu_kv.zero_()
        ev_h2d = mover.launch_blocks_transfer(
            view, [0, 3], [1, 2], is_h2d=True, urgent=True, wait_events=(ev_d2h,)
        )
        assert ev_h2d is not None and mover.total_h2d_bytes > 0

        if is_idx:
            assert len(view.planes) == 4 and torch.equal(gpu_kv[2:6], orig[2:6])
            gpu_kv.zero_()
            mover.launch_state_range_transfer(view, [(3, 2, 0, 10)], is_h2d=True)
            assert torch.equal(gpu_kv[4], orig[4])
            # Partial tail of sub-block 5 checks K [0:256] and scale [1024:1032] planes.
            sub5, o5 = gpu_kv[5].view(-1), orig[5].view(-1)
            assert torch.equal(sub5[:256], o5[:256])
            assert torch.equal(sub5[1024:1032], o5[1024:1032])
            assert torch.count_nonzero(sub5[256:1024]) == 0
            assert torch.count_nonzero(sub5[1032:]) == 0
            blhnc_kv = torch.zeros((nb, 1, 16, 132), dtype=torch.uint8)
            v_live = bglv(
                blhnc_kv, arena.layers[lname], live_kv=torch.empty_like(gpu_kv)
            )
            assert len(v_live.planes) == 4
        elif kind == "5d":
            assert torch.equal(gpu_kv[:, 1:3], orig[:, 1:3])
        elif kind == "4d_split":
            assert torch.equal(gpu_kv[2:6], orig[2:6])
            eq_kc = _kvc([_grp([lname], _sp(4, h=4, d=8))], nb=2)
            eq_t = torch.zeros((2, 4, 4, 16), dtype=torch.float16)
            eq_ar = lw_a.DDRArena(
                lw_a.compute_ddr_sizing(vcfg, eq_kc, cfg), cfg, {lname: eq_t}
            )
            try:
                hm = bglv(eq_t, eq_ar.layers[lname], token_major=False).planes[0]
                tm = bglv(eq_t, eq_ar.layers[lname], token_major=True).planes[0]
                assert hm.gpu_view_4d.stride(1) > hm.gpu_view_4d.stride(2)
                assert tm.gpu_view_4d.stride(1) < tm.gpu_view_4d.stride(2)
            finally:
                eq_ar.close()
        else:
            assert torch.equal(gpu_kv[1:3], orig[1:3])

        bad_ev = lw_mv.StreamHandle("t", torch.device("cpu"), None).record_event("x")
        bad_ev.recorded_seq = -1
        with pytest.raises(AssertionError, match="before record"):
            mover.current_compute_stream().wait_event(bad_ev)
    finally:
        arena.close()
        assert not arena.layers


@pytest.mark.cpu_test
def test_pr1_sizing_backpressure_and_mamba_guard(opt_dir: str) -> None:
    ex = {
        "reload_chunk_history": True,
        "strict_admission_backpressure": True,
        "num_ddr_blocks": 4,
    }
    vcfg = _vcfg(opt_dir, mlen=128, extra=ex)
    m_sp = kvi.MambaSpec(shapes=((2, 4),), dtypes=(torch.float16,), block_size=16)
    kv_cfg = _kvc([_grp(["l.0"], _sp(16)), _grp(["l.m"], m_sp, st_m.MambaManager)], 4)
    cfg = lw.LayerwiseOffloadConfig.from_vllm_config(vcfg)
    with pytest.raises(ValueError, match="DDR blocks"):
        lw_a.compute_ddr_sizing(vcfg, kv_cfg, cfg)
    sizing = lw_a.compute_ddr_sizing(vcfg, kv_cfg, replace(cfg, num_ddr_blocks=10))
    assert sizing.has_unoffloaded_mamba is True and len(sizing.groups) == 1


@pytest.mark.cpu_test
def test_pr1_slot_gate_and_worker_lifecycle(
    opt_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lw_a, "PIN_MEMORY", False)
    s = lw_mv.StreamHandle("test", torch.device("cpu"), None)
    e_a0, e_d0, e_y = s.record_event("a0"), s.record_event("d0"), s.record_event("y")
    gate = lw_g.RoomSlotGate(
        [["l.0"], ["l.1"], ["l.2"]],
        {"l.0": (0, 0), "l.1": (0, 1), "l.2": (0, 0)},
        prefetch_window_layers=1,
        shared_consumers_by_target={"l.0": ["l.1"]},
    )
    exp_p = [("l.0",), ("l.1",)]
    gate.reset_step()
    assert [a.layer_names for a in gate.initial_prefetch_actions()] == exp_p
    with pytest.raises(RuntimeError, match="Room"):
        gate.get_write_wait_events("l.2")
    assert (
        gate.mark_layer_d2h_done("l.0", e_d0)
        == []
        == gate.mark_layer_attn_done("l.0", e_a0)
    )
    acts = gate.mark_layer_attn_done("l.1", e_y)
    assert len(acts) == 1 and acts[0].layer_names == ("l.2",)
    assert acts[0].h2d_wait_events == (e_a0, e_y, e_d0)

    sw = lw_g.SlidingWindowSlotGate([["l.0"], ["l.1"], ["l.2"]], 2)
    sw.reset_step()
    assert [a.layer_names for a in sw.initial_prefetch_actions()] == exp_p
    assert sw.mark_layer_attn_done("l.0", e_a0)[0].layer_names == ("l.2",)

    bs, nb = 16, 4
    ex = dict(
        enable_layerwise_reuse=True,
        num_layerwise_rooms=2,
        num_ddr_blocks=8,
        prefetch_window_layers=1,
    )
    vcfg = _vcfg(opt_dir, bs=bs, mlen=128, extra=ex)
    layers = ["layers.0.self_attn", "layers.1.self_attn", "layers.2.self_attn"]
    kc_w = _kvc([_grp(layers, _sp(bs))], nb=nb)
    cfg_w = lw.LayerwiseOffloadConfig.from_vllm_config(vcfg)
    w = lw_w.LayerwiseOffloadWorker(vcfg, kc_w, cfg_w)
    w.register_kv_caches({})
    md0 = lw_m.LayerwiseOffloadMetadata(
        0, group_saves={0: lw_m.GroupSavePlan(0, [0], [1], commit_id=99)}
    )
    w.bind_connector_metadata(md0)
    w.wait_for_save()
    w.clear_connector_metadata()
    wm0 = w.build_connector_worker_meta()
    assert wm0 is not None and wm0.completed_commits == {99: 1}
    w.restore_kv_caches()

    # AttentionSpec(bs=16, heads=2, hdim=8) => 16 states x 32B => [nb, 2, 16, 16] fp16.
    caches = {
        ln: torch.arange(nb * 2 * bs * 16, dtype=torch.float16).view(nb, 2, bs, 16)
        for ln in layers
    }
    w.register_kv_caches(caches)
    assert w.arena is not None and w.slot_gate is not None
    for ln in layers:
        w.arena.layers[ln].view_4d[0].fill_(42)

    md1 = lw_m.LayerwiseOffloadMetadata(
        step_seq=1,
        group_loads={0: lw_m.GroupLoadPlan(0, [0], [2], [(0, 1, 0, 8)])},
        group_saves={0: lw_m.GroupSavePlan(0, [2], [1], commit_id=7)},
    )
    w.bind_connector_metadata(md1)
    assert w._prefetched_layers
    w.start_load_kv(ForwardContext({}, {}, {}))
    for ln in layers:
        w.wait_for_layer_write(ln)
        w.save_kv_layer_write(ln, caches[ln], None)  # type: ignore[arg-type]
        w.wait_for_layer_load(ln)
        w.save_kv_layer(ln, caches[ln], None)  # type: ignore[arg-type]
    w.wait_for_save()
    w.clear_connector_metadata()
    wm = w.build_connector_worker_meta()
    assert wm is not None and wm.completed_commits == {7: 1}
    l0 = layers[0]
    assert torch.all(caches[l0][2].view(torch.uint8) == 42)
    assert torch.all(caches[l0][1, :, :8].view(torch.uint8) == 42)
    assert w._last_step_h2d_events and w._last_step_d2h_event is not None

    conn_w = lw.LayerwiseOffloadConnector(vcfg, KVConnectorRole.WORKER, kc_w)
    conn_w.worker_handler = w
    sm_slot = SimpleNamespace(slot_mapping=torch.zeros(1))
    fc_idx = ForwardContext({}, {l0: sm_slot, "l.idx": sm_slot}, {})
    calls: list[str] = []
    hk = [
        "wait_for_layer_write",
        "save_kv_layer_write",
        "wait_for_layer_load",
        "save_kv_layer",
    ]
    for n in hk:
        monkeypatch.setattr(conn_w, n, lambda *a, _n=n: calls.append(_n))
    for fn in (
        "has_kv_transfer_group",
        "is_v1_kv_transfer_group",
        "is_forward_context_available",
    ):
        monkeypatch.setattr(ktu, fn, lambda: True)
    monkeypatch.setattr(ktu, "get_forward_context", lambda: fc_idx)
    conn_w.bind_connector_metadata(md1)
    ns_k = SimpleNamespace
    spy = ns_k(
        has_connector_metadata=lambda: True,
        supports_indexer_kv_hooks=False,
        supports_split_kv_write_hook=True,
        **{n: (lambda *a: calls.append("no")) for n in hk},
    )
    for allow in (False, True):
        calls.clear()
        monkeypatch.setattr(
            ktu, "get_kv_transfer_group", lambda _a=allow: conn_w if _a else spy
        )
        ktu.maybe_wait_kv_layer_write(l0, indexer_only=True)
        ktu.maybe_save_kv_layer_write(l0, caches[l0], indexer_only=True)
        ktu.maybe_wait_kv_layer_load(l0, indexer_only=True)
        ktu.maybe_save_kv_layer(l0, caches[l0], indexer_only=True)
        assert calls == (hk if allow else [])
    conn_w.clear_connector_metadata()
    calls.clear()
    c_yes = ns_k(
        supports_indexer_kv_hooks=True,
        wait_for_layer_load=lambda ln: calls.append(f"sub:{ln}"),
    )
    mc = ns_k(
        has_connector_metadata=lambda: True,
        supports_indexer_kv_hooks=True,
        sub_connectors=[c_yes, spy],
    )
    monkeypatch.setattr(ktu, "get_kv_transfer_group", lambda: mc)
    ktu.maybe_wait_kv_layer_load("l.idx", indexer_only=True)
    assert calls == ["sub:l.idx"]

    md2 = lw_m.LayerwiseOffloadMetadata(
        step_seq=2, group_saves={0: lw_m.GroupSavePlan(0, [1], [2], commit_id=8)}
    )
    w.bind_connector_metadata(md2)
    assert w._fenced_prev_d2h_on_compute and w._fenced_prev_h2d_on_compute
    w.wait_for_layer_write(layers[0])
    w.save_kv_layer(layers[0], caches[layers[0]], None)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="Missing executed D2H save"):
        w.wait_for_save()
    w.clear_connector_metadata()

    w.unregister_kv_caches()
    w.bind_connector_metadata(md2)
    with pytest.raises(RuntimeError, match="unregistered"):
        w.wait_for_save()
    w.clear_connector_metadata()
    w.restore_kv_caches()
    assert w.layer_views and w.slot_gate is not None
    w.shutdown()
    assert w.arena is None


@pytest.mark.cpu_test
def test_pr1_scheduler_cow_history_async_and_multiworker_commits(opt_dir: str) -> None:
    kvu.init_none_hash(sha256)
    bs = 16
    ex = {"enable_layerwise_reuse": True, "num_layerwise_rooms": 2, "num_ddr_blocks": 8}
    vcfg = _vcfg(opt_dir, bs=bs, mlen=128, mbt=10, ws=2, async_s=True, extra=ex)
    kv_c = _kvc([_grp(["layers.0.self_attn"], _sp(bs))], nb=8)
    sched = create_scheduler(vcfg, num_blocks=8, kv_cache_config=kv_c)
    conn = sched.connector
    assert isinstance(conn, lw.LayerwiseOffloadConnector) and conn.scheduler_manager
    sm = conn.scheduler_manager

    req_f = SimpleNamespace(
        num_computed_tokens=20,
        num_in_flight_tokens=5,
        num_stale_output_tokens=2,
        num_output_placeholders=1,
    )
    assert lw_s.compute_confirmed_kv_frontier(req_f) == 17
    assert lw_s.compute_confirmed_kv_frontier(req_f, base_tokens=16) == 13

    toks = list(range(100, 116))
    req = _req("r_cow", toks, bs=bs, max_t=2)
    sched.add_request(req)

    out1 = sched.schedule()
    m1 = out1.kv_connector_metadata
    assert isinstance(m1, lw_m.LayerwiseOffloadMetadata)
    assert m1.group_saves[0].partial_d2h_token_ranges
    slots0 = sm._req_states["r_cow"].blocks_by_cpu_group[0]
    slot0, cid1 = slots0[0].cpu_block.block_id, m1.group_saves[0].commit_id
    _ack(sched, out1, "r_cow", cid1)
    assert sm._commit_worker_counts[cid1] == 1

    out2 = sched.schedule()
    m2 = out2.kv_connector_metadata
    assert isinstance(m2, lw_m.LayerwiseOffloadMetadata)
    p_h2d = m2.group_loads[0].partial_h2d_token_ranges
    assert len(p_h2d) == 1 and p_h2d[0][0] == slot0 - 1 and p_h2d[0][2:] == (0, 10)
    assert slots0[0].cpu_block.block_id == slot0
    cid2 = m2.group_saves[0].commit_id
    _ack(sched, out2, "r_cow", cid2, sampled=[[200]])
    cb0 = slots0[0].cpu_block
    assert cb0.block_hash is None
    for cid in (cid1, cid2):
        sm.update_connector_output(_cout(cid))
    assert cb0.block_hash == kvu.make_block_hash_with_group_id(req.block_hashes[0], 0)
    assert not sm._can_extend_slot_in_place(slots0[0], bs)

    req.num_computed_tokens = 16
    assert conn.request_finished(req, []) == (False, None)
    sched.kv_cache_manager.free(req)
    assert sched.kv_cache_manager.block_pool.reset_prefix_cache() is True
    probe = _req("r_probe", toks + [999], bs=bs)
    assert conn.get_num_new_matched_tokens(probe, 0) == (16, False)
    conn.request_finished(probe, [])
    assert conn.reset_cache() is True


@pytest.mark.cpu_test
def test_pr1_scheduler_rewind_clip_backpressure_hma_and_mamba(opt_dir: str) -> None:
    kvu.init_none_hash(sha256)
    bs = 16
    ex = {"enable_layerwise_reuse": True, "num_layerwise_rooms": 2, "num_ddr_blocks": 4}
    vcfg = _vcfg(opt_dir, bs=bs, mlen=64, extra=ex)
    kv_c = _kvc([_grp(["layers.0.self_attn"], _sp(bs))], nb=6)
    sched = create_scheduler(vcfg, num_blocks=6, kv_cache_config=kv_c)
    conn = sched.connector
    assert isinstance(conn, lw.LayerwiseOffloadConnector) and conn.scheduler_manager
    sm = conn.scheduler_manager

    r_rw = _req("r_rw", list(range(10, 27)), bs=bs)
    sched.add_request(r_rw)
    out_rw = sched.schedule()
    assert isinstance(out_rw.kv_connector_metadata, lw_m.LayerwiseOffloadMetadata)
    cid_rw = out_rw.kv_connector_metadata.group_saves[0].commit_id
    sched.kv_cache_manager.free(r_rw)
    sm.update_connector_output(_cout(cid_rw))
    assert all(b.block_hash is None for b in sm.cpu_block_pool.blocks)
    assert conn.request_finished(r_rw, []) == (False, None) and conn.reset_cache()

    r_full = _req("r_full", list(range(200, 233)), bs=bs)
    sched.add_request(r_full)
    out_f = sched.schedule()
    assert isinstance(out_f.kv_connector_metadata, lw_m.LayerwiseOffloadMetadata)
    cid_f = out_f.kv_connector_metadata.group_saves[0].commit_id

    with pytest.raises(ValueError, match="DDR limit"):
        sm._enforce_request_ddr_bounds(_req("r_long", list(range(500, 565)), bs=bs))
    r_cap = _req("r_cap", list(range(400, 449)), bs=bs, max_t=50, min_t=40)
    sm.on_new_request(r_cap)
    assert r_cap.max_tokens == 16 and r_cap.sampling_params.min_tokens == 16

    free_held = sm.cpu_block_pool.get_num_free_blocks()
    sm.update_connector_output(_cout(cid_f))
    assert conn.request_finished(r_full, []) == (False, None)
    sched.kv_cache_manager.free(r_full)
    assert sched.kv_cache_manager.block_pool.reset_prefix_cache() is True
    assert free_held < sm.cpu_block_pool.get_num_free_blocks()

    probe2 = _req("r_clip", list(range(200, 233)), bs=bs)
    assert conn.get_num_new_matched_tokens(probe2, 0) == (32, False)
    free_pin = sm.cpu_block_pool.get_num_free_blocks()
    for tok, f_exp in ((16, free_pin + 1), (0, free_pin + 2)):
        assert sm._reconcile_pending_hit_for_alloc(probe2, tok)
        assert sm.cpu_block_pool.get_num_free_blocks() == f_exp

    # Pin 2 DDR blocks via live req -> 2 free < 3 needed -> admission backpressure.
    r_hold = _req("r_hold", list(range(600, 625)), bs=bs)
    sched.add_request(r_hold)
    sched.schedule()
    assert sm.cpu_block_pool.get_num_free_blocks() == 2
    r_big = _req("r_big", list(range(300, 349)), bs=bs)
    assert sched.kv_cache_manager.allocate_slots(r_big, 48) is None
    assert conn.has_pending_block_frees() and conn.has_pending_push_work()
    assert not conn.reset_cache()

    v_hma = _vcfg(opt_dir, mlen=128, extra={**ex, "num_ddr_blocks": 16})
    lw_h = lw.LayerwiseOffloadConfig.from_vllm_config(v_hma)
    sp16, sp32 = _sp(16), _sp(32)
    g0 = _grp(["l.0"], sp16)
    chunk_g = _grp(
        ["l.1"], sp32, st_m.ChunkedLocalAttentionManager, attention_chunk_size=64
    )
    sm_hma = lw_s.LayerwiseOffloadScheduler(v_hma, _kvc([g0, chunk_g]), lw_h)
    assert sm_hma.cpu_sched_block_size == 32
    assert sm_hma.get_num_new_matched_tokens(probe2, 16) == (0, False)

    m_sp = kvi.MambaSpec(shapes=((2, 4),), dtypes=(torch.float16,), block_size=16)
    sm_m = lw_s.LayerwiseOffloadScheduler(
        v_hma, _kvc([g0, _grp(["l.m"], m_sp, st_m.MambaManager)]), lw_h
    )
    assert sm_m.sizing.has_unoffloaded_mamba is True
    assert sm_m.get_num_new_matched_tokens(probe2, 0) == (0, False)

    swa_br = _grp(
        ["l.0"], sp16, st_m.SlidingWindowManager, sliding_window=32, bounded_replay=True
    )
    sm_br = lw_s.LayerwiseOffloadScheduler(v_hma, _kvc([swa_br]), lw_h)
    assert not sm_br._has_prefix_lookup
    assert sm_br.get_num_new_matched_tokens(probe2, 0) == (0, False)

    # SWA eviction releases DDR slots & async_scheduling backpressures while in flight.
    v_as = _vcfg(
        opt_dir, bs=bs, mlen=65, mbt=16, async_s=True, extra={**ex, "num_ddr_blocks": 4}
    )
    swa_g = _grp(
        ["layers.0.self_attn"], sp16, st_m.SlidingWindowManager, sliding_window=16
    )
    sc_as = create_scheduler(v_as, num_blocks=6, kv_cache_config=_kvc([swa_g], nb=6))
    sm_as = sc_as.connector.scheduler_manager  # type: ignore[union-attr]
    pin_b = sm_as.cpu_block_pool.get_new_blocks(1)
    r_as = _req("r_as", list(range(64)), bs=bs)
    sc_as.add_request(r_as)
    o1 = sc_as.schedule()
    _ack(sc_as, o1, "r_as", o1.kv_connector_metadata.group_saves[0].commit_id)  # type: ignore[union-attr]
    o2, o3 = sc_as.schedule(), sc_as.schedule()
    assert (
        r_as.num_in_flight_tokens == 32
        and sm_as.cpu_block_pool.get_num_free_blocks() == 0
    )
    assert sc_as.schedule().total_num_scheduled_tokens == 0
    _ack(sc_as, o2, "r_as", o2.kv_connector_metadata.group_saves[0].commit_id)  # type: ignore[union-attr]
    _ack(sc_as, o3, "r_as", o3.kv_connector_metadata.group_saves[0].commit_id)  # type: ignore[union-attr]
    assert sc_as.schedule().total_num_scheduled_tokens == 16
    assert 0 not in sm_as._req_states["r_as"].blocks_by_cpu_group[0]
    sm_as.cpu_block_pool.free_blocks(pin_b)
    assert sm_as.cpu_block_pool.get_num_free_blocks() >= 2


@pytest.mark.cpu_test
def test_pr1_dense_certification_fail_closed(opt_dir: str) -> None:
    ns = SimpleNamespace
    ok_b = ns(
        forward_includes_kv_cache_update=False,
        get_name=lambda: "FLASH_ATTN",
        supports_kv_connector=lambda: True,
    )
    ok_attn, ok_mla = _mod(Attention, attn_backend=ok_b, impl=ns()), _mod(MLAAttention)
    assert lw.is_layer_dense_certified("l.0", ok_attn)[0]
    assert lw.is_layer_dense_certified("l.1", ok_mla)[0]

    req_ops = [
        "vllm::unified_kv_cache_update",
        "vllm::unified_mla_kv_cache_update",
        "vllm::unified_attention_with_output",
        "vllm::unified_mla_attention_with_output",
    ]
    pc_off = vcc.PassConfig(
        fuse_attn_quant=False,
        fuse_rope_kvcache_cat_mla=False,
        fuse_rope_kvcache=False,
        fuse_qk_norm_rope_kvcache=False,
    )
    comp_pw = vc.CompilationConfig(
        cudagraph_mode=vc.CUDAGraphMode.PIECEWISE,
        splitting_ops=req_ops,
        use_inductor_graph_partition=False,
        pass_config=pc_off,
    )
    lw.certify_dense_layerwise_execution(
        _vcfg(opt_dir, eager=False, comp=comp_pw), {"l.0": ok_attn, "l.1": ok_mla}
    )

    class _OverA(Attention):
        def forward(self, *a: Any, **kw: Any) -> Any:
            return a

    class _CertCPUA(Attention):
        _layerwise_dense_certified_cls_ = True

    class _OverM(MLAAttention):
        def forward(self, *a: Any, **kw: Any) -> Any:
            return a

    sh = {"kv_sharing_target_layer_name": "l.0", "writes_shared_kv_cache": True}
    b_upd = ns(forward_includes_kv_cache_update=True, get_name=lambda: "FLASH_ATTN")
    b_nokv = ns(get_name=lambda: "FLASH_ATTN", supports_kv_connector=lambda: False)
    for mod in (
        _mod(_OverA, attn_backend=ok_b),
        _mod(Attention, attn_backend=ok_b, kv_cache_update_bypass=True),
        _mod(Attention, attn_backend=ok_b, **sh),
        _mod(Attention, attn_backend=b_upd),
        _mod(Attention, attn_backend=b_nokv),
        _mod(_CertCPUA, attn_backend=ns(get_name=lambda: "CPU_ATTN")),
        _mod(Attention, attn_backend=ok_b, impl=ns(_soa_store=True)),
        _mod(Attention, attn_backend=ok_b, impl=ns(_shuffle_kv_layout=True)),
        _mod(_OverM),
        _mod(MLAAttention, hisparse_cache=object()),
        _mod(MLAAttention, **sh),
        _mod(MLAAttention, indexer=ns()),
        ns(unexpected=True),
    ):
        assert not lw.is_layer_dense_certified("l.bad", mod)[0]
        with pytest.raises(ValueError, match="Uncertified"):
            lw.certify_dense_layerwise_execution(_vcfg(opt_dir), {"l.bad": mod})

    bv = {"parallel_config": None, "speculative_config": None, "attention_config": None}
    c_ops = ns(
        pass_config=vcc.PassConfig(fuse_attn_quant=False),
        cudagraph_mode=vc.CUDAGraphMode.PIECEWISE,
        use_breakable_cudagraph=False,
        use_inductor_graph_partition=False,
        splitting_ops=req_ops[:1],
    )
    c_mode = ns(
        pass_config=vcc.PassConfig(),
        cudagraph_mode=vc.CUDAGraphMode.FULL,
        use_breakable_cudagraph=False,
        use_inductor_graph_partition=False,
        splitting_ops=None,
    )
    for cs, msg in ((c_ops, "splitting_ops"), (c_mode, "PIECEWISE")):
        with pytest.raises(ValueError, match=msg):
            lw.certify_dense_layerwise_execution(
                ns(**bv, compilation_config=cs),
                {"l.0": ok_attn},  # type: ignore[arg-type]
            )


@pytest.mark.cpu_test
def test_pr1_glm52_dense_cert_cudagraph_and_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm.models.deepseek_v32.attention as ds_attn
    from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache

    def _ds(cls: type, **kw: Any) -> Any:
        o = _mod(cls)
        torch.nn.Module.__init__(o)
        for k, v in kw.items():
            setattr(o, k, v)
        return o

    ns = SimpleNamespace
    monkeypatch.setattr(vcv.current_platform, "is_cuda", lambda: True)
    l_idx, l_mla = "l.0.idx.k_cache", "l.0.self_attn"
    kv_t, idx_t, slots = torch.zeros(2), torch.zeros(2), torch.tensor([0])
    idx_c = object.__new__(DeepseekV32IndexerCache)
    idx_op = ns(topk_backend="flashmla", logits_dtype=torch.float32)
    idx_w = _ds(
        ds_attn.DeepseekV32Indexer,
        k_cache=ns(prefix=l_idx, kv_cache=idx_t),
        quant_block_size=128,
        scale_fmt="ue8m0",
        topk_tokens=4,
        head_dim=8,
        max_model_len=64,
        max_total_seq_len=64,
        indexer_op=idx_op,
    )
    pc_kw = {"decode_context_parallel_size": 1, "cp_kv_cache_interleave_size": 1}
    ds_lead = _ds(
        ds_attn.DeepseekV32Attention,
        indexer=idx_w,
        layer_name=l_mla,
        kv_cache=kv_t,
        use_pcp=False,
        skip_topk=False,
        pcp_shard_decode_requests=False,
        _dense_mha_metadata_layer_name="",
        dcp_manager=None,
        _vllm_config=ns(parallel_config=ns(**pc_kw)),
        topk_indices_buffer=torch.zeros(2, dtype=torch.int32),
        impl=ns(
            record_logical_topk_ready=lambda: None, prepare_for_batch=lambda _m: None
        ),
    )
    ds_follow = _ds(ds_attn.DeepseekV32Attention, indexer=None)
    assert lw.is_layer_dense_certified("l.0", ds_lead)[0]
    assert lw.is_layer_dense_certified("l.1", ds_follow)[0]
    assert lw.is_layer_dense_certified(l_idx, idx_c)[0]

    class _OverDS(ds_attn.DeepseekV32Attention):
        def forward(self, *a: Any, **kw: Any) -> Any:
            return a

    for bad in (
        _ds(ds_attn.DeepseekV32Attention, hisparse_cache=object()),
        _ds(_OverDS),
    ):
        assert not lw.is_layer_dense_certified("l.bad", bad)[0]

    bv = {"parallel_config": None, "speculative_config": None, "attention_config": None}
    pc = vcc.PassConfig(
        fuse_attn_quant=False,
        fuse_rope_kvcache=False,
        fuse_qk_norm_rope_kvcache=False,
        fuse_rope_kvcache_cat_mla=False,
    )
    cc_brk = ns(
        pass_config=pc,
        cudagraph_mode=vc.CUDAGraphMode.PIECEWISE,
        use_breakable_cudagraph=True,
        use_inductor_graph_partition=False,
        splitting_ops=[],
    )
    lw.certify_dense_layerwise_execution(
        ns(**bv, compilation_config=cc_brk),  # type: ignore[arg-type]
        {"l.0": ds_lead, l_idx: idx_c},
    )
    with pytest.raises(ValueError, match="PIECEWISE"):
        lw.certify_dense_layerwise_execution(
            ns(**bv, compilation_config=cc_brk),  # type: ignore[arg-type]
            {"l.0": ds_lead, "l.bad": _mod(Attention)},
        )
    for archs, ok in (
        (["GlmMoeDsaForCausalLM"], True),
        (["Glm5NextForCausalLM"], False),
    ):
        cfg = ns(model_config=ns(architectures=archs, hf_text_config=None))
        assert vcv.VllmConfig._supports_split_kv_breakable_cudagraph(cfg) is ok

    monkeypatch.setattr(vcv.current_platform, "is_cuda", lambda: False)
    assert not lw.is_layer_dense_certified("l.0", ds_lead)[0]
    assert not lw.is_layer_dense_certified("l.1", ds_follow)[0]

    meta = ns(num_actual_tokens=0, shardq=None, slot_mapping=slots)
    fc = ns(
        no_compile_layers={},
        attn_metadata={l_mla: meta, l_idx: meta},
        slot_mapping={l_mla: slots, l_idx: slots},
    )
    for fn in (
        "has_kv_transfer_group",
        "is_v1_kv_transfer_group",
        "is_forward_context_available",
    ):
        monkeypatch.setattr(ktu, fn, lambda: True)
    monkeypatch.setattr(ds_attn, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(ktu, "get_forward_context", lambda: fc)
    monkeypatch.setattr(
        ds_attn, "get_attention_context", lambda _ln: (meta, None, kv_t, slots)
    )
    monkeypatch.setattr(
        ds_attn,
        "sparse_attn_indexer",
        lambda *a, **kw: (
            ktu.maybe_wait_kv_layer_load(a[1], indexer_only=True),
            ktu.maybe_save_kv_layer(a[1], a[2], indexer_only=True),
        ),
    )
    calls: list[str] = []
    for split_hk in (True, False):
        calls.clear()
        conn = ns(
            _connector_metadata=object(),
            has_connector_metadata=lambda: True,
            supports_split_kv_write_hook=split_hk,
            supports_indexer_kv_hooks=split_hk,
            wait_for_layer_write=lambda ln: calls.append(f"wait_write:{ln}"),
            save_kv_layer_write=lambda ln, *_a: calls.append(f"save_write:{ln}"),
            wait_for_layer_load=lambda ln: calls.append(f"wait_load:{ln}"),
            save_kv_layer=lambda ln, *_a: calls.append(f"save_layer:{ln}"),
        )
        monkeypatch.setattr(ktu, "get_kv_transfer_group", lambda _c=conn: _c)
        ds_lead._wait_kv_layer_writes()
        z = torch.ones(2)
        ds_lead._sparse_indexer_and_attn(z, z, z, z, z, z, z, z, z, z, z, z, l_mla)
        exp = (
            [
                f"{op}:{ln}"
                for op, ln in (
                    ("wait_write", l_idx),
                    ("wait_write", l_mla),
                    ("save_write", l_mla),
                    ("save_write", l_idx),
                    ("wait_load", l_idx),
                    ("save_layer", l_idx),
                    ("wait_load", l_mla),
                    ("save_layer", l_mla),
                )
            ]
            if split_hk
            else [f"wait_load:{l_mla}", f"save_layer:{l_mla}"]
        )
        assert calls == exp


def _tp_ctxs(n: int, shm_dir: str, eid: str) -> list[lw.TPSyncContext]:
    import threading

    b_bar = threading.Barrier(n, timeout=10.0)
    b1 = threading.Barrier(n, timeout=10.0)
    b2 = threading.Barrier(n, timeout=10.0)
    slots: list[Any] = [None] * n

    def _mk(r: int) -> lw.TPSyncContext:
        def _ag(obj: Any) -> list[Any]:
            slots[r] = obj
            b1.wait()
            snap = list(slots)
            b2.wait()
            return snap

        return lw.TPSyncContext(r, n, eid, 0, 0, "h:1:1", lambda: b_bar.wait(), _ag)

    return [_mk(r) for r in range(n)]


@pytest.mark.cpu_test
def test_pr1_numa_node_and_mempolicy_binding(
    tmp_path: Any, opt_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ctypes
    from concurrent.futures import ThreadPoolExecutor

    import vllm.distributed.parallel_state as ps

    ns = SimpleNamespace
    monkeypatch.setattr(lw_a.current_platform, "get_device_numa_node", lambda i: 2)
    assert lw.resolve_device_numa_node(None) is None
    assert lw.resolve_device_numa_node(torch.device("cpu")) is None
    v_nodes = ns(parallel_config=ns(numa_bind_nodes=[0, 3]))
    assert lw.resolve_device_numa_node(torch.device("cuda:1"), v_nodes) == 3  # type: ignore[arg-type]
    assert lw.resolve_device_numa_node(torch.device("cuda:1")) == 2
    monkeypatch.setattr(lw_a.current_platform, "get_device_numa_node", lambda i: -1)
    assert lw.resolve_device_numa_node(torch.device("cuda:0")) is None

    with monkeypatch.context() as mp_r:
        mp_r.setattr(lw_a.current_platform, "get_device_numa_node", lambda _i: None)
        mp_r.setattr(
            lw_a.current_platform,
            "get_all_device_numa_nodes",
            lambda: [1, 2],
            raising=False,
        )
        mp_r.setattr(
            lw_a.current_platform,
            "visible_device_id_to_physical_device_id",
            lambda i: i + 4,
            raising=False,
        )
        assert lw.resolve_device_numa_node(torch.device("cuda:0")) == 1
        assert lw.resolve_device_numa_node(torch.device("cuda:1")) == 2

    with monkeypatch.context() as mp_m:
        mp_m.setattr(
            lw_a.current_platform,
            "logical_device_id_to_visible_device_id",
            lambda i: 1 - i,
            raising=False,
        )
        mp_m.setattr(lw_a.current_platform, "get_device_numa_node", lambda i: 10 + i)
        vc_map = ns(parallel_config=ns(assigned_physical_gpu_ids=[5, 4]))
        assert lw.resolve_device_numa_node(torch.device("cuda:1"), vc_map) == 10  # type: ignore[arg-type]
        assert lw.resolve_device_numa_node(torch.device("cuda:7"), vc_map) is None  # type: ignore[arg-type]

    with lw.bind_local_numa_mempolicy(True) as b_bool:
        assert b_bool is False

    state: dict[str, Any] = {
        "avail": 0,
        "cur": 0,
        "fail_bind": False,
        "calls": [],
        "masks": [],
    }
    bits = ctypes.sizeof(ctypes.c_ulong) * 8

    class _FakeLib:
        def numa_available(self) -> int:
            return int(state["avail"])

        def get_mempolicy(
            self, mp: Any, nodemask: Any, maxnode: Any, addr: Any, flags: Any
        ) -> int:
            assert nodemask is None and addr is None
            ctypes.cast(mp, ctypes.POINTER(ctypes.c_int))[0] = int(state["cur"])
            return 0

        def set_mempolicy(self, mode: Any, nodemask: Any, maxnode: Any) -> int:
            assert isinstance(maxnode, ctypes.c_ulong)
            m_val = int(mode.value)
            set_bits: list[int] = []
            if nodemask is not None:
                words = ctypes.cast(nodemask, ctypes.POINTER(ctypes.c_ulong))
                n_w = max(1, int(maxnode.value) // bits)
                for w_i in range(n_w):
                    val = int(words[w_i])
                    for b_i in range(bits):
                        if val & (1 << b_i):
                            set_bits.append(w_i * bits + b_i)
            state["calls"].append(m_val)
            state["masks"].append((m_val, set_bits))
            return -1 if state["fail_bind"] and m_val == 2 else 0

    monkeypatch.setattr(lw_a, "get_libnuma", lambda: _FakeLib())
    with lw.bind_local_numa_mempolicy(1, strict=False) as ok:
        assert ok is True
    assert state["calls"] == [1, 0] and state["masks"] == [(1, [1]), (0, [])]

    state.update(cur=0, fail_bind=True, calls=[], masks=[])
    with (
        pytest.raises(RuntimeError, match="boom"),
        lw.bind_local_numa_mempolicy(65, strict=True) as ok,
    ):
        assert ok is True
        raise RuntimeError("boom")
    assert state["calls"] == [2, 1, 0]
    assert state["masks"] == [(2, [65]), (1, [65]), (0, [])]

    state.update(cur=2, fail_bind=False, calls=[], masks=[])
    with lw.bind_local_numa_mempolicy(1, strict=True) as ok:
        assert ok is True
    assert state["calls"] == []

    state.update(avail=-1, cur=0, calls=[], masks=[])
    with lw.bind_local_numa_mempolicy(1, strict=False) as ok:
        assert ok is False
    assert state["calls"] == []

    # Resolve tp_sync_context: dp_index precedence & engine_id cleanup.
    monkeypatch.setattr(ps, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(
        ps, "get_tp_group", lambda: ns(world_size=2, rank_in_group=1, cpu_group="g")
    )
    monkeypatch.setattr(ps, "get_pp_group", lambda: ns(rank_in_group=0))
    vc_dp = ns(
        parallel_config=ns(data_parallel_index=3, data_parallel_rank=0),
        kv_transfer_config=ns(engine_id="eng/a:b"),
        _parent_kv_transfer_config=None,
    )
    ctx_dp = lw_a.resolve_tp_sync_context(vc_dp, shm_path=str(tmp_path))  # type: ignore[arg-type]
    assert ctx_dp is not None and ctx_dp.dp_rank == 3 and ctx_dp.engine_id == "eng_a_b"

    # bind_local_numa=False still records numa_node for ddr_share_scope="numa",
    # whereas unknown numa_node=None never merges disjoint ranks under "numa".
    monkeypatch.setattr(lw_a, "PIN_MEMORY", False)
    sp_rep = kvi.AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16, max_tp_shards=1
    )
    kvc = _kvc([_grp(["l.0.mla"], sp_rep)], nb=4)
    gpu_c = {"l.0.mla": torch.zeros((4, 2, 16, 16), dtype=torch.float16)}
    ex_nb = {
        "num_ddr_blocks": 2,
        "bind_local_numa": False,
        "share_tp_replicated_ddr": True,
        "ddr_share_scope": "numa",
        "shm_path": str(tmp_path),
    }
    vc_nb = _vcfg(opt_dir, extra=ex_nb)
    vc_nb.parallel_config.numa_bind_nodes = [0, 0]  # type: ignore[attr-defined]
    cfg_nb = lw.LayerwiseOffloadConfig.from_vllm_config(vc_nb)
    plan_nb = lw_a.compute_ddr_sizing(vc_nb, kvc, cfg_nb)
    ctxs_nb = _tp_ctxs(2, str(tmp_path), "nb")
    with ThreadPoolExecutor(2) as pool:
        ar_nb = list(
            pool.map(
                lambda r: lw_a.DDRArena(
                    plan_nb,
                    cfg_nb,
                    gpu_c,
                    device=ns(type="cuda", index=r),  # type: ignore[arg-type]
                    vllm_config=vc_nb,
                    tp_sync=ctxs_nb[r],
                ),
                range(2),
            )
        )
    try:
        assert all(a.numa_node == 0 and not a.numa_policy_applied for a in ar_nb)
        assert [a.is_shared_writer for a in ar_nb] == [True, False]
    finally:
        for a in ar_nb:
            a.close()

    ctxs_unk = _tp_ctxs(2, str(tmp_path), "unk")
    with ThreadPoolExecutor(2) as pool:
        ar_unk = list(
            pool.map(
                lambda r: lw_a.DDRArena(plan_nb, cfg_nb, gpu_c, tp_sync=ctxs_unk[r]),
                range(2),
            )
        )
    try:
        assert all(
            a.numa_node is None
            and not a.layers["l.0.mla"].shared_across_ranks
            and a.is_shared_writer
            and a._shared_region is None
            for a in ar_unk
        )
    finally:
        for a in ar_unk:
            a.close()


@pytest.mark.cpu_test
def test_pr1_shared_ddr_shm_cohorts_and_asymmetric_barrier(
    tmp_path: Any, opt_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(lw_a, "PIN_MEMORY", False)
    sp_rep = kvi.AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16, max_tp_shards=1
    )
    kvc = _kvc([_grp(["l.0.mla"], sp_rep)], nb=4)
    gpu_c = {"l.0.mla": torch.zeros((4, 2, 16, 16), dtype=torch.float16)}

    for scope, nodes, writers, n_paths in (
        ("numa", [0, 0, 1, 1], [True, False, True, False], 2),
        ("tp", [0, 0, 1, 1], [True, False, False, False], 1),
    ):
        ex = {
            "num_ddr_blocks": 2,
            "bind_local_numa": True,
            "share_tp_replicated_ddr": True,
            "ddr_share_scope": scope,
            "shm_path": str(tmp_path),
        }
        vcfg = _vcfg(opt_dir, extra=ex)
        vcfg.parallel_config.numa_bind_nodes = nodes  # type: ignore[attr-defined]
        cfg = lw.LayerwiseOffloadConfig.from_vllm_config(vcfg)
        plan = lw_a.compute_ddr_sizing(vcfg, kvc, cfg)
        ctxs = _tp_ctxs(4, str(tmp_path), f"sc_{scope}")
        with ThreadPoolExecutor(4) as pool:
            arenas = list(
                pool.map(
                    lambda r, _p=plan, _c=cfg, _vc=vcfg, _cs=ctxs: lw_a.DDRArena(
                        _p,
                        _c,
                        gpu_c,
                        device=SimpleNamespace(type="cuda", index=r),  # type: ignore[arg-type]
                        vllm_config=_vc,
                        tp_sync=_cs[r],
                    ),
                    range(4),
                )
            )
        try:
            assert [a.is_shared_writer for a in arenas] == writers
            assert (
                len({a._shared_region.mmap_path for a in arenas if a._shared_region})
                == n_paths
            )
            arenas[0].layers["l.0.mla"].page_view_2d[0].fill_(77)
            assert torch.all(arenas[1].layers["l.0.mla"].page_view_2d[0] == 77)
            assert torch.all(
                arenas[2].layers["l.0.mla"].page_view_2d[0]
                == (77 if n_paths == 1 else 0)
            )
        finally:
            for a in arenas:
                a.close()

    # Asymmetric NUMA ([0, 0, 1]): singleton rank 2 finishes wait_for_save cleanly.
    nodes_asym = [0, 0, 1]
    monkeypatch.setattr(
        lw_a,
        "resolve_device_numa_node",
        lambda _d, vc=None: nodes_asym[vc.parallel_config.rank],
    )
    ctxs3 = _tp_ctxs(3, str(tmp_path), "asym")

    def _run_asym(r: int) -> tuple[bool, bool]:
        ex = {
            "num_ddr_blocks": 2,
            "share_tp_replicated_ddr": True,
            "ddr_share_scope": "numa",
            "shm_path": str(tmp_path),
        }
        vcfg = _vcfg(opt_dir, extra=ex)
        vcfg.parallel_config.rank = r  # type: ignore[attr-defined]
        w = lw_w.LayerwiseOffloadWorker(
            vcfg, kvc, lw.LayerwiseOffloadConfig.from_vllm_config(vcfg)
        )
        w._get_tp_sync_context = lambda: ctxs3[r]  # type: ignore[method-assign]
        t = torch.full((4, 2, 16, 16), float(r + 1), dtype=torch.float16)
        w.register_kv_caches({"l.0.mla": t})
        try:
            lb = w.arena.layers["l.0.mla"]  # type: ignore[union-attr]
            sh_res = (lb.shared_across_ranks, lb.is_d2h_writer)
            del lb
            md = lw_m.LayerwiseOffloadMetadata(
                step_seq=1,
                group_saves={0: lw_m.GroupSavePlan(0, [0], [0], commit_id=5)},
            )
            w.bind_connector_metadata(md)
            w.start_load_kv(ForwardContext({}, {}, {}))
            w.wait_for_layer_write("l.0.mla")
            w.save_kv_layer("l.0.mla", t, None)  # type: ignore[arg-type]
            w.wait_for_save()
            assert w._completed_commits.get(5) == 1
            return sh_res
        finally:
            w.shutdown()

    with ThreadPoolExecutor(3) as pool:
        res = list(pool.map(_run_asym, range(3)))
    assert res == [(True, True), (True, False), (False, True)]


@pytest.mark.cpu_test
def test_pr1_shared_ddr_mixed_groups_fallback_and_config(
    tmp_path: Any, opt_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(lw_a, "PIN_MEMORY", False)
    for bad_ex in (
        {"ddr_share_scope": "bad"},
        {"share_tp_replicated_ddr": True, "tp_replicated_single_writer": False},
        {"shm_path": "  "},
    ):
        with pytest.raises(ValueError):
            lw.LayerwiseOffloadConfig(**bad_ex)  # type: ignore[arg-type]

    sp_rep = kvi.AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16, max_tp_shards=1
    )
    sp_gqa = kvi.AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16, max_tp_shards=8
    )
    kvc = _kvc([_grp(["l.0.mla"], sp_rep), _grp(["l.1.gqa"], sp_gqa)], nb=4)
    ex = {
        "num_ddr_blocks": 2,
        "share_tp_replicated_ddr": True,
        "ddr_share_scope": "tp",
        "shm_path": str(tmp_path),
    }
    ctxs2 = _tp_ctxs(2, str(tmp_path), "mix")

    def _run_mixed(r: int) -> tuple[bool, bool, bool, bool, bool, bool]:
        vcfg = _vcfg(opt_dir, extra=ex)
        w = lw_w.LayerwiseOffloadWorker(
            vcfg, kvc, lw.LayerwiseOffloadConfig.from_vllm_config(vcfg)
        )
        w._get_tp_sync_context = lambda: ctxs2[r]  # type: ignore[method-assign]
        t_rep = torch.full((4, 2, 16, 16), float(r + 10), dtype=torch.float16)
        t_gqa = torch.full((4, 2, 16, 16), float(r + 20), dtype=torch.float16)
        w.register_kv_caches({"l.0.mla": t_rep, "l.1.gqa": t_gqa})
        try:
            b_rep, b_gqa = w.arena.layers["l.0.mla"], w.arena.layers["l.1.gqa"]  # type: ignore[union-attr]
            flags = (
                b_rep.shared_across_ranks,
                b_rep.is_d2h_writer,
                b_gqa.shared_across_ranks,
                b_gqa.is_d2h_writer,
            )
            del b_rep, b_gqa
            md_s = lw_m.LayerwiseOffloadMetadata(
                step_seq=1,
                group_saves={
                    0: lw_m.GroupSavePlan(0, [0], [0], commit_id=1),
                    1: lw_m.GroupSavePlan(1, [0], [0], commit_id=2),
                },
            )
            w.bind_connector_metadata(md_s)
            w.start_load_kv(ForwardContext({}, {}, {}))
            for ln, t in (("l.0.mla", t_rep), ("l.1.gqa", t_gqa)):
                w.wait_for_layer_write(ln)
                w.save_kv_layer(ln, t, None)  # type: ignore[arg-type]
            w.wait_for_save()
            w.clear_connector_metadata()

            t_rep.zero_()
            t_gqa.zero_()
            md_l = lw_m.LayerwiseOffloadMetadata(
                step_seq=2,
                group_loads={
                    0: lw_m.GroupLoadPlan(0, [0], [0]),
                    1: lw_m.GroupLoadPlan(1, [0], [0]),
                },
            )
            w.bind_connector_metadata(md_l)
            w.start_load_kv(ForwardContext({}, {}, {}))
            w.wait_for_layer_load("l.0.mla")
            w.wait_for_layer_load("l.1.gqa")
            w.wait_for_save()
            return (
                *flags,
                bool(torch.all(t_rep[0] == 10.0)),
                bool(torch.all(t_gqa[0] == float(r + 20))),
            )
        finally:
            w.shutdown()

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(_run_mixed, range(2))) == [
            (True, True, False, True, True, True),
            (True, False, False, True, True, True),
        ]

    # Uniform private fallback when 1 rank fails SharedOffloadRegion open.
    orig_sor = lw_a.SharedOffloadRegion

    def _fail_second(*a: Any, **kw: Any) -> Any:
        if kw.get("populate_shard", (0,))[0] == 1:
            for _ in range(2):
                kw["barrier"]()
            raise OSError("shm open denied")
        return orig_sor(*a, **kw)

    monkeypatch.setattr(lw_a, "SharedOffloadRegion", _fail_second)
    vcfg_fb = _vcfg(opt_dir, extra=ex)
    cfg_fb = lw.LayerwiseOffloadConfig.from_vllm_config(vcfg_fb)
    plan_fb = lw_a.compute_ddr_sizing(vcfg_fb, kvc, cfg_fb)
    ctxs_fb = _tp_ctxs(2, str(tmp_path), "fb")
    caches_fb = {"l.0.mla": torch.zeros((4, 2, 16, 16), dtype=torch.float16)}
    with ThreadPoolExecutor(2) as pool:
        fb = list(
            pool.map(
                lambda r: lw_a.DDRArena(plan_fb, cfg_fb, caches_fb, tp_sync=ctxs_fb[r]),
                range(2),
            )
        )
    try:
        assert all(
            not a.layers["l.0.mla"].shared_across_ranks
            and a.layers["l.0.mla"].is_d2h_writer
            and a._shared_region is None
            for a in fb
        )
    finally:
        for a in fb:
            a.close()


@pytest.mark.cpu_test
def test_pr1_pin_memory_cleanup_and_fallback(
    tmp_path: Any, opt_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    # [B-1] & [B-2]: PIN_MEMORY=True close(), hybrid OOM, & pin failure fallback.
    tl = threading.local()
    regs: list[Any] = []
    pinned_by_rank: dict[int, list[int]] = {0: [], 1: []}
    unpinned_by_rank: dict[int, list[int]] = {0: [], 1: []}
    pin_fail_once: list[int | None] = [None]
    orig_sor = lw_a.SharedOffloadRegion

    def _cap_sor(*a: Any, **kw: Any) -> Any:
        r = orig_sor(*a, **kw)
        regs.append(r)
        return r

    def _pin(t: torch.Tensor) -> None:
        rk = getattr(tl, "rank", 0)
        if pin_fail_once[0] == rk:
            pin_fail_once[0] = None
            raise RuntimeError("pin boom")
        pinned_by_rank[rk].append(int(t.data_ptr()))

    def _unpin(t: torch.Tensor) -> None:
        rk = getattr(tl, "rank", 0)
        unpinned_by_rank[rk].append(int(t.data_ptr()))

    monkeypatch.setattr(lw_a, "SharedOffloadRegion", _cap_sor)
    monkeypatch.setattr(lw_a, "PIN_MEMORY", True)
    monkeypatch.setattr(lw_a, "pin_tensor", _pin)
    monkeypatch.setattr(lw_a, "unpin_tensor", _unpin)

    sp_rep = kvi.AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16, max_tp_shards=1
    )
    sp_gqa = kvi.AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16, max_tp_shards=8
    )
    kvc_rep = _kvc([_grp(["l.0.mla"], sp_rep)], nb=4)
    caches_rep = {"l.0.mla": torch.zeros((4, 2, 16, 16), dtype=torch.float16)}
    ex = {
        "num_ddr_blocks": 4,
        "share_tp_replicated_ddr": True,
        "ddr_share_scope": "tp",
        "shm_path": str(tmp_path),
    }
    vc0 = _vcfg(opt_dir, extra=ex)
    cfg = lw.LayerwiseOffloadConfig.from_vllm_config(vc0)
    plan_rep = lw_a.compute_ddr_sizing(vc0, kvc_rep, cfg)

    def _mk_arena(
        pl: Any, gc: Any, cs: list[lw.TPSyncContext], r: int
    ) -> lw_a.DDRArena:
        tl.rank = r
        return lw_a.DDRArena(pl, cfg, gc, tp_sync=cs[r])

    # (a) DDRArena.close() clears mmap_obj and fd with zero lingering BufferError refs.
    ctxs_a = _tp_ctxs(2, str(tmp_path), "b1a")
    with ThreadPoolExecutor(2) as pool:
        ar_a = list(
            pool.map(lambda r: _mk_arena(plan_rep, caches_rep, ctxs_a, r), range(2))
        )
    for a in ar_a:
        a.close()
    assert len(regs) == 2 and all(r.mmap_obj is None and r.fd is None for r in regs)

    # (c) Hybrid shared+private where alloc_host_buffer raises -> unpin & close.
    regs.clear()
    for d in (pinned_by_rank, unpinned_by_rank):
        d[0].clear()
        d[1].clear()
    kvc_mix = _kvc([_grp(["l.0.mla"], sp_rep), _grp(["l.1.gqa"], sp_gqa)], nb=4)
    caches_mix = {
        "l.0.mla": torch.zeros((4, 2, 16, 16), dtype=torch.float16),
        "l.1.gqa": torch.zeros((4, 2, 16, 16), dtype=torch.float16),
    }
    plan_mix = lw_a.compute_ddr_sizing(vc0, kvc_mix, cfg)
    with monkeypatch.context() as mp_c:
        mp_c.setattr(lw_a.mmap, "MADV_DONTFORK", 12, raising=False)

        def _boom_alloc(*_a: Any, **_kw: Any) -> Any:
            if getattr(tl, "rank", 0) == 0:
                raise RuntimeError("priv oom")
            return torch.zeros(max(int(_a[0]), 1), dtype=torch.int8)

        mp_c.setattr(lw_a, "alloc_host_buffer", _boom_alloc)
        ctxs_c = _tp_ctxs(2, str(tmp_path), "b2c")

        def _run_c(r: int) -> None:
            a = _mk_arena(plan_mix, caches_mix, ctxs_c, r)
            a.close()

        with ThreadPoolExecutor(2) as pool:
            futs = [pool.submit(_run_c, r) for r in range(2)]
            with pytest.raises(RuntimeError, match="priv oom"):
                futs[0].result(timeout=10.0)
            futs[1].result(timeout=10.0)
    assert len(regs) == 2 and all(r.mmap_obj is None and r.fd is None for r in regs)
    assert pinned_by_rank[0] and unpinned_by_rank[0] == pinned_by_rank[0][::-1]
    assert pinned_by_rank[1] and unpinned_by_rank[1] == pinned_by_rank[1][::-1]

    # (b) 1 rank fails pin_tensor -> fallback & SharedOffloadRegion closed.
    regs.clear()
    pin_fail_once[0] = 1
    ctxs_b = _tp_ctxs(2, str(tmp_path), "b1b")
    with ThreadPoolExecutor(2) as pool:
        ar_b = list(
            pool.map(lambda r: _mk_arena(plan_rep, caches_rep, ctxs_b, r), range(2))
        )
    try:
        assert len(regs) == 2 and all(r.mmap_obj is None and r.fd is None for r in regs)
        assert all(
            not a.layers["l.0.mla"].shared_across_ranks and a._shared_region is None
            for a in ar_b
        )
    finally:
        for a in ar_b:
            a.close()


@pytest.mark.cpu_test
def test_pr1_shared_ddr_delta_tail_reuse(
    tmp_path: Any, opt_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    # [B-3] Shared /dev/shm + layerwise reuse unaligned tail-extension delta D2H check.
    monkeypatch.setattr(lw_a, "PIN_MEMORY", False)
    kvu.init_none_hash(sha256)
    sp_rep = kvi.AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16, max_tp_shards=1
    )
    kvc_rep = _kvc([_grp(["l.0.mla"], sp_rep)], nb=4)
    ex_u = {
        "enable_layerwise_reuse": True,
        "num_layerwise_rooms": 2,
        "num_ddr_blocks": 4,
        "share_tp_replicated_ddr": True,
        "ddr_share_scope": "tp",
        "shm_path": str(tmp_path),
    }
    vc_u = _vcfg(opt_dir, bs=16, mlen=64, mbt=8, extra=ex_u)
    sched = create_scheduler(vc_u, num_blocks=4, kv_cache_config=kvc_rep)
    ctxs_u = _tp_ctxs(2, str(tmp_path), "b3u")
    cfg_u = lw.LayerwiseOffloadConfig.from_vllm_config(vc_u)
    ws = [lw_w.LayerwiseOffloadWorker(vc_u, kvc_rep, cfg_u) for _ in range(2)]
    gpus = [torch.zeros((4, 2, 16, 16), dtype=torch.float16) for _ in range(2)]
    for r, w in enumerate(ws):
        w._get_tp_sync_context = lambda _r=r: ctxs_u[_r]  # type: ignore[method-assign]

    def _w_reg(r: int) -> None:
        ws[r].register_kv_caches({"l.0.mla": gpus[r]})

    pat_a = torch.arange(1, 2 * 8 * 16 + 1, dtype=torch.float16).view(2, 8, 16)
    pat_b = pat_a + 300.0
    try:
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(_w_reg, range(2)))
        req = _req("r_tail", list(range(10, 26)), bs=16, max_t=2)
        sched.add_request(req)
        o1 = sched.schedule()
        m1 = o1.kv_connector_metadata
        assert isinstance(m1, lw_m.LayerwiseOffloadMetadata)
        g1 = sched.kv_cache_manager.get_block_ids("r_tail")[0][0]
        assert m1.group_saves[0].partial_d2h_token_ranges == [(g1, 0, 0, 8)]
        gpus[0][g1, :, :8].copy_(pat_a)
        gpus[0][g1, :, 8:].fill_(777.0)
        gpus[1][g1, :, :8].fill_(999.0)

        def _exec(r: int, md: Any, pre_save: Any = None, save: bool = True) -> None:
            w, g = ws[r], gpus[r]
            w.bind_connector_metadata(md)
            w.start_load_kv(ForwardContext({}, {}, {}))
            if md.has_loads:
                w.wait_for_layer_load("l.0.mla")
            if pre_save is not None:
                pre_save(r, g)
            if save:
                w.wait_for_layer_write("l.0.mla")
                w.save_kv_layer("l.0.mla", g, None)  # type: ignore[arg-type]
            w.wait_for_save()
            w.clear_connector_metadata()

        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda r: _exec(r, m1), range(2)))
        _ack(sched, o1, "r_tail", m1.group_saves[0].commit_id)

        for g in gpus:
            g.zero_()
        o2 = sched.schedule()
        m2 = o2.kv_connector_metadata
        assert isinstance(m2, lw_m.LayerwiseOffloadMetadata)
        g2 = sched.kv_cache_manager.get_block_ids("r_tail")[0][0]
        assert m2.group_loads[0].partial_h2d_token_ranges == [(0, g2, 0, 8)]
        assert m2.group_saves[0].partial_d2h_token_ranges == [(g2, 0, 8, 16)]
        assert m2.group_saves[0].src_gpu_blocks == []

        def _step2_fill(r: int, g: torch.Tensor) -> None:
            assert torch.equal(g[g2, :, :8], pat_a)
            if r == 0:
                g[g2, :, :8].fill_(555.0)
                g[g2, :, 8:16].copy_(pat_b)
            else:
                g[g2, :, 8:16].fill_(888.0)

        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda r: _exec(r, m2, _step2_fill), range(2)))
        _ack(sched, o2, "r_tail", m2.group_saves[0].commit_id, sampled=[[200]])

        for g in gpus:
            g.zero_()
        o3 = sched.schedule()
        m3 = o3.kv_connector_metadata
        assert isinstance(m3, lw_m.LayerwiseOffloadMetadata)
        assert m3.group_loads[0].src_ddr_blocks == [0]
        g3 = m3.group_loads[0].dst_gpu_blocks[0]
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda r: _exec(r, m3, save=m3.has_saves), range(2)))
        for g in gpus:
            assert torch.equal(g[g3, :, :8], pat_a) and torch.equal(
                g[g3, :, 8:16], pat_b
            )
    finally:
        for w in ws:
            w.shutdown()
