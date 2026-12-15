# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Concise parametrized CPU unit tests for PR-3 MultiConnector DRAM export."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import vllm.config as vc
import vllm.distributed.kv_transfer.kv_checksum.checksum as kv_ck
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload as lw
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.ddr_arena as lw_a
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.metadata as lw_m
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.mover as lw_mv
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.scheduler as lw_s
import vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.worker as lw_w
import vllm.distributed.kv_transfer.kv_connector.v1.multi_connector as v1_mc
import vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker as nixl_bw
import vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata as nixl_m
import vllm.v1.core.kv_cache_utils as kvu
import vllm.v1.core.single_type_kv_cache_manager as st_m
import vllm.v1.kv_cache_interface as kvi
from tests.v1.kv_connector.unit.utils import as_single_stage, create_scheduler
from vllm import SamplingParams
from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.forward_context import ForwardContext
from vllm.platforms import current_platform
from vllm.utils.hashing import sha256
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.cpu_attn import CPUAttentionBackend
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

pytestmark = pytest.mark.cpu_test
_ATTN_LN = "layers.0.self_attn"


class _FakeNixlWrapper:
    fail_dereg: bool = False

    def __init__(self, agent_name: str, *a: Any, **kw: Any) -> None:
        self.agent_name = agent_name
        self.reg_calls: list[tuple[str, int, Any]] = []
        self._nid = 1

    def create_backend(self, backend: str, params: dict[str, str]) -> None:
        pass

    def get_reg_descs(self, ranges: list[Any], mem_t: str) -> list[Any]:
        out = [(self._nid + i, mem_t, r) for i, r in enumerate(ranges)]
        self._nid += len(ranges)
        return out

    def register_memory(self, descs: list[Any], backends: Any = None) -> None:
        for _, mem_t, rng in descs:
            self.reg_calls.append((mem_t, len(descs), rng))

    def deregister_memory(self, descs: list[Any]) -> None:
        if type(self).fail_dereg:
            raise RuntimeError("mock RDMA deregister failure")

    def get_agent_metadata(self) -> bytes:
        return b"fake-nixl-agent-meta"


@pytest.fixture(scope="module")
def opt_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    d = tmp_path_factory.mktemp("opt_pr3")
    raw = (
        '{"architectures":["OPTForCausalLM"],"model_type":"opt","hidden_size":64,'
        '"ffn_dim":128,"num_hidden_layers":2,"num_attention_heads":2,'
        '"word_embed_proj_dim":64,"vocab_size":1000,"max_position_embeddings":2048}'
    )
    (d / "config.json").write_text(raw, encoding="utf-8")
    return str(d)


@pytest.fixture
def fake_nixl(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeNixlWrapper.fail_dereg = False
    kvu.init_none_hash(sha256)
    monkeypatch.setattr(lw_a, "PIN_MEMORY", False)
    devs = ("cpu", "cuda", "")
    dt = current_platform.device_type
    sup = {**nixl_bw._NIXL_SUPPORTED_DEVICE, dt: devs, "cpu": devs, "": devs}
    for obj, k, v in (
        (nixl_bw, "NixlWrapper", _FakeNixlWrapper),
        (nixl_bw, "nixl_agent_config", lambda **kw: SimpleNamespace(**kw)),
        (nixl_bw, "nixl_thread_sync_t", None),
        (nixl_bw, "check_nixl_version", lambda *a, **kw: None),
        (nixl_bw, "get_tensor_model_parallel_rank", lambda: 0),
        (nixl_bw, "get_tensor_model_parallel_world_size", lambda: 1),
        (nixl_bw, "_NIXL_SUPPORTED_DEVICE", sup),
        (nixl_bw.current_platform, "get_nixl_memory_type", lambda: "DRAM"),
    ):
        monkeypatch.setattr(obj, k, v)
    cpu_b = "vllm.v1.attention.backends.cpu_attn.CPUAttentionBackend"
    kbs = staticmethod(lambda kv_cache_spec=None: [MultipleOf(16)])
    monkeypatch.setattr(
        nixl_bw.current_platform, "get_attn_backend_cls", lambda *a, **kw: cpu_b
    )
    monkeypatch.setattr(CPUAttentionBackend, "get_supported_kernel_block_sizes", kbs)


def _sub(n: str, r: str = "kv_both", ex: Any = None) -> dict[str, Any]:
    d = dict(ex or {})
    return {"kv_connector": n, "kv_role": r, "kv_connector_extra_config": d}


def _mc_ktc(
    order: str = "lw_first",
    nixl_cls: str = "NixlPullConnector",
    *,
    lw_ex: Any = None,
    nx_ex: Any = None,
    nx_role: str = "kv_producer",
) -> vc.KVTransferConfig:
    lw_c = _sub("LayerwiseOffloadConnector", ex=lw_ex or {"num_ddr_blocks": 6})
    conns = [lw_c, _sub(nixl_cls, nx_role, nx_ex)]
    if order != "lw_first":
        conns = conns[::-1]
    kt = vc.KVTransferConfig("MultiConnector", kv_role="kv_both")
    kt.kv_connector_extra_config = {"connectors": conns}
    return kt


def _vcfg(
    mdir: str,
    ktc: vc.KVTransferConfig | None = None,
    *,
    bs: int = 16,
    mlen: int = 64,
    layout: KVCacheLayout = KVCacheLayout.LBNHC,
    async_s: bool = False,
    mbt: int | None = None,
) -> vc.VllmConfig:
    cc = vc.CacheConfig(block_size=bs, enable_prefix_caching=False)
    cc.kv_cache_layout = layout.name
    mc = vc.ModelConfig(model=mdir, dtype=torch.float16, skip_tokenizer_init=True)
    mc.max_model_len = mlen
    sk = {"max_num_seqs": 8, "max_num_batched_tokens": mbt or mlen}
    sc = vc.SchedulerConfig(
        **sk, max_model_len=mlen, is_encoder_decoder=False, async_scheduling=async_s
    )
    dc, pc = vc.DeviceConfig(device="cpu"), vc.ParallelConfig(tensor_parallel_size=1)
    vk = {"model_config": mc, "cache_config": cc, "scheduler_config": sc}
    kt = ktc or _mc_ktc()
    return vc.VllmConfig(
        **vk, device_config=dc, parallel_config=pc, kv_transfer_config=kt
    )


def _kc(groups: list[tuple[list[str], Any, Any]], nb: int = 8) -> kvi.KVCacheConfig:
    gs = [
        kvi.KVCacheGroup.from_layers({ln: kvi.KVCacheLayerConfig(m, s) for ln in ls})
        for ls, s, m in groups
    ]
    return as_single_stage(kvi.KVCacheConfig(nb, [], gs))


def _attn_sp() -> kvi.AttentionSpec:
    return kvi.AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16
    )


def _attn_kc(nb: int = 6) -> kvi.KVCacheConfig:
    return _kc([([_ATTN_LN], _attn_sp(), st_m.FullAttentionManager.config())], nb=nb)


def _req(rid: str, toks: list[int], params: Any = None, *, max_t: int = 4) -> Request:
    ea = {"kv_transfer_params": params} if params else None
    sp = SamplingParams(max_tokens=max_t, stop_token_ids=[999], extra_args=ea)
    bh = kvu.get_request_block_hasher(16, sha256)
    kw: dict[str, Any] = {"prompt_token_ids": list(toks), "sampling_params": sp}
    return Request(request_id=rid, **kw, pooling_params=None, block_hasher=bh)


def _mr(so: Any, toks: Any = None, kco: Any = None) -> ModelRunnerOutput:
    rids = [r.req_id for r in so.scheduled_new_reqs]
    rids += list(so.scheduled_cached_reqs.req_ids)
    st = toks if toks is not None else [[1] for _ in rids]
    return ModelRunnerOutput(
        req_ids=rids, sampled_token_ids=st, kv_connector_output=kco
    )


def _build_pair(
    opt_dir: str,
    *,
    extra: Any = None,
    async_s: bool = False,
    swa_win: int | None = None,
    n_gpu: int = 10,
    mbt: int | None = None,
) -> tuple[Any, v1_mc.MultiConnector]:
    ktc = _mc_ktc(lw_ex=extra or {"num_ddr_blocks": 8 if swa_win is not None else 6})
    vcfg = _vcfg(opt_dir, ktc, async_s=async_s, mbt=mbt)
    sp = _attn_sp()
    gs: list[tuple[list[str], Any, Any]] = [
        ([_ATTN_LN], sp, st_m.FullAttentionManager.config())
    ]
    if swa_win is not None:
        sw = st_m.SlidingWindowManager.config(sliding_window=swa_win)
        gs.append((["layers.1.self_attn"], sp, sw))
    kc = _kc(gs, nb=n_gpu)
    sched = create_scheduler(vcfg, num_blocks=n_gpu, kv_cache_config=kc)
    w_conn = KVConnectorFactory.create_connector(vcfg, KVConnectorRole.WORKER, kc)
    assert isinstance(w_conn, v1_mc.MultiConnector)
    z = torch.zeros((n_gpu, 2, 16, 16), dtype=torch.float16)
    w_conn.register_kv_caches(
        {f"layers.{i}.self_attn": z.clone() for i in range(len(gs))}
    )
    return sched, w_conn


def _w_step(
    w_conn: v1_mc.MultiConnector, mm: Any, on_load: Any = None
) -> KVConnectorOutput:
    w_conn.bind_connector_metadata(mm)
    w_conn.start_load_kv(ForwardContext({}, {}, {}))
    if on_load is not None:
        on_load()
    wp = w_conn._dram_export_provider
    assert wp is not None and wp.worker_handler is not None
    for ln, kv in wp.worker_handler._registered_kv_caches.items():
        w_conn.save_kv_layer(ln, kv, None)  # type: ignore[arg-type]
    w_conn.wait_for_save()
    wm = w_conn.build_connector_worker_meta()
    w_conn.clear_connector_metadata()
    assert wm is not None and bool(wm.metadata[0].completed_commits)  # type: ignore[union-attr]
    return KVConnectorOutput(kv_connector_worker_meta=wm)


@pytest.mark.parametrize(
    ("order", "nixl_cls", "role"),
    [
        ("lw_first", "NixlPullConnector", KVConnectorRole.WORKER),
        ("nixl_first", "NixlPullConnector", KVConnectorRole.WORKER),
        ("lw_first", "NixlConnector", KVConnectorRole.WORKER),
        ("nixl_first", "NixlPullConnector", KVConnectorRole.SCHEDULER),
    ],
)
def test_pr3_multiconnector_nixl_zero_copy_registration_and_roles(
    opt_dir: str, fake_nixl: None, order: str, nixl_cls: str, role: KVConnectorRole
) -> None:
    kc = _attn_kc(6)
    ktc = _mc_ktc(order=order, nixl_cls=nixl_cls, lw_ex={"num_ddr_blocks": 5})
    vcfg = _vcfg(opt_dir, ktc)
    assert v1_mc.MultiConnector.kv_cache_access(ktc) == KVCacheAccess.IN_PROCESS
    lw_ktc = vc.KVTransferConfig("LayerwiseOffloadConnector", kv_role="kv_both")
    lw_ktc.kv_connector_extra_config = {"num_ddr_blocks": 5}
    lw_c = KVConnectorFactory.create_connector(
        replace(vcfg, kv_transfer_config=lw_ktc), role, kc
    )
    assert lw_c.supports_transfer_polling is False

    mc = KVConnectorFactory.create_connector(vcfg, role, kc)
    assert isinstance(mc, v1_mc.MultiConnector) and mc.supports_transfer_polling is True
    provider, peer = mc._dram_export_provider, mc._dram_export_nixl_peer
    assert provider is not None and peer is not None
    if role == KVConnectorRole.SCHEDULER:
        mc.shutdown()
        return

    gpu_kv = torch.zeros((6, 2, 16, 16), dtype=torch.float16)
    src = (torch.arange(gpu_kv[3].nbytes, dtype=torch.uint8) % 251 + 1).view(2, 16, 32)
    gpu_kv[3].view(torch.uint8).copy_(src)
    try:
        mc.register_kv_caches({_ATTN_LN: gpu_kv})
        pw = peer.connector_worker
        assert pw.use_host_buffer is False and pw.host_xfer_buffers == {}
        assert pw.num_blocks == provider.num_ddr_blocks + 1
        assert set(pw.region_mem_types) == {"DRAM"}
        assert all(n == provider.num_ddr_blocks + 1 for n in pw.region_num_blocks)
        exp = provider.get_dram_export_kv_caches()[_ATTN_LN]
        assert exp.shape[0] == provider.num_ddr_blocks + 1
        assert torch.count_nonzero(exp[0]) == 0
        fw = pw.nixl_wrapper
        assert len(fw.reg_calls) == 1 and fw.reg_calls[0][0] == "DRAM"
        assert fw.reg_calls[0][2][0] == exp.data_ptr()

        gs = {0: lw_m.GroupSavePlan(0, [3], [1], commit_id=1)}
        sm = lw_m.LayerwiseOffloadMetadata(
            1, group_saves=gs, require_step_d2h_sync=True
        )
        nm = nixl_m.NixlConnectorMetadata()
        meta = (sm, nm) if order == "lw_first" else (nm, sm)
        mc.bind_connector_metadata(v1_mc.MultiKVConnectorMetadata(metadata=meta))
        mc.start_load_kv(ForwardContext({}, {}, {}))
        mc.save_kv_layer(_ATTN_LN, gpu_kv, None)  # type: ignore[arg-type]
        mc.wait_for_save()
        mc.clear_connector_metadata()
        assert torch.equal(
            exp[2].view(torch.uint8).reshape(-1),
            gpu_kv[3].view(torch.uint8).reshape(-1),
        )
    finally:
        mc.shutdown()


@pytest.mark.parametrize(
    "kind", ("2d", "3d", "4d_lbhnc", "4d_lbnhc", "4d_lbnhc_v1_eq_hn", "5d")
)
def test_pr3_ddr_export_layouts_and_partial_suffix_zeroing(
    opt_dir: str, fake_nixl: None, kind: str
) -> None:
    bs, nb = 16, 4
    is_eq = kind == "4d_lbnhc_v1_eq_hn"
    nh = 16 if is_eq else (1 if kind == "3d" else 2)
    tm = kind in ("3d", "4d_lbnhc", "4d_lbnhc_v1_eq_hn")
    layout = KVCacheLayout.LBNHC if tm else KVCacheLayout.LBHNC
    vcfg = _vcfg(opt_dir, _mc_ktc(lw_ex={"num_ddr_blocks": 4}), bs=bs, layout=layout)
    cfg = lw.LayerwiseOffloadConfig.from_vllm_config(vcfg)
    sk: dict[str, Any] = {"block_size": bs, "num_kv_heads": nh, "dtype": torch.float16}
    pad = 1280 if kind == "2d" else None
    sp: Any = (
        kvi.MLAAttentionSpec(head_size=16, **sk)
        if kind == "3d"
        else kvi.AttentionSpec(head_size=8, page_size_padded=pad, **sk)
    )
    sh = {
        "2d": (nb, 1280),
        "3d": (nb, bs, 16),
        "4d_lbhnc": (nb, 2, bs, 16),
        "4d_lbnhc": (nb, bs, 2, 16),
        "5d": (2, nb, 2, bs, 8),
    }
    kv = (
        torch.empty_permuted((nb, 16, bs, 16), (0, 2, 1, 3), dtype=torch.float16)
        if is_eq
        else torch.zeros(sh[kind], dtype=torch.uint8 if kind == "2d" else torch.float16)
    )
    kc = _kc([([_ATTN_LN], sp, st_m.FullAttentionManager.config())], nb=nb)
    sizing = lw_a.compute_ddr_sizing(vcfg, kc, cfg)
    ar = lw_a.DDRArena(
        sizing, cfg, {_ATTN_LN: kv}, reserve_export_null_row=True, token_major=tm
    )
    mover = lw_mv.LayerBatchMover(torch.device("cpu"))
    try:
        buf = ar.layers[_ATTN_LN]
        exp = buf.export_view
        assert (
            exp.shape[0] == ar.num_ddr_blocks + 1 and torch.count_nonzero(exp[0]) == 0
        )
        if is_eq:
            assert exp.stride()[1:] == kv.stride()[1:] and exp.stride(1) < exp.stride(2)
            p_cfg = vc.KVTransferConfig("NixlPullConnector", kv_role="kv_producer")
            p_kc = replace(kc, num_blocks=ar.num_export_blocks)
            peer = KVConnectorFactory.create_connector(
                _vcfg(opt_dir, p_cfg, bs=bs, layout=layout),
                KVConnectorRole.WORKER,
                p_kc,
            )
            try:
                peer.register_kv_caches({_ATTN_LN: exp})
                pw = peer.connector_worker
                assert pw.region_mem_types == ["DRAM"]
                assert len(pw.nixl_wrapper.reg_calls) == 1
            finally:
                peer.shutdown()

        view = lw_mv.build_gpu_layer_view(kv, buf, token_major=tm)
        su8 = kv.view(torch.uint8)
        su8.copy_((torch.arange(su8.numel(), dtype=torch.uint8).view_as(su8) % 250) + 1)
        u8 = torch.uint8
        kw_d2h: dict[str, Any] = {"is_h2d": False, "zero_unwritten_ddr_suffix": True}
        assert mover.launch_blocks_transfer(view, [1], [0], **kw_d2h) is not None
        mover.d2h_stream.synchronize()
        if kind == "2d":
            assert torch.equal(exp[1, :1024], kv[1, :1024])
            assert torch.count_nonzero(exp[1, 1024:]) == 0
        elif kind == "5d":
            assert torch.equal(exp[1].view(u8).reshape(-1), buf.page_view_2d[0])
        else:
            lhs = exp[1].transpose(0, 1) if kind == "4d_lbnhc" else exp[1]
            assert torch.equal(lhs.view(u8), kv[1].view(u8))

        buf.page_view_2d[1].fill_(0xAA)
        rng = [(2, 1, 0, 3)]
        assert mover.launch_state_range_transfer(view, rng, **kw_d2h) is not None
        mover.d2h_stream.synchronize()
        if kind == "2d":
            e2, g2 = exp[2, :1024].view(2, bs, 32), kv[2, :1024].view(2, bs, 32)
            assert torch.equal(e2[:, :3, :], g2[:, :3, :])
            assert torch.count_nonzero(e2[:, 3:, :]) == 0
            assert torch.count_nonzero(exp[2, 1024:]) == 0
        elif kind == "3d":
            assert torch.equal(exp[2, :3].view(u8), kv[2, :3].view(u8))
            assert torch.count_nonzero(exp[2, 3:]) == 0
        else:
            if kind == "4d_lbnhc":
                gr = kv[2].transpose(0, 1)
            elif kind == "5d":
                gr = torch.cat([kv[0, 2], kv[1, 2]], dim=-1)
            else:
                gr = kv[2]
            assert torch.equal(exp[2, :, :3, :].view(u8), gr[:, :3, :].view(u8))
            assert torch.count_nonzero(exp[2, :, 3:, :]) == 0
        if view.ddr_pad_view_2d is not None:
            assert torch.count_nonzero(view.ddr_pad_view_2d[1]) == 0
    finally:
        ar.close()


@pytest.mark.parametrize("order", ("lw_first", "nixl_first"))
def test_pr3_sleep_wake_order_and_retained_registration_guard(
    opt_dir: str, fake_nixl: None, monkeypatch: pytest.MonkeyPatch, order: str
) -> None:
    kc = _attn_kc(6)
    vcfg = _vcfg(opt_dir, _mc_ktc(order=order))
    mc = KVConnectorFactory.create_connector(vcfg, KVConnectorRole.WORKER, kc)
    assert isinstance(mc, v1_mc.MultiConnector)
    provider, peer = mc._dram_export_provider, mc._dram_export_nixl_peer
    assert provider is not None and peer is not None

    caches = {_ATTN_LN: torch.zeros((6, 2, 16, 16), dtype=torch.float16)}
    mc.register_kv_caches(caches)
    calls: list[str] = []
    for tag, obj, meth in (
        ("p_unreg", provider, "unregister_kv_caches"),
        ("x_unreg", peer, "unregister_kv_caches"),
        ("p_rest", provider, "restore_kv_caches"),
        ("x_rest", peer, "restore_kv_caches"),
    ):
        orig = getattr(obj, meth)
        monkeypatch.setattr(
            obj, meth, lambda _t=tag, _o=orig: (calls.append(_t), _o())[1]
        )
    mc.unregister_kv_caches()
    mc.restore_kv_caches()
    assert calls == ["x_unreg", "p_unreg", "p_rest", "x_rest"]

    mc.register_kv_caches(caches)
    wh = provider.worker_handler
    assert wh is not None and wh.arena is not None
    ret = lw_w._RETAINED_PINNED_ARENAS

    _FakeNixlWrapper.fail_dereg = True
    with pytest.raises(RuntimeError, match="deregister"):
        mc.unregister_kv_caches()
    assert wh._retained_for_peer_registration and wh.arena in ret
    with pytest.raises(RuntimeError, match="existing Host DRAM backing"):
        provider.register_kv_caches(caches)

    _FakeNixlWrapper.fail_dereg = False
    mc.register_kv_caches(caches)
    assert not wh._retained_for_peer_registration and wh.arena not in ret
    mc.shutdown()

    mc2 = KVConnectorFactory.create_connector(vcfg, KVConnectorRole.WORKER, kc)
    assert isinstance(mc2, v1_mc.MultiConnector)
    mc2.register_kv_caches(caches)
    p2, x2 = mc2._dram_export_provider, mc2._dram_export_nixl_peer
    assert p2 is not None and x2 is not None and p2.worker_handler is not None
    wh2 = p2.worker_handler
    monkeypatch.setattr(
        x2, "shutdown", lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    with pytest.raises(RuntimeError, match="boom"):
        mc2.shutdown()
    assert wh2._retained_for_peer_registration and wh2.arena in ret
    wh2.clear_retained_peer_registration()
    assert wh2.arena is not None and wh2.arena not in ret
    wh2.arena.close()


def test_pr3_e2e_do_remote_decode_swa_null_zero_and_early_gpu_release(
    opt_dir: str, fake_nixl: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched, w_conn = _build_pair(opt_dir, swa_win=16, n_gpu=10)
    try:
        mc_s = sched.connector
        assert isinstance(mc_s, v1_mc.MultiConnector)
        provider, peer = mc_s._dram_export_provider, mc_s._dram_export_nixl_peer
        assert provider is not None and peer is not None
        assert provider.scheduler_manager is not None
        sm = provider.scheduler_manager

        captured: list[tuple[list[int], ...]] = []
        orig_rf = peer.request_finished_all_groups

        def _spy(r: Request, gb: tuple[list[int], ...]) -> tuple[bool, dict[str, Any]]:
            captured.append(tuple(list(b) for b in gb))
            return orig_rf(r, gb)

        monkeypatch.setattr(peer, "request_finished_all_groups", _spy)
        bp = sched.kv_cache_manager.block_pool
        init_gpu = bp.get_num_free_blocks()
        req = _req("r0", list(range(1, 33)), {"do_remote_decode": True}, max_t=2)
        rid = req.request_id
        sched.add_request(req)
        so = sched.schedule()
        mm = so.kv_connector_metadata
        assert isinstance(mm, v1_mc.MultiKVConnectorMetadata)
        assert isinstance(mm.metadata[0], lw_m.LayerwiseOffloadMetadata)
        assert mm.metadata[0].require_step_d2h_sync is True
        sched.update_from_output(so, _mr(so, [[2]], _w_step(w_conn, mm)))

        so_dec = sched.schedule()
        kco_end = _w_step(w_conn, so_dec.kv_connector_metadata)
        g_blks = sched.kv_cache_manager.get_block_ids(rid)
        assert g_blks[1][0] == 0 and g_blks[1][1] != 0
        outs = sched.update_from_output(so_dec, _mr(so_dec, [[999]], kco_end))
        kv_tp = outs[0].outputs[0].kv_transfer_params
        cs = peer.connector_scheduler
        assert kv_tp is not None and cs is not None
        assert kv_tp["remote_block_ids"] == cs.get_exchange_clipped_blocks(captured[0])
        assert kv_tp["remote_num_tokens"] == lw_s.compute_confirmed_kv_frontier(req)
        assert len(captured) == 1 and captured[0][1][0] == 0
        assert captured[0][1][1] >= 1 and captured[0][0][0] >= 1
        assert bp.get_num_free_blocks() == init_gpu
        assert rid in sched._early_freed_gpu_req_ids
        assert rid in sched._kv_transfer_req_ids and rid in sched.requests
        assert mc_s.reset_cache() is False and bool(sm._export_block_pin_counts)

        so2 = sched.schedule()
        sched.update_from_output(
            so2, _mr(so2, kco=KVConnectorOutput(finished_sending={rid}))
        )
        assert rid not in sched._early_freed_gpu_req_ids
        assert rid not in sched._kv_transfer_req_ids and rid not in sched.requests
        assert bp.get_num_free_blocks() == init_gpu
        assert sm._export_block_pin_counts == {} and mc_s.reset_cache() is True
    finally:
        w_conn.shutdown()


def test_pr3_e2e_reuse_sparse_chunked_dram_export(
    opt_dir: str, fake_nixl: None
) -> None:
    ex: dict[str, Any] = {"enable_layerwise_reuse": True, "num_layerwise_rooms": 2}
    ex |= {"prefetch_window_layers": 1, "enable_sparse_load": True}
    ex |= {"sparse_min_history_tokens": 16, "num_ddr_blocks": 6}
    ex["sparse_producer_map"] = {_ATTN_LN: "layers.0.indexer.k_cache"}
    sched, w_conn = _build_pair(opt_dir, extra=ex, n_gpu=6, mbt=16)
    try:
        mc_s, wp = sched.connector, w_conn._dram_export_provider
        assert isinstance(mc_s, v1_mc.MultiConnector) and mc_s._dram_export_provider
        sm = mc_s._dram_export_provider.scheduler_manager
        assert sm is not None and wp is not None and wp.worker_handler is not None
        wh = wp.worker_handler
        init_ddr = sm.cpu_block_pool.get_num_free_blocks()
        u8 = wh._registered_kv_caches[_ATTN_LN].view(torch.uint8)
        p = torch.arange(u8[0].numel(), dtype=torch.uint8)
        s0, s1 = (p % 250 + 1).view_as(u8[0]), ((p + 17) % 250 + 1).view_as(u8[0])
        sched.add_request(
            _req("r3", list(range(1, 33)), {"do_remote_decode": True}, max_t=1)
        )
        so1 = sched.schedule()
        kcm = sched.kv_cache_manager
        g0 = kcm.get_block_ids("r3")[0][0]
        u8[g0].copy_(s0)
        sched.update_from_output(
            so1, _mr(so1, [[]], _w_step(w_conn, so1.kv_connector_metadata))
        )
        u8[g0].zero_()
        so2 = sched.schedule()
        g1 = kcm.get_block_ids("r3")[0][1]
        u8[g1].copy_(s1)

        def _sp() -> None:
            tk = torch.tensor([[3, 7]], dtype=torch.int32)
            wh.on_indexer_topk_ready("layers.0.indexer.k_cache", tk, None)
            w_conn.wait_for_layer_load(_ATTN_LN)
            assert torch.equal(u8[g0, :, 3], s0[:, 3])
            assert torch.equal(u8[g0, :, 7], s0[:, 7])
            assert torch.count_nonzero(u8[g0, :, 0]) == 0

        outs = sched.update_from_output(
            so2, _mr(so2, [[999]], _w_step(w_conn, so2.kv_connector_metadata, _sp))
        )
        kv_tp = outs[0].outputs[0].kv_transfer_params
        assert kv_tp is not None
        r_ids = kv_tp["remote_block_ids"][0]
        exp = wp.get_dram_export_kv_caches()[_ATTN_LN]
        assert torch.count_nonzero(exp[0]) == 0
        assert torch.equal(exp[r_ids[0]].view(torch.uint8), s0)
        assert torch.equal(exp[r_ids[1]].view(torch.uint8), s1)
        so3 = sched.schedule()
        sched.update_from_output(
            so3, _mr(so3, kco=KVConnectorOutput(finished_sending={"r3"}))
        )
        assert sm.cpu_block_pool.get_num_free_blocks() == init_ddr
    finally:
        w_conn.shutdown()


def test_pr3_export_lease_cow_and_async_frontier_snapshot(
    opt_dir: str, fake_nixl: None
) -> None:
    ex = {"num_ddr_blocks": 8, "enable_layerwise_reuse": False}
    sched, w_conn = _build_pair(opt_dir, extra=ex, async_s=True, n_gpu=10)
    try:
        mc = sched.connector
        assert (
            isinstance(mc, v1_mc.MultiConnector)
            and mc._dram_export_provider is not None
        )
        sm = mc._dram_export_provider.scheduler_manager
        assert sm is not None
        init_ddr = sm.cpu_block_pool.get_num_free_blocks()

        r_cow = _req("r_cow", list(range(1, 18)), {"do_remote_decode": True})
        sched.add_request(r_cow)
        so1 = sched.schedule()
        st = sm._req_states["r_cow"]
        ent = st.blocks_by_cpu_group[0][1]
        orig_cb = ent.cpu_block
        assert st.frontier_snapshots
        assert sm._can_extend_slot_in_place(ent, 16, st, 0, 1) is False
        sm._export_block_pin_counts[orig_cb.block_id] = 1
        assert sm._can_extend_slot_in_place(ent, 16, None, 0, 1) is False
        sm._export_block_pin_counts.pop(orig_cb.block_id)

        sched.update_from_output(so1, _mr(so1, [[2]]))
        sched.schedule()
        assert (
            sm._req_states["r_cow"].blocks_by_cpu_group[0][1].cpu_block.block_id
            != orig_cb.block_id
        )

        r_snap = _req("r_snap", list(range(1, 17)), {"do_remote_decode": True})
        sched.add_request(r_snap)
        so_s1 = sched.schedule()
        snap_id = sm._req_states["r_snap"].blocks_by_cpu_group[0][0].cpu_block.block_id
        sched.update_from_output(so_s1, _mr(so_s1))
        sched.schedule()
        r_snap.status = RequestStatus.FINISHED_STOPPED
        assert lw_s.compute_confirmed_kv_frontier(r_snap) == 16
        assert sm.prepare_dram_export_blocks(r_snap, ([10, 11],)) == ([snap_id],)
        sm.release_dram_export_lease("r_snap")
        for cid in list(sm._inflight_commits):
            sm._finalize_commit(cid)
        sm.request_finished(r_snap)
        sm.request_finished(r_cow)
        assert sm.cpu_block_pool.get_num_free_blocks() == init_ddr
    finally:
        w_conn.shutdown()


def test_pr3_inbound_param_sanitization_and_local_fallback(
    opt_dir: str, fake_nixl: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    kc = _attn_kc(6)
    for order in ("lw_first", "nixl_first"):
        vcfg = _vcfg(opt_dir, _mc_ktc(order=order))
        mc = KVConnectorFactory.create_connector(vcfg, KVConnectorRole.SCHEDULER, kc)
        assert isinstance(mc, v1_mc.MultiConnector)
        try:
            calls: list[str] = []
            for tag, c in (
                ("peer", mc._dram_export_nixl_peer),
                ("provider", mc._dram_export_provider),
            ):
                assert c is not None
                orig = c.on_new_request
                fn = lambda r, _t=tag, _o=orig, _out=calls: (_out.append(_t), _o(r))[1]  # noqa: E731
                monkeypatch.setattr(c, "on_new_request", fn)
            tail = {"remote_block_ids": [1], "remote_num_tokens": 16}
            rp = _req("rp", list(range(1, 17)), {"do_remote_prefill": True, **tail})
            assert mc.get_num_new_matched_tokens(rp, 0) == (0, False)
            tp = rp.kv_transfer_params
            assert tp is not None and tp["do_remote_prefill"] is False
            assert "remote_block_ids" not in tp and "remote_num_tokens" not in tp

            rd = _req("rd", list(range(1, 17)), {"do_remote_decode": True, **tail})
            mc.on_new_request(rd)
            td = rd.kv_transfer_params
            assert calls == ["peer", "provider"]
            assert td is not None and td["do_remote_decode"] is True
            assert "remote_block_ids" not in td
            assert mc.get_num_new_matched_tokens(rd, 0) == (0, False)
        finally:
            mc.shutdown()


def test_pr3_fail_closed_config_gates(
    opt_dir: str, fake_nixl: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    lw_b, kc = _sub("LayerwiseOffloadConnector"), _attn_kc(6)
    nx_b = _sub("NixlPullConnector", "kv_producer")
    ktcs: list[tuple[bool, vc.KVTransferConfig]] = [
        (False, _mc_ktc(nx_ex={"transfer_mode": "push"})),
        (False, _mc_ktc(nx_ex={"bidirectional_kv_xfer": True})),
        (False, _mc_ktc(nx_role="kv_consumer")),
        (False, _mc_ktc(nx_role="kv_both")),
        (False, _mc_ktc(lw_ex={"sync_d2h_on_dram_export": False})),
        (False, _mc_ktc(lw_ex={"strict_admission_backpressure": False})),
    ]
    for cs in (
        [lw_b, _sub("ExampleConnector")],
        [lw_b, nx_b, _sub("NixlConnector", "kv_producer")],
        [lw_b, _sub("MultiConnector", ex={"connectors": [nx_b]})],
    ):
        kt = vc.KVTransferConfig("MultiConnector", kv_role="kv_both")
        kt.kv_connector_extra_config = {"connectors": cs}
        ktcs.append((False, kt))
    ktcs.append((True, _mc_ktc()))
    for ck, ktc in ktcs:
        if ck:
            monkeypatch.setattr(kv_ck, "kv_checksum_enabled", lambda *_: True)
        vcfg = _vcfg(opt_dir, ktc)
        with pytest.raises(ValueError):
            lw.LayerwiseOffloadConfig.from_vllm_config(vcfg)
        with pytest.raises(ValueError):
            KVConnectorFactory.create_connector(vcfg, KVConnectorRole.WORKER, kc)


def test_pr3_nixl_dram_export_with_shared_tp_replicated_ddr(
    tmp_path: Any, opt_dir: str, fake_nixl: None
) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    lw_ex = {
        "num_ddr_blocks": 4,
        "share_tp_replicated_ddr": True,
        "ddr_share_scope": "tp",
        "shm_path": str(tmp_path),
    }
    sp_rep = kvi.AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16, max_tp_shards=1
    )
    kc = _kc([([_ATTN_LN], sp_rep, st_m.FullAttentionManager.config())], nb=4)
    vcfg = _vcfg(opt_dir, _mc_ktc(lw_ex=lw_ex))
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

        return lw.TPSyncContext(r, 2, "p3s", 0, 0, "h:1:1", lambda: b_bar.wait(), _ag)

    mcs = [
        KVConnectorFactory.create_connector(vcfg, KVConnectorRole.WORKER, kc)
        for _ in range(2)
    ]
    assert all(isinstance(m, v1_mc.MultiConnector) for m in mcs)
    wps = [m._dram_export_provider.worker_handler for m in mcs]  # type: ignore[union-attr]
    for r, wp in enumerate(wps):
        assert wp is not None
        wp._get_tp_sync_context = lambda _r=r: _ctx(_r)  # type: ignore[method-assign]

    p = torch.arange(1, 2 * 16 * 16 + 1, dtype=torch.float16).view(2, 16, 16)
    gpus = [torch.zeros((4, 2, 16, 16), dtype=torch.float16) for _ in range(2)]
    gpus[0][1].copy_(p)
    gpus[1][1].fill_(999.0)
    try:
        with ThreadPoolExecutor(2) as pool:
            list(
                pool.map(
                    lambda r: mcs[r].register_kv_caches({_ATTN_LN: gpus[r]}), range(2)
                )
            )

        for r, wp in enumerate(wps):
            assert wp is not None and wp.arena is not None
            assert wp.arena.num_export_blocks == wp.arena.num_ddr_blocks + 1
            lb = wp.arena.layers[_ATTN_LN]
            assert lb.shared_across_ranks is True and lb.is_d2h_writer is (r == 0)
            del lb
            exp_r = wp.get_dram_export_kv_caches()[_ATTN_LN]
            assert torch.count_nonzero(exp_r[0]) == 0
            del exp_r

        lw_md = lw_m.LayerwiseOffloadMetadata(
            step_seq=1,
            require_step_d2h_sync=True,
            group_saves={0: lw_m.GroupSavePlan(0, [1], [1], commit_id=7)},
        )
        mc_md = v1_mc.MultiKVConnectorMetadata(
            metadata=(lw_md, nixl_m.NixlConnectorMetadata())
        )

        def _save_step(r: int) -> None:
            mc, g = mcs[r], gpus[r]
            mc.bind_connector_metadata(mc_md)
            mc.start_load_kv(ForwardContext({}, {}, {}))
            mc.wait_for_layer_write(_ATTN_LN)
            mc.save_kv_layer(_ATTN_LN, g, None)  # type: ignore[arg-type]
            mc.wait_for_save()
            mc.clear_connector_metadata()

        with ThreadPoolExecutor(2) as pool:
            list(pool.map(_save_step, range(2)))

        exp1 = wps[1].get_dram_export_kv_caches()[_ATTN_LN]  # type: ignore[union-attr]
        assert torch.count_nonzero(exp1[0]) == 0
        assert torch.equal(exp1[2], p)
        del exp1
    finally:
        for mc in mcs:
            mc.shutdown()
