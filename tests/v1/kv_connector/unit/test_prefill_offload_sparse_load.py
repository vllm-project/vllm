# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU/Mock unit & integration tests for PR-2 (`PrefillOffloadConnector` On-Demand
Sparse Load).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer import kv_transfer_state
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload import (
    DDRLayerRegionDescriptor,
    GroupDDRExport,
    LayerLayoutSpec,
    LayerSparseBinding,
    PrefillOffloadConfig,
    PrefillOffloadConnector,
    PrefillOffloadMetadata,
    PrefillOffloadWorkerMetadata,
    RequestDDRExport,
    SchedulerDDRBridge,
    SparseBusKind,
    SparseByteLayerMover,
    SparseGranularity,
    SparseTopology,
    StagedTopKHandle,
    TopKMultiBufferPool,
    WorkerDDRBridge,
    build_sparse_state_mask,
    build_sparse_topology,
    inspect_offload_groups,
    prepare_group_sparse_context,
)
from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload.ddr_pool import (
    DDRStoragePool,
)
from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload.mover import (
    StreamHandle,
    build_gpu_layer_view,
)
from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload.sparse_load import (
    _infer_default_sparse_min_history_tokens,
)
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.request import Request, RequestStatus

pytestmark = pytest.mark.cpu_test


# ==============================================================================
# Shared Helpers
# ==============================================================================


def _make_vllm_config(
    *,
    block_size: int = 64,
    layout: str = "BLNHC",
    enable_prefix_caching: bool = True,
    extra_config: dict[str, Any] | None = None,
    hf_text_config: Any | None = None,
    tp: int = 1,
    pp: int = 1,
    pcp: int = 1,
    dcp: int = 1,
    max_model_len: int = 32768,
    kv_connector_name: str = "PrefillOffloadConnector",
) -> VllmConfig:
    cache_cfg = CacheConfig(
        block_size=block_size,
        enable_prefix_caching=enable_prefix_caching,
    )
    cache_cfg.kv_cache_layout = layout
    cfg = VllmConfig(
        cache_config=cache_cfg,
        parallel_config=ParallelConfig(
            tensor_parallel_size=tp,
            pipeline_parallel_size=pp,
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=dcp,
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=16,
            max_num_batched_tokens=32768,
            max_model_len=max_model_len,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
        ),
        device_config=DeviceConfig("cpu"),
        kv_transfer_config=KVTransferConfig(
            kv_connector=kv_connector_name,
            kv_role="kv_producer",
            engine_id="pr2_node_0",
            kv_connector_extra_config=extra_config or {},
        ),
    )
    cfg.model_config = SimpleNamespace(  # type: ignore[assignment]
        supports_kv_cache_grouping=False,
        original_max_model_len=max_model_len,
        max_model_len=max_model_len,
        is_hybrid=False,
        use_mla=False,
        is_multimodal_model=False,
        head_size=16,
        hf_text_config=hf_text_config,
        hf_config=hf_text_config,
    )
    return cfg


def _make_request(req_id: str, token_ids: list[int]) -> Request:
    return Request(
        request_id=req_id,
        prompt_token_ids=list(token_ids),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
    )


def _make_kv_blocks(block_ids_by_group: tuple[list[int], ...]) -> KVCacheBlocks:
    return KVCacheBlocks(
        tuple(
            [KVCacheBlock(block_id=bid) for bid in group]
            for group in block_ids_by_group
        )
    )


def _make_group(
    layer_names: list[str],
    spec: Any,
    manager_cls: Any = FullAttentionManager,
    manager_config: Any = None,
) -> KVCacheGroup:
    if manager_config is None:
        manager_config = manager_cls.config()
    layer_cfg = KVCacheLayerConfig(manager_config, spec)
    return KVCacheGroup.from_layers({name: layer_cfg for name in layer_names})


def _make_scheduler_output(
    *,
    new_reqs: list[NewRequestData] | None = None,
    cached_reqs: CachedRequestData | None = None,
    num_scheduled_tokens: dict[str, int] | None = None,
    finished_req_ids: set[str] | None = None,
) -> SchedulerOutput:
    sched = num_scheduled_tokens or {}
    return SchedulerOutput(
        scheduled_new_reqs=new_reqs or [],
        scheduled_cached_reqs=cached_reqs or CachedRequestData.make_empty(),
        num_scheduled_tokens=sched,
        total_num_scheduled_tokens=sum(sched.values()),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=finished_req_ids or set(),
        free_encoder_mm_hashes=[],
    )


def _make_new_req_data(
    req: Request,
    block_ids: tuple[list[int], ...],
    *,
    num_computed_tokens: int = 0,
) -> NewRequestData:
    return NewRequestData(
        req_id=req.request_id,
        prompt_token_ids=list(req.all_token_ids),
        mm_features=[],
        sampling_params=req.sampling_params,
        pooling_params=None,
        block_ids=block_ids,
        num_computed_tokens=num_computed_tokens,
        lora_request=None,
        prefill_token_ids=list(req.all_token_ids[num_computed_tokens:]),
    )


def _gen_layer_kv(
    layer_idx: int,
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    *,
    dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(num_tokens, dtype=torch.float32)[:, None, None]
    head = torch.arange(num_heads, dtype=torch.float32)[None, :, None]
    dim = torch.arange(head_dim, dtype=torch.float32)[None, None, :]
    k = torch.sin((layer_idx + 1) * 0.37 + pos * 0.13 + head * 0.51 + dim * 0.07)
    v = torch.cos((layer_idx + 1) * 0.29 + pos * 0.11 + head * 0.43 + dim * 0.05)
    return k.to(dtype), v.to(dtype)


def _gen_u8(layer_idx: int, num_tokens: int, num_heads: int, dim: int) -> torch.Tensor:
    t = torch.arange(num_tokens, dtype=torch.int64)[:, None, None]
    h = torch.arange(num_heads, dtype=torch.int64)[None, :, None]
    d = torch.arange(dim, dtype=torch.int64)[None, None, :]
    return ((layer_idx * 17 + t * 13 + h * 7 + d * 3) % 251 + 1).to(torch.uint8)


def _write_kv_into_cache(
    cache: torch.Tensor,
    block_ids: list[int],
    block_size: int,
    k_src: torch.Tensor,
    v_src: torch.Tensor,
    start_tok: int,
    end_tok: int,
) -> None:
    head_dim = k_src.shape[-1]
    for tok in range(start_tok, end_tok):
        lb = tok // block_size
        off = tok % block_size
        blk = block_ids[lb]
        cache[blk, :, off, :head_dim].copy_(k_src[tok])
        cache[blk, :, off, head_dim:].copy_(v_src[tok])


def _read_kv_from_cache(
    cache: torch.Tensor,
    block_ids: list[int],
    block_size: int,
    num_tokens: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_heads = cache.shape[1]
    k_out = torch.empty((num_tokens, num_heads, head_dim), dtype=cache.dtype)
    v_out = torch.empty((num_tokens, num_heads, head_dim), dtype=cache.dtype)
    for tok in range(num_tokens):
        lb = tok // block_size
        off = tok % block_size
        blk = block_ids[lb]
        k_out[tok].copy_(cache[blk, :, off, :head_dim])
        v_out[tok].copy_(cache[blk, :, off, head_dim:])
    return k_out, v_out


def _write_u8_into_cache(
    cache: torch.Tensor,
    block_ids: list[int],
    block_size: int,
    src: torch.Tensor,
    start_tok: int,
    end_tok: int,
) -> None:
    for tok in range(start_tok, end_tok):
        blk = block_ids[tok // block_size]
        cache[blk, :, tok % block_size, :].copy_(src[tok])


def _read_u8_from_cache(
    cache: torch.Tensor,
    block_ids: list[int],
    block_size: int,
    num_tokens: int,
) -> torch.Tensor:
    out = torch.empty((num_tokens, cache.shape[1], cache.shape[3]), dtype=cache.dtype)
    for tok in range(num_tokens):
        blk = block_ids[tok // block_size]
        out[tok].copy_(cache[blk, :, tok % block_size, :])
    return out


class _MockNixlAgent:
    def __init__(self) -> None:
        self.reg_calls: list[Any] = []
        self.dereg_calls: list[Any] = []

    def get_reg_descs(
        self, caches_data: list[tuple[int, int, int, str]], mem_type: str
    ) -> str:
        del mem_type
        return f"nixl_meta:{len(caches_data)}"

    def register_memory(self, descs: Any, backends: Any = None) -> None:
        del backends
        self.reg_calls.append(descs)

    def deregister_memory(self, descs: Any) -> None:
        self.dereg_calls.append(descs)


# ==============================================================================
# 1. Module Isolation, Hard Invariants, Config & MultiConnector Forwarding
# ==============================================================================


def test_module_isolation_config_and_multi_connector_forwarding() -> None:
    """Verify PR-2 module isolation, Hook ② forwarding, config bounds, and zero
    core/interface diff.
    """
    cls = KVConnectorFactory.get_connector_class_by_name("PrefillOffloadConnector")
    assert cls is PrefillOffloadConnector
    assert issubclass(cls, SupportsHMA)
    assert cls.supports_sleep_mode({}) is False
    assert cls.requires_piecewise_for_cudagraph({}) is True
    offload_pkg_dir = (
        Path(__file__).resolve().parents[4]
        / "vllm"
        / "distributed"
        / "kv_transfer"
        / "kv_connector"
        / "v1"
        / "prefill_offload"
    )
    is_standalone_pr2 = not (offload_pkg_dir / "hybrid_confluence.py").exists()
    if is_standalone_pr2:
        assert not hasattr(PrefillOffloadConnector, "get_kv_cache_config_builder_cls")
    assert hasattr(PrefillOffloadConnector, "on_indexer_topk_ready")

    # Reject PCP / DCP > 1 and PP > 1 without explicit `num_ddr_blocks`:
    for tp, pcp, dcp in ((1, 2, 1), (2, 1, 2), (2, 2, 2)):
        with pytest.raises(ValueError, match="Context Parallelism"):
            PrefillOffloadConfig.from_vllm_config(
                _make_vllm_config(tp=tp, pcp=pcp, dcp=dcp)
            )

    with pytest.raises(ValueError, match="num_ddr_blocks"):
        PrefillOffloadConfig.from_vllm_config(_make_vllm_config(pp=2))

    # Sparse config validation bounds:
    sp_cfg = PrefillOffloadConfig.from_vllm_config(
        _make_vllm_config(
            tp=2,
            pp=2,
            extra_config={
                "num_ddr_blocks": 16,
                "enable_sparse_load": True,
                "sparse_min_history_tokens": 128,
                "sparse_lookahead_delta": 2,
                "sparse_init_blocks": 1,
                "sparse_local_blocks": 4,
                "sparse_block_size": 128,
            },
        )
    )
    assert sp_cfg.enable_sparse_load is True
    assert sp_cfg.sparse_min_history_tokens == 128
    assert sp_cfg.sparse_lookahead_delta == 2
    assert sp_cfg.sparse_init_blocks == 1
    assert sp_cfg.sparse_local_blocks == 4
    assert sp_cfg.sparse_block_size == 128

    for bad_key, bad_val in (
        ("sparse_min_history_tokens", -1),
        ("sparse_lookahead_delta", -1),
        ("sparse_init_blocks", -1),
        ("sparse_local_blocks", -1),
        ("sparse_block_size", 0),
    ):
        with pytest.raises(ValueError):
            PrefillOffloadConfig.from_vllm_config(
                _make_vllm_config(extra_config={bad_key: bad_val})
            )

    # Model-aware `_infer_default_sparse_min_history_tokens`:
    assert (
        _infer_default_sparse_min_history_tokens(
            _make_vllm_config(
                hf_text_config=SimpleNamespace(
                    model_type="deepseek_v32", index_topk=2048
                )
            )
        )
        == 2048
    )
    assert (
        _infer_default_sparse_min_history_tokens(
            _make_vllm_config(
                hf_text_config=SimpleNamespace(
                    model_type="deepseek_v4", index_topk=2048
                )
            )
        )
        == 8192
    )
    assert (
        _infer_default_sparse_min_history_tokens(
            _make_vllm_config(
                hf_text_config=SimpleNamespace(
                    index_topk_blocks=16, index_block_size=128
                )
            )
        )
        == 2048
    )
    assert _infer_default_sparse_min_history_tokens(_make_vllm_config()) == 256

    # `MultiConnector.on_indexer_topk_ready` forwarding:
    captured_topk: list[tuple[str, torch.Tensor, Any, dict[str, Any]]] = []
    stub_conn = SimpleNamespace(
        on_indexer_topk_ready=lambda lname, tk, md=None, **kw: captured_topk.append(
            (lname, tk, md, kw)
        )
    )
    fake_mc = object.__new__(MultiConnector)
    fake_mc._connectors = [stub_conn]  # type: ignore[assignment]
    tk_t = torch.tensor([[1, 2]], dtype=torch.int32)
    fake_mc.on_indexer_topk_ready("layers.0.idx", tk_t, None, head_major=True)
    assert len(captured_topk) == 1
    assert captured_topk[0][0] == "layers.0.idx" and torch.equal(
        captured_topk[0][1], tk_t
    )
    assert captured_topk[0][3]["head_major"] is True

    # Verify all PR-2 public exports:
    assert all(
        sym is not None
        for sym in (
            DDRLayerRegionDescriptor,
            GroupDDRExport,
            LayerLayoutSpec,
            LayerSparseBinding,
            PrefillOffloadWorkerMetadata,
            RequestDDRExport,
            SchedulerDDRBridge,
            SparseBusKind,
            SparseByteLayerMover,
            SparseGranularity,
            SparseTopology,
            StagedTopKHandle,
            TopKMultiBufferPool,
            WorkerDDRBridge,
            build_sparse_state_mask,
            build_sparse_topology,
            inspect_offload_groups,
            prepare_group_sparse_context,
        )
    )

    # Zero `vllm/v1/core` & `vllm/platforms/interface.py` intrusion (shallow-clone
    # safe),
    # allowlisted `vllm/v1/` directories, and zero PR-1/PR-3 tokens in
    # `prefill_offload/*.py`:
    repo_root = Path(__file__).resolve().parents[4]
    has_base_commit = (
        subprocess.run(
            ["git", "rev-parse", "--verify", "d39baa181^{commit}"],
            cwd=repo_root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )
    if has_base_commit:
        check_rels = (
            ("vllm/v1/core", "vllm/platforms/interface.py")
            if is_standalone_pr2
            else ("vllm/v1/core",)
        )
        for rel in check_rels:
            diff_out = subprocess.check_output(
                ["git", "diff", "--name-only", "d39baa181", "--", rel],
                cwd=repo_root,
                text=True,
            )
            assert diff_out.strip() == "", f"Unexpected diff in {rel}: {diff_out}"

    v1_dirs = {
        p.name
        for p in (repo_root / "vllm" / "v1").iterdir()
        if p.is_dir() and p.name != "__pycache__"
    }
    allowed_v1_dirs = {
        "attention",
        "core",
        "engine",
        "executor",
        "fault_tolerance",
        "hisparse",
        "kv_hints",
        "kv_offload",
        "metrics",
        "pool",
        "sample",
        "simple_kv_offload",
        "spec_decode",
        "structured_output",
        "watermarking",
        "worker",
    }
    assert v1_dirs <= allowed_v1_dirs

    if is_standalone_pr2:
        forbidden_pr13_tokens = (
            "enable_layerwise_reuse",
            "num_layerwise_rooms",
            "enable_indexer_layerwise_reuse",
            "enable_swa_layerwise_reuse",
            "LayerwiseKVCacheConfigBuilder",
            "RoomSlotGate",
            "route_selector",
            "sparse_route_rules",
            "get_kv_cache_config_builder_cls",
        )
        for py_file in sorted(offload_pkg_dir.glob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            for tok in forbidden_pr13_tokens:
                assert tok not in src, (
                    f"Forbidden PR-1/PR-3 token {tok!r} in {py_file.name}"
                )


# ==============================================================================
# 2. Shared Foundation + Real KVCacheManager + Standalone PD DDR Bridge
# ==============================================================================


def test_foundation_real_kv_cache_manager_and_pd_ddr_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real KVCacheManager under enable_sparse_load=True and standalone PD DDR
    bridge.
    """
    import vllm.distributed as dist_mod

    block_size = 64
    main_spec = AttentionSpec(
        block_size=block_size, num_kv_heads=2, head_size=8, dtype=torch.float16
    )
    mamba_spec = MambaSpec(
        block_size=block_size, shapes=((4, 16),), dtypes=(torch.float16,)
    )
    hy_kv = KVCacheConfig(
        num_blocks=7,
        kv_cache_tensors=[],
        kv_cache_groups=[
            _make_group(["layers.0.self_attn"], main_spec),
            _make_group(
                ["layers.0.mamba"],
                mamba_spec,
                MambaManager,
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
    )
    vllm_hy = _make_vllm_config(
        block_size=block_size,
        enable_prefix_caching=True,
        extra_config={"enable_sparse_load": True, "num_ddr_blocks": 8},
    )
    sched_hy = PrefillOffloadConnector(vllm_hy, KVConnectorRole.SCHEDULER, hy_kv)
    mgr = KVCacheManager(
        kv_cache_config=hy_kv,
        max_model_len=1024,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        enable_caching=True,
    )
    sched_hy.bind_kv_cache_manager(mgr)
    assert vllm_hy.cache_config.enable_prefix_caching is True
    assert mgr.enable_caching is False
    assert mgr.mamba_shared_prefix_checkpoint is False
    if hasattr(mgr.coordinator, "enable_partial_hash_hits"):
        assert mgr.coordinator.enable_partial_hash_hits is False
    for single_mgr in mgr.coordinator.single_type_managers:
        assert single_mgr.enable_caching is False
        if isinstance(single_mgr, MambaManager):
            assert single_mgr.prefix_caching is True
        if hasattr(single_mgr, "shared_prefix_checkpoint"):
            assert single_mgr.shared_prefix_checkpoint is False
        if hasattr(single_mgr, "keep_decode_resume_state"):
            assert single_mgr.keep_decode_resume_state is False

    # 4-block (256-token) prompt fits in 6 usable blocks ONLY when Mamba allocates
    # sparse <= 2 blocks:
    toks = list(range(100, 356))
    r1 = _make_request("real_sp_1", toks)
    blks1 = mgr.allocate_slots(r1, 256)
    assert blks1 is not None and len(blks1.blocks[0]) == 4
    live_mamba1 = [b for b in blks1.blocks[1] if b.block_id != 0]
    assert 1 <= len(live_mamba1) <= 2
    mgr.free(r1)

    r2 = _make_request("real_sp_2", toks)
    computed_blks, num_comp, _ = mgr.get_computed_blocks(r2)
    assert num_comp == 0
    blks2 = mgr.allocate_slots(r2, 256, new_computed_blocks=computed_blks)
    assert blks2 is not None and len(blks2.blocks[0]) == 4
    live_mamba2 = [b for b in blks2.blocks[1] if b.block_id != 0]
    assert 1 <= len(live_mamba2) <= 2
    mgr.free(r2)
    assert (
        PrefillOffloadConfig.from_vllm_config(vllm_hy).enable_ddr_prefix_caching is True
    )

    # Standalone PD DDR bridge + `enable_sparse_load=True` export/hold/release + NIXL +
    # empty PP stage:
    pd_kv = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[_make_group(["layers.0.self_attn"], main_spec)],
    )
    vllm_pd = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_pd_ddr_bridge": True,
            "enable_sparse_load": True,
            "num_ddr_blocks": 4,
        },
    )
    sched_pd = PrefillOffloadConnector(vllm_pd, KVConnectorRole.SCHEDULER, pd_kv)
    work_pd = PrefillOffloadConnector(vllm_pd, KVConnectorRole.WORKER, pd_kv)
    gpu_t = torch.zeros((8, 2, block_size, 16), dtype=torch.float16)
    work_pd.register_kv_caches({"layers.0.self_attn": gpu_t})
    assert work_pd.requires_kv_delivery is True

    r_hold = _make_request("pd_sp_1", list(range(10, 138)))
    assert sched_pd.get_num_new_matched_tokens(r_hold, 0) == (0, False)
    sched_pd.update_state_after_alloc(r_hold, _make_kv_blocks(([1, 2],)), 0)
    meta_pd = sched_pd.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r_hold, ([1, 2],))],
            num_scheduled_tokens={"pd_sp_1": 128},
        )
    )
    work_pd.bind_connector_metadata(meta_pd)  # type: ignore[arg-type]
    work_pd.start_load_kv(None, request_ids=["pd_sp_1"])  # type: ignore[arg-type]
    work_pd.wait_for_layer_write("layers.0.self_attn")
    work_pd.save_kv_layer_write(
        "layers.0.self_attn",
        gpu_t,
        None,  # type: ignore[arg-type]
    )
    work_pd.wait_for_layer_load("layers.0.self_attn")
    work_pd.save_kv_layer("layers.0.self_attn", gpu_t, None)  # type: ignore[arg-type]
    work_pd.wait_for_save()

    r_hold.status = RequestStatus.FINISHED_STOPPED
    df, params = sched_pd.request_finished_all_groups(r_hold, ([1, 2],))
    assert df is False and params is not None
    exp = RequestDDRExport.from_kv_transfer_params(params)
    assert exp.total_tokens == 128
    assert sched_pd.complete_pd_transfer("pd_sp_1") is True

    nixl = _MockNixlAgent()
    assert (
        work_pd.worker_handler is not None
        and work_pd.worker_handler.pd_bridge is not None
    )
    work_pd.worker_handler.pd_bridge.register_with_nixl_agent(nixl)
    assert len(nixl.reg_calls) == 1
    work_pd.unregister_kv_caches()
    assert len(nixl.dereg_calls) == 1
    work_pd.shutdown()

    # Empty PP stage worker (`pp=2, rank=1, kv_caches={}`):
    vllm_pp2 = _make_vllm_config(
        block_size=block_size,
        pp=2,
        extra_config={
            "enable_pd_ddr_bridge": True,
            "enable_sparse_load": True,
            "num_ddr_blocks": 8,
        },
    )
    monkeypatch.setattr(
        dist_mod, "get_pp_group", lambda: SimpleNamespace(rank_in_group=1)
    )
    w_empty = PrefillOffloadConnector(vllm_pp2, KVConnectorRole.WORKER, pd_kv)
    w_empty.register_kv_caches({})
    assert w_empty.worker_handler is not None
    assert w_empty.worker_handler.local_worker_id == 1
    assert w_empty.worker_handler.pd_bridge is not None
    w_empty.shutdown()


# ==============================================================================
# 3. Sparse Topology Across 6 Models & TopKMultiBufferPool
# ==============================================================================


def test_sparse_topology_six_models_and_topk_multi_buffer_pool() -> None:
    """Verify SparseTopology across all 6 target models + TopKMultiBufferPool ring &
    fencing.
    """
    bs = 64
    s_main_1h = AttentionSpec(
        block_size=bs, num_kv_heads=1, head_size=16, dtype=torch.float16
    )
    s_main_4h = AttentionSpec(
        block_size=bs, num_kv_heads=4, head_size=16, dtype=torch.float16
    )
    s_idx = AttentionSpec(
        block_size=bs,
        num_kv_heads=1,
        head_size=8,
        head_size_v=0,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    s_idx_2h = AttentionSpec(
        block_size=128,
        num_kv_heads=2,
        head_size=8,
        head_size_v=0,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )

    # (1) DeepSeek-V3.2 (`first_k_dense_replace=2` -> FULL_EARLY, rest SPARSE_LATE
    # TOKEN_ROW):
    kv_32 = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            _make_group([f"layers.{lyr}.self_attn" for lyr in range(4)], s_main_1h),
            _make_group(
                [f"layers.{lyr}.self_attn.indexer.k_cache" for lyr in range(2, 4)],
                s_idx,
            ),
        ],
    )
    grps_32, _ = inspect_offload_groups(kv_32)
    v_32 = _make_vllm_config(
        block_size=bs,
        extra_config={"enable_sparse_load": True},
        hf_text_config=SimpleNamespace(
            model_type="deepseek_v32",
            num_hidden_layers=4,
            first_k_dense_replace=2,
            index_topk=2048,
        ),
    )
    t_32 = build_sparse_topology(
        v_32,
        grps_32,
        [f"layers.{lyr}.self_attn" for lyr in range(4)]
        + [f"layers.{lyr}.self_attn.indexer.k_cache" for lyr in range(2, 4)],
        PrefillOffloadConfig.from_vllm_config(v_32),
    )
    assert t_32.get_binding("layers.0.self_attn").bus_kind == SparseBusKind.FULL_EARLY  # type: ignore[union-attr]
    assert t_32.get_binding("layers.1.self_attn").bus_kind == SparseBusKind.FULL_EARLY  # type: ignore[union-attr]
    b32_2 = t_32.get_binding("layers.2.self_attn")
    assert (
        b32_2 is not None
        and b32_2.bus_kind == SparseBusKind.SPARSE_LATE
        and b32_2.granularity == SparseGranularity.TOKEN_ROW
    )

    # (2) GLM-5.2 / GLM-5.3-Flash (`index_topk_freq=4` + PP boundary orphan follower ->
    # FULL_EARLY):
    kv_glm = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            _make_group([f"layers.{lyr}.self_attn" for lyr in range(8)], s_main_1h),
            _make_group(
                [
                    "layers.0.self_attn.indexer.k_cache",
                    "layers.4.self_attn.indexer.k_cache",
                ],
                s_idx,
            ),
        ],
    )
    grps_glm, _ = inspect_offload_groups(kv_glm)
    v_glm = _make_vllm_config(
        block_size=bs,
        extra_config={"enable_sparse_load": True},
        hf_text_config=SimpleNamespace(
            model_type="glm_moe_dsa",
            num_hidden_layers=8,
            index_topk=2048,
            index_topk_freq=4,
            index_skip_topk_offset=0,
        ),
    )
    cfg_glm = PrefillOffloadConfig.from_vllm_config(v_glm)
    all_glm_layers = [f"layers.{lyr}.self_attn" for lyr in range(8)] + [
        "layers.0.self_attn.indexer.k_cache",
        "layers.4.self_attn.indexer.k_cache",
    ]
    t_glm = build_sparse_topology(v_glm, grps_glm, all_glm_layers, cfg_glm)
    assert t_glm.get_binding("layers.0.self_attn").bus_kind == SparseBusKind.SPARSE_LATE  # type: ignore[union-attr]
    for f in (1, 2, 3):
        bf = t_glm.get_binding(f"layers.{f}.self_attn")
        assert (
            bf is not None
            and bf.bus_kind == SparseBusKind.SPARSE_EARLY
            and bf.lookahead_delta == f
        )
        assert bf.producer_indexer_layer == "layers.0.self_attn.indexer.k_cache"
    assert t_glm.max_lookahead_delta == 3

    # PP orphan follower on stage 1 (no leader registered for layers 2..3 before layer 4
    # leader):
    t_glm_pp = build_sparse_topology(
        v_glm,
        grps_glm,
        [
            "layers.2.self_attn",
            "layers.3.self_attn",
            "layers.4.self_attn",
            "layers.5.self_attn",
            "layers.4.self_attn.indexer.k_cache",
        ],
        cfg_glm,
    )
    assert (
        t_glm_pp.get_binding("layers.2.self_attn").bus_kind == SparseBusKind.FULL_EARLY
    )  # type: ignore[union-attr]
    assert (
        t_glm_pp.get_binding("layers.3.self_attn").bus_kind == SparseBusKind.FULL_EARLY
    )  # type: ignore[union-attr]
    assert (
        t_glm_pp.get_binding("layers.4.self_attn").bus_kind == SparseBusKind.SPARSE_LATE
    )  # type: ignore[union-attr]
    assert (
        t_glm_pp.get_binding("layers.5.self_attn").bus_kind
        == SparseBusKind.SPARSE_EARLY
    )  # type: ignore[union-attr]

    # (3) Kimi-K3.1 (`3 KDA + 1 DSA`):
    mamba_spec = MambaSpec(block_size=bs, shapes=((4, 16),), dtypes=(torch.float16,))
    kv_km = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            _make_group(["layers.3.self_attn"], s_main_1h),
            _make_group(["layers.3.self_attn.indexer.k_cache"], s_idx),
            _make_group(
                [f"layers.{lyr}.kda" for lyr in range(3)],
                mamba_spec,
                MambaManager,
                MambaManager.config(enable_prefix_caching=False),
            ),
        ],
    )
    grps_km, has_unoff = inspect_offload_groups(kv_km)
    assert has_unoff is True
    v_km = _make_vllm_config(block_size=bs, extra_config={"enable_sparse_load": True})
    t_km = build_sparse_topology(
        v_km,
        grps_km,
        ["layers.3.self_attn", "layers.3.self_attn.indexer.k_cache"],
        PrefillOffloadConfig.from_vllm_config(v_km),
    )
    assert t_km.get_binding("layers.3.self_attn").bus_kind == SparseBusKind.SPARSE_LATE  # type: ignore[union-attr]
    assert (
        t_km.get_binding("layers.3.self_attn").granularity
        == SparseGranularity.TOKEN_ROW
    )  # type: ignore[union-attr]

    # (4) DeepSeek-V4 (`SWA` FULL_EARLY + C4 `fp8_ds_mla` COMPRESSED_STATE_ROW
    # SPARSE_LATE):
    c4_spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=512,
        dtype=torch.uint8,
        tokens_per_state=4,
        cache_dtype_str="fp8_ds_mla",
        alignment=576,
        model_version="deepseek_v4",
        state_content_bytes=584,
    )
    idx_c4 = AttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=8,
        head_size_v=0,
        tokens_per_state=4,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    kv_v4 = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            _make_group(["layers.0.self_attn"], c4_spec),
            _make_group(["layers.0.self_attn.indexer.k_cache"], idx_c4),
            _make_group(
                ["layers.0.self_attn.swa_cache"],
                s_main_1h,
                SlidingWindowManager,
                SlidingWindowManager.config(sliding_window=128),
            ),
        ],
    )
    grps_v4, _ = inspect_offload_groups(kv_v4)
    v_v4 = _make_vllm_config(block_size=256, extra_config={"enable_sparse_load": True})
    t_v4 = build_sparse_topology(
        v_v4,
        grps_v4,
        [
            "layers.0.self_attn",
            "layers.0.self_attn.indexer.k_cache",
            "layers.0.self_attn.swa_cache",
        ],
        PrefillOffloadConfig.from_vllm_config(v_v4),
    )
    bv4 = t_v4.get_binding("layers.0.self_attn")
    assert (
        bv4 is not None
        and bv4.bus_kind == SparseBusKind.SPARSE_LATE
        and bv4.granularity == SparseGranularity.COMPRESSED_STATE_ROW
    )
    assert t_v4.get_binding("layers.0.self_attn.swa_cache") is None

    # (5) MiniMax-M3 (`delta=0`), MiniMax-M4 (`delta=2` lookahead), & ROCm ATOM
    # (`use_index_cache=True`):
    kv_mm = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            _make_group([f"layers.{lyr}.self_attn" for lyr in range(6)], s_main_4h),
            _make_group(
                [f"layers.{lyr}.self_attn.index_cache" for lyr in range(6)], s_idx_2h
            ),
        ],
    )
    grps_mm, _ = inspect_offload_groups(kv_mm)
    reg_mm = [f"layers.{lyr}.self_attn" for lyr in range(6)] + [
        f"layers.{lyr}.self_attn.index_cache" for lyr in range(6)
    ]
    v_m3 = _make_vllm_config(
        block_size=bs,
        extra_config={"enable_sparse_load": True},
        hf_text_config=SimpleNamespace(
            index_block_size=128,
            index_topk_blocks=16,
            index_init_blocks=1,
            index_local_blocks=2,
            index_lookahead_layers=0,
        ),
    )
    t_m3 = build_sparse_topology(
        v_m3, grps_mm, reg_mm, PrefillOffloadConfig.from_vllm_config(v_m3)
    )
    bm3 = t_m3.get_binding("layers.0.self_attn")
    assert (
        bm3 is not None
        and bm3.bus_kind == SparseBusKind.SPARSE_LATE
        and bm3.granularity == SparseGranularity.BLOCK_KV_HEAD
    )
    assert (bm3.sparse_block_size, bm3.init_blocks, bm3.local_blocks) == (128, 1, 2)

    v_m4 = _make_vllm_config(
        block_size=bs,
        extra_config={"enable_sparse_load": True},
        hf_text_config=SimpleNamespace(
            index_block_size=128,
            index_topk_blocks=16,
            index_init_blocks=1,
            index_local_blocks=3,
            index_lookahead_layers=2,
        ),
    )
    t_m4 = build_sparse_topology(
        v_m4, grps_mm, reg_mm, PrefillOffloadConfig.from_vllm_config(v_m4)
    )
    assert t_m4.max_lookahead_delta == 2
    assert t_m4.get_binding("layers.0.self_attn").bus_kind == SparseBusKind.FULL_EARLY  # type: ignore[union-attr]
    assert t_m4.get_binding("layers.1.self_attn").bus_kind == SparseBusKind.FULL_EARLY  # type: ignore[union-attr]
    bm4_2 = t_m4.get_binding("layers.2.self_attn")
    assert (
        bm4_2 is not None
        and bm4_2.bus_kind == SparseBusKind.SPARSE_EARLY
        and bm4_2.lookahead_delta == 2
    )
    assert bm4_2.producer_indexer_layer == "layers.0.self_attn.index_cache"

    # ATOM (`use_index_cache=True` overrides GLM's `index_skip_topk_offset=2` even when
    # `index_topk` exists!):
    v_atom = _make_vllm_config(
        block_size=bs,
        extra_config={"enable_sparse_load": True},
        hf_text_config=SimpleNamespace(
            use_index_cache=True,
            num_hidden_layers=6,
            index_topk=16,
            index_topk_freq=3,
            index_block_size=128,
            index_topk_blocks=8,
            layer_types=["sparse_attention"] * 6,
        ),
    )
    t_atom = build_sparse_topology(
        v_atom, grps_mm, reg_mm, PrefillOffloadConfig.from_vllm_config(v_atom)
    )
    assert (
        t_atom.get_binding("layers.0.self_attn").bus_kind == SparseBusKind.SPARSE_LATE
    )  # type: ignore[union-attr]
    assert (
        t_atom.get_binding("layers.1.self_attn").bus_kind == SparseBusKind.SPARSE_EARLY
    )  # type: ignore[union-attr]
    assert (
        t_atom.get_binding("layers.1.self_attn").producer_indexer_layer
        == "layers.0.self_attn.index_cache"
    )  # type: ignore[union-attr]
    assert (
        t_atom.get_binding("layers.3.self_attn").bus_kind == SparseBusKind.SPARSE_LATE
    )  # type: ignore[union-attr]

    # MiniMax-M4 hybrid `layer_types` (`lookahead_delta=2`) forces explicit
    # `"full_attention"` to `FULL_EARLY`:
    kv_m4_hyb = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            _make_group([f"layers.{lyr}.self_attn" for lyr in range(4)], s_main_4h),
            _make_group(
                [f"layers.{lyr}.self_attn.index_cache" for lyr in range(4)], s_idx_2h
            ),
        ],
    )
    grps_m4_hyb, _ = inspect_offload_groups(kv_m4_hyb)
    v_m4_hyb = _make_vllm_config(
        block_size=bs,
        extra_config={"enable_sparse_load": True},
        hf_text_config=SimpleNamespace(
            index_block_size=128,
            index_topk_blocks=16,
            index_lookahead_layers=2,
            layer_types=[
                "minimax_m3_sparse",
                "minimax_m3_sparse",
                "minimax_m3_sparse",
                "full_attention",
            ],
        ),
    )
    t_m4_hyb = build_sparse_topology(
        v_m4_hyb,
        grps_m4_hyb,
        [f"layers.{lyr}.self_attn" for lyr in range(4)]
        + [f"layers.{lyr}.self_attn.index_cache" for lyr in range(4)],
        PrefillOffloadConfig.from_vllm_config(v_m4_hyb),
    )
    assert (
        t_m4_hyb.get_binding("layers.2.self_attn").bus_kind
        == SparseBusKind.SPARSE_EARLY
    )  # type: ignore[union-attr]
    assert (
        t_m4_hyb.get_binding("layers.3.self_attn").bus_kind == SparseBusKind.FULL_EARLY
    )  # type: ignore[union-attr]

    # (6) HY-V4-Flash (`kv_sharing_target_layer_name` target layers &
    # `"indexed_attention"` / `"sliding_attention"`):
    t_hy = build_sparse_topology(
        v_32,
        grps_32,
        [f"layers.{lyr}.self_attn" for lyr in range(4)]
        + [f"layers.{lyr}.self_attn.indexer.k_cache" for lyr in range(2, 4)],
        PrefillOffloadConfig.from_vllm_config(v_32),
        shared_kv_target_layers={"layers.2.self_attn"},
    )
    assert t_hy.get_binding("layers.2.self_attn").bus_kind == SparseBusKind.FULL_EARLY  # type: ignore[union-attr]
    assert t_hy.get_binding("layers.3.self_attn").bus_kind == SparseBusKind.SPARSE_LATE  # type: ignore[union-attr]

    # `R1-Test`: `HY-V4-Flash` `"indexed_attention"` / `"sliding_attention"`,
    # `GLM-5.3-Flash` `["linear_attention", "full_attention", ...]`,
    # and `DeepSeek-V3.2` `["full_attention"] * 4` (`first_k_dense_replace=2`):
    kv_r1 = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            _make_group([f"layers.{lyr}.self_attn" for lyr in range(4)], s_main_1h),
            _make_group(
                [f"layers.{lyr}.self_attn.indexer.k_cache" for lyr in range(4)], s_idx
            ),
        ],
    )
    grps_r1, _ = inspect_offload_groups(kv_r1)
    reg_r1 = [f"layers.{lyr}.self_attn" for lyr in range(4)] + [
        f"layers.{lyr}.self_attn.indexer.k_cache" for lyr in range(4)
    ]

    v_hy_r1 = _make_vllm_config(
        block_size=bs,
        extra_config={"enable_sparse_load": True},
        hf_text_config=SimpleNamespace(
            layer_types=[
                "indexed_attention",
                "sliding_attention",
                "indexed_attention",
                "indexed_attention",
            ],
            index_topk=2048,
        ),
    )
    t_hy_r1 = build_sparse_topology(
        v_hy_r1,
        grps_r1,
        reg_r1,
        PrefillOffloadConfig.from_vllm_config(v_hy_r1),
        shared_kv_target_layers={"layers.2.self_attn"},
    )
    assert (
        t_hy_r1.get_binding("layers.0.self_attn").bus_kind == SparseBusKind.SPARSE_LATE
    )  # type: ignore[union-attr]
    assert (
        t_hy_r1.get_binding("layers.1.self_attn").bus_kind == SparseBusKind.FULL_EARLY
    )  # type: ignore[union-attr]
    assert (
        t_hy_r1.get_binding("layers.2.self_attn").bus_kind == SparseBusKind.FULL_EARLY
    )  # type: ignore[union-attr]
    assert (
        t_hy_r1.get_binding("layers.3.self_attn").bus_kind == SparseBusKind.SPARSE_LATE
    )  # type: ignore[union-attr]

    v_glm_r1 = _make_vllm_config(
        block_size=bs,
        extra_config={"enable_sparse_load": True},
        hf_text_config=SimpleNamespace(
            model_type="glm_moe_dsa",
            num_hidden_layers=4,
            index_topk=2048,
            index_topk_freq=2,
            index_skip_topk_offset=1,
            layer_types=[
                "linear_attention",
                "full_attention",
                "full_attention",
                "full_attention",
            ],
        ),
    )
    t_glm_r1 = build_sparse_topology(
        v_glm_r1,
        grps_r1,
        [f"layers.{lyr}.self_attn" for lyr in range(1, 4)]
        + ["layers.1.self_attn.indexer.k_cache"],
        PrefillOffloadConfig.from_vllm_config(v_glm_r1),
    )
    assert (
        t_glm_r1.get_binding("layers.1.self_attn").bus_kind == SparseBusKind.SPARSE_LATE
    )  # type: ignore[union-attr]
    assert (
        t_glm_r1.get_binding("layers.2.self_attn").bus_kind
        == SparseBusKind.SPARSE_EARLY
    )  # type: ignore[union-attr]
    assert (
        t_glm_r1.get_binding("layers.3.self_attn").bus_kind
        == SparseBusKind.SPARSE_EARLY
    )  # type: ignore[union-attr]

    v_ds32_r1 = _make_vllm_config(
        block_size=bs,
        extra_config={"enable_sparse_load": True},
        hf_text_config=SimpleNamespace(
            model_type="deepseek_v32",
            num_hidden_layers=4,
            first_k_dense_replace=2,
            index_topk=2048,
            layer_types=["full_attention"] * 4,
        ),
    )
    t_ds32_r1 = build_sparse_topology(
        v_ds32_r1,
        grps_r1,
        reg_r1,
        PrefillOffloadConfig.from_vllm_config(v_ds32_r1),
    )
    assert (
        t_ds32_r1.get_binding("layers.0.self_attn").bus_kind == SparseBusKind.FULL_EARLY
    )  # type: ignore[union-attr]
    assert (
        t_ds32_r1.get_binding("layers.1.self_attn").bus_kind == SparseBusKind.FULL_EARLY
    )  # type: ignore[union-attr]
    assert (
        t_ds32_r1.get_binding("layers.2.self_attn").bus_kind
        == SparseBusKind.SPARSE_LATE
    )  # type: ignore[union-attr]
    assert (
        t_ds32_r1.get_binding("layers.3.self_attn").bus_kind
        == SparseBusKind.SPARSE_LATE
    )  # type: ignore[union-attr]

    # `TopKMultiBufferPool`: Delta=0 -> 2 slots; Delta=2 -> 3 slots, ring wraparound +
    # event fencing:
    p0 = TopKMultiBufferPool(max_lookahead_delta=0, device=torch.device("cpu"))
    assert p0.num_buffers == 2
    p2 = TopKMultiBufferPool(max_lookahead_delta=2, device=torch.device("cpu"))
    assert p2.num_buffers == 3
    comp_s = StreamHandle("comp", torch.device("cpu"))
    h2d_s = StreamHandle("h2d", torch.device("cpu"))
    h0 = p2.stage_producer_topk(
        "idx0", torch.tensor([[1, 2]], dtype=torch.int32), ("c2",), comp_s
    )
    h1 = p2.stage_producer_topk(
        "idx1", torch.tensor([[3, 4]], dtype=torch.int32), ("c3",), comp_s
    )
    h2 = p2.stage_producer_topk(
        "idx2", torch.tensor([[5, 6]], dtype=torch.int32), ("c4",), comp_s
    )
    assert (h0.slot_idx, h1.slot_idx, h2.slot_idx) == (0, 1, 2)
    p2.mark_slot_consumed(h0, h2d_s)
    h3 = p2.stage_producer_topk(
        "idx3", torch.tensor([[7, 8]], dtype=torch.int32), ("c5",), comp_s
    )
    assert h3.slot_idx == 0 and h0.ready_event.name != h3.ready_event.name
    assert any("topk_consumed:idx0:slot0" in ev for ev in comp_s.waited_events)


# ==============================================================================
# 4. `build_sparse_state_mask` & `SparseByteLayerMover`
# ==============================================================================


def test_sparse_mask_variants_and_sparse_mover_scatter() -> None:
    """Verify mask granularity, head-major, shardq, decode-first reorder, & exact sparse
    scatter.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload.metadata import (
        ReqGroupLoadSpan,
    )

    stream = StreamHandle("h2d", torch.device("cpu"))
    # Mix full span + mixed decode/prefill reorder + shardq_gather_indices:
    spans = [
        ReqGroupLoadSpan(
            req_id="pre_1",
            query_tokens=4,
            history_tokens=128,
            first_logical_block=0,
            page_offset=0,
            num_pages=2,
            force_full_load=False,
        ),
        ReqGroupLoadSpan(
            req_id="dec_1",
            query_tokens=1,
            history_tokens=64,
            first_logical_block=0,
            page_offset=2,
            num_pages=1,
            force_full_load=False,
        ),
        ReqGroupLoadSpan(
            req_id="full_1",
            query_tokens=2,
            history_tokens=64,
            first_logical_block=0,
            page_offset=3,
            num_pages=1,
            force_full_load=True,
        ),
    ]
    ctx = prepare_group_sparse_context(
        spans,
        total_pages=4,
        device=torch.device("cpu"),
        decode_first_reorder_threshold=1,
    )
    # Reordered rows: [dec_1(0), pre_1(1..4), full_1(5..6)] -> gather picks dec_1(row 0)
    # & pre_1(row 1):
    assert [s.req_id for s in ctx.spans] == ["dec_1", "pre_1", "full_1"]
    spec_tok = LayerLayoutSpec("l0", 0, 64, 1, 1, 64, 32, 2048, 2048, 512, 2048)
    b_tok = LayerSparseBinding(
        "l0",
        0,
        SparseBusKind.SPARSE_LATE,
        SparseGranularity.TOKEN_ROW,
        "idx0",
        0,
        1,
        0,
        0,
        1,
    )
    topk_tok = torch.tensor([[5, -1], [70, 999]], dtype=torch.int32)
    mask_skip = build_sparse_state_mask(
        topk_tok,
        ctx,
        spec_tok,
        b_tok,
        stream,
        shardq_gather_indices=torch.tensor([0, 1], dtype=torch.int64),
        skip_force_full_spans=True,
    )
    assert int(mask_skip[3].sum().item()) == 0  # skipped force_full_load span
    assert mask_skip[2, 0, 5].item() == 1 and int(mask_skip[2].sum().item()) == 1
    assert (
        mask_skip[1, 0, 6].item() == 1 and int(mask_skip[0:2].sum().item()) == 1
    )  # 70 -> blk 1 state 6; 999 filtered

    mask_full = build_sparse_state_mask(
        topk_tok,
        ctx,
        spec_tok,
        b_tok,
        stream,
        shardq_gather_indices=torch.tensor([0, 1], dtype=torch.int64),
        skip_force_full_spans=False,
    )
    assert torch.all(mask_full[3] == 1)

    # COMPRESSED_STATE_ROW (`DeepSeek-V4` C4 `tps=4`):
    spec_c4 = LayerLayoutSpec("l_c4", 0, 256, 4, 1, 64, 584, 37376, 37440, 576, 37440)
    b_c4 = LayerSparseBinding(
        "l_c4",
        0,
        SparseBusKind.SPARSE_LATE,
        SparseGranularity.COMPRESSED_STATE_ROW,
        "idx_c4",
        0,
        4,
        0,
        0,
        4,
    )
    ctx_c4 = prepare_group_sparse_context(
        [ReqGroupLoadSpan("c4", 2, 256, 0, 0, 1, False)],
        total_pages=1,
        device=torch.device("cpu"),
    )
    m_c4 = build_sparse_state_mask(
        torch.tensor([[3, 10], [-1, 10]], dtype=torch.int32),
        ctx_c4,
        spec_c4,
        b_c4,
        stream,
    )
    assert torch.nonzero(m_c4[0, 0]).flatten().tolist() == [3, 10]

    # BLOCK_KV_HEAD (`MiniMax` head-major `head_major=True` vs row-major
    # `head_major=False`, `init_blocks` + `local_blocks`):
    spec_mm = LayerLayoutSpec("l_mm", 0, 64, 1, 4, 64, 32, 8192, 8192, 512, 8192)
    b_mm = LayerSparseBinding(
        "l_mm",
        0,
        SparseBusKind.SPARSE_LATE,
        SparseGranularity.BLOCK_KV_HEAD,
        "idx_mm",
        0,
        16,
        1,
        2,
        1,
    )
    ctx_mm = prepare_group_sparse_context(
        [ReqGroupLoadSpan("mm", 1, 64, 0, 0, 1, False)],
        total_pages=1,
        device=torch.device("cpu"),
    )
    # 2 index heads broadcast to 4 KV heads: idx_h=0 -> kv_h=[0,1] selects blk 1
    # [16..32), idx_h=1 -> kv_h=[2,3] selects blk 2 [32..48)
    # Plus mandatory init_blocks=1 [0..16) and local_blocks=1 [48..64) across all 4 KV
    # heads!
    tk_hm = torch.tensor([[[1]], [[2]]], dtype=torch.int32)  # [2 idx_h, 1 row, 1 k]
    m_hm = build_sparse_state_mask(
        tk_hm, ctx_mm, spec_mm, b_mm, stream, head_major=True
    )
    tk_rm = tk_hm.transpose(0, 1).contiguous()
    m_rm = build_sparse_state_mask(
        tk_rm, ctx_mm, spec_mm, b_mm, stream, head_major=False
    )
    assert torch.equal(m_hm, m_rm)
    assert torch.all(m_hm[0, :, :16] == 1) and torch.all(m_hm[0, :, 48:64] == 1)
    assert torch.all(m_hm[0, 0:2, 16:32] == 1) and torch.all(m_hm[0, 0:2, 32:48] == 0)
    assert torch.all(m_hm[0, 2:4, 32:48] == 1) and torch.all(m_hm[0, 2:4, 16:32] == 0)

    # `SparseByteLayerMover` scatter across `(B, H, N, C)` verifies exact K+V &
    # untouched unselected cells:
    attn_spec_mm = AttentionSpec(
        block_size=64, num_kv_heads=4, head_size=8, dtype=torch.float16
    )
    kv_cfg = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[_make_group(["l_sp"], attn_spec_mm)],
    )
    grps, _ = inspect_offload_groups(kv_cfg)
    cfg = PrefillOffloadConfig.from_vllm_config(
        _make_vllm_config(
            block_size=64,
            extra_config={
                "num_ddr_blocks": 4,
                "enable_sparse_load": True,
                "enable_transfer_diagnostics": True,
            },
        )
    )
    pool = DDRStoragePool(
        cfg,
        grps,
        {"l_sp"},
        4,
        use_pin_memory=False,
        tp_rank=0,
        pp_rank=0,
        engine_id="sp_mv",
    )
    mover = SparseByteLayerMover(
        torch.device("cpu"),
        cfg.fg_copy_num_blocks,
        cfg.bg_copy_num_blocks,
        record_diagnostics=True,
    )
    buf = pool.get_layer_buffer("l_sp")

    gpu_kv = torch.zeros((4, 4, 64, 16), dtype=torch.float16)
    ref_k, ref_v = _gen_layer_kv(2, 64, 4, 8)
    _write_kv_into_cache(gpu_kv, [1], 64, ref_k, ref_v, 0, 64)
    view = build_gpu_layer_view(gpu_kv, buf)
    ev_d = mover.launch_d2h(view, src_gpu_blocks=[1], dst_ddr_blocks=[0])
    mover.sync_d2h_stream()

    gpu_kv.zero_()
    ev_h = mover.launch_sparse_h2d(
        view,
        src_ddr_blocks=[0],
        dst_gpu_blocks=[2],
        state_mask=m_hm,
        foreground=True,
        wait_event=ev_d,
    )
    mover.current_compute_stream().wait_event(ev_h)

    got_k, got_v = _read_kv_from_cache(gpu_kv, [2], 64, 64, 8)
    # Head 0 selected [0..32) and [48..64); [32..48) MUST stay exact zero:
    assert torch.equal(got_k[:32, 0:2], ref_k[:32, 0:2]) and torch.equal(
        got_v[:32, 0:2], ref_v[:32, 0:2]
    )
    assert torch.all(got_k[32:48, 0:2] == 0) and torch.all(got_v[32:48, 0:2] == 0)
    assert torch.equal(got_k[48:64, 0:2], ref_k[48:64, 0:2]) and torch.equal(
        got_v[48:64, 0:2], ref_v[48:64, 0:2]
    )
    # Head 2 selected [0..16) and [32..64); [16..32) MUST stay exact zero:
    assert torch.all(got_k[16:32, 2:4] == 0) and torch.all(got_v[16:32, 2:4] == 0)
    assert torch.equal(got_k[32:64, 2:4], ref_k[32:64, 2:4]) and torch.equal(
        got_v[32:64, 2:4], ref_v[32:64, 2:4]
    )
    assert (
        torch.all(gpu_kv[0] == 0)
        and torch.all(gpu_kv[1] == 0)
        and torch.all(gpu_kv[3] == 0)
    )

    sp_diags = [d for d in mover.diagnostics if d.is_masked]
    assert len(sp_diags) == 1 and sp_diags[0].is_sparse is True  # type: ignore[attr-defined]
    assert 0 < sp_diags[0].selected_states < sp_diags[0].candidate_states
    pool.shutdown()


# ==============================================================================
# 5. E2E Standalone Sparse Load: Multi-Chunk Holes, Early Subset & Fallback
# ==============================================================================


def test_e2e_sparse_load_chunks_early_subset_and_fallback() -> None:
    """Verify standalone multi-chunk sparse refill, early dense subset, & synchronous
    fallback.
    """
    block_size = 64
    num_layers = 2
    main_l = [f"layers.{lyr}.self_attn" for lyr in range(num_layers)]
    idx_l = [f"layers.{lyr}.self_attn.indexer.k_cache" for lyr in range(num_layers)]
    main_s = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    idx_s = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=8,
        head_size_v=0,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    kv_cfg = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[_make_group(main_l, main_s), _make_group(idx_l, idx_s)],
    )
    vllm_cfg = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_sparse_load": True,
            "sparse_min_history_tokens": 128,
            "reload_chunk_history": False,
            "num_ddr_blocks": 16,
            "enable_transfer_diagnostics": True,
        },
        hf_text_config=SimpleNamespace(
            model_type="deepseek_v32",
            num_hidden_layers=num_layers,
            first_k_dense_replace=0,
            index_topk=2048,
        ),
    )
    sched = PrefillOffloadConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    work = PrefillOffloadConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    caches = {
        **{m: torch.zeros((16, 1, block_size, 8), dtype=torch.float16) for m in main_l},
        **{ix: torch.zeros((16, 1, block_size, 8), dtype=torch.uint8) for ix in idx_l},
    }
    work.register_kv_caches(caches)
    assert work.worker_handler is not None and work.worker_handler.mover is not None

    # Turn 1: Populate 150 tokens -> [0..128) full blocks (1, 2) saved to DDR:
    prompt_150 = list(range(100, 250))
    ref_m = {lyr: _gen_layer_kv(lyr + 1, 150, 1, 4) for lyr in range(num_layers)}
    ref_x = {lyr: _gen_u8(lyr + 3, 150, 1, 8) for lyr in range(num_layers)}
    r1 = _make_request("t1", prompt_150)
    assert sched.get_num_new_matched_tokens(r1, 0) == (0, False)
    sched.update_state_after_alloc(r1, _make_kv_blocks(([1, 2, 3], [1, 2, 3])), 0)
    m1 = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r1, ([1, 2, 3], [1, 2, 3]))],
            num_scheduled_tokens={"t1": 150},
        )
    )
    work.bind_connector_metadata(m1)  # type: ignore[arg-type]
    work.start_load_kv(None, request_ids=["t1"])  # type: ignore[arg-type]
    for lyr in range(num_layers):
        work.wait_for_layer_write(idx_l[lyr])
        _write_u8_into_cache(
            caches[idx_l[lyr]], [1, 2, 3], block_size, ref_x[lyr], 0, 150
        )
        work.save_kv_layer_write(
            idx_l[lyr],
            caches[idx_l[lyr]],
            None,  # type: ignore[arg-type]
        )
        work.wait_for_layer_load(idx_l[lyr])
        work.save_kv_layer(
            idx_l[lyr],
            caches[idx_l[lyr]],
            None,  # type: ignore[arg-type]
        )
        work.wait_for_layer_write(main_l[lyr])
        _write_kv_into_cache(
            caches[main_l[lyr]],
            [1, 2, 3],
            block_size,
            ref_m[lyr][0],
            ref_m[lyr][1],
            0,
            150,
        )
        work.save_kv_layer_write(
            main_l[lyr],
            caches[main_l[lyr]],
            None,  # type: ignore[arg-type]
        )
        work.wait_for_layer_load(main_l[lyr])
        work.save_kv_layer(
            main_l[lyr],
            caches[main_l[lyr]],
            None,  # type: ignore[arg-type]
        )
    work.wait_for_save()
    sched.request_finished_all_groups(r1, ([1, 2, 3], [1, 2, 3]))

    # Turn 2: hit 128 tokens + 122 new tokens (=250 tokens), split into Chunk 1 (q=50) +
    # Chunk 2 (q=72)
    # concurrently with a short-history full_1 request (hit=64 ->
    # force_full_load=True!):
    for t in caches.values():
        t.zero_()
    prompt_long = prompt_150[:128] + list(range(1000, 1122))
    r_sp = _make_request("t2_sp", prompt_long)
    assert sched.get_num_new_matched_tokens(r_sp, 0) == (128, False)
    sched.update_state_after_alloc(r_sp, _make_kv_blocks(([4, 5, 6], [4, 5, 6])), 128)

    r_full = _make_request("t2_full", prompt_150[:64] + list(range(2000, 2064)))
    assert sched.get_num_new_matched_tokens(r_full, 0) == (64, False)
    sched.update_state_after_alloc(r_full, _make_kv_blocks(([7, 8], [7, 8])), 64)

    m2_c1 = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[
                _make_new_req_data(
                    r_sp, ([4, 5, 6], [4, 5, 6]), num_computed_tokens=128
                ),
                _make_new_req_data(r_full, ([7, 8], [7, 8]), num_computed_tokens=64),
            ],
            num_scheduled_tokens={"t2_sp": 50, "t2_full": 64},
        )
    )
    assert isinstance(m2_c1, PrefillOffloadMetadata)
    work.bind_connector_metadata(m2_c1)
    work.start_load_kv(None, request_ids=["t2_sp", "t2_full"])  # type: ignore[arg-type]
    # Early dense subset already preloaded `r_full`'s page (blk 7) ahead of Hook ②!
    assert main_l[0] in work.worker_handler._early_dense_prefetched_layers
    got_full_k, got_full_v = _read_kv_from_cache(
        caches[main_l[0]], [7], block_size, 64, 4
    )
    assert torch.equal(got_full_k, ref_m[0][0][:64]) and torch.equal(
        got_full_v, ref_m[0][1][:64]
    )

    # Layer 0 Hook ② selects ONLY [5, 70] for `t2_sp`; layer 1 skips Hook ② to test
    # `only_remaining_pages=True` fallback!
    work.wait_for_layer_load(idx_l[0])
    work.on_indexer_topk_ready(
        idx_l[0], torch.tensor([[5, 70]] * 50, dtype=torch.int32)
    )
    work.wait_for_layer_load(main_l[0])
    got0_k, got0_v = _read_kv_from_cache(caches[main_l[0]], [4, 5], block_size, 128, 4)
    assert torch.equal(got0_k[5], ref_m[0][0][5]) and torch.equal(
        got0_k[70], ref_m[0][0][70]
    )
    assert torch.all(got0_k[19] == 0) and torch.all(
        got0_v[19] == 0
    )  # hole left empty in Chunk 1!

    # Layer 1 falls back synchronously (`only_remaining_pages=True`) & loads all `t2_sp`
    # pages [4, 5]:
    work.wait_for_layer_load(idx_l[1])
    work.wait_for_layer_load(main_l[1])
    got1_k, got1_v = _read_kv_from_cache(caches[main_l[1]], [4, 5], block_size, 128, 4)
    assert torch.equal(got1_k, ref_m[1][0][:128]) and torch.equal(
        got1_v, ref_m[1][1][:128]
    )
    work.wait_for_save()

    # Chunk 2 of `t2_sp`: `ext_ranges_by_group` scatters new Top-K [19, 99] into Chunk
    # 1's holes on layer 0!
    m2_c2 = sched.build_connector_meta(
        _make_scheduler_output(
            cached_reqs=CachedRequestData(
                req_ids=["t2_sp"],
                new_token_ids=[[]],
                new_block_ids=[([9], [9])],
                num_computed_tokens=[178],
                num_output_tokens=[0],
            ),
            num_scheduled_tokens={"t2_sp": 72},
        )
    )
    work.bind_connector_metadata(m2_c2)  # type: ignore[arg-type]
    work.start_load_kv(None, request_ids=["t2_sp"])  # type: ignore[arg-type]
    work.wait_for_layer_load(idx_l[0])
    work.on_indexer_topk_ready(
        idx_l[0], torch.tensor([[19, 99]] * 72, dtype=torch.int32)
    )
    work.wait_for_layer_load(main_l[0])
    got0_c2_k, got0_c2_v = _read_kv_from_cache(
        caches[main_l[0]], [4, 5], block_size, 128, 4
    )
    assert torch.equal(got0_c2_k[19], ref_m[0][0][19]) and torch.equal(
        got0_c2_v[19], ref_m[0][1][19]
    )
    assert torch.equal(got0_c2_k[99], ref_m[0][0][99]) and torch.equal(
        got0_c2_v[99], ref_m[0][1][99]
    )
    work.shutdown()


# ==============================================================================
# 6. Upstream Hook ①/②/③ Parity Across CUDA, ROCm, CPU & MiniMax
# ==============================================================================


def test_hooks_parity_cuda_rocm_cpu_and_minimax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Hook ①/②/③ non-idempotent 1:1 safety + `on_indexer_topk_ready` across all
    indexers.
    """
    from vllm.model_executor.layers import sparse_attn_indexer as sai_mod
    from vllm.model_executor.layers.attention.kv_transfer_utils import (
        maybe_wait_kv_layer_load,
    )

    if "vllm.platforms.rocm" not in sys.modules:
        monkeypatch.setitem(
            sys.modules,
            "vllm.platforms.rocm",
            SimpleNamespace(
                _ON_GFX942=False,
                _ON_GFX950=False,
                _ON_GFX1151=False,
                _ON_RDNA=False,
                on_gfx942=lambda: False,
                on_gfx950=lambda: False,
                on_gfx1250=lambda: False,
                on_rdna=lambda: False,
                get_cdna_version=lambda: 0,
            ),
        )
    from vllm.model_executor import custom_op as custom_op_mod
    from vllm.models.glm5next.nvidia import sparse_indexer as glm_nv_mod

    monkeypatch.delitem(
        custom_op_mod.op_registry, "sparse_attn_indexer_kpool", raising=False
    )
    from vllm.models.deepseek_v32.amd import rocm as ds32_rocm_mod
    from vllm.models.glm5next.amd import sparse_indexer as glm_amd_mod
    from vllm.models.hy_v4_flash.nvidia import compressed_indexer as hy_idx_mod
    from vllm.models.kimi_k3.amd import dsa as kimi_amd_mod
    from vllm.models.minimax_m3.amd import indexer_msa as mm_msa_mod
    from vllm.models.minimax_m3.common import indexer as mm_idx_mod
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as rocm_aiter_mod
    from vllm.v1.attention.ops import rocm_paged_mxfp4_indexer as rocm_mxfp4_mod

    class _NonIdempotentHook2Spy:
        def __init__(self) -> None:
            self.load_counts: dict[str, int] = {}
            self.save_counts: dict[str, int] = {}
            self.topk_calls: list[tuple[str, tuple[int, ...], bool]] = []

        def reset(self) -> None:
            self.load_counts.clear()
            self.save_counts.clear()
            self.topk_calls.clear()
            if hasattr(self, "write_wait_counts"):
                self.write_wait_counts.clear()
            if hasattr(self, "write_save_counts"):
                self.write_save_counts.clear()

        def has_connector_metadata(self) -> bool:
            return True

        def wait_for_layer_write(
            self, layer_name: str, fallback_to_load: bool = False
        ) -> None:
            del fallback_to_load
            if not hasattr(self, "write_wait_counts"):
                self.write_wait_counts: dict[str, int] = {}
            self.write_wait_counts[layer_name] = (
                self.write_wait_counts.get(layer_name, 0) + 1
            )

        def save_kv_layer_write(self, layer_name: str, kv_cache: Any, md: Any) -> None:
            del kv_cache, md
            if not hasattr(self, "write_save_counts"):
                self.write_save_counts: dict[str, int] = {}
            self.write_save_counts[layer_name] = (
                self.write_save_counts.get(layer_name, 0) + 1
            )

        def wait_for_layer_load(self, layer_name: str) -> None:
            cnt = self.load_counts.get(layer_name, 0) + 1
            if cnt > 1:
                raise AssertionError(
                    f"Duplicate wait_for_layer_load({layer_name!r}) #{cnt}"
                )
            self.load_counts[layer_name] = cnt

        def save_kv_layer(self, layer_name: str, kv_cache: Any, md: Any) -> None:
            del kv_cache, md
            cnt = self.save_counts.get(layer_name, 0) + 1
            if cnt > 1:
                raise AssertionError(f"Duplicate save_kv_layer({layer_name!r}) #{cnt}")
            self.save_counts[layer_name] = cnt

        def on_indexer_topk_ready(
            self,
            indexer_layer_name: str,
            topk_indices: torch.Tensor,
            attn_metadata: Any = None,
            *,
            head_major: bool = False,
            **kwargs: Any,
        ) -> None:
            del attn_metadata, kwargs
            self.topk_calls.append(
                (indexer_layer_name, tuple(topk_indices.shape), head_major)
            )

    spy = _NonIdempotentHook2Spy()
    monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", spy)
    monkeypatch.setattr(
        "vllm.model_executor.layers.attention.kv_transfer_utils.is_v1_kv_transfer_group",
        lambda: True,
    )
    monkeypatch.setattr(
        "vllm.models.minimax_m3.common.indexer.has_kv_transfer_group",
        lambda: True,
        raising=False,
    )

    idx_md = DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([2], dtype=torch.int32),
        max_seq_len=2,
        slot_mapping=torch.tensor([0, 1], dtype=torch.int64),
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=0,
        num_prefill_tokens=0,
        prefill=None,
    )
    dec_meta = DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([[4]], dtype=torch.int32),
        max_seq_len=4,
        slot_mapping=torch.tensor([0, 1], dtype=torch.int64),
        num_decodes=1,
        num_decode_tokens=2,
        num_prefills=0,
        num_prefill_tokens=0,
        prefill=None,
        decode=SimpleNamespace(  # type: ignore[arg-type]
            decode_lens=torch.tensor([2], dtype=torch.int32),
            requires_padding=False,
            per_req_decode_lens=torch.tensor([2], dtype=torch.int32),
            decode_is_uniform=True,
            write_max_decode_len=2,
            seq_lens=torch.tensor([[4]], dtype=torch.int32),
            block_table=torch.zeros((1, 1), dtype=torch.int32),
            schedule_metadata=None,
        ),
    )
    amd_map = {
        "ds.idx": idx_md,
        "ds_cpu.idx": idx_md,
        "ds32_rocm.main": idx_md,
        "ds32_rocm.idx": idx_md,
        "rocm_aiter.idx": idx_md,
        "rocm_mxfp4.idx": idx_md,
        "glm_nv.idx": idx_md,
        "glm_amd.idx": dec_meta,
        "glm_amd.tail": dec_meta,
        "kimi_amd.idx": idx_md,
        "hy.k_cache": idx_md,
        "hy.tail_cache": idx_md,
    }
    sm_map = {k: idx_md.slot_mapping for k in amd_map}

    def _rec_insert(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        assert kv_transfer_state._KV_CONNECTOR_AGENT.load_counts

    for mod in (sai_mod, glm_nv_mod):
        monkeypatch.setattr(mod, "use_fused_mqa_topk", lambda **kw: False)
    monkeypatch.setattr(
        sai_mod, "maybe_gather_indexer_k", lambda k, sm, *a, **kw: (k, sm)
    )
    monkeypatch.setattr(
        sai_mod.ops, "indexer_k_quant_and_cache", _rec_insert, raising=False
    )
    monkeypatch.setattr(
        glm_nv_mod,
        "ops",
        SimpleNamespace(indexer_k_quant_and_cache=_rec_insert),
        raising=False,
    )
    monkeypatch.setattr(glm_nv_mod, "mqa_logits_use_mx_scales", lambda: False)
    monkeypatch.setattr(rocm_aiter_mod, "indexer_k_quant_and_cache_triton", _rec_insert)
    monkeypatch.setattr(
        rocm_aiter_mod,
        "rocm_fp8_paged_mqa_logits",
        lambda q_quant, kv_c, w, seq_lens, bt, sm, **kw: torch.zeros(
            (q_quant.shape[0], 4), dtype=torch.float32
        ),
    )

    kv_t = torch.zeros((2, 8), dtype=torch.uint8)
    hidden = torch.zeros((2, 4), dtype=torch.float16)
    qq = torch.zeros((2, 1, 8), dtype=torch.uint8)
    weights = torch.zeros((2, 1), dtype=torch.float32)
    topk_buf = torch.zeros((2, 4), dtype=torch.int32)

    with override_forward_context(
        ForwardContext(no_compile_layers={}, attn_metadata=amd_map, slot_mapping=sm_map)
    ):
        # 1. `sparse_attn_indexer` (CUDA path, `skip_k_cache_insert=True` and `False`):
        maybe_wait_kv_layer_load("ds.idx")
        sai_mod.sparse_attn_indexer(
            hidden,
            "ds.idx",
            kv_t,
            qq,
            None,
            None,
            weights,
            128,
            "ue8m0",
            4,
            8,
            16,
            2,
            topk_buf,
            True,
            False,
            False,
            "",
        )
        assert spy.load_counts["ds.idx"] == 1 and spy.save_counts["ds.idx"] == 1
        assert spy.topk_calls == [("ds.idx", (2, 4), False)]

        spy.reset()
        sai_mod.sparse_attn_indexer(
            hidden,
            "ds.idx",
            kv_t,
            qq,
            None,
            torch.zeros((2, 8), dtype=torch.float16),
            weights,
            128,
            "ue8m0",
            4,
            8,
            16,
            2,
            topk_buf,
            False,
            False,
            False,
            "",
        )
        assert spy.load_counts["ds.idx"] == 1 and spy.save_counts["ds.idx"] == 1
        assert spy.topk_calls == [("ds.idx", (2, 4), False)]

        # 2. `SparseAttnIndexer.forward_cpu`:
        sai_cpu = object.__new__(sai_mod.SparseAttnIndexer)
        sai_cpu.use_fp4_cache = False
        sai_cpu.dcp_world_size = 1
        sai_cpu.use_pcp = False
        sai_cpu.skip_k_cache_insert = True
        sai_cpu.topk_tokens = 4
        sai_cpu.topk_indices_buffer = topk_buf
        sai_cpu.k_cache = SimpleNamespace(prefix="ds_cpu.idx", kv_cache=kv_t)
        spy.reset()
        maybe_wait_kv_layer_load("ds_cpu.idx")
        sai_cpu.forward_cpu(hidden, qq, None, weights)
        assert spy.load_counts["ds_cpu.idx"] == 1 and spy.save_counts["ds_cpu.idx"] == 1
        assert spy.topk_calls == [("ds_cpu.idx", (2, 4), False)]

        # 3. `rocm_aiter_sparse_attn_indexer` (`skip_k_cache_insert=True` & `False`, NO
        # manual pre-wait):
        spy.reset()
        rocm_aiter_mod.rocm_aiter_sparse_attn_indexer(
            hidden,
            "rocm_aiter.idx",
            kv_t,
            qq,
            None,
            weights,
            128,
            "ue8m0",
            4,
            8,
            16,
            2,
            topk_buf,
            True,
        )
        assert (
            spy.load_counts.get("rocm_aiter.idx", 0) == 0
            and spy.save_counts["rocm_aiter.idx"] == 1
        )
        assert spy.topk_calls == [("rocm_aiter.idx", (2, 4), False)]

        spy.reset()
        rocm_aiter_mod.rocm_aiter_sparse_attn_indexer(
            hidden,
            "rocm_aiter.idx",
            kv_t,
            qq,
            torch.zeros((2, 8), dtype=torch.float16),
            weights,
            128,
            "ue8m0",
            4,
            8,
            16,
            2,
            topk_buf,
            False,
        )
        assert (
            spy.load_counts["rocm_aiter.idx"] == 1
            and spy.save_counts["rocm_aiter.idx"] == 1
        )
        assert spy.topk_calls == [("rocm_aiter.idx", (2, 4), False)]

        # 3b. `DeepseekV32MLAAttention._fused_attention` (MQA `index_q is not None` &
        # `use_mha=True, skip_scoring=True`):
        monkeypatch.setattr(ds32_rocm_mod, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(
            ds32_rocm_mod, "fused_norm_rope", lambda pos, qc, *a, **kw: qc
        )
        monkeypatch.setattr(
            ds32_rocm_mod,
            "fused_q",
            lambda pos, qpe, rcs, iq, *a, **kw: (
                iq,
                weights,
                torch.zeros((2, 1, 8), dtype=torch.float16),
            ),
        )
        ds32_rocm = object.__new__(ds32_rocm_mod.DeepseekV32MLAAttention)
        ds32_rocm.layer_name = "ds32_rocm.main"
        ds32_rocm.kv_cache = kv_t
        ds32_rocm._k_scale = None
        ds32_rocm._k_scale_float = 1.0
        ds32_rocm._q_scale = None
        ds32_rocm.kv_cache_dtype = "auto"
        ds32_rocm._fp8_kv = False
        ds32_rocm._fp8_kv_needs_view = False
        ds32_rocm._index_rope_interleave = 1
        ds32_rocm.skip_topk = False
        ds32_rocm.use_pcp = False
        ds32_rocm._dense_mha_metadata_layer_name = "ds32_rocm.main"
        ds32_rocm.num_local_heads = 1
        ds32_rocm.qk_head_dim = 8
        ds32_rocm.qk_nope_head_dim = 4
        ds32_rocm.qk_rope_head_dim = 4
        ds32_rocm.topk_indices_buffer = topk_buf
        ds32_rocm.q_a_layernorm = SimpleNamespace(
            weight=torch.ones(4), variance_epsilon=1e-6
        )
        ds32_rocm.kv_a_layernorm = SimpleNamespace(
            weight=torch.ones(4), variance_epsilon=1e-6
        )
        ds32_rocm.rotary_emb = SimpleNamespace(cos_sin_cache=torch.ones((4, 8)))
        ds32_rocm.indexer_rope_emb = SimpleNamespace(cos_sin_cache=torch.ones((4, 8)))
        ds32_rocm.q_b_proj = lambda qc: (torch.zeros((2, 8), dtype=torch.float16), None)
        ds32_rocm._compute_ql_nope = lambda qc: (
            torch.zeros((2, 1, 4), dtype=torch.float16),
            torch.zeros((2, 1, 4), dtype=torch.float16),
        )
        ds32_rocm._build_q_for_attn = lambda qln, mq, na: mq
        ds32_rocm._compute_uv_out = lambda ao, out, na: None
        ds32_rocm.forward_impl = lambda *a, **kw: None
        ds32_rocm.impl = SimpleNamespace(
            forward_mqa=lambda q, kv, md, self_ref: (
                torch.zeros((2, 1, 4), dtype=torch.float16),
                None,
            )
        )
        ds32_rocm.indexer = SimpleNamespace(
            k_norm=SimpleNamespace(weight=torch.ones(4), bias=torch.zeros(4), eps=1e-6),
            k_cache=SimpleNamespace(
                prefix="ds32_rocm.idx", kv_cache=kv_t, uses_shuffled_layout=False
            ),
            softmax_scale=1.0,
            n_head=1,
            head_dim=4,
            wq_b=lambda qc: (torch.zeros((2, 4), dtype=torch.float16), None),
        )
        ds32_rocm._run_indexer = lambda *a, **kw: spy.on_indexer_topk_ready(
            "ds32_rocm.idx", topk_buf
        )

        # MQA (`index_q is not None`):
        spy.reset()
        spy.supports_split_kv_write_hook = True
        amd_map["ds32_rocm.main"] = SimpleNamespace(num_actual_tokens=2)
        ds32_rocm._use_sparse_mha = lambda md: False
        monkeypatch.setattr(
            ds32_rocm_mod, "should_skip_indexer_scoring", lambda md, cg: False
        )
        ds32_rocm._fused_attention(
            torch.tensor([0, 1], dtype=torch.int64),
            hidden,
            torch.zeros((2, 4), dtype=torch.float16),
            torch.zeros((2, 4), dtype=torch.float16),
            torch.zeros((2, 4), dtype=torch.float16),
            weights,
            torch.zeros((2, 4), dtype=torch.float16),
        )
        assert spy.load_counts == {"ds32_rocm.idx": 1, "ds32_rocm.main": 1}
        assert spy.write_wait_counts == {"ds32_rocm.main": 1}
        assert spy.write_save_counts == {"ds32_rocm.main": 1, "ds32_rocm.idx": 1}
        assert spy.save_counts == {"ds32_rocm.main": 1}
        assert spy.topk_calls == [("ds32_rocm.idx", (2, 4), False)]

        # `use_mha=True, skip_scoring=True` (`index_q is None`):
        spy.reset()
        ds32_rocm._use_sparse_mha = lambda md: True
        monkeypatch.setattr(
            ds32_rocm_mod, "should_skip_indexer_scoring", lambda md, cg: True
        )
        ds32_rocm._fused_attention(
            torch.tensor([0, 1], dtype=torch.int64),
            hidden,
            torch.zeros((2, 4), dtype=torch.float16),
            torch.zeros((2, 4), dtype=torch.float16),
            torch.zeros((2, 4), dtype=torch.float16),
            weights,
            torch.zeros((2, 4), dtype=torch.float16),
        )
        assert spy.load_counts == {"ds32_rocm.idx": 1, "ds32_rocm.main": 1}
        assert spy.save_counts == {"ds32_rocm.idx": 1, "ds32_rocm.main": 1}
        assert spy.topk_calls == []
        spy.supports_split_kv_write_hook = False

        # 4. `rocm_mxfp4_sparse_attn_indexer`:
        spy.reset()
        monkeypatch.setattr(
            rocm_mxfp4_mod,
            "_layer",
            lambda *a, **kw: SimpleNamespace(
                metadata=SimpleNamespace(prefill=None, decode=None)
            ),
        )
        monkeypatch.setattr(rocm_mxfp4_mod, "_fill_topk_rows", lambda *a, **kw: None)
        rocm_mxfp4_mod.rocm_mxfp4_sparse_attn_indexer(
            hidden,
            "rocm_mxfp4.idx",
            kv_t,
            qq,
            torch.zeros((2, 1), dtype=torch.int32),
            weights,
            4,
            8,
            16,
            topk_buf,
        )
        assert spy.save_counts["rocm_mxfp4.idx"] == 1
        assert spy.topk_calls == [("rocm_mxfp4.idx", (2, 4), False)]

        # 5. `glm5next` NVIDIA & AMD (`decode_rows_self_filled=True` + standard):
        spy.reset()
        glm_nv_mod.sparse_attn_indexer_kpool(
            hidden,
            "glm_nv.idx",
            kv_t,
            qq,
            None,
            torch.zeros((2, 8), dtype=torch.float16),
            weights,
            128,
            "ue8m0",
            4,
            8,
            16,
            2,
            topk_buf,
            False,
        )
        assert spy.load_counts["glm_nv.idx"] == 1 and spy.save_counts["glm_nv.idx"] == 1
        assert spy.topk_calls == [("glm_nv.idx", (2, 4), False)]

        monkeypatch.setattr(
            glm_amd_mod,
            "kpool_ops",
            SimpleNamespace(
                kpool_decode_update_and_maybe_write_cache_batched=lambda *a, **kw: None,
                expand_pools_and_append_tail=lambda *a, **kw: None,
                kpool_seed_tail_cache=lambda *a, **kw: None,
            ),
        )
        monkeypatch.setattr(
            glm_amd_mod, "get_indexer_topk", lambda backend: lambda *a, **kw: None
        )
        monkeypatch.setattr(
            glm_amd_mod, "_kpool_decode_topk_backend", lambda *a, **kw: "mock"
        )
        spy.reset()
        glm_amd_mod.sparse_attn_indexer_kpool(
            hidden,
            "glm_amd.idx",
            kv_t,
            qq,
            None,
            torch.zeros((2, 8), dtype=torch.float16),
            weights,
            128,
            "ue8m0",
            4,
            8,
            16,
            2,
            topk_buf,
            False,
            gate_score=torch.zeros((2, 8), dtype=torch.float16),
            compress_ape=torch.zeros((2, 8), dtype=torch.float16),
            index_kpool=2,
            positions=torch.tensor([0, 1], dtype=torch.int64),
            tail_kv_cache=torch.ones((2, 8), dtype=torch.uint8),
            tail_prefix="glm_amd.tail",
        )
        assert (
            spy.load_counts["glm_amd.idx"] == 1 and spy.save_counts["glm_amd.idx"] == 1
        )
        assert (
            spy.load_counts["glm_amd.tail"] == 1
            and spy.save_counts["glm_amd.tail"] == 1
        )
        assert spy.topk_calls == [("glm_amd.idx", (2, 4), False)]

        # 5b. `glm5next` NVIDIA & AMD `index_kpool=2` + `topk_buf.shape[1] ==
        # topk_tokens + 1` + `shardq_rows`:
        topk_buf_k2 = torch.zeros((4, 5), dtype=torch.int32)
        hidden_4 = torch.zeros((4, 4), dtype=torch.float16)
        qq_4 = torch.zeros((4, 1, 8), dtype=torch.uint8)
        weights_4 = torch.zeros((4, 1), dtype=torch.float32)
        sm_4 = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        pref_k2_md = DeepseekV32IndexerMetadata(
            seq_lens=torch.tensor([4], dtype=torch.int32),
            max_seq_len=4,
            slot_mapping=sm_4,
            num_decodes=0,
            num_decode_tokens=0,
            num_prefills=1,
            num_prefill_tokens=4,
            prefill=SimpleNamespace(  # type: ignore[arg-type]
                max_prefill_seq_len=2,
                shardq_gather_indices=torch.tensor([0, 2], dtype=torch.int64),
                chunks=[],
            ),
        )
        amd_map["glm_nv.idx"] = pref_k2_md
        amd_map["glm_amd.idx"] = pref_k2_md
        sm_map["glm_nv.idx"] = sm_4
        sm_map["glm_amd.idx"] = sm_4
        fake_ws = SimpleNamespace(
            get_simultaneous=lambda *specs: [
                torch.zeros(s, dtype=dt) for s, dt in specs
            ]
        )
        for mod, lname in ((glm_nv_mod, "glm_nv.idx"), (glm_amd_mod, "glm_amd.idx")):
            monkeypatch.setattr(mod, "current_workspace_manager", lambda: fake_ws)
            monkeypatch.setattr(mod, "_fill_causal_indices", lambda *a, **kw: None)
            if mod is glm_nv_mod:
                monkeypatch.setattr(
                    mod,
                    "kpool_ops",
                    SimpleNamespace(
                        kpool_seed_tail_cache=lambda *a, **kw: None,
                    ),
                    raising=False,
                )
            monkeypatch.setattr(mod, "_kpool_compress_insert", lambda *a, **kw: None)
            spy.reset()
            mod.sparse_attn_indexer_kpool(
                hidden_4,
                lname,
                kv_t,
                qq_4,
                None,
                torch.zeros((4, 8), dtype=torch.float16),
                weights_4,
                128,
                "ue8m0",
                4,
                8,
                16,
                4,
                topk_buf_k2,
                False,
                gate_score=torch.zeros((4, 8), dtype=torch.float16),
                compress_ape=torch.zeros((4, 8), dtype=torch.float16),
                index_kpool=2,
                positions=torch.tensor([0, 1, 0, 1], dtype=torch.int64),
            )
            assert spy.topk_calls == [(lname, (2, 5), False)]

        # 6. `MiniMaxM3Indexer.forward` & `MiniMaxM3MSAIndexer.forward` ->
        # `_maybe_emit_minimax_topk_ready`:
        mm_idx = object.__new__(mm_idx_mod.MiniMaxM3Indexer)
        torch.nn.Module.__init__(mm_idx)
        mm_impl = lambda q: (None, None)
        mm_impl.index_cache = SimpleNamespace(prefix="mm.index_cache")  # type: ignore[attr-defined]
        mm_impl.topk_indices_buffer = torch.zeros((8, 4, 2), dtype=torch.int32)  # type: ignore[attr-defined]
        mm_idx.impl = mm_impl  # type: ignore[assignment]

        spy.reset()
        monkeypatch.setattr(mm_idx_mod.current_platform, "is_rocm", lambda: False)
        mm_idx.forward(torch.zeros((3, 4), dtype=torch.float16))
        assert spy.topk_calls == [("mm.index_cache", (3, 4, 2), False)]

        msa_idx = object.__new__(mm_msa_mod.MiniMaxM3MSAIndexer)
        torch.nn.Module.__init__(msa_idx)
        msa_impl = lambda q, **kw: (None, None)
        msa_impl.index_cache = SimpleNamespace(prefix="mm_msa.index_cache")  # type: ignore[attr-defined]
        msa_impl.topk_indices_buffer = torch.zeros((4, 8, 2), dtype=torch.int32)  # type: ignore[attr-defined]
        msa_idx.impl = msa_impl  # type: ignore[assignment]

        spy.reset()
        monkeypatch.setattr(mm_idx_mod.current_platform, "is_rocm", lambda: True)
        msa_idx.forward(torch.zeros((3, 4), dtype=torch.float16))
        assert spy.topk_calls == [("mm_msa.index_cache", (4, 3, 2), True)]

        # 7. `FlashCompressedIndexer.forward` (`hy_v4_flash`):
        fake_ip_meta = hy_idx_mod.IndexPoolMetadata(
            num_actual_tokens=2,
            max_seq_len=4,
            block_table=torch.zeros((1, 1), dtype=torch.int32),
            query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
            seq_lens=torch.tensor([2], dtype=torch.int32),
        )
        amd_map["hy.k_cache"] = fake_ip_meta
        amd_map["hy.tail_cache"] = fake_ip_meta
        hy_idx = object.__new__(hy_idx_mod.FlashCompressedIndexer)
        torch.nn.Module.__init__(hy_idx)
        hy_idx.ratio = 4
        hy_idx.num_heads = 2
        hy_idx.rope_dim = 4
        hy_idx.rope_parameters = None
        hy_idx.eps = 1e-6
        hy_idx.max_model_len = 16
        hy_idx.logits_budget = 1024
        hy_idx.varlen = False
        hy_idx.num_sms = 1
        hy_idx.group_budget = 1
        hy_idx.topk_indices_buffer = torch.zeros((2, 4), dtype=torch.int32)
        hy_idx.k_cache = SimpleNamespace(prefix="hy.k_cache", kv_cache=kv_t)
        hy_idx.tail_cache = SimpleNamespace(
            prefix="hy.tail_cache", kv_cache=torch.ones((2, 8), dtype=torch.uint8)
        )
        hy_idx.token_key_projection = lambda h: (
            torch.zeros((2, 128), dtype=torch.float32),
            None,
        )
        hy_idx.token_key_norm = lambda x: x
        hy_idx.query_projection = lambda qc: (
            torch.zeros((2, 256), dtype=torch.float32),
            None,
        )
        hy_idx.head_weight_projection = lambda h: (
            torch.zeros((2, 2), dtype=torch.float32),
            None,
        )
        hy_idx.intra_group_ape = None
        monkeypatch.setattr(
            hy_idx_mod,
            "prepare_groups",
            lambda *a, **kw: (
                torch.empty((0,)),
                torch.zeros((0,), dtype=torch.int64),
                torch.zeros((0,), dtype=torch.int64),
                torch.zeros((0,), dtype=torch.int64),
                torch.zeros((0,), dtype=torch.bool),
                torch.zeros((2,), dtype=torch.int64),
                torch.zeros((2, 1), dtype=torch.int32),
                torch.tensor([2, 2], dtype=torch.int32),
                torch.zeros((2, 1), dtype=torch.bool),
            ),
        )
        monkeypatch.setattr(hy_idx_mod, "write_tails", lambda *a, **kw: None)
        monkeypatch.setattr(hy_idx_mod, "rotate_indexer", lambda x, *a, **kw: x)
        monkeypatch.setattr(
            hy_idx_mod,
            "fwht_quantize",
            lambda q: (
                torch.zeros((q.shape[0], 128), dtype=torch.uint8),
                torch.ones((2, 2), dtype=torch.float32),
            ),
        )
        monkeypatch.setattr(
            hy_idx_mod, "mqa_logits_mx_inputs", lambda q, ks, w, dt: (None, w)
        )
        monkeypatch.setattr(
            hy_idx_mod, "get_paged_mqa_logits_metadata", lambda *a, **kw: None
        )
        monkeypatch.setattr(
            hy_idx_mod,
            "fp8_fp4_paged_mqa_logits",
            lambda *a, **kw: torch.zeros((2, 4), dtype=torch.float32),
        )
        monkeypatch.setattr(
            hy_idx_mod,
            "select_groups",
            lambda *a, **kw: torch.zeros((2, 1), dtype=torch.int32),
        )
        monkeypatch.setattr(
            hy_idx_mod,
            "expand_groups",
            lambda *a, **kw: torch.zeros((2, 4), dtype=torch.int32),
        )
        spy.reset()
        hy_idx.forward(
            hidden,
            torch.zeros((2, 4), dtype=torch.float16),
            torch.tensor([0, 1], dtype=torch.int64),
        )
        assert spy.load_counts == {"hy.k_cache": 1, "hy.tail_cache": 1}
        assert spy.save_counts == {"hy.k_cache": 1, "hy.tail_cache": 1}
        assert spy.topk_calls == [("hy.k_cache", (2, 4), False)]

        # 8. `kimi_k3.amd.dsa._fp4_indexer`:
        monkeypatch.setattr(kimi_amd_mod, "store_keys", lambda *a, **kw: None)
        spy.reset()
        kimi_amd_mod._fp4_indexer(
            torch.zeros((2, 1, 8), dtype=torch.uint8),
            torch.zeros((2, 8), dtype=torch.float16),
            weights,
            kv_t,
            topk_buf,
            "kimi_amd.idx",
            16,
        )
        assert spy.load_counts == {"kimi_amd.idx": 1}
        assert spy.save_counts == {"kimi_amd.idx": 1}
        assert spy.topk_calls == [("kimi_amd.idx", (2, 4), False)]


# ==============================================================================
# 7. CUDA Triton UVA Sparse Mask + Masked Scatter Roundtrip
# ==============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_pr2_sparse_triton_uva() -> None:
    """PR-2 CUDA Triton `_mark_*_topk_mask_kernel` & `_uva_sparse_masked_copy_4d_kernel`
    test.
    """
    device = torch.device("cuda:0")
    block_size = 64
    main_s = AttentionSpec(
        block_size=block_size, num_kv_heads=2, head_size=8, dtype=torch.float16
    )
    idx_s = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=8,
        head_size_v=0,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    kv_cfg = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            _make_group(["layers.0.self_attn"], main_s),
            _make_group(["layers.0.self_attn.indexer.k_cache"], idx_s),
        ],
    )
    vllm_cfg = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_sparse_load": True,
            "sparse_min_history_tokens": 64,
            "num_ddr_blocks": 8,
        },
        hf_text_config=SimpleNamespace(
            index_block_size=16,
            index_topk_blocks=4,
            index_init_blocks=1,
            index_local_blocks=1,
        ),
    )
    sched = PrefillOffloadConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    work = PrefillOffloadConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    c_main = torch.zeros((8, 2, block_size, 16), dtype=torch.float16, device=device)
    c_idx = torch.zeros((8, 1, block_size, 8), dtype=torch.uint8, device=device)
    work.register_kv_caches(
        {"layers.0.self_attn": c_main, "layers.0.self_attn.indexer.k_cache": c_idx}
    )

    r1 = _make_request("cu_sp_1", list(range(10, 74)))
    ref_k, ref_v = _gen_layer_kv(0, 64, 2, 8)
    _write_kv_into_cache(
        c_main, [1], block_size, ref_k.to(device), ref_v.to(device), 0, 64
    )
    sched.get_num_new_matched_tokens(r1, 0)
    sched.update_state_after_alloc(r1, _make_kv_blocks(([1], [1])), 0)
    m1 = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r1, ([1], [1]))],
            num_scheduled_tokens={"cu_sp_1": 64},
        )
    )
    work.bind_connector_metadata(m1)  # type: ignore[arg-type]
    work.start_load_kv(None, request_ids=["cu_sp_1"])  # type: ignore[arg-type]
    work.wait_for_layer_load("layers.0.self_attn")
    work.save_kv_layer("layers.0.self_attn", c_main, None)  # type: ignore[arg-type]
    work.wait_for_save()
    sched.request_finished_all_groups(r1, ([1], [1]))

    c_main.zero_()
    r2 = _make_request("cu_sp_2", list(range(10, 74)) + [999])
    assert sched.get_num_new_matched_tokens(r2, 0) == (64, False)
    sched.update_state_after_alloc(r2, _make_kv_blocks(([2], [2])), 64)
    m2 = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r2, ([2], [2]), num_computed_tokens=64)],
            num_scheduled_tokens={"cu_sp_2": 1},
        )
    )
    work.bind_connector_metadata(m2)  # type: ignore[arg-type]
    work.start_load_kv(None, request_ids=["cu_sp_2"])  # type: ignore[arg-type]
    work.on_indexer_topk_ready(
        "layers.0.self_attn.indexer.k_cache",
        torch.tensor([[1]], dtype=torch.int32, device=device),
    )
    work.wait_for_layer_load("layers.0.self_attn")
    torch.accelerator.synchronize()
    got_k, got_v = _read_kv_from_cache(c_main.cpu(), [2], block_size, 64, 8)
    assert torch.equal(got_k[:32], ref_k[:32]) and torch.equal(got_v[:32], ref_v[:32])
    assert torch.equal(got_k[48:64], ref_k[48:64]) and torch.equal(
        got_v[48:64], ref_v[48:64]
    )
    assert torch.all(got_k[32:48] == 0) and torch.all(got_v[32:48] == 0)
    work.shutdown()
