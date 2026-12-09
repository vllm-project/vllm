# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU/Mock unit & integration tests for PR-1 (`PrefillOffloadConnector` Foundation +
Layerwise Slot Reuse).
"""

from __future__ import annotations

import mmap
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
    KVConnectorBase_V1,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload import (
    DDRLayerRegionDescriptor,
    GroupDDRExport,
    LayerLayoutSpec,
    LayerPrefetchAction,
    LayerwiseKVCacheConfigBuilder,
    OffloadGroupRole,
    PrefillOffloadConfig,
    PrefillOffloadConnector,
    PrefillOffloadMetadata,
    PrefillOffloadWorkerMetadata,
    RequestDDRExport,
    RoomSlotGate,
    SchedulerDDRBridge,
    SlidingWindowSlotGate,
    WorkerDDRBridge,
    color_rotated_layers,
    inspect_offload_groups,
)
from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload import (
    ddr_pool as ddr_pool_mod,
)
from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload.ddr_pool import (
    DDRStoragePool,
    GroupDDRBlockAllocator,
    classify_layer_role,
)
from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload.mover import (
    EventHandle,
    RawByteLayerMover,
    StreamHandle,
    TransferDiagnosticRecord,
    build_gpu_layer_view,
)
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.platforms import current_platform
from vllm.platforms.interface import Platform
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
from vllm.v1.core.kv_cache_utils import (
    KVCacheBlock,
)
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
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
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.worker.utils import allocate_kv_cache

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
    max_model_len: int = 16384,
    disable_hybrid_kv_cache_manager: bool = False,
    kv_connector_name: str = "PrefillOffloadConnector",
    speculative_config: Any | None = None,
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
            max_num_batched_tokens=16384,
            max_model_len=max_model_len,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
        ),
        device_config=DeviceConfig("cpu"),
        kv_transfer_config=KVTransferConfig(
            kv_connector=kv_connector_name,
            kv_role="kv_producer",
            engine_id="pr1_node_0",
            kv_connector_extra_config=extra_config or {},
        ),
    )
    cfg.scheduler_config.disable_hybrid_kv_cache_manager = (
        disable_hybrid_kv_cache_manager
    )
    cfg.speculative_config = speculative_config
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
    return ((layer_idx * 37 + t * 13 + h * 7 + d * 3 + 1) % 251).to(torch.uint8)


def _write_kv_into_cache(
    cache: torch.Tensor,
    block_ids: list[int],
    block_size: int,
    k_toks: torch.Tensor,
    v_toks: torch.Tensor,
    tok_start: int,
    tok_end: int,
) -> None:
    assert cache.ndim == 4
    head_dim = k_toks.shape[-1]
    for t in range(tok_start, tok_end):
        blk = block_ids[t // block_size]
        off = t % block_size
        cache[blk, :, off, :head_dim].copy_(k_toks[t])
        cache[blk, :, off, head_dim:].copy_(v_toks[t])


def _read_kv_from_cache(
    cache: torch.Tensor,
    block_ids: list[int],
    block_size: int,
    num_tokens: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    ks: list[torch.Tensor] = []
    vs: list[torch.Tensor] = []
    for t in range(num_tokens):
        blk = block_ids[t // block_size]
        off = t % block_size
        ks.append(cache[blk, :, off, :head_dim].clone())
        vs.append(cache[blk, :, off, head_dim:].clone())
    return torch.stack(ks, dim=0), torch.stack(vs, dim=0)


def _write_u8_into_cache(
    cache: torch.Tensor,
    block_ids: list[int],
    block_size: int,
    src_toks: torch.Tensor,
    tok_start: int,
    tok_end: int,
) -> None:
    assert cache.ndim == 4
    for t in range(tok_start, tok_end):
        blk = block_ids[t // block_size]
        off = t % block_size
        cache[blk, :, off, :].copy_(src_toks[t])


def _read_u8_from_cache(
    cache: torch.Tensor,
    block_ids: list[int],
    block_size: int,
    num_tokens: int,
) -> torch.Tensor:
    out: list[torch.Tensor] = []
    for t in range(num_tokens):
        blk = block_ids[t // block_size]
        off = t % block_size
        out.append(cache[blk, :, off, :].clone())
    return torch.stack(out, dim=0)


class _MockNixlAgent:
    def __init__(self) -> None:
        self.get_calls: list[tuple[list[tuple[int, int, int, str]], str]] = []
        self.reg_calls: list[Any] = []
        self.reg_backends: list[Any] = []
        self.dereg_calls: list[Any] = []

    def get_reg_descs(
        self, caches_data: list[tuple[int, int, int, str]], mem_type: str
    ) -> list[Any]:
        self.get_calls.append((list(caches_data), mem_type))
        return [("REG", mem_type, len(caches_data), list(caches_data))]

    def register_memory(self, descs: Any, backends: Any = None) -> None:
        self.reg_calls.append(descs)
        self.reg_backends.append(backends)

    def deregister_memory(self, descs: Any) -> None:
        self.dereg_calls.append(descs)


# ==============================================================================
# 1. Foundation Registration, Config Validation, Module Isolation & Zero Core Diff
# ==============================================================================


def test_factory_registration_config_and_module_isolation() -> None:
    """Verify registration, HMA, PR-1 config bounds, exports, module isolation, and 0
    core diff.
    """
    cls = KVConnectorFactory.get_connector_class_by_name("PrefillOffloadConnector")
    assert cls is PrefillOffloadConnector
    assert issubclass(cls, SupportsHMA)
    assert cls.supports_sleep_mode({}) is False
    assert cls.requires_piecewise_for_cudagraph({}) is True

    # Context parallelism (PCP > 1 / DCP > 1) rejected:
    for tp, pcp, dcp in ((1, 2, 1), (2, 1, 2), (2, 2, 2)):
        with pytest.raises(ValueError, match="Context Parallelism"):
            PrefillOffloadConfig.from_vllm_config(
                _make_vllm_config(tp=tp, pcp=pcp, dcp=dcp)
            )

    # PP > 1 requires explicit `num_ddr_blocks`; TP+PP+DP/EP succeeds when set:
    with pytest.raises(ValueError, match="num_ddr_blocks"):
        PrefillOffloadConfig.from_vllm_config(_make_vllm_config(pp=2))
    cfg_tp_pp = PrefillOffloadConfig.from_vllm_config(
        _make_vllm_config(tp=2, pp=2, extra_config={"num_ddr_blocks": 16})
    )
    assert cfg_tp_pp.num_ddr_blocks == 16

    # Rejects `num_speculative_tokens > 1` when any layerwise reuse is active:
    with pytest.raises(ValueError, match="num_speculative_tokens"):
        PrefillOffloadConfig.from_vllm_config(
            _make_vllm_config(
                extra_config={"enable_layerwise_reuse": True},
                speculative_config=SimpleNamespace(num_speculative_tokens=2),
            )
        )

    # PD bridge defaults & enforces `strict_admission_backpressure=True` and
    # `keep_tail_for_pd_handoff=True`:
    pd_cfg = PrefillOffloadConfig.from_vllm_config(
        _make_vllm_config(extra_config={"enable_pd_ddr_bridge": True})
    )
    assert pd_cfg.strict_admission_backpressure is True
    assert pd_cfg.keep_tail_for_pd_handoff is True
    for bad_key in ("strict_admission_backpressure", "keep_tail_for_pd_handoff"):
        with pytest.raises(ValueError, match=bad_key):
            PrefillOffloadConfig.from_vllm_config(
                _make_vllm_config(
                    extra_config={"enable_pd_ddr_bridge": True, bad_key: False}
                )
            )

    # Layerwise room reuse configs (`B_main`, `B_idx`, `B_swa`):
    base_cfg = PrefillOffloadConfig.from_vllm_config(_make_vllm_config())
    assert base_cfg.any_layerwise_reuse is False
    assert base_cfg.rooms_for_role(OffloadGroupRole.MAIN) is None
    assert base_cfg.rooms_for_role(OffloadGroupRole.INDEXER) is None
    assert base_cfg.rooms_for_role(OffloadGroupRole.SLIDING_WINDOW) is None
    assert (
        PrefillOffloadConnector.get_kv_cache_config_builder_cls(_make_vllm_config())
        is None
    )

    inh_cfg = PrefillOffloadConfig.from_vllm_config(
        _make_vllm_config(
            extra_config={
                "enable_layerwise_reuse": True,
                "num_layerwise_rooms": 4,
                "enable_indexer_layerwise_reuse": True,
                "enable_swa_layerwise_reuse": True,
            }
        )
    )
    assert inh_cfg.num_indexer_rooms == 4 and inh_cfg.num_swa_rooms == 4
    assert inh_cfg.rooms_for_role(OffloadGroupRole.MAIN) == 4
    assert inh_cfg.rooms_for_role(OffloadGroupRole.INDEXER) == 4
    assert inh_cfg.rooms_for_role(OffloadGroupRole.SLIDING_WINDOW) == 4

    for flag in (
        "enable_layerwise_reuse",
        "enable_indexer_layerwise_reuse",
        "enable_swa_layerwise_reuse",
    ):
        st = PrefillOffloadConfig.from_vllm_config(
            _make_vllm_config(extra_config={flag: True})
        )
        assert st.any_layerwise_reuse is True
        assert st.reload_chunk_history is True
        assert st.strict_admission_backpressure is True
        with pytest.raises(ValueError, match="reload_chunk_history=True"):
            PrefillOffloadConfig.from_vllm_config(
                _make_vllm_config(
                    extra_config={flag: True, "reload_chunk_history": False}
                )
            )
        with pytest.raises(ValueError, match="strict_admission_backpressure=True"):
            PrefillOffloadConfig.from_vllm_config(
                _make_vllm_config(
                    extra_config={flag: True, "strict_admission_backpressure": False}
                )
            )

    for room_key in ("num_layerwise_rooms", "num_indexer_rooms", "num_swa_rooms"):
        with pytest.raises(ValueError, match=">= 2"):
            PrefillOffloadConfig.from_vllm_config(
                _make_vllm_config(extra_config={room_key: 1})
            )

    repo_root = Path(__file__).resolve().parents[4]
    offload_pkg_dir = (
        repo_root
        / "vllm"
        / "distributed"
        / "kv_transfer"
        / "kv_connector"
        / "v1"
        / "prefill_offload"
    )
    is_standalone_pr1 = not (offload_pkg_dir / "hybrid_confluence.py").exists()

    # PR-1 module isolation: zero sparse-load/topk symbols & `is_masked` neutral
    # diagnostic field!
    diag = TransferDiagnosticRecord("h2d", "l0", 1, 0, 8, "h2d_stream")
    assert hasattr(diag, "is_masked")
    if is_standalone_pr1:
        assert not hasattr(base_cfg, "enable_sparse_load")
        assert not hasattr(base_cfg, "sparse_min_history_tokens")
        assert not hasattr(PrefillOffloadConnector, "on_indexer_topk_ready")
        assert not hasattr(KVConnectorBase_V1, "on_indexer_topk_ready")
        assert not hasattr(diag, "is_sparse")
    assert callable(inspect_offload_groups)
    assert all(
        sym is not None
        for sym in (
            DDRLayerRegionDescriptor,
            GroupDDRExport,
            LayerLayoutSpec,
            LayerPrefetchAction,
            LayerwiseKVCacheConfigBuilder,
            PrefillOffloadWorkerMetadata,
            RequestDDRExport,
            RoomSlotGate,
            SchedulerDDRBridge,
            SlidingWindowSlotGate,
            WorkerDDRBridge,
        )
    )

    # Zero `vllm/v1/core/` intrusion against `d39baa181` (shallow-clone safe),
    # allowlisted `vllm/v1/` top-level directories, & zero PR-2/PR-3 symbols on disk
    # (PR-1 standalone):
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
        core_diff = subprocess.check_output(
            ["git", "diff", "--name-only", "d39baa181", "--", "vllm/v1/core"],
            cwd=repo_root,
            text=True,
        )
        assert core_diff.strip() == ""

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

    if is_standalone_pr1:
        forbidden_pr23_tokens = (
            "enable_sparse_load",
            "topk_pool",
            "sparse_mask",
            "sparse_topology",
            "route_selector",
            "on_indexer_topk_ready",
        )
        for py_file in sorted(offload_pkg_dir.glob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            for tok in forbidden_pr23_tokens:
                assert tok not in src, (
                    f"Forbidden PR-2/PR-3 token {tok!r} in {py_file.name}"
                )


# ==============================================================================
# 2. DDR Pool Classification, LRU, Pinning, Backpressure, /dev/shm TP & CoW
# ==============================================================================


def test_ddr_pool_classification_lru_pinning_tp_shm_and_strict_backpressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HMA group classification, LRU eviction/pinning, strict backpressure, and
    TP shm CoW.
    """
    block_size = 64
    main_spec = AttentionSpec(
        block_size=block_size, num_kv_heads=2, head_size=8, dtype=torch.float16
    )
    idx_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=8,
        head_size_v=0,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    circ_idx_spec = AttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=8,
        head_size_v=0,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    mamba_spec = MambaSpec(
        block_size=block_size, shapes=((4, 16),), dtypes=(torch.float16,)
    )

    assert (
        classify_layer_role("layers.0.self_attn", main_spec, FullAttentionManager)
        == OffloadGroupRole.MAIN
    )
    assert (
        classify_layer_role(
            "layers.0.self_attn_indexer.k_cache", main_spec, FullAttentionManager
        )
        == OffloadGroupRole.INDEXER
    )
    assert (
        classify_layer_role(
            "layers.0.self_attn.indexer.tail_cache",
            circ_idx_spec,
            CircularBufferManager,
        )
        == OffloadGroupRole.SLIDING_WINDOW
    )

    hyb_kv = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            _make_group(["layers.0.self_attn"], main_spec),
            _make_group(["layers.0.self_attn.indexer.k_cache"], idx_spec),
            _make_group(
                ["layers.0.self_attn.swa_cache"],
                main_spec,
                SlidingWindowManager,
                SlidingWindowManager.config(sliding_window=128),
            ),
            _make_group(
                ["layers.0.self_attn.indexer.tail_cache"],
                circ_idx_spec,
                CircularBufferManager,
            ),
            _make_group(
                ["layers.0.mamba"],
                mamba_spec,
                MambaManager,
                MambaManager.config(enable_prefix_caching=False),
            ),
        ],
    )
    groups, has_unoffloaded = inspect_offload_groups(hyb_kv)
    assert has_unoffloaded is True
    assert [g.role for g in groups] == [
        OffloadGroupRole.MAIN,
        OffloadGroupRole.INDEXER,
        OffloadGroupRole.SLIDING_WINDOW,
        OffloadGroupRole.SLIDING_WINDOW,
    ]
    assert groups[3].is_circular is True

    # GroupDDRBlockAllocator LRU, pin immunity, scratch promotion, reset_cache:
    alloc = GroupDDRBlockAllocator(group_id=0, num_blocks=3)
    b0, hit0 = alloc.acquire_hashed(b"h0")
    b1, hit1 = alloc.acquire_hashed(b"h1")
    b2, hit2 = alloc.acquire_hashed(b"h2")
    assert (b0, b1, b2) == (0, 1, 2) and not (hit0 or hit1 or hit2)
    alloc.unpin(b1)
    alloc.unpin(b2)
    # b0 remains pinned -> oldest unpinned is b1!
    b_evict, _ = alloc.acquire_hashed(b"h3")
    assert b_evict == b1
    assert alloc.lookup_hash(b"h1") is None
    assert alloc.lookup_hash(b"h0") == b0
    alloc.unpin(b0)
    alloc.unpin(b_evict)
    sc = alloc.acquire_scratch()
    assert sc is not None
    alloc.promote_scratch_to_hashed(sc, b"h_sc")
    assert alloc.lookup_hash(b"h_sc") == sc
    alloc.unpin(sc)
    assert alloc.reset_unpinned_cache() is True
    assert alloc.num_available_blocks == 3

    # Strict backpressure with shared prefix hit (`pin_counts > 0`) + reset_cache
    # releasing preempted request:
    kv_1g = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[_make_group(["layers.0.self_attn"], main_spec)],
    )
    vllm_bp = _make_vllm_config(
        block_size=block_size,
        extra_config={"strict_admission_backpressure": True, "num_ddr_blocks": 2},
    )
    sched = PrefillOffloadConnector(vllm_bp, KVConnectorRole.SCHEDULER, kv_1g)
    r1 = _make_request("bp_1", list(range(100, 228)))
    assert sched.get_num_new_matched_tokens(r1, 0) == (0, False)
    sched.update_state_after_alloc(r1, _make_kv_blocks(([1, 2],)), 0)
    sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r1, ([1, 2],))],
            num_scheduled_tokens={"bp_1": 128},
        )
    )
    r2_miss = _make_request("bp_miss", list(range(500, 564)))
    assert sched.get_num_new_matched_tokens(r2_miss, 0) == (None, False)
    r2_hit = _make_request("bp_hit", list(range(100, 228)) + [999])
    assert sched.get_num_new_matched_tokens(r2_hit, 0) == (128, False)
    r1.status = RequestStatus.PREEMPTED
    assert sched.reset_cache() is True
    assert sched.get_num_new_matched_tokens(r2_miss, 0) == (0, False)

    # `/dev/shm` TP sharing (`share_tp_replicated_ddr=True`) & single-writer D2H:
    import vllm.v1.kv_offload.cpu.shared_offload_region as sor_mod

    shared_regions: dict[tuple[str, int | None], mmap.mmap] = {}

    class _FakeSharedOffloadRegion:
        def __init__(
            self,
            *,
            engine_id: str,
            rank: int | None,
            kv_bytes_per_chunk: int,
            barrier: Any,
            **kw: Any,
        ) -> None:
            del barrier, kw
            key = (engine_id, rank)
            if key not in shared_regions:
                shared_regions[key] = mmap.mmap(-1, kv_bytes_per_chunk)
            self.mmap_obj = shared_regions[key]

    monkeypatch.setattr(ddr_pool_mod.sys, "platform", "linux")
    monkeypatch.setattr(sor_mod, "SharedOffloadRegion", _FakeSharedOffloadRegion)
    mla_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=16,
        dtype=torch.float16,
    )
    kv_mla = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[_make_group(["layers.0.self_attn"], mla_spec)],
    )
    vllm_tp2 = _make_vllm_config(
        block_size=block_size,
        tp=2,
        extra_config={
            "share_tp_replicated_ddr": True,
            "tp_replicated_single_writer": True,
            "num_ddr_blocks": 4,
        },
    )
    cfg_tp2 = PrefillOffloadConfig.from_vllm_config(vllm_tp2)
    groups_mla, _ = inspect_offload_groups(kv_mla)
    pool_r0 = DDRStoragePool(
        cfg_tp2,
        groups_mla,
        {"layers.0.self_attn"},
        4,
        use_pin_memory=False,
        tp_rank=0,
        tp_size=2,
        pp_rank=0,
        engine_id="e1",
        tp_barrier=lambda: None,
    )
    pool_r1 = DDRStoragePool(
        cfg_tp2,
        groups_mla,
        {"layers.0.self_attn"},
        4,
        use_pin_memory=False,
        tp_rank=1,
        tp_size=2,
        pp_rank=0,
        engine_id="e1",
        tp_barrier=lambda: None,
    )
    b0_buf = pool_r0.get_layer_buffer("layers.0.self_attn")
    b1_buf = pool_r1.get_layer_buffer("layers.0.self_attn")
    assert b0_buf.shared_across_tp is True and b1_buf.shared_across_tp is True
    assert b0_buf.is_d2h_writer is True and b1_buf.is_d2h_writer is False
    assert b0_buf.raw_2d.data_ptr() != 0 and b1_buf.raw_2d.data_ptr() != 0
    b0_buf.raw_2d[0, :4] = torch.tensor([11, 22, 33, 44], dtype=torch.uint8)
    assert b1_buf.raw_2d[0, :4].tolist() == [11, 22, 33, 44]
    pool_r0.shutdown()
    pool_r1.shutdown()
    for mm in shared_regions.values():
        mm.close()


# ==============================================================================
# 3. RawByteLayerMover Layouts, C4 Padding, Partial Merge & Diagnostics
# ==============================================================================


@pytest.mark.parametrize(
    "layout_kind",
    [
        "LBHNC",
        "LBNHC_strided",
        "LBNHC_raw_4d",
        "LHBNC",
        "squeezed_3d",
        "split_5d_BNHD",
        "split_5d_BHND",
    ],
)
def test_mover_layouts_roundtrip_partial_c4_and_diagnostics(layout_kind: str) -> None:
    """Verify exact byte-for-byte H2D/D2H roundtrips across 3D/4D/5D layouts."""
    B, H, N, C = 4, 2, 16, 16
    if layout_kind in ("squeezed_3d",):
        H = 1
    spec = AttentionSpec(
        block_size=N, num_kv_heads=H, head_size=C // 4, dtype=torch.float16
    )
    kv_cfg = KVCacheConfig(
        num_blocks=B, kv_cache_tensors=[], kv_cache_groups=[_make_group(["l0"], spec)]
    )
    groups, _ = inspect_offload_groups(kv_cfg)
    cfg = PrefillOffloadConfig.from_vllm_config(
        _make_vllm_config(
            block_size=N,
            extra_config={"num_ddr_blocks": B, "enable_transfer_diagnostics": True},
        )
    )
    pool = DDRStoragePool(
        cfg,
        groups,
        {"l0"},
        B,
        use_pin_memory=False,
        tp_rank=0,
        pp_rank=0,
        engine_id="e_mv",
    )
    mover = RawByteLayerMover(
        torch.device("cpu"),
        cfg.fg_copy_num_blocks,
        cfg.bg_copy_num_blocks,
        record_diagnostics=True,
    )
    ddr_buf = pool.get_layer_buffer("l0")

    if layout_kind == "LBHNC":
        gpu_t = torch.randint(0, 250, (B, H, N, C), dtype=torch.uint8)
    elif layout_kind == "LBNHC_strided":
        gpu_t = torch.randint(0, 250, (B, N, H, C), dtype=torch.uint8).transpose(1, 2)
    elif layout_kind == "LBNHC_raw_4d":
        gpu_t = torch.randint(0, 250, (B, N, H, C), dtype=torch.uint8)
    elif layout_kind == "LHBNC":
        gpu_t = torch.randint(0, 250, (H, B, N, C), dtype=torch.uint8).transpose(0, 1)
    elif layout_kind == "squeezed_3d":
        gpu_t = torch.randint(0, 250, (B, N, C), dtype=torch.uint8)
    elif layout_kind == "split_5d_BNHD":
        gpu_t = torch.randint(0, 250, (2, B, N, H, C // 2), dtype=torch.uint8)
    else:
        gpu_t = torch.randint(0, 250, (2, B, H, N, C // 2), dtype=torch.uint8)

    ref_t = gpu_t.clone()
    view = build_gpu_layer_view(gpu_t, ddr_buf)
    ev_d2h = mover.launch_d2h(view, src_gpu_blocks=[1, 2], dst_ddr_blocks=[0, 1])
    mover.sync_d2h_stream()
    gpu_t.zero_()
    ev_h2d = mover.launch_h2d(
        view,
        src_ddr_blocks=[0, 1],
        dst_gpu_blocks=[1, 2],
        foreground=True,
        wait_event=ev_d2h,
    )
    mover.current_compute_stream().wait_event(ev_h2d)

    if layout_kind in ("split_5d_BNHD", "split_5d_BHND"):
        assert torch.equal(gpu_t[:, 1:3], ref_t[:, 1:3])
        assert torch.all(gpu_t[:, 0] == 0) and torch.all(gpu_t[:, 3] == 0)
    else:
        assert torch.equal(gpu_t[1:3], ref_t[1:3])
        assert torch.all(gpu_t[0] == 0) and torch.all(gpu_t[3] == 0)

    assert [d.max_ctas for d in mover.diagnostics] == [
        cfg.bg_copy_num_blocks,
        cfg.fg_copy_num_blocks,
    ]
    assert all(d.is_masked is False for d in mover.diagnostics)
    pool.shutdown()


def test_mover_c4_padded_and_partial_non_clobber_merge() -> None:
    """Verify DeepSeek-V4 C4 37440B padding and partial boundary H2D non-clobbering."""
    c4_spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=584,
        state_content_bytes=584,
        tokens_per_state=4,
        alignment=576,
        dtype=torch.uint8,
    )
    assert (
        c4_spec.page_size_bytes == 37440 and c4_spec.unpadded_page_size_bytes == 37376
    )
    kv_c4 = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[_make_group(["l_c4"], c4_spec)],
    )
    grps_c4, _ = inspect_offload_groups(kv_c4)
    cfg = PrefillOffloadConfig.from_vllm_config(
        _make_vllm_config(block_size=256, extra_config={"num_ddr_blocks": 4})
    )
    pool_c4 = DDRStoragePool(
        cfg,
        grps_c4,
        {"l_c4"},
        4,
        use_pin_memory=False,
        tp_rank=0,
        pp_rank=0,
        engine_id="c4",
    )
    mover = RawByteLayerMover(
        torch.device("cpu"),
        cfg.fg_copy_num_blocks,
        cfg.bg_copy_num_blocks,
    )
    buf_c4 = pool_c4.get_layer_buffer("l_c4")

    gpu_c4 = torch.randint(1, 200, (4, 37440), dtype=torch.uint8)
    ref_c4 = gpu_c4[1].clone()
    view_c4 = build_gpu_layer_view(gpu_c4, buf_c4)
    mover.launch_d2h(view_c4, src_gpu_blocks=[1], dst_ddr_blocks=[0])
    mover.sync_d2h_stream()
    gpu_c4[1].fill_(255)
    # Partial copy of 20 tokens -> `20 // 4 = 5` states:
    mover.launch_h2d(
        view_c4,
        src_ddr_blocks=[],
        dst_gpu_blocks=[],
        partial_src_ddr_blocks=[0],
        partial_dst_gpu_blocks=[1],
        partial_valid_tokens=[20],
    )
    assert torch.equal(gpu_c4[1, : 5 * 584], ref_c4[: 5 * 584])
    assert torch.all(gpu_c4[1, 5 * 584 :] == 255)
    # Full page copy restores padded tail too:
    mover.launch_h2d(view_c4, src_ddr_blocks=[0], dst_gpu_blocks=[1])
    assert torch.equal(gpu_c4[1], ref_c4)
    pool_c4.shutdown()

    # Multi-head partial boundary non-clobber [0..r) + [r..N) merge:
    gqa_spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=4, dtype=torch.float16
    )
    kv_gqa = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[_make_group(["l_gqa"], gqa_spec)],
    )
    grps_gqa, _ = inspect_offload_groups(kv_gqa)
    pool_gqa = DDRStoragePool(
        cfg,
        grps_gqa,
        {"l_gqa"},
        4,
        use_pin_memory=False,
        tp_rank=0,
        pp_rank=0,
        engine_id="gqa",
    )
    buf_gqa = pool_gqa.get_layer_buffer("l_gqa")
    gpu_gqa = torch.zeros((4, 2, 16, 8), dtype=torch.float16)
    hist_k, hist_v = _gen_layer_kv(3, 16, 2, 4)
    _write_kv_into_cache(gpu_gqa, [0], 16, hist_k, hist_v, 0, 10)
    view_gqa = build_gpu_layer_view(gpu_gqa, buf_gqa)
    mover.launch_d2h(
        view_gqa,
        src_gpu_blocks=[],
        dst_ddr_blocks=[],
        partial_src_gpu_blocks=[0],
        partial_dst_ddr_blocks=[0],
        partial_valid_tokens=[10],
    )
    mover.sync_d2h_stream()

    # Simulate Chunk 2 writing [10..16) into GPU block 1 BEFORE partial H2D restores
    # [0..10):
    gpu_gqa.fill_(-77.0)
    _write_kv_into_cache(gpu_gqa, [1], 16, hist_k, hist_v, 10, 16)
    mover.launch_h2d(
        view_gqa,
        src_ddr_blocks=[],
        dst_gpu_blocks=[],
        partial_src_ddr_blocks=[0],
        partial_dst_gpu_blocks=[1],
        partial_valid_tokens=[10],
    )
    got_k, got_v = _read_kv_from_cache(gpu_gqa, [1], 16, 16, 4)
    assert torch.equal(got_k, hist_k) and torch.equal(got_v, hist_v)
    pool_gqa.shutdown()


# ==============================================================================
# 4. Foundation End-to-End: SlidingWindowSlotGate, Unaligned Chunks & PD Bridge
# ==============================================================================


def test_foundation_unaligned_chunked_prefill_and_sliding_window_gate() -> None:
    """Verify SlidingWindowSlotGate K=2 window, bulk indexer load, and unaligned chunk
    merge.
    """
    num_layers = 6
    block_size = 64
    main_l = [f"layers.{lyr}.self_attn" for lyr in range(num_layers)]
    idx_l = [f"layers.{lyr}.self_attn.indexer.k_cache" for lyr in range(num_layers)]
    main_spec = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    idx_spec = AttentionSpec(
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
        kv_cache_groups=[_make_group(main_l, main_spec), _make_group(idx_l, idx_spec)],
    )
    vllm_cfg = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_layerwise_reuse": False,
            "reload_chunk_history": True,
            "prefetch_window_layers": 2,
            "num_ddr_blocks": 12,
        },
    )
    sched = PrefillOffloadConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    work = PrefillOffloadConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    caches = {
        **{m: torch.zeros((8, 1, block_size, 8), dtype=torch.float16) for m in main_l},
        **{ix: torch.zeros((8, 1, block_size, 8), dtype=torch.uint8) for ix in idx_l},
    }
    work.register_kv_caches(caches)
    worker = work.worker_handler
    assert worker is not None and isinstance(worker.slot_gate, SlidingWindowSlotGate)

    prompt = list(range(100, 250))  # 150 tokens -> [0..100) + [100..150)
    ref_m = {lyr: _gen_layer_kv(lyr + 1, 150, 1, 4) for lyr in range(num_layers)}
    ref_x = {lyr: _gen_u8(lyr + 2, 150, 1, 8) for lyr in range(num_layers)}

    r1 = _make_request("chunk_r", prompt)
    assert sched.get_num_new_matched_tokens(r1, 0) == (0, False)
    sched.update_state_after_alloc(r1, _make_kv_blocks(([1, 2, 3], [1, 2, 3])), 0)
    m_c1 = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r1, ([1, 2], [1, 2]))],
            num_scheduled_tokens={"chunk_r": 100},
        )
    )
    work.bind_connector_metadata(m_c1)  # type: ignore[arg-type]
    work.start_load_kv(None, request_ids=["chunk_r"])  # type: ignore[arg-type]
    for lyr in range(num_layers):
        work.wait_for_layer_write(idx_l[lyr])
        _write_u8_into_cache(caches[idx_l[lyr]], [1, 2], block_size, ref_x[lyr], 0, 100)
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
            [1, 2],
            block_size,
            ref_m[lyr][0],
            ref_m[lyr][1],
            0,
            100,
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

    for t in caches.values():
        t.zero_()

    # Chunk 2: [100..150) writes [100..128) on block 2 BEFORE `wait_for_layer_load`,
    # restoring [64..100) without clobber:
    m_c2 = sched.build_connector_meta(
        _make_scheduler_output(
            cached_reqs=CachedRequestData(
                req_ids=["chunk_r"],
                new_token_ids=[[]],
                new_block_ids=[([3], [3])],
                num_computed_tokens=[100],
                num_output_tokens=[0],
            ),
            num_scheduled_tokens={"chunk_r": 50},
        )
    )
    assert isinstance(m_c2, PrefillOffloadMetadata)
    assert m_c2.group_saves[0].merged_boundary_count == 1
    work.bind_connector_metadata(m_c2)
    work.start_load_kv(None, request_ids=["chunk_r"])  # type: ignore[arg-type]
    # All 6 indexers bulk-loaded before layer 0; ONLY units {0, 1} prefetched at
    # start_load_kv!
    assert worker._prefetched_units == {0, 1}
    for lyr in range(num_layers):
        work.wait_for_layer_write(idx_l[lyr])
        _write_u8_into_cache(
            caches[idx_l[lyr]], [1, 2, 3], block_size, ref_x[lyr], 100, 150
        )
        work.save_kv_layer_write(
            idx_l[lyr],
            caches[idx_l[lyr]],
            None,  # type: ignore[arg-type]
        )
        work.wait_for_layer_load(idx_l[lyr])
        assert torch.equal(
            _read_u8_from_cache(caches[idx_l[lyr]], [1, 2, 3], block_size, 150),
            ref_x[lyr],
        )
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
            100,
            150,
        )
        work.save_kv_layer_write(
            main_l[lyr],
            caches[main_l[lyr]],
            None,  # type: ignore[arg-type]
        )
        work.wait_for_layer_load(main_l[lyr])
        got_k, got_v = _read_kv_from_cache(
            caches[main_l[lyr]], [1, 2, 3], block_size, 150, 4
        )
        assert torch.equal(got_k, ref_m[lyr][0])
        assert torch.equal(got_v, ref_m[lyr][1])
        work.save_kv_layer(
            main_l[lyr],
            caches[main_l[lyr]],
            None,  # type: ignore[arg-type]
        )
        if lyr + 2 < num_layers:
            assert (lyr + 2) in worker._prefetched_units
    work.wait_for_save()
    sched.request_finished_all_groups(r1, ([1, 2, 3], [1, 2, 3]))

    # Turn 2 hits merged [0..128) cleanly:
    r2 = _make_request("turn2_hit", prompt)
    assert sched.get_num_new_matched_tokens(r2, 0) == (128, False)
    work.shutdown()


def test_pd_ddr_bridge_standalone_pp2_empty_stage_tp2_mla_and_unregister(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify standalone PD DDR bridge, NIXL weakref deregister, empty PP stage, and
    TP=2 pure-MLA.
    """
    import vllm.distributed as dist_mod
    import vllm.v1.kv_offload.cpu.shared_offload_region as sor_mod
    from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector

    block_size = 64
    spec = AttentionSpec(
        block_size=block_size, num_kv_heads=2, head_size=8, dtype=torch.float16
    )
    kv_cfg = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[_make_group(["layers.0.self_attn"], spec)],
    )

    vllm_pd = _make_vllm_config(
        block_size=block_size,
        extra_config={"enable_pd_ddr_bridge": True, "num_ddr_blocks": 2},
    )
    sched = PrefillOffloadConnector(vllm_pd, KVConnectorRole.SCHEDULER, kv_cfg)
    work = PrefillOffloadConnector(vllm_pd, KVConnectorRole.WORKER, kv_cfg)
    gpu_t = torch.zeros((8, 2, block_size, 16), dtype=torch.float16)
    work.register_kv_caches({"layers.0.self_attn": gpu_t})
    assert (
        work.requires_kv_delivery is True
        and sched.scheduler_manager is not None
        and work.worker_handler is not None
    )

    fake_mgr = SimpleNamespace(block_pool=SimpleNamespace(enable_caching=True))
    sched.bind_kv_cache_manager(fake_mgr)  # type: ignore[arg-type]
    assert fake_mgr.block_pool.enable_caching is False

    r_hold = _make_request("pd_1", list(range(100, 228)))
    assert sched.get_num_new_matched_tokens(r_hold, 0) == (0, False)
    sched.update_state_after_alloc(r_hold, _make_kv_blocks(([1, 2],)), 0)
    m_pd = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r_hold, ([1, 2],))],
            num_scheduled_tokens={"pd_1": 128},
        )
    )
    work.bind_connector_metadata(m_pd)  # type: ignore[arg-type]
    work.start_load_kv(None, request_ids=["pd_1"])  # type: ignore[arg-type]
    work.wait_for_layer_write("layers.0.self_attn")
    work.save_kv_layer_write(
        "layers.0.self_attn",
        gpu_t,
        None,  # type: ignore[arg-type]
    )
    work.wait_for_layer_load("layers.0.self_attn")
    work.save_kv_layer("layers.0.self_attn", gpu_t, None)  # type: ignore[arg-type]
    work.wait_for_save()

    r_hold.status = RequestStatus.FINISHED_STOPPED
    df, params = sched.request_finished_all_groups(r_hold, ([1, 2],))
    assert df is False and params is not None
    exp = RequestDDRExport.from_kv_transfer_params(params)
    assert exp.total_tokens == 128
    assert sched.get_num_new_matched_tokens(
        _make_request("pd_blk", list(range(300, 364))), 0
    ) == (None, False)

    # `skip_reading_external_kv=True` drops gracefully under 100% pinned exhaustion (NO
    # truncated export!):
    r_skip = Request(
        request_id="pd_skip",
        prompt_token_ids=list(range(500, 628)),
        sampling_params=SamplingParams(max_tokens=1, skip_reading_prefix_cache=True),
        pooling_params=None,
    )
    r_skip.kv_transfer_params = {"do_remote_decode": True}
    sched.update_state_after_alloc(r_skip, _make_kv_blocks(([3, 4],)), 0)
    m_skip = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r_skip, ([3, 4],))],
            num_scheduled_tokens={"pd_skip": 128},
        )
    )
    assert isinstance(m_skip, PrefillOffloadMetadata) and not m_skip.has_saves
    r_skip.status = RequestStatus.FINISHED_STOPPED
    assert sched.request_finished_all_groups(r_skip, ([3, 4],)) == (False, None)
    assert sched.get_held_pd_export("pd_skip") is None

    # `ActiveKVConnector(vllm_pd, {})` preserves `pd_bridge` & `mark_pd_send_completed`
    # across `register_kv_caches({})`:
    work.mark_pd_send_completed("pd_1")
    monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", work)
    act = ActiveKVConnector(vllm_pd, {})
    out = act.post_forward(set())
    assert out is not None and isinstance(
        out.kv_connector_worker_meta, PrefillOffloadWorkerMetadata
    )
    sched.update_connector_output(out)
    assert sched.get_held_pd_export("pd_1") is None

    # NIXL auto-deregistration via weakref on `unregister_kv_caches()`:
    nixl = _MockNixlAgent()
    assert work.worker_handler.pd_bridge is not None
    work.worker_handler.pd_bridge.register_with_nixl_agent(nixl)
    assert len(nixl.reg_calls) == 1 and len(nixl.dereg_calls) == 0
    work.unregister_kv_caches()
    assert len(nixl.dereg_calls) == 1
    work.shutdown()

    # PP=2 empty stage (`kv_caches={}`) still creates `WorkerDDRBridge(None, ...)` &
    # resolves local_worker_id=1:
    vllm_pp2 = _make_vllm_config(
        block_size=block_size,
        pp=2,
        extra_config={"enable_pd_ddr_bridge": True, "num_ddr_blocks": 8},
    )
    sched_pp2 = PrefillOffloadConnector(vllm_pp2, KVConnectorRole.SCHEDULER, kv_cfg)
    w_s0 = PrefillOffloadConnector(vllm_pp2, KVConnectorRole.WORKER, kv_cfg)
    assert w_s0.worker_handler is not None
    w_s0.worker_handler.register_kv_caches(
        {"layers.0.self_attn": gpu_t}, pp_rank_override=0
    )
    monkeypatch.setattr(
        dist_mod, "get_pp_group", lambda: SimpleNamespace(rank_in_group=1)
    )
    w_s1_empty = PrefillOffloadConnector(vllm_pp2, KVConnectorRole.WORKER, kv_cfg)
    w_s1_empty.register_kv_caches({})
    assert w_s1_empty.worker_handler is not None
    assert w_s1_empty.worker_handler.local_worker_id == 1
    assert w_s1_empty.worker_handler.pd_bridge is not None

    req_pp = _make_request("pp2_empty", list(range(800, 928)))
    sched_pp2.get_num_new_matched_tokens(req_pp, 0)
    sched_pp2.update_state_after_alloc(req_pp, _make_kv_blocks(([1, 2],)), 0)
    sched_pp2.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(req_pp, ([1, 2],))],
            num_scheduled_tokens={"pp2_empty": 128},
        )
    )
    assert sched_pp2.request_finished_all_groups(req_pp, ([1, 2],))[1] is not None
    w_s0.mark_pd_send_completed("pp2_empty")
    w_s1_empty.mark_pd_send_completed("pp2_empty")
    wm0 = w_s0.build_connector_worker_meta()
    wm1 = w_s1_empty.build_connector_worker_meta()
    assert wm0 is not None and wm1 is not None
    sched_pp2.update_connector_output(
        KVConnectorOutput(kv_connector_worker_meta=wm0.aggregate(wm1))
    )
    assert sched_pp2.get_held_pd_export("pp2_empty") is None
    w_s0.shutdown()
    w_s1_empty.shutdown()

    # Pure-MLA `TP=2` follower skips NIXL registration while leader covers full TP
    # group:
    shared_regions: dict[tuple[str, int | None], mmap.mmap] = {}

    class _FakeSharedOffloadRegion:
        def __init__(
            self,
            *,
            engine_id: str,
            rank: int | None,
            kv_bytes_per_chunk: int,
            barrier: Any,
            **kw: Any,
        ) -> None:
            del barrier, kw
            key = (engine_id, rank)
            if key not in shared_regions:
                shared_regions[key] = mmap.mmap(-1, kv_bytes_per_chunk)
            self.mmap_obj = shared_regions[key]

    monkeypatch.setattr(ddr_pool_mod.sys, "platform", "linux")
    monkeypatch.setattr(sor_mod, "SharedOffloadRegion", _FakeSharedOffloadRegion)
    mla_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=16,
        dtype=torch.float16,
    )
    kv_mla = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[_make_group(["layers.0.self_attn"], mla_spec)],
    )
    vllm_tp2 = _make_vllm_config(
        block_size=64,
        tp=2,
        extra_config={
            "enable_pd_ddr_bridge": True,
            "share_tp_replicated_ddr": True,
            "num_ddr_blocks": 8,
        },
    )
    s_tp2 = PrefillOffloadConnector(vllm_tp2, KVConnectorRole.SCHEDULER, kv_mla)
    w0 = PrefillOffloadConnector(vllm_tp2, KVConnectorRole.WORKER, kv_mla)
    w1 = PrefillOffloadConnector(vllm_tp2, KVConnectorRole.WORKER, kv_mla)
    assert w0.worker_handler is not None and w1.worker_handler is not None
    gpu_mla = torch.zeros((8, 1, 64, 16), dtype=torch.float16)
    w0.worker_handler.register_kv_caches(
        {"layers.0.self_attn": gpu_mla},
        tp_rank_override=0,
        tp_barrier_override=lambda: None,
    )
    w1.worker_handler.register_kv_caches(
        {"layers.0.self_attn": gpu_mla},
        tp_rank_override=1,
        tp_barrier_override=lambda: None,
    )
    nixl_f = _MockNixlAgent()
    nixl_l = _MockNixlAgent()
    assert (
        w1.worker_handler.pd_bridge is not None
        and w0.worker_handler.pd_bridge is not None
    )
    assert (
        w1.worker_handler.pd_bridge.register_with_nixl_agent(
            nixl_f, skip_shared_on_tp_follower=True
        )
        is None
    )
    assert nixl_f.reg_calls == []
    assert (
        w0.worker_handler.pd_bridge.register_with_nixl_agent(
            nixl_l, skip_shared_on_tp_follower=True
        )
        is not None
    )
    req_tp = _make_request("tp2_mla", list(range(1200, 1328)))
    s_tp2.get_num_new_matched_tokens(req_tp, 0)
    s_tp2.update_state_after_alloc(req_tp, _make_kv_blocks(([1, 2],)), 0)
    s_tp2.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(req_tp, ([1, 2],))],
            num_scheduled_tokens={"tp2_mla": 128},
        )
    )
    assert s_tp2.request_finished_all_groups(req_tp, ([1, 2],))[1] is not None
    w0.mark_pd_send_completed("tp2_mla")
    s_tp2.update_connector_output(
        KVConnectorOutput(kv_connector_worker_meta=w0.build_connector_worker_meta())
    )
    assert s_tp2.get_held_pd_export("tp2_mla") is None
    w0.shutdown()
    w1.shutdown()
    for mm in shared_regions.values():
        mm.close()


# ==============================================================================
# 5. Module 1: LayerwiseKVCacheConfigBuilder, MultiConnector & RoomSlotGate
# ==============================================================================


def test_layerwise_builder_platform_multi_connector_mamba_split_and_anchor() -> None:
    """Verify builder forwarding, ~20x compression, disjoint offsets, kv_sharing, Mamba
    split, & anchor.
    """
    vllm_rot = _make_vllm_config(
        extra_config={"enable_layerwise_reuse": True, "num_layerwise_rooms": 3}
    )
    builder_path = Platform.get_kv_cache_config_builder_cls(vllm_rot)
    assert builder_path.endswith("LayerwiseKVCacheConfigBuilder")

    mc_cfg = _make_vllm_config(
        kv_connector_name="MultiConnector",
        extra_config={
            "connectors": [
                {
                    "kv_connector": "PrefillOffloadConnector",
                    "kv_role": "kv_producer",
                    "kv_connector_extra_config": {
                        "enable_layerwise_reuse": True,
                        "num_layerwise_rooms": 3,
                    },
                },
            ]
        },
    )
    assert MultiConnector.get_kv_cache_config_builder_cls(mc_cfg) == builder_path
    assert current_platform.get_kv_cache_config_builder_cls(mc_cfg) == builder_path

    # 60-layer MAIN + INDEXER (`B_main=3, B_idx=3`) exact 20x compression + disjoint
    # byte offsets:
    block_size = 64
    num_layers = 60
    main_layers = [f"layers.{lyr}.self_attn" for lyr in range(num_layers)]
    idx_layers = [
        f"layers.{lyr}.self_attn.indexer.k_cache" for lyr in range(num_layers)
    ]
    main_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=576,
        head_size_v=0,
        dtype=torch.uint8,
    )
    idx_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=132,
        head_size_v=0,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    m_cfg = FullAttentionManager.config()
    lcs = {
        **{m: KVCacheLayerConfig(m_cfg, main_spec) for m in main_layers},
        **{ix: KVCacheLayerConfig(m_cfg, idx_spec) for ix in idx_layers},
    }

    base_b = DefaultKVCacheConfigBuilder()
    cfg_base = _make_vllm_config(block_size=block_size, extra_config={})
    base_kv = base_b.get_kv_cache_config_from_groups(
        cfg_base, base_b.get_kv_cache_groups(cfg_base, lcs), 8
    )

    prd_b = LayerwiseKVCacheConfigBuilder()
    cfg_prd = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_layerwise_reuse": True,
            "num_layerwise_rooms": 3,
            "enable_indexer_layerwise_reuse": True,
            "num_indexer_rooms": 3,
        },
    )
    prd_kv = prd_b.get_kv_cache_config_from_groups(
        cfg_prd, prd_b.get_kv_cache_groups(cfg_prd, lcs), 8
    )
    assert (base_kv.kv_cache_tensors[0].size // 8) // (
        prd_kv.kv_cache_tensors[0].size // 8
    ) == 20

    caches = allocate_kv_cache(prd_kv, torch.device("cpu"), KVCacheLayout.BLNHC)
    main_ptrs = {caches[m].data_ptr() for m in main_layers}
    idx_ptrs = {caches[ix].data_ptr() for ix in idx_layers}
    assert len(main_ptrs) == 3 and len(idx_ptrs) == 3 and main_ptrs.isdisjoint(idx_ptrs)

    # Reject `host_resident=True` KV cache groups on `LayerwiseKVCacheConfigBuilder`:
    host_grp = SimpleNamespace(
        host_resident=True,
        kv_cache_specs={"layers.0.self_attn": main_spec},
        layer_names=["layers.0.self_attn"],
    )
    with pytest.raises(ValueError, match="host_resident"):
        prd_b.get_kv_cache_config_from_groups(cfg_prd, [host_grp], 8)  # type: ignore[list-item]

    # `color_rotated_layers` pins KV-sharing targets across `[T..max(C)]` and opens
    # extra room if needed:
    num_r, l2r = color_rotated_layers(
        [f"layers.{lyr}.self_attn" for lyr in range(6)],
        target_rooms=2,
        shared_kv_layers={"layers.4.self_attn": "layers.0.self_attn"},
    )
    assert num_r >= 3
    assert l2r["layers.0.self_attn"] not in {
        l2r[f"layers.{k}.self_attn"] for k in range(1, 5)
    }

    # Hybrid Mamba non-rotation + oversized Mamba splitting (`B_main=3, B_swa=3`):
    swa_60 = [f"layers.{lyr}.self_attn.swa" for lyr in range(num_layers)]
    circ_60 = [f"layers.{lyr}.self_attn.tail" for lyr in range(num_layers)]
    mamba_60 = [f"layers.{lyr}.kda" for lyr in range(num_layers)]
    swa_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=64,
        head_size_v=0,
        dtype=torch.float16,
    )
    circ_spec = AttentionSpec(
        block_size=4,
        num_kv_heads=2,
        head_size=8,
        head_size_v=0,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    kda_spec = MambaSpec(
        block_size=block_size, shapes=((32, 128),), dtypes=(torch.float16,)
    )
    hyb_lcs = {
        **{m: KVCacheLayerConfig(m_cfg, main_spec) for m in main_layers},
        **{
            s: KVCacheLayerConfig(
                SlidingWindowManager.config(sliding_window=128), swa_spec
            )
            for s in swa_60
        },
        **{
            c: KVCacheLayerConfig(CircularBufferManager.config(), circ_spec)
            for c in circ_60
        },
        **{k: KVCacheLayerConfig(MambaManager.config(), kda_spec) for k in mamba_60},
    }
    cfg_hyb = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_layerwise_reuse": True,
            "num_layerwise_rooms": 3,
            "enable_swa_layerwise_reuse": True,
            "num_swa_rooms": 3,
        },
    )
    hyb_groups = prd_b.get_kv_cache_groups(cfg_hyb, hyb_lcs)
    mamba_groups = [g for g in hyb_groups if g.manager_cls is MambaManager]
    assert len(mamba_groups) > 1
    hyb_caches = allocate_kv_cache(
        prd_b.get_kv_cache_config_from_groups(cfg_hyb, hyb_groups, 8),
        torch.device("cpu"),
        KVCacheLayout.BLNHC,
    )
    assert len({hyb_caches[m].data_ptr() for m in main_layers}) == 3
    assert len({hyb_caches[s].data_ptr() for s in swa_60}) == 3
    assert len({hyb_caches[c].data_ptr() for c in circ_60}) == 3
    for mg in mamba_groups:
        assert len({hyb_caches[k].data_ptr() for k in mg.layer_names}) == len(
            mg.layer_names
        )
    assert sum(len(mg.layer_names) for mg in mamba_groups) == num_layers

    # `rotated_anchor_bytes` prevents `B_idx`-only over-splitting when `10 * Mamba < 60
    # * MAIN`!
    a_main = AttentionSpec(
        block_size=64, num_kv_heads=1, head_size=64, head_size_v=0, dtype=torch.float16
    )
    a_idx = AttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=16,
        head_size_v=0,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    a_mamba = MambaSpec(block_size=64, shapes=((16, 64),), dtypes=(torch.float16,))
    anchor_lcs = {
        **{
            f"layers.{lyr}.self_attn": KVCacheLayerConfig(m_cfg, a_main)
            for lyr in range(60)
        },
        **{
            f"layers.{lyr}.self_attn.indexer.k_cache": KVCacheLayerConfig(m_cfg, a_idx)
            for lyr in range(60)
        },
        **{
            f"layers.{lyr}.mamba": KVCacheLayerConfig(MambaManager.config(), a_mamba)
            for lyr in range(10)
        },
    }
    cfg_anchor = _make_vllm_config(
        block_size=64,
        extra_config={
            "enable_layerwise_reuse": False,
            "enable_indexer_layerwise_reuse": True,
            "num_indexer_rooms": 3,
        },
    )
    anchor_grps = prd_b.get_kv_cache_groups(cfg_anchor, anchor_lcs)
    assert len([g for g in anchor_grps if g.manager_cls is MambaManager]) == 1


def test_room_slot_gate_fencing_unrecorded_event_and_interleaving() -> None:
    """Verify RoomSlotGate dual fencing, KV-sharing consumer wait, unrecorded guard, and
    unit-0 interleaving.
    """
    gate = RoomSlotGate(
        stream_units=[["l0"], ["l1"], ["l2"], ["l3"]],
        layer_rooms={"l0": (0, 0), "l1": (0, 1), "l2": (0, 0), "l3": (0, 1)},
        prefetch_window_layers=2,
        shared_consumers_by_target={"l0": ["l3_consumer"]},
    )
    gate.reset_step()
    init = gate.initial_prefetch_actions()
    assert [a.layer_names for a in init] == [("l0",), ("l1",)]

    unrec = EventHandle(name="bad")
    with pytest.raises(AssertionError, match="Unrecorded"):
        gate.mark_layer_d2h_done("l0", unrec)

    d2h_ev = StreamHandle("d2h", torch.device("cpu")).record_event("d2h_l0")
    attn_ev = StreamHandle("comp", torch.device("cpu")).record_event("attn_l0")
    cons_ev = StreamHandle("comp", torch.device("cpu")).record_event("attn_l3_cons")

    # D2H done alone does NOT advance room 0:
    assert gate.mark_layer_d2h_done("l0", d2h_ev) == []
    # Target attn_done alone does NOT advance because KV-sharing consumer `l3_consumer`
    # hasn't finished:
    assert gate.mark_layer_attn_done("l0", attn_ev) == []
    # Consumer finishes -> advances room 0 to `l2` and propagates `d2h_ev` write wait
    # fence!
    acts = gate.mark_layer_attn_done("l3_consumer", cons_ev)
    assert len(acts) == 1 and acts[0].layer_names == ("l2",)
    assert d2h_ev in gate.consume_write_wait_events("l2")

    # `B_idx`-only + `first_k_dense_replace=1` unit-0 interleaving:
    gate_inter = RoomSlotGate(
        stream_units=[["l0_m"], ["l1_ix", "l1_m"], ["l2_ix", "l2_m"]],
        layer_rooms={"l1_ix": (0, 0), "l2_ix": (0, 1)},
        prefetch_window_layers=2,
    )
    gate_inter.reset_step()
    acts_inter = gate_inter.initial_prefetch_actions()
    assert acts_inter[0].layer_names == ("l0_m",) and acts_inter[0].foreground is True


# ==============================================================================
# 6. Module 1 End-to-End Models: DS-V3.2, GLM-5.3, Kimi-K3.1, DS-V4, MiniMax/HY,
# Unhooked Drain
# ==============================================================================


def test_e2e_layer_reuse_models_dsv32_glm53_kimi_dsv4_minimax_hy() -> None:
    """Verify multi-role B-room roundtrips across DS-V3.2, GLM-5.3, Kimi-K3.1, DS-V4,
    MiniMax/HY, & unhooked drain.
    """
    m_cfg = FullAttentionManager.config()
    block_size = 64

    # (1) DeepSeek-V3.2 (`first_k_dense_replace=1`, `B_main=2, B_idx=2`) unaligned
    # chunks + mixed batch:
    m32 = [f"layers.{lyr}.self_attn" for lyr in range(6)]
    i32 = [f"layers.{lyr}.self_attn.indexer.k_cache" for lyr in range(1, 6)]
    s32_m = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    s32_x = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=8,
        head_size_v=0,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    cfg32 = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_layerwise_reuse": True,
            "num_layerwise_rooms": 2,
            "enable_indexer_layerwise_reuse": True,
            "num_indexer_rooms": 2,
            "num_ddr_blocks": 24,
        },
        hf_text_config=SimpleNamespace(num_hidden_layers=6, first_k_dense_replace=1),
    )
    b32 = LayerwiseKVCacheConfigBuilder()
    kv32 = b32.get_kv_cache_config_from_groups(
        cfg32,
        b32.get_kv_cache_groups(
            cfg32,
            {
                **{m: KVCacheLayerConfig(m_cfg, s32_m) for m in m32},
                **{ix: KVCacheLayerConfig(m_cfg, s32_x) for ix in i32},
            },
        ),
        16,
    )
    c32 = allocate_kv_cache(kv32, torch.device("cpu"), KVCacheLayout.BLNHC)
    sc32 = PrefillOffloadConnector(cfg32, KVConnectorRole.SCHEDULER, kv32)
    wk32 = PrefillOffloadConnector(cfg32, KVConnectorRole.WORKER, kv32)
    wk32.register_kv_caches(c32)
    assert (
        len({c32[m].data_ptr() for m in m32}) == 2
        and len({c32[ix].data_ptr() for ix in i32}) == 2
    )

    p150 = list(range(100, 250))
    ref32_m = {lyr: _gen_layer_kv(lyr + 1, 150, 1, 4) for lyr in range(6)}
    ref32_x = {lyr: _gen_u8(lyr + 5, 150, 1, 8) for lyr in range(1, 6)}
    r32 = _make_request("ds32", p150)
    sc32.get_num_new_matched_tokens(r32, 0)
    sc32.update_state_after_alloc(r32, _make_kv_blocks(([1, 2, 3],)), 0)
    mc1 = sc32.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r32, ([1, 2],))],
            num_scheduled_tokens={"ds32": 100},
        )
    )
    wk32.bind_connector_metadata(mc1)  # type: ignore[arg-type]
    wk32.start_load_kv(None, request_ids=["ds32"])  # type: ignore[arg-type]
    for lyr in range(6):
        if lyr >= 1:
            wk32.wait_for_layer_write(i32[lyr - 1])
            _write_u8_into_cache(
                c32[i32[lyr - 1]], [1, 2], block_size, ref32_x[lyr], 0, 100
            )
            wk32.save_kv_layer_write(
                i32[lyr - 1],
                c32[i32[lyr - 1]],
                None,  # type: ignore[arg-type]
            )
            wk32.wait_for_layer_load(i32[lyr - 1])
            wk32.save_kv_layer(
                i32[lyr - 1],
                c32[i32[lyr - 1]],
                None,  # type: ignore[arg-type]
            )
        wk32.wait_for_layer_write(m32[lyr])
        _write_kv_into_cache(
            c32[m32[lyr]], [1, 2], block_size, ref32_m[lyr][0], ref32_m[lyr][1], 0, 100
        )
        wk32.save_kv_layer_write(
            m32[lyr],
            c32[m32[lyr]],
            None,  # type: ignore[arg-type]
        )
        wk32.wait_for_layer_load(m32[lyr])
        wk32.save_kv_layer(m32[lyr], c32[m32[lyr]], None)  # type: ignore[arg-type]
    wk32.wait_for_save()
    for t in c32.values():
        t.zero_()
    mc2 = sc32.build_connector_meta(
        _make_scheduler_output(
            cached_reqs=CachedRequestData(
                req_ids=["ds32"],
                new_token_ids=[[]],
                new_block_ids=[([3],)],
                num_computed_tokens=[100],
                num_output_tokens=[0],
            ),
            num_scheduled_tokens={"ds32": 50},
        )
    )
    wk32.bind_connector_metadata(mc2)  # type: ignore[arg-type]
    wk32.start_load_kv(None, request_ids=["ds32"])  # type: ignore[arg-type]
    for lyr in range(6):
        if lyr >= 1:
            wk32.wait_for_layer_write(i32[lyr - 1])
            _write_u8_into_cache(
                c32[i32[lyr - 1]], [1, 2, 3], block_size, ref32_x[lyr], 100, 150
            )
            wk32.save_kv_layer_write(
                i32[lyr - 1],
                c32[i32[lyr - 1]],
                None,  # type: ignore[arg-type]
            )
            wk32.wait_for_layer_load(i32[lyr - 1])
            assert torch.equal(
                _read_u8_from_cache(c32[i32[lyr - 1]], [1, 2, 3], block_size, 150),
                ref32_x[lyr],
            )
            wk32.save_kv_layer(
                i32[lyr - 1],
                c32[i32[lyr - 1]],
                None,  # type: ignore[arg-type]
            )
        wk32.wait_for_layer_write(m32[lyr])
        _write_kv_into_cache(
            c32[m32[lyr]],
            [1, 2, 3],
            block_size,
            ref32_m[lyr][0],
            ref32_m[lyr][1],
            100,
            150,
        )
        wk32.save_kv_layer_write(
            m32[lyr],
            c32[m32[lyr]],
            None,  # type: ignore[arg-type]
        )
        wk32.wait_for_layer_load(m32[lyr])
        got32_k, got32_v = _read_kv_from_cache(
            c32[m32[lyr]], [1, 2, 3], block_size, 150, 4
        )
        assert torch.equal(got32_k, ref32_m[lyr][0])
        assert torch.equal(got32_v, ref32_m[lyr][1])
        wk32.save_kv_layer(m32[lyr], c32[m32[lyr]], None)  # type: ignore[arg-type]
    wk32.wait_for_save()
    sc32.request_finished_all_groups(r32, ([1, 2, 3],))
    # Mixed cold + hit step:
    r32_hit = _make_request("ds32_hit", p150)
    r32_cold = _make_request("ds32_cold", list(range(500, 564)))
    assert sc32.get_num_new_matched_tokens(r32_hit, 0) == (128, False)
    assert sc32.get_num_new_matched_tokens(r32_cold, 0) == (0, False)
    wk32.shutdown()

    # (2) GLM-5.3-Flash (`index_topk_freq=4`, `B_main=2, B_idx=2`,
    # `CircularBufferManager` tail `B_swa=2`):
    g_main = [f"layers.{lyr}.self_attn" for lyr in range(8)]
    g_idx = ["layers.0.self_attn.indexer.k_cache", "layers.4.self_attn.indexer.k_cache"]
    g_tl = [
        "layers.0.self_attn.indexer.tail_cache",
        "layers.4.self_attn.indexer.tail_cache",
    ]
    tl_spec = AttentionSpec(
        block_size=4,
        num_kv_heads=2,
        head_size=8,
        head_size_v=0,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    cfg_glm = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_layerwise_reuse": True,
            "num_layerwise_rooms": 2,
            "enable_indexer_layerwise_reuse": True,
            "num_indexer_rooms": 2,
            "enable_swa_layerwise_reuse": True,
            "num_swa_rooms": 2,
            "num_ddr_blocks": 16,
        },
    )
    b_glm = LayerwiseKVCacheConfigBuilder()
    kv_glm = b_glm.get_kv_cache_config_from_groups(
        cfg_glm,
        b_glm.get_kv_cache_groups(
            cfg_glm,
            {
                **{m: KVCacheLayerConfig(m_cfg, s32_m) for m in g_main},
                **{ix: KVCacheLayerConfig(m_cfg, s32_x) for ix in g_idx},
                **{
                    tl: KVCacheLayerConfig(CircularBufferManager.config(), tl_spec)
                    for tl in g_tl
                },
            },
        ),
        10,
    )
    c_glm = allocate_kv_cache(kv_glm, torch.device("cpu"), KVCacheLayout.BLNHC)
    sc_glm = PrefillOffloadConnector(cfg_glm, KVConnectorRole.SCHEDULER, kv_glm)
    wk_glm = PrefillOffloadConnector(cfg_glm, KVConnectorRole.WORKER, kv_glm)
    wk_glm.register_kv_caches(c_glm)
    ref_tl = {lyr: _gen_u8(lyr + 70, 4, 2, 8) for lyr in (0, 4)}
    r_glm = _make_request("glm53", list(range(2000, 2192)))
    sc_glm.get_num_new_matched_tokens(r_glm, 0)
    sc_glm.update_state_after_alloc(r_glm, _make_kv_blocks(([1, 2, 3], [4])), 0)
    mg1 = sc_glm.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r_glm, ([1, 2], [4]))],
            num_scheduled_tokens={"glm53": 96},
        )
    )
    wk_glm.bind_connector_metadata(mg1)  # type: ignore[arg-type]
    wk_glm.start_load_kv(None, request_ids=["glm53"])  # type: ignore[arg-type]
    for lyr in range(8):
        if lyr in (0, 4):
            ix, tl = (
                f"layers.{lyr}.self_attn.indexer.k_cache",
                f"layers.{lyr}.self_attn.indexer.tail_cache",
            )
            wk_glm.wait_for_layer_load(ix)
            wk_glm.wait_for_layer_load(tl)
            _write_u8_into_cache(c_glm[tl], [4], 4, ref_tl[lyr], 0, 4)
            wk_glm.save_kv_layer(ix, c_glm[ix], None)  # type: ignore[arg-type]
            wk_glm.save_kv_layer(tl, c_glm[tl], None)  # type: ignore[arg-type]
        wk_glm.wait_for_layer_write(g_main[lyr])
        wk_glm.save_kv_layer_write(
            g_main[lyr],
            c_glm[g_main[lyr]],
            None,  # type: ignore[arg-type]
        )
        wk_glm.wait_for_layer_load(g_main[lyr])
        wk_glm.save_kv_layer(
            g_main[lyr],
            c_glm[g_main[lyr]],
            None,  # type: ignore[arg-type]
        )
    wk_glm.wait_for_save()
    for tl in g_tl:
        c_glm[tl].zero_()
    mg2 = sc_glm.build_connector_meta(
        _make_scheduler_output(
            cached_reqs=CachedRequestData(
                req_ids=["glm53"],
                new_token_ids=[[]],
                new_block_ids=[([3], [])],
                num_computed_tokens=[96],
                num_output_tokens=[0],
            ),
            num_scheduled_tokens={"glm53": 96},
        )
    )
    wk_glm.bind_connector_metadata(mg2)  # type: ignore[arg-type]
    wk_glm.start_load_kv(None, request_ids=["glm53"])  # type: ignore[arg-type]
    for lyr in range(8):
        if lyr in (0, 4):
            ix, tl = (
                f"layers.{lyr}.self_attn.indexer.k_cache",
                f"layers.{lyr}.self_attn.indexer.tail_cache",
            )
            wk_glm.wait_for_layer_load(ix)
            wk_glm.wait_for_layer_load(tl)
            assert torch.equal(_read_u8_from_cache(c_glm[tl], [4], 4, 4), ref_tl[lyr])
            wk_glm.save_kv_layer(ix, c_glm[ix], None)  # type: ignore[arg-type]
            wk_glm.save_kv_layer(tl, c_glm[tl], None)  # type: ignore[arg-type]
        wk_glm.wait_for_layer_write(g_main[lyr])
        wk_glm.save_kv_layer_write(
            g_main[lyr],
            c_glm[g_main[lyr]],
            None,  # type: ignore[arg-type]
        )
        wk_glm.wait_for_layer_load(g_main[lyr])
        wk_glm.save_kv_layer(
            g_main[lyr],
            c_glm[g_main[lyr]],
            None,  # type: ignore[arg-type]
        )
    wk_glm.wait_for_save()
    wk_glm.shutdown()

    # (3) Kimi-K3.1 (`MambaManager` KDA unrotated + `B_main=2, B_idx=2`): 2-chunk reload
    # OK, cross-req blocked!
    k_main = [f"layers.{lyr}.self_attn" for lyr in range(4)]
    k_idx = [f"layers.{lyr}.self_attn.indexer.k_cache" for lyr in range(4)]
    k_mamba = [f"layers.{lyr}.kda" for lyr in range(2)]
    kda_spec = MambaSpec(
        block_size=block_size, shapes=((4, 16),), dtypes=(torch.float16,)
    )
    cfg_km = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_layerwise_reuse": True,
            "num_layerwise_rooms": 2,
            "enable_indexer_layerwise_reuse": True,
            "num_indexer_rooms": 2,
            "num_ddr_blocks": 12,
        },
    )
    b_km = LayerwiseKVCacheConfigBuilder()
    kv_km = b_km.get_kv_cache_config_from_groups(
        cfg_km,
        b_km.get_kv_cache_groups(
            cfg_km,
            {
                **{m: KVCacheLayerConfig(m_cfg, s32_m) for m in k_main},
                **{ix: KVCacheLayerConfig(m_cfg, s32_x) for ix in k_idx},
                **{
                    k: KVCacheLayerConfig(
                        MambaManager.config(enable_prefix_caching=False), kda_spec
                    )
                    for k in k_mamba
                },
            },
        ),
        8,
    )
    c_km = allocate_kv_cache(kv_km, torch.device("cpu"), KVCacheLayout.BLNHC)
    sc_km = PrefillOffloadConnector(cfg_km, KVConnectorRole.SCHEDULER, kv_km)
    wk_km = PrefillOffloadConnector(cfg_km, KVConnectorRole.WORKER, kv_km)
    wk_km.register_kv_caches(c_km)
    assert (
        sc_km.scheduler_manager is not None
        and sc_km.scheduler_manager.has_unoffloaded_stateful_groups is True
    )
    assert len({c_km[k].data_ptr() for k in k_mamba}) == 2
    p_km = list(range(7000, 7192))
    rk1 = _make_request("kimi1", p_km)
    ref_km = {lyr: _gen_layer_kv(lyr + 3, 192, 1, 4) for lyr in range(4)}
    sc_km.get_num_new_matched_tokens(rk1, 0)
    sc_km.update_state_after_alloc(rk1, _make_kv_blocks(([1, 2, 3], [4, 5, 6])), 0)
    mk1 = sc_km.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(rk1, ([1, 2], [4, 5]))],
            num_scheduled_tokens={"kimi1": 96},
        )
    )
    wk_km.bind_connector_metadata(mk1)  # type: ignore[arg-type]
    wk_km.start_load_kv(None, request_ids=["kimi1"])  # type: ignore[arg-type]
    for lyr in range(4):
        wk_km.wait_for_layer_write(k_idx[lyr])
        wk_km.save_kv_layer_write(
            k_idx[lyr],
            c_km[k_idx[lyr]],
            None,  # type: ignore[arg-type]
        )
        wk_km.wait_for_layer_load(k_idx[lyr])
        wk_km.save_kv_layer(
            k_idx[lyr],
            c_km[k_idx[lyr]],
            None,  # type: ignore[arg-type]
        )
        wk_km.wait_for_layer_write(k_main[lyr])
        _write_kv_into_cache(
            c_km[k_main[lyr]],
            [1, 2, 3],
            block_size,
            ref_km[lyr][0],
            ref_km[lyr][1],
            0,
            96,
        )
        wk_km.save_kv_layer_write(
            k_main[lyr],
            c_km[k_main[lyr]],
            None,  # type: ignore[arg-type]
        )
        wk_km.wait_for_layer_load(k_main[lyr])
        wk_km.save_kv_layer(
            k_main[lyr],
            c_km[k_main[lyr]],
            None,  # type: ignore[arg-type]
        )
    wk_km.wait_for_save()
    for m in k_main:
        c_km[m].fill_(-999.0)
    mk2 = sc_km.build_connector_meta(
        _make_scheduler_output(
            cached_reqs=CachedRequestData(
                req_ids=["kimi1"],
                new_token_ids=[[]],
                new_block_ids=[([3], [6])],
                num_computed_tokens=[96],
                num_output_tokens=[0],
            ),
            num_scheduled_tokens={"kimi1": 96},
        )
    )
    wk_km.bind_connector_metadata(mk2)  # type: ignore[arg-type]
    wk_km.start_load_kv(None, request_ids=["kimi1"])  # type: ignore[arg-type]
    for lyr in range(4):
        wk_km.wait_for_layer_load(k_idx[lyr])
        wk_km.save_kv_layer(
            k_idx[lyr],
            c_km[k_idx[lyr]],
            None,  # type: ignore[arg-type]
        )
        wk_km.wait_for_layer_write(k_main[lyr])
        _write_kv_into_cache(
            c_km[k_main[lyr]],
            [1, 2, 3],
            block_size,
            ref_km[lyr][0],
            ref_km[lyr][1],
            96,
            192,
        )
        wk_km.save_kv_layer_write(
            k_main[lyr],
            c_km[k_main[lyr]],
            None,  # type: ignore[arg-type]
        )
        wk_km.wait_for_layer_load(k_main[lyr])
        gotkm_k, gotkm_v = _read_kv_from_cache(
            c_km[k_main[lyr]], [1, 2, 3], block_size, 192, 4
        )
        assert torch.equal(gotkm_k, ref_km[lyr][0])
        assert torch.equal(gotkm_v, ref_km[lyr][1])
        wk_km.save_kv_layer(
            k_main[lyr],
            c_km[k_main[lyr]],
            None,  # type: ignore[arg-type]
        )
    wk_km.wait_for_save()
    sc_km.request_finished_all_groups(rk1, ([1, 2, 3], [4, 5, 6]))
    assert sc_km.get_num_new_matched_tokens(_make_request("kimi2", p_km), 0) == (
        0,
        False,
    )
    wk_km.shutdown()

    # (4) DeepSeek-V4 (`fp8_ds_mla` C4 + `INDEXER C4` + `SWACache` + `comp` +
    # `idx_comp`, `B=2`):
    m_v4 = [f"layers.{lyr}.self_attn" for lyr in range(4)]
    i_v4 = [f"layers.{lyr}.self_attn.indexer.k_cache" for lyr in range(4)]
    s_v4 = [f"layers.{lyr}.self_attn.swa_cache" for lyr in range(4)]
    c_v4 = [f"layers.{lyr}.self_attn.compressor.state_cache" for lyr in range(4)]
    ic_v4 = [
        f"layers.{lyr}.self_attn.indexer.compressor.state_cache" for lyr in range(4)
    ]
    mla_v4 = MLAAttentionSpec(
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
    idx_v4 = AttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=8,
        head_size_v=0,
        tokens_per_state=4,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    swa_v4 = AttentionSpec(
        block_size=64, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    comp_v4 = AttentionSpec(
        block_size=4, num_kv_heads=1, head_size=32, head_size_v=0, dtype=torch.uint8
    )
    cfg_v4 = _make_vllm_config(
        block_size=256,
        extra_config={
            "enable_layerwise_reuse": True,
            "num_layerwise_rooms": 2,
            "enable_indexer_layerwise_reuse": True,
            "num_indexer_rooms": 2,
            "enable_swa_layerwise_reuse": True,
            "num_swa_rooms": 2,
            "num_ddr_blocks": 80,
        },
    )
    b_v4 = LayerwiseKVCacheConfigBuilder()
    kv_v4 = b_v4.get_kv_cache_config_from_groups(
        cfg_v4,
        b_v4.get_kv_cache_groups(
            cfg_v4,
            {
                **{m: KVCacheLayerConfig(m_cfg, mla_v4) for m in m_v4},
                **{ix: KVCacheLayerConfig(m_cfg, idx_v4) for ix in i_v4},
                **{
                    sw: KVCacheLayerConfig(
                        SlidingWindowManager.config(sliding_window=128), swa_v4
                    )
                    for sw in s_v4
                },
                **{
                    c: KVCacheLayerConfig(
                        SlidingWindowManager.config(sliding_window=8), comp_v4
                    )
                    for c in c_v4
                },
                **{
                    ic: KVCacheLayerConfig(
                        SlidingWindowManager.config(sliding_window=8), comp_v4
                    )
                    for ic in ic_v4
                },
            },
        ),
        160,
    )
    c4_cache = allocate_kv_cache(kv_v4, torch.device("cpu"), KVCacheLayout.BLNHC)
    sc_v4 = PrefillOffloadConnector(cfg_v4, KVConnectorRole.SCHEDULER, kv_v4)
    wk_v4 = PrefillOffloadConnector(cfg_v4, KVConnectorRole.WORKER, kv_v4)
    wk_v4.register_kv_caches(c4_cache)
    c4_ref = {
        lyr: torch.tensor(
            [((lyr * 19 + i) % 211) + 1 for i in range(37376)], dtype=torch.uint8
        )
        for lyr in range(4)
    }
    c_ref = {lyr: _gen_u8(lyr + 31, 256, 1, 32) for lyr in range(4)}
    ic_ref = {lyr: _gen_u8(lyr + 47, 256, 1, 32) for lyr in range(4)}
    ev_blks = list(range(10, 74))
    od_blks = list(range(84, 148))
    p_v4 = list(range(10000, 10288))
    rv4_1 = _make_request("v4_1", p_v4[:256])
    sc_v4.get_num_new_matched_tokens(rv4_1, 0)
    blks_v4_1 = ([1], [2, 3, 4, 5], ev_blks, od_blks)
    sc_v4.update_state_after_alloc(rv4_1, _make_kv_blocks(blks_v4_1), 0)
    mv4_1 = sc_v4.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(rv4_1, blks_v4_1)],
            num_scheduled_tokens={"v4_1": 256},
        )
    )
    wk_v4.bind_connector_metadata(mv4_1)  # type: ignore[arg-type]
    wk_v4.start_load_kv(None, request_ids=["v4_1"])  # type: ignore[arg-type]
    for lyr in range(4):
        for ln in (i_v4[lyr], s_v4[lyr]):
            wk_v4.wait_for_layer_load(ln)
            wk_v4.save_kv_layer(ln, c4_cache[ln], None)  # type: ignore[arg-type]
        cb = ev_blks if lyr % 2 == 0 else od_blks
        for ln, rt in ((ic_v4[lyr], ic_ref[lyr]), (c_v4[lyr], c_ref[lyr])):
            wk_v4.wait_for_layer_write(ln)
            _write_u8_into_cache(c4_cache[ln], cb, 4, rt, 0, 256)
            wk_v4.save_kv_layer_write(ln, c4_cache[ln], None)  # type: ignore[arg-type]
            wk_v4.wait_for_layer_load(ln)
            wk_v4.save_kv_layer(ln, c4_cache[ln], None)  # type: ignore[arg-type]
        wk_v4.wait_for_layer_write(m_v4[lyr])
        mv = torch.empty(0, dtype=torch.uint8).set_(
            c4_cache[m_v4[lyr]].untyped_storage()
        )
        ms = c4_cache[m_v4[lyr]].stride(0) * c4_cache[m_v4[lyr]].element_size()
        mo = c4_cache[m_v4[lyr]].storage_offset() * c4_cache[m_v4[lyr]].element_size()
        mv[mo + ms : mo + ms + 37376].copy_(c4_ref[lyr])
        wk_v4.save_kv_layer_write(
            m_v4[lyr],
            c4_cache[m_v4[lyr]],
            None,  # type: ignore[arg-type]
        )
        wk_v4.wait_for_layer_load(m_v4[lyr])
        wk_v4.save_kv_layer(
            m_v4[lyr],
            c4_cache[m_v4[lyr]],
            None,  # type: ignore[arg-type]
        )
    wk_v4.wait_for_save()
    sc_v4.request_finished_all_groups(rv4_1, blks_v4_1)

    rv4_2 = _make_request("v4_2", p_v4)
    assert sc_v4.get_num_new_matched_tokens(rv4_2, 0) == (256, False)
    blks_v4_2 = ([1, 7], [2, 3, 4, 5, 6], list(range(10, 82)), list(range(84, 156)))
    sc_v4.update_state_after_alloc(rv4_2, _make_kv_blocks(blks_v4_2), 256)
    mv4_2 = sc_v4.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(rv4_2, blks_v4_2, num_computed_tokens=256)],
            num_scheduled_tokens={"v4_2": 32},
        )
    )
    wk_v4.bind_connector_metadata(mv4_2)  # type: ignore[arg-type]
    wk_v4.start_load_kv(None, request_ids=["v4_2"])  # type: ignore[arg-type]
    for lyr in range(4):
        for ln in (i_v4[lyr], s_v4[lyr]):
            wk_v4.wait_for_layer_load(ln)
            wk_v4.save_kv_layer(ln, c4_cache[ln], None)  # type: ignore[arg-type]
        live_cb = [72, 73] if lyr % 2 == 0 else [146, 147]
        for ln, rt in ((ic_v4[lyr], ic_ref[lyr]), (c_v4[lyr], c_ref[lyr])):
            wk_v4.wait_for_layer_load(ln)
            assert torch.equal(
                _read_u8_from_cache(c4_cache[ln], live_cb, 4, 8), rt[248:256]
            )
            wk_v4.save_kv_layer(ln, c4_cache[ln], None)  # type: ignore[arg-type]
        wk_v4.wait_for_layer_load(m_v4[lyr])
        mv = torch.empty(0, dtype=torch.uint8).set_(
            c4_cache[m_v4[lyr]].untyped_storage()
        )
        ms = c4_cache[m_v4[lyr]].stride(0) * c4_cache[m_v4[lyr]].element_size()
        mo = c4_cache[m_v4[lyr]].storage_offset() * c4_cache[m_v4[lyr]].element_size()
        assert torch.equal(mv[mo + ms : mo + ms + 37376], c4_ref[lyr])
        wk_v4.save_kv_layer(
            m_v4[lyr],
            c4_cache[m_v4[lyr]],
            None,  # type: ignore[arg-type]
        )
    wk_v4.wait_for_save()
    wk_v4.shutdown()

    # (5) MiniMax-M4 / HY-V4-Flash (`kv_sharing_map` + unhooked prior-occupant drain):
    hy_main = [f"layers.{lyr}.self_attn" for lyr in range(6)]
    cfg_hy = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_layerwise_reuse": True,
            "num_layerwise_rooms": 2,
            "kv_sharing_map": {"layers.3.self_attn": "layers.0.self_attn"},
            "num_ddr_blocks": 8,
        },
    )
    b_hy = LayerwiseKVCacheConfigBuilder()
    kv_hy = b_hy.get_kv_cache_config_from_groups(
        cfg_hy,
        b_hy.get_kv_cache_groups(
            cfg_hy, {m: KVCacheLayerConfig(m_cfg, s32_m) for m in hy_main}
        ),
        6,
    )
    c_hy = allocate_kv_cache(kv_hy, torch.device("cpu"), KVCacheLayout.BLNHC)
    sc_hy = PrefillOffloadConnector(cfg_hy, KVConnectorRole.SCHEDULER, kv_hy)
    wk_hy = PrefillOffloadConnector(cfg_hy, KVConnectorRole.WORKER, kv_hy)
    wk_hy.register_kv_caches(c_hy)
    assert (
        c_hy["layers.3.self_attn"].data_ptr() == c_hy["layers.0.self_attn"].data_ptr()
    )
    # Unhooked prior-occupant drain: skip `save_kv_layer` on `layers.1`, then
    # `wait_for_layer_write("layers.3.self_attn")` or `layers.2`:
    r_hy = _make_request("hy_1", list(range(50, 114)))
    sc_hy.get_num_new_matched_tokens(r_hy, 0)
    sc_hy.update_state_after_alloc(r_hy, _make_kv_blocks(([1],)), 0)
    m_hy = sc_hy.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r_hy, ([1],))],
            num_scheduled_tokens={"hy_1": 64},
        )
    )
    wk_hy.bind_connector_metadata(m_hy)  # type: ignore[arg-type]
    wk_hy.start_load_kv(None, request_ids=["hy_1"])  # type: ignore[arg-type]
    # Deliberately call ONLY `wait_for_layer_load("layers.0.self_attn")` (no
    # `save_kv_layer`), then write layer 2 (same room as layer 0 if unpinned; wait
    # layers 1 and 2):
    assert wk_hy.worker_handler is not None
    r0_key = wk_hy.worker_handler.layer_rooms["layers.1.self_attn"]
    # Skip calling hooks on layers.1, call wait_for_layer_write on the next occupant of
    # r0_key:
    next_in_r0 = next(
        ln
        for ln, rk in wk_hy.worker_handler.layer_rooms.items()
        if rk == r0_key and ln != "layers.1.self_attn"
    )
    wk_hy.wait_for_layer_write(next_in_r0)
    assert "layers.1.self_attn" in wk_hy.worker_handler._saved_layers
    wk_hy.wait_for_save()
    wk_hy.shutdown()

    # (6) Standalone `B_idx`-only + `B_swa`-only + Phase-1 bulk
    # `enable_indexer_layerwise_reuse=False` guard:
    for standalone_key in (
        "enable_indexer_layerwise_reuse",
        "enable_swa_layerwise_reuse",
    ):
        st_cfg = _make_vllm_config(
            block_size=block_size,
            extra_config={
                "enable_layerwise_reuse": False,
                standalone_key: True,
                "num_ddr_blocks": 8,
            },
        )
        st_lcs = {
            **{
                f"layers.{lyr}.self_attn": KVCacheLayerConfig(m_cfg, s32_m)
                for lyr in range(4)
            },
            **{
                f"layers.{lyr}.self_attn.indexer.k_cache": KVCacheLayerConfig(
                    m_cfg, s32_x
                )
                for lyr in range(4)
            },
            **{
                f"layers.{lyr}.self_attn.swa_cache": KVCacheLayerConfig(
                    SlidingWindowManager.config(sliding_window=64), s32_m
                )
                for lyr in range(4)
            },
        }
        st_b = LayerwiseKVCacheConfigBuilder()
        st_kv = st_b.get_kv_cache_config_from_groups(
            st_cfg, st_b.get_kv_cache_groups(st_cfg, st_lcs), 8
        )
        st_c = allocate_kv_cache(st_kv, torch.device("cpu"), KVCacheLayout.BLNHC)
        st_w = PrefillOffloadConnector(st_cfg, KVConnectorRole.WORKER, st_kv)
        st_w.register_kv_caches(st_c)
        assert st_w.worker_handler is not None and isinstance(
            st_w.worker_handler.slot_gate, RoomSlotGate
        )
        assert (
            len({st_c[f"layers.{lyr}.self_attn"].data_ptr() for lyr in range(4)}) == 4
        )
        if standalone_key == "enable_indexer_layerwise_reuse":
            assert (
                len(
                    {
                        st_c[f"layers.{lyr}.self_attn.indexer.k_cache"].data_ptr()
                        for lyr in range(4)
                    }
                )
                == 3
            )
        else:
            assert (
                len(
                    {
                        st_c[f"layers.{lyr}.self_attn.swa_cache"].data_ptr()
                        for lyr in range(4)
                    }
                )
                == 3
            )
        st_w.shutdown()

    bulk_cfg = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_layerwise_reuse": True,
            "num_layerwise_rooms": 2,
            "enable_indexer_layerwise_reuse": False,
            "num_ddr_blocks": 8,
        },
    )
    bulk_b = LayerwiseKVCacheConfigBuilder()
    bulk_kv = bulk_b.get_kv_cache_config_from_groups(
        bulk_cfg,
        bulk_b.get_kv_cache_groups(
            bulk_cfg,
            {
                **{
                    f"layers.{lyr}.self_attn": KVCacheLayerConfig(m_cfg, s32_m)
                    for lyr in range(4)
                },
                **{
                    f"layers.{lyr}.self_attn.indexer.k_cache": KVCacheLayerConfig(
                        m_cfg, s32_x
                    )
                    for lyr in range(4)
                },
            },
        ),
        8,
    )
    bulk_c = allocate_kv_cache(bulk_kv, torch.device("cpu"), KVCacheLayout.BLNHC)
    bulk_w = PrefillOffloadConnector(bulk_cfg, KVConnectorRole.WORKER, bulk_kv)
    bulk_w.register_kv_caches(bulk_c)
    assert bulk_w.worker_handler is not None
    assert len(bulk_w.worker_handler.indexer_layers) == 4
    assert all(
        f"layers.{lyr}.self_attn.indexer.k_cache"
        not in bulk_w.worker_handler.layer_rooms
        for lyr in range(4)
    )
    bulk_w.shutdown()

    # (7) Rotated-group (`enable_layerwise_reuse=True`) +
    # `skip_reading_external_kv=True` DDR exhaustion raises `RuntimeError`:
    cfg_exh = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_layerwise_reuse": True,
            "num_layerwise_rooms": 2,
            "num_ddr_blocks": 1,
        },
    )
    b_exh = LayerwiseKVCacheConfigBuilder()
    kv_exh = b_exh.get_kv_cache_config_from_groups(
        cfg_exh,
        b_exh.get_kv_cache_groups(
            cfg_exh,
            {
                f"layers.{lyr}.self_attn": KVCacheLayerConfig(m_cfg, s32_m)
                for lyr in range(4)
            },
        ),
        4,
    )
    sc_exh = PrefillOffloadConnector(cfg_exh, KVConnectorRole.SCHEDULER, kv_exh)
    r_pin = _make_request("rot_pin", list(range(10, 74)))
    assert sc_exh.get_num_new_matched_tokens(r_pin, 0) == (0, False)
    sc_exh.update_state_after_alloc(r_pin, _make_kv_blocks(([1],)), 0)
    sc_exh.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r_pin, ([1],))],
            num_scheduled_tokens={"rot_pin": 64},
        )
    )
    r_bypass = Request(
        request_id="rot_bypass",
        prompt_token_ids=list(range(100, 164)),
        sampling_params=SamplingParams(max_tokens=1, skip_reading_prefix_cache=True),
        pooling_params=None,
    )
    sc_exh.update_state_after_alloc(r_bypass, _make_kv_blocks(([2],)), 0)
    with pytest.raises(RuntimeError, match="DDR pool exhausted"):
        sc_exh.build_connector_meta(
            _make_scheduler_output(
                new_reqs=[_make_new_req_data(r_bypass, ([2],))],
                num_scheduled_tokens={"rot_bypass": 64},
            )
        )


def test_real_kv_cache_manager_disables_gpu_caching_and_preserves_ddr_prefix_cache():
    """Verify real KVCacheManager LIFO block reuse without BlockPool crash & DDR prefix
    cache preservation.
    """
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
    pd_kv = KVCacheConfig(
        num_blocks=7,
        kv_cache_tensors=[],
        kv_cache_groups=[_make_group(["layers.0.self_attn"], main_spec)],
    )

    for extra, kv_cfg in (
        (
            {
                "enable_layerwise_reuse": True,
                "num_layerwise_rooms": 2,
                "num_ddr_blocks": 8,
            },
            hy_kv,
        ),
        ({"enable_pd_ddr_bridge": True, "num_ddr_blocks": 8}, pd_kv),
    ):
        vllm_cfg = _make_vllm_config(
            block_size=block_size, enable_prefix_caching=True, extra_config=extra
        )
        sched = PrefillOffloadConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
        mgr = KVCacheManager(
            kv_cache_config=kv_cfg,
            max_model_len=1024,
            scheduler_block_size=block_size,
            hash_block_size=block_size,
            enable_caching=True,
        )
        sched.bind_kv_cache_manager(mgr)
        assert vllm_cfg.cache_config.enable_prefix_caching is True
        assert mgr.enable_caching is False
        assert mgr.mamba_shared_prefix_checkpoint is False
        if hasattr(mgr.coordinator, "enable_caching"):
            assert mgr.coordinator.enable_caching is False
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
        r1 = _make_request("real_r1", toks)
        blks1 = mgr.allocate_slots(r1, 256)
        assert blks1 is not None and len(blks1.blocks[0]) == 4
        if len(blks1.blocks) > 1:
            live_mamba1 = [b for b in blks1.blocks[1] if b.block_id != 0]
            assert 1 <= len(live_mamba1) <= 2
        mgr.free(r1)

        r2 = _make_request("real_r2", toks)
        computed_blks, num_comp, _ = mgr.get_computed_blocks(r2)
        assert num_comp == 0
        # Reuses LIFO blocks without raising AssertionError in
        # BlockPool.cache_full_blocks:
        blks2 = mgr.allocate_slots(r2, 256, new_computed_blocks=computed_blks)
        assert blks2 is not None and len(blks2.blocks[0]) == 4
        if len(blks2.blocks) > 1:
            live_mamba2 = [b for b in blks2.blocks[1] if b.block_id != 0]
            assert 1 <= len(live_mamba2) <= 2
        mgr.free(r2)

        # Second PrefillOffloadConfig construction still preserves
        # `enable_ddr_prefix_caching=True`:
        cfg2 = PrefillOffloadConfig.from_vllm_config(vllm_cfg)
        assert cfg2.enable_ddr_prefix_caching is True


# ==============================================================================
# 7. Upstream Hook Compatibility (PR-1 Hook ① / ③ & Non-Idempotent Safety)
# ==============================================================================


def test_hooks_compatibility_non_idempotent_kimi_k3_and_amd_minimax_atom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Hook ①/③ non-idempotent connector safety across sparse_attn_indexer,
    glm5next, Kimi-K3, and AMD MiniMax.
    """
    from vllm.model_executor.layers import sparse_attn_indexer as sai_mod
    from vllm.model_executor.layers.attention.kv_transfer_utils import (
        maybe_transfer_kv_layer,
        maybe_transfer_kv_write,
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
    from vllm.models.deepseek_v4.amd import rocm as dv4_rocm_mod
    from vllm.models.deepseek_v4.cpu import cpu_sparse as dv4_cpu_mod
    from vllm.models.deepseek_v32.amd import rocm as ds32_rocm_mod
    from vllm.models.glm5next.amd import sparse_indexer as glm_amd_mod
    from vllm.models.hy_v4_flash.nvidia import compressed_indexer as hy_idx_mod
    from vllm.models.kimi_k3.amd import dsa as kimi_amd_mod
    from vllm.models.kimi_k3.nvidia import dsa as kimi_dsa_mod
    from vllm.models.minimax_m3.amd import model as amd_mm_mod
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as rocm_aiter_mod
    from vllm.v1.attention.ops import rocm_paged_mxfp4_indexer as rocm_mxfp4_mod

    class _NonIdempotentSpy:
        def __init__(self, *, split_hook: bool = False) -> None:
            self.supports_split_kv_write_hook = split_hook
            self.events: list[tuple[str, str]] = []
            self.load_counts: dict[str, int] = {}
            self.save_counts: dict[str, int] = {}

        def reset(self) -> None:
            self.events.clear()
            self.load_counts.clear()
            self.save_counts.clear()

        def has_connector_metadata(self) -> bool:
            return True

        def wait_for_layer_load(self, layer_name: str) -> None:
            cnt = self.load_counts.get(layer_name, 0) + 1
            if cnt > 1:
                raise AssertionError(
                    f"Duplicate wait_for_layer_load({layer_name!r}) #{cnt}"
                )
            self.load_counts[layer_name] = cnt
            self.events.append(("wait_load", layer_name))

        def wait_for_layer_write(
            self, layer_name: str, fallback_to_load: bool = False
        ) -> None:
            del fallback_to_load
            self.events.append(("wait_write", layer_name))

        def save_kv_layer_write(self, layer_name: str, kv_cache: Any, md: Any) -> None:
            del kv_cache, md
            self.events.append(("save_write", layer_name))

        def save_kv_layer(self, layer_name: str, kv_cache: Any, md: Any) -> None:
            del kv_cache, md
            cnt = self.save_counts.get(layer_name, 0) + 1
            if cnt > 1:
                raise AssertionError(f"Duplicate save_kv_layer({layer_name!r}) #{cnt}")
            self.save_counts[layer_name] = cnt
            self.events.append(("save", layer_name))

    spy = _NonIdempotentSpy(split_hook=False)
    monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", spy)
    monkeypatch.setattr(
        "vllm.model_executor.layers.attention.kv_transfer_utils.is_v1_kv_transfer_group",
        lambda: True,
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
    amd_map = {
        "ds.idx": idx_md,
        "ds32_rocm.main": idx_md,
        "ds32_rocm.idx": idx_md,
        "glm_nv.idx": idx_md,
        "glm_amd.idx": idx_md,
        "glm_amd.tail": idx_md,
        "rocm_aiter.idx": idx_md,
        "rocm_mxfp4.idx": idx_md,
        "kimi.idx": idx_md,
        "kimi.main": SimpleNamespace(num_prefills=0),
        "kimi_amd.idx": idx_md,
        "hy.k_cache": idx_md,
        "hy.tail_cache": idx_md,
        "layers.1.self_attn": SimpleNamespace(),
        "layers.1.self_attn.index_cache": SimpleNamespace(),
        "dv4.swa": SimpleNamespace(),
        "dv4.main": SimpleNamespace(),
        "dv4.comp": SimpleNamespace(),
        "dv4.idx": SimpleNamespace(),
        "dv4.idx_comp": SimpleNamespace(),
    }
    sm_map = {k: idx_md.slot_mapping for k in amd_map}

    for mod in (sai_mod, glm_nv_mod):
        monkeypatch.setattr(mod, "use_fused_mqa_topk", lambda **kw: False)
    monkeypatch.setattr(
        sai_mod, "maybe_gather_indexer_k", lambda k, sm, *a, **kw: (k, sm)
    )

    def _rec_insert(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        active = kv_transfer_state._KV_CONNECTOR_AGENT
        assert active.load_counts
        active.events.append(("insert_kernel", "idx"))

    monkeypatch.setattr(rocm_aiter_mod, "indexer_k_quant_and_cache_triton", _rec_insert)
    monkeypatch.setattr(
        rocm_aiter_mod,
        "rocm_fp8_paged_mqa_logits",
        lambda q_quant, kv_c, w, seq_lens, bt, sm, **kw: torch.zeros(
            (q_quant.shape[0], 4), dtype=torch.float32
        ),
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

    kv_t = torch.zeros((2, 8), dtype=torch.uint8)
    hidden = torch.zeros((2, 4), dtype=torch.float16)
    qq = torch.zeros((2, 1, 8), dtype=torch.uint8)
    weights = torch.zeros((2, 1), dtype=torch.float32)
    topk_buf = torch.zeros((2, 4), dtype=torch.int32)

    with override_forward_context(
        ForwardContext(
            no_compile_layers={
                "layers.1.self_attn": SimpleNamespace(kv_cache=kv_t),
                "kimi.main": SimpleNamespace(kv_cache=kv_t),
            },
            attn_metadata=amd_map,
            slot_mapping=sm_map,
        )
    ):
        # `sparse_attn_indexer`: `skip_k_cache_insert=True` after outer wait -> load
        # count == 1!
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

        # `glm5next` NVIDIA & AMD `sparse_attn_indexer_kpool`
        # (`skip_k_cache_insert=True` & `False`):
        for mod, lname in ((glm_nv_mod, "glm_nv.idx"), (glm_amd_mod, "glm_amd.idx")):
            spy.reset()
            maybe_wait_kv_layer_load(lname)
            mod.sparse_attn_indexer_kpool(
                hidden,
                lname,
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
                True,
            )
            assert spy.load_counts[lname] == 1 and spy.save_counts[lname] == 1

            spy.reset()
            mod.sparse_attn_indexer_kpool(
                hidden,
                lname,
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
            assert spy.load_counts[lname] == 1 and spy.save_counts[lname] == 1

        # `KimiK3DSAIndexer._fused_k_insert`: `wait_for_layer_load` strictly BEFORE
        # insert & `save_write` after!
        kimi_idx = object.__new__(kimi_dsa_mod.KimiK3DSAIndexer)
        kimi_idx.k_cache = SimpleNamespace(
            prefix="kimi.idx", kv_cache=torch.ones((2, 4), dtype=torch.uint8)
        )
        kimi_idx.k_index_norm = SimpleNamespace(
            weight=torch.ones(4), bias=torch.zeros(4), eps=1e-6
        )
        kimi_idx.use_fp4_cache = False
        kimi_idx.topk_indices_buffer = topk_buf
        monkeypatch.setattr(kimi_dsa_mod, "has_kv_transfer_group", lambda: True)

        def _rec_kimi(*args: Any, **kwargs: Any) -> None:
            del args, kwargs
            active = kv_transfer_state._KV_CONNECTOR_AGENT
            assert active.load_counts.get("kimi.idx", 0) == 1
            active.events.append(("kimi_insert", "kimi.idx"))

        monkeypatch.setattr(kimi_dsa_mod, "indexer_k_norm_quant_insert", _rec_kimi)
        spy.reset()
        kimi_idx._fused_k_insert(torch.zeros((2, 4), dtype=torch.float16), 2)
        assert spy.events.index(("wait_load", "kimi.idx")) < spy.events.index(
            ("kimi_insert", "kimi.idx")
        )

        spy_split = _NonIdempotentSpy(split_hook=True)
        monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", spy_split)
        kimi_idx._fused_k_insert(torch.zeros((2, 4), dtype=torch.float16), 2)
        assert (
            spy_split.events.index(("wait_load", "kimi.idx"))
            < spy_split.events.index(("kimi_insert", "kimi.idx"))
            < spy_split.events.index(("save_write", "kimi.idx"))
        )

        # AMD `MiniMaxM3SparseAttention` (`skip_index_topk=True, use_nvfp4_kv=True`):
        spy.reset()
        monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", spy)
        mm_amd = object.__new__(amd_mm_mod.MiniMaxM3SparseAttention)
        mm_amd.layer_name = "layers.1.self_attn"
        mm_amd.skip_index_topk = True
        mm_amd.use_nvfp4_kv = True
        mm_amd.use_aiter_sparse_pa = False
        mm_amd.indexer_emits_table = False
        mm_amd.kv_cache = torch.ones((2, 4), dtype=torch.uint8)
        mm_amd.indexer = SimpleNamespace(
            index_cache=SimpleNamespace(
                prefix="layers.1.self_attn.index_cache",
                kv_cache=torch.ones((2, 4), dtype=torch.uint8),
            )
        )
        mm_amd.impl = SimpleNamespace(
            forward=lambda *a, **kw: torch.zeros((2, 4), dtype=torch.float16)
        )
        mm_amd._wait_kv_layer_loads_before_write()
        mm_amd._run_attention(
            torch.zeros((2, 4), dtype=torch.float16),
            None,
            torch.zeros((2, 4), dtype=torch.float16),
        )
        assert spy.load_counts["layers.1.self_attn.index_cache"] == 1
        assert spy.save_counts["layers.1.self_attn.index_cache"] == 1

        # `maybe_transfer_kv_write` decorator:
        spy_dec = _NonIdempotentSpy(split_hook=True)
        monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", spy_dec)

        @maybe_transfer_kv_write
        def _fake_insert(k_cache: torch.Tensor, layer_name: str) -> None:
            del k_cache
            spy_dec.events.append(("fn_body", layer_name))

        _fake_insert(kv_t, "layers.1.self_attn")
        assert [e[0] for e in spy_dec.events] == ["wait_write", "fn_body", "save_write"]

        # `glm5next/amd/sparse_indexer` `has_decode=True, index_kpool=2,
        # decode_rows_self_filled=True`:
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
        amd_map["glm_amd.idx"] = dec_meta
        amd_map["glm_amd.tail"] = dec_meta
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
        monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", spy)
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

        # `rocm_aiter_sparse_attn_indexer` directly (`skip_k_cache_insert=False` and
        # `True`):
        spy.reset()
        maybe_wait_kv_layer_load("rocm_aiter.idx")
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
            spy.load_counts["rocm_aiter.idx"] == 1
            and spy.save_counts["rocm_aiter.idx"] == 1
        )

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

        # `rocm_mxfp4_sparse_attn_indexer` directly:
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

        # `DeepseekV4ROCMAiterMLAAttention._prepare_and_attn` (multi-stream `aux_streams
        # is not None` path):
        spy_dv4_rocm = _NonIdempotentSpy(split_hook=True)
        monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", spy_dv4_rocm)
        monkeypatch.setattr(
            dv4_rocm_mod,
            "execute_in_parallel",
            lambda default_fn, aux_fns, *a, **kw: (default_fn(), None),
        )
        dv4_rocm = object.__new__(dv4_rocm_mod.DeepseekV4ROCMAiterMLAAttention)
        dv4_rocm.aux_stream_list = [SimpleNamespace(), SimpleNamespace()]
        dv4_rocm._has_kv_transfer = True
        dv4_rocm.prefix = "dv4.main"
        dv4_rocm.kv_cache = kv_t
        dv4_rocm.n_local_heads = 1
        dv4_rocm.head_dim = 4
        dv4_rocm.ln_events = [SimpleNamespace(), SimpleNamespace(), SimpleNamespace()]
        dv4_rocm.rotary_emb = None
        dv4_rocm.indexer_rotary_emb = None
        dv4_rocm.swa_cache_layer = SimpleNamespace(prefix="dv4.swa", kv_cache=kv_t)

        class _FakeComp:
            def __init__(self, prefix: str) -> None:
                self.state_cache = SimpleNamespace(prefix=prefix, kv_cache=kv_t)
                self.fused_wkv_wgate = SimpleNamespace(
                    weight=torch.zeros((4, 4), dtype=torch.float16)
                )

            def __call__(self, *args: Any, **kwargs: Any) -> None:
                del args, kwargs

        class _FakeIndexer:
            def __init__(self) -> None:
                self.k_cache = SimpleNamespace(prefix="dv4.idx", kv_cache=kv_t)
                self.compressor = _FakeComp("dv4.idx_comp")
                self.weights_proj = lambda h: (weights, None)

            def __call__(
                self, *args: Any, **kwargs: Any
            ) -> tuple[torch.Tensor, None, torch.Tensor]:
                del args, kwargs
                return qq, None, weights

            def indexer_op(self, *args: Any, **kwargs: Any) -> None:
                del args, kwargs

        dv4_rocm.compressor = _FakeComp("dv4.comp")
        dv4_rocm.indexer = _FakeIndexer()
        dv4_rocm._fused_wqa_wkv_gemm = lambda h: torch.zeros(
            (2, 4), dtype=torch.float16
        )
        dv4_rocm._split_qkv_and_norm = lambda x: (
            torch.zeros((2, 4), dtype=torch.float16),
            None,
            torch.zeros((2, 4), dtype=torch.float16),
        )
        dv4_rocm._wq_b_proj = lambda qr, qs: torch.zeros((2, 1, 4), dtype=torch.float16)
        dv4_rocm._fused_qnorm_rope_kv_insert = lambda q, kv, pos, md: q
        dv4_rocm.forward_mqa = lambda q, kv, pos, out: None
        dv4_rocm._prepare_and_attn(
            torch.zeros((2, 4), dtype=torch.float16),
            None,
            None,
            None,
            None,
            None,
            None,
            torch.tensor([0, 1], dtype=torch.int64),
            torch.zeros((2, 4), dtype=torch.float16),
        )
        assert spy_dv4_rocm.load_counts == {
            "dv4.swa": 1,
            "dv4.comp": 1,
            "dv4.idx": 1,
            "dv4.idx_comp": 1,
            "dv4.main": 1,
        }
        assert spy_dv4_rocm.save_counts == {
            "dv4.swa": 1,
            "dv4.main": 1,
            "dv4.comp": 1,
            "dv4.idx_comp": 1,
        }

        # `DeepseekV4CPUAttention` (`_prepare_and_attn` + `_sparse_indexer_and_attn`):
        spy_dv4_cpu = _NonIdempotentSpy(split_hook=True)
        monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", spy_dv4_cpu)
        dv4_cpu = object.__new__(dv4_cpu_mod.DeepseekV4CPUAttention)
        dv4_cpu._has_kv_transfer = True
        dv4_cpu.prefix = "dv4.main"
        dv4_cpu.kv_cache = kv_t
        dv4_cpu.n_local_heads = 1
        dv4_cpu.head_dim = 4
        dv4_cpu.rotary_emb = None
        dv4_cpu.indexer_rotary_emb = None
        dv4_cpu.swa_cache_layer = SimpleNamespace(prefix="dv4.swa", kv_cache=kv_t)
        dv4_cpu.compressor = _FakeComp("dv4.comp")
        dv4_cpu.indexer = _FakeIndexer()
        dv4_cpu._wq_b_proj = lambda qr, qs: torch.zeros((2, 1, 4), dtype=torch.float16)
        dv4_cpu._fused_qnorm_rope_kv_insert = lambda q, kv, pos, md: q
        dv4_cpu.forward_mqa = lambda q, kv, pos, out: None
        dv4_cpu._prepare_and_attn(
            torch.zeros((2, 4), dtype=torch.float16),
            torch.zeros((2, 4), dtype=torch.float16),
            torch.zeros((2, 4), dtype=torch.float16),
            None,
            torch.zeros((2, 4), dtype=torch.float16),
            torch.zeros((2, 4), dtype=torch.float16),
            weights,
            torch.tensor([0, 1], dtype=torch.int64),
            torch.zeros((2, 4), dtype=torch.float16),
        )
        assert spy_dv4_cpu.load_counts == {
            "dv4.swa": 1,
            "dv4.comp": 1,
            "dv4.idx": 1,
            "dv4.idx_comp": 1,
            "dv4.main": 1,
        }
        assert spy_dv4_cpu.save_counts == {
            "dv4.swa": 1,
            "dv4.main": 1,
            "dv4.comp": 1,
            "dv4.idx_comp": 1,
        }

        # `KimiK3DSAAttention._fused_attention` under both `split_hook=False` and
        # `split_hook=True`
        # preserving `@maybe_transfer_kv_layer` deduplication via
        # `_fallback_waited_kv_layers`:
        @maybe_transfer_kv_layer
        def _wrapped_unified_mla(
            q: torch.Tensor,
            kv_c_normed: torch.Tensor,
            k_pe: torch.Tensor,
            output: torch.Tensor,
            layer_name: str,
        ) -> None:
            del q, kv_c_normed, k_pe, output, layer_name

        monkeypatch.setattr(
            kimi_dsa_mod,
            "low_latency_linear",
            lambda h, w: torch.zeros((h.shape[0], w.out_dim), dtype=h.dtype),
        )
        monkeypatch.setattr(
            kimi_dsa_mod,
            "dsa_fused_prologue",
            lambda qc, kvc, *a, **kw: (qc, kvc),
        )
        monkeypatch.setattr(
            kimi_dsa_mod.torch.ops.vllm,
            "unified_mla_attention_with_output",
            _wrapped_unified_mla,
        )

        def _fake_kimi_score(
            hidden_s: Any, idx_q: Any, idx_w: Any, unused: Any
        ) -> None:
            del hidden_s, idx_q, idx_w, unused
            from vllm.model_executor.layers.attention.kv_transfer_utils import (
                maybe_save_kv_layer,
            )

            maybe_save_kv_layer("kimi.idx", kv_t)

        kimi_attn = object.__new__(kimi_dsa_mod.KimiK3DSAAttention)
        torch.nn.Module.__init__(kimi_attn)
        kimi_attn.q_lora_rank = 4
        kimi_attn.kv_lora_rank = 4
        kimi_attn.qk_rope_head_dim = 4
        kimi_attn.num_local_heads = 1
        kimi_attn.qk_head_dim = 8
        kimi_attn.v_head_dim = 4
        kimi_attn._packed = (SimpleNamespace(out_dim=17), SimpleNamespace(out_dim=12))
        kimi_attn.q_a_layernorm = SimpleNamespace(weight=torch.ones(4))
        kimi_attn.kv_a_layernorm = SimpleNamespace(weight=torch.ones(4))
        kimi_attn.dsa_indexer = SimpleNamespace(
            index_head_dim=4,
            index_num_heads=1,
            k_cache=SimpleNamespace(prefix="kimi.idx", kv_cache=kv_t),
            k_index_norm=SimpleNamespace(
                weight=torch.ones(4), bias=torch.zeros(4), eps=1e-6
            ),
            topk_indices_buffer=topk_buf,
            use_fp4_cache=False,
            score=_fake_kimi_score,
        )
        kimi_attn.mla_attn = SimpleNamespace(
            mla_attn=SimpleNamespace(
                layer_name="kimi.main",
                kv_cache=kv_t,
                impl=SimpleNamespace(record_logical_topk_ready=lambda: None),
            )
        )

        for split_flag in (False, True):
            spy_kimi = _NonIdempotentSpy(split_hook=split_flag)
            monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", spy_kimi)
            kimi_attn._fused_attention(torch.zeros((2, 4), dtype=torch.float16))
            assert spy_kimi.load_counts == {"kimi.main": 1, "kimi.idx": 1}
            assert spy_kimi.save_counts == {"kimi.main": 1, "kimi.idx": 1}

        # `DeepseekV32MLAAttention._fused_attention`, `FlashCompressedIndexer.forward`,
        # & `kimi_k3.amd.dsa._fp4_indexer`:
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
        ds32_rocm._run_indexer = lambda *a, **kw: None
        amd_map["ds32_rocm.main"] = SimpleNamespace(num_actual_tokens=2)
        ds32_rocm._use_sparse_mha = lambda md: True
        monkeypatch.setattr(
            ds32_rocm_mod, "should_skip_indexer_scoring", lambda md, cg: True
        )
        spy_ds32_rocm = _NonIdempotentSpy(split_hook=True)
        monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", spy_ds32_rocm)
        ds32_rocm._fused_attention(
            torch.tensor([0, 1], dtype=torch.int64),
            hidden,
            torch.zeros((2, 4), dtype=torch.float16),
            torch.zeros((2, 4), dtype=torch.float16),
            torch.zeros((2, 4), dtype=torch.float16),
            weights,
            torch.zeros((2, 4), dtype=torch.float16),
        )
        assert spy_ds32_rocm.load_counts == {"ds32_rocm.idx": 1, "ds32_rocm.main": 1}
        assert spy_ds32_rocm.save_counts == {"ds32_rocm.idx": 1, "ds32_rocm.main": 1}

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
        hy_idx.topk_indices_buffer = topk_buf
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
        monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", spy)
        hy_idx.forward(
            hidden,
            torch.zeros((2, 4), dtype=torch.float16),
            torch.tensor([0, 1], dtype=torch.int64),
        )
        assert spy.load_counts == {"hy.k_cache": 1, "hy.tail_cache": 1}
        assert spy.save_counts == {"hy.k_cache": 1, "hy.tail_cache": 1}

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


# ==============================================================================
# 8. CUDA UVA Roundtrip (`B_main=2, B_idx=2, B_swa=2`)
# ==============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_pr1_b2_main_idx_swa_uva() -> None:
    """PR-1 CUDA UVA 2-turn save -> H>0 H2D restore roundtrip (`B_main=2, B_idx=2,
    B_swa=2`).
    """
    num_layers = 4
    block_size = 64
    main_l = [f"layers.{lyr}.self_attn" for lyr in range(num_layers)]
    idx_l = [f"layers.{lyr}.self_attn.indexer.k_cache" for lyr in range(num_layers)]
    swa_l = [f"layers.{lyr}.self_attn.swa_cache" for lyr in range(num_layers)]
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
    swa_s = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    m_cfg = FullAttentionManager.config()
    sw_cfg = SlidingWindowManager.config(sliding_window=128)
    lcs = {
        **{m: KVCacheLayerConfig(m_cfg, main_s) for m in main_l},
        **{ix: KVCacheLayerConfig(m_cfg, idx_s) for ix in idx_l},
        **{sw: KVCacheLayerConfig(sw_cfg, swa_s) for sw in swa_l},
    }
    cfg = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_layerwise_reuse": True,
            "num_layerwise_rooms": 2,
            "enable_indexer_layerwise_reuse": True,
            "num_indexer_rooms": 2,
            "enable_swa_layerwise_reuse": True,
            "num_swa_rooms": 2,
            "num_ddr_blocks": 12,
        },
    )
    cfg.device_config = DeviceConfig("cuda")
    b = LayerwiseKVCacheConfigBuilder()
    kv_cfg = b.get_kv_cache_config_from_groups(cfg, b.get_kv_cache_groups(cfg, lcs), 12)
    caches = allocate_kv_cache(kv_cfg, torch.device("cuda"), KVCacheLayout.BLNHC)
    sched = PrefillOffloadConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    work = PrefillOffloadConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    work.register_kv_caches(caches)

    prompt = list(range(100, 260))
    ref_m = {lyr: _gen_layer_kv(lyr + 1, 160, 1, 4) for lyr in range(num_layers)}
    ref_x = {lyr: _gen_u8(lyr + 5, 160, 1, 8) for lyr in range(num_layers)}
    ref_s = {lyr: _gen_layer_kv(lyr + 9, 160, 1, 4) for lyr in range(num_layers)}

    r1 = _make_request("cuda_pr1_1", prompt[:128])
    sched.get_num_new_matched_tokens(r1, 0)
    sched.update_state_after_alloc(r1, _make_kv_blocks(([1, 2], [3, 4])), 0)
    m1 = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r1, ([1, 2], [3, 4]))],
            num_scheduled_tokens={"cuda_pr1_1": 128},
        )
    )
    work.bind_connector_metadata(m1)  # type: ignore[arg-type]
    work.start_load_kv(None, request_ids=["cuda_pr1_1"])  # type: ignore[arg-type]
    for lyr in range(num_layers):
        work.wait_for_layer_write(idx_l[lyr])
        _write_u8_into_cache(
            caches[idx_l[lyr]], [1, 2], block_size, ref_x[lyr].to("cuda"), 0, 128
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

        work.wait_for_layer_write(swa_l[lyr])
        _write_kv_into_cache(
            caches[swa_l[lyr]],
            [3, 4],
            block_size,
            ref_s[lyr][0].to("cuda"),
            ref_s[lyr][1].to("cuda"),
            0,
            128,
        )
        work.save_kv_layer_write(
            swa_l[lyr],
            caches[swa_l[lyr]],
            None,  # type: ignore[arg-type]
        )
        work.wait_for_layer_load(swa_l[lyr])
        work.save_kv_layer(
            swa_l[lyr],
            caches[swa_l[lyr]],
            None,  # type: ignore[arg-type]
        )

        work.wait_for_layer_write(main_l[lyr])
        _write_kv_into_cache(
            caches[main_l[lyr]],
            [1, 2],
            block_size,
            ref_m[lyr][0].to("cuda"),
            ref_m[lyr][1].to("cuda"),
            0,
            128,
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
    sched.request_finished_all_groups(r1, ([1, 2], [3, 4]))

    for t in caches.values():
        t.zero_()

    r2 = _make_request("cuda_pr1_2", prompt)
    assert sched.get_num_new_matched_tokens(r2, 0) == (128, False)
    sched.update_state_after_alloc(r2, _make_kv_blocks(([5, 6, 7], [8, 9, 10])), 128)
    m2 = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[
                _make_new_req_data(r2, ([5, 6, 7], [8, 9, 10]), num_computed_tokens=128)
            ],
            num_scheduled_tokens={"cuda_pr1_2": 32},
        )
    )
    work.bind_connector_metadata(m2)  # type: ignore[arg-type]
    work.start_load_kv(None, request_ids=["cuda_pr1_2"])  # type: ignore[arg-type]
    for lyr in range(num_layers):
        work.wait_for_layer_write(idx_l[lyr])
        work.save_kv_layer_write(
            idx_l[lyr],
            caches[idx_l[lyr]],
            None,  # type: ignore[arg-type]
        )
        work.wait_for_layer_load(idx_l[lyr])
        assert torch.equal(
            _read_u8_from_cache(caches[idx_l[lyr]], [5, 6], block_size, 128).cpu(),
            ref_x[lyr][:128],
        )
        work.save_kv_layer(
            idx_l[lyr],
            caches[idx_l[lyr]],
            None,  # type: ignore[arg-type]
        )

        work.wait_for_layer_write(swa_l[lyr])
        work.save_kv_layer_write(
            swa_l[lyr],
            caches[swa_l[lyr]],
            None,  # type: ignore[arg-type]
        )
        work.wait_for_layer_load(swa_l[lyr])
        assert torch.equal(
            _read_kv_from_cache(caches[swa_l[lyr]], [8, 9], block_size, 128, 4)[
                0
            ].cpu(),
            ref_s[lyr][0][:128],
        )
        work.save_kv_layer(
            swa_l[lyr],
            caches[swa_l[lyr]],
            None,  # type: ignore[arg-type]
        )

        work.wait_for_layer_write(main_l[lyr])
        work.save_kv_layer_write(
            main_l[lyr],
            caches[main_l[lyr]],
            None,  # type: ignore[arg-type]
        )
        work.wait_for_layer_load(main_l[lyr])
        assert torch.equal(
            _read_kv_from_cache(caches[main_l[lyr]], [5, 6], block_size, 128, 4)[
                0
            ].cpu(),
            ref_m[lyr][0][:128],
        )
        work.save_kv_layer(
            main_l[lyr],
            caches[main_l[lyr]],
            None,  # type: ignore[arg-type]
        )
    work.wait_for_save()
    sched.request_finished_all_groups(r2, ([5, 6, 7], [8, 9, 10]))
    work.shutdown()
