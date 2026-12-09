# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU/Mock unit & integration tests for PR-3 (`PrefillOffloadConnector` Hybrid
Confluence).
"""

from __future__ import annotations

import errno
import mmap
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import regex as re
import torch

from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import prefill_offload as offload_pkg
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload import (
    LayerwiseKVCacheConfigBuilder,
    OffloadGroupRole,
    PrefillOffloadConfig,
    PrefillOffloadConnector,
    PrefillOffloadMetadata,
    PrefillOffloadScheduler,
    PrefillOffloadWorker,
    RequestDDRExport,
    RoomSlotGate,
    RouteDecisionKind,
    RouteSelector,
    RouteThresholdRule,
    SparseBusKind,
    SparseGranularity,
    SparseTransferDiagnosticRecord,
    build_sparse_topology,
    inspect_offload_groups,
    parse_route_threshold_rules,
    prepare_group_sparse_context,
)
from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload import (
    base_scheduler as base_sched_mod,
)
from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload import (
    sparse_load as sparse_load_mod,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    SparseCacheRole,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request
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
    max_model_len: int = 32768,
    is_hybrid: bool = False,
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
            kv_connector="PrefillOffloadConnector",
            kv_role="kv_producer",
            engine_id="pr3_node_0",
            kv_connector_extra_config=extra_config or {},
        ),
    )
    if is_hybrid:
        cfg.scheduler_config.disable_hybrid_kv_cache_manager = False
    cfg.model_config = SimpleNamespace(  # type: ignore[assignment]
        supports_kv_cache_grouping=False,
        original_max_model_len=max_model_len,
        max_model_len=max_model_len,
        is_hybrid=is_hybrid,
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
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(num_tokens, dtype=torch.float32)[:, None, None]
    head = torch.arange(num_heads, dtype=torch.float32)[None, :, None]
    dim = torch.arange(head_dim, dtype=torch.float32)[None, None, :]
    k = torch.sin((layer_idx + 1) * 0.37 + pos * 0.13 + head * 0.51 + dim * 0.07)
    v = torch.cos((layer_idx + 1) * 0.29 + pos * 0.11 + head * 0.43 + dim * 0.05)
    return k.to(dtype=dtype, device=device), v.to(dtype=dtype, device=device)


def _gen_u8(
    layer_idx: int,
    num_tokens: int,
    num_heads: int,
    dim: int,
    *,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    t = torch.arange(num_tokens, dtype=torch.int64)[:, None, None]
    h = torch.arange(num_heads, dtype=torch.int64)[None, :, None]
    d = torch.arange(dim, dtype=torch.int64)[None, None, :]
    return ((layer_idx * 17 + t * 13 + h * 7 + d * 3) % 251 + 1).to(
        dtype=torch.uint8, device=device
    )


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
        blk = block_ids[tok // block_size]
        off = tok % block_size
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
    k_out = torch.empty(
        (num_tokens, num_heads, head_dim), dtype=cache.dtype, device=cache.device
    )
    v_out = torch.empty(
        (num_tokens, num_heads, head_dim), dtype=cache.dtype, device=cache.device
    )
    for tok in range(num_tokens):
        blk = block_ids[tok // block_size]
        off = tok % block_size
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


def _poison_blocks(
    cache: torch.Tensor, block_ids: list[int], poison_byte: int = 0x5A
) -> None:
    u8 = cache.view(torch.uint8)
    for blk in block_ids:
        u8[blk].fill_(poison_byte)


# ==============================================================================
# 1. Per-File Module Orthogonality Audit, Zero `vllm/v1/core` Diff & Exports
# ==============================================================================


def test_pr3_module_orthogonality_zero_core_intrusion_and_exports() -> None:
    """Audit strict per-file orthogonality across PR-3 modules, exports, and core
    isolation.
    """
    cls = KVConnectorFactory.get_connector_class_by_name("PrefillOffloadConnector")
    assert cls is PrefillOffloadConnector
    assert issubclass(cls, SupportsHMA)
    assert hasattr(PrefillOffloadConnector, "on_indexer_topk_ready")
    assert hasattr(MultiConnector, "get_kv_cache_config_builder_cls")
    assert hasattr(MultiConnector, "on_indexer_topk_ready")

    cfg_none = _make_vllm_config()
    assert PrefillOffloadConnector.get_kv_cache_config_builder_cls(cfg_none) is None
    for room_flag in (
        {"enable_layerwise_reuse": True, "num_layerwise_rooms": 2},
        {"enable_indexer_layerwise_reuse": True, "num_indexer_rooms": 2},
        {"enable_swa_layerwise_reuse": True, "num_swa_rooms": 2},
    ):
        cfg_rw = _make_vllm_config(extra_config=room_flag)
        builder_cls = PrefillOffloadConnector.get_kv_cache_config_builder_cls(cfg_rw)
        assert builder_cls is not None and builder_cls.endswith(
            "LayerwiseKVCacheConfigBuilder"
        )

    expected_exports = {
        "DDRLayerRegionDescriptor",
        "GroupDDRExport",
        "LayerLayoutSpec",
        "LayerPrefetchAction",
        "LayerSparseBinding",
        "LayerwiseKVCacheConfigBuilder",
        "OffloadGroupRole",
        "OffloadGroupSpec",
        "PrefillOffloadConfig",
        "PrefillOffloadConnector",
        "PrefillOffloadMetadata",
        "PrefillOffloadScheduler",
        "PrefillOffloadWorker",
        "PrefillOffloadWorkerMetadata",
        "RequestDDRExport",
        "RequestRouteDecision",
        "RoomKey",
        "RoomSlotGate",
        "RouteDecisionKind",
        "RouteSelector",
        "RouteThresholdRule",
        "SchedulerDDRBridge",
        "SlidingWindowSlotGate",
        "SparseBusKind",
        "SparseByteLayerMover",
        "SparseGranularity",
        "SparseTopology",
        "SparseTransferDiagnosticRecord",
        "StagedTopKHandle",
        "TopKMultiBufferPool",
        "WorkerDDRBridge",
        "build_sparse_state_mask",
        "build_sparse_topology",
        "color_rotated_layers",
        "inspect_offload_groups",
        "parse_route_threshold_rules",
        "prepare_group_sparse_context",
    }
    assert expected_exports <= set(offload_pkg.__all__)
    for sym_name in offload_pkg.__all__:
        assert hasattr(offload_pkg, sym_name), f"Missing export {sym_name!r} on package"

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
        core_diff = subprocess.check_output(
            ["git", "diff", "--name-only", "d39baa181..HEAD", "--", "vllm/v1/core"],
            cwd=repo_root,
            text=True,
        )
        assert core_diff.strip() == "", f"Unexpected diff in vllm/v1/core: {core_diff}"
    core_status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", "vllm/v1/core"],
        cwd=repo_root,
        text=True,
    )
    assert core_status.strip() == "", (
        f"Untracked/modified files in vllm/v1/core: {core_status}"
    )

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

    pkg_dir = (
        repo_root
        / "vllm"
        / "distributed"
        / "kv_transfer"
        / "kv_connector"
        / "v1"
        / "prefill_offload"
    )
    foundation_files = (
        "base_config.py",
        "base_gate.py",
        "base_scheduler.py",
        "base_worker.py",
        "mover.py",
        "ddr_pool.py",
        "metadata.py",
        "pd_ddr_bridge.py",
    )
    module1_files = ("layerwise_builder.py", "slot_gate.py", "layer_reuse.py")
    module2_files = (
        "sparse_topology.py",
        "sparse_mask.py",
        "sparse_mover.py",
        "sparse_load.py",
    )

    assert len(list(pkg_dir.glob("*.py"))) == 20
    for folded in ("scheduler.py", "worker.py", "topk_pool.py"):
        assert not (pkg_dir / folded).exists(), (
            f"Consolidated file {folded} should not exist"
        )
    for exported in (
        "PrefillOffloadScheduler",
        "PrefillOffloadWorker",
        "TopKMultiBufferPool",
        "StagedTopKHandle",
    ):
        assert hasattr(offload_pkg, exported) and exported in offload_pkg.__all__

    for fname in foundation_files:
        src = (pkg_dir / fname).read_text(encoding="utf-8")
        for tok in ("enable_layerwise_reuse", "enable_sparse_load", "route_selector"):
            assert tok not in src, f"Foundation file {fname} leaks token {tok!r}"

    for fname in module1_files:
        src = (pkg_dir / fname).read_text(encoding="utf-8")
        # Use word-boundary matching for `sparse_*` so upstream `hisparse_config` check
        # is not flagged.
        m = re.search(r"\b(?:sparse_\w*|topk_pool|route_selector)\b", src)
        assert m is None, f"Module 1 file {fname} leaks token {m.group(0)!r}"

    for fname in module2_files:
        src = (pkg_dir / fname).read_text(encoding="utf-8")
        for tok in (
            "layerwise_builder",
            "RoomSlotGate",
            "enable_layerwise_reuse",
            "enable_indexer_layerwise_reuse",
            "enable_swa_layerwise_reuse",
            "route_selector",
        ):
            assert tok not in src, f"Module 2 file {fname} leaks token {tok!r}"

    # Cross-branch Layer 0 parity check when standalone PR branches are present locally:
    def _has_ref(ref: str) -> bool:
        return (
            subprocess.run(
                ["git", "rev-parse", "--verify", f"{ref}^{{commit}}"],
                cwd=repo_root,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            == 0
        )

    if _has_ref("feat/prefill-offload-layer-reuse"):
        layer0_paths = [
            f"vllm/distributed/kv_transfer/kv_connector/v1/prefill_offload/{f}"
            for f in foundation_files
        ]
        layer0_head_diff = subprocess.check_output(
            [
                "git",
                "diff",
                "--name-only",
                "feat/prefill-offload-layer-reuse",
                "HEAD",
                "--",
                *layer0_paths,
            ],
            cwd=repo_root,
            text=True,
        )
        assert layer0_head_diff.strip() == "", (
            f"Layer 0 drift between PR-1 & PR-3 HEAD: {layer0_head_diff}"
        )
        if _has_ref("feat/prefill-offload-sparse-load"):
            layer0_diff = subprocess.check_output(
                [
                    "git",
                    "diff",
                    "--name-only",
                    "feat/prefill-offload-layer-reuse",
                    "feat/prefill-offload-sparse-load",
                    "--",
                    *layer0_paths,
                ],
                cwd=repo_root,
                text=True,
            )
            assert layer0_diff.strip() == "", (
                f"Layer 0 drift between PR-1 & PR-2: {layer0_diff}"
            )

    from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload import (
        sparse_mover,
    )

    assert "SparseTransferDiagnosticRecord" in sparse_mover.__all__
    assert "SparseTransferDiagnosticRecord" in offload_pkg.__all__
    assert SparseTransferDiagnosticRecord is sparse_mover.SparseTransferDiagnosticRecord

    if has_base_commit and _has_ref("feat/prefill-offload-sparse-load"):
        iface_diff = subprocess.check_output(
            [
                "git",
                "diff",
                "--name-only",
                "d39baa181",
                "feat/prefill-offload-sparse-load",
                "--",
                "vllm/platforms/interface.py",
            ],
            cwd=repo_root,
            text=True,
        )
        assert iface_diff.strip() == "", (
            f"Unexpected platform interface diff in PR-2: {iface_diff}"
        )


# ==============================================================================
# 2. `RouteSelector`, `parse_route_threshold_rules`, & `ReqStepMeta.route_kind`
# ==============================================================================


def test_route_selector_thresholds_rules_validation_and_req_meta() -> None:
    """Verify RouteSelector scalar gates, first-match-wins rules, and scheduler metadata
    tags.
    """
    # Config bounds & PR-3 auto-invariants:
    for bad_key, bad_val in (
        ("sparse_min_total_tokens", -1),
        ("sparse_min_total_tokens", True),
        ("sparse_min_hit_ratio", -0.01),
        ("sparse_min_hit_ratio", 1.01),
        ("sparse_min_hit_ratio", False),
    ):
        with pytest.raises(ValueError):
            PrefillOffloadConfig.from_vllm_config(
                _make_vllm_config(extra_config={bad_key: bad_val})
            )

    hybrid_cfg = PrefillOffloadConfig.from_vllm_config(
        _make_vllm_config(
            extra_config={
                "enable_layerwise_reuse": True,
                "enable_sparse_load": True,
                "sparse_min_history_tokens": 256,
                "sparse_min_total_tokens": 512,
                "sparse_min_hit_ratio": 0.5,
            }
        )
    )
    assert hybrid_cfg.reload_chunk_history is True
    assert hybrid_cfg.strict_admission_backpressure is True
    assert hybrid_cfg.sparse_min_total_tokens == 512
    assert hybrid_cfg.sparse_min_hit_ratio == pytest.approx(0.5)

    # Rule parsing & malformed rejection:
    parsed_rules = parse_route_threshold_rules(
        [
            {"min_total_tokens": 4096, "route": "sparse"},
            {"max_hit_ratio": 0.4, "route": "full"},
            {"min_history_tokens": 256, "min_hit_ratio": 0.4, "route": "sparse_auto"},
            {"route": "full_early"},
        ]
    )
    assert [r.route for r in parsed_rules] == [
        RouteDecisionKind.SPARSE_AUTO,
        RouteDecisionKind.FULL_EARLY,
        RouteDecisionKind.SPARSE_AUTO,
        RouteDecisionKind.FULL_EARLY,
    ]
    assert parse_route_threshold_rules([{"min_history_tokens": 64}])[0].route == (
        RouteDecisionKind.SPARSE_AUTO
    )
    for bad_rules in (
        "not_a_list",
        [123],
        [{"unknown_key": 1, "route": "sparse"}],
        [{"route": "bogus"}],
        [{"min_total_tokens": -1, "route": "sparse"}],
        [{"min_total_tokens": True, "route": "sparse"}],
        [{"min_total_tokens": 100, "max_total_tokens": 50, "route": "sparse"}],
        [{"min_hit_ratio": 1.2, "route": "sparse"}],
        [{"min_hit_ratio": 0.8, "max_hit_ratio": 0.4, "route": "sparse"}],
    ):
        with pytest.raises(ValueError):
            parse_route_threshold_rules(bad_rules)

    # Direct `RouteThresholdRule` `__post_init__` validation:
    for bad_rule_kwargs in (
        {"route": RouteDecisionKind.NONE},
        {"route": RouteDecisionKind.SWA_TAIL_EARLY},
        {"min_total_tokens": -1},
        {"min_total_tokens": 100, "max_total_tokens": 50},
        {"min_history_tokens": -1},
        {"min_hit_ratio": -0.1},
        {"max_hit_ratio": 1.1},
        {"min_hit_ratio": 0.8, "max_hit_ratio": 0.4},
    ):
        with pytest.raises(ValueError):
            RouteThresholdRule(**bad_rule_kwargs)

    # Scalar threshold routing:
    sel_scalar = RouteSelector(hybrid_cfg)
    assert sel_scalar.select_request_route(0, 128).kind == RouteDecisionKind.NONE
    assert (
        sel_scalar.select_request_route(
            512, 64, group_role=OffloadGroupRole.SLIDING_WINDOW
        ).kind
        == RouteDecisionKind.SWA_TAIL_EARLY
    )
    assert (
        sel_scalar.select_request_route(
            512, 64, group_role=OffloadGroupRole.INDEXER
        ).kind
        == RouteDecisionKind.FULL_EARLY
    )
    # Fails min_history (128 < 256):
    d_hist = sel_scalar.select_request_route(128, 512)
    assert (
        d_hist.kind == RouteDecisionKind.FULL_EARLY and d_hist.force_full_load is True
    )
    # Fails min_total (256 + 128 = 384 < 512):
    d_tot = sel_scalar.select_request_route(256, 128)
    assert d_tot.kind == RouteDecisionKind.FULL_EARLY and d_tot.force_full_load is True
    # Fails min_hit_ratio (256 / 768 = 0.333 < 0.5):
    d_rat = sel_scalar.select_request_route(256, 512)
    assert d_rat.kind == RouteDecisionKind.FULL_EARLY and d_rat.force_full_load is True
    # Passes all 3 (512 / 768 = 0.667 >= 0.5):
    d_sp = sel_scalar.select_request_route(512, 256)
    assert d_sp.kind == RouteDecisionKind.SPARSE_AUTO and d_sp.force_full_load is False

    # Ordered `sparse_route_rules` first-match-wins:
    cfg_rules = PrefillOffloadConfig.from_vllm_config(
        _make_vllm_config(
            extra_config={
                "enable_sparse_load": True,
                "sparse_min_history_tokens": 256,
                "sparse_route_rules": [
                    {"min_total_tokens": 4096, "route": "sparse"},
                    {"max_hit_ratio": 0.8, "route": "full"},
                    {"min_history_tokens": 256, "route": "sparse"},
                ],
            }
        )
    )
    sel_rules = RouteSelector(cfg_rules)
    # Matches Rule 0 despite low hit ratio (1024/5000 = 0.2048 < 0.8) -> first match
    # wins:
    assert (
        sel_rules.select_request_route(1024, 3976).kind == RouteDecisionKind.SPARSE_AUTO
    )
    # Skips Rule 0 (`total=1024 < 4096`), matches Rule 1 (`hit_ratio=0.5 <= 0.8`) ->
    # FULL_EARLY:
    assert sel_rules.select_request_route(512, 512).kind == RouteDecisionKind.FULL_EARLY
    # Skips Rule 0 & 1 (`hit_ratio=0.9 > 0.8`), matches Rule 2 -> SPARSE_AUTO:
    assert (
        sel_rules.select_request_route(900, 100).kind == RouteDecisionKind.SPARSE_AUTO
    )

    # End-to-end scheduler ReqStepMeta.route_kind tagging:
    block_size = 64
    layers_m = ["layers.0.self_attn", "layers.1.self_attn"]
    layers_x = [
        "layers.0.self_attn.indexer.k_cache",
        "layers.1.self_attn.indexer.k_cache",
    ]
    spec_m = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    spec_x = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=8,
        head_size_v=0,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    m_cfg = FullAttentionManager.config()
    cfg_s = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_layerwise_reuse": True,
            "num_layerwise_rooms": 2,
            "enable_sparse_load": True,
            "sparse_min_history_tokens": 256,
            "sparse_min_total_tokens": 256,
            "sparse_min_hit_ratio": 0.5,
            "num_ddr_blocks": 32,
        },
    )
    b = LayerwiseKVCacheConfigBuilder()
    kv_cfg = b.get_kv_cache_config_from_groups(
        cfg_s,
        b.get_kv_cache_groups(
            cfg_s,
            {
                **{m: KVCacheLayerConfig(m_cfg, spec_m) for m in layers_m},
                **{x: KVCacheLayerConfig(m_cfg, spec_x) for x in layers_x},
            },
        ),
        32,
    )
    caches = allocate_kv_cache(kv_cfg, torch.device("cpu"), KVCacheLayout.BLNHC)
    sched = PrefillOffloadConnector(cfg_s, KVConnectorRole.SCHEDULER, kv_cfg)
    work = PrefillOffloadConnector(cfg_s, KVConnectorRole.WORKER, kv_cfg)
    work.register_kv_caches(caches)

    # Seed DDR with req_seed (320 tokens = 5 blocks):
    p_seed = list(range(1000, 1320))
    r_seed = _make_request("seed", p_seed)
    sched.get_num_new_matched_tokens(r_seed, 0)
    sched.update_state_after_alloc(r_seed, _make_kv_blocks(([1, 2, 3, 4, 5],)), 0)
    m_seed = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r_seed, ([1, 2, 3, 4, 5],))],
            num_scheduled_tokens={"seed": 320},
        )
    )
    assert isinstance(m_seed, PrefillOffloadMetadata)
    seed_metas = {r.req_id: r for r in m_seed.reqs}
    assert seed_metas["seed"].route_kind == RouteDecisionKind.NONE.value
    sched.request_finished_all_groups(r_seed, ([1, 2, 3, 4, 5],))

    # Next step: r_sparse (320 hit + 64 query -> hit_ratio=320/384 >= 0.5 ->
    # SPARSE_AUTO),
    # r_full (128 hit + 256 query -> hit_ratio=128/384 < 0.5 & h<256 -> FULL_EARLY),
    # r_cold (0 hit -> NONE):
    r_sp = _make_request("r_sp", p_seed + list(range(2000, 2064)))
    r_fu = _make_request("r_fu", p_seed[:128] + list(range(3000, 3256)))
    r_co = _make_request("r_co", list(range(4000, 4128)))
    assert sched.get_num_new_matched_tokens(r_sp, 0) == (320, False)
    assert sched.get_num_new_matched_tokens(r_fu, 0) == (128, False)
    assert sched.get_num_new_matched_tokens(r_co, 0) == (0, False)
    sched.update_state_after_alloc(r_sp, _make_kv_blocks(([6, 7, 8, 9, 10, 11],)), 320)
    sched.update_state_after_alloc(
        r_fu, _make_kv_blocks(([12, 13, 14, 15, 16, 17],)), 128
    )
    sched.update_state_after_alloc(r_co, _make_kv_blocks(([18, 19],)), 0)
    m_mix = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[
                _make_new_req_data(
                    r_sp, ([6, 7, 8, 9, 10, 11],), num_computed_tokens=320
                ),
                _make_new_req_data(
                    r_fu, ([12, 13, 14, 15, 16, 17],), num_computed_tokens=128
                ),
                _make_new_req_data(r_co, ([18, 19],), num_computed_tokens=0),
            ],
            num_scheduled_tokens={"r_sp": 64, "r_fu": 256, "r_co": 128},
        )
    )
    assert isinstance(m_mix, PrefillOffloadMetadata)
    mix_metas = {r.req_id: r for r in m_mix.reqs}
    assert mix_metas["r_sp"].route_kind == RouteDecisionKind.SPARSE_AUTO.value
    assert mix_metas["r_fu"].route_kind == RouteDecisionKind.FULL_EARLY.value
    assert mix_metas["r_co"].route_kind == RouteDecisionKind.NONE.value
    work.shutdown()


# ==============================================================================
# 3. Mixed-Batch Early + Late Bus Confluence Inside `B`-Room `RoomSlotGate`
# ==============================================================================


def test_hybrid_mixed_batch_early_and_late_bus_in_b_rooms() -> None:
    """Verify early-bus FULL_EARLY + late-bus SPARSE_AUTO + cold NONE share B=2 rooms
    safely.
    """
    num_layers = 6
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

    cfg = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_layerwise_reuse": True,
            "num_layerwise_rooms": 2,
            "enable_indexer_layerwise_reuse": True,
            "num_indexer_rooms": 2,
            "enable_swa_layerwise_reuse": True,
            "num_swa_rooms": 2,
            "enable_sparse_load": True,
            "sparse_min_history_tokens": 256,
            "sparse_min_total_tokens": 256,
            "sparse_min_hit_ratio": 0.5,
            "num_ddr_blocks": 48,
            "enable_transfer_diagnostics": True,
        },
        hf_text_config=SimpleNamespace(num_hidden_layers=num_layers),
        is_hybrid=True,
    )
    b = LayerwiseKVCacheConfigBuilder()
    kv_cfg = b.get_kv_cache_config_from_groups(
        cfg,
        b.get_kv_cache_groups(
            cfg,
            {
                **{m: KVCacheLayerConfig(m_cfg, main_s) for m in main_l},
                **{x: KVCacheLayerConfig(m_cfg, idx_s) for x in idx_l},
                **{s: KVCacheLayerConfig(sw_cfg, swa_s) for s in swa_l},
            },
        ),
        32,
    )
    caches = allocate_kv_cache(kv_cfg, torch.device("cpu"), KVCacheLayout.BLNHC)
    # 2 physical rooms each for main, idx, swa:
    assert len({caches[m].data_ptr() for m in main_l}) == 2
    assert len({caches[x].data_ptr() for x in idx_l}) == 2
    assert len({caches[s].data_ptr() for s in swa_l}) == 2

    sched = PrefillOffloadConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    work = PrefillOffloadConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    work.register_kv_caches(caches)
    assert isinstance(work.worker_handler.slot_gate, RoomSlotGate)

    # Seed DDR with:
    # - r_seed_short: 128 tokens (2 blocks < sparse_min_history_tokens=256)
    # - r_seed_long: 320 tokens (5 blocks >= 256)
    p_short = list(range(100, 228))
    p_long = list(range(1000, 1320))
    ref_short_m = {lyr: _gen_layer_kv(lyr + 1, 192, 1, 4) for lyr in range(num_layers)}
    ref_short_x = {lyr: _gen_u8(lyr + 11, 192, 1, 8) for lyr in range(num_layers)}
    ref_short_s = {lyr: _gen_layer_kv(lyr + 21, 192, 1, 4) for lyr in range(num_layers)}
    ref_long_m = {lyr: _gen_layer_kv(lyr + 31, 384, 1, 4) for lyr in range(num_layers)}
    ref_long_x = {lyr: _gen_u8(lyr + 41, 384, 1, 8) for lyr in range(num_layers)}
    ref_long_s = {lyr: _gen_layer_kv(lyr + 51, 384, 1, 4) for lyr in range(num_layers)}
    ref_cold_m = {lyr: _gen_layer_kv(lyr + 61, 128, 1, 4) for lyr in range(num_layers)}
    ref_cold_x = {lyr: _gen_u8(lyr + 71, 128, 1, 8) for lyr in range(num_layers)}
    ref_cold_s = {lyr: _gen_layer_kv(lyr + 81, 128, 1, 4) for lyr in range(num_layers)}

    r_seed_s = _make_request("seed_s", p_short)
    r_seed_l = _make_request("seed_l", p_long)
    sched.get_num_new_matched_tokens(r_seed_s, 0)
    sched.update_state_after_alloc(r_seed_s, _make_kv_blocks(([1, 2], [21, 22])), 0)
    sched.get_num_new_matched_tokens(r_seed_l, 0)
    sched.update_state_after_alloc(
        r_seed_l, _make_kv_blocks(([3, 4, 5, 6, 7], [23, 24, 25, 26, 27])), 0
    )
    m1 = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[
                _make_new_req_data(r_seed_s, ([1, 2], [21, 22])),
                _make_new_req_data(r_seed_l, ([3, 4, 5, 6, 7], [23, 24, 25, 26, 27])),
            ],
            num_scheduled_tokens={"seed_s": 128, "seed_l": 320},
        )
    )
    work.bind_connector_metadata(m1)  # type: ignore[arg-type]
    work.start_load_kv(None, request_ids=["seed_s", "seed_l"])  # type: ignore[arg-type]
    for lyr in range(num_layers):
        work.wait_for_layer_write(idx_l[lyr])
        _write_u8_into_cache(
            caches[idx_l[lyr]], [1, 2], block_size, ref_short_x[lyr], 0, 128
        )
        _write_u8_into_cache(
            caches[idx_l[lyr]], [3, 4, 5, 6, 7], block_size, ref_long_x[lyr], 0, 320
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
            [21, 22],
            block_size,
            ref_short_s[lyr][0],
            ref_short_s[lyr][1],
            0,
            128,
        )
        _write_kv_into_cache(
            caches[swa_l[lyr]],
            [23, 24, 25, 26, 27],
            block_size,
            ref_long_s[lyr][0],
            ref_long_s[lyr][1],
            0,
            320,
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
            ref_short_m[lyr][0],
            ref_short_m[lyr][1],
            0,
            128,
        )
        _write_kv_into_cache(
            caches[main_l[lyr]],
            [3, 4, 5, 6, 7],
            block_size,
            ref_long_m[lyr][0],
            ref_long_m[lyr][1],
            0,
            320,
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
    sched.request_finished_all_groups(r_seed_s, ([1, 2], [21, 22]))
    sched.request_finished_all_groups(r_seed_l, ([3, 4, 5, 6, 7], [23, 24, 25, 26, 27]))

    # Step 2 Mixed Batch:
    # - mix_full: 128 hit + 64 query -> FULL_EARLY
    # - mix_sparse: 320 hit + 64 query -> SPARSE_AUTO
    # - mix_cold: 0 hit + 128 query -> NONE
    r_full = _make_request("mix_full", p_short + list(range(5000, 5064)))
    r_spar = _make_request("mix_sparse", p_long + list(range(6000, 6064)))
    r_cold = _make_request("mix_cold", list(range(7000, 7128)))
    assert sched.get_num_new_matched_tokens(r_full, 0) == (128, False)
    assert sched.get_num_new_matched_tokens(r_spar, 0) == (320, False)
    assert sched.get_num_new_matched_tokens(r_cold, 0) == (0, False)

    blk_full = ([1, 2, 3], [20, 21, 22])
    blk_spar = ([4, 5, 6, 7, 8, 9], [0, 0, 0, 23, 24, 25])
    blk_cold = ([10, 11], [26, 27])
    sched.update_state_after_alloc(r_full, _make_kv_blocks(blk_full), 128)
    sched.update_state_after_alloc(r_spar, _make_kv_blocks(blk_spar), 320)
    sched.update_state_after_alloc(r_cold, _make_kv_blocks(blk_cold), 0)

    # Clear HBM and fill mix_sparse history blocks [4,5,6,7,8] with sentinel poison on
    # main rooms:
    for t in caches.values():
        t.zero_()
    for m in main_l[:2]:
        _poison_blocks(caches[m], [4, 5, 6, 7, 8], poison_byte=0x5A)

    m2 = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[
                _make_new_req_data(r_full, blk_full, num_computed_tokens=128),
                _make_new_req_data(r_spar, blk_spar, num_computed_tokens=320),
                _make_new_req_data(r_cold, blk_cold, num_computed_tokens=0),
            ],
            num_scheduled_tokens={"mix_full": 64, "mix_sparse": 64, "mix_cold": 128},
        )
    )
    assert isinstance(m2, PrefillOffloadMetadata)
    m2_metas = {r.req_id: r for r in m2.reqs}
    assert m2_metas["mix_full"].route_kind == RouteDecisionKind.FULL_EARLY.value
    assert m2_metas["mix_sparse"].route_kind == RouteDecisionKind.SPARSE_AUTO.value
    assert m2_metas["mix_cold"].route_kind == RouteDecisionKind.NONE.value

    work.worker_handler.mover.diagnostics.clear()
    work.bind_connector_metadata(m2)  # type: ignore[arg-type]
    work.start_load_kv(
        None,
        request_ids=["mix_full", "mix_sparse", "mix_cold"],  # type: ignore[arg-type]
    )

    selected_blocks = [0, 2, 4]
    topk_per_tok = (
        torch.tensor([0, 63, 128, 191, 256, 319], dtype=torch.int32)
        .unsqueeze(0)
        .expand(64, -1)
        .contiguous()
    )
    # Batch query Top-K spans `[full(64), sparse(64), cold(128)]`:
    topk_batch = torch.full((256, 6), -1, dtype=torch.int32)
    topk_batch[64:128].copy_(topk_per_tok)

    for lyr in range(num_layers):
        # 1. Indexer runs & restores 100% full history for both hit requests:
        work.wait_for_layer_write(idx_l[lyr])
        _write_u8_into_cache(
            caches[idx_l[lyr]], [1, 2, 3], block_size, ref_short_x[lyr], 128, 192
        )
        _write_u8_into_cache(
            caches[idx_l[lyr]],
            [4, 5, 6, 7, 8, 9],
            block_size,
            ref_long_x[lyr],
            320,
            384,
        )
        _write_u8_into_cache(
            caches[idx_l[lyr]], [10, 11], block_size, ref_cold_x[lyr], 0, 128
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

        # 2. SWA runs with full-early window tail [H-128 .. H):
        work.wait_for_layer_write(swa_l[lyr])
        _write_kv_into_cache(
            caches[swa_l[lyr]],
            [20, 21, 22],
            block_size,
            ref_short_s[lyr][0],
            ref_short_s[lyr][1],
            128,
            192,
        )
        _write_kv_into_cache(
            caches[swa_l[lyr]],
            [0, 0, 0, 23, 24, 25],
            block_size,
            ref_long_s[lyr][0],
            ref_long_s[lyr][1],
            320,
            384,
        )
        _write_kv_into_cache(
            caches[swa_l[lyr]],
            [26, 27],
            block_size,
            ref_cold_s[lyr][0],
            ref_cold_s[lyr][1],
            0,
            128,
        )
        work.save_kv_layer_write(
            swa_l[lyr],
            caches[swa_l[lyr]],
            None,  # type: ignore[arg-type]
        )
        work.wait_for_layer_load(swa_l[lyr])
        got_sw_k, _ = _read_kv_from_cache(
            caches[swa_l[lyr]], [20, 21], block_size, 128, 4
        )
        assert torch.equal(got_sw_k, ref_short_s[lyr][0][:128])
        # mix_sparse live SWA blocks [23, 24] hold [192..320):
        assert torch.equal(
            caches[swa_l[lyr]][23, :, :, :4].permute(1, 0, 2),
            ref_long_s[lyr][0][192:256],
        )
        assert torch.equal(
            caches[swa_l[lyr]][24, :, :, :4].permute(1, 0, 2),
            ref_long_s[lyr][0][256:320],
        )
        work.save_kv_layer(
            swa_l[lyr],
            caches[swa_l[lyr]],
            None,  # type: ignore[arg-type]
        )

        # 3. Main Hook ①: check early bus copied FULL_EARLY blocks ONLY & did NOT touch
        # SPARSE_AUTO blocks:
        work.wait_for_layer_write(main_l[lyr])
        # Poison mix_sparse history blocks in the newly claimed room before Hook ②:
        _poison_blocks(caches[main_l[lyr]], [4, 5, 6, 7, 8], poison_byte=0x5A)
        _write_kv_into_cache(
            caches[main_l[lyr]],
            [1, 2, 3],
            block_size,
            ref_short_m[lyr][0],
            ref_short_m[lyr][1],
            128,
            192,
        )
        _write_kv_into_cache(
            caches[main_l[lyr]],
            [4, 5, 6, 7, 8, 9],
            block_size,
            ref_long_m[lyr][0],
            ref_long_m[lyr][1],
            320,
            384,
        )
        _write_kv_into_cache(
            caches[main_l[lyr]],
            [10, 11],
            block_size,
            ref_cold_m[lyr][0],
            ref_cold_m[lyr][1],
            0,
            128,
        )

        # FULL_EARLY history [0..128) is ALREADY loaded onto blocks [1, 2] before Hook
        # ②!
        got_full_k, got_full_v = _read_kv_from_cache(
            caches[main_l[lyr]], [1, 2, 3], block_size, 192, 4
        )
        assert torch.equal(got_full_k, ref_short_m[lyr][0])
        assert torch.equal(got_full_v, ref_short_m[lyr][1])
        # SPARSE_AUTO blocks [4,5,6,7,8] are still poisoned before Hook ②!
        for blk in (4, 5, 6, 7, 8):
            assert torch.all(caches[main_l[lyr]].view(torch.uint8)[blk] == 0x5A)
        work.save_kv_layer_write(
            main_l[lyr],
            caches[main_l[lyr]],
            None,  # type: ignore[arg-type]
        )

        # 4. Fire Hook ②: sparse H2D scatters ONLY selected cells for mix_sparse:
        work.on_indexer_topk_ready(
            idx_l[lyr],
            topk_batch,
            None,  # type: ignore[arg-type]
        )
        work.wait_for_layer_load(main_l[lyr])

        # Verify selected tokens copied accurately while unselected blocks [5, 7] retain
        # poison:
        for sb in selected_blocks:
            gblk = blk_spar[0][sb]
            s_tok = sb * block_size
            e_tok = s_tok + block_size
            # Tokens {0, 63}, {128, 191}, {256, 319} match ref_long_m:
            assert torch.equal(
                caches[main_l[lyr]][gblk, :, 0, :4], ref_long_m[lyr][0][s_tok]
            )
            assert torch.equal(
                caches[main_l[lyr]][gblk, :, 63, :4], ref_long_m[lyr][0][e_tok - 1]
            )
        for unsel_blk in (blk_spar[0][1], blk_spar[0][3]):
            assert torch.all(caches[main_l[lyr]].view(torch.uint8)[unsel_blk] == 0x5A)
        # Verify mix_full blocks [1,2,3] & mix_cold blocks [10,11] were NEVER clobbered:
        got_full_k2, _ = _read_kv_from_cache(
            caches[main_l[lyr]], [1, 2, 3], block_size, 192, 4
        )
        got_cold_k, _ = _read_kv_from_cache(
            caches[main_l[lyr]], [10, 11], block_size, 128, 4
        )
        assert torch.equal(got_full_k2, ref_short_m[lyr][0])
        assert torch.equal(got_cold_k, ref_cold_m[lyr][0])

        work.save_kv_layer(
            main_l[lyr],
            caches[main_l[lyr]],
            None,  # type: ignore[arg-type]
        )

    work.wait_for_save()

    # Check both early-bus (`is_masked=False`) and Hook ② sparse (`is_masked=True` /
    # `is_sparse=True`) records:
    main_h2d_diags = [
        d
        for d in work.worker_handler.mover.diagnostics
        if d.direction == "h2d" and d.layer_name in main_l
    ]
    assert any(not d.is_masked for d in main_h2d_diags)
    assert any(d.is_masked and d.is_sparse for d in main_h2d_diags)
    assert any(
        "d2h_done:" in ev or "attn_done:" in ev
        for ev in work.worker_handler.mover.h2d_stream.waited_events
    )
    work.shutdown()


# ==============================================================================
# 4. `Delta >= B` Deferred Sparse Loads (`MiniMax-M4` Delta=2, `GLM-5.2` Delta=3)
# ==============================================================================


@pytest.mark.parametrize("arch_kind", ["minimax_m4_delta2", "glm52_delta3"])
def test_delta_ge_b_deferred_sparse_loads_minimax_m4_and_glm(arch_kind: str) -> None:
    """Verify `_deferred_sparse_loads` protects active B-room occupants when
    Delta >= B.
    """
    block_size = 64
    num_layers = 6 if arch_kind == "minimax_m4_delta2" else 4
    main_l = [f"layers.{lyr}.self_attn" for lyr in range(num_layers)]
    idx_l = (
        [f"layers.{lyr}.self_attn.indexer.k_cache" for lyr in range(num_layers)]
        if arch_kind == "minimax_m4_delta2"
        else ["layers.0.self_attn.indexer.k_cache"]
    )
    num_heads = 2 if arch_kind == "minimax_m4_delta2" else 1
    hf_cfg = (
        SimpleNamespace(
            model_type="minimax_m2",
            num_hidden_layers=num_layers,
            index_lookahead_layers=2,
            index_block_size=64,
            index_topk_blocks=2,
            index_init_blocks=1,
            index_local_blocks=1,
        )
        if arch_kind == "minimax_m4_delta2"
        else SimpleNamespace(
            model_type="glm_moe_dsa",
            num_hidden_layers=num_layers,
            use_index_cache=True,
            index_topk=64,
            index_topk_freq=4,
            index_skip_topk_offset=0,
        )
    )

    main_s = AttentionSpec(
        block_size=block_size, num_kv_heads=num_heads, head_size=4, dtype=torch.float16
    )
    idx_s = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=8,
        head_size_v=0,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    m_cfg = FullAttentionManager.config()
    cfg = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_layerwise_reuse": True,
            "num_layerwise_rooms": 2,
            "enable_sparse_load": True,
            "sparse_min_history_tokens": 256,
            "sparse_min_total_tokens": 256,
            "sparse_min_hit_ratio": 0.5,
            "num_ddr_blocks": 32,
        },
        hf_text_config=hf_cfg,
    )
    b = LayerwiseKVCacheConfigBuilder()
    kv_cfg = b.get_kv_cache_config_from_groups(
        cfg,
        b.get_kv_cache_groups(
            cfg,
            {
                **{m: KVCacheLayerConfig(m_cfg, main_s) for m in main_l},
                **{x: KVCacheLayerConfig(m_cfg, idx_s) for x in idx_l},
            },
        ),
        24,
    )
    caches = allocate_kv_cache(kv_cfg, torch.device("cpu"), KVCacheLayout.BLNHC)
    # 2 main rooms: Room 0 holds {0, 2, 4}, Room 1 holds {1, 3, 5}.
    assert len({caches[m].data_ptr() for m in main_l}) == 2
    assert caches[main_l[0]].data_ptr() == caches[main_l[2]].data_ptr()
    assert caches[main_l[1]].data_ptr() == caches[main_l[3]].data_ptr()

    sched = PrefillOffloadConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    work = PrefillOffloadConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    work.register_kv_caches(caches)
    wh = work.worker_handler
    assert wh is not None

    prompt = list(range(100, 420))  # 320 tokens = 5 blocks
    ref_m = {
        lyr: _gen_layer_kv(lyr + 1, 384, num_heads, 4) for lyr in range(num_layers)
    }
    ref_x = {ix: _gen_u8(i + 20, 384, 1, 8) for i, ix in enumerate(idx_l)}

    r1 = _make_request("turn1", prompt)
    sched.get_num_new_matched_tokens(r1, 0)
    sched.update_state_after_alloc(r1, _make_kv_blocks(([1, 2, 3, 4, 5],)), 0)
    m1 = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r1, ([1, 2, 3, 4, 5],))],
            num_scheduled_tokens={"turn1": 320},
        )
    )
    work.bind_connector_metadata(m1)  # type: ignore[arg-type]
    work.start_load_kv(None, request_ids=["turn1"])  # type: ignore[arg-type]
    for lyr in range(num_layers):
        for ix in idx_l:
            if f"layers.{lyr}." in ix:
                work.wait_for_layer_write(ix)
                _write_u8_into_cache(
                    caches[ix], [1, 2, 3, 4, 5], block_size, ref_x[ix], 0, 320
                )
                work.save_kv_layer_write(ix, caches[ix], None)  # type: ignore[arg-type]
                work.wait_for_layer_load(ix)
                work.save_kv_layer(ix, caches[ix], None)  # type: ignore[arg-type]
        work.wait_for_layer_write(main_l[lyr])
        _write_kv_into_cache(
            caches[main_l[lyr]],
            [1, 2, 3, 4, 5],
            block_size,
            ref_m[lyr][0],
            ref_m[lyr][1],
            0,
            320,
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
    sched.request_finished_all_groups(r1, ([1, 2, 3, 4, 5],))

    for t in caches.values():
        t.zero_()

    r2 = _make_request("turn2", prompt + list(range(500, 564)))
    assert sched.get_num_new_matched_tokens(r2, 0) == (320, False)
    sched.update_state_after_alloc(r2, _make_kv_blocks(([6, 7, 8, 9, 10, 11],)), 320)
    m2 = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[
                _make_new_req_data(r2, ([6, 7, 8, 9, 10, 11],), num_computed_tokens=320)
            ],
            num_scheduled_tokens={"turn2": 64},
        )
    )
    work.bind_connector_metadata(m2)  # type: ignore[arg-type]
    work.start_load_kv(None, request_ids=["turn2"])  # type: ignore[arg-type]

    # For MiniMax-M4: topk indices of block IDs `[1, 2]` (plus init=0, local=4 -> blocks
    # 0, 1, 2, 4).
    # For GLM-5.2: topk token indices `[0, 130]` -> blocks {0, 2}.
    topk_t = (
        torch.tensor([[2, 2]] * 64, dtype=torch.int32)
        if arch_kind == "minimax_m4_delta2"
        else torch.tensor([[0, 130]] * 64, dtype=torch.int32)
    )

    if arch_kind == "minimax_m4_delta2":
        # Unit 0: idx_0 runs and emits Top-K for main_2 BEFORE main_0 finishes
        # `save_kv_layer`!
        work.wait_for_layer_write(idx_l[0])
        work.save_kv_layer_write(
            idx_l[0],
            caches[idx_l[0]],
            None,  # type: ignore[arg-type]
        )
        work.wait_for_layer_load(idx_l[0])
        work.save_kv_layer(idx_l[0], caches[idx_l[0]], None)  # type: ignore[arg-type]

        # Wait on main_0 and inspect its loaded HBM before Top-K arrives for layer 2:
        work.wait_for_layer_write(main_l[0])
        work.save_kv_layer_write(
            main_l[0],
            caches[main_l[0]],
            None,  # type: ignore[arg-type]
        )
        work.wait_for_layer_load(main_l[0])
        main0_snap = caches[main_l[0]].clone()

        # Fire idx_0 Top-K while Room 0 is STILL active with main_0 -> main_2 MUST be
        # deferred!
        work.on_indexer_topk_ready(idx_l[0], topk_t, None)  # type: ignore[arg-type]
        assert main_l[2] in wh._deferred_sparse_loads
        assert main_l[2] not in wh._prefetched_layers
        assert torch.equal(caches[main_l[0]], main0_snap)

        # Completing main_0 releases Room 0 -> automatically drains deferred sparse H2D
        # for main_2!
        work.save_kv_layer(main_l[0], caches[main_l[0]], None)  # type: ignore[arg-type]
        assert main_l[2] not in wh._deferred_sparse_loads
        assert main_l[2] in wh._prefetched_layers

        # Drain remaining layers 1..5 cleanly:
        for lyr in range(1, num_layers):
            work.wait_for_layer_write(idx_l[lyr])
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
            if lyr < num_layers - 2:
                work.on_indexer_topk_ready(
                    idx_l[lyr],
                    topk_t,
                    None,  # type: ignore[arg-type]
                )
            work.wait_for_layer_write(main_l[lyr])
            work.save_kv_layer_write(
                main_l[lyr],
                caches[main_l[lyr]],
                None,  # type: ignore[arg-type]
            )
            work.wait_for_layer_load(main_l[lyr])
            # Verify sparse block 2 was restored onto main_2..5:
            if lyr >= 2:
                assert torch.equal(
                    caches[main_l[lyr]][8, :, :, :4].permute(1, 0, 2),
                    ref_m[lyr][0][128:192],
                )
            work.save_kv_layer(
                main_l[lyr],
                caches[main_l[lyr]],
                None,  # type: ignore[arg-type]
            )
    else:
        # GLM-5.2 (`Delta = 3`, `B = 2`): idx_0 produces Top-K for main_0 (late), main_1
        # (Room 1),
        # main_2 (Room 0, deferred!), AND main_3 (Room 1, deferred!):
        work.wait_for_layer_write(idx_l[0])
        work.save_kv_layer_write(
            idx_l[0],
            caches[idx_l[0]],
            None,  # type: ignore[arg-type]
        )
        work.wait_for_layer_load(idx_l[0])
        work.save_kv_layer(idx_l[0], caches[idx_l[0]], None)  # type: ignore[arg-type]

        work.wait_for_layer_write(main_l[0])
        work.save_kv_layer_write(
            main_l[0],
            caches[main_l[0]],
            None,  # type: ignore[arg-type]
        )

        work.on_indexer_topk_ready(idx_l[0], topk_t, None)  # type: ignore[arg-type]
        # main_0 and main_1 can launch immediately (head occupants of Room 0 & Room 1):
        assert main_l[0] in wh._prefetched_layers
        assert main_l[1] in wh._prefetched_layers
        # main_2 (Room 0) and main_3 (Room 1) MUST be queued in
        # `_deferred_sparse_loads`:
        assert main_l[2] in wh._deferred_sparse_loads
        assert main_l[3] in wh._deferred_sparse_loads
        assert main_l[2] not in wh._prefetched_layers
        assert main_l[3] not in wh._prefetched_layers

        work.wait_for_layer_load(main_l[0])
        work.save_kv_layer(main_l[0], caches[main_l[0]], None)  # type: ignore[arg-type]
        # Finishing main_0 advances Room 0 -> drains main_2 ONLY (main_3 still waits on
        # Room 1!):
        assert main_l[2] not in wh._deferred_sparse_loads
        assert main_l[2] in wh._prefetched_layers
        assert main_l[3] in wh._deferred_sparse_loads

        work.wait_for_layer_write(main_l[1])
        work.save_kv_layer_write(
            main_l[1],
            caches[main_l[1]],
            None,  # type: ignore[arg-type]
        )
        work.wait_for_layer_load(main_l[1])
        work.save_kv_layer(main_l[1], caches[main_l[1]], None)  # type: ignore[arg-type]
        # Finishing main_1 advances Room 1 -> drains main_3!
        assert main_l[3] not in wh._deferred_sparse_loads
        assert main_l[3] in wh._prefetched_layers

        for lyr in (2, 3):
            work.wait_for_layer_write(main_l[lyr])
            work.save_kv_layer_write(
                main_l[lyr],
                caches[main_l[lyr]],
                None,  # type: ignore[arg-type]
            )
            work.wait_for_layer_load(main_l[lyr])
            assert torch.equal(caches[main_l[lyr]][8, :, 2, :4], ref_m[lyr][0][130])
            work.save_kv_layer(
                main_l[lyr],
                caches[main_l[lyr]],
                None,  # type: ignore[arg-type]
            )

    work.wait_for_save()
    work.shutdown()


# ==============================================================================
# 5. Anti-Priority-Inversion (`B_idx` & `B_swa` `_pending_post_topk_actions`)
# ==============================================================================


def test_anti_priority_inversion_b_idx_and_b_swa_deferral() -> None:
    """Verify `idx_u`/`swa_u` background prefetch defers behind urgent `SPARSE_LATE`
    `main_u` H2D.
    """
    num_layers = 6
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

    cfg = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_layerwise_reuse": True,
            "num_layerwise_rooms": 2,
            "enable_indexer_layerwise_reuse": True,
            "num_indexer_rooms": 2,
            "enable_swa_layerwise_reuse": True,
            "num_swa_rooms": 2,
            "enable_sparse_load": True,
            "sparse_min_history_tokens": 256,
            "sparse_min_total_tokens": 256,
            "sparse_min_hit_ratio": 0.5,
            "fg_copy_num_blocks": 28,
            "bg_copy_num_blocks": 6,
            "num_ddr_blocks": 32,
            "enable_transfer_diagnostics": True,
        },
        hf_text_config=SimpleNamespace(num_hidden_layers=num_layers),
        is_hybrid=True,
    )
    b = LayerwiseKVCacheConfigBuilder()
    kv_cfg = b.get_kv_cache_config_from_groups(
        cfg,
        b.get_kv_cache_groups(
            cfg,
            {
                **{m: KVCacheLayerConfig(m_cfg, main_s) for m in main_l},
                **{x: KVCacheLayerConfig(m_cfg, idx_s) for x in idx_l},
                **{s: KVCacheLayerConfig(sw_cfg, swa_s) for s in swa_l},
            },
        ),
        24,
    )
    caches = allocate_kv_cache(kv_cfg, torch.device("cpu"), KVCacheLayout.BLNHC)
    sched = PrefillOffloadConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    work = PrefillOffloadConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    work.register_kv_caches(caches)
    wh = work.worker_handler
    assert wh is not None

    prompt = list(range(200, 520))  # 320 tokens = 5 blocks
    r1 = _make_request("prio_1", prompt)
    sched.get_num_new_matched_tokens(r1, 0)
    sched.update_state_after_alloc(
        r1, _make_kv_blocks(([1, 2, 3, 4, 5], [11, 12, 13, 14, 15])), 0
    )
    m1 = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r1, ([1, 2, 3, 4, 5], [11, 12, 13, 14, 15]))],
            num_scheduled_tokens={"prio_1": 320},
        )
    )
    work.bind_connector_metadata(m1)  # type: ignore[arg-type]
    work.start_load_kv(None, request_ids=["prio_1"])  # type: ignore[arg-type]
    ref_x = {lyr: _gen_u8(lyr + 1, 320, 1, 8) for lyr in range(num_layers)}
    ref_m = {lyr: _gen_layer_kv(lyr + 2, 320, 1, 4) for lyr in range(num_layers)}
    ref_s = {lyr: _gen_layer_kv(lyr + 3, 320, 1, 4) for lyr in range(num_layers)}
    for lyr in range(num_layers):
        work.wait_for_layer_write(idx_l[lyr])
        _write_u8_into_cache(
            caches[idx_l[lyr]], [1, 2, 3, 4, 5], block_size, ref_x[lyr], 0, 320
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
            [11, 12, 13, 14, 15],
            block_size,
            ref_s[lyr][0],
            ref_s[lyr][1],
            0,
            320,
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
            [1, 2, 3, 4, 5],
            block_size,
            ref_m[lyr][0],
            ref_m[lyr][1],
            0,
            320,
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
    sched.request_finished_all_groups(r1, ([1, 2, 3, 4, 5], [11, 12, 13, 14, 15]))

    r2 = _make_request("prio_2", prompt + list(range(900, 964)))
    assert sched.get_num_new_matched_tokens(r2, 0) == (320, False)
    sched.update_state_after_alloc(
        r2, _make_kv_blocks(([1, 2, 3, 4, 5, 6], [0, 0, 0, 14, 15, 16])), 320
    )
    m2 = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[
                _make_new_req_data(
                    r2,
                    ([1, 2, 3, 4, 5, 6], [0, 0, 0, 14, 15, 16]),
                    num_computed_tokens=320,
                )
            ],
            num_scheduled_tokens={"prio_2": 64},
        )
    )
    wh.mover.diagnostics.clear()
    work.bind_connector_metadata(m2)  # type: ignore[arg-type]
    work.start_load_kv(None, request_ids=["prio_2"])  # type: ignore[arg-type]

    # Finish idx_0 & swa_0 in unit 0 BEFORE Top-K arrives for main_0:
    work.wait_for_layer_write(idx_l[0])
    work.save_kv_layer_write(idx_l[0], caches[idx_l[0]], None)  # type: ignore[arg-type]
    work.wait_for_layer_load(idx_l[0])
    work.save_kv_layer(idx_l[0], caches[idx_l[0]], None)  # type: ignore[arg-type]

    work.wait_for_layer_write(swa_l[0])
    work.save_kv_layer_write(swa_l[0], caches[swa_l[0]], None)  # type: ignore[arg-type]
    work.wait_for_layer_load(swa_l[0])
    work.save_kv_layer(swa_l[0], caches[swa_l[0]], None)  # type: ignore[arg-type]

    # CRITICAL ASSERTION: idx_2 and swa_2 background H2Ds MUST be deferred (not
    # submitted ahead of main_0):
    assert idx_l[2] not in wh._prefetched_layers
    assert swa_l[2] not in wh._prefetched_layers
    assert len(wh._pending_post_topk_actions) > 0
    assert not any(
        d.direction == "h2d" and d.layer_name in (idx_l[2], swa_l[2])
        for d in wh.mover.diagnostics
    )

    # Now fire Hook ② on idx_0 -> urgent foreground SPARSE_LATE for main_0 MUST launch
    # FIRST,
    # followed immediately by deferred background prefetches for idx_2 and swa_2!
    topk_0 = torch.tensor([[0, 128]] * 64, dtype=torch.int32)
    work.on_indexer_topk_ready(idx_l[0], topk_0, None)  # type: ignore[arg-type]

    assert main_l[0] in wh._prefetched_layers
    assert idx_l[2] in wh._prefetched_layers
    assert swa_l[2] in wh._prefetched_layers
    assert not wh._pending_post_topk_actions

    h2d_records = [d for d in wh.mover.diagnostics if d.direction == "h2d"]
    pos_main0 = next(
        i
        for i, d in enumerate(h2d_records)
        if d.layer_name == main_l[0] and d.is_masked
    )
    pos_idx2 = next(i for i, d in enumerate(h2d_records) if d.layer_name == idx_l[2])
    pos_swa2 = next(i for i, d in enumerate(h2d_records) if d.layer_name == swa_l[2])
    assert pos_main0 < pos_idx2 and pos_main0 < pos_swa2
    assert h2d_records[pos_main0].max_ctas == 28  # fg_copy_num_blocks
    assert h2d_records[pos_idx2].max_ctas == 6  # bg_copy_num_blocks
    assert h2d_records[pos_swa2].max_ctas == 6  # bg_copy_num_blocks

    work.wait_for_layer_load(main_l[0])
    work.save_kv_layer(main_l[0], caches[main_l[0]], None)  # type: ignore[arg-type]
    for lyr in range(1, num_layers):
        work.wait_for_layer_write(idx_l[lyr])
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
        work.save_kv_layer_write(
            main_l[lyr],
            caches[main_l[lyr]],
            None,  # type: ignore[arg-type]
        )
        work.on_indexer_topk_ready(idx_l[lyr], topk_0, None)  # type: ignore[arg-type]
        work.wait_for_layer_load(main_l[lyr])
        work.save_kv_layer(
            main_l[lyr],
            caches[main_l[lyr]],
            None,  # type: ignore[arg-type]
        )
    work.wait_for_save()
    work.shutdown()


def test_anti_priority_inversion_fallback_without_topk() -> None:
    """Verify dense fallback on `main_0` preserves deferral during `swa_0` and flushes
    after `main_0`.
    """
    num_layers = 6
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

    cfg = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_layerwise_reuse": True,
            "num_layerwise_rooms": 2,
            "enable_indexer_layerwise_reuse": True,
            "num_indexer_rooms": 2,
            "enable_swa_layerwise_reuse": True,
            "num_swa_rooms": 2,
            "enable_sparse_load": True,
            "sparse_min_history_tokens": 256,
            "sparse_min_total_tokens": 256,
            "sparse_min_hit_ratio": 0.5,
            "fg_copy_num_blocks": 28,
            "bg_copy_num_blocks": 6,
            "num_ddr_blocks": 32,
            "enable_transfer_diagnostics": True,
        },
        hf_text_config=SimpleNamespace(num_hidden_layers=num_layers),
        is_hybrid=True,
    )
    b = LayerwiseKVCacheConfigBuilder()
    kv_cfg = b.get_kv_cache_config_from_groups(
        cfg,
        b.get_kv_cache_groups(
            cfg,
            {
                **{m: KVCacheLayerConfig(m_cfg, main_s) for m in main_l},
                **{x: KVCacheLayerConfig(m_cfg, idx_s) for x in idx_l},
                **{s: KVCacheLayerConfig(sw_cfg, swa_s) for s in swa_l},
            },
        ),
        24,
    )
    caches = allocate_kv_cache(kv_cfg, torch.device("cpu"), KVCacheLayout.BLNHC)
    sched = PrefillOffloadConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    work = PrefillOffloadConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    work.register_kv_caches(caches)
    wh = work.worker_handler
    assert wh is not None

    prompt = list(range(200, 520))
    r1 = _make_request("fb_1", prompt)
    sched.get_num_new_matched_tokens(r1, 0)
    sched.update_state_after_alloc(
        r1, _make_kv_blocks(([1, 2, 3, 4, 5], [11, 12, 13, 14, 15])), 0
    )
    m1 = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r1, ([1, 2, 3, 4, 5], [11, 12, 13, 14, 15]))],
            num_scheduled_tokens={"fb_1": 320},
        )
    )
    work.bind_connector_metadata(m1)  # type: ignore[arg-type]
    work.start_load_kv(None, request_ids=["fb_1"])  # type: ignore[arg-type]
    for lyr in range(num_layers):
        for lx in (idx_l[lyr], swa_l[lyr], main_l[lyr]):
            work.wait_for_layer_write(lx)
            work.save_kv_layer_write(lx, caches[lx], None)  # type: ignore[arg-type]
            work.wait_for_layer_load(lx)
            work.save_kv_layer(lx, caches[lx], None)  # type: ignore[arg-type]
    work.wait_for_save()
    sched.request_finished_all_groups(r1, ([1, 2, 3, 4, 5], [11, 12, 13, 14, 15]))

    r2 = _make_request("fb_2", prompt + list(range(900, 964)))
    assert sched.get_num_new_matched_tokens(r2, 0) == (320, False)
    sched.update_state_after_alloc(
        r2, _make_kv_blocks(([1, 2, 3, 4, 5, 6], [0, 0, 0, 14, 15, 16])), 320
    )
    m2 = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[
                _make_new_req_data(
                    r2,
                    ([1, 2, 3, 4, 5, 6], [0, 0, 0, 14, 15, 16]),
                    num_computed_tokens=320,
                )
            ],
            num_scheduled_tokens={"fb_2": 64},
        )
    )
    wh.mover.diagnostics.clear()
    work.bind_connector_metadata(m2)  # type: ignore[arg-type]
    work.start_load_kv(None, request_ids=["fb_2"])  # type: ignore[arg-type]

    # Run idx_0 & swa_0 in unit 0 WITHOUT firing `on_indexer_topk_ready`:
    for lx in (idx_l[0], swa_l[0]):
        work.wait_for_layer_write(lx)
        work.save_kv_layer_write(lx, caches[lx], None)  # type: ignore[arg-type]
        work.wait_for_layer_load(lx)
        work.save_kv_layer(lx, caches[lx], None)  # type: ignore[arg-type]

    # Deferral MUST still hold across `swa_0`!
    assert idx_l[2] not in wh._prefetched_layers
    assert swa_l[2] not in wh._prefetched_layers
    assert len(wh._pending_post_topk_actions) > 0

    # Trigger dense fallback on `main_0` via `wait_for_layer_load` WITHOUT calling
    # `on_indexer_topk_ready`:
    work.wait_for_layer_write(main_l[0])
    work.save_kv_layer_write(
        main_l[0],
        caches[main_l[0]],
        None,  # type: ignore[arg-type]
    )
    work.wait_for_layer_load(main_l[0])

    assert main_l[0] in wh._prefetched_layers
    assert idx_l[2] in wh._prefetched_layers
    assert swa_l[2] in wh._prefetched_layers
    assert not wh._pending_post_topk_actions

    h2d_records = [d for d in wh.mover.diagnostics if d.direction == "h2d"]
    pos_main0 = next(
        i
        for i, d in enumerate(h2d_records)
        if d.layer_name == main_l[0] and not d.is_masked
    )
    pos_idx2 = next(i for i, d in enumerate(h2d_records) if d.layer_name == idx_l[2])
    pos_swa2 = next(i for i, d in enumerate(h2d_records) if d.layer_name == swa_l[2])
    assert pos_main0 < pos_idx2 and pos_main0 < pos_swa2
    assert h2d_records[pos_main0].max_ctas == 28
    assert h2d_records[pos_idx2].max_ctas == 6
    assert h2d_records[pos_swa2].max_ctas == 6

    work.save_kv_layer(main_l[0], caches[main_l[0]], None)  # type: ignore[arg-type]
    work.wait_for_save()
    work.shutdown()


# ==============================================================================
# 6. Full-Stack Hybrid + `enable_pd_ddr_bridge=True` E2E
# ==============================================================================


def test_full_stack_hybrid_with_pd_ddr_bridge_e2e() -> None:
    """Verify 2-room sparse GPU execution still exports 100% dense
    `[0..H+Q)` P-DDR KV.
    """
    num_layers = 6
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

    cfg = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_layerwise_reuse": True,
            "num_layerwise_rooms": 2,
            "enable_indexer_layerwise_reuse": True,
            "num_indexer_rooms": 2,
            "enable_swa_layerwise_reuse": True,
            "num_swa_rooms": 2,
            "enable_sparse_load": True,
            "sparse_min_history_tokens": 256,
            "sparse_min_total_tokens": 256,
            "sparse_min_hit_ratio": 0.5,
            "enable_pd_ddr_bridge": True,
            "num_ddr_blocks": 48,
        },
        hf_text_config=SimpleNamespace(num_hidden_layers=num_layers),
        is_hybrid=True,
    )
    b = LayerwiseKVCacheConfigBuilder()
    kv_cfg = b.get_kv_cache_config_from_groups(
        cfg,
        b.get_kv_cache_groups(
            cfg,
            {
                **{m: KVCacheLayerConfig(m_cfg, main_s) for m in main_l},
                **{x: KVCacheLayerConfig(m_cfg, idx_s) for x in idx_l},
                **{s: KVCacheLayerConfig(sw_cfg, swa_s) for s in swa_l},
            },
        ),
        24,
    )
    caches = allocate_kv_cache(kv_cfg, torch.device("cpu"), KVCacheLayout.BLNHC)
    sched = PrefillOffloadConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    work = PrefillOffloadConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    work.register_kv_caches(caches)

    prompt = list(range(300, 684))  # 384 tokens = 6 blocks (Turn 1: 320, Turn 2: +64)
    ref_m = {lyr: _gen_layer_kv(lyr + 1, 384, 1, 4) for lyr in range(num_layers)}
    ref_x = {lyr: _gen_u8(lyr + 10, 384, 1, 8) for lyr in range(num_layers)}
    ref_s = {lyr: _gen_layer_kv(lyr + 20, 384, 1, 4) for lyr in range(num_layers)}

    # Turn 1: cold prefill [0..320)
    r1 = _make_request("pd_t1", prompt[:320])
    sched.get_num_new_matched_tokens(r1, 0)
    sched.update_state_after_alloc(
        r1, _make_kv_blocks(([1, 2, 3, 4, 5], [11, 12, 13, 14, 15])), 0
    )
    m1 = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r1, ([1, 2, 3, 4, 5], [11, 12, 13, 14, 15]))],
            num_scheduled_tokens={"pd_t1": 320},
        )
    )
    work.bind_connector_metadata(m1)  # type: ignore[arg-type]
    work.start_load_kv(None, request_ids=["pd_t1"])  # type: ignore[arg-type]
    for lyr in range(num_layers):
        work.wait_for_layer_write(idx_l[lyr])
        _write_u8_into_cache(
            caches[idx_l[lyr]], [1, 2, 3, 4, 5], block_size, ref_x[lyr], 0, 320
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
            [11, 12, 13, 14, 15],
            block_size,
            ref_s[lyr][0],
            ref_s[lyr][1],
            0,
            320,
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
            [1, 2, 3, 4, 5],
            block_size,
            ref_m[lyr][0],
            ref_m[lyr][1],
            0,
            320,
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
    sched.request_finished_all_groups(r1, ([1, 2, 3, 4, 5], [11, 12, 13, 14, 15]))
    sched.complete_pd_transfer("pd_t1")
    sched.update_connector_output(KVConnectorOutput(finished_sending={"pd_t1"}))

    for t in caches.values():
        t.zero_()

    # Turn 2: SPARSE_AUTO prefix hit [0..320) + 64 new query tokens [320..384):
    r2 = _make_request("pd_t2", prompt)
    assert sched.get_num_new_matched_tokens(r2, 0) == (320, False)
    sched.update_state_after_alloc(
        r2, _make_kv_blocks(([1, 2, 3, 4, 5, 6], [0, 0, 0, 14, 15, 16])), 320
    )
    m2 = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[
                _make_new_req_data(
                    r2,
                    ([1, 2, 3, 4, 5, 6], [0, 0, 0, 14, 15, 16]),
                    num_computed_tokens=320,
                )
            ],
            num_scheduled_tokens={"pd_t2": 64},
        )
    )
    assert isinstance(m2, PrefillOffloadMetadata)
    m2_pd_metas = {r.req_id: r for r in m2.reqs}
    assert m2_pd_metas["pd_t2"].route_kind == RouteDecisionKind.SPARSE_AUTO.value

    work.bind_connector_metadata(m2)  # type: ignore[arg-type]
    work.start_load_kv(None, request_ids=["pd_t2"])  # type: ignore[arg-type]
    topk_t = torch.tensor([[0, 128, 256]] * 64, dtype=torch.int32)
    for lyr in range(num_layers):
        work.wait_for_layer_write(idx_l[lyr])
        _write_u8_into_cache(
            caches[idx_l[lyr]], [1, 2, 3, 4, 5, 6], block_size, ref_x[lyr], 320, 384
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
            [0, 0, 0, 14, 15, 16],
            block_size,
            ref_s[lyr][0],
            ref_s[lyr][1],
            320,
            384,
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
        _poison_blocks(caches[main_l[lyr]], [1, 2, 3, 4, 5], poison_byte=0x5A)
        _write_kv_into_cache(
            caches[main_l[lyr]],
            [1, 2, 3, 4, 5, 6],
            block_size,
            ref_m[lyr][0],
            ref_m[lyr][1],
            320,
            384,
        )
        work.save_kv_layer_write(
            main_l[lyr],
            caches[main_l[lyr]],
            None,  # type: ignore[arg-type]
        )
        work.on_indexer_topk_ready(idx_l[lyr], topk_t, None)  # type: ignore[arg-type]
        work.wait_for_layer_load(main_l[lyr])
        # Unselected GPU history blocks [2, 4] stayed untouched (poisoned) during sparse
        # GPU forward:
        assert torch.all(caches[main_l[lyr]].view(torch.uint8)[2] == 0x5A)
        assert torch.all(caches[main_l[lyr]].view(torch.uint8)[4] == 0x5A)
        work.save_kv_layer(
            main_l[lyr],
            caches[main_l[lyr]],
            None,  # type: ignore[arg-type]
        )
    work.wait_for_save()

    delay_kv, kv_params = sched.request_finished_all_groups(
        r2, ([1, 2, 3, 4, 5, 6], [0, 0, 0, 14, 15, 16])
    )
    assert delay_kv is False and kv_params is not None
    export = sched.get_held_pd_export("pd_t2")
    assert export is not None
    w_bridge = work.worker_handler.pd_bridge
    assert w_bridge is not None

    # Verify 100% dense [0 .. 384) KV reconstructed directly from Host P-DDR across ALL
    # layers!
    for lyr in range(num_layers):
        raw_main = w_bridge.read_request_layer_states(
            main_l[lyr], export
        )  # [H=1, 384, C_bytes]
        expected_main = (
            torch.cat((ref_m[lyr][0], ref_m[lyr][1]), dim=-1)
            .permute(1, 0, 2)
            .contiguous()
        )
        assert raw_main.shape[1] == 384
        assert torch.equal(raw_main, expected_main.view(torch.uint8))

        raw_idx = w_bridge.read_request_layer_states(
            idx_l[lyr], export
        )  # [H=1, 384, 8]
        assert torch.equal(raw_idx, ref_x[lyr].permute(1, 0, 2))

        raw_swa = w_bridge.read_request_layer_states(swa_l[lyr], export)
        # Live SWA window exported blocks hold tail [256..384):
        exp_swa_tail = (
            torch.cat((ref_s[lyr][0][256:384], ref_s[lyr][1][256:384]), dim=-1)
            .permute(1, 0, 2)
            .contiguous()
        )
        assert torch.equal(raw_swa, exp_swa_tail.view(torch.uint8))

    assert kv_params is not None and "prefill_offload_ddr_export" in kv_params
    assert not ({"engine_id", "req_id", "groups"} & set(kv_params.keys()))
    assert RequestDDRExport.from_kv_transfer_params(kv_params).req_id == "pd_t2"

    work.mark_pd_send_completed("pd_t2")
    w_meta = work.build_connector_worker_meta()
    assert w_meta is not None
    sched.update_connector_output(KVConnectorOutput(kv_connector_worker_meta=w_meta))
    assert sched.get_held_pd_export("pd_t2") is None
    work.shutdown()


# ==============================================================================
# 6B. Stage B Regression Suite (`Step5`, `Kimi-K3`, `DS-V4`, `TP`/`mmap`,
# `MultiConnector`)
# ==============================================================================


class _RecordingStageBSpy(KVConnectorBase_V1):
    """Minimal V1 connector spy recording hook call order for Stage B model checks."""

    def __init__(self, *, supports_split_kv_write_hook: bool = True) -> None:
        self.supports_split_kv_write_hook = supports_split_kv_write_hook
        self.events: list[tuple[str, str]] = []

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        del forward_context, kwargs

    def wait_for_save(self) -> None:
        pass

    def get_num_new_matched_tokens(
        self, request: Any, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        del request, num_computed_tokens
        return 0, False

    def update_state_after_alloc(
        self, request: Any, blocks: Any, num_external_tokens: int
    ) -> None:
        del request, blocks, num_external_tokens

    def build_connector_meta(self, scheduler_output: Any) -> Any:
        del scheduler_output
        return PrefillOffloadMetadata()

    def has_connector_metadata(self) -> bool:
        return True

    def wait_for_layer_write(
        self, layer_name: str, *, fallback_to_load: bool = False
    ) -> None:
        self.events.append(("wait_write", f"{layer_name}:fb={fallback_to_load}"))

    def save_kv_layer_write(
        self, layer_name: str, kv_layer: torch.Tensor, attn_metadata: Any
    ) -> None:
        del kv_layer, attn_metadata
        self.events.append(("save_write", layer_name))

    def wait_for_layer_load(self, layer_name: str) -> None:
        self.events.append(("wait_load", layer_name))

    def wait_for_layer_load_after_write(self, layer_name: str) -> None:
        self.events.append(("wait_load_after_write", layer_name))

    def on_indexer_topk_ready(
        self,
        indexer_layer_name: str,
        topk_indices: torch.Tensor,
        attn_metadata: Any = None,
        **kwargs: Any,
    ) -> None:
        del topk_indices, attn_metadata, kwargs
        self.events.append(("topk", indexer_layer_name))

    def save_kv_layer(
        self, layer_name: str, kv_layer: torch.Tensor, attn_metadata: Any
    ) -> None:
        del kv_layer, attn_metadata
        self.events.append(("save", layer_name))


def _with_spy_kv_group(spy: Any):
    from vllm.distributed.kv_transfer import kv_transfer_state

    class _Ctx:
        def __enter__(self) -> Any:
            self._prev = kv_transfer_state._KV_CONNECTOR_AGENT
            kv_transfer_state._KV_CONNECTOR_AGENT = spy
            return spy

        def __exit__(self, *exc: Any) -> None:
            kv_transfer_state._KV_CONNECTOR_AGENT = self._prev

    return _Ctx()


def test_step5_cuda_rocm_compatibility_topology_and_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Step5 compatibility checks, layout classification, sparse topology, and
    CUDA/ROCm hooks.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload.ddr_pool import (
        classify_layer_role,
    )

    _infer_default_sparse_min_history_tokens = (
        sparse_load_mod._infer_default_sparse_min_history_tokens
    )
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.step5.amd import csa_attention as rocm_csa_mod
    from vllm.models.step5.amd.checks import verify_kv_transfer_compatibility
    from vllm.models.step5.common.csa_tail_ring import Step5CSATailRing
    from vllm.models.step5.common.sparse_summary_cache import (
        Step5SparseSummaryCacheLayer,
    )
    from vllm.models.step5.nvidia.model import (
        _verify_step5_dsa_kv_transfer_compatibility,
        step5_dsa_attention_with_output,
    )
    from vllm.models.step5.nvidia.sparse_attention import Step5DSAAttentionImpl

    # 1. CUDA + ROCm KV transfer compatibility (direct & under MultiConnector):
    for cfg_ok in (
        _make_vllm_config(),
        _make_vllm_config(extra_config={}),
    ):
        _verify_step5_dsa_kv_transfer_compatibility(cfg_ok)
        verify_kv_transfer_compatibility(cfg_ok)

    cfg_mc = _make_vllm_config()
    cfg_mc.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_producer",
        engine_id="s5_mc",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "PrefillOffloadConnector", "kv_role": "kv_producer"},
                {"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_producer"},
            ]
        },
    )
    _verify_step5_dsa_kv_transfer_compatibility(cfg_mc)
    verify_kv_transfer_compatibility(cfg_mc)

    cfg_bad = _make_vllm_config()
    cfg_bad.kv_transfer_config = KVTransferConfig(
        kv_connector="SharedStorageConnector",
        kv_role="kv_producer",
        engine_id="s5_bad",
    )
    with pytest.raises(ValueError, match="PrefillOffloadConnector"):
        _verify_step5_dsa_kv_transfer_compatibility(cfg_bad)
    with pytest.raises(ValueError, match="PrefillOffloadConnector"):
        verify_kv_transfer_compatibility(cfg_bad)

    # 2. Layer roles, specs, default threshold inference (`512 * 8 = 4096`), and
    # topology:
    main_spec = AttentionSpec(
        block_size=64, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    static_ctx: dict[str, Any] = {
        "layers.0.self_attn.attn": SimpleNamespace(
            get_kv_cache_config=lambda _cfg: FullAttentionManager.layer_config(
                main_spec
            )
        )
    }
    sum_layer = Step5SparseSummaryCacheLayer(
        prefix="layers.0.self_attn.attn.sparse_summary_cache",
        target_impl=SimpleNamespace(summary_cache=None),
        static_forward_context=static_ctx,
    )
    ring_layer = Step5CSATailRing(
        prefix="layers.0.self_attn.attn.csa_tail_ring",
        main_layer_name="layers.0.self_attn.attn",
        num_speculative_tokens=0,
        static_forward_context=static_ctx,
    )
    cfg_s5 = _make_vllm_config(
        block_size=64,
        extra_config={"enable_sparse_load": True},
        hf_text_config=SimpleNamespace(
            num_hidden_layers=1, sparse_config={"topk": 512, "region_block_size": 8}
        ),
        is_hybrid=True,
    )
    sum_lcfg = sum_layer.get_kv_cache_config(cfg_s5)
    ring_lcfg = ring_layer.get_kv_cache_config(cfg_s5)
    assert sum_lcfg.spec.cache_role == SparseCacheRole.INDEXER
    assert sum_lcfg.spec.tokens_per_state == 8
    assert _infer_default_sparse_min_history_tokens(cfg_s5) == 4096

    assert (
        classify_layer_role(
            "layers.0.self_attn.attn.sparse_summary_cache",
            sum_lcfg.spec,
            sum_lcfg.manager_cls,
        )
        == OffloadGroupRole.INDEXER
    )
    assert (
        classify_layer_role(
            "layers.0.self_attn.attn.csa_tail_ring",
            ring_lcfg.spec,
            ring_lcfg.manager_cls,
        )
        == OffloadGroupRole.SLIDING_WINDOW
    )

    b = LayerwiseKVCacheConfigBuilder()
    kv_cfg = b.get_kv_cache_config_from_groups(
        cfg_s5,
        b.get_kv_cache_groups(
            cfg_s5,
            {
                "layers.0.self_attn.attn": FullAttentionManager.layer_config(main_spec),
                sum_layer.layer_name: sum_lcfg,
                ring_layer.layer_name: ring_lcfg,
            },
        ),
        8,
    )
    offload_groups, _ = inspect_offload_groups(kv_cfg)
    topo = build_sparse_topology(
        cfg_s5,
        offload_groups,
        [
            "layers.0.self_attn.attn",
            sum_layer.layer_name,
            ring_layer.layer_name,
        ],
        PrefillOffloadConfig.from_vllm_config(cfg_s5),
    )
    binding = topo.get_binding("layers.0.self_attn.attn")
    assert binding is not None
    assert binding.bus_kind == SparseBusKind.SPARSE_LATE
    assert binding.granularity == SparseGranularity.BLOCK_KV_HEAD
    assert binding.sparse_block_size == 8
    assert binding.producer_indexer_layer == sum_layer.layer_name

    # 3a. ROCm `step5_csa_attention` Hook ① / ② / ③ ordering:
    spy_rocm = _RecordingStageBSpy()
    rocm_layer = SimpleNamespace(
        sparse_summary_cache=SimpleNamespace(
            layer_name="layers.0.self_attn.sparse_summary_cache",
            kv_cache=torch.zeros((2, 1, 8, 256), dtype=torch.uint8),
        ),
        csa_tail_ring=SimpleNamespace(
            layer_name="layers.0.self_attn.csa_tail_ring",
            kv_cache=torch.zeros((2, 1, 8, 128), dtype=torch.bfloat16),
        ),
        attn=SimpleNamespace(
            layer_name="layers.0.self_attn.attn",
            kv_cache=torch.zeros((2, 64, 2, 64), dtype=torch.float16),
            impl=SimpleNamespace(
                summary_cache=SimpleNamespace(
                    update_prefill=lambda *a, **kw: None,
                    mean=torch.zeros((2, 8, 64), dtype=torch.uint8),
                )
            ),
            _k_scale=None,
            _v_scale=None,
        ),
        indexer=SimpleNamespace(
            topk=4,
            region_size=8,
            topk_backend=None,
            num_sms=1,
            num_speculative_tokens=0,
            max_regions=16,
            __call__=lambda *a, **kw: None,
        ),
        head_dim=32,
        scaling=1.0,
    )

    def _fake_idx(h, pos, cache_pack):
        del h, pos, cache_pack
        return (
            torch.zeros((4, 1, 32), dtype=torch.float16),
            torch.zeros((4, 16), dtype=torch.float16),
            torch.zeros((4, 1), dtype=torch.float32),
            torch.zeros((4, 1), dtype=torch.float32),
        )

    rocm_layer.indexer = SimpleNamespace(
        topk=4,
        region_size=8,
        topk_backend=None,
        num_sms=1,
        num_speculative_tokens=0,
        max_regions=16,
    )
    monkeypatch.setattr(rocm_layer.indexer, "__call__", _fake_idx, raising=False)

    # Give `indexer` callable class via tiny wrapper:
    class _FakeIndexer:
        topk = 4
        region_size = 8
        topk_backend = None
        num_sms = 1
        num_speculative_tokens = 0
        max_regions = 16

        def __call__(self, h, pos, cache_pack):
            return _fake_idx(h, pos, cache_pack)

    rocm_layer.indexer = _FakeIndexer()

    # Build minimal metadata recognized by `step5_csa_attention` (isinstance checks):
    from vllm.models.step5.amd.csa_attention import (
        RocmAttentionMetadata,
        Step5CSAMetadata,
    )

    csa_md = Step5CSAMetadata.__new__(Step5CSAMetadata)
    csa_md.num_actual_tokens = 4
    csa_md.slot_mapping = torch.arange(4, dtype=torch.int64)
    csa_md.prefill_groups = SimpleNamespace()
    csa_md.positions = torch.arange(4, dtype=torch.int32)
    csa_md.prefill_indexer = None
    csa_md.block_table = torch.zeros((1, 2), dtype=torch.int32)
    csa_md.num_reqs = 1
    csa_md.num_regions = 1
    csa_md.token_req = torch.zeros((4,), dtype=torch.int32)

    rocm_md = RocmAttentionMetadata.__new__(RocmAttentionMetadata)
    rocm_md.block_table = torch.zeros((1, 2), dtype=torch.int32)

    monkeypatch.setattr(
        rocm_csa_mod,
        "select_all_regions",
        lambda own, topk: torch.zeros((own.shape[0], topk + 1), dtype=torch.int64),
    )
    monkeypatch.setattr(rocm_csa_mod, "sparse_attention_paged", lambda *a, **kw: None)

    fwd_ctx_rocm = ForwardContext(
        no_compile_layers={"layers.0.self_attn": rocm_layer},
        attn_metadata={
            rocm_layer.sparse_summary_cache.layer_name: csa_md,
            rocm_layer.csa_tail_ring.layer_name: csa_md,
            rocm_layer.attn.layer_name: rocm_md,
        },
        slot_mapping={},
    )
    with _with_spy_kv_group(spy_rocm), override_forward_context(fwd_ctx_rocm):
        rocm_csa_mod.step5_csa_attention(
            torch.zeros((4, 32), dtype=torch.float16),
            torch.arange(4, dtype=torch.int32),
            torch.zeros((4, 2, 32), dtype=torch.float16),
            torch.zeros((4, 2, 32), dtype=torch.float16),
            "layers.0.self_attn",
        )
    assert ("wait_load", rocm_layer.sparse_summary_cache.layer_name) in spy_rocm.events
    assert ("wait_load", rocm_layer.csa_tail_ring.layer_name) in spy_rocm.events
    assert ("topk", rocm_layer.sparse_summary_cache.layer_name) in spy_rocm.events
    assert ("wait_load", rocm_layer.attn.layer_name) in spy_rocm.events
    assert spy_rocm.events.index(
        ("topk", rocm_layer.sparse_summary_cache.layer_name)
    ) < (spy_rocm.events.index(("wait_load", rocm_layer.attn.layer_name)))
    assert ("save", rocm_layer.sparse_summary_cache.layer_name) in spy_rocm.events
    assert ("save", rocm_layer.csa_tail_ring.layer_name) in spy_rocm.events
    assert ("save", rocm_layer.attn.layer_name) in spy_rocm.events

    # 3b. CUDA `step5_dsa_attention_with_output` +
    # `Step5DSAAttentionImpl._forward_prefill`:
    spy_cu = _RecordingStageBSpy()
    impl = Step5DSAAttentionImpl.__new__(Step5DSAAttentionImpl)
    impl.summary_cache = SimpleNamespace(
        update_prefill=lambda *a, **kw: None, mean=torch.zeros(1)
    )
    impl.csa_ring = None
    impl.sparse_topk = 4
    impl.indexer_heads = 1
    impl.use_prims_ts = False
    impl.scale = 1.0
    impl.adapter = SimpleNamespace(
        run_attention=lambda *a, **kw: None,
    )

    def _cu_forward(attn_layer, query, key, value, kv_cache, attn_metadata, **kw):
        del attn_layer, key, value
        impl._forward_prefill(
            query,
            kv_cache,
            attn_metadata,
            kw["output"],
            kw["dsa_proxy_query"],
            kw["dsa_proxy_key"],
            kw["dsa_proxy_weights"],
            kw["dsa_proxy_z"],
            summary_updated=True,
            layer_name="layers.0.self_attn",
        )

    impl.forward = _cu_forward
    cu_kv = torch.zeros((2, 2, 64, 64), dtype=torch.float16)
    cu_sum = SimpleNamespace(kv_cache=torch.zeros((2, 1, 8, 256), dtype=torch.uint8))
    cu_ring = SimpleNamespace(
        kv_cache=torch.zeros((2, 1, 8, 128), dtype=torch.bfloat16)
    )
    cu_attn_layer = SimpleNamespace(impl=impl, kv_cache=[cu_kv])
    chunk_md = SimpleNamespace(
        current=torch.arange(4, dtype=torch.int32),
        selected=torch.zeros((4, 2), dtype=torch.int32),
    )
    cu_md = SimpleNamespace(
        block_table=torch.zeros((1, 2), dtype=torch.int32),
        num_actual_reqs=1,
        step5_runtime=(
            torch.zeros((4,), dtype=torch.int32),
            torch.arange(4, dtype=torch.int32),
            2,
            [None],
            [chunk_md],
            None,
            None,
            None,
            None,
        ),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    fwd_ctx_cu = ForwardContext(
        no_compile_layers={
            "layers.0.self_attn": cu_attn_layer,
            "layers.0.self_attn.sparse_summary_cache": cu_sum,
            "layers.0.self_attn.csa_tail_ring": cu_ring,
        },
        attn_metadata={
            "layers.0.self_attn": cu_md,
            # Real `Step5SparseSummaryMetadataBuilder.build()` returns `None`!
            "layers.0.self_attn.sparse_summary_cache": None,
            "layers.0.self_attn.csa_tail_ring": cu_md,
        },
        slot_mapping={},
    )
    with _with_spy_kv_group(spy_cu), override_forward_context(fwd_ctx_cu):
        step5_dsa_attention_with_output(
            torch.zeros((4, 2, 32), dtype=torch.float16),
            torch.zeros((4, 2, 32), dtype=torch.float16),
            torch.zeros((4, 2, 32), dtype=torch.float16),
            torch.zeros((4, 2, 32), dtype=torch.float16),
            "layers.0.self_attn",
            torch.zeros((4, 1, 16), dtype=torch.float16),
            torch.zeros((4, 16), dtype=torch.float16),
            torch.zeros((4, 1), dtype=torch.float32),
            torch.zeros((4, 1), dtype=torch.float32),
        )
    assert (
        spy_cu.events.count(("wait_load", "layers.0.self_attn.sparse_summary_cache"))
        == 1
    )
    assert spy_cu.events.count(("wait_load", "layers.0.self_attn.csa_tail_ring")) == 1
    assert spy_cu.events.count(("wait_load", "layers.0.self_attn")) == 1
    assert spy_cu.events.count(("topk", "layers.0.self_attn.sparse_summary_cache")) == 1
    assert spy_cu.events.index(("topk", "layers.0.self_attn.sparse_summary_cache")) < (
        spy_cu.events.index(("wait_load", "layers.0.self_attn"))
    )
    assert spy_cu.events.count(("save", "layers.0.self_attn.sparse_summary_cache")) == 1
    assert spy_cu.events.count(("save", "layers.0.self_attn.csa_tail_ring")) == 1
    assert spy_cu.events.count(("save", "layers.0.self_attn")) == 1

    # 3c. CUDA `Step5Attention.forward` pre-write fence (`aux_caches_waited=True`) &
    # `prims_ts=True, is_decode=False`:
    from vllm.model_executor.layers.attention.kv_transfer_utils import (
        maybe_save_kv_layer_write,
        maybe_wait_kv_layer_load,
        maybe_wait_kv_layer_write,
    )
    from vllm.models.step5.nvidia import prims_ts as step5_prims_ts_mod

    monkeypatch.setattr(
        step5_prims_ts_mod,
        "get_kv_cache_and_scales",
        lambda q, kv, layer: (kv[0] if isinstance(kv, list) else kv, None, None),
    )
    prims_plan = SimpleNamespace(
        bind=lambda *a, **kw: None,
        query_buffer=None,
        finish=lambda *a, **kw: None,
    )
    prims_kv = torch.zeros((2, 1, 64, 64), dtype=torch.float16)
    prims_attn_layer = SimpleNamespace(
        layer_name="layers.0.self_attn",
        impl=None,
        kv_cache=[prims_kv],
    )
    prims_md = SimpleNamespace(
        num_actual_tokens=4,
        max_query_len=4,
        num_actual_reqs=1,
        block_table=torch.zeros((1, 2), dtype=torch.int32),
        step5_runtime=(
            torch.zeros((4,), dtype=torch.int32),
            torch.arange(4, dtype=torch.int32),
            2,
            [None],
            [chunk_md],
            prims_plan,
            None,
            None,
            None,
        ),
    )

    for split_hook in (True, False):
        spy_pw = _RecordingStageBSpy(supports_split_kv_write_hook=split_hook)
        prims_impl = Step5DSAAttentionImpl.__new__(Step5DSAAttentionImpl)
        prims_impl.summary_cache = SimpleNamespace(
            update_prefill=lambda *a, **kw: None, mean=torch.zeros(1)
        )
        prims_impl.csa_ring = None
        prims_impl.sparse_topk = 4
        prims_impl.indexer_heads = 1
        prims_impl.num_speculative_tokens = 0
        prims_impl.use_prims_ts = True
        prims_impl.scale = 1.0
        prims_impl.should_use_prims_ts_for_batch = lambda _md: True
        prims_impl.adapter = SimpleNamespace(run_attention=lambda *a, **kw: None)
        # Stub out `_forward_prefill` only after confirming `forward` passes
        # `layer_name=None` for `prims_ts=True`:
        seen_layer_names: list[str | None] = []
        orig_fp = Step5DSAAttentionImpl._forward_prefill

        def _checked_fp(
            self_impl,
            *a,
            _seen: list[str | None] = seen_layer_names,
            _orig: Any = orig_fp,
            **kw,
        ):
            _seen.append(kw.get("layer_name"))
            return _orig(self_impl, *a, **kw)

        prims_impl._forward_prefill = _checked_fp.__get__(
            prims_impl, Step5DSAAttentionImpl
        )
        prims_attn_layer.impl = prims_impl
        fwd_ctx_pw = ForwardContext(
            no_compile_layers={
                "layers.0.self_attn": prims_attn_layer,
                "layers.0.self_attn.sparse_summary_cache": cu_sum,
                "layers.0.self_attn.csa_tail_ring": cu_ring,
            },
            attn_metadata={
                "layers.0.self_attn": prims_md,
                "layers.0.self_attn.sparse_summary_cache": None,
                "layers.0.self_attn.csa_tail_ring": prims_md,
            },
            slot_mapping={},
        )
        with _with_spy_kv_group(spy_pw), override_forward_context(fwd_ctx_pw):
            # Mirror `Step5Attention.forward` fused pre-write path:
            maybe_wait_kv_layer_load("layers.0.self_attn.sparse_summary_cache")
            maybe_wait_kv_layer_load("layers.0.self_attn.csa_tail_ring")
            maybe_wait_kv_layer_write("layers.0.self_attn", fallback_to_load=True)
            spy_pw.events.append(("do_kv_cache_update", "layers.0.self_attn"))
            maybe_save_kv_layer_write("layers.0.self_attn", prims_kv)
            step5_dsa_attention_with_output(
                torch.zeros((4, 2, 32), dtype=torch.float16),
                torch.zeros((4, 2, 32), dtype=torch.float16),
                torch.zeros((4, 2, 32), dtype=torch.float16),
                torch.zeros((4, 2, 32), dtype=torch.float16),
                "layers.0.self_attn",
                torch.zeros((4, 1, 16), dtype=torch.float16),
                torch.zeros((4, 16), dtype=torch.float16),
                torch.zeros((4, 1), dtype=torch.float32),
                torch.zeros((4, 1), dtype=torch.float32),
                dsa_summary_updated=False,
                aux_caches_waited=True,
            )
        assert seen_layer_names == [None]
        assert (
            spy_pw.events.count(
                ("wait_load", "layers.0.self_attn.sparse_summary_cache")
            )
            == 1
        )
        assert (
            spy_pw.events.count(("wait_load", "layers.0.self_attn.csa_tail_ring")) == 1
        )
        assert spy_pw.events.count(("wait_load", "layers.0.self_attn")) == 1
        if not split_hook:
            assert spy_pw.events.index(("wait_load", "layers.0.self_attn")) < (
                spy_pw.events.index(("do_kv_cache_update", "layers.0.self_attn"))
            )

    # 3d. ROCm `_maybe_fence_step5_rocm_kv_write` + `step5_csa_attention` under
    # split=True & False:
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *_a, **_kw: SimpleNamespace(gcnArchName="gfx942", name="MockMI300X"),
    )
    from vllm.models.step5.amd.model import _maybe_fence_step5_rocm_kv_write

    for split_hook in (True, False):
        spy_rocm_fence = _RecordingStageBSpy(supports_split_kv_write_hook=split_hook)
        with _with_spy_kv_group(spy_rocm_fence), override_forward_context(fwd_ctx_rocm):
            _maybe_fence_step5_rocm_kv_write(rocm_layer.attn.layer_name)
            spy_rocm_fence.events.append(
                ("do_kv_cache_update", rocm_layer.attn.layer_name)
            )
            rocm_csa_mod.step5_csa_attention(
                torch.zeros((4, 32), dtype=torch.float16),
                torch.arange(4, dtype=torch.int32),
                torch.zeros((4, 2, 32), dtype=torch.float16),
                torch.zeros((4, 2, 32), dtype=torch.float16),
                "layers.0.self_attn",
            )
        assert (
            spy_rocm_fence.events.count(
                ("wait_load", rocm_layer.sparse_summary_cache.layer_name)
            )
            == 1
        )
        assert (
            spy_rocm_fence.events.count(
                ("wait_load", rocm_layer.csa_tail_ring.layer_name)
            )
            == 1
        )
        assert (
            spy_rocm_fence.events.count(("wait_load", rocm_layer.attn.layer_name)) == 1
        )
        if not split_hook:
            assert spy_rocm_fence.events.index(
                ("wait_load", rocm_layer.attn.layer_name)
            ) < (
                spy_rocm_fence.events.index(
                    ("do_kv_cache_update", rocm_layer.attn.layer_name)
                )
            )


def test_kimi_k3_non_dsa_mla_and_dsv4_short_context_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Kimi-K3 NV/AMD non-DSA MLA hooks and DeepSeek-V4 GPU/CPU short-context
    fast path.
    """
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.deepseek_v4.attention import DeepseekV4Attention
    from vllm.models.deepseek_v4.cpu.cpu_sparse import DeepseekV4CPUAttention
    from vllm.models.kimi_k3.amd.mla import KimiK3MultiHeadLatentAttentionWrapper
    from vllm.models.kimi_k3.nvidia.mla import MultiHeadLatentAttention

    # 1a. Kimi-K3 NVIDIA MLA (`_attention` decode-only & prefill):
    spy_k3_nv = _RecordingStageBSpy()
    k3_nv = MultiHeadLatentAttention.__new__(MultiHeadLatentAttention)
    torch.nn.Module.__init__(k3_nv)
    k3_nv.layer_name = "layers.0.self_attn"
    k3_nv.rotary_emb = None
    k3_nv.qk_nope_head_dim = 4
    k3_nv.qk_rope_head_dim = 4
    k3_nv.dcp_world_size = 1
    k3_nv.dcp_manager = None
    k3_nv.W_UK_T = torch.zeros((2, 4, 4), dtype=torch.float16)
    k3_kv_tensor = torch.zeros((2, 16, 8), dtype=torch.float16)
    k3_nv.kv_cache = [k3_kv_tensor]
    k3_nv._attn_read_kv_cache = lambda: k3_kv_tensor
    k3_nv._decode_concat_cache = lambda ql, qp, kv, kp, rp, cs, sm: torch.zeros(
        (ql.shape[0], 2, 8), dtype=torch.float16
    )
    k3_nv._forward_prefill_fused = lambda *a, **kw: None
    k3_nv._v_up_proj = lambda latent, out=None: out
    k3_nv.impl = SimpleNamespace(
        forward_mqa=lambda q, kv, md, layer: (
            torch.zeros((q.shape[0], 2, 4), dtype=torch.float16),
            None,
        )
    )

    fwd_k3_dec = ForwardContext(
        no_compile_layers={},
        attn_metadata={
            k3_nv.layer_name: SimpleNamespace(num_actual_tokens=2, num_decode_tokens=2)
        },
        slot_mapping={k3_nv.layer_name: torch.arange(2, dtype=torch.int64)},
    )
    with _with_spy_kv_group(spy_k3_nv), override_forward_context(fwd_k3_dec):
        MultiHeadLatentAttention._attention(
            k3_nv,
            torch.arange(2, dtype=torch.int32),
            torch.zeros((2, 2, 8), dtype=torch.float16),
            torch.zeros((2, 4), dtype=torch.float16),
            torch.zeros((2, 1, 4), dtype=torch.float16),
            torch.zeros((2, 2, 4), dtype=torch.float16),
        )
    assert [e[0] for e in spy_k3_nv.events] == [
        "wait_write",
        "save_write",
        "wait_load",
        "save",
    ]

    spy_k3_pref = _RecordingStageBSpy()
    fwd_k3_pref = ForwardContext(
        no_compile_layers={},
        attn_metadata={
            k3_nv.layer_name: SimpleNamespace(num_actual_tokens=4, num_decode_tokens=0)
        },
        slot_mapping={k3_nv.layer_name: torch.arange(4, dtype=torch.int64)},
    )
    with _with_spy_kv_group(spy_k3_pref), override_forward_context(fwd_k3_pref):
        MultiHeadLatentAttention._attention(
            k3_nv,
            torch.arange(4, dtype=torch.int32),
            torch.zeros((4, 2, 8), dtype=torch.float16),
            torch.zeros((4, 4), dtype=torch.float16),
            torch.zeros((4, 1, 4), dtype=torch.float16),
            torch.zeros((4, 2, 4), dtype=torch.float16),
        )
    assert [e[0] for e in spy_k3_pref.events] == ["wait_load", "save"]

    # 1b. Kimi-K3 AMD `_fused_decode` with mocked `aiter.ops.cache`:
    fake_aiter_cache = SimpleNamespace(
        fused_qk_rope_concat_and_cache_mla=lambda *a, **kw: None
    )
    fake_aiter_ops = SimpleNamespace(cache=fake_aiter_cache)
    fake_aiter = SimpleNamespace(ops=fake_aiter_ops)
    monkeypatch.setitem(sys.modules, "aiter", fake_aiter)
    monkeypatch.setitem(sys.modules, "aiter.ops", fake_aiter_ops)
    monkeypatch.setitem(sys.modules, "aiter.ops.cache", fake_aiter_cache)

    spy_k3_amd = _RecordingStageBSpy()
    amd_wrap = KimiK3MultiHeadLatentAttentionWrapper.__new__(
        KimiK3MultiHeadLatentAttentionWrapper
    )
    amd_wrap.num_heads = 2
    amd_wrap._fused_q_heads = 2
    amd_wrap.kv_lora_rank = 4
    amd_wrap.qk_nope_head_dim = 4
    amd_wrap.qk_rope_head_dim = 4
    amd_wrap._identity_rope = None
    amd_wrap._zero_positions = torch.zeros((8,), dtype=torch.int32)
    amd_layer = SimpleNamespace(
        layer_name="layers.0.self_attn",
        kv_lora_rank=4,
        is_aiter_triton_fp4_bmm_enabled=False,
        W_UK_T=torch.zeros((2, 4, 4), dtype=torch.float16),
        _k_scale=torch.ones(1, dtype=torch.float32),
        _q_scale=torch.ones(1, dtype=torch.float32),
        impl=SimpleNamespace(
            forward_mqa=lambda q, kv, md, attn: (
                torch.zeros((q.shape[0], 2, 4), dtype=torch.float16),
                None,
            )
        ),
        _v_up_proj=lambda attn_out, out=None: out,
    )
    amd_wrap.mla_attn = amd_layer
    amd_kv = torch.zeros((2, 16, 8), dtype=torch.float16)
    fwd_amd = ForwardContext(
        no_compile_layers={},
        attn_metadata={amd_layer.layer_name: SimpleNamespace(num_decode_tokens=2)},
        slot_mapping={},
    )
    with _with_spy_kv_group(spy_k3_amd), override_forward_context(fwd_amd):
        amd_wrap._fused_decode(
            torch.zeros((2, 2, 8), dtype=torch.float16),
            torch.zeros((2, 4), dtype=torch.float16),
            torch.zeros((2, 1, 4), dtype=torch.float16),
            (2, 8),
            fwd_amd.attn_metadata[amd_layer.layer_name],
            amd_layer,
            amd_kv,
            torch.arange(2, dtype=torch.int64),
        )
    assert [e[0] for e in spy_k3_amd.events] == [
        "wait_write",
        "save_write",
        "wait_load",
        "save",
    ]

    # 2. DeepSeek-V4 GPU & CPU `_sparse_indexer_and_attn` short-context
    # (`index_q=None`):
    class _StubDSV4GPUAttention(DeepseekV4Attention):
        @classmethod
        def get_padded_num_q_heads(cls, num_heads: int) -> int:
            return num_heads

        def forward_mqa(self, q, kv, positions, out):
            return None

        def _o_proj(self, o, positions):
            return o

    for target_cls, inst_cls in (
        (DeepseekV4Attention, _StubDSV4GPUAttention),
        (DeepseekV4CPUAttention, DeepseekV4CPUAttention),
    ):
        spy_v4 = _RecordingStageBSpy()
        dsv4 = inst_cls.__new__(inst_cls)
        dsv4.prefix = "layers.0.self_attn"
        dsv4.kv_cache = [torch.zeros((2, 1, 16, 16), dtype=torch.uint8)]
        dsv4.swa_cache_layer = SimpleNamespace(
            prefix="layers.0.self_attn.swa_cache",
            kv_cache=[torch.zeros((2, 1, 16, 16), dtype=torch.float16)],
        )
        dsv4.compressor = SimpleNamespace(
            state_cache=SimpleNamespace(
                prefix="layers.0.self_attn.comp_state",
                kv_cache=[torch.zeros((2, 1, 4, 8), dtype=torch.uint8)],
            )
        )
        dsv4.indexer = SimpleNamespace(
            k_cache=SimpleNamespace(
                prefix="layers.0.self_attn.indexer.k_cache",
                kv_cache=[torch.zeros((2, 1, 16, 8), dtype=torch.uint8)],
            ),
            compressor=SimpleNamespace(
                state_cache=SimpleNamespace(
                    prefix="layers.0.self_attn.indexer.comp_state",
                    kv_cache=[torch.zeros((2, 1, 4, 8), dtype=torch.uint8)],
                )
            ),
            topk_indices_buffer=torch.tensor(
                [[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.int32
            ),
            topk_tokens=4,
        )
        dsv4.forward_mqa = lambda *a, **kw: None
        fwd_v4 = ForwardContext(
            no_compile_layers={},
            attn_metadata={
                dsv4.prefix: SimpleNamespace(),
                dsv4.swa_cache_layer.prefix: SimpleNamespace(),
                dsv4.compressor.state_cache.prefix: SimpleNamespace(),
                dsv4.indexer.k_cache.prefix: SimpleNamespace(),
                dsv4.indexer.compressor.state_cache.prefix: SimpleNamespace(),
            },
            slot_mapping={},
        )
        with _with_spy_kv_group(spy_v4), override_forward_context(fwd_v4):
            target_cls._sparse_indexer_and_attn(
                dsv4,
                torch.zeros((2, 16), dtype=torch.float16),
                None,
                None,
                None,
                torch.zeros((2, 2, 8), dtype=torch.float16),
                torch.zeros((2, 8), dtype=torch.float16),
                torch.arange(2, dtype=torch.int32),
                torch.zeros((2, 2, 8), dtype=torch.float16),
            )
        assert ("save_write", dsv4.indexer.k_cache.prefix) in spy_v4.events
        assert ("topk", dsv4.indexer.k_cache.prefix) in spy_v4.events
        assert ("wait_load_after_write", dsv4.prefix) in spy_v4.events
        assert spy_v4.events.index(("topk", dsv4.indexer.k_cache.prefix)) < (
            spy_v4.events.index(("wait_load_after_write", dsv4.prefix))
        )
        assert spy_v4.events.count(("save", dsv4.indexer.k_cache.prefix)) == 1


def test_tp_shared_offload_region_fallback_mmap_close_and_unregister_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify mmap.close BufferError safety, TP collective ENOSPC fallback, and
    unregister sync.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload import (
        ddr_pool as ddr_pool_mod,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload.ddr_pool import (
        DDRStoragePool,
    )
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor_mod

    monkeypatch.setattr(ddr_pool_mod.sys, "platform", "linux")

    opened_mmaps: list[mmap.mmap] = []

    class _FakeSharedOffloadRegion:
        def __init__(
            self, *, kv_bytes_per_chunk: int, barrier=None, **kwargs: Any
        ) -> None:
            del kwargs
            if barrier is not None:
                barrier()
            self.mmap_obj = mmap.mmap(-1, kv_bytes_per_chunk)
            opened_mmaps.append(self.mmap_obj)

        def cleanup(self) -> None:
            # Deliberately call `.close()` WITHOUT suppressing `BufferError`!
            self.mmap_obj.close()

    monkeypatch.setattr(sor_mod, "SharedOffloadRegion", _FakeSharedOffloadRegion)

    # 1. Normal shutdown drops tensor views and closes mmap without `BufferError`:
    cfg = _make_vllm_config(tp=2, extra_config={"num_ddr_blocks": 8})
    main_s = AttentionSpec(
        block_size=64, num_kv_heads=1, head_size=4, dtype=torch.float16, max_tp_shards=1
    )
    b = LayerwiseKVCacheConfigBuilder()
    kv_cfg = b.get_kv_cache_config_from_groups(
        cfg,
        b.get_kv_cache_groups(
            cfg, {"layers.0.self_attn": FullAttentionManager.layer_config(main_s)}
        ),
        8,
    )
    offload_groups, _ = inspect_offload_groups(kv_cfg)
    pool = DDRStoragePool(
        PrefillOffloadConfig.from_vllm_config(cfg),
        offload_groups,
        {"layers.0.self_attn"},
        num_ddr_blocks=8,
        use_pin_memory=False,
        tp_rank=0,
        tp_size=2,
        tp_barrier=lambda: None,
        tp_all_ok=lambda ok: ok,
    )
    assert len(opened_mmaps) == 1 and not opened_mmaps[0].closed
    pool._pinned_tensors.append(torch.frombuffer(opened_mmaps[0], dtype=torch.uint8))
    pool.shutdown()
    assert opened_mmaps[0].closed

    # 2. Collective TP fallback (`rank 0` succeeds locally while `rank 1` hits
    # `ENOSPC`):
    opened_mmaps.clear()
    caches = allocate_kv_cache(kv_cfg, torch.device("cpu"), KVCacheLayout.BLNHC)
    w0 = PrefillOffloadConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    w1 = PrefillOffloadConnector(cfg, KVConnectorRole.WORKER, kv_cfg)

    barrier_counts = [0, 0]

    def _bar0() -> None:
        barrier_counts[0] += 1

    def _bar1() -> None:
        barrier_counts[1] += 1

    # Rank 0 succeeds locally, `tp_all_ok_override` returns False because Rank 1 fails:
    w0.worker_handler.register_kv_caches(
        caches,
        tp_rank_override=0,
        tp_size_override=2,
        tp_barrier_override=_bar0,
        tp_all_ok_override=lambda _local_ok: False,
    )
    assert len(opened_mmaps) == 1 and opened_mmaps[0].closed
    assert w0.worker_handler._tp_shared_group_ids == set()
    assert not w0.worker_handler.ddr_pool.get_layer_buffer(
        "layers.0.self_attn"
    ).shared_across_tp

    class _FailRegion:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            raise OSError(errno.ENOSPC, "No space left on /dev/shm")

    monkeypatch.setattr(sor_mod, "SharedOffloadRegion", _FailRegion)
    w1.worker_handler.register_kv_caches(
        caches,
        tp_rank_override=1,
        tp_size_override=2,
        tp_barrier_override=_bar1,
        tp_all_ok_override=lambda _local_ok: False,
    )
    assert w1.worker_handler._tp_shared_group_ids == set()
    assert not w1.worker_handler.ddr_pool.get_layer_buffer(
        "layers.0.self_attn"
    ).shared_across_tp

    # Step on both ranks adds ZERO collective barriers -> zero deadlock!
    pre_step_barriers = list(barrier_counts)
    w0.bind_connector_metadata(PrefillOffloadMetadata())
    w1.bind_connector_metadata(PrefillOffloadMetadata())
    w0.wait_for_save()
    w1.wait_for_save()
    assert barrier_counts == pre_step_barriers

    # 3. `unregister_kv_caches()` synchronizes BOTH `h2d_stream` and `d2h_stream` even
    # if `_any_d2h_launched == False`:
    mover0 = w0.worker_handler.mover
    assert mover0 is not None
    h2d_syncs_before = mover0.h2d_stream.sync_count
    d2h_syncs_before = mover0.d2h_stream.sync_count
    w0.worker_handler._any_d2h_launched = False
    w0.unregister_kv_caches()
    assert mover0.h2d_stream.sync_count == h2d_syncs_before + 1
    assert mover0.d2h_stream.sync_count == d2h_syncs_before + 1
    w1.shutdown()

    # 4. `prepare_group_sparse_context(..., stream=...)` + mixed decode+prefill
    # `on_indexer_topk_ready`:
    cfg_sp = _make_vllm_config(
        block_size=64,
        extra_config={
            "enable_sparse_load": True,
            "sparse_min_history_tokens": 64,
            "num_ddr_blocks": 16,
        },
    )
    idx_s = AttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=8,
        head_size_v=0,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    kv_sp = b.get_kv_cache_config_from_groups(
        cfg_sp,
        b.get_kv_cache_groups(
            cfg_sp,
            {
                "layers.0.self_attn": FullAttentionManager.layer_config(main_s),
                "layers.0.self_attn.indexer.k_cache": FullAttentionManager.layer_config(
                    idx_s
                ),
            },
        ),
        16,
    )
    sc_sp = PrefillOffloadConnector(cfg_sp, KVConnectorRole.SCHEDULER, kv_sp)
    wk_sp = PrefillOffloadConnector(cfg_sp, KVConnectorRole.WORKER, kv_sp)
    c_sp = allocate_kv_cache(kv_sp, torch.device("cpu"), KVCacheLayout.BLNHC)
    wk_sp.register_kv_caches(c_sp)
    from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload.metadata import (
        ReqGroupLoadSpan,
    )

    spans = [
        ReqGroupLoadSpan(
            "req_pref",
            query_tokens=2,
            history_tokens=64,
            first_logical_block=0,
            page_offset=0,
            num_pages=1,
        ),
        ReqGroupLoadSpan(
            "req_dec",
            query_tokens=1,
            history_tokens=64,
            first_logical_block=0,
            page_offset=1,
            num_pages=1,
        ),
    ]
    ctx = prepare_group_sparse_context(
        spans,
        total_pages=2,
        device=torch.device("cpu"),
        decode_first_reorder_threshold=1,
        ordered_req_ids=("req_dec", "req_pref"),
        stream=wk_sp.worker_handler.mover.h2d_stream,
    )
    # `req_dec` (query_tokens=1, index 0 in reordered spans) precedes `req_pref`
    # (query_tokens=2, index 1):
    assert ctx.row_to_span_gpu.tolist() == [0, 1, 1]

    r_hit = _make_request("mixed_r", list(range(10, 74)))
    sc_sp.get_num_new_matched_tokens(r_hit, 0)
    sc_sp.update_state_after_alloc(r_hit, _make_kv_blocks(([1],)), 0)
    m_seed = sc_sp.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r_hit, ([1],))],
            num_scheduled_tokens={"mixed_r": 64},
        )
    )
    wk_sp.bind_connector_metadata(m_seed)  # type: ignore[arg-type]
    wk_sp.start_load_kv(None, request_ids=["mixed_r"])  # type: ignore[arg-type]
    wk_sp.wait_for_layer_load("layers.0.self_attn")
    wk_sp.save_kv_layer(
        "layers.0.self_attn",
        c_sp["layers.0.self_attn"],
        None,  # type: ignore[arg-type]
    )
    wk_sp.wait_for_save()
    sc_sp.request_finished_all_groups(r_hit, ([1],))

    r_q = _make_request("mixed_q", list(range(10, 74)) + [999, 1000])
    assert sc_sp.get_num_new_matched_tokens(r_q, 0) == (64, False)
    sc_sp.update_state_after_alloc(r_q, _make_kv_blocks(([2, 3],)), 64)
    m_q = sc_sp.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[_make_new_req_data(r_q, ([2, 3],), num_computed_tokens=64)],
            num_scheduled_tokens={"mixed_q": 2},
        )
    )
    wk_sp.bind_connector_metadata(m_q)  # type: ignore[arg-type]
    wk_sp.start_load_kv(None, request_ids=["mixed_q"])  # type: ignore[arg-type]
    wk_sp.on_indexer_topk_ready(
        "layers.0.self_attn.indexer.k_cache",
        torch.tensor([[0], [1], [2]], dtype=torch.int32),
        SimpleNamespace(num_decodes=1, num_decode_tokens=1, num_prefills=1),  # type: ignore[arg-type]
    )
    wk_sp.wait_for_layer_load("layers.0.self_attn")
    wk_sp.shutdown()


def test_multi_connector_dedup_namespaced_ddr_export_and_top_level_exports() -> None:
    """Verify MultiConnector child deduplication, namespaced PD params, and package
    exports.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
    )
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.model_executor.layers.attention.kv_transfer_utils import (
        maybe_transfer_kv_layer,
        maybe_wait_kv_layer_load,
        maybe_wait_kv_layer_write,
    )

    assert PrefillOffloadScheduler is not None and PrefillOffloadWorker is not None

    # 1. Heterogeneous `MultiConnector([split=True, split=False])` calls child
    # `wait_for_layer_load` ONCE:
    split_spy = _RecordingStageBSpy(supports_split_kv_write_hook=True)
    legacy_spy = _RecordingStageBSpy(supports_split_kv_write_hook=False)
    mc = object.__new__(MultiConnector)
    mc._connectors = [split_spy, legacy_spy]  # type: ignore[assignment]
    mc._fallback_waited_subconnectors = set()
    mc.has_connector_metadata = lambda: True  # type: ignore[method-assign]

    fwd_ctx = ForwardContext(
        no_compile_layers={
            "layer.1": SimpleNamespace(
                kv_cache=[torch.zeros((1, 4), dtype=torch.float16)]
            )
        },
        attn_metadata={"layer.0": SimpleNamespace(), "layer.1": SimpleNamespace()},
        slot_mapping={},
    )

    @maybe_transfer_kv_layer
    def _dummy_layer(layer_name: str, kv_cache: torch.Tensor | None = None) -> None:
        del layer_name, kv_cache

    with _with_spy_kv_group(mc), override_forward_context(fwd_ctx):
        maybe_wait_kv_layer_write("layer.0", fallback_to_load=True)
        maybe_wait_kv_layer_load("layer.0")
        maybe_wait_kv_layer_write("layer.1", fallback_to_load=True)
        _dummy_layer("layer.1", kv_cache=torch.zeros((1, 4), dtype=torch.float16))

    assert legacy_spy.events.count(("wait_load", "layer.0")) == 1
    assert legacy_spy.events.count(("wait_load", "layer.1")) == 1
    assert split_spy.events.count(("wait_load", "layer.0")) == 1
    assert split_spy.events.count(("wait_load", "layer.1")) == 1

    # 2. Namespaced `prefill_offload_ddr_export` prevents top-level key collisions in
    # MultiConnector:
    exp = RequestDDRExport(engine_id="eng0", req_id="req0", total_tokens=64, groups={})
    params = exp.to_kv_transfer_params()
    assert "prefill_offload_ddr_export" in params
    assert not ({"engine_id", "req_id", "groups"} & set(params.keys()))
    assert RequestDDRExport.from_kv_transfer_params(params) == exp

    # Simulate peer PD connector returning top-level `engine_id`/`req_id` alongside
    # PrefillOffloadConnector:
    mc._requests_to_connector = {"req0": [split_spy]}
    mc._connectors = [
        SimpleNamespace(
            supports_hma=True,
            request_finished_all_groups=lambda r, b: (False, params),
        ),
        SimpleNamespace(
            supports_hma=True,
            request_finished_all_groups=lambda r, b: (
                True,
                {"engine_id": "peer_nixl", "req_id": "req0", "do_remote_decode": True},
            ),
        ),
    ]
    req_obj = _make_request("req0", [1, 2, 3])
    delay, agg = MultiConnector._aggregate_request_finished(
        mc,
        req_obj,
        lambda c: c.request_finished_all_groups(req_obj, ([1],)),
    )
    assert delay is True and agg is not None
    assert "prefill_offload_ddr_export" in agg
    assert agg["engine_id"] == "peer_nixl" and agg["do_remote_decode"] is True
    assert RequestDDRExport.from_kv_transfer_params(agg) == exp


def test_mover_event_tracking_staged_cache_and_rocm_kimi_dcp_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify mover `track_events=False`, `_staged_index_cache` reuse, and ROCm
    `kimi_dcp` decode hooks.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload.mover import (
        RawByteLayerMover,
        StreamHandle,
    )
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

    # (a) `StreamHandle(..., track_events=False)` suppresses `waited_events` growth,
    # and `mover.clear_diagnostics()` clears all stream `waited_events` +
    # `_staged_index_cache`:
    s_untracked = StreamHandle(
        "untracked", torch.device("cpu"), None, track_events=False
    )
    s_src = StreamHandle("src", torch.device("cpu"), None, track_events=True)
    ev0 = s_src.record_event("ev0")
    s_untracked.wait_event(ev0)
    assert s_untracked.waited_events == []

    mover = RawByteLayerMover(
        device=torch.device("cpu"),
        fg_copy_num_blocks=8,
        bg_copy_num_blocks=4,
        record_diagnostics=True,
    )
    ev1 = mover.current_compute_stream().record_event("ev1")
    mover.h2d_stream.wait_event(ev1)
    mover.d2h_stream.wait_event(ev1)
    mover.current_compute_stream().wait_event(mover.h2d_stream.record_event("ev2"))
    cached_cuda_cs = StreamHandle(
        "compute_stream", torch.device("cpu"), None, track_events=True
    )
    cached_cuda_cs.wait_event(ev1)
    mover._compute_stream_cache[123] = cached_cuda_cs

    # (b) `_stage_index_tensor_async` caches per `(stream.name, tuple(values))` and
    # resets on `clear_diagnostics()`:
    t1 = mover._stage_index_tensor_async([1, 2, 3], mover.h2d_stream)
    t2 = mover._stage_index_tensor_async([1, 2, 3], mover.h2d_stream)
    assert t1 is t2
    assert t1.tolist() == [1, 2, 3]
    assert len(mover.h2d_stream.waited_events) == 1
    assert len(mover.d2h_stream.waited_events) == 1
    assert len(mover.current_compute_stream().waited_events) == 1
    assert len(mover._staged_index_cache) == 1

    mover.clear_diagnostics()
    assert mover.h2d_stream.waited_events == []
    assert mover.d2h_stream.waited_events == []
    assert mover.current_compute_stream().waited_events == []
    assert cached_cuda_cs.waited_events == []
    assert mover._staged_index_cache == {}

    t3 = mover._stage_index_tensor_async([1, 2, 3], mover.h2d_stream)
    assert t3 is not t1
    assert t3.tolist() == [1, 2, 3]

    # (c) ROCm `vllm.models.kimi_k3.amd.dsa._indexer` (`kimi_dcp_score_indexer`)
    # pure-decode hooks:
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *_a, **_kw: SimpleNamespace(gcnArchName="gfx942", name="MockMI300X"),
    )
    from vllm.models.kimi_k3.amd import dsa as kimi_amd_dsa_mod

    spy = _RecordingStageBSpy()
    monkeypatch.setattr(
        kimi_amd_dsa_mod,
        "indexer_k_quant_and_cache_triton",
        lambda *a, **kw: spy.events.append(("k_quant", "")),
    )
    monkeypatch.setattr(
        kimi_amd_dsa_mod,
        "rocm_fp8_paged_mqa_logits",
        lambda *a, **kw: (
            spy.events.append(("paged_logits", "")),
            torch.zeros((2, 16), dtype=torch.float32),
        )[1],
    )
    monkeypatch.setattr(
        kimi_amd_dsa_mod,
        "rocm_aiter_ops",
        SimpleNamespace(
            indexer_top_k_decode=lambda logits, *a, **kw: spy.events.append(
                ("topk_decode", "")
            )
        ),
    )

    md = DeepseekV32IndexerMetadata.__new__(DeepseekV32IndexerMetadata)
    md.num_prefills = 0
    md.num_decode_tokens = 2
    md.slot_mapping = torch.arange(2, dtype=torch.int64)
    md.decode = SimpleNamespace(
        requires_padding=False,
        seq_lens=torch.tensor([4, 4], dtype=torch.int32),
        block_table=torch.zeros((2, 2), dtype=torch.int32),
        schedule_metadata=None,
    )
    prefix = "layers.0.self_attn.indexer.k_cache"
    fwd_ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata={prefix: md},
        slot_mapping={},
    )
    out_buf = torch.zeros((2, 4), dtype=torch.int32)
    scores_buf = torch.zeros((2, 4), dtype=torch.float32)
    with _with_spy_kv_group(spy), override_forward_context(fwd_ctx):
        kimi_amd_dsa_mod._indexer(
            torch.zeros((2, 8), dtype=torch.float16),
            torch.zeros((2, 4, 8), dtype=torch.float16),
            torch.zeros((2, 8), dtype=torch.float16),
            torch.zeros((2, 4), dtype=torch.float32),
            torch.zeros((2, 16, 8), dtype=torch.uint8),
            out_buf,
            scores_buf,
            prefix,
            16,
            16,
            0,
            1,
            1,
        )

    assert ("wait_load", prefix) in spy.events
    assert ("save", prefix) in spy.events
    assert ("topk", prefix) in spy.events
    assert spy.events.index(("wait_load", prefix)) < spy.events.index(("k_quant", ""))
    assert spy.events.index(("topk_decode", "")) < spy.events.index(("save", prefix))
    assert spy.events.index(("topk_decode", "")) < spy.events.index(("topk", prefix))


def test_stage_b_polish_hash_invalidation_sha256_fallback_and_worker_clear_caches() -> (
    None
):
    """Verify Stage B polish: cached hash invalidation, partial-prefix SHA-256 fallback
    & step cache clear.
    """
    _ReqTrackState = base_sched_mod._ReqTrackState

    block_size = 64
    layers = ["layers.0.self_attn", "layers.1.self_attn"]
    main_s = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    m_cfg = FullAttentionManager.config()
    cfg = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_layerwise_reuse": True,
            "num_layerwise_rooms": 2,
            "num_ddr_blocks": 8,
        },
        hf_text_config=SimpleNamespace(num_hidden_layers=2),
    )
    b = LayerwiseKVCacheConfigBuilder()
    kv_cfg = b.get_kv_cache_config_from_groups(
        cfg,
        b.get_kv_cache_groups(
            cfg, {lyr: KVCacheLayerConfig(m_cfg, main_s) for lyr in layers}
        ),
        8,
    )
    caches = allocate_kv_cache(kv_cfg, torch.device("cpu"), KVCacheLayout.BLNHC)
    sched = PrefillOffloadConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    work = PrefillOffloadConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    work.register_kv_caches(caches)

    sh = sched.scheduler_manager
    wh = work.worker_handler
    assert sh is not None and wh is not None and wh.mover is not None
    group = sh.offload_groups[0]
    state = _ReqTrackState(req_id="polish_req")

    # 1. `cached_group_hashes` invalidates on `all_token_ids` tail mutation
    # (`resumable=True` rollback):
    req = _make_request("polish_req", list(range(128)))
    req._block_hasher = None
    req.block_hashes = []
    hashes_init = sh._compute_group_block_hashes(req, group, state)
    assert len(hashes_init) == 2
    assert sh._compute_group_block_hashes(req, group, state) is hashes_init

    req._all_token_ids[-1] = 9999
    hashes_mutated = sh._compute_group_block_hashes(req, group, state)
    assert hashes_mutated is not hashes_init
    assert len(hashes_mutated) == 2
    assert hashes_mutated[0] == hashes_init[0]
    assert hashes_mutated[1] != hashes_init[1]

    # 2. When `_block_hasher is None` and `block_hashes` only covers an earlier prefix,
    # `cached_group_hashes` invalidates on `tail_req_hash` change and falls back to
    # SHA-256:
    req.block_hashes = [b"a" * 32, b"b" * 32]
    hashes_engine = sh._compute_group_block_hashes(req, group, state)
    assert hashes_engine == [b"a" * 32, b"b" * 32]

    req.block_hashes = [
        b"a" * 32
    ]  # Partial prefix (< 2 blocks) with `_block_hasher is None`
    hashes_fallback = sh._compute_group_block_hashes(req, group, state)
    assert len(hashes_fallback) == 2
    assert hashes_fallback == hashes_mutated
    assert (
        sh._compute_group_block_hashes(req, group, _ReqTrackState(req_id="fresh"))
        == hashes_mutated
    )

    # 3. `worker.clear_connector_metadata()` invokes `mover.clear_step_caches()`
    # clearing `_staged_index_cache`:
    wh.mover._stage_index_tensor_async([0, 1], wh.mover.h2d_stream)
    assert len(wh.mover._staged_index_cache) == 1
    work.clear_connector_metadata()
    assert wh.mover._staged_index_cache == {}
    work.shutdown()


# ==============================================================================
# 7. CUDA UVA `B=2` Mixed-Batch + `B_idx` + `B_swa` + PD Bridge Test
# ==============================================================================


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU not available (CPU/macOS mock environment)",
)
def test_cuda_b2_mixed_batch_b_idx_b_swa_and_pd_bridge_uva() -> None:
    """PR-3 CUDA UVA test combining B=2 rooms, mixed FULL_EARLY+SPARSE_AUTO, B_idx,
    B_swa & PD bridge.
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

    cfg = _make_vllm_config(
        block_size=block_size,
        extra_config={
            "enable_layerwise_reuse": True,
            "num_layerwise_rooms": 2,
            "enable_indexer_layerwise_reuse": True,
            "num_indexer_rooms": 2,
            "enable_swa_layerwise_reuse": True,
            "num_swa_rooms": 2,
            "enable_sparse_load": True,
            "sparse_min_history_tokens": 256,
            "sparse_min_total_tokens": 256,
            "sparse_min_hit_ratio": 0.5,
            "enable_pd_ddr_bridge": True,
            "num_ddr_blocks": 48,
        },
        hf_text_config=SimpleNamespace(num_hidden_layers=num_layers),
        is_hybrid=True,
    )
    cfg.device_config = DeviceConfig("cuda")
    b = LayerwiseKVCacheConfigBuilder()
    kv_cfg = b.get_kv_cache_config_from_groups(
        cfg,
        b.get_kv_cache_groups(
            cfg,
            {
                **{m: KVCacheLayerConfig(m_cfg, main_s) for m in main_l},
                **{x: KVCacheLayerConfig(m_cfg, idx_s) for x in idx_l},
                **{s: KVCacheLayerConfig(sw_cfg, swa_s) for s in swa_l},
            },
        ),
        24,
    )
    caches = allocate_kv_cache(kv_cfg, torch.device("cuda"), KVCacheLayout.BLNHC)
    sched = PrefillOffloadConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    work = PrefillOffloadConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    work.register_kv_caches(caches)

    p_short = list(range(100, 228))
    p_long = list(range(1000, 1320))
    ref_short_m = {
        lyr: _gen_layer_kv(lyr + 1, 192, 1, 4, device="cuda")
        for lyr in range(num_layers)
    }
    ref_long_m = {
        lyr: _gen_layer_kv(lyr + 11, 384, 1, 4, device="cuda")
        for lyr in range(num_layers)
    }

    r_s = _make_request("cuda_s", p_short)
    r_l = _make_request("cuda_l", p_long)
    sched.get_num_new_matched_tokens(r_s, 0)
    sched.update_state_after_alloc(r_s, _make_kv_blocks(([1, 2], [11, 12])), 0)
    sched.get_num_new_matched_tokens(r_l, 0)
    sched.update_state_after_alloc(
        r_l, _make_kv_blocks(([3, 4, 5, 6, 7], [13, 14, 15, 16, 17])), 0
    )
    m1 = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[
                _make_new_req_data(r_s, ([1, 2], [11, 12])),
                _make_new_req_data(r_l, ([3, 4, 5, 6, 7], [13, 14, 15, 16, 17])),
            ],
            num_scheduled_tokens={"cuda_s": 128, "cuda_l": 320},
        )
    )
    work.bind_connector_metadata(m1)  # type: ignore[arg-type]
    work.start_load_kv(None, request_ids=["cuda_s", "cuda_l"])  # type: ignore[arg-type]
    for lyr in range(num_layers):
        for lx in (idx_l[lyr], swa_l[lyr]):
            work.wait_for_layer_write(lx)
            work.save_kv_layer_write(lx, caches[lx], None)  # type: ignore[arg-type]
            work.wait_for_layer_load(lx)
            work.save_kv_layer(lx, caches[lx], None)  # type: ignore[arg-type]
        work.wait_for_layer_write(main_l[lyr])
        _write_kv_into_cache(
            caches[main_l[lyr]],
            [1, 2],
            block_size,
            ref_short_m[lyr][0],
            ref_short_m[lyr][1],
            0,
            128,
        )
        _write_kv_into_cache(
            caches[main_l[lyr]],
            [3, 4, 5, 6, 7],
            block_size,
            ref_long_m[lyr][0],
            ref_long_m[lyr][1],
            0,
            320,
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
    sched.request_finished_all_groups(r_s, ([1, 2], [11, 12]))
    sched.request_finished_all_groups(r_l, ([3, 4, 5, 6, 7], [13, 14, 15, 16, 17]))
    for t in caches.values():
        t.zero_()

    r_s2 = _make_request("cuda_s2", p_short + list(range(2000, 2064)))
    r_l2 = _make_request("cuda_l2", p_long + list(range(3000, 3064)))
    assert sched.get_num_new_matched_tokens(r_s2, 0) == (128, False)
    assert sched.get_num_new_matched_tokens(r_l2, 0) == (320, False)
    sched.update_state_after_alloc(
        r_s2, _make_kv_blocks(([1, 2, 3], [11, 12, 13])), 128
    )
    sched.update_state_after_alloc(
        r_l2, _make_kv_blocks(([4, 5, 6, 7, 8, 9], [0, 0, 0, 14, 15, 16])), 320
    )
    m2 = sched.build_connector_meta(
        _make_scheduler_output(
            new_reqs=[
                _make_new_req_data(
                    r_s2, ([1, 2, 3], [11, 12, 13]), num_computed_tokens=128
                ),
                _make_new_req_data(
                    r_l2,
                    ([4, 5, 6, 7, 8, 9], [0, 0, 0, 14, 15, 16]),
                    num_computed_tokens=320,
                ),
            ],
            num_scheduled_tokens={"cuda_s2": 64, "cuda_l2": 64},
        )
    )
    work.bind_connector_metadata(m2)  # type: ignore[arg-type]
    work.start_load_kv(None, request_ids=["cuda_s2", "cuda_l2"])  # type: ignore[arg-type]
    topk_cuda = torch.full((128, 2), -1, dtype=torch.int32, device="cuda")
    topk_cuda[64:, 0] = 0
    topk_cuda[64:, 1] = 256
    for lyr in range(num_layers):
        for lx in (idx_l[lyr], swa_l[lyr]):
            work.wait_for_layer_write(lx)
            work.save_kv_layer_write(lx, caches[lx], None)  # type: ignore[arg-type]
            work.wait_for_layer_load(lx)
            work.save_kv_layer(lx, caches[lx], None)  # type: ignore[arg-type]
        work.wait_for_layer_write(main_l[lyr])
        _write_kv_into_cache(
            caches[main_l[lyr]],
            [1, 2, 3],
            block_size,
            ref_short_m[lyr][0],
            ref_short_m[lyr][1],
            128,
            192,
        )
        _write_kv_into_cache(
            caches[main_l[lyr]],
            [4, 5, 6, 7, 8, 9],
            block_size,
            ref_long_m[lyr][0],
            ref_long_m[lyr][1],
            320,
            384,
        )
        work.save_kv_layer_write(
            main_l[lyr],
            caches[main_l[lyr]],
            None,  # type: ignore[arg-type]
        )
        work.on_indexer_topk_ready(
            idx_l[lyr],
            topk_cuda,
            None,  # type: ignore[arg-type]
        )
        work.wait_for_layer_load(main_l[lyr])
        torch.accelerator.synchronize()
        got_fk, _ = _read_kv_from_cache(
            caches[main_l[lyr]], [1, 2, 3], block_size, 192, 4
        )
        assert torch.equal(got_fk, ref_short_m[lyr][0])
        assert torch.equal(caches[main_l[lyr]][4, :, 0, :4], ref_long_m[lyr][0][0])
        work.save_kv_layer(
            main_l[lyr],
            caches[main_l[lyr]],
            None,  # type: ignore[arg-type]
        )
    work.wait_for_save()
    sched.request_finished_all_groups(r_l2, ([4, 5, 6, 7, 8, 9], [0, 0, 0, 14, 15, 16]))
    export = sched.get_held_pd_export("cuda_l2")
    assert export is not None
    raw_0 = work.worker_handler.pd_bridge.read_request_layer_states(main_l[0], export)
    expected_0 = (
        torch.cat((ref_long_m[0][0], ref_long_m[0][1]), dim=-1)
        .permute(1, 0, 2)
        .contiguous()
        .cpu()
        .view(torch.uint8)
    )
    assert raw_0.shape[1] == 384
    assert torch.equal(raw_0, expected_0)
    work.shutdown()
