# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Mooncake RD2H (Remote Device-to-Host) offloading."""

import asyncio
import contextlib
import ctypes
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import make_kv_cache_group
from tests.v1.kv_connector.unit.test_mooncake_connector import (
    mooncake_register_worker,
)
from tests.v1.kv_connector.unit.utils import (
    EOS_TOKEN_ID,
    create_vllm_config,
)
from vllm import SamplingParams
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector,
    MooncakeXferMetadata,
    MooncakeXferResponse,
    MooncakeXferResponseStatus,
    PullReqMeta,
    SendBlockMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.rd2h import (
    MooncakeRD2HMetadata,
    MooncakeRD2HWorkerMetadata,
    RD2HPullMeta,
    build_rd2h_config,
    build_rd2h_spec,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.backend import (
    BatchTransferResult,
    TransferState,
)
from vllm.utils.hashing import sha256
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus


@pytest.fixture(autouse=True)
def _patch_cpu_offload_barrier(monkeypatch):
    monkeypatch.setattr(
        "vllm.v1.kv_offload.cpu.spec._all_workers_barrier", lambda: None
    )


def _group_page_bytes(kv_cfg: KVCacheConfig, group_idx: int = 0) -> int:
    return next(
        iter(kv_cfg.kv_cache_groups[group_idx].kv_cache_specs.values())
    ).page_size_bytes


def _make_kv_config(
    *,
    num_blocks: int = 16,
    block_size: int = 16,
    num_layers: int = 2,
    mla: bool = False,
    include_mamba: bool = False,
) -> KVCacheConfig:
    if mla:
        spec = MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.float16,
        )
    else:
        spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=2,
            head_size=64,
            dtype=torch.float16,
        )
    groups = [
        make_kv_cache_group(
            [f"model.layers.{i}.self_attn" for i in range(num_layers)],
            spec,
        )
    ]
    if include_mamba:
        mamba_spec = MambaSpec(
            shapes=((4, 8), (8, 8)),
            dtypes=(torch.float16, torch.float16),
            block_size=block_size,
        )
        groups.append(make_kv_cache_group(["model.layers.2.mamba"], mamba_spec))
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )


def _make_rd2h_vllm_config(
    *,
    kv_role: str = "kv_consumer",
    kv_load_failure_policy: str = "recompute",
    rd2h_config: dict | None = None,
    extra_config: dict | None = None,
    tp_size: int = 1,
    block_size: int = 16,
    enable_prefix_caching: bool = True,
):
    cfg_extra = dict(extra_config or {})
    if rd2h_config is not None:
        cfg_extra["rd2h"] = True
        cfg_extra["rd2h_config"] = rd2h_config
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role=kv_role,
        block_size=block_size,
        kv_connector_extra_config=cfg_extra,
    )
    vllm_config.kv_transfer_config.kv_load_failure_policy = kv_load_failure_policy
    vllm_config.parallel_config.tensor_parallel_size = tp_size
    vllm_config.parallel_config.world_size = tp_size
    vllm_config.cache_config.enable_prefix_caching = enable_prefix_caching
    return vllm_config


def _make_remote_request(
    req_id: str,
    num_tokens: int,
    *,
    block_size: int = 16,
    token_offset: int = 100,
    transfer_id: str | None = None,
):
    init_none_hash(sha256)
    sampling_params = SamplingParams(max_tokens=16)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    req = Request(
        request_id=req_id,
        prompt_token_ids=[token_offset + i for i in range(num_tokens)],
        sampling_params=sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )
    req.kv_transfer_params = {
        "do_remote_prefill": True,
        "remote_engine_id": "prefill-engine-0",
        "remote_bootstrap_addr": "127.0.0.1:18998",
        "transfer_id": transfer_id or f"xfer-{req_id}",
    }
    return req


class _FakeBlocks:
    def __init__(self, group_block_ids: list[list[int]]):
        self._group_block_ids = group_block_ids

    def get_block_ids(self, group_ids=None):
        if group_ids is None:
            return tuple(self._group_block_ids)
        return tuple(self._group_block_ids[g] for g in group_ids)

    def get_unhashed_block_ids_all_groups(self):
        return tuple(self._group_block_ids)


def _make_scheduler(
    *,
    num_host_chunks: int = 8,
    sync_load_budget_bytes: int = 0,
    defer_timeout_s: float = 30.0,
    fallback_to_d2d: bool = True,
    tp_size: int = 1,
    block_size: int = 16,
    num_layers: int = 2,
    mla: bool = False,
):
    kv_cfg = _make_kv_config(
        num_blocks=32, block_size=block_size, num_layers=num_layers, mla=mla
    )
    page_bytes = _group_page_bytes(kv_cfg)
    per_chunk = max(4096, ((page_bytes * num_layers + 4095) // 4096) * 4096)
    cpu_bytes = per_chunk * num_host_chunks * tp_size
    vllm_cfg = _make_rd2h_vllm_config(
        rd2h_config={
            "cpu_bytes_to_use": cpu_bytes,
            "sync_load_budget_bytes": sync_load_budget_bytes,
            "defer_timeout_s": defer_timeout_s,
            "fallback_to_d2d": fallback_to_d2d,
        },
        tp_size=tp_size,
        block_size=block_size,
    )
    connector = MooncakeConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    assert connector.connector_scheduler is not None
    assert connector.connector_scheduler._rd2h is not None
    return connector, connector.connector_scheduler, connector.connector_scheduler._rd2h


# ---------------------------------------------------------------------------
# 1. Config validation (A6, A7, B7)
# ---------------------------------------------------------------------------


def test_rd2h_config_disabled_for_producer_and_when_unset():
    kv_cfg = _make_kv_config()
    vllm_prod = _make_rd2h_vllm_config(
        kv_role="kv_producer",
        rd2h_config={"cpu_bytes_to_use": 1024 * 1024},
    )
    assert build_rd2h_config(vllm_prod, kv_cfg) is None

    vllm_unset = _make_rd2h_vllm_config(kv_role="kv_consumer")
    assert build_rd2h_config(vllm_unset, kv_cfg) is None


def test_rd2h_config_fails_closed_on_fail_policy_and_bad_params():
    kv_cfg = _make_kv_config()

    # A6: fail policy must be rejected at init.
    vllm_fail = _make_rd2h_vllm_config(
        kv_load_failure_policy="fail",
        rd2h_config={"cpu_bytes_to_use": 1024 * 1024},
    )
    with pytest.raises(ValueError, match="recompute"):
        build_rd2h_config(vllm_fail, kv_cfg)

    # Non-positive cpu_bytes_to_use.
    vllm_zero = _make_rd2h_vllm_config(rd2h_config={"cpu_bytes_to_use": 0})
    with pytest.raises(ValueError, match="cpu_bytes_to_use"):
        build_rd2h_config(vllm_zero, kv_cfg)

    # blocks_per_chunk != 1.
    vllm_bpc = _make_rd2h_vllm_config(
        rd2h_config={"cpu_bytes_to_use": 1024 * 1024, "blocks_per_chunk": 2}
    )
    with pytest.raises(ValueError, match="blocks_per_chunk=1"):
        build_rd2h_config(vllm_bpc, kv_cfg)

    # Non-positive defer_timeout_s.
    vllm_to = _make_rd2h_vllm_config(
        rd2h_config={"cpu_bytes_to_use": 1024 * 1024, "defer_timeout_s": 0}
    )
    with pytest.raises(ValueError, match="defer_timeout_s"):
        build_rd2h_config(vllm_to, kv_cfg)

    # M5: tiny or unaligned host_mr_chunk_bytes rejected at config time.
    vllm_mr = _make_rd2h_vllm_config(
        rd2h_config={"cpu_bytes_to_use": 4 * 1024 * 1024, "host_mr_chunk_bytes": 4096}
    )
    with pytest.raises(ValueError, match="host_mr_chunk_bytes"):
        build_rd2h_config(vllm_mr, kv_cfg)

    # H5: DCP > 1 rejected at config time.
    vllm_dcp = _make_rd2h_vllm_config(rd2h_config={"cpu_bytes_to_use": 4 * 1024 * 1024})
    vllm_dcp.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="context parallelism"):
        build_rd2h_config(vllm_dcp, kv_cfg)


def test_rd2h_config_rejects_non_prefix_cacheable_and_forces_threshold():
    kv_cfg = _make_kv_config()
    vllm_cfg = _make_rd2h_vllm_config(
        rd2h_config={"cpu_bytes_to_use": 4 * 1024 * 1024},
        extra_config={"store_threshold": 5, "max_tracker_size": 1234},
    )
    cfg = build_rd2h_config(vllm_cfg, kv_cfg)
    assert cfg is not None
    spec = build_rd2h_spec(cfg, vllm_cfg, kv_cfg)
    # B7: internal spec forces store_threshold=0 while preserving user keys (M3).
    assert spec.extra_config["store_threshold"] == 0
    assert spec.extra_config["max_tracker_size"] == 1234

    # A7: non-prefix-cacheable transfer group must fail closed.
    with (
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.rd2h."
            "get_offloading_group_ids",
            return_value=(),
        ),
        pytest.raises(ValueError, match="prefix cacheable"),
    ):
        build_rd2h_config(vllm_cfg, kv_cfg)

    # C2: sliding-window transfer group must fail closed (skips/clips blocks).
    swa_layer = SlidingWindowManager.layer_config(
        AttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=64,
            dtype=torch.float16,
        ),
        sliding_window=64,
    )
    swa_cfg = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group(["model.layers.0.self_attn"], swa_layer)],
    )
    with pytest.raises(ValueError, match="full-retention"):
        build_rd2h_config(vllm_cfg, swa_cfg)


# ---------------------------------------------------------------------------
# 2. Full 2-stage RD2H -> H2D byte-exact roundtrip (with partial tail)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_test
def test_rd2h_end_to_end_data_plane_roundtrip_with_partial_tail():
    """Verify P GPU -> D Host SharedOffloadRegion -> D GPU exact byte copy."""
    kv_cfg = _make_kv_config(num_blocks=8, block_size=16, num_layers=2)
    page_bytes = _group_page_bytes(kv_cfg)
    per_chunk = ((page_bytes * 2 + 4095) // 4096) * 4096
    vllm_d = _make_rd2h_vllm_config(
        rd2h_config={"cpu_bytes_to_use": per_chunk * 8},
        block_size=16,
    )
    vllm_p = _make_rd2h_vllm_config(kv_role="kv_producer", block_size=16)

    layer_names = ["model.layers.0.self_attn", "model.layers.1.self_attn"]
    p_caches = {
        name: torch.randint(1, 100, (8, 2, 16, 2, 64), dtype=torch.float16).contiguous()
        for name in layer_names
    }
    d_caches = {
        name: torch.zeros((8, 2, 16, 2, 64), dtype=torch.float16).contiguous()
        for name in layer_names
    }

    # Build a fake TransferBackend on P that actually memcpy's src_ptrs -> dst_ptrs.
    copied_ranges: list[int] = []

    def fake_transfer_arrays(peer, op, src_ptrs, dst_ptrs, lengths):
        for s, d, n in zip(src_ptrs.tolist(), dst_ptrs.tolist(), lengths.tolist()):
            ctypes.memmove(d, s, n)
        copied_ranges.append(len(src_ptrs))
        return BatchTransferResult(
            num_ranges=len(src_ptrs), state=TransferState.COMPLETED
        )

    with (
        mooncake_register_worker(kv_cfg, kv_role="kv_producer", vllm_config=vllm_p) as (
            p_worker,
            _,
        ),
        mooncake_register_worker(kv_cfg, kv_role="kv_consumer", vllm_config=vllm_d) as (
            d_worker,
            _,
        ),
    ):
        p_worker.register_kv_caches(p_caches)
        d_worker.register_kv_caches(d_caches)
        assert d_worker._rd2h is not None
        # B2: host_row_offsets must all be -1 (never promotable).
        assert d_worker._rd2h.host_row_offsets == [-1, -1]
        # B1: host layout id is distinct from GPU layout id.
        assert d_worker._rd2h.host_kv_layout_id != d_worker.kv_layout_id

        # Prompt has 53 tokens: 3 full blocks (0..2) + 5-token partial tail (3).
        # P holds 4 blocks [5, 2, 7, 4]; D asks for [0, 1, 2] -> chunks [1, 3, 0].
        p_blocks = [5, 2, 7, 4]
        host_chunks = [1, 3, 0]
        src_indices = [0, 1, 2]

        rd2h_pull = RD2HPullMeta(
            req_id="req-tail",
            job_id=0,
            transfer_id="tx-tail",
            remote_engine_id="prefill-0",
            remote_bootstrap_addr="127.0.0.1:18998",
            host_block_ids=[host_chunks],
            src_block_indices=[src_indices],
        )
        pull_meta = d_worker._rd2h.to_pull_req_meta(rd2h_pull)
        xfer_meta = d_worker._build_pull_metadata(
            {"req-tail": pull_meta}, include_layout=True, use_host_layout=True
        )
        assert xfer_meta.layout_id == d_worker._rd2h.host_kv_layout_id
        assert xfer_meta.req_src_block_indices == {"req-tail": [src_indices]}

        # Plan on P and execute RDMA WRITE -> D Host SharedOffloadRegion.
        local_regions, remote_regions, err = p_worker._prepare_transfer_regions(
            xfer_meta
        )
        assert err is None
        send_meta = SendBlockMeta(
            p_req_id="p-req-tail",
            transfer_id="tx-tail",
            local_block_ids=[p_blocks],
            ready=asyncio.Event(),
        )
        p_worker.transfer_backend.transfer_sync_arrays = fake_transfer_arrays
        src_ptrs, dst_ptrs, lengths, err_reqs, err_msg = asyncio.run(
            p_worker._build_transfer_params(
                [("req-tail", send_meta)], xfer_meta, local_regions, remote_regions
            )
        )
        assert err_reqs == [] and err_msg is None
        transfer_err = p_worker._send_blocks(
            f"{xfer_meta.remote_hostname}:{xfer_meta.remote_port}",
            src_ptrs,
            dst_ptrs,
            lengths,
        )
        assert transfer_err is None
        assert copied_ranges == [2 * 3]  # 2 layers x 3 blocks

        # Verify stage-2 H2D copies host chunks -> D GPU blocks [2, 6, 1].
        d_gpu_blocks = [2, 6, 1]
        from vllm.v1.kv_offload.base import GPULoadStoreSpec
        from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec

        load_job = SimpleNamespace(
            job_id=10,
            req_id="req-tail",
            src_spec=CPULoadStoreSpec(host_chunks),
            dst_spec=GPULoadStoreSpec(d_gpu_blocks, [3], [0]),
            sync=True,
        )
        d_worker._rd2h.start_load_kv(MooncakeRD2HMetadata(h2d_jobs={10: load_job}))

        # Byte-exact check for blocks 0..2 (ignoring partial tail block 3).
        for name in layer_names:
            for p_blk, d_blk in zip(p_blocks[:3], d_gpu_blocks):
                assert torch.equal(p_caches[name][p_blk], d_caches[name][d_blk])
            # Unwritten blocks stay zero.
            assert torch.all(d_caches[name][0] == 0)

        d_worker.shutdown()
        p_worker.shutdown()


# ---------------------------------------------------------------------------
# 3. Warm host cache reuse + P immediate release
# ---------------------------------------------------------------------------


def test_rd2h_warm_host_hit_reuses_cache_and_releases_prefiller():
    connector, sched, rd2h = _make_scheduler(num_host_chunks=8)
    req1 = _make_remote_request("r1", num_tokens=53, token_offset=10)
    # Stage 1: R1 misses host -> reserves 3 chunks (0..2), defers (None, False).
    assert connector.get_num_new_matched_tokens(req1, 0) == (None, False)
    meta = connector.build_connector_meta(MagicMock())
    assert "prefill-engine-0" in meta.rd2h.pulls
    pull = meta.rd2h.pulls["prefill-engine-0"]["r1"]
    assert pull.src_block_indices == [[0, 1, 2]]
    assert len(pull.host_block_ids[0]) == 3

    # Settle RD2H job -> chunks become HIT in CPUOffloadingManager.
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=MooncakeRD2HWorkerMetadata(
                completed_rd2h_jobs={pull.job_id: (1, True)}
            )
        )
    )
    # Stage 2 for R1: 48 tokens (3 blocks) HIT, async H2D.
    assert connector.get_num_new_matched_tokens(req1, 0) == (48, True)
    connector.update_state_after_alloc(req1, _FakeBlocks([[1, 2, 3, 4]]), 48)
    meta2 = connector.build_connector_meta(MagicMock())
    assert len(meta2.rd2h.h2d_jobs) == 1
    h2d_job_id = next(iter(meta2.rd2h.h2d_jobs))
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=MooncakeRD2HWorkerMetadata(
                completed_h2d_jobs={h2d_job_id: (1, True)}
            )
        )
    )

    # Request 2 with identical prefix arrives with do_remote_prefill=True:
    # hits warm host cache, emits NO RD2H pull, and releases P via empty pull.
    req2 = _make_remote_request("r2", num_tokens=53, token_offset=10)
    assert connector.get_num_new_matched_tokens(req2, 0) == (48, True)
    meta3 = connector.build_connector_meta(MagicMock())
    assert not meta3.rd2h.pulls
    # Empty release pull scheduled for P!
    assert "prefill-engine-0" in meta3.reqs_to_recv
    assert meta3.reqs_to_recv["prefill-engine-0"]["r2"].local_block_ids == []


# ---------------------------------------------------------------------------
# 4. Concurrent duplicate-prefix requests (success & failure recovery)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("r1_succeeds", [True, False])
def test_rd2h_concurrent_duplicate_prefix_dedup_and_recovery(r1_succeeds):
    connector, _, rd2h = _make_scheduler(num_host_chunks=8)
    r1 = _make_remote_request("r1", num_tokens=36, token_offset=77)
    r2 = _make_remote_request("r2", num_tokens=36, token_offset=77)

    # R1 reserves 2 chunks -> RD2H in-flight.
    assert connector.get_num_new_matched_tokens(r1, 0) == (None, False)
    meta1 = connector.build_connector_meta(MagicMock())
    job1 = meta1.rd2h.pulls["prefill-engine-0"]["r1"].job_id

    # R2 sees HIT_PENDING -> defers with NO second RD2H pull.
    assert connector.get_num_new_matched_tokens(r2, 0) == (None, False)
    meta2 = connector.build_connector_meta(MagicMock())
    assert not meta2.rd2h.pulls

    # Settle R1 RD2H.
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=MooncakeRD2HWorkerMetadata(
                completed_rd2h_jobs={job1: (1, r1_succeeds)}
            )
        )
    )

    if r1_succeeds:
        # R2 now sees warm host HIT and releases P without RDMA.
        assert connector.get_num_new_matched_tokens(r2, 0) == (32, True)
        meta3 = connector.build_connector_meta(MagicMock())
        assert not meta3.rd2h.pulls
        assert "r2" in meta3.reqs_to_recv["prefill-engine-0"]
    else:
        # R1 failed -> local recompute (0, False); chunks freed for R2 RD2H.
        assert connector.get_num_new_matched_tokens(r1, 0) == (0, False)
        assert connector.get_num_new_matched_tokens(r2, 0) == (None, False)
        meta3 = connector.build_connector_meta(MagicMock())
        assert "r2" in meta3.rd2h.pulls["prefill-engine-0"]


# ---------------------------------------------------------------------------
# 5. A1/A2 isolation: RD2H never leaks into finished_recving / invalid_block_ids
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fail_pull", [False, True])
def test_rd2h_pull_never_leaks_to_finished_or_failed_recving(fail_pull):
    kv_cfg = _make_kv_config(num_blocks=8)
    vllm_d = _make_rd2h_vllm_config(rd2h_config={"cpu_bytes_to_use": 4 * 1024 * 1024})
    with mooncake_register_worker(
        kv_cfg, kv_role="kv_consumer", vllm_config=vllm_d
    ) as (
        worker,
        _,
    ):
        assert worker._rd2h is not None
        pull = PullReqMeta(
            d_req_id="r-iso",
            transfer_id="tx-iso",
            local_block_ids=[[0, 1]],
            remote_engine_id="p0",
            remote_bootstrap_addr="127.0.0.1:1",
            rd2h_job_id=42,
            src_block_indices=[[0, 1]],
        )
        pull.pull_tasks_count = 1
        if fail_pull:
            worker._handle_failed_recv(
                {"r-iso": pull}, ["r-iso"], "simulated rdma error"
            )
        else:
            worker._complete_pull_task(pull)

        res = worker.get_transfer_results()
        assert res.finished_recving == set()
        assert res.failed_recving == set()
        assert worker.get_block_ids_with_load_errors() == set()

        wmeta = worker.build_connector_worker_meta()
        assert isinstance(wmeta, MooncakeRD2HWorkerMetadata)
        assert wmeta.completed_rd2h_jobs == {42: (1, not fail_pull)}
        worker.shutdown()


# ---------------------------------------------------------------------------
# 6. A3 reset_cache fence
# ---------------------------------------------------------------------------


def test_rd2h_reset_cache_refuses_while_inflight_and_succeeds_when_quiescent():
    connector, _, rd2h = _make_scheduler(num_host_chunks=8)
    req = _make_remote_request("r-reset", num_tokens=36, token_offset=11)
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    assert connector.has_pending_push_work()
    # Refuses while pull is pending.
    assert connector.reset_cache() is False
    meta = connector.build_connector_meta(MagicMock())
    job_id = meta.rd2h.pulls["prefill-engine-0"]["r-reset"].job_id
    # Still refuses while RD2H is in-flight.
    assert connector.reset_cache() is False

    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=MooncakeRD2HWorkerMetadata(
                completed_rd2h_jobs={job_id: (1, True)}
            )
        )
    )
    assert not connector.has_pending_push_work()
    assert connector.reset_cache() is True
    # After reset, host cache is empty.
    assert rd2h.manager.get_num_available_chunks() == rd2h.spec.num_chunks


# ---------------------------------------------------------------------------
# 7. A4 partial prepare_store rollback & oversized D2D fallback
# ---------------------------------------------------------------------------


def test_rd2h_partial_prepare_store_rolls_back_without_leaking_chunks():
    connector, _, rd2h = _make_scheduler(num_host_chunks=4)
    avail_before = rd2h.manager.get_num_available_chunks()
    req = _make_remote_request("r-partial", num_tokens=50, token_offset=20)

    # Simulate partial prepare_store by wrapping prepare_store to cap keys_to_store.
    orig_prepare = rd2h.manager.prepare_store

    def partial_prepare(keys, ctx, trigger):
        out = orig_prepare(keys[:1], ctx, trigger=trigger)
        assert out is not None
        out.keys_to_retry = list(keys[1:])
        return out

    with patch.object(rd2h.manager, "prepare_store", side_effect=partial_prepare):
        assert connector.get_num_new_matched_tokens(req, 0) == (None, False)

    # Must have rolled back immediately -> zero write-pending leak!
    assert rd2h.manager.get_num_available_chunks() == avail_before
    assert not rd2h.has_pending_push_work()


def test_rd2h_oversized_prompt_falls_back_to_d2d():
    connector, _, rd2h = _make_scheduler(num_host_chunks=2, fallback_to_d2d=True)
    # Needs 4 full blocks > 2 host chunks -> falls back seamlessly to D2D.
    req = _make_remote_request("r-big", num_tokens=68, token_offset=30)
    toks, load_async = connector.get_num_new_matched_tokens(req, 0)
    assert toks == 68 and load_async is True
    # H1: finishing a D2D-fallback request must clean up _states & manager ctx.
    connector.request_finished_all_groups(req, ([],))
    assert "r-big" not in rd2h._states


def test_rd2h_incomplete_transfer_params_declines_without_crashing():
    connector, _, rd2h = _make_scheduler(num_host_chunks=8, fallback_to_d2d=False)
    avail_before = rd2h.manager.get_num_available_chunks()
    req = _make_remote_request("r-bad-params", num_tokens=36, token_offset=31)
    assert req.kv_transfer_params is not None
    del req.kv_transfer_params["transfer_id"]
    # H2: must decline cleanly without KeyError or chunk leak.
    assert connector.get_num_new_matched_tokens(req, 0) == (0, False)
    assert rd2h.manager.get_num_available_chunks() == avail_before


def test_rd2h_eviction_before_alloc_recovers_without_crashing():
    connector, _, rd2h = _make_scheduler(num_host_chunks=8)
    req = _make_remote_request("r-evict", num_tokens=36, token_offset=33)
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    job_id = (
        connector.build_connector_meta(MagicMock())
        .rd2h.pulls["prefill-engine-0"]["r-evict"]
        .job_id
    )
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=MooncakeRD2HWorkerMetadata(
                completed_rd2h_jobs={job_id: (1, True)}
            )
        )
    )
    assert connector.get_num_new_matched_tokens(req, 0) == (32, True)
    # Simulate an eviction race before update_state_after_alloc.
    rd2h.manager.reset_cache()
    # C4: must not crash; emits failed_load_reqs so scheduler recomputes.
    connector.update_state_after_alloc(req, _FakeBlocks([[1, 2, 3]]), 32)
    meta = connector.build_connector_meta(MagicMock())
    assert "r-evict" in meta.rd2h.failed_load_reqs
    assert not meta.rd2h.h2d_jobs


# ---------------------------------------------------------------------------
# 8. A5 sync H2D guard
# ---------------------------------------------------------------------------


def test_rd2h_sync_h2d_leaves_at_least_one_token_to_compute():
    connector, _, _ = _make_scheduler(
        num_host_chunks=8, sync_load_budget_bytes=1024 * 1024 * 1024
    )
    # Prompt len 33 -> 2 full blocks = 32 (< 33, leaves 1 token -> sync=True).
    r1 = _make_remote_request("r-sync", num_tokens=33, token_offset=50)
    assert connector.get_num_new_matched_tokens(r1, 0) == (None, False)
    job_id = (
        connector.build_connector_meta(MagicMock())
        .rd2h.pulls["prefill-engine-0"]["r-sync"]
        .job_id
    )
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=MooncakeRD2HWorkerMetadata(
                completed_rd2h_jobs={job_id: (1, True)}
            )
        )
    )
    # load_async=False means expedited sync load!
    assert connector.get_num_new_matched_tokens(r1, 0) == (32, False)

    # Prompt length exactly 32 -> 2 full blocks = 32 == num_tokens -> MUST NOT sync!
    r2 = _make_remote_request("r-exact", num_tokens=32, token_offset=50)
    assert connector.get_num_new_matched_tokens(r2, 0) == (32, True)


# ---------------------------------------------------------------------------
# 9. B1 dual layout_id ack isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rd2h_dual_layout_id_ack_isolation():
    kv_cfg = _make_kv_config(num_blocks=8)
    vllm_d = _make_rd2h_vllm_config(rd2h_config={"cpu_bytes_to_use": 4 * 1024 * 1024})
    layer_names = ["model.layers.0.self_attn", "model.layers.1.self_attn"]
    caches = {
        n: torch.zeros((8, 2, 16, 2, 64), dtype=torch.float16) for n in layer_names
    }
    with mooncake_register_worker(
        kv_cfg, kv_role="kv_consumer", vllm_config=vllm_d
    ) as (
        worker,
        _,
    ):
        worker.register_kv_caches(caches)
        assert worker._rd2h is not None
        gpu_id = worker.kv_layout_id
        host_id = worker._rd2h.host_kv_layout_id
        assert gpu_id != host_id

        # Ack GPU layout for peer; host pull must still include host layout!
        worker._acked_layout_peers.add("tcp://peer:1234")
        assert "tcp://peer:1234" not in worker._rd2h.acked_layout_peers

        sent: list[MooncakeXferMetadata] = []
        mock_sock = MagicMock()
        mock_sock.send = AsyncMock(
            side_effect=lambda payload: sent.append(
                worker._xfer_meta_decoder.decode(payload)
            )
        )
        reply = worker._encoder.encode(
            MooncakeXferResponse(
                status=MooncakeXferResponseStatus.FINISH,
                ok_reqs=["r-host"],
                err_reqs=[],
                layout_id=host_id,
            )
        )

        @contextlib.contextmanager
        def fake_zmq_socket(*args, **kwargs):
            yield mock_sock

        @contextlib.contextmanager
        def fake_monitor(sock):
            yield None

        with (
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.mooncake."
                "mooncake_connector.make_zmq_socket",
                side_effect=fake_zmq_socket,
            ),
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.mooncake."
                "mooncake_connector._lost_peer_monitor",
                side_effect=fake_monitor,
            ),
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.mooncake."
                "mooncake_connector._recv_unless_lost",
                AsyncMock(return_value=reply),
            ),
        ):
            pull = PullReqMeta(
                d_req_id="r-host",
                transfer_id="tx-h",
                local_block_ids=[[0]],
                remote_engine_id="p0",
                remote_bootstrap_addr="127.0.0.1:1",
                rd2h_job_id=7,
                src_block_indices=[[0]],
            )
            pull.pull_tasks_count = 1
            await worker.receive_kv_from_single_worker(
                "tcp://peer:1234", {"r-host": pull}, use_host_layout=True
            )
        assert len(sent) == 1
        assert sent[0].layout_id == host_id
        assert sent[0].kv_caches_base_addr == worker._rd2h.host_base_addrs
        assert "tcp://peer:1234" in worker._rd2h.acked_layout_peers
        worker.shutdown()


# ---------------------------------------------------------------------------
# 10. B2/B3 P-side _pair_rd2h_blocks (sparse, Mamba NULL_BLOCK_ID, OOB)
# ---------------------------------------------------------------------------


def test_pair_rd2h_blocks_handles_null_host_zero_and_bounds():
    kv_cfg = _make_kv_config(num_blocks=8, include_mamba=True)
    vllm_p = _make_rd2h_vllm_config(kv_role="kv_producer")
    with mooncake_register_worker(
        kv_cfg, kv_role="kv_producer", vllm_config=vllm_p
    ) as (
        worker,
        _,
    ):
        # C1: host chunk id 0 is valid (never treated as NULL_BLOCK_ID), even
        # in a Mamba group!
        local_ids = [[10, 11, 12, 13], [4, 5, 6, 7]]
        host_ids = [[0, 2], [0, 3]]
        src_indices = [[0, 2], [1, 3]]
        paired_local, paired_host = worker._pair_rd2h_blocks(
            local_ids, host_ids, src_indices, remote_block_sizes=[16, 16]
        )
        assert paired_local[0] == [10, 12] and paired_host[0] == [0, 2]
        assert paired_local[1] == [5, 7] and paired_host[1] == [0, 3]

        # C2: skipped/null producer block rejected across ALL groups.
        with pytest.raises(ValueError, match="skipped producer block"):
            worker._pair_rd2h_blocks(
                [[NULL_BLOCK_ID, 11], [4, 5]], [[0], []], [[0], []]
            )
        with pytest.raises(ValueError, match="skipped producer block"):
            worker._pair_rd2h_blocks(
                [[10, 11], [NULL_BLOCK_ID, 5]], [[], [0]], [[], [0]]
            )

        # C1: negative host chunk id rejected.
        with pytest.raises(ValueError, match="host chunk id out of range"):
            worker._pair_rd2h_blocks(local_ids, [[-1], []], [[0], []])

        # H5: mismatched producer/consumer block sizes rejected.
        with pytest.raises(ValueError, match="block size mismatch"):
            worker._pair_rd2h_blocks(
                local_ids, host_ids, src_indices, remote_block_sizes=[32, 16]
            )

        with pytest.raises(ValueError, match="out of range"):
            worker._pair_rd2h_blocks(local_ids, [[0], []], [[99], []])
        with pytest.raises(ValueError, match="count mismatch"):
            worker._pair_rd2h_blocks(local_ids, [[0, 1], []], [[0], []])
        worker.shutdown()


# ---------------------------------------------------------------------------
# 11. B4 abort during in-flight RD2H
# ---------------------------------------------------------------------------


def test_rd2h_abort_while_inflight_keeps_chunks_pinned_without_duplicate_pull():
    connector, _, rd2h = _make_scheduler(num_host_chunks=8)
    req = _make_remote_request("r-abort", num_tokens=36, token_offset=88)
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    meta1 = connector.build_connector_meta(MagicMock())
    job_id = meta1.rd2h.pulls["prefill-engine-0"]["r-abort"].job_id
    avail_while_inflight = rd2h.manager.get_num_available_chunks()

    # Client aborts while RD2H is in-flight.
    req.status = RequestStatus.FINISHED_ABORTED
    delay, _ = connector.request_finished_all_groups(req, ([],))
    assert delay is False
    # Must NOT emit a duplicate empty pull with the same transfer_id.
    meta2 = connector.build_connector_meta(MagicMock())
    assert not meta2.reqs_to_recv
    # Chunks remain pinned (write-pending) until worker completes!
    assert rd2h.manager.get_num_available_chunks() == avail_while_inflight
    assert connector.has_pending_push_work()

    # Worker reports completion -> job settles, chunks committed & evictable.
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=MooncakeRD2HWorkerMetadata(
                completed_rd2h_jobs={job_id: (1, True)}
            )
        )
    )
    assert not connector.has_pending_push_work()
    assert rd2h.manager.get_num_available_chunks() == rd2h.spec.num_chunks


# ---------------------------------------------------------------------------
# 12. B5 defer_timeout_s bounds wait and falls back cleanly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fallback_to_d2d", [True, False])
def test_rd2h_defer_timeout_falls_back_cleanly(fallback_to_d2d):
    connector, _, rd2h = _make_scheduler(
        num_host_chunks=8, defer_timeout_s=0.05, fallback_to_d2d=fallback_to_d2d
    )
    r1 = _make_remote_request("r1", num_tokens=36, token_offset=99)
    r2 = _make_remote_request("r2", num_tokens=36, token_offset=99)

    assert connector.get_num_new_matched_tokens(r1, 0) == (None, False)
    assert connector.get_num_new_matched_tokens(r2, 0) == (None, False)

    # Advance past defer_timeout_s while r1 is still pending.
    rd2h._states["r2"].defer_start = time.monotonic() - 1.0
    toks, load_async = connector.get_num_new_matched_tokens(r2, 0)
    if fallback_to_d2d:
        assert toks == 36 and load_async is True
    else:
        assert (toks, load_async) == (0, False)
        meta = connector.build_connector_meta(MagicMock())
        assert "r2" in meta.reqs_to_recv["prefill-engine-0"]


# ---------------------------------------------------------------------------
# 13. B9 sleep/wake preserves host MRs; shutdown unregisters before unmap
# ---------------------------------------------------------------------------


def test_rd2h_sleep_keeps_host_mr_and_shutdown_unregisters_before_unmap():
    kv_cfg = _make_kv_config(num_blocks=8)
    vllm_d = _make_rd2h_vllm_config(rd2h_config={"cpu_bytes_to_use": 4 * 1024 * 1024})
    layer_names = ["model.layers.0.self_attn", "model.layers.1.self_attn"]
    caches = {
        n: torch.zeros((8, 2, 16, 2, 64), dtype=torch.float16) for n in layer_names
    }
    with mooncake_register_worker(
        kv_cfg, kv_role="kv_consumer", vllm_config=vllm_d
    ) as (
        worker,
        _,
    ):
        worker.register_kv_caches(caches)
        assert worker._rd2h is not None
        assert len(worker._rd2h._registered_host_regions) >= 1

        events: list[str] = []
        orig_unreg = worker.transfer_backend.unregister_regions
        orig_offload_shutdown = worker._rd2h._offload_worker.shutdown

        def record_unreg(regions):
            events.append(f"unreg:{len(regions)}")
            return orig_unreg(regions)

        def record_offload_shutdown():
            events.append("offload_shutdown")
            return orig_offload_shutdown()

        worker.transfer_backend.unregister_regions = record_unreg
        worker._rd2h._offload_worker.shutdown = record_offload_shutdown

        # Sleep / wake touches GPU MRs only, leaving host regions intact.
        worker.unregister_kv_caches()
        assert len(worker._rd2h._registered_host_regions) >= 1
        assert "offload_shutdown" not in events

        # C3: Shutdown stops receiver_loop before unregistering host MRs,
        # which runs strictly before offload_worker.shutdown().
        events.clear()
        with (
            patch.object(worker.receiver_loop, "is_running", return_value=True),
            patch.object(
                worker.receiver_loop,
                "call_soon_threadsafe",
                side_effect=lambda fn, *a: events.append("receiver_stop"),
            ),
            patch.object(
                worker._mooncake_receiver_t,
                "join",
                side_effect=lambda *a, **kw: events.append("receiver_joined"),
            ),
        ):
            worker.shutdown()
        assert events.index("receiver_stop") < events.index("receiver_joined")
        assert events.index("receiver_joined") < events.index("unreg:1")
        assert events.index("unreg:1") < events.index("offload_shutdown")


# ---------------------------------------------------------------------------
# 14. B11 multi-rank completion barrier & MLA replicated leader/non-leader
# ---------------------------------------------------------------------------


def test_rd2h_multirank_barrier_waits_for_all_workers_and_mla_non_leader():
    connector, _, rd2h = _make_scheduler(num_host_chunks=8, tp_size=2, mla=True)
    req = _make_remote_request("r-tp2", num_tokens=36, token_offset=123)
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    job_id = (
        connector.build_connector_meta(MagicMock())
        .rd2h.pulls["prefill-engine-0"]["r-tp2"]
        .job_id
    )

    # Worker metadata aggregation across rank 0 and rank 1.
    m0 = MooncakeRD2HWorkerMetadata(completed_rd2h_jobs={job_id: (1, True)})
    m1 = MooncakeRD2HWorkerMetadata(completed_rd2h_jobs={job_id: (1, False)})
    agg = m0.aggregate(m1)
    assert agg.completed_rd2h_jobs == {job_id: (2, False)}

    # Only 1 worker reporting must NOT settle the job yet!
    connector.update_connector_output(KVConnectorOutput(kv_connector_worker_meta=m0))
    assert job_id in rd2h._rd2h_jobs
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)

    # Second worker reports -> now settles!
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=MooncakeRD2HWorkerMetadata(
                completed_rd2h_jobs={job_id: (1, True)}
            )
        )
    )
    assert job_id not in rd2h._rd2h_jobs
    assert connector.get_num_new_matched_tokens(req, 0) == (32, True)

    # Non-leader MLA worker must emit empty host_block_ids AND empty src_block_indices.
    kv_cfg = _make_kv_config(num_blocks=8, mla=True)
    vllm_d = _make_rd2h_vllm_config(
        rd2h_config={"cpu_bytes_to_use": 4 * 1024 * 1024}, tp_size=2
    )
    with mooncake_register_worker(
        kv_cfg, kv_role="kv_consumer", vllm_config=vllm_d, tp_size=2, tp_rank=1
    ) as (worker, _):
        assert worker._rd2h is not None
        worker._rd2h._is_host_writer = False
        pull = RD2HPullMeta(
            req_id="r-nl",
            job_id=9,
            transfer_id="tx-nl",
            remote_engine_id="p0",
            remote_bootstrap_addr="127.0.0.1:1",
            host_block_ids=[[0, 1]],
            src_block_indices=[[0, 1]],
        )
        pm = worker._rd2h.to_pull_req_meta(pull)
        assert pm.local_block_ids == [[]]
        assert pm.src_block_indices == [[]]
        worker.shutdown()


# ---------------------------------------------------------------------------
# 15. Preemption recovery reloads from warm host cache
# ---------------------------------------------------------------------------


def test_rd2h_preempted_request_reloads_from_warm_host_cache():
    connector, _, _ = _make_scheduler(num_host_chunks=8)
    req = _make_remote_request("r-preempt", num_tokens=53, token_offset=42)
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    job_id = (
        connector.build_connector_meta(MagicMock())
        .rd2h.pulls["prefill-engine-0"]["r-preempt"]
        .job_id
    )
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=MooncakeRD2HWorkerMetadata(
                completed_rd2h_jobs={job_id: (1, True)}
            )
        )
    )
    assert connector.get_num_new_matched_tokens(req, 0) == (48, True)
    connector.update_state_after_alloc(req, _FakeBlocks([[1, 2, 3, 4]]), 48)
    h2d_id = next(iter(connector.build_connector_meta(MagicMock()).rd2h.h2d_jobs))
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=MooncakeRD2HWorkerMetadata(
                completed_h2d_jobs={h2d_id: (1, True)}
            )
        )
    )

    # Preemption: scheduler resets num_computed_tokens=0 and re-queries.
    assert connector.get_num_new_matched_tokens(req, 0) == (48, True)
    connector.update_state_after_alloc(req, _FakeBlocks([[5, 6, 7, 8]]), 48)
    meta_reload = connector.build_connector_meta(MagicMock())
    assert len(meta_reload.rd2h.h2d_jobs) == 1


def test_rd2h_defer_resets_and_skips_redundant_walks_until_cache_changes():
    connector, _, rd2h = _make_scheduler(num_host_chunks=8, defer_timeout_s=30.0)
    r1 = _make_remote_request("r1", num_tokens=64, token_offset=140)
    r2 = _make_remote_request("r2", num_tokens=64, token_offset=140)
    assert connector.get_num_new_matched_tokens(r1, 0) == (None, False)
    job_id = (
        connector.build_connector_meta(MagicMock())
        .rd2h.pulls["prefill-engine-0"]["r1"]
        .job_id
    )
    # First deferral walks and records deferred_gen.
    assert connector.get_num_new_matched_tokens(r2, 0) == (None, False)
    assert rd2h._states["r2"].defer_start is not None
    # M7: second step with unchanged cache skips manager.lookup().
    with patch.object(
        rd2h.manager, "lookup", side_effect=AssertionError("should skip lookup")
    ):
        assert connector.get_num_new_matched_tokens(r2, 0) == (None, False)
    # Once r1 settles, _cache_gen advances -> r2 re-walks, hits host, and
    # H6 clears defer_start.
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=MooncakeRD2HWorkerMetadata(
                completed_rd2h_jobs={job_id: (1, True)}
            )
        )
    )
    assert connector.get_num_new_matched_tokens(r2, 0) == (64, True)
    assert rd2h._states["r2"].defer_start is None


def test_rd2h_sync_wait_preserves_concurrent_async_h2d_completions():
    kv_cfg = _make_kv_config(num_blocks=8)
    vllm_d = _make_rd2h_vllm_config(
        rd2h_config={
            "cpu_bytes_to_use": 4 * 1024 * 1024,
            "sync_load_budget_bytes": 1024 * 1024 * 1024,
        }
    )
    layer_names = ["model.layers.0.self_attn", "model.layers.1.self_attn"]
    caches = {
        n: torch.zeros((8, 2, 16, 2, 64), dtype=torch.float16) for n in layer_names
    }
    with mooncake_register_worker(
        kv_cfg, kv_role="kv_consumer", vllm_config=vllm_d
    ) as (worker, _):
        worker.register_kv_caches(caches)
        assert worker._rd2h is not None
        from vllm.v1.kv_offload.base import GPULoadStoreSpec
        from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec

        # Submit an async H2D job and a sync H2D job in the same batch.
        async_job = SimpleNamespace(
            job_id=100,
            req_id="r-async",
            src_spec=CPULoadStoreSpec([0]),
            dst_spec=GPULoadStoreSpec([1], [1], [0]),
            sync=False,
        )
        sync_job = SimpleNamespace(
            job_id=101,
            req_id="r-sync",
            src_spec=CPULoadStoreSpec([1]),
            dst_spec=GPULoadStoreSpec([2], [1], [0]),
            sync=True,
        )
        worker._rd2h.start_load_kv(
            MooncakeRD2HMetadata(h2d_jobs={100: async_job, 101: sync_job})
        )
        # Even if async_job finished during wait({101}), take_h2d_results must
        # still report r-async so the scheduler never deadlocks!
        worker._rd2h._offload_worker.wait({100})
        res = worker.get_transfer_results()
        assert "r-async" in res.finished_recving
        assert res.failed_recving == set()
        worker.shutdown()
