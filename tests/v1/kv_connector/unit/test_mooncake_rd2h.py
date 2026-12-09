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
from vllm.v1.kv_offload.base import GPULoadStoreSpec
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus

_ENGINE_ID = "prefill-engine-0"
_LAYER_NAMES = ("model.layers.0.self_attn", "model.layers.1.self_attn")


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
            [f"model.layers.{i}.self_attn" for i in range(num_layers)], spec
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
        num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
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
        "remote_engine_id": _ENGINE_ID,
        "remote_bootstrap_addr": "127.0.0.1:18998",
        "transfer_id": transfer_id or f"xfer-{req_id}",
    }
    return req


def _make_kv_caches(
    num_blocks: int = 8, *, random: bool = False
) -> dict[str, torch.Tensor]:
    shape = (num_blocks, 2, 16, 2, 64)
    if random:
        return {
            name: torch.randint(1, 100, shape, dtype=torch.float16).contiguous()
            for name in _LAYER_NAMES
        }
    return {
        name: torch.zeros(shape, dtype=torch.float16).contiguous()
        for name in _LAYER_NAMES
    }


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
    vllm_cfg = _make_rd2h_vllm_config(
        rd2h_config={
            "cpu_bytes_to_use": per_chunk * num_host_chunks * tp_size,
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


def _pull_job_id(connector: MooncakeConnector, req_id: str) -> int:
    meta = connector.build_connector_meta(MagicMock())
    return meta.rd2h.pulls[_ENGINE_ID][req_id].job_id


def _settle_rd2h(
    connector: MooncakeConnector, job_id: int, *, count: int = 1, ok: bool = True
) -> None:
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=MooncakeRD2HWorkerMetadata(
                completed_rd2h_jobs={job_id: (count, ok)}
            )
        )
    )


def _settle_h2d(
    connector: MooncakeConnector, job_id: int, *, count: int = 1, ok: bool = True
) -> None:
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=MooncakeRD2HWorkerMetadata(
                completed_h2d_jobs={job_id: (count, ok)}
            )
        )
    )


def test_rd2h_config_disabled_for_producer_and_when_unset():
    kv_cfg = _make_kv_config()
    vllm_prod = _make_rd2h_vllm_config(
        kv_role="kv_producer",
        rd2h_config={"cpu_bytes_to_use": 1024 * 1024},
    )
    assert build_rd2h_config(vllm_prod, kv_cfg) is None
    assert build_rd2h_config(_make_rd2h_vllm_config(), kv_cfg) is None


@pytest.mark.parametrize(
    ("kwargs", "dcp", "match"),
    [
        (
            {
                "kv_load_failure_policy": "fail",
                "rd2h_config": {"cpu_bytes_to_use": 1024 * 1024},
            },
            1,
            "recompute",
        ),
        ({"rd2h_config": {"cpu_bytes_to_use": 0}}, 1, "cpu_bytes_to_use"),
        (
            {"rd2h_config": {"cpu_bytes_to_use": 1024 * 1024, "blocks_per_chunk": 2}},
            1,
            "blocks_per_chunk=1",
        ),
        (
            {"rd2h_config": {"cpu_bytes_to_use": 1024 * 1024, "defer_timeout_s": 0}},
            1,
            "defer_timeout_s",
        ),
        (
            {
                "rd2h_config": {
                    "cpu_bytes_to_use": 4 * 1024 * 1024,
                    "host_mr_chunk_bytes": 4096,
                }
            },
            1,
            "host_mr_chunk_bytes",
        ),
        (
            {
                "rd2h_config": {"cpu_bytes_to_use": 4 * 1024 * 1024},
                "extra_config": {"transfer_mode": "layerwise"},
            },
            1,
            "layerwise",
        ),
        (
            {
                "rd2h_config": {"cpu_bytes_to_use": 4 * 1024 * 1024},
                "extra_config": {"canonical_layout": True},
            },
            1,
            "canonical_layout",
        ),
        (
            {"rd2h_config": {"cpu_bytes_to_use": 4 * 1024 * 1024}},
            2,
            "context parallelism",
        ),
    ],
)
def test_rd2h_config_fails_closed_on_bad_params(kwargs, dcp, match):
    kv_cfg = _make_kv_config()
    vllm_cfg = _make_rd2h_vllm_config(**kwargs)
    vllm_cfg.parallel_config.decode_context_parallel_size = dcp
    with pytest.raises(ValueError, match=match):
        build_rd2h_config(vllm_cfg, kv_cfg)


def test_rd2h_config_rejects_non_prefix_cacheable_and_forces_threshold():
    kv_cfg = _make_kv_config()
    vllm_cfg = _make_rd2h_vllm_config(
        rd2h_config={"cpu_bytes_to_use": 4 * 1024 * 1024},
        extra_config={
            "store_threshold": 5,
            "max_tracker_size": 1234,
            "async_init": True,
        },
    )
    cfg = build_rd2h_config(vllm_cfg, kv_cfg)
    assert cfg is not None
    spec = build_rd2h_spec(cfg, vllm_cfg, kv_cfg)
    assert spec.extra_config["store_threshold"] == 0
    assert spec.extra_config["max_tracker_size"] == 1234
    assert spec.extra_config["async_init"] is False

    with (
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.rd2h."
            "get_offloading_group_ids",
            return_value=(),
        ),
        pytest.raises(ValueError, match="prefix cacheable"),
    ):
        build_rd2h_config(vllm_cfg, kv_cfg)

    swa_layer = SlidingWindowManager.layer_config(
        AttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.float16),
        sliding_window=64,
    )
    swa_cfg = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group(["model.layers.0.self_attn"], swa_layer)],
    )
    with pytest.raises(ValueError, match="full-retention"):
        build_rd2h_config(vllm_cfg, swa_cfg)


@pytest.mark.cpu_test
def test_rd2h_end_to_end_data_plane_roundtrip_with_partial_tail():
    """Verify P GPU -> D Host SharedOffloadRegion -> D GPU exact byte copy."""
    kv_cfg = _make_kv_config(num_blocks=8, block_size=16, num_layers=2)
    per_chunk = ((_group_page_bytes(kv_cfg) * 2 + 4095) // 4096) * 4096
    vllm_d = _make_rd2h_vllm_config(
        rd2h_config={"cpu_bytes_to_use": per_chunk * 8}, block_size=16
    )
    vllm_p = _make_rd2h_vllm_config(kv_role="kv_producer", block_size=16)

    p_caches = _make_kv_caches(8, random=True)
    d_caches = _make_kv_caches(8, random=False)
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
        assert d_worker._rd2h.host_layout_fields()["registered_row_offsets"] == [-1, -1]
        assert d_worker._rd2h.host_kv_layout_id != d_worker.kv_layout_id

        # 53-token prompt: 3 full blocks (0..2) + 5-token partial tail (3).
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
        assert (
            p_worker._send_blocks(
                f"{xfer_meta.remote_hostname}:{xfer_meta.remote_port}",
                src_ptrs,
                dst_ptrs,
                lengths,
            )
            is None
        )
        assert copied_ranges == [2 * 3]

        d_gpu_blocks = [2, 6, 1]
        load_job = SimpleNamespace(
            job_id=10,
            req_id="req-tail",
            src_spec=CPULoadStoreSpec(host_chunks),
            dst_spec=GPULoadStoreSpec(d_gpu_blocks, [3], [0]),
            sync=True,
        )
        d_worker._rd2h.start_load_kv(MooncakeRD2HMetadata(h2d_jobs={10: load_job}))

        for name in _LAYER_NAMES:
            for p_blk, d_blk in zip(p_blocks[:3], d_gpu_blocks):
                assert torch.equal(p_caches[name][p_blk], d_caches[name][d_blk])
            assert torch.all(d_caches[name][0] == 0)

        d_worker.shutdown()
        p_worker.shutdown()


def test_rd2h_warm_host_hit_reuses_cache_and_releases_prefiller():
    connector, _, _ = _make_scheduler(num_host_chunks=8)
    req1 = _make_remote_request("r1", num_tokens=53, token_offset=10)
    assert connector.get_num_new_matched_tokens(req1, 0) == (None, False)
    meta = connector.build_connector_meta(MagicMock())
    pull = meta.rd2h.pulls[_ENGINE_ID]["r1"]
    assert pull.src_block_indices == [[0, 1, 2]]
    assert len(pull.host_block_ids[0]) == 3

    _settle_rd2h(connector, pull.job_id)
    assert connector.get_num_new_matched_tokens(req1, 0) == (48, True)
    connector.update_state_after_alloc(req1, _FakeBlocks([[1, 2, 3, 4]]), 48)
    meta2 = connector.build_connector_meta(MagicMock())
    assert len(meta2.rd2h.h2d_jobs) == 1
    _settle_h2d(connector, next(iter(meta2.rd2h.h2d_jobs)))

    # Request 2 with identical prefix hits warm host cache and releases P.
    req2 = _make_remote_request("r2", num_tokens=53, token_offset=10)
    assert connector.get_num_new_matched_tokens(req2, 0) == (48, True)
    meta3 = connector.build_connector_meta(MagicMock())
    assert not meta3.rd2h.pulls
    assert meta3.reqs_to_recv[_ENGINE_ID]["r2"].local_block_ids == []


@pytest.mark.parametrize("r1_succeeds", [True, False])
def test_rd2h_concurrent_duplicate_prefix_dedup_and_recovery(r1_succeeds):
    connector, _, _ = _make_scheduler(num_host_chunks=8)
    r1 = _make_remote_request("r1", num_tokens=36, token_offset=77)
    r2 = _make_remote_request("r2", num_tokens=36, token_offset=77)

    assert connector.get_num_new_matched_tokens(r1, 0) == (None, False)
    job1 = _pull_job_id(connector, "r1")

    # R2 sees HIT_PENDING and defers without issuing a duplicate RD2H pull.
    assert connector.get_num_new_matched_tokens(r2, 0) == (None, False)
    assert not connector.build_connector_meta(MagicMock()).rd2h.pulls

    _settle_rd2h(connector, job1, ok=r1_succeeds)
    if r1_succeeds:
        assert connector.get_num_new_matched_tokens(r2, 0) == (32, True)
        meta3 = connector.build_connector_meta(MagicMock())
        assert not meta3.rd2h.pulls
        assert "r2" in meta3.reqs_to_recv[_ENGINE_ID]
    else:
        assert connector.get_num_new_matched_tokens(r1, 0) == (0, False)
        assert connector.get_num_new_matched_tokens(r2, 0) == (None, False)
        meta3 = connector.build_connector_meta(MagicMock())
        assert "r2" in meta3.rd2h.pulls[_ENGINE_ID]


@pytest.mark.parametrize("fail_pull", [False, True])
def test_rd2h_pull_never_leaks_to_finished_or_failed_recving(fail_pull):
    kv_cfg = _make_kv_config(num_blocks=8)
    vllm_d = _make_rd2h_vllm_config(rd2h_config={"cpu_bytes_to_use": 4 * 1024 * 1024})
    with mooncake_register_worker(
        kv_cfg, kv_role="kv_consumer", vllm_config=vllm_d
    ) as (worker, _):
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


def test_rd2h_reset_cache_refuses_while_inflight_and_succeeds_when_quiescent():
    connector, _, rd2h = _make_scheduler(num_host_chunks=8)
    req = _make_remote_request("r-reset", num_tokens=36, token_offset=11)
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    assert connector.has_pending_push_work()
    assert connector.reset_cache() is False

    job_id = _pull_job_id(connector, "r-reset")
    assert connector.reset_cache() is False

    _settle_rd2h(connector, job_id)
    assert not connector.has_pending_push_work()
    assert connector.reset_cache() is True
    assert rd2h.manager.get_num_available_chunks() == rd2h.spec.num_chunks


def test_rd2h_partial_prepare_store_rolls_back_without_leaking_chunks():
    connector, _, rd2h = _make_scheduler(num_host_chunks=4)
    avail_before = rd2h.manager.get_num_available_chunks()
    req = _make_remote_request("r-partial", num_tokens=50, token_offset=20)
    orig_prepare = rd2h.manager.prepare_store

    def partial_prepare(keys, ctx, trigger):
        out = orig_prepare(keys[:1], ctx, trigger=trigger)
        assert out is not None
        out.keys_to_retry = list(keys[1:])
        return out

    with patch.object(rd2h.manager, "prepare_store", side_effect=partial_prepare):
        assert connector.get_num_new_matched_tokens(req, 0) == (None, False)

    assert rd2h.manager.get_num_available_chunks() == avail_before
    assert not rd2h.has_pending_push_work()


def test_rd2h_oversized_prompt_falls_back_to_d2d():
    connector, _, rd2h = _make_scheduler(num_host_chunks=2, fallback_to_d2d=True)
    req = _make_remote_request("r-big", num_tokens=68, token_offset=30)
    assert connector.get_num_new_matched_tokens(req, 0) == (68, True)
    connector.request_finished_all_groups(req, ([],))
    assert "r-big" not in rd2h._states


def test_rd2h_incomplete_transfer_params_declines_without_crashing():
    connector, _, rd2h = _make_scheduler(num_host_chunks=8, fallback_to_d2d=False)
    avail_before = rd2h.manager.get_num_available_chunks()
    req = _make_remote_request("r-bad-params", num_tokens=36, token_offset=31)
    assert req.kv_transfer_params is not None
    del req.kv_transfer_params["transfer_id"]
    assert connector.get_num_new_matched_tokens(req, 0) == (0, False)
    assert rd2h.manager.get_num_available_chunks() == avail_before


def test_rd2h_eviction_before_alloc_recovers_without_crashing():
    connector, _, rd2h = _make_scheduler(num_host_chunks=8)
    req = _make_remote_request("r-evict", num_tokens=36, token_offset=33)
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    _settle_rd2h(connector, _pull_job_id(connector, "r-evict"))
    assert connector.get_num_new_matched_tokens(req, 0) == (32, True)

    # Simulate an eviction race before update_state_after_alloc.
    rd2h.manager.reset_cache()
    connector.update_state_after_alloc(req, _FakeBlocks([[1, 2, 3]]), 32)
    meta = connector.build_connector_meta(MagicMock())
    assert "r-evict" in meta.rd2h.failed_load_reqs
    assert not meta.rd2h.h2d_jobs

    # Worker must deliver failed_load_reqs even when pulls and h2d_jobs are empty.
    kv_cfg = _make_kv_config(num_blocks=8)
    vllm_d = _make_rd2h_vllm_config(rd2h_config={"cpu_bytes_to_use": 4 * 1024 * 1024})
    with mooncake_register_worker(
        kv_cfg, kv_role="kv_consumer", vllm_config=vllm_d
    ) as (worker, _):
        worker.start_load_kv(meta)
        res = worker.get_transfer_results()
        assert "r-evict" in res.finished_recving
        assert "r-evict" in res.failed_recving
        worker.shutdown()


def test_rd2h_sync_h2d_leaves_at_least_one_token_to_compute():
    connector, _, _ = _make_scheduler(
        num_host_chunks=8, sync_load_budget_bytes=1024 * 1024 * 1024
    )
    # 33 tokens -> 32 cached (< 33, leaves 1 token to compute -> sync load).
    r1 = _make_remote_request("r-sync", num_tokens=33, token_offset=50)
    assert connector.get_num_new_matched_tokens(r1, 0) == (None, False)
    _settle_rd2h(connector, _pull_job_id(connector, "r-sync"))
    assert connector.get_num_new_matched_tokens(r1, 0) == (32, False)

    # Exact 32 tokens == cached tokens -> must remain async.
    r2 = _make_remote_request("r-exact", num_tokens=32, token_offset=50)
    assert connector.get_num_new_matched_tokens(r2, 0) == (32, True)


@pytest.mark.asyncio
async def test_rd2h_dual_layout_id_ack_isolation():
    kv_cfg = _make_kv_config(num_blocks=8)
    vllm_d = _make_rd2h_vllm_config(rd2h_config={"cpu_bytes_to_use": 4 * 1024 * 1024})
    with mooncake_register_worker(
        kv_cfg, kv_role="kv_consumer", vllm_config=vllm_d
    ) as (worker, _):
        worker.register_kv_caches(_make_kv_caches(8))
        assert worker._rd2h is not None
        host_id = worker._rd2h.host_kv_layout_id
        assert worker.kv_layout_id != host_id

        # Ack GPU layout for peer; host pull must still include host layout.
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
        def fake_ctx(*args, **kwargs):
            yield mock_sock

        mc_mod = (
            "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector"
        )
        with (
            patch(f"{mc_mod}.make_zmq_socket", side_effect=fake_ctx),
            patch(f"{mc_mod}._lost_peer_monitor", side_effect=fake_ctx),
            patch(f"{mc_mod}._recv_unless_lost", AsyncMock(return_value=reply)),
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
        assert (
            sent[0].kv_caches_base_addr
            == worker._rd2h.host_layout_fields()["kv_caches_base_addr"]
        )
        assert "tcp://peer:1234" in worker._rd2h.acked_layout_peers
        worker.shutdown()


def test_pair_rd2h_blocks_handles_null_host_zero_and_bounds():
    kv_cfg = _make_kv_config(num_blocks=8, include_mamba=True)
    vllm_p = _make_rd2h_vllm_config(kv_role="kv_producer")
    with mooncake_register_worker(
        kv_cfg, kv_role="kv_producer", vllm_config=vllm_p
    ) as (worker, _):
        # Host chunk id 0 is valid (never treated as NULL_BLOCK_ID).
        local_ids = [[10, 11, 12, 13], [4, 5, 6, 7]]
        host_ids = [[0, 2], [0, 3]]
        src_indices = [[0, 2], [1, 3]]
        paired_local, paired_host = worker._pair_rd2h_blocks(
            local_ids, host_ids, src_indices, remote_block_sizes=[16, 16]
        )
        assert paired_local == [[10, 12], [5, 7]]
        assert paired_host == [[0, 2], [0, 3]]

        with pytest.raises(ValueError, match="skipped producer block"):
            worker._pair_rd2h_blocks(
                [[NULL_BLOCK_ID, 11], [4, 5]], [[0], []], [[0], []]
            )
        with pytest.raises(ValueError, match="skipped producer block"):
            worker._pair_rd2h_blocks(
                [[10, 11], [NULL_BLOCK_ID, 5]], [[], [0]], [[], [0]]
            )
        with pytest.raises(ValueError, match="host chunk id out of range"):
            worker._pair_rd2h_blocks(local_ids, [[-1], []], [[0], []])
        with pytest.raises(ValueError, match="block size mismatch"):
            worker._pair_rd2h_blocks(
                local_ids, host_ids, src_indices, remote_block_sizes=[32, 16]
            )
        with pytest.raises(ValueError, match="out of range"):
            worker._pair_rd2h_blocks(local_ids, [[0], []], [[99], []])
        with pytest.raises(ValueError, match="count mismatch"):
            worker._pair_rd2h_blocks(local_ids, [[0, 1], []], [[0], []])
        worker.shutdown()


def test_rd2h_abort_while_inflight_keeps_chunks_pinned_without_duplicate_pull():
    connector, _, rd2h = _make_scheduler(num_host_chunks=8)
    req = _make_remote_request("r-abort", num_tokens=36, token_offset=88)
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    job_id = _pull_job_id(connector, "r-abort")
    avail_while_inflight = rd2h.manager.get_num_available_chunks()

    req.status = RequestStatus.FINISHED_ABORTED
    delay, _ = connector.request_finished_all_groups(req, ([],))
    assert delay is False
    assert not connector.build_connector_meta(MagicMock()).reqs_to_recv
    assert rd2h.manager.get_num_available_chunks() == avail_while_inflight
    assert connector.has_pending_push_work()

    _settle_rd2h(connector, job_id)
    assert not connector.has_pending_push_work()
    assert rd2h.manager.get_num_available_chunks() == rd2h.spec.num_chunks


@pytest.mark.parametrize("fallback_to_d2d", [True, False])
def test_rd2h_defer_timeout_falls_back_cleanly(fallback_to_d2d):
    connector, _, rd2h = _make_scheduler(
        num_host_chunks=8, defer_timeout_s=0.05, fallback_to_d2d=fallback_to_d2d
    )
    r1 = _make_remote_request("r1", num_tokens=36, token_offset=99)
    r2 = _make_remote_request("r2", num_tokens=36, token_offset=99)

    assert connector.get_num_new_matched_tokens(r1, 0) == (None, False)
    assert connector.get_num_new_matched_tokens(r2, 0) == (None, False)

    rd2h._states["r2"].defer_start = time.monotonic() - 1.0
    result = connector.get_num_new_matched_tokens(r2, 0)
    if fallback_to_d2d:
        assert result == (36, True)
    else:
        assert result == (0, False)
        assert (
            "r2" in connector.build_connector_meta(MagicMock()).reqs_to_recv[_ENGINE_ID]
        )


def test_rd2h_sleep_keeps_host_mr_and_shutdown_unregisters_before_unmap():
    kv_cfg = _make_kv_config(num_blocks=8)
    vllm_d = _make_rd2h_vllm_config(rd2h_config={"cpu_bytes_to_use": 4 * 1024 * 1024})
    with mooncake_register_worker(
        kv_cfg, kv_role="kv_consumer", vllm_config=vllm_d
    ) as (worker, _):
        worker.register_kv_caches(_make_kv_caches(8))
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

        # Shutdown stops receiver_loop before unregistering host MRs and unmapping.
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


def test_rd2h_multirank_barrier_waits_for_all_workers_and_mla_non_leader():
    connector, _, rd2h = _make_scheduler(num_host_chunks=8, tp_size=2, mla=True)
    req = _make_remote_request("r-tp2", num_tokens=36, token_offset=123)
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    job_id = _pull_job_id(connector, "r-tp2")

    m0 = MooncakeRD2HWorkerMetadata(completed_rd2h_jobs={job_id: (1, True)})
    m1 = MooncakeRD2HWorkerMetadata(completed_rd2h_jobs={job_id: (1, False)})
    assert m0.aggregate(m1).completed_rd2h_jobs == {job_id: (2, False)}

    # Only 1 of 2 workers reporting must not settle the job yet.
    connector.update_connector_output(KVConnectorOutput(kv_connector_worker_meta=m0))
    assert job_id in rd2h._rd2h_jobs
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)

    _settle_rd2h(connector, job_id)
    assert job_id not in rd2h._rd2h_jobs
    assert connector.get_num_new_matched_tokens(req, 0) == (32, True)

    # Non-leader MLA worker emits empty host_block_ids and src_block_indices.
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


def test_rd2h_preempted_request_reloads_from_warm_host_cache():
    connector, _, _ = _make_scheduler(num_host_chunks=8)
    req = _make_remote_request("r-preempt", num_tokens=53, token_offset=42)
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    _settle_rd2h(connector, _pull_job_id(connector, "r-preempt"))
    assert connector.get_num_new_matched_tokens(req, 0) == (48, True)
    connector.update_state_after_alloc(req, _FakeBlocks([[1, 2, 3, 4]]), 48)
    h2d_id = next(iter(connector.build_connector_meta(MagicMock()).rd2h.h2d_jobs))
    _settle_h2d(connector, h2d_id)

    # Preemption resets num_computed_tokens=0 and reloads from warm host cache.
    assert connector.get_num_new_matched_tokens(req, 0) == (48, True)
    connector.update_state_after_alloc(req, _FakeBlocks([[5, 6, 7, 8]]), 48)
    assert len(connector.build_connector_meta(MagicMock()).rd2h.h2d_jobs) == 1


def test_rd2h_defer_resets_and_skips_redundant_walks_until_cache_changes():
    connector, _, rd2h = _make_scheduler(num_host_chunks=8, defer_timeout_s=30.0)
    r1 = _make_remote_request("r1", num_tokens=64, token_offset=140)
    r2 = _make_remote_request("r2", num_tokens=64, token_offset=140)
    assert connector.get_num_new_matched_tokens(r1, 0) == (None, False)
    job_id = _pull_job_id(connector, "r1")

    assert connector.get_num_new_matched_tokens(r2, 0) == (None, False)
    assert rd2h._states["r2"].defer_start is not None
    with patch.object(
        rd2h.manager, "lookup", side_effect=AssertionError("should skip lookup")
    ):
        assert connector.get_num_new_matched_tokens(r2, 0) == (None, False)

    _settle_rd2h(connector, job_id)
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
    with mooncake_register_worker(
        kv_cfg, kv_role="kv_consumer", vllm_config=vllm_d
    ) as (worker, _):
        worker.register_kv_caches(_make_kv_caches(8))
        assert worker._rd2h is not None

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
        # Async completion drained during wait({101}) must still be reported.
        worker._rd2h._offload_worker.wait({100})
        res = worker.get_transfer_results()
        assert "r-async" in res.finished_recving
        assert res.failed_recving == set()
        worker.shutdown()


def test_rd2h_h2d_failure_and_edge_guards():
    connector, _, rd2h = _make_scheduler(num_host_chunks=8)

    # 1. H2D load failure marks request failed so retry recomputes instead of looping.
    req = _make_remote_request("r-h2d-fail", num_tokens=36, token_offset=201)
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    _settle_rd2h(connector, _pull_job_id(connector, "r-h2d-fail"))
    assert connector.get_num_new_matched_tokens(req, 0) == (32, True)
    connector.update_state_after_alloc(req, _FakeBlocks([[1, 2, 3]]), 32)
    h2d_id = next(iter(connector.build_connector_meta(MagicMock()).rd2h.h2d_jobs))
    _settle_h2d(connector, h2d_id, ok=False)
    assert connector.get_num_new_matched_tokens(req, 0) == (0, False)

    # 2. skip_reading_external_kv releases P immediately without dispatching RD2H.
    req_skip = _make_remote_request("r-skip", num_tokens=36, token_offset=211)
    req_skip.prefix_cache_hit_limit = 0
    assert req_skip.skip_reading_external_kv is True
    assert connector.get_num_new_matched_tokens(req_skip, 0) == (0, False)
    meta_skip = connector.build_connector_meta(MagicMock())
    assert not meta_skip.rd2h.pulls
    assert meta_skip.reqs_to_recv[_ENGINE_ID]["r-skip"].local_block_ids == []

    # 3. Unaligned trimmed num_external_tokens fails closed instead of hanging.
    req_trim = _make_remote_request("r-trim", num_tokens=36, token_offset=201)
    assert connector.get_num_new_matched_tokens(req_trim, 0) == (32, True)
    connector.update_state_after_alloc(req_trim, _FakeBlocks([[4, 5, 6]]), 8)
    meta_trim = connector.build_connector_meta(MagicMock())
    assert "r-trim" in meta_trim.rd2h.failed_load_reqs
    assert not meta_trim.rd2h.h2d_jobs

    # 4. Shorter block_hashes (e.g. MTP lookahead) clamps remote_end without IndexError.
    req_mtp = _make_remote_request("r-mtp", num_tokens=36, token_offset=221)
    req_mtp.block_hashes = req_mtp.block_hashes[:1]
    assert connector.get_num_new_matched_tokens(req_mtp, 0) == (None, False)
    pull_mtp = connector.build_connector_meta(MagicMock()).rd2h.pulls[_ENGINE_ID][
        "r-mtp"
    ]
    assert pull_mtp.src_block_indices == [[0]]
