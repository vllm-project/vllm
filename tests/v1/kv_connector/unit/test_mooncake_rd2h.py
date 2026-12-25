# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Mooncake RD2H (Remote Device-to-Host) offloading."""

import asyncio
import contextlib
import ctypes
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import make_kv_cache_group
from tests.v1.kv_connector.unit.test_mooncake_connector import (
    mooncake_register_worker,
)
from tests.v1.kv_connector.unit.utils import (
    EOS_TOKEN_ID,
    as_single_stage,
    create_vllm_config,
)
from vllm import SamplingParams
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.metadata import (
    MooncakeConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    _PROTOCOL_VERSION_RD2H,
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
    RD2HLoadJob,
    build_rd2h_spec,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.backend import (
    BatchTransferResult,
    TransferState,
)
from vllm.utils.hashing import sha256
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import (
    RSWAManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheBlockSpan,
    KVCacheConfig,
    KVCacheMemory,
    KVCacheViews,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.kv_offload.base import CompletedTransfer, GPULoadStoreSpec, LookupResult
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.engines.base import CopyBatch, CopyEngine, CopyStream
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime, RuntimeCapabilities
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

_ENGINE_ID = "prefill-engine-0"
_LAYER_NAMES = ("model.layers.0.self_attn", "model.layers.1.self_attn")


class _MemmoveStream(CopyStream):
    def wait_for_compute(self) -> None:
        pass

    def make_compute_wait(self) -> None:
        pass

    def wait_for(self, previous: CopyStream) -> None:
        pass

    def submit(self, batch: CopyBatch, num_ops: int) -> None:
        for i in range(num_ops):
            ctypes.memmove(
                int(batch.dst_ptrs[i]),
                int(batch.src_ptrs[i]),
                int(batch.sizes[i]),
            )

    def abort(self) -> None:
        pass

    def done(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass

    def elapsed_seconds(self) -> float:
        return 0.0


class _MemmoveCopyEngine(CopyEngine):
    def __init__(self, device_to_cpu: bool):
        self.device_to_cpu = device_to_cpu

    def new_stream(self) -> CopyStream:
        return _MemmoveStream()

    def new_batch(self, num_ops: int) -> CopyBatch:
        return CopyBatch(
            src_ptrs=np.empty(num_ops, dtype=np.uint64),
            dst_ptrs=np.empty(num_ops, dtype=np.uint64),
            sizes=np.empty(num_ops, dtype=np.uint64),
        )


class _CPUSharedRegionRuntime(DeviceRuntime):
    """Minimal CPU runtime exercising real SharedOffloadRegion + CPUOffloadingWorker."""

    capabilities = RuntimeCapabilities(cpu_offload=True, shared_region=True)

    def create_copy_engine(self, *, device_to_cpu, host_memory_is_pinned, page_sizes):
        return _MemmoveCopyEngine(device_to_cpu=device_to_cpu)


@pytest.fixture(autouse=True)
def _patch_cpu_offload_runtime(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "vllm.v1.kv_offload.cpu.spec.CPUOffloadingSpec._shared_region_barrier",
        staticmethod(lambda: None),
    )
    monkeypatch.setattr(
        "vllm.v1.kv_offload.cpu.spec.get_device_runtime",
        lambda: _CPUSharedRegionRuntime(),
    )
    monkeypatch.setattr(
        "vllm.v1.kv_offload.cpu.endpoints.local.get_device_runtime",
        lambda: _CPUSharedRegionRuntime(),
    )
    monkeypatch.setattr(
        "vllm.v1.kv_offload.cpu.shared_offload_region.SHM_PATH", str(tmp_path)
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
            block_size=block_size, num_kv_heads=1, head_size=64, dtype=torch.float16
        )
    else:
        spec = AttentionSpec(
            block_size=block_size, num_kv_heads=2, head_size=64, dtype=torch.float16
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
    return as_single_stage(
        KVCacheConfig(
            num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
        )
    )


def _make_rd2h_vllm_config(
    *,
    kv_role: str = "kv_consumer",
    kv_load_failure_policy: str = "recompute",
    rd2h: dict | bool | None = None,
    extra_config: dict | None = None,
    tp_size: int = 1,
    block_size: int = 16,
):
    cfg_extra = dict(extra_config or {})
    if rd2h is not None:
        cfg_extra["rd2h"] = rd2h
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role=kv_role,
        block_size=block_size,
        kv_connector_extra_config=cfg_extra,
    )
    vllm_config.kv_transfer_config.kv_load_failure_policy = kv_load_failure_policy
    vllm_config.parallel_config.tensor_parallel_size = tp_size
    vllm_config.parallel_config.world_size = tp_size
    vllm_config.cache_config.enable_prefix_caching = True
    return vllm_config


def _make_remote_request(
    req_id: str,
    num_tokens: int,
    *,
    block_size: int = 16,
    token_offset: int = 100,
    transfer_id: str | None = None,
) -> Request:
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
    shape = (len(_LAYER_NAMES), num_blocks, 2, 16, 2, 64)
    raw = (
        torch.randint(1, 100, shape, dtype=torch.float16).contiguous()
        if random
        else torch.zeros(shape, dtype=torch.float16).contiguous()
    )
    return {name: raw[i] for i, name in enumerate(_LAYER_NAMES)}


def _make_kv_cache_views(
    kv_cfg: KVCacheConfig,
    caches: dict[str, torch.Tensor],
) -> KVCacheViews:
    first = next(iter(caches.values()))
    storage = first.untyped_storage()
    base = torch.empty(0, dtype=torch.uint8, device=first.device).set_(
        storage, 0, (storage.nbytes(),), (1,)
    )
    layer_spans: dict[str, tuple[KVCacheBlockSpan, ...]] = {}
    segments: list[KVCacheBlockSpan] = []
    for name, tensor in caches.items():
        page_bytes = tensor[0].numel() * tensor.element_size()
        block_stride = tensor.stride(0) * tensor.element_size()
        offset = tensor.storage_offset() * tensor.element_size()
        span = KVCacheBlockSpan(
            pool=0, offset=offset, length=page_bytes, block_stride=block_stride
        )
        layer_spans[name] = (span,)
        segments.append(span)
    memory = KVCacheMemory(
        base_tensors=(base,),
        registration_tensors=((base,),),
        segments=tuple(segments),
        layer_spans=layer_spans,
    )
    kernel_block_sizes = tuple(g.block_size for g in kv_cfg.kv_cache_groups)
    return KVCacheViews(caches, memory, kernel_block_sizes)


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
        rd2h={"cpu_bytes_to_use": per_chunk * num_host_chunks * tp_size},
        tp_size=tp_size,
        block_size=block_size,
    )
    connector = MooncakeConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    assert connector.connector_scheduler is not None
    assert connector.connector_scheduler._rd2h is not None
    return connector, connector.connector_scheduler, connector.connector_scheduler._rd2h


def _pull_meta(connector: MooncakeConnector, req_id: str) -> PullReqMeta:
    meta = connector.build_connector_meta(MagicMock())
    return meta.rd2h.pulls[_ENGINE_ID][req_id]


def _settle(
    connector: MooncakeConnector, job_id: int, *, count: int = 1, ok: bool = True
) -> None:
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=MooncakeRD2HWorkerMetadata(
                completed_jobs=[(job_id, ok)] * count
            )
        )
    )


def _complete_request_via_rd2h(
    connector: MooncakeConnector,
    req: Request,
    *,
    expected_tokens: int,
    gpu_blocks: list[int],
) -> None:
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    pull = _pull_meta(connector, req.request_id)
    assert pull.rd2h_job_id is not None
    _settle(connector, pull.rd2h_job_id)
    assert connector.get_num_new_matched_tokens(req, 0) == (expected_tokens, True)
    connector.update_state_after_alloc(req, _FakeBlocks([gpu_blocks]), expected_tokens)
    meta = connector.build_connector_meta(MagicMock())
    assert len(meta.rd2h.h2d_jobs) == 1
    _settle(connector, next(iter(meta.rd2h.h2d_jobs)))
    connector.request_finished_all_groups(req, ([],))


def test_mooncake_worker_without_rd2h_has_a_complete_lifecycle():
    kv_cfg = _make_kv_config(num_blocks=8)
    vllm_cfg = _make_rd2h_vllm_config()

    with mooncake_register_worker(
        kv_cfg, kv_role="kv_consumer", vllm_config=vllm_cfg
    ) as (worker, _):
        assert worker._rd2h is None
        assert worker.build_connector_worker_meta() is None
        worker.start_load_kv(MooncakeConnectorMetadata())
        results = worker.get_transfer_results()
        assert results.finished_sending == set()
        assert results.finished_recving == set()
        assert not results.failed_recving
        worker.shutdown()


def test_rd2h_uses_real_cpu_manager_signatures_and_aligned_positions():
    connector, _, rd2h = _make_scheduler(num_host_chunks=8)
    req = _make_remote_request("r-signatures", num_tokens=36, token_offset=321)

    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    pull = _pull_meta(connector, req.request_id)
    assert pull.rd2h_job_id is not None
    stage1_job = rd2h._jobs[pull.rd2h_job_id]
    assert stage1_job.positions == tuple(
        rd2h._states[req.request_id].positions[key] for key in stage1_job.keys
    )

    completed: list[CompletedTransfer] = []
    manager_on_step_end = rd2h.manager.on_step_end

    def capture_step_end(context):
        completed.extend(context.transfers)
        return manager_on_step_end(context)

    with patch.object(rd2h.manager, "on_step_end", side_effect=capture_step_end):
        _settle(connector, pull.rd2h_job_id)
    assert completed[0].keys == stage1_job.keys
    assert completed[0].positions == stage1_job.positions

    assert connector.get_num_new_matched_tokens(req, 0) == (32, True)
    connector.update_state_after_alloc(req, _FakeBlocks([[1, 2, 3]]), 32)
    h2d_job_id = next(iter(connector.build_connector_meta(MagicMock()).rd2h.h2d_jobs))
    stage2_job = rd2h._jobs[h2d_job_id]
    assert stage2_job.positions == tuple(
        rd2h._states[req.request_id].positions[key] for key in stage2_job.keys
    )

    completed.clear()
    with patch.object(rd2h.manager, "on_step_end", side_effect=capture_step_end):
        _settle(connector, h2d_job_id)
    assert completed[0].keys == stage2_job.keys
    assert completed[0].positions == stage2_job.positions
    connector.request_finished_all_groups(req, ([],))


# -- Config & startup validation --


def test_rd2h_spec_disabled_for_producer_and_when_unset():
    kv_cfg = _make_kv_config()
    vllm_prod = _make_rd2h_vllm_config(
        kv_role="kv_producer", rd2h={"cpu_bytes_to_use": 1024 * 1024}
    )
    assert build_rd2h_spec(vllm_prod, kv_cfg) is None
    assert build_rd2h_spec(_make_rd2h_vllm_config(), kv_cfg) is None
    assert build_rd2h_spec(_make_rd2h_vllm_config(rd2h=False), kv_cfg) is None


@pytest.mark.parametrize(
    ("kwargs", "dcp", "match"),
    [
        ({"rd2h": True}, 1, "dict"),
        ({"rd2h": {"cpu_bytes_to_use": 0}}, 1, "cpu_bytes_to_use"),
        ({"rd2h": {"cpu_bytes_to_use": True}}, 1, "cpu_bytes_to_use"),
        (
            {
                "kv_load_failure_policy": "fail",
                "rd2h": {"cpu_bytes_to_use": 1024 * 1024},
            },
            1,
            "recompute",
        ),
        (
            {"rd2h": {"cpu_bytes_to_use": 1024 * 1024, "blocks_per_chunk": 2}},
            1,
            "blocks_per_chunk=1",
        ),
        (
            {
                "rd2h": {"cpu_bytes_to_use": 4 * 1024 * 1024},
                "extra_config": {"transfer_mode": "layerwise"},
            },
            1,
            "layerwise",
        ),
        (
            {
                "rd2h": {"cpu_bytes_to_use": 4 * 1024 * 1024},
                "extra_config": {"canonical_layout": True},
            },
            1,
            "canonical_layout",
        ),
        ({"rd2h": {"cpu_bytes_to_use": 4 * 1024 * 1024}}, 2, "context parallelism"),
        ({"rd2h": {"cpu_bytes_to_use": 128}}, 1, "single host chunk"),
    ],
)
def test_rd2h_spec_fails_closed_on_bad_params(kwargs, dcp, match):
    kv_cfg = _make_kv_config()
    vllm_cfg = _make_rd2h_vllm_config(**kwargs)
    vllm_cfg.parallel_config.decode_context_parallel_size = dcp
    with pytest.raises(ValueError, match=match):
        build_rd2h_spec(vllm_cfg, kv_cfg)


def test_rd2h_spec_namespaces_engine_id_and_rejects_windowed_groups():
    kv_cfg = _make_kv_config()
    vllm_cfg = _make_rd2h_vllm_config(
        rd2h={"cpu_bytes_to_use": 4 * 1024 * 1024},
        extra_config={"store_threshold": 5, "async_init": True},
    )
    spec = build_rd2h_spec(vllm_cfg, kv_cfg)
    assert spec is not None
    assert spec.extra_config["store_threshold"] == 0
    assert spec.extra_config["async_init"] is False
    assert spec.config.engine_id.endswith("_rd2h")
    assert spec.num_chunks > 0

    attn = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.float16
    )
    for mgr_cls, kwargs in (
        (SlidingWindowManager, {"sliding_window": 64}),
        (RSWAManager, {"rswa_window": 64}),
    ):
        bad_cfg = KVCacheConfig(
            num_blocks=16,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(
                    ["model.layers.0.self_attn"], mgr_cls.layer_config(attn, **kwargs)
                )
            ],
        )
        with pytest.raises(ValueError, match="full-retention"):
            build_rd2h_spec(vllm_cfg, bad_cfg)


# -- Data plane, MR alignment, and wire protocol --


@pytest.mark.cpu_test
def test_rd2h_end_to_end_data_plane_roundtrip_and_row_aligned_host_mrs():
    """Verify P GPU -> D Host SharedOffloadRegion -> D GPU exact byte copy."""
    kv_cfg = _make_kv_config(num_blocks=8, block_size=16, num_layers=2)
    per_chunk = ((_group_page_bytes(kv_cfg) * 2 + 4095) // 4096) * 4096
    vllm_d = _make_rd2h_vllm_config(
        rd2h={"cpu_bytes_to_use": per_chunk * 8}, block_size=16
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
        p_worker.register_kv_caches(_make_kv_cache_views(kv_cfg, p_caches))
        d_worker.register_kv_caches(_make_kv_cache_views(kv_cfg, d_caches))
        assert d_worker._rd2h is not None and d_worker._rd2h.host_layout is not None
        assert len(d_worker._rd2h.host_layout.regions) == len(_LAYER_NAMES)
        assert all(
            r.row_offset == 0 and r.contiguous
            for r in d_worker._rd2h.host_layout.regions
        )

        # Regression: host_buffer_regions cuts strictly on row_stride multiples.
        from vllm.v1.kv_offload.cpu.endpoints.local import LocalCPUEndpoint

        offload_worker = d_worker._rd2h._offload_worker
        assert offload_worker is not None
        assert isinstance(offload_worker._endpoint, LocalCPUEndpoint)
        assert offload_worker._endpoint._mmap_region is not None
        row_stride = offload_worker._endpoint._mmap_region._row_stride
        split_regions = offload_worker.host_buffer_regions(
            max_chunk_bytes=row_stride * 2 + 4096
        )
        assert len(split_regions) == 4
        assert all(r.nbytes == row_stride * 2 for r in split_regions)

        # 53-token prompt: 3 full blocks (0..2) + 5-token partial tail (3).
        p_blocks = [5, 2, 7, 4]
        host_chunks = [1, 3, 0]
        src_indices = [0, 1, 2]
        pull_meta = PullReqMeta(
            d_req_id="req-tail",
            transfer_id="tx-tail",
            local_block_ids=[host_chunks],
            remote_engine_id="prefill-0",
            remote_bootstrap_addr="127.0.0.1:18998",
            rd2h_job_id=0,
            src_block_indices=[src_indices],
        )
        xfer_meta = d_worker._build_pull_metadata(
            {"req-tail": pull_meta}, include_layout=True
        )
        assert xfer_meta.protocol_version == _PROTOCOL_VERSION_RD2H
        assert xfer_meta.layout_id == d_worker._rd2h.host_layout.layout_id
        assert xfer_meta.req_src_block_indices == {"req-tail": [src_indices]}
        assert xfer_meta.rd2h_block_sizes == [16]
        assert xfer_meta.physical_blocks_per_group == [1]
        assert len(xfer_meta.regions) == len(_LAYER_NAMES)

        # Non-writer ranks blank wire block/index lists while preserving completion.
        d_worker._rd2h._is_host_writer = False
        nw_meta = d_worker._build_pull_metadata(
            {"req-tail": pull_meta}, include_layout=False
        )
        assert nw_meta.req_blocks["req-tail"] == ("tx-tail", [[]])
        assert nw_meta.req_src_block_indices == {"req-tail": [[]]}
        d_worker._rd2h._is_host_writer = True

        plan = p_worker._prepare_push_plan(xfer_meta)
        send_meta = SendBlockMeta(
            p_req_id="p-req-tail",
            transfer_id="tx-tail",
            local_block_ids=[p_blocks],
            ready=asyncio.Event(),
        )
        p_worker.transfer_backend.transfer_sync_arrays = fake_transfer_arrays
        src_ptrs, dst_ptrs, lengths, err_reqs, err_msg = p_worker._plan_writes(
            [("req-tail", send_meta)], xfer_meta, plan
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
        load_job = RD2HLoadJob(
            job_id=10,
            req_id="req-tail",
            src_spec=CPULoadStoreSpec(host_chunks),
            dst_spec=GPULoadStoreSpec(d_gpu_blocks, [3], [0]),
        )
        d_worker._rd2h.start_h2d_and_failures(
            MooncakeRD2HMetadata(h2d_jobs={10: load_job})
        )
        res = d_worker.get_transfer_results()
        assert "req-tail" in res.finished_recving and not res.failed_recving

        for name in _LAYER_NAMES:
            for p_blk, d_blk in zip(p_blocks[:3], d_gpu_blocks):
                assert torch.equal(p_caches[name][p_blk], d_caches[name][d_blk])
            assert torch.all(d_caches[name][0] == 0)

        # Sleep keeps host MR; shutdown unregisters host MR before unmapping.
        events: list[str] = []
        orig_unreg = d_worker.transfer_backend.unregister_regions
        orig_offload_shutdown = offload_worker.shutdown
        d_worker.transfer_backend.unregister_regions = lambda regs: (
            events.append("unreg"),
            orig_unreg(regs),
        )[-1]
        offload_worker.shutdown = lambda: (
            events.append("unmap"),
            orig_offload_shutdown(),
        )[-1]
        d_worker.unregister_kv_caches()
        assert events == ["unreg"]
        events.clear()
        d_worker.shutdown()
        assert events == ["unreg", "unmap"]
        p_worker.shutdown()


def test_rd2h_protocol_version_and_layout_guards():
    kv_cfg = _make_kv_config(num_blocks=8)
    vllm_p = _make_rd2h_vllm_config(
        kv_role="kv_producer", extra_config={"transfer_mode": "layerwise"}
    )
    vllm_p.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    vllm_d = _make_rd2h_vllm_config(rd2h={"cpu_bytes_to_use": 4 * 1024 * 1024})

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
        p_worker.register_kv_caches(_make_kv_cache_views(kv_cfg, _make_kv_caches(8)))
        d_worker.register_kv_caches(_make_kv_cache_views(kv_cfg, _make_kv_caches(8)))

        assert d_worker._rd2h is not None
        with pytest.raises(ValueError, match="kernel blocks"):
            d_worker._rd2h.register_kv_caches(
                _make_kv_cache_views(kv_cfg, _make_kv_caches(8)),
                physical_blocks_per_logical_kv_block=[2],
            )

        pull = PullReqMeta(
            d_req_id="r1",
            transfer_id="tx1",
            local_block_ids=[[0]],
            remote_engine_id="p0",
            remote_bootstrap_addr="127.0.0.1:1",
            rd2h_job_id=1,
            src_block_indices=[[0]],
        )
        xfer = d_worker._build_pull_metadata({"r1": pull}, include_layout=True)

        # Layerwise producer fails closed on protocol_version=2.
        with pytest.raises(ValueError, match="same transfer_mode"):
            asyncio.run(p_worker.send_kv_to_decode(b"id", MagicMock(), xfer))

        # Producer rejects block-size mismatch once at layout preparation.
        xfer.rd2h_block_sizes = [32]
        with pytest.raises(ValueError, match="block size mismatch"):
            p_worker._prepare_push_plan(xfer)

        # Producer rejects NULL_BLOCK_ID and out-of-range indices in pairing.
        xfer.rd2h_block_sizes = [16]
        plan = p_worker._prepare_push_plan(xfer)
        for blocks, reason in (
            ([NULL_BLOCK_ID], "skipped producer block"),
            ([], "out of range"),
        ):
            send = SendBlockMeta(
                p_req_id="p1",
                transfer_id="tx1",
                local_block_ids=[blocks],
                ready=asyncio.Event(),
            )
            src, dst, lengths, errors, msg = p_worker._plan_writes(
                [("r1", send)], xfer, plan
            )
            assert src.size == dst.size == lengths.size == 0
            assert errors == ["r1"]
            assert msg is not None and reason in msg

        d_worker.shutdown()
        p_worker.shutdown()


def test_rd2h_dual_layout_id_ack_isolation():
    kv_cfg = _make_kv_config(num_blocks=8)
    vllm_d = _make_rd2h_vllm_config(rd2h={"cpu_bytes_to_use": 4 * 1024 * 1024})
    with mooncake_register_worker(
        kv_cfg, kv_role="kv_consumer", vllm_config=vllm_d
    ) as (worker, _):
        worker.register_kv_caches(_make_kv_cache_views(kv_cfg, _make_kv_caches(8)))
        assert worker._rd2h is not None and worker._rd2h.host_layout is not None
        host_id = worker._rd2h.host_layout.layout_id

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
        worker.pp_rank = 1
        with (
            patch(f"{mc_mod}.make_zmq_socket", side_effect=fake_ctx),
            patch(f"{mc_mod}._lost_peer_monitor", side_effect=fake_ctx),
            patch(f"{mc_mod}._recv_unless_lost", AsyncMock(return_value=reply)),
        ):
            asyncio.run(
                worker.receive_kv_from_single_worker(
                    "tcp://peer:1234", {"r-host": pull}
                )
            )
        assert len(sent) == 1
        assert sent[0].protocol_version == _PROTOCOL_VERSION_RD2H
        assert sent[0].layout_id == host_id
        assert sent[0].remote_pp_rank == 1
        assert sent[0].rd2h_block_sizes == [16]
        assert "tcp://peer:1234" in worker._rd2h.acked_layout_peers
        worker.shutdown()


# -- Scheduler state machine & regression tests --


def test_rd2h_lru_head_eviction_gap_pulls_exact_holes_without_stall():
    """Regression: evicted chunk 0 + resident chunks 1-2 + new chunk 3 pulls [0, 3]."""
    connector, _, _ = _make_scheduler(num_host_chunks=4)
    r1 = _make_remote_request("r1", num_tokens=50, token_offset=10)
    _complete_request_via_rd2h(connector, r1, expected_tokens=48, gpu_blocks=[1, 2, 3])

    # Touch [B1, B2] so they are fresher in LRU than B0.
    r_touch = _make_remote_request("r-touch", num_tokens=50, token_offset=10)
    assert connector.get_num_new_matched_tokens(r_touch, 16) == (32, True)
    connector.update_state_after_alloc(r_touch, _FakeBlocks([[1, 2, 3]]), 32)
    h2d_id = next(iter(connector.build_connector_meta(MagicMock()).rd2h.h2d_jobs))
    _settle(connector, h2d_id)
    connector.request_finished_all_groups(r_touch, ([],))

    # Insert 2 unrelated blocks to evict B0 (leaves B1, B2 warm).
    r_evict = _make_remote_request("r-evict", num_tokens=34, token_offset=5000)
    _complete_request_via_rd2h(
        connector, r_evict, expected_tokens=32, gpu_blocks=[4, 5]
    )

    # New request shares prefix [B0, B1, B2] + new suffix B3 -> pulls ONLY [0, 3].
    r2 = _make_remote_request("r2", num_tokens=66, token_offset=10)
    assert connector.get_num_new_matched_tokens(r2, 0) == (None, False)
    pull = _pull_meta(connector, "r2")
    assert pull.src_block_indices == [[0, 3]]
    assert len(pull.local_block_ids[0]) == 2
    assert pull.rd2h_job_id is not None

    _settle(connector, pull.rd2h_job_id)
    assert connector.get_num_new_matched_tokens(r2, 0) == (64, True)


def test_rd2h_warm_prefix_pinned_across_stage1_prevents_self_eviction():
    """Regression: warm [B0, B1] stay pinned while pulling [B2, B3] in 4-chunk pool."""
    connector, _, rd2h = _make_scheduler(num_host_chunks=4)
    r1 = _make_remote_request("r1", num_tokens=34, token_offset=20)
    _complete_request_via_rd2h(connector, r1, expected_tokens=32, gpu_blocks=[1, 2])

    r_fill = _make_remote_request("r-fill", num_tokens=34, token_offset=9000)
    _complete_request_via_rd2h(connector, r_fill, expected_tokens=32, gpu_blocks=[3, 4])

    r2 = _make_remote_request("r2", num_tokens=66, token_offset=20)
    assert connector.get_num_new_matched_tokens(r2, 0) == (None, False)
    pull = _pull_meta(connector, "r2")
    assert pull.src_block_indices == [[2, 3]]
    assert pull.rd2h_job_id is not None

    _settle(connector, pull.rd2h_job_id)
    assert connector.get_num_new_matched_tokens(r2, 0) == (64, True)
    connector.request_finished_all_groups(r2, ([],))
    assert rd2h.manager.get_num_available_chunks() == 4


def test_rd2h_invalidated_write_pending_chunk_does_not_crash_on_settle():
    """Regression: chunks removed during on_step_end do not crash re-pinning."""
    connector, _, rd2h = _make_scheduler(num_host_chunks=8)
    req = _make_remote_request("r-inv", num_tokens=36, token_offset=25)
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    pull = _pull_meta(connector, "r-inv")
    assert pull.rd2h_job_id is not None

    # Simulate chunks being removed (e.g. invalidated while write-pending) when
    # on_step_end completes the store.
    orig_on_step_end = rd2h.manager.on_step_end

    def on_step_end_dropping_chunks(ctx):
        res = orig_on_step_end(ctx)
        rd2h.manager.reset_cache()
        return res

    with patch.object(
        rd2h.manager, "on_step_end", side_effect=on_step_end_dropping_chunks
    ):
        _settle(connector, pull.rd2h_job_id, ok=True)

    # No chunks survived, so contiguous prefix hit is 0 -> local recompute.
    assert connector.get_num_new_matched_tokens(req, 0) == (0, False)
    connector.request_finished_all_groups(req, ([],))
    assert rd2h.manager.get_num_available_chunks() == 8


def test_rd2h_saturated_pool_unpins_warm_hits_and_falls_back_to_d2d():
    connector, _, rd2h = _make_scheduler(num_host_chunks=4)
    r_warm = _make_remote_request("r-warm", num_tokens=20, token_offset=30)
    _complete_request_via_rd2h(connector, r_warm, expected_tokens=16, gpu_blocks=[1])

    # Hold 2 chunks pinned via an in-flight pull for another request, leaving
    # only 1 free + 1 warm (evictable) = 2 available chunks in the 4-chunk pool.
    r_busy = _make_remote_request("r-busy", num_tokens=36, token_offset=500)
    assert connector.get_num_new_matched_tokens(r_busy, 0) == (None, False)
    pull_busy = _pull_meta(connector, "r-busy")
    assert pull_busy.rd2h_job_id is not None

    # 1 warm + 2 missing = 3 <= 4 capacity, but pinning the warm hit leaves
    # only 1 available chunk for 2 missing -> prepare_store fails, warm hit
    # must be unpinned, and request falls back to D2D cleanly.
    r2 = _make_remote_request("r2", num_tokens=50, token_offset=30)
    assert connector.get_num_new_matched_tokens(r2, 0) == (50, True)
    assert rd2h.manager.get_num_available_chunks() == 2

    _settle(connector, pull_busy.rd2h_job_id)
    connector.request_finished_all_groups(r_busy, ([],))
    assert rd2h.manager.get_num_available_chunks() == 4
    assert not rd2h.has_pending_push_work()


def test_rd2h_oversized_request_sharing_pending_block_falls_back_immediately():
    """Oversized request (> spec.num_chunks) must not wait on HIT_PENDING."""
    connector, _, rd2h = _make_scheduler(num_host_chunks=4)

    # r1 puts block 0 into HIT_PENDING.
    r1 = _make_remote_request("r1", num_tokens=20, token_offset=60)
    assert connector.get_num_new_matched_tokens(r1, 0) == (None, False)
    pull1 = _pull_meta(connector, "r1")
    assert pull1.rd2h_job_id is not None

    # r2 needs 5 blocks (> 4 host chunks) sharing pending block 0 -> must fall
    # back to D2D immediately without waiting on r1 or pinning the prefiller.
    r2 = _make_remote_request("r2", num_tokens=82, token_offset=60)
    assert connector.get_num_new_matched_tokens(r2, 0) == (82, True)
    assert "r2" not in rd2h._states

    # r3 needs 4 blocks (<= 4 host chunks) sharing pending block 0 -> still
    # waits on HIT_PENDING for dedup.
    r3 = _make_remote_request("r3", num_tokens=66, token_offset=60)
    assert connector.get_num_new_matched_tokens(r3, 0) == (None, False)
    meta = connector.build_connector_meta(MagicMock())
    assert not meta.rd2h.pulls and not meta.reqs_to_recv

    _settle(connector, pull1.rd2h_job_id)
    connector.request_finished_all_groups(r1, ([],))
    connector.request_finished_all_groups(r3, ([],))
    assert rd2h.manager.get_num_available_chunks() == 4


def test_rd2h_mixed_block_size_groups_round_hit_tokens_to_shared_boundary():
    """Mixed 16/32-token groups round hit_tokens down to lcm(16, 32) = 32."""
    spec16 = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.float16
    )
    spec32 = AttentionSpec(
        block_size=32, num_kv_heads=1, head_size=64, dtype=torch.float16
    )
    kv_cfg = as_single_stage(
        KVCacheConfig(
            num_blocks=32,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(["model.layers.0.self_attn"], spec16),
                make_kv_cache_group(["model.layers.1.self_attn"], spec32),
            ],
            hash_block_size=16,
        )
    )
    per_chunk = max(
        4096,
        ((spec16.page_size_bytes + spec32.page_size_bytes + 4095) // 4096) * 4096,
    )
    vllm_cfg = _make_rd2h_vllm_config(
        rd2h={"cpu_bytes_to_use": per_chunk * 12},
        block_size=16,
    )
    connector = MooncakeConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    assert connector.connector_scheduler is not None
    rd2h = connector.connector_scheduler._rd2h
    assert rd2h is not None

    # Populate 64 tokens: 4 blocks in g0 (bs=16) + 2 blocks in g1 (bs=32).
    r1 = _make_remote_request("r-mix-1", num_tokens=66, token_offset=200)
    assert connector.get_num_new_matched_tokens(r1, 0) == (None, False)
    pull1 = _pull_meta(connector, "r-mix-1")
    assert pull1.rd2h_job_id is not None
    assert pull1.src_block_indices == [[0, 1, 2, 3], [0, 1]]
    _settle(connector, pull1.rd2h_job_id)
    assert connector.get_num_new_matched_tokens(r1, 0) == (64, True)
    connector.update_state_after_alloc(r1, _FakeBlocks([[1, 2, 3, 4], [10, 11]]), 64)
    h2d_id = next(iter(connector.build_connector_meta(MagicMock()).rd2h.h2d_jobs))
    _settle(connector, h2d_id)

    # Case 1 (reload with 3 hits in g0 = 48 tokens, 2 hits in g1 = 64 tokens):
    # must round down to 32 tokens (2 blocks in g0, 1 block in g1).
    g0, g1 = rd2h._groups
    state = rd2h._states["r-mix-1"]
    g0_keys = [rd2h._chunk_key(state, g0, i) for i in range(4)]
    g1_keys = [rd2h._chunk_key(state, g1, i) for i in range(2)]
    orig_lookup = rd2h.manager.lookup
    missing_keys = {g0_keys[3]}
    with patch.object(
        rd2h.manager,
        "lookup",
        side_effect=lambda k, ctx: (
            LookupResult.MISS if k in missing_keys else orig_lookup(k, ctx)
        ),
    ):
        assert connector.get_num_new_matched_tokens(r1, 0) == (32, True)
    connector.update_state_after_alloc(r1, _FakeBlocks([[1, 2, 3, 4], [10, 11]]), 32)
    h2d_jobs = connector.build_connector_meta(MagicMock()).rd2h.h2d_jobs
    job = next(iter(h2d_jobs.values()))
    assert job.dst_spec.group_sizes == [2, 1]
    assert list(job.dst_spec.block_ids) == [1, 2, 10]
    _settle(connector, job.job_id)

    # Case 2 (reload with 1 hit in g0 = 16 tokens, 1 hit in g1 = 32 tokens):
    # must round down to 0 instead of reporting 16 while loading nothing for g1.
    missing_keys = {g0_keys[1], g1_keys[1]}
    with patch.object(
        rd2h.manager,
        "lookup",
        side_effect=lambda k, ctx: (
            LookupResult.MISS if k in missing_keys else orig_lookup(k, ctx)
        ),
    ):
        assert connector.get_num_new_matched_tokens(r1, 0) == (0, False)
    assert state.held_pins == ()

    connector.request_finished_all_groups(r1, ([], []))
    assert rd2h.manager.get_num_available_chunks() == rd2h.spec.num_chunks


def test_rd2h_warm_host_hit_reuses_cache_and_releases_prefiller():
    connector, _, _ = _make_scheduler(num_host_chunks=8)
    r1 = _make_remote_request("r1", num_tokens=53, token_offset=40)
    _complete_request_via_rd2h(connector, r1, expected_tokens=48, gpu_blocks=[1, 2, 3])

    r2 = _make_remote_request("r2", num_tokens=53, token_offset=40)
    assert connector.get_num_new_matched_tokens(r2, 0) == (48, True)
    meta = connector.build_connector_meta(MagicMock())
    assert not meta.rd2h.pulls
    assert meta.reqs_to_recv[_ENGINE_ID]["r2"].local_block_ids == []


@pytest.mark.parametrize("r1_succeeds", [True, False])
def test_rd2h_concurrent_duplicate_prefix_dedup_and_recovery(r1_succeeds):
    connector, _, _ = _make_scheduler(num_host_chunks=8)
    r1 = _make_remote_request("r1", num_tokens=36, token_offset=77)
    r2 = _make_remote_request("r2", num_tokens=36, token_offset=77)

    assert connector.get_num_new_matched_tokens(r1, 0) == (None, False)
    pull1 = _pull_meta(connector, "r1")
    assert pull1.rd2h_job_id is not None

    # R2 sees HIT_PENDING and defers WITHOUT releasing P.
    assert connector.get_num_new_matched_tokens(r2, 0) == (None, False)
    meta2 = connector.build_connector_meta(MagicMock())
    assert not meta2.rd2h.pulls and not meta2.reqs_to_recv

    _settle(connector, pull1.rd2h_job_id, ok=r1_succeeds)
    if r1_succeeds:
        assert connector.get_num_new_matched_tokens(r2, 0) == (32, True)
        meta3 = connector.build_connector_meta(MagicMock())
        assert not meta3.rd2h.pulls and "r2" in meta3.reqs_to_recv[_ENGINE_ID]
    else:
        assert connector.get_num_new_matched_tokens(r1, 0) == (0, False)
        assert connector.get_num_new_matched_tokens(r2, 0) == (None, False)
        assert (
            "r2" in connector.build_connector_meta(MagicMock()).rd2h.pulls[_ENGINE_ID]
        )


def test_rd2h_stage1_failure_preserves_surviving_warm_prefix():
    connector, _, _ = _make_scheduler(num_host_chunks=8)
    r1 = _make_remote_request("r1", num_tokens=34, token_offset=88)
    _complete_request_via_rd2h(connector, r1, expected_tokens=32, gpu_blocks=[1, 2])

    r2 = _make_remote_request("r2", num_tokens=66, token_offset=88)
    assert connector.get_num_new_matched_tokens(r2, 0) == (None, False)
    pull2 = _pull_meta(connector, "r2")
    assert pull2.src_block_indices == [[2, 3]]
    assert pull2.rd2h_job_id is not None
    _settle(connector, pull2.rd2h_job_id, ok=False)
    # Stage-1 already pulled transfer_id once; failure must not emit a duplicate
    # release pull for the same transfer_id.
    assert not connector.build_connector_meta(MagicMock()).reqs_to_recv

    assert connector.get_num_new_matched_tokens(r2, 0) == (32, True)


def test_rd2h_fail_alloc_sets_load_failed_preventing_retry_loop():
    connector, _, rd2h = _make_scheduler(num_host_chunks=8)
    r1 = _make_remote_request("r1", num_tokens=36, token_offset=99)
    assert connector.get_num_new_matched_tokens(r1, 0) == (None, False)
    pull = _pull_meta(connector, "r1")
    assert pull.rd2h_job_id is not None
    _settle(connector, pull.rd2h_job_id)
    assert connector.get_num_new_matched_tokens(r1, 0) == (32, True)

    connector.update_state_after_alloc(r1, _FakeBlocks([[1, 2, 3]]), 20)
    meta = connector.build_connector_meta(MagicMock())
    assert "r1" in meta.rd2h.failed_load_reqs and not meta.rd2h.h2d_jobs
    assert connector.get_num_new_matched_tokens(r1, 0) == (0, False)
    assert rd2h.manager.get_num_available_chunks() == 8


@pytest.mark.parametrize("fail_pull", [False, True])
def test_rd2h_pull_isolation_and_empty_worker_addrs_settlement(fail_pull):
    kv_cfg = _make_kv_config(num_blocks=8)
    vllm_d = _make_rd2h_vllm_config(rd2h={"cpu_bytes_to_use": 4 * 1024 * 1024})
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
            worker._handle_failed_recv({"r-iso": pull}, ["r-iso"], "simulated error")
        else:
            worker._complete_pull_task(pull)

        res = worker.get_transfer_results()
        assert res.finished_recving == set() and res.failed_recving == set()
        assert worker.get_block_ids_with_load_errors() == set()

        wmeta = worker.build_connector_worker_meta()
        assert isinstance(wmeta, MooncakeRD2HWorkerMetadata)
        assert wmeta.completed_jobs == [(42, not fail_pull)]

        # Regression: empty worker_addrs in receive_kv fail-settles both RD2H and D2D.
        worker._remote_agents["p-empty"] = {}
        worker._select_remote_workers = MagicMock(return_value={})
        pull_rd2h = PullReqMeta(
            d_req_id="r-empty",
            transfer_id="tx-empty",
            local_block_ids=[[0]],
            remote_engine_id="p-empty",
            remote_bootstrap_addr="127.0.0.1:1",
            rd2h_job_id=99,
            src_block_indices=[[0]],
        )
        worker.receive_kv("p-empty", {"r-empty": pull_rd2h})
        wmeta2 = worker.build_connector_worker_meta()
        assert isinstance(wmeta2, MooncakeRD2HWorkerMetadata)
        assert wmeta2.completed_jobs == [(99, False)]

        pull_d2d = PullReqMeta(
            d_req_id="r-d2d-empty",
            transfer_id="tx-d2d",
            local_block_ids=[[3]],
            remote_engine_id="p-empty",
            remote_bootstrap_addr="127.0.0.1:1",
        )
        worker.receive_kv("p-empty", {"r-d2d-empty": pull_d2d})
        res2 = worker.get_transfer_results()
        assert "r-d2d-empty" in res2.finished_recving
        assert 3 in worker.get_block_ids_with_load_errors()
        worker.shutdown()


def test_rd2h_multi_rank_barrier_reset_cache_and_preemption_reload():
    connector, _, rd2h = _make_scheduler(num_host_chunks=8, tp_size=2)
    req = _make_remote_request("r-tp2", num_tokens=36, token_offset=120)
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    assert connector.has_pending_push_work() and connector.reset_cache() is False

    pull = _pull_meta(connector, "r-tp2")
    assert pull.rd2h_job_id is not None
    _settle(connector, pull.rd2h_job_id, count=1, ok=True)
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    assert connector.reset_cache() is False

    _settle(connector, pull.rd2h_job_id, count=1, ok=True)
    assert not connector.has_pending_push_work()
    assert connector.get_num_new_matched_tokens(req, 0) == (32, True)
    connector.update_state_after_alloc(req, _FakeBlocks([[1, 2]]), 32)
    h2d_job = next(iter(connector.build_connector_meta(MagicMock()).rd2h.h2d_jobs))
    _settle(connector, h2d_job, count=2, ok=True)

    # Preemption reloads cleanly from warm host DRAM.
    assert connector.get_num_new_matched_tokens(req, 0) == (32, True)
    connector.request_finished_all_groups(req, ([],))
    assert connector.reset_cache() is True
    assert rd2h.manager.get_num_available_chunks() == rd2h.spec.num_chunks
