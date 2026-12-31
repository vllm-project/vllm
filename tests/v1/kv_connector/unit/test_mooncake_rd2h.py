# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Mooncake RD2H (Remote Device-to-Host) offloading."""

import asyncio
import contextlib
import ctypes
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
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
from vllm.distributed.kv_transfer.kv_connector.utils import (
    KVOutputAggregator,
    TransferTopology,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorRole,
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.metadata import (
    MooncakeRD2HMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector,
    MooncakeXferResponse,
    MooncakeXferResponseStatus,
    PullReqMeta,
    SendBlockMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.protocol import (
    PROTOCOL_VERSION_RD2H,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.rd2h import (
    MooncakeRD2HWorker,
    build_rd2h_spec,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.backend import (
    BatchTransferResult,
    TransferState,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
    TransferJob,
)
from vllm.utils.hashing import sha256
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import (
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.sched.output import SchedulerOutput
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
    MLAAttentionSpec,
)
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LookupResult,
    TransferResult,
)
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
    return as_single_stage(
        KVCacheConfig(
            num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
        )
    )


def _make_rd2h_vllm_config(
    *,
    kv_role: str = "kv_consumer",
    kv_load_failure_policy: str = "recompute",
    enable_kv_checksum: bool = False,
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
    vllm_config.kv_transfer_config.enable_kv_checksum = enable_kv_checksum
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
    rd2h_cfg: dict[str, Any] = {
        "cpu_bytes_to_use": per_chunk * num_host_chunks * tp_size
    }
    vllm_cfg = _make_rd2h_vllm_config(
        rd2h=rd2h_cfg,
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
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={job_id: count},
                failed_jobs=set() if ok else {job_id},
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
    job_id, job = next(iter(meta.rd2h.h2d_jobs.items()))
    assert job.sync is False
    _settle(connector, job_id)
    connector.request_finished_all_groups(req, ([],))


@contextlib.contextmanager
def _mock_pull_rpc(reply: bytes | None = None, *, on_send=None, responder=None):
    mc_mod = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector"
    mock_sock = MagicMock()
    mock_sock.__enter__.return_value = mock_sock
    inbox: list[bytes | None] = []

    async def _send(payload: bytes) -> None:
        if on_send is not None:
            on_send(payload)
        if responder is not None:
            inbox.append(await responder(payload))

    async def _recv(_sock, _mon) -> bytes | None:
        return inbox.pop(0) if responder is not None else reply

    mock_sock.send = AsyncMock(side_effect=_send)
    mock_mon = MagicMock()
    mock_mon.__enter__.return_value = mock_mon
    with (
        patch(f"{mc_mod}.make_zmq_socket", return_value=mock_sock),
        patch(f"{mc_mod}._lost_peer_monitor", return_value=mock_mon),
        patch(f"{mc_mod}._recv_unless_lost", new=AsyncMock(side_effect=_recv)),
    ):
        yield


@contextlib.contextmanager
def _rd2h_worker(*, num_blocks: int = 8, register: bool = True):
    kv_cfg = _make_kv_config(num_blocks=num_blocks)
    vllm_cfg = _make_rd2h_vllm_config(rd2h={"cpu_bytes_to_use": 4 << 20})
    with mooncake_register_worker(
        kv_cfg, kv_role="kv_consumer", vllm_config=vllm_cfg
    ) as (worker, _):
        if register:
            worker.register_kv_caches(
                _make_kv_cache_views(kv_cfg, _make_kv_caches(num_blocks))
            )
        yield worker, kv_cfg


def _make_pull(
    req_id: str,
    *,
    engine_id: str = "p0",
    blocks: list[list[int]] | None = None,
    job_id: int | None = None,
    src_indices: list[list[int]] | None = None,
) -> PullReqMeta:
    local_blocks = [[0]] if blocks is None else blocks
    return PullReqMeta(
        d_req_id=req_id,
        transfer_id=f"tx-{req_id}",
        local_block_ids=local_blocks,
        remote_engine_id=engine_id,
        remote_bootstrap_addr="127.0.0.1:1",
        rd2h_job_id=job_id,
        src_block_indices=(
            local_blocks if job_id is not None and src_indices is None else src_indices
        ),
    )


# -- Config & startup validation --


@pytest.mark.parametrize(
    ("kwargs", "dcp", "match"),
    [
        ({"rd2h": True}, 1, "dict"),
        ({"rd2h": {"cpu_bytes_to_use": 0}}, 1, "cpu_bytes_to_use"),
        ({"rd2h": {"cpu_bytes_to_use": True}}, 1, "cpu_bytes_to_use"),
        (
            {"kv_load_failure_policy": "fail", "rd2h": {"cpu_bytes_to_use": 1 << 20}},
            1,
            "recompute",
        ),
        (
            {"rd2h": {"cpu_bytes_to_use": 1 << 20, "blocks_per_chunk": 2}},
            1,
            "blocks_per_chunk=1",
        ),
        (
            {"rd2h": {"cpu_bytes_to_use": 1 << 20, "blocks_per_chunk": 1.0}},
            1,
            "blocks_per_chunk=1",
        ),
        (
            {
                "rd2h": {"cpu_bytes_to_use": 4 << 20},
                "extra_config": {"transfer_mode": "layerwise"},
            },
            1,
            "layerwise",
        ),
        (
            {
                "rd2h": {"cpu_bytes_to_use": 4 << 20},
                "extra_config": {"canonical_layout": True},
            },
            1,
            "canonical_layout",
        ),
        ({"rd2h": {"cpu_bytes_to_use": 4 << 20}}, 2, "context parallelism"),
        (
            {"rd2h": {"cpu_bytes_to_use": 4 << 20}, "enable_kv_checksum": True},
            1,
            "enable_kv_checksum",
        ),
        ({"rd2h": {"cpu_bytes_to_use": 128}}, 1, "must fit at least one chunk"),
    ],
)
def test_rd2h_spec_fails_closed_on_bad_params(kwargs, dcp, match):
    kv_cfg = _make_kv_config()
    vllm_cfg = _make_rd2h_vllm_config(**kwargs)
    vllm_cfg.parallel_config.decode_context_parallel_size = dcp
    with pytest.raises(ValueError, match=match):
        build_rd2h_spec(vllm_cfg, kv_cfg)


def test_rd2h_spec_namespaces_engine_id_and_rejects_unsupported_groups():
    kv_cfg = _make_kv_config()
    assert (
        build_rd2h_spec(
            _make_rd2h_vllm_config(
                kv_role="kv_producer", rd2h={"cpu_bytes_to_use": 1 << 20}
            ),
            kv_cfg,
        )
        is None
    )
    assert build_rd2h_spec(_make_rd2h_vllm_config(), kv_cfg) is None
    assert build_rd2h_spec(_make_rd2h_vllm_config(rd2h=False), kv_cfg) is None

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

    # Mixed replicated + sharded groups must be rejected under TP>1.
    replicated_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.float16,
        max_tp_shards=1,
    )
    sharded_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.float16,
        max_tp_shards=2,
    )
    mixed_cfg = as_single_stage(
        KVCacheConfig(
            num_blocks=16,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(["model.layers.0.self_attn"], replicated_spec),
                make_kv_cache_group(["model.layers.1.self_attn"], sharded_spec),
            ],
        )
    )
    vllm_tp2 = _make_rd2h_vllm_config(
        rd2h={"cpu_bytes_to_use": 4 * 1024 * 1024}, tp_size=2
    )
    vllm_tp2.parallel_config.distributed_executor_backend = "mp"
    with pytest.raises(ValueError, match="mixed replicated and sharded"):
        build_rd2h_spec(vllm_tp2, mixed_cfg)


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

        # Regression: layer-major host_buffer_regions cuts strictly between layer
        # slabs so no coalesced multi-block RDMA write can straddle two MRs.
        from vllm.v1.kv_offload.cpu.endpoints.local import LocalCPUEndpoint

        assert d_worker._rd2h._offload_worker is not None
        offload_worker = d_worker._rd2h._offload_worker
        assert isinstance(offload_worker._endpoint, LocalCPUEndpoint)
        assert offload_worker._endpoint._mmap_region is not None
        assert offload_worker._endpoint._mmap_region.layer_major
        slab_bytes = 8 * _group_page_bytes(kv_cfg)
        split_regions = offload_worker.host_buffer_regions(
            max_chunk_bytes=slab_bytes + 4096
        )
        assert len(split_regions) == len(_LAYER_NAMES)
        assert all(r.nbytes == slab_bytes for r in split_regions)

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
        assert xfer_meta.protocol_version == PROTOCOL_VERSION_RD2H
        assert xfer_meta.layout_id == d_worker._rd2h.host_layout.layout_id
        assert xfer_meta.req_src_block_indices == {"req-tail": [src_indices]}
        assert xfer_meta.rd2h_block_sizes == [16]
        assert xfer_meta.physical_blocks_per_group == [1]
        assert len(xfer_meta.regions) == len(_LAYER_NAMES)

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
        load_job = TransferJob(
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
    vllm_p = _make_rd2h_vllm_config(kv_role="kv_producer")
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
                gpu_regions={},
            )

        pull = _make_pull("r1", blocks=[[0]], job_id=1, src_indices=[[0]])
        xfer = d_worker._build_pull_metadata({"r1": pull}, include_layout=True)

        # Producer rejects non-full-retention groups.
        sw_attn = AttentionSpec(
            block_size=16, num_kv_heads=2, head_size=64, dtype=torch.float16
        )
        sw_cfg = as_single_stage(
            KVCacheConfig(
                num_blocks=8,
                kv_cache_tensors=[],
                kv_cache_groups=[
                    make_kv_cache_group(
                        ["model.layers.0.self_attn"],
                        SlidingWindowManager.layer_config(sw_attn, sliding_window=64),
                    )
                ],
            )
        )
        orig_p_cfg = p_worker.kv_cache_config
        p_worker.kv_cache_config = sw_cfg
        with pytest.raises(ValueError, match="full-retention"):
            p_worker._prepare_push_plan(xfer)
        p_worker.kv_cache_config = orig_p_cfg

        # Producer rejects NULL_BLOCK_ID and out-of-range indices in pairing.
        plan = p_worker._prepare_push_plan(xfer)
        for blocks, reason in (
            ([NULL_BLOCK_ID], "skipped producer block"),
            ([], "out of range"),
        ):
            send = SendBlockMeta(
                p_req_id="p1",
                transfer_id=pull.transfer_id,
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


# -- Scheduler state machine & regression tests --


def test_rd2h_lru_head_eviction_gap_pulls_exact_holes_without_stall():
    """Regression: evicted chunk 0 + resident chunks 1-2 + new chunk 3 pulls [0, 3]."""
    connector, _, rd2h = _make_scheduler(num_host_chunks=4)
    r1 = _make_remote_request("r1", num_tokens=50, token_offset=10)
    _complete_request_via_rd2h(connector, r1, expected_tokens=48, gpu_blocks=[1, 2, 3])

    # Touch [B1, B2] directly so they are fresher in LRU than B0 (without
    # touching B0 via RD2H's whole-prefix pin).
    from vllm.v1.kv_offload.base import ReqContext, make_offload_key

    b1_b2 = [
        make_offload_key(r1.block_hashes[1], 0),
        make_offload_key(r1.block_hashes[2], 0),
    ]
    touch_ctx = ReqContext(req_id="r-touch")
    rd2h.manager.prepare_load(b1_b2, [32, 48], touch_ctx)
    rd2h.manager.complete_load(b1_b2, touch_ctx)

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


@pytest.mark.parametrize("drop_all", [True, False])
def test_rd2h_invalidated_write_pending_chunk_does_not_crash_on_settle(drop_all):
    """Regression: full or partial removal during on_step_end only repins
    surviving chunks without crashing or leaking pins."""
    connector, _, rd2h = _make_scheduler(num_host_chunks=8)
    req = _make_remote_request("r-inv", num_tokens=36, token_offset=25)
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    pull = _pull_meta(connector, "r-inv")
    assert pull.rd2h_job_id is not None

    orig_on_step_end = rd2h.manager.on_step_end
    job_keys = rd2h._jobs[pull.rd2h_job_id].keys

    def on_step_end_dropping_chunks(ctx):
        res = orig_on_step_end(ctx)
        if drop_all:
            rd2h.manager.reset_cache()
        else:
            rd2h.manager._invalidate(
                [(job_keys[1], rd2h.manager._policy.get(job_keys[1]))]
            )
        return res

    with patch.object(
        rd2h.manager, "on_step_end", side_effect=on_step_end_dropping_chunks
    ):
        _settle(connector, pull.rd2h_job_id, ok=True)

    if drop_all:
        assert not rd2h._states["r-inv"].pins
        assert connector.get_num_new_matched_tokens(req, 0) == (0, False)
    else:
        assert list(rd2h._states["r-inv"].pins) == [job_keys[0]]
        assert connector.get_num_new_matched_tokens(req, 0) == (16, True)
    connector.request_finished_all_groups(req, ([],))
    assert rd2h.manager.get_num_available_chunks() == 8


@pytest.mark.parametrize(("remote_tokens", "expected"), [(32, 32), (51, 0)])
def test_rd2h_warm_prefix_respects_prefill_stop(remote_tokens, expected):
    connector, _, _ = _make_scheduler()
    seed = _make_remote_request("seed", num_tokens=50)
    _complete_request_via_rd2h(
        connector, seed, expected_tokens=48, gpu_blocks=[1, 2, 3]
    )

    req = _make_remote_request("warm", num_tokens=50)
    assert req.kv_transfer_params is not None
    req.kv_transfer_params["remote_num_tokens"] = remote_tokens
    assert connector.get_num_new_matched_tokens(req, 0) == (expected, expected > 0)
    meta = connector.build_connector_meta(SchedulerOutput.make_empty())
    assert meta.rd2h.is_empty()
    assert not meta.reqs_to_recv[_ENGINE_ID][req.request_id].local_block_ids
    # The same limit applies after releasing the producer.
    assert connector.get_num_new_matched_tokens(req, 0) == (expected, expected > 0)


@pytest.mark.parametrize(("cached", "tail"), [(0, 10), (32, 13)])
def test_rd2h_partial_suffix_only_uses_direct_pull(cached, tail):
    """A short prompt or GPU-cached prefix must keep the prefiller's tail KV."""
    connector, _, _ = _make_scheduler()
    req = _make_remote_request("tail", num_tokens=cached + tail)
    assert connector.get_num_new_matched_tokens(req, cached) == (tail, True)

    blocks = KVCacheBlocks(([KVCacheBlock(block_id=7)],))
    connector.update_state_after_alloc(req, blocks, tail)
    meta = connector.build_connector_meta(SchedulerOutput.make_empty())
    assert meta.rd2h.is_empty()
    pull = meta.reqs_to_recv[_ENGINE_ID][req.request_id]
    assert pull.local_block_ids == [[7]]
    assert pull.num_external_tokens == tail
    assert pull.rd2h_job_id is None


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

    def _masked_lookup(keys, ctx, **kwargs):
        base = orig_lookup(keys, ctx, **kwargs)
        return [
            LookupResult.MISS if k in missing_keys else r
            for k, r in zip(keys, base, strict=True)
        ]

    missing_keys = {g0_keys[3]}
    with patch.object(rd2h.manager, "lookup", side_effect=_masked_lookup):
        assert connector.get_num_new_matched_tokens(r1, 0) == (32, True)
    connector.update_state_after_alloc(r1, _FakeBlocks([[1, 2, 3, 4], [10, 11]]), 32)
    h2d_jobs = connector.build_connector_meta(MagicMock()).rd2h.h2d_jobs
    job_id, job = next(iter(h2d_jobs.items()))
    assert isinstance(job.dst_spec, GPULoadStoreSpec)
    assert job.dst_spec.group_sizes == [2, 1]
    assert list(job.dst_spec.block_ids) == [1, 2, 10]
    _settle(connector, job_id)

    # Case 2 (reload with 1 hit in g0 = 16 tokens, 1 hit in g1 = 32 tokens):
    # must round down to 0 instead of reporting 16 while loading nothing for g1.
    missing_keys = {g0_keys[1], g1_keys[1]}
    with patch.object(rd2h.manager, "lookup", side_effect=_masked_lookup):
        assert connector.get_num_new_matched_tokens(r1, 0) == (0, False)
    assert not state.pins

    connector.request_finished_all_groups(r1, ([], []))
    assert rd2h.manager.get_num_available_chunks() == rd2h.spec.num_chunks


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


@pytest.mark.parametrize("fail_pull", [False, True])
def test_rd2h_pull_isolation_and_empty_worker_addrs_settlement(fail_pull):
    with _rd2h_worker(register=False) as (worker, _):
        assert worker._rd2h is not None
        pull = _make_pull("r-iso", blocks=[[0, 1]], job_id=42)
        pull.pull_tasks_count = 2 if fail_pull else 1
        before_failed = len(worker.xfer_stats.data["num_failed_recvs"])
        if fail_pull:
            # Multi-peer failure for one request records failed_recv once.
            worker._handle_failed_recv({"r-iso": pull}, ["r-iso"], "peer 0 failed")
            worker._handle_failed_recv({"r-iso": pull}, ["r-iso"], "peer 1 failed")
            assert len(worker.xfer_stats.data["num_failed_recvs"]) == before_failed + 1
        else:
            worker._complete_pull_task(pull)

        res = worker.get_transfer_results()
        assert res.finished_recving == set() and res.failed_recving == set()
        assert worker.get_block_ids_with_load_errors() == set()

        wmeta = worker.build_connector_worker_meta()
        assert isinstance(wmeta, OffloadingWorkerMetadata)
        assert wmeta.completed_jobs == {42: 1}
        assert wmeta.failed_jobs == ({42} if fail_pull else set())

        # Regression: empty worker_addrs in receive_kv fail-settles both RD2H and D2D.
        worker._remote_agents["p-empty"] = {}
        worker._select_remote_workers = MagicMock(return_value={})
        worker.receive_kv(
            "p-empty",
            {"r-empty": _make_pull("r-empty", engine_id="p-empty", job_id=99)},
        )
        wmeta2 = worker.build_connector_worker_meta()
        assert isinstance(wmeta2, OffloadingWorkerMetadata)
        assert wmeta2.completed_jobs == {99: 1}
        assert wmeta2.failed_jobs == {99}

        worker.receive_kv(
            "p-empty",
            {
                "r-d2d-empty": _make_pull(
                    "r-d2d-empty", engine_id="p-empty", blocks=[[3]]
                )
            },
        )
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


def test_rd2h_multi_rank_cross_step_h2d_failure_triggers_recompute():
    """Rank 0 H2D failure at step 1 + rank 1 success at step 2 still fails recompute."""
    connector, _, rd2h = _make_scheduler(num_host_chunks=8, tp_size=2)
    kv_cfg = _make_kv_config(num_blocks=8)
    vllm_cfg = _make_rd2h_vllm_config(
        rd2h={"cpu_bytes_to_use": 4 * 1024 * 1024}, tp_size=2
    )
    spec = build_rd2h_spec(vllm_cfg, kv_cfg)
    assert spec is not None

    req = _make_remote_request("r-tp2-fail", num_tokens=36, token_offset=300)
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    pull = _pull_meta(connector, "r-tp2-fail")
    assert pull.rd2h_job_id is not None
    _settle(connector, pull.rd2h_job_id, count=2, ok=True)

    assert connector.get_num_new_matched_tokens(req, 0) == (32, True)
    connector.update_state_after_alloc(req, _FakeBlocks([[1, 2]]), 32)
    h2d_jobs = connector.build_connector_meta(MagicMock()).rd2h.h2d_jobs
    job_id = next(iter(h2d_jobs))

    # Two independent worker ranks draining through offload_worker.get_finished().
    workers = [
        MooncakeRD2HWorker(
            spec,
            vllm_cfg,
            kv_cfg,
            MagicMock(),
            transfer_topo=TransferTopology(
                tp_rank=r,
                tp_size=2,
                block_size=16,
                engine_id="d-tp2",
                is_mla=False,
                is_mamba=False,
                total_num_kv_heads=2,
                attn_backends=[],
            ),
        )
        for r in range(2)
    ]
    offload_mocks = [MagicMock(), MagicMock()]
    for w, om in zip(workers, offload_mocks):
        w._offload_worker = om
        w._active_h2d[job_id] = "r-tp2-fail"

    aggregator = KVOutputAggregator(expected_finished_count=2)

    def _step_output(worker: MooncakeRD2HWorker) -> SimpleNamespace:
        res = KVConnectorTransferResults()
        worker.collect_h2d_results(res)
        assert not res.failed_sync_recving
        wmeta = worker.build_connector_worker_meta()
        return SimpleNamespace(
            kv_connector_output=KVConnectorOutput(
                finished_recving=res.finished_recving or None,
                failed_recving=res.failed_recving,
                kv_connector_worker_meta=wmeta,
            )
        )

    # Step 1: rank 0 fails, rank 1 still in flight.
    offload_mocks[0].get_finished.return_value = [
        TransferResult(job_id=job_id, success=False)
    ]
    offload_mocks[1].get_finished.return_value = []
    agg1 = aggregator.aggregate([_step_output(workers[0]), _step_output(workers[1])])
    assert agg1 is not None and agg1.kv_connector_output is not None
    assert agg1.kv_connector_output.finished_recving is None
    assert agg1.kv_connector_output.failed_recving == set()
    connector.update_connector_output(agg1.kv_connector_output)
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)

    # Step 2: rank 1 succeeds -> aggregator emits finished + failed together.
    offload_mocks[0].get_finished.return_value = []
    offload_mocks[1].get_finished.return_value = [
        TransferResult(job_id=job_id, success=True)
    ]
    agg2 = aggregator.aggregate([_step_output(workers[0]), _step_output(workers[1])])
    assert agg2 is not None and agg2.kv_connector_output is not None
    assert agg2.kv_connector_output.finished_recving == {"r-tp2-fail"}
    assert agg2.kv_connector_output.failed_recving == {"r-tp2-fail"}
    connector.update_connector_output(agg2.kv_connector_output)

    # Scheduler marks load_failed so recompute does not loop back into RD2H.
    assert connector.get_num_new_matched_tokens(req, 0) == (0, False)
    assert not connector.has_pending_push_work()
    assert rd2h.manager.get_num_available_chunks() == rd2h.spec.num_chunks


@pytest.mark.parametrize("failure_mode", ["disconnect", "producer_error"])
def test_rd2h_fatal_stage1_failure_quarantines_host_chunks(failure_mode):
    """Ambiguous stage-1 disconnect or producer ERROR quarantines host chunks."""
    connector, _, rd2h = _make_scheduler(num_host_chunks=4)
    r_a = _make_remote_request("r-a", num_tokens=36, token_offset=400)
    assert connector.get_num_new_matched_tokens(r_a, 0) == (None, False)
    pull_a = _pull_meta(connector, "r-a")
    assert pull_a.rd2h_job_id is not None
    chunks_a = set(pull_a.local_block_ids[0])
    assert len(chunks_a) == 2

    with _rd2h_worker() as (worker, _):
        assert worker._rd2h is not None
        # Pre-send failure and disconnect during unacked REGISTER_LAYOUT settle
        # non-fatally (zero host chunks ever sent) without stranding tasks.
        pull_pre = _make_pull("r-pre", blocks=[[0]], job_id=77)
        pull_pre.pull_tasks_count = 1
        with patch.object(
            worker, "_build_pull_metadata", side_effect=RuntimeError("encode boom")
        ):
            asyncio.run(
                worker.receive_kv_from_single_worker(
                    "tcp://127.0.0.1:9998", {"r-pre": pull_pre}
                )
            )
        pull_unacked = _make_pull("r-unacked", blocks=[[0]], job_id=78)
        pull_unacked.pull_tasks_count = 1
        with _mock_pull_rpc(None):
            asyncio.run(
                worker.receive_kv_from_single_worker(
                    "tcp://127.0.0.1:9998", {"r-unacked": pull_unacked}
                )
            )
        wmeta_pre = worker.build_connector_worker_meta()
        assert isinstance(wmeta_pre, OffloadingWorkerMetadata)
        assert wmeta_pre.completed_jobs == {77: 1, 78: 1}
        assert wmeta_pre.failed_jobs == {77, 78} and not wmeta_pre.fatal_jobs

        # Once the peer ACKed the layout, DATA disconnect/ERROR is fatal.
        worker._rd2h.acked_layout_peers.add("tcp://127.0.0.1:9999")
        pull_a.pull_tasks_count = 1
        reply = (
            None
            if failure_mode == "disconnect"
            else worker._encoder.encode(
                MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.ERROR,
                    err_msg="TENT pending descriptors",
                )
            )
        )
        with _mock_pull_rpc(reply):
            asyncio.run(
                worker.receive_kv_from_single_worker(
                    "tcp://127.0.0.1:9999", {"r-a": pull_a}
                )
            )
        wmeta = worker.build_connector_worker_meta()
        assert isinstance(wmeta, OffloadingWorkerMetadata)
        assert wmeta.completed_jobs == {pull_a.rd2h_job_id: 1}
        assert wmeta.failed_jobs == {pull_a.rd2h_job_id}
        assert wmeta.fatal_jobs == {pull_a.rd2h_job_id}
        worker.shutdown()

    connector.update_connector_output(KVConnectorOutput(kv_connector_worker_meta=wmeta))
    assert not connector.has_pending_push_work()
    # Quarantined chunks stay permanently out of rotation even after reset_cache().
    assert connector.reset_cache() is True
    assert rd2h.manager.get_num_usable_chunks() == 2
    assert rd2h.manager.get_num_available_chunks() == 2

    r_b = _make_remote_request("r-b", num_tokens=36, token_offset=500)
    assert connector.get_num_new_matched_tokens(r_b, 0) == (None, False)
    pull_b = _pull_meta(connector, "r-b")
    assert chunks_a.isdisjoint(pull_b.local_block_ids[0])

    # A 3-chunk request sharing r_b's HIT_PENDING block exceeds the 2 usable
    # chunks and must fall back to D2D immediately instead of waiting.
    r_over = _make_remote_request("r-over", num_tokens=50, token_offset=500)
    assert connector.get_num_new_matched_tokens(r_over, 0) == (50, True)
    assert "r-over" not in rd2h._states

    # No remaining free chunks for a third 2-chunk request -> D2D fallback.
    r_c = _make_remote_request("r-c", num_tokens=36, token_offset=600)
    assert connector.get_num_new_matched_tokens(r_c, 0) == (36, True)
    assert "r-c" not in rd2h._states


def test_rd2h_missing_pp_or_tp_shard_coverage_fails_and_clears_bootstrap_cache():
    """Partial PP layers, missing producer TP shard, missing (tp, pp) stage, or
    unreported producer_tp_size=0 must fail closed and clear cached bootstrap."""
    with _rd2h_worker() as (worker, _):
        assert worker._rd2h is not None and worker._rd2h.host_layout is not None
        layout_id = worker._rd2h.host_layout.layout_id
        all_layers = [r.layer_name for r in worker._rd2h.host_layout.regions]

        def _resp(req_id: str, layers: list[str], tp_size: int, tp_rank: int):
            return MooncakeXferResponse(
                status=MooncakeXferResponseStatus.FINISH,
                ok_reqs=[req_id],
                layout_id=layout_id,
                covered_layers=layers,
                producer_tp_size=tp_size,
                producer_tp_rank=tp_rank,
            )

        # 1. P is TP2, but bootstrap only exposed rank [0] -> fails coverage &
        # evicts cache; once both ranks [0, 1] respond, commits cleanly.
        worker._remote_agents["p-tp2"] = {0: {0: "tcp://127.0.0.1:9990"}}
        worker._tp_size["p-tp2"] = 1
        pull_tp = _make_pull("r-tp-miss", engine_id="p-tp2", job_id=89)
        pull_tp.pull_tasks_count = 1
        worker.process_pulling_result(
            _resp("r-tp-miss", all_layers, 2, 0), {"r-tp-miss": pull_tp}
        )
        assert "p-tp2" not in worker._remote_agents and "p-tp2" not in worker._tp_size
        wmeta_tp = worker.build_connector_worker_meta()
        assert isinstance(wmeta_tp, OffloadingWorkerMetadata)
        assert wmeta_tp.failed_jobs == {89}

        pull_tp_ok = _make_pull("r-tp-ok", engine_id="p-tp2", job_id=90)
        pull_tp_ok.pull_tasks_count = 2
        for rank in (0, 1):
            worker.process_pulling_result(
                _resp("r-tp-ok", all_layers, 2, rank), {"r-tp-ok": pull_tp_ok}
            )
        wmeta_ok = worker.build_connector_worker_meta()
        assert isinstance(wmeta_ok, OffloadingWorkerMetadata)
        assert wmeta_ok.completed_jobs == {90: 1} and not wmeta_ok.failed_jobs

        # 3. TP2 x PP2 missing (tp1, pp1), plus unreported producer_tp_size=0.
        worker._remote_agents["p-tppp"] = {
            0: {0: "tcp://127.0.0.1:9980", 1: "tcp://127.0.0.1:9981"},
            1: {0: "tcp://127.0.0.1:9982"},
        }
        pull_tppp = _make_pull("r-tppp-miss", engine_id="p-tppp", job_id=91)
        pull_tppp.pull_tasks_count = 3
        for rank, layers in (
            (0, [all_layers[0]]),
            (0, [all_layers[1]]),
            (1, [all_layers[0]]),
        ):
            worker.process_pulling_result(
                _resp("r-tppp-miss", layers, 2, rank), {"r-tppp-miss": pull_tppp}
            )
        assert "p-tppp" not in worker._remote_agents
        pull_zero = _make_pull("r-tp-zero", engine_id="p-zero", job_id=92)
        pull_zero.pull_tasks_count = 1
        worker.process_pulling_result(
            _resp("r-tp-zero", all_layers, 0, 0), {"r-tp-zero": pull_zero}
        )
        wmeta_rest = worker.build_connector_worker_meta()
        assert isinstance(wmeta_rest, OffloadingWorkerMetadata)
        assert wmeta_rest.failed_jobs == {91, 92}
        worker.shutdown()


@pytest.mark.parametrize(
    "reject_kind",
    [
        "tp_mismatch",
        "non_divisible_tp",
        "bad_block_size",
        "layerwise",
        "legacy_main_version",
    ],
)
def test_rd2h_pre_transfer_rejection_does_not_quarantine_or_ack_layout(reject_kind):
    """Pre-transfer RD2H rejections on P return FINISH + err_reqs (layout_id=0)
    so D reclaims host chunks without quarantine, skips layout ACK, and evicts
    stale bootstrap topology."""
    connector, _, rd2h = _make_scheduler(num_host_chunks=4)
    kv_cfg = _make_kv_config(num_blocks=8)
    vllm_p = _make_rd2h_vllm_config(
        kv_role="kv_producer",
        extra_config={"transfer_mode": "layerwise"}
        if reject_kind == "layerwise"
        else None,
    )
    if reject_kind == "layerwise":
        vllm_p.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    with (
        mooncake_register_worker(kv_cfg, kv_role="kv_producer", vllm_config=vllm_p) as (
            p_worker,
            _,
        ),
        _rd2h_worker() as (d_worker, _),
    ):
        p_worker.register_kv_caches(_make_kv_cache_views(kv_cfg, _make_kv_caches(8)))
        assert d_worker._rd2h is not None and d_worker._rd2h.host_layout is not None

        req = _make_remote_request("r-rej", num_tokens=36, token_offset=410)
        assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
        pull = _pull_meta(connector, req.request_id)
        assert pull.rd2h_job_id is not None
        pull.pull_tasks_count = 1
        d_worker._remote_agents[pull.remote_engine_id] = {
            0: {0: "tcp://127.0.0.1:9977"}
        }
        d_worker._tp_size[pull.remote_engine_id] = 1
        if reject_kind == "tp_mismatch":
            d_worker.tp_size, d_worker.tp_rank = 2, 1
            d_worker.transfer_topo = replace(
                d_worker.transfer_topo, tp_rank=1, tp_size=2
            )
            d_worker._rd2h._transfer_topo = d_worker.transfer_topo
            p_worker.tp_size, p_worker.tp_rank = 2, 0
            p_worker.transfer_topo = replace(
                p_worker.transfer_topo, tp_rank=0, tp_size=2
            )
        elif reject_kind == "non_divisible_tp":
            d_worker.tp_size, d_worker.tp_rank = 4, 0
            d_worker.transfer_topo = replace(
                d_worker.transfer_topo, tp_rank=0, tp_size=4
            )
            d_worker._rd2h._transfer_topo = d_worker.transfer_topo
            p_worker.tp_size, p_worker.tp_rank = 3, 0
            p_worker.transfer_topo = replace(
                p_worker.transfer_topo, tp_rank=0, tp_size=3
            )
        elif reject_kind == "bad_block_size":
            d_worker._rd2h.host_layout = replace(
                d_worker._rd2h.host_layout, rd2h_block_sizes=[32]
            )
        elif reject_kind == "legacy_main_version":
            send_meta = SendBlockMeta(
                p_req_id="p-rej",
                transfer_id=pull.transfer_id,
                local_block_ids=[[1, 2]],
                ready=asyncio.Event(),
            )
            send_meta.ready.set()
            p_worker.reqs_need_send[pull.transfer_id] = send_meta

        wire_metas: list[Any] = []

        async def _peer_reply(payload: bytes) -> bytes:
            meta = p_worker._xfer_meta_decoder.decode(payload)
            wire_metas.append(meta)
            if (
                reject_kind == "legacy_main_version"
                and meta.protocol_version == PROTOCOL_VERSION_RD2H
            ):
                # Arbitrary ERROR text proves recovery never relies on err_msg.
                return p_worker._encoder.encode(
                    MooncakeXferResponse(
                        status=MooncakeXferResponseStatus.ERROR,
                        err_msg="legacy peer rejects unknown protocol version",
                    )
                )
            out: list[bytes] = []
            fake_sock = MagicMock()
            fake_sock.send_multipart = AsyncMock(
                side_effect=lambda parts: out.append(parts[1])
            )
            await p_worker._handle_sender_request(fake_sock, b"id", payload)
            return out[0]

        with _mock_pull_rpc(responder=_peer_reply):
            asyncio.run(
                d_worker.receive_kv_from_single_worker(
                    "tcp://127.0.0.1:9977", {req.request_id: pull}
                )
            )
        # First message is an empty-req_blocks layout handshake (no host chunks).
        assert wire_metas[0].protocol_version == PROTOCOL_VERSION_RD2H
        assert wire_metas[0].req_blocks == {}
        assert "tcp://127.0.0.1:9977" not in d_worker._rd2h.acked_layout_peers
        if reject_kind == "legacy_main_version":
            # Follow-up v0 release-only freed P's GPU KV immediately.
            assert len(wire_metas) == 2 and wire_metas[1].protocol_version == 0
            assert "p-rej" in p_worker.finished_sending_reqs
        if reject_kind in ("tp_mismatch", "non_divisible_tp"):
            assert pull.remote_engine_id not in d_worker._remote_agents
            assert pull.remote_engine_id not in d_worker._tp_size
        wmeta = d_worker.build_connector_worker_meta()
        assert isinstance(wmeta, OffloadingWorkerMetadata)
        assert wmeta.failed_jobs == {pull.rd2h_job_id} and not wmeta.fatal_jobs
        connector.update_connector_output(
            KVConnectorOutput(kv_connector_worker_meta=wmeta)
        )
        connector.request_finished_all_groups(req, ([],))
        assert rd2h.manager.get_num_usable_chunks() == 4
        assert rd2h.manager.get_num_available_chunks() == 4

        d_worker.shutdown()
        p_worker.shutdown()


def test_rd2h_layout_handshake_steady_state_and_layout_miss_rehandshake():
    """First RD2H pull handshakes with empty req_blocks then sends DATA; steady
    state skips registration; LAYOUT_MISS re-handshakes before resending DATA."""
    kv_cfg = _make_kv_config(num_blocks=8)
    vllm_p = _make_rd2h_vllm_config(kv_role="kv_producer")
    with (
        mooncake_register_worker(kv_cfg, kv_role="kv_producer", vllm_config=vllm_p) as (
            p_worker,
            _,
        ),
        _rd2h_worker() as (d_worker, _),
    ):
        p_worker.register_kv_caches(_make_kv_cache_views(kv_cfg, _make_kv_caches(8)))
        assert d_worker._rd2h is not None
        p_worker.transfer_backend.transfer_sync_arrays = lambda *a, **kw: (
            BatchTransferResult(num_ranges=len(a[2]), state=TransferState.COMPLETED)
        )

        class _InlineLoop:
            async def run_in_executor(self, _ex, func, *args):
                return func(*args)

        wire_metas: list[Any] = []

        async def _peer_reply(payload: bytes) -> bytes:
            wire_metas.append(p_worker._xfer_meta_decoder.decode(payload))
            out: list[bytes] = []
            fake_sock = MagicMock()
            fake_sock.send_multipart = AsyncMock(
                side_effect=lambda parts: out.append(parts[1])
            )
            await p_worker._handle_sender_request(fake_sock, b"id", payload)
            return out[0]

        async def _run() -> None:
            orig_loop = p_worker.sender_loop
            p_worker.sender_loop = _InlineLoop()  # type: ignore[assignment]
            try:
                # 0: first pull handshakes + DATA; 1: steady-state skips handshake;
                # 2: LAYOUT_MISS (cleared _layout_by_peer) re-handshakes & succeeds;
                # 3: in-place downgrade on same addr returns DATA ERROR (fatal, revokes
                #    ACK); 4: next request re-handshakes -> non-fatal + v0 release.
                for idx, job_id in enumerate((101, 102, 103, 104, 105)):
                    req_id = f"r-hs-{idx}"
                    pull = _make_pull(req_id, blocks=[[0]], job_id=job_id)
                    pull.pull_tasks_count = 1
                    sm = SendBlockMeta(
                        p_req_id=f"p-{idx}",
                        transfer_id=pull.transfer_id,
                        local_block_ids=[[1]],
                        ready=asyncio.Event(),
                    )
                    sm.ready.set()
                    p_worker.reqs_need_send[pull.transfer_id] = sm
                    if idx == 2:
                        p_worker._layout_by_peer.clear()
                    before = len(wire_metas)
                    if idx >= 3:

                        async def _downgraded_peer(payload: bytes) -> bytes:
                            meta = p_worker._xfer_meta_decoder.decode(payload)
                            wire_metas.append(meta)
                            if meta.protocol_version == PROTOCOL_VERSION_RD2H:
                                return p_worker._encoder.encode(
                                    MooncakeXferResponse(
                                        status=MooncakeXferResponseStatus.ERROR,
                                        err_msg="legacy main peer",
                                    )
                                )
                            out: list[bytes] = []
                            fake_sock = MagicMock()
                            fake_sock.send_multipart = AsyncMock(
                                side_effect=lambda parts: out.append(parts[1])
                            )
                            await p_worker._handle_sender_request(
                                fake_sock, b"id", payload
                            )
                            return out[0]

                        with _mock_pull_rpc(responder=_downgraded_peer):
                            await d_worker.receive_kv_from_single_worker(
                                "tcp://127.0.0.1:9979", {req_id: pull}
                            )
                    else:
                        with _mock_pull_rpc(responder=_peer_reply):
                            await d_worker.receive_kv_from_single_worker(
                                "tcp://127.0.0.1:9979", {req_id: pull}
                            )
                    sent = wire_metas[before:]
                    if idx == 0:
                        assert len(sent) == 2
                        assert sent[0].req_blocks == {} and sent[0].regions
                        assert req_id in sent[1].req_blocks and not sent[1].regions
                    elif idx == 1:
                        assert len(sent) == 1
                        assert req_id in sent[0].req_blocks and not sent[0].regions
                    elif idx == 2:
                        # DATA (LAYOUT_MISS) -> empty re-handshake -> DATA succeeds.
                        assert len(sent) == 3
                        assert req_id in sent[0].req_blocks and not sent[0].regions
                        assert sent[1].req_blocks == {} and sent[1].regions
                        assert req_id in sent[2].req_blocks and not sent[2].regions
                    elif idx == 3:
                        # First pull to downgraded peer gets DATA ERROR & revokes ACK.
                        assert len(sent) == 1 and req_id in sent[0].req_blocks
                        assert (
                            "tcp://127.0.0.1:9979"
                            not in d_worker._rd2h.acked_layout_peers
                        )
                    else:
                        # Subsequent request re-handshakes -> non-fatal + v0 release.
                        assert len(sent) == 2
                        assert sent[0].req_blocks == {} and sent[0].regions
                        assert sent[1].protocol_version == 0
                        assert "p-4" in p_worker.finished_sending_reqs
            finally:
                p_worker.sender_loop = orig_loop

        asyncio.run(_run())
        wmeta = d_worker.build_connector_worker_meta()
        assert isinstance(wmeta, OffloadingWorkerMetadata)
        assert wmeta.completed_jobs == {101: 1, 102: 1, 103: 1, 104: 1, 105: 1}
        assert wmeta.failed_jobs == {104, 105}
        assert wmeta.fatal_jobs == {104}
        d_worker.shutdown()
        p_worker.shutdown()


def test_rd2h_worker_h2d_error_handling_and_storage_guard():
    """Worker rejects KV storage replacement while H2D is in flight, records
    failed_recv stats on submit rejection/alloc failure, and settles remaining
    jobs on mid-batch submit_load exceptions."""
    with _rd2h_worker() as (worker, kv_cfg):
        rd2h_w = worker._rd2h
        assert rd2h_w is not None and rd2h_w._kv_caches is not None
        pending: list[tuple[int, bool]] = []
        fail_submit_on: int | None = None
        reject_submit_on: int | None = None

        class _FakeOffloadWorker:
            def submit_load(self, job_id, src_spec, device_ptrs, *, expedited=False):
                if job_id == fail_submit_on:
                    raise RuntimeError("descriptor alloc failed")
                if job_id == reject_submit_on:
                    return False
                pending.append((job_id, True))
                return True

            def get_finished(self):
                done, pending[:] = list(pending), []
                return [TransferResult(job_id=jid, success=ok) for jid, ok in done]

            def shutdown(self):
                pass

        def _job(req_id: str) -> TransferJob:
            return TransferJob(
                req_id=req_id,
                src_spec=CPULoadStoreSpec([0]),
                dst_spec=GPULoadStoreSpec([0], [1], [0]),
                sync=False,
            )

        orig_worker = rd2h_w._offload_worker
        rd2h_w._offload_worker = _FakeOffloadWorker()  # type: ignore[assignment]

        # Replacing KV storage while H2D is in flight fails without mutating layout.
        rd2h_w.start_h2d_and_failures(MooncakeRD2HMetadata(h2d_jobs={1: _job("r1")}))
        orig_layout_id = worker._kv_layout_id
        with pytest.raises(RuntimeError, match="does not support replacing KV storage"):
            worker.register_kv_caches(_make_kv_cache_views(kv_cfg, _make_kv_caches(8)))
        assert worker._kv_layout_id == orig_layout_id
        res = KVConnectorTransferResults()
        rd2h_w.collect_h2d_results(res)
        assert res.finished_recving == {"r1"} and not res.failed_recving
        rd2h_w.build_connector_worker_meta()

        # submit_load returning False and scheduler failed_loads record stats.
        reject_submit_on = 5
        before_failed = len(worker.xfer_stats.data["num_failed_recvs"])
        rd2h_w.start_h2d_and_failures(
            MooncakeRD2HMetadata(
                h2d_jobs={5: _job("r-reject")},
                failed_loads={"r-alloc-fail"},
            )
        )
        reject_submit_on = None
        assert len(worker.xfer_stats.data["num_failed_recvs"]) == before_failed + 2
        res_rej = KVConnectorTransferResults()
        rd2h_w.collect_h2d_results(res_rej)
        assert res_rej.failed_recving == {"r-reject", "r-alloc-fail"}
        wmeta_rej = rd2h_w.build_connector_worker_meta()
        assert wmeta_rej is not None and wmeta_rej.failed_jobs == {5}

        # Mid-batch submit_load exception settles failing + remaining jobs.
        fail_submit_on = 11
        before_exc = len(worker.xfer_stats.data["num_failed_recvs"])
        with pytest.raises(RuntimeError, match="descriptor alloc failed"):
            rd2h_w.start_h2d_and_failures(
                MooncakeRD2HMetadata(
                    h2d_jobs={10: _job("r10"), 11: _job("r11"), 12: _job("r12")}
                )
            )
        assert len(worker.xfer_stats.data["num_failed_recvs"]) == before_exc + 2
        res_sub = KVConnectorTransferResults()
        rd2h_w.collect_h2d_results(res_sub)
        assert res_sub.finished_recving == {"r10", "r11", "r12"}
        assert res_sub.failed_recving == {"r11", "r12"}
        wmeta_sub = rd2h_w.build_connector_worker_meta()
        assert wmeta_sub is not None and wmeta_sub.failed_jobs == {11, 12}

        rd2h_w._offload_worker = orig_worker
        worker.shutdown()
        assert rd2h_w._offload_worker is None and rd2h_w._kv_caches is None


def test_rd2h_non_writer_fatal_disconnect_does_not_quarantine_chunks():
    """A non-writer rank disconnecting after sending empty block lists must not
    permanently quarantine host chunks written by the host-writer rank."""
    connector, _, rd2h = _make_scheduler(num_host_chunks=4, tp_size=2)
    r_a = _make_remote_request("r-nw-fatal", num_tokens=36, token_offset=420)
    assert connector.get_num_new_matched_tokens(r_a, 0) == (None, False)
    pull_a = _pull_meta(connector, "r-nw-fatal")
    assert pull_a.rd2h_job_id is not None

    # Rank 0 (host writer) finishes writing cleanly.
    wmeta_writer = OffloadingWorkerMetadata(
        completed_jobs={pull_a.rd2h_job_id: 1},
        fatal_jobs=set(),
    )

    # Rank 1 (non-writer under replicated layout) sends empty block lists and
    # disconnects mid-RPC -> fatal=True on wire, but must not mark fatal_jobs.
    with _rd2h_worker() as (worker, _):
        assert worker._rd2h is not None
        worker._rd2h._is_host_writer = False
        worker._rd2h.acked_layout_peers.add("tcp://127.0.0.1:9999")
        pull_a.pull_tasks_count = 1
        with _mock_pull_rpc(None):
            asyncio.run(
                worker.receive_kv_from_single_worker(
                    "tcp://127.0.0.1:9999", {"r-nw-fatal": pull_a}
                )
            )
        wmeta_non_writer = worker.build_connector_worker_meta()
        assert isinstance(wmeta_non_writer, OffloadingWorkerMetadata)
        assert wmeta_non_writer.completed_jobs == {pull_a.rd2h_job_id: 1}
        assert wmeta_non_writer.failed_jobs == {pull_a.rd2h_job_id}
        assert wmeta_non_writer.fatal_jobs == set()
        worker.shutdown()

    agg = wmeta_writer.aggregate(wmeta_non_writer)
    connector.update_connector_output(KVConnectorOutput(kv_connector_worker_meta=agg))
    assert not connector.has_pending_push_work()
    # All 4 host chunks remain reusable instead of being permanently quarantined.
    assert rd2h.manager.get_num_available_chunks() == 4
    connector.request_finished_all_groups(r_a, ([],))
    assert rd2h.manager.get_num_available_chunks() == 4


def test_rd2h_gpu_only_prefix_falls_back_to_d2d_and_warm_prefix_survives_eviction():
    """GPU-only prefix falls back to D2D (no RDMA amplification or recompute),
    while host-warm prefix stays pinned across stage 1 and GPU eviction."""
    connector, _, rd2h = _make_scheduler(num_host_chunks=8)

    # D has blocks [0, 1] only on GPU -> falls back immediately to D2D, even if
    # block 0 is HIT_PENDING while later prefix blocks are MISS.
    r1 = _make_remote_request("r-gpu-only", num_tokens=66, token_offset=700)
    assert connector.get_num_new_matched_tokens(r1, 32) == (34, True)
    assert "r-gpu-only" not in rd2h._states

    r_b0 = _make_remote_request("r-b0-pend", num_tokens=18, token_offset=750)
    assert connector.get_num_new_matched_tokens(r_b0, 0) == (None, False)
    pull_b0 = _pull_meta(connector, "r-b0-pend")
    assert pull_b0.rd2h_job_id is not None
    r_pend_miss = _make_remote_request("r-pend-miss", num_tokens=66, token_offset=750)
    assert connector.get_num_new_matched_tokens(r_pend_miss, 32) == (34, True)
    assert "r-pend-miss" not in rd2h._states
    _settle(connector, pull_b0.rd2h_job_id)
    connector.request_finished_all_groups(r_b0, ([],))

    # Seed blocks [0..3] into host DRAM via a cold RD2H pull.
    r_seed = _make_remote_request("r-seed-700", num_tokens=66, token_offset=700)
    _complete_request_via_rd2h(
        connector, r_seed, expected_tokens=64, gpu_blocks=[1, 2, 3, 4]
    )

    # Request shares host-warm [0..3] + new suffix [4, 5] while GPU holds [0, 1]:
    # stage-1 pins [0..3] and pulls ONLY missing suffix [4, 5].
    r2 = _make_remote_request("r-warm-prefix", num_tokens=98, token_offset=700)
    assert connector.get_num_new_matched_tokens(r2, 32) == (None, False)
    pull2 = _pull_meta(connector, "r-warm-prefix")
    assert pull2.rd2h_job_id is not None
    assert pull2.src_block_indices == [[4, 5]]
    _settle(connector, pull2.rd2h_job_id, ok=True)

    # Even if GPU evicts [0, 1] during stage 1, retry at 0 hits all 96 tokens.
    assert connector.get_num_new_matched_tokens(r2, 0) == (96, True)
    # If GPU instead still holds [0, 1], stage-2 H2D-loads only [2..5].
    assert connector.get_num_new_matched_tokens(r2, 32) == (64, True)
    connector.update_state_after_alloc(r2, _FakeBlocks([[10, 11, 12, 13, 14, 15]]), 64)
    h2d_id2, h2d_job2 = next(
        iter(connector.build_connector_meta(MagicMock()).rd2h.h2d_jobs.items())
    )
    assert isinstance(h2d_job2.dst_spec, GPULoadStoreSpec)
    assert h2d_job2.dst_spec.block_indices == [2]
    assert list(h2d_job2.dst_spec.block_ids) == [12, 13, 14, 15]
    _settle(connector, h2d_id2, ok=True)
    connector.request_finished_all_groups(r2, ([10, 11, 12, 13, 14, 15],))

    # When GPU already holds all remote tokens (remote_full_tokens <= computed)
    # and those prefix blocks are NOT in host DRAM, drop to D2D so P's lease is
    # kept until GPU allocation commits (avoiding recompute if GPU evicts them).
    r3 = _make_remote_request("r-all-on-gpu", num_tokens=64, token_offset=900)
    assert connector.get_num_new_matched_tokens(r3, 64) == (0, False)
    assert "r-all-on-gpu" not in rd2h._states
    assert r3.kv_transfer_params is not None
    assert r3.kv_transfer_params["do_remote_prefill"] is True
    connector.update_state_after_alloc(r3, _FakeBlocks([[1, 2, 3, 4]]), 0)
    meta3 = connector.build_connector_meta(MagicMock())
    assert meta3.rd2h.is_empty()
    assert "r-all-on-gpu" in meta3.reqs_to_recv[_ENGINE_ID]
    connector.request_finished_all_groups(r3, ([],))
    assert rd2h.manager.get_num_available_chunks() == 8


def test_rd2h_warm_prefix_stays_pinned_until_gpu_alloc_prevents_recompute():
    """Releasing P on a warm hit must keep [0, start) pinned until GPU alloc
    commits so evicting block 0 from GPU during congestion cannot evict it from
    host DRAM and force full-prompt recompute."""
    connector, _, rd2h = _make_scheduler(num_host_chunks=4)
    r_seed = _make_remote_request("r-pin-seed", num_tokens=50, token_offset=810)
    _complete_request_via_rd2h(
        connector, r_seed, expected_tokens=48, gpu_blocks=[1, 2, 3]
    )

    # r_warm hits [B0, B1, B2] in host DRAM with B0 on GPU -> releases P while
    # pinning ALL 3 chunks once (reusing pins across congestion retries).
    r_warm = _make_remote_request("r-pin-warm", num_tokens=50, token_offset=810)
    with patch.object(
        rd2h.manager, "prepare_load", wraps=rd2h.manager.prepare_load
    ) as mock_prep:
        assert connector.get_num_new_matched_tokens(r_warm, 16) == (32, True)
        assert connector.get_num_new_matched_tokens(r_warm, 16) == (32, True)
        assert mock_prep.call_count == 1
    assert rd2h.manager.get_num_available_chunks() == 1
    meta_rel = connector.build_connector_meta(MagicMock())
    assert "r-pin-warm" in meta_rel.reqs_to_recv[_ENGINE_ID]

    # GPU allocation fails (congestion) while another request churns host DRAM:
    # B0 stays pinned so a 1-chunk request uses the remaining free chunk without
    # evicting B0, and a 2-chunk request cannot evict B0 either (falls back D2D).
    r_churn = _make_remote_request("r-churn-1", num_tokens=18, token_offset=9200)
    _complete_request_via_rd2h(connector, r_churn, expected_tokens=16, gpu_blocks=[4])
    r_big_churn = _make_remote_request("r-churn-2", num_tokens=34, token_offset=9300)
    assert connector.get_num_new_matched_tokens(r_big_churn, 0) == (34, True)

    # An intermediate retry with hit_tokens==0 (all 48 tokens briefly on GPU)
    # still keeps all 3 prefix pins alive until GPU allocation commits.
    assert connector.get_num_new_matched_tokens(r_warm, 48) == (0, False)
    assert rd2h.manager.get_num_available_chunks() == 1
    # Now GPU evicts B0 -> retry at num_computed_tokens=0 still hits all 48 tokens.
    assert connector.get_num_new_matched_tokens(r_warm, 0) == (48, True)
    connector.update_state_after_alloc(r_warm, _FakeBlocks([[10, 11, 12]]), 48)
    h2d_id = next(iter(connector.build_connector_meta(MagicMock()).rd2h.h2d_jobs))
    _settle(connector, h2d_id, ok=True)
    connector.request_finished_all_groups(r_warm, ([10, 11, 12],))
    assert rd2h.manager.get_num_available_chunks() == 4


def test_rd2h_async_stage2_single_pin_aligned_trim_and_dst_spec_failure():
    """Cold exact-block-multiple requests run async Stage-2, pin each chunk
    only once (Stage-1 -> Stage-2 -> alloc), support aligned trims without
    re-pinning, and preserve pins if dst_spec construction fails."""
    connector, _, rd2h = _make_scheduler(num_host_chunks=8)
    req = _make_remote_request("r-exact", num_tokens=64, token_offset=910)

    with patch.object(
        rd2h.manager, "prepare_load", wraps=rd2h.manager.prepare_load
    ) as mock_prep:
        assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
        pull = _pull_meta(connector, "r-exact")
        assert pull.rd2h_job_id is not None
        _settle(connector, pull.rd2h_job_id)
        # Stage-1 completion pinned all 4 newly landed chunks once.
        assert mock_prep.call_count == 1

        # Stage-2 planning and untrimmed allocation reuse those exact pins.
        assert connector.get_num_new_matched_tokens(req, 0) == (64, True)
        connector.update_state_after_alloc(req, _FakeBlocks([[1, 2, 3, 4]]), 64)
        assert mock_prep.call_count == 1

    meta = connector.build_connector_meta(MagicMock())
    assert len(meta.rd2h.h2d_jobs) == 1
    job_id, job = next(iter(meta.rd2h.h2d_jobs.items()))
    assert job.sync is False
    assert isinstance(job.dst_spec, GPULoadStoreSpec)
    assert list(job.dst_spec.block_ids) == [1, 2, 3, 4]
    assert job.dst_spec.group_sizes == [4]
    _settle(connector, job_id)
    connector.request_finished_all_groups(req, ([1, 2, 3, 4],))

    # Aligned trim (64 -> 32) reuses existing pins without a second prepare_load
    # and drops the unused tail pins.
    req_trim = _make_remote_request("r-exact-trim", num_tokens=64, token_offset=910)
    with patch.object(
        rd2h.manager, "prepare_load", wraps=rd2h.manager.prepare_load
    ) as mock_trim_prep:
        assert connector.get_num_new_matched_tokens(req_trim, 0) == (64, True)
        assert mock_trim_prep.call_count == 1
        connector.update_state_after_alloc(req_trim, _FakeBlocks([[5, 6, 7, 8]]), 32)
        assert mock_trim_prep.call_count == 1
    meta_trim = connector.build_connector_meta(MagicMock())
    trim_id, job_trim = next(iter(meta_trim.rd2h.h2d_jobs.items()))
    assert job_trim.sync is False
    assert isinstance(job_trim.dst_spec, GPULoadStoreSpec)
    assert list(job_trim.dst_spec.block_ids) == [5, 6]
    assert job_trim.dst_spec.group_sizes == [2]
    _settle(connector, trim_id)
    connector.request_finished_all_groups(req_trim, ([5, 6],))
    assert rd2h.manager.get_num_available_chunks() == 8

    # Misaligned trim sets load_failed and stops retries without leaking pins.
    req_bad = _make_remote_request("r-unaligned", num_tokens=64, token_offset=910)
    assert connector.get_num_new_matched_tokens(req_bad, 0) == (64, True)
    connector.update_state_after_alloc(req_bad, _FakeBlocks([[1, 2, 3, 4]]), 20)
    meta_bad = connector.build_connector_meta(MagicMock())
    assert meta_bad.rd2h.failed_loads == {"r-unaligned"} and not meta_bad.rd2h.h2d_jobs
    assert connector.get_num_new_matched_tokens(req_bad, 0) == (0, False)
    connector.request_finished_all_groups(req_bad, ([],))

    # If dst_spec construction raises (e.g. short block list), host pins stay
    # owned by _ReqState and release cleanly on request_finished.
    req_err = _make_remote_request("r-dst-err", num_tokens=64, token_offset=910)
    assert connector.get_num_new_matched_tokens(req_err, 0) == (64, True)
    with pytest.raises(AssertionError):
        connector.update_state_after_alloc(req_err, _FakeBlocks([[1, 2, 3]]), 64)
    assert len(rd2h._states["r-dst-err"].pins) == 4
    connector.request_finished_all_groups(req_err, ([],))
    assert rd2h.manager.get_num_available_chunks() == 8


@pytest.mark.parametrize("order", [("writer", "non_writer"), ("non_writer", "writer")])
def test_rd2h_tp1_to_tp2_replicated_writer_and_non_writer_release_order(order):
    """Under P TP1 -> D TP2 replicated RD2H (need_send=2), writer sends host
    blocks and non-writer sends blanked release-only lists; P releases the
    request exactly once after both ranks finish regardless of arrival order."""
    kv_cfg = _make_kv_config(num_blocks=8)
    vllm_p = _make_rd2h_vllm_config(kv_role="kv_producer")
    vllm_d = _make_rd2h_vllm_config(rd2h={"cpu_bytes_to_use": 4 << 20}, tp_size=2)
    with (
        mooncake_register_worker(kv_cfg, kv_role="kv_producer", vllm_config=vllm_p) as (
            p_worker,
            _,
        ),
        mooncake_register_worker(
            kv_cfg, kv_role="kv_consumer", vllm_config=vllm_d, tp_size=2
        ) as (
            d_worker,
            _,
        ),
    ):
        p_caches = _make_kv_caches(8, random=True)
        d_caches = _make_kv_caches(8, random=False)
        p_worker.register_kv_caches(_make_kv_cache_views(kv_cfg, p_caches))
        d_worker.register_kv_caches(_make_kv_cache_views(kv_cfg, d_caches))
        send_calls: list[tuple[int, int]] = []
        p_worker.transfer_backend.transfer_sync_arrays = lambda *a, **kw: (
            send_calls.append((len(a[2]), int(a[4].sum()))),
            BatchTransferResult(num_ranges=len(a[2]), state=TransferState.COMPLETED),
        )[1]
        assert d_worker._rd2h is not None

        class _InlineSenderLoop:
            async def run_in_executor(self, executor, func, *args):
                return func(*args)

        transfer_id = f"tx-nw-rel-{order[0]}"
        send_meta = SendBlockMeta(
            p_req_id="p-nw-rel",
            transfer_id=transfer_id,
            local_block_ids=[[1, 2]],
            ready=asyncio.Event(),
        )
        send_meta.ready.set()
        p_worker.reqs_need_send[transfer_id] = send_meta

        async def _run_order() -> None:
            orig_loop = p_worker.sender_loop
            p_worker.sender_loop = _InlineSenderLoop()  # type: ignore[assignment]
            try:
                for step_idx, role in enumerate(order):
                    is_writer = role == "writer"
                    assert d_worker._rd2h is not None
                    d_worker._rd2h._is_host_writer = is_writer
                    d_worker.tp_rank = 0 if is_writer else 1
                    d_worker.transfer_topo = replace(
                        d_worker.transfer_topo, tp_rank=d_worker.tp_rank, tp_size=2
                    )
                    d_worker._rd2h._transfer_topo = d_worker.transfer_topo
                    pull = PullReqMeta(
                        d_req_id="r-nw-rel",
                        transfer_id=transfer_id,
                        local_block_ids=[[0, 1]],
                        remote_engine_id="p0",
                        remote_bootstrap_addr="127.0.0.1:1",
                        rd2h_job_id=61,
                        src_block_indices=[[0, 1]],
                    )
                    pull.pull_tasks_count = 1
                    xfer = d_worker._build_pull_metadata(
                        {"r-nw-rel": pull}, include_layout=True
                    )
                    assert xfer.remote_tp_size == 2
                    if is_writer:
                        assert xfer.req_blocks["r-nw-rel"] == (transfer_id, [[0, 1]])
                    else:
                        assert xfer.req_blocks["r-nw-rel"] == (transfer_id, [[]])
                        assert xfer.req_src_block_indices == {"r-nw-rel": [[]]}

                    sent_payloads: list[bytes] = []
                    fake_sock = MagicMock()
                    fake_sock.send_multipart = AsyncMock(
                        side_effect=lambda parts, out=sent_payloads: out.append(
                            parts[1]
                        )
                    )
                    await p_worker.send_kv_to_decode(b"id", fake_sock, xfer)
                    assert len(sent_payloads) == 1
                    assert send_meta.need_send == 2
                    if step_idx == 0:
                        assert send_meta.sent == 1
                        assert "p-nw-rel" not in p_worker.finished_sending_reqs
                    else:
                        assert send_meta.sent == 2
                        assert "p-nw-rel" in p_worker.finished_sending_reqs

                    d_worker._rd2h.acked_layout_peers.add("tcp://127.0.0.1:9978")
                    with _mock_pull_rpc(sent_payloads[0]):
                        await d_worker.receive_kv_from_single_worker(
                            "tcp://127.0.0.1:9978", {"r-nw-rel": pull}
                        )
                    wmeta = d_worker.build_connector_worker_meta()
                    assert isinstance(wmeta, OffloadingWorkerMetadata)
                    assert wmeta.completed_jobs == {61: 1}
                    assert wmeta.failed_jobs == set()
            finally:
                p_worker.sender_loop = orig_loop

        asyncio.run(_run_order())
        # Layer-major coalesces contiguous blocks [1, 2] -> [0, 1] into 1 range/layer.
        assert send_calls == [
            (len(_LAYER_NAMES), len(_LAYER_NAMES) * 2 * _group_page_bytes(kv_cfg))
        ]

        d_worker.shutdown()
        p_worker.shutdown()
