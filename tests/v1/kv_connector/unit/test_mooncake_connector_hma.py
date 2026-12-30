# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for MooncakeConnector HMA (Hybrid Memory Architecture) support.

Covers sliding-window clipping, multi-group metadata shape, multi-group
send trimming, and group counts when planning transfers.
"""

import asyncio
import ctypes
from dataclasses import replace
from unittest.mock import AsyncMock, patch

import msgspec
import pytest
import torch

from vllm.config import ParallelConfig, set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.config import (
    resolve_connector_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    KVConnectorRole,
    MooncakeConnector,
    MooncakeConnectorMetadata,
    MooncakeConnectorScheduler,
    MooncakeXferResponse,
    MooncakeXferResponseStatus,
    PullReqMeta,
    SendBlockMeta,
    TransferRegion,
    TransferRequest,
    plan_transfer_descriptors,
)
from vllm.v1.hisparse import runtime as hisparse_runtime
from vllm.v1.hisparse.backend import CUDAHiSparseBackend
from vllm.v1.hisparse.binding import allocate_hisparse_kv_caches
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayout,
    KVCacheTensor,
    KVCacheViews,
    MLAAttentionSpec,
)

from .offloading_connector.utils import make_kv_cache_group
from .test_mooncake_connector import (
    _allocate_kv_caches,
    _make_packed_mla_kv_cache_config,
    _test_plan,
    _xfer_meta,
    mooncake_register_worker,
    patch_worker_dependencies,
)
from .utils import (
    create_request,
    create_vllm_config,
    make_kv_cache_config,
    maybe_update_block_size,
)


# ---------------------------------------------------------------------------
#  test_sw_sizes: blocks_per_sw computed from KVCacheConfig
# ---------------------------------------------------------------------------
@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "swa_enabled,expected_blocks_per_sw",
    [
        # SWA enabled: full attention (0) + sliding window (2048/16=128+1)
        (True, [0, 128 + 1]),
        # SWA disabled: only AttentionSpec (0)
        (False, [0]),
    ],
)
def test_sw_sizes(swa_enabled, expected_blocks_per_sw):
    """blocks_per_sw is correctly computed based on SWA enabled/disabled."""
    block_size = 16
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_both",
        block_size=block_size,
    )
    # Override so HMA detection works
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    kv_cache_config = make_kv_cache_config(
        block_size=block_size, swa_enabled=swa_enabled, sw_size=2048
    )

    assert vllm_config.kv_transfer_config is not None
    scheduler = MooncakeConnectorScheduler(
        connector_config=resolve_connector_config(vllm_config.kv_transfer_config),
        vllm_config=vllm_config,
        engine_id="test-engine",
        kv_cache_config=kv_cache_config,
    )
    assert scheduler.blocks_per_sw == expected_blocks_per_sw


# ---------------------------------------------------------------------------
#  test_is_hma_required: derived from kv_cache_config groups
# ---------------------------------------------------------------------------
@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "swa_enabled,disable_hma,expected_is_hma",
    [
        (True, False, True),  # SWA group present, HMA enabled
        (True, True, False),  # SWA group present, but HMA disabled
        (False, False, False),  # FA only, HMA not needed
    ],
)
def test_is_hma_required(swa_enabled, disable_hma, expected_is_hma):
    """_is_hma_required is correctly derived from kv_cache_config."""
    block_size = 16
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_both",
        block_size=block_size,
    )
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = disable_hma
    kv_cache_config = make_kv_cache_config(
        block_size=block_size, swa_enabled=swa_enabled
    )

    assert vllm_config.kv_transfer_config is not None
    scheduler = MooncakeConnectorScheduler(
        connector_config=resolve_connector_config(vllm_config.kv_transfer_config),
        vllm_config=vllm_config,
        engine_id="test-engine",
        kv_cache_config=kv_cache_config,
    )
    assert scheduler._is_hma_required is expected_is_hma


# ---------------------------------------------------------------------------
#  Block selection for external KV transfer
# ---------------------------------------------------------------------------
@pytest.mark.cpu_test
@pytest.mark.parametrize("mode", ["request", "layerwise"])
@pytest.mark.parametrize("disable_hma", [False, True])
def test_get_exchange_clipped_blocks(mode, disable_hma):
    """Only layerwise D drops the previous Mamba state, even without scratch."""
    block_size = 16
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={"transfer_mode": mode},
        block_size=block_size,
    )
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = disable_hma
    # SW=128 tokens → 128/16 = 8 blocks + 1 = 9 blocks_per_sw
    kv_cache_config = make_kv_cache_config(
        block_size=block_size, swa_enabled=True, sw_size=128, mamba_enabled=True
    )

    assert vllm_config.kv_transfer_config is not None
    scheduler = MooncakeConnectorScheduler(
        connector_config=resolve_connector_config(vllm_config.kv_transfer_config),
        vllm_config=vllm_config,
        engine_id="test-engine",
        kv_cache_config=kv_cache_config,
    )
    assert scheduler.blocks_per_sw == [0, 9, 0]

    # FA group: 20 blocks, SW group: 20 blocks (exceeds window)
    fa_blocks = list(range(20))
    sw_blocks = list(range(100, 120))
    mamba_blocks = [120, 121]
    block_ids = (fa_blocks, sw_blocks, mamba_blocks)

    clipped = scheduler.get_exchange_clipped_blocks(block_ids)

    assert clipped[0] == fa_blocks
    assert clipped[1] == (sw_blocks if disable_hma else sw_blocks[-9:])
    assert clipped[2] == ([121] if mode == "layerwise" else mamba_blocks)


@pytest.mark.cpu_test
def test_get_exchange_clipped_blocks_noop_for_full_attention():
    """Full attention keeps all blocks."""
    block_size = 16
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_both",
        block_size=block_size,
    )
    # FA only → _is_hma_required = False
    kv_cache_config = make_kv_cache_config(block_size=block_size, swa_enabled=False)

    assert vllm_config.kv_transfer_config is not None
    scheduler = MooncakeConnectorScheduler(
        connector_config=resolve_connector_config(vllm_config.kv_transfer_config),
        vllm_config=vllm_config,
        engine_id="test-engine",
        kv_cache_config=kv_cache_config,
    )
    assert scheduler._is_hma_required is False

    block_ids = ([1, 2, 3],)
    clipped = scheduler.get_exchange_clipped_blocks(block_ids)
    assert clipped == [[1, 2, 3]]


# ---------------------------------------------------------------------------
#  test_metadata_hma_block_ids: MooncakeConnectorMetadata stores per-group IDs
# ---------------------------------------------------------------------------
@pytest.mark.cpu_test
def test_metadata_hma_block_ids():
    """MooncakeConnectorMetadata.add_new_req stores per-group block IDs."""
    metadata = MooncakeConnectorMetadata()

    # FA group: 6 blocks, SW group: 3 blocks (clipped)
    fa_blocks = [0, 1, 2, 3, 4, 5]
    sw_blocks = [10, 11, 12]

    # Test recv path
    metadata.add_new_req(
        request_id="recv-req",
        local_block_ids=[fa_blocks, sw_blocks],
        kv_transfer_params={
            "transfer_id": "recv-req",
            "remote_engine_id": "remote-engine",
            "remote_bootstrap_addr": "http://bootstrap:33333",
        },
        load_remote_cache=True,
    )

    assert "recv-req" in metadata.reqs_to_recv["remote-engine"]
    req_meta = metadata.reqs_to_recv["remote-engine"]["recv-req"]
    assert len(req_meta.local_block_ids) == 2
    assert req_meta.local_block_ids[0] == fa_blocks
    assert req_meta.local_block_ids[1] == sw_blocks

    # Test send path
    metadata.add_new_req(
        request_id="send-req",
        local_block_ids=[fa_blocks, sw_blocks],
        kv_transfer_params={
            "transfer_id": "send-req",
        },
        load_remote_cache=False,
    )

    assert "send-req" in metadata.reqs_to_send
    transfer_id, stored_blocks = metadata.reqs_to_send["send-req"]
    assert transfer_id == "send-req"
    assert len(stored_blocks) == 2
    assert stored_blocks[0] == fa_blocks
    assert stored_blocks[1] == sw_blocks


def test_multi_group_trimming():
    """Full and sliding attention take separate suffixes of the producer blocks."""
    layers = [
        TransferRegion("full", 0, 256, 256),
        TransferRegion("sliding", 0x10000, 256, 256, 1),
    ]
    request = TransferRequest(
        "d", [[10, 11, 12, 13], [20, 21, 22]], [[30, 31], [40, 41]]
    )
    src, dst, sizes, errors, msg = plan_transfer_descriptors(
        [request], _test_plan(layers, layers, (1, 1))
    )
    assert not errors and msg is None
    assert src.tolist() == [12 * 256, 0x10000 + 21 * 256]
    assert dst.tolist() == [30 * 256, 0x10000 + 40 * 256]
    assert sizes.tolist() == [512, 512]


def test_group_count_mismatch():
    layers = [TransferRegion("full", 0, 256, 256)]
    request = TransferRequest("d", [[10, 11], [20, 21]], [[30, 31]])
    src, dst, sizes, errors, msg = plan_transfer_descriptors(
        [request], _test_plan(layers, layers, (1, 1))
    )
    assert errors == ["d"] and msg == "KV group count mismatch"
    assert src.size == dst.size == sizes.size == 0


# ---------------------------------------------------------------------------
#  test_request_finished_with_hma_groups
# ---------------------------------------------------------------------------
@pytest.mark.cpu_test
def test_request_finished_with_hma_groups():
    """request_finished correctly handles per-group block_ids."""
    block_size = 16
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_producer",
        block_size=block_size,
    )
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    kv_cache_config = make_kv_cache_config(
        block_size=block_size, swa_enabled=True, sw_size=128
    )

    assert vllm_config.kv_transfer_config is not None
    scheduler = MooncakeConnectorScheduler(
        connector_config=resolve_connector_config(vllm_config.kv_transfer_config),
        vllm_config=vllm_config,
        engine_id="test-engine",
        kv_cache_config=kv_cache_config,
    )

    request = create_request(request_id=1, do_remote_decode=True)
    assert request.kv_transfer_params is not None
    request.kv_transfer_params["transfer_id"] = request.request_id

    from vllm.v1.request import RequestStatus

    request.status = RequestStatus.FINISHED_LENGTH_CAPPED

    # 2 groups: FA with 10 blocks, SW with 20 blocks (will be clipped)
    fa_blocks = list(range(10))
    sw_blocks = list(range(100, 120))
    block_ids = (fa_blocks, sw_blocks)

    delay_free, _ = scheduler.request_finished(request, block_ids)
    assert delay_free is True
    assert request.request_id in scheduler._reqs_need_send

    _, stored_blocks = scheduler._reqs_need_send[request.request_id]
    # FA: untouched
    assert stored_blocks[0] == fa_blocks
    # SW: clipped to last 9 blocks (sw_size=128, block_size=16 → 8+1=9)
    assert stored_blocks[1] == sw_blocks[-9:]


# ---------------------------------------------------------------------------
#  Worker-side load-failure reporting (HMA vs non-HMA)
# ---------------------------------------------------------------------------
def _make_kv_consumer_worker(
    swa_enabled: bool = False, kv_cache_config: KVCacheConfig | None = None
):
    block_size = maybe_update_block_size(16)
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_consumer",
        block_size=block_size,
    )
    if kv_cache_config is None:
        kv_cache_config = make_kv_cache_config(
            block_size=block_size, swa_enabled=swa_enabled
        )
    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        connector = MooncakeConnector(
            vllm_config, KVConnectorRole.WORKER, kv_cache_config
        )
    return connector.connector_worker


def _make_pull_meta(d_req_id: str, local_block_ids: list[list[int]]) -> PullReqMeta:
    return PullReqMeta(
        d_req_id=d_req_id,
        transfer_id="tx-1",
        local_block_ids=local_block_ids,
        remote_engine_id="engine-0",
        remote_bootstrap_addr="127.0.0.1:1234",
    )


# The tests below construct a MooncakeConnectorWorker, whose __init__
# requires an accelerator device, so (like the worker tests in
# test_mooncake_connector.py) they run on the GPU KV-connectors job only.
@pytest.mark.parametrize(
    "swa_enabled,expected_is_hma",
    [
        (True, True),  # multiple groups (FA + SWA)
        (False, False),  # single group, block-level reporting is unambiguous
    ],
)
def test_worker_is_hma_required(swa_enabled, expected_is_hma):
    """Worker-side _is_hma_required mirrors the scheduler's condition."""
    worker = _make_kv_consumer_worker(swa_enabled=swa_enabled)
    assert worker._is_hma_required is expected_is_hma


def test_worker_is_hma_required_multiple_full_attention_groups():
    """Two full-attention groups with different block sizes also select
    request-level failure reporting, matching the scheduler."""
    block_size = maybe_update_block_size(16)
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["layer0"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=4,
                    head_size=16,
                    dtype=torch.float16,
                ),
            ),
            make_kv_cache_group(
                ["layer1"],
                AttentionSpec(
                    block_size=2 * block_size,
                    num_kv_heads=4,
                    head_size=16,
                    dtype=torch.float16,
                ),
            ),
        ],
    )
    worker = _make_kv_consumer_worker(kv_cache_config=kv_cache_config)
    assert worker._is_hma_required


def test_worker_failed_recv_reports_request_level_failure_with_hma():
    """With HMA, load failures report the request, not ambiguous block IDs."""
    worker = _make_kv_consumer_worker(swa_enabled=True)
    assert worker._is_hma_required

    pull_meta = _make_pull_meta("d-req-1", [[1, 2], [3, 4]])
    worker._handle_failed_recv({"p-req-1": pull_meta}, ["p-req-1"], "boom")

    assert worker.get_block_ids_with_load_errors() == set()
    results = worker.get_transfer_results()
    assert results.failed_recving == {"d-req-1"}
    assert results.finished_recving == {"d-req-1"}


def test_worker_failed_recv_reports_block_ids_without_hma():
    """Without HMA, load failures keep reporting block-level errors."""
    worker = _make_kv_consumer_worker(swa_enabled=False)
    assert not worker._is_hma_required

    pull_meta = _make_pull_meta("d-req-1", [[1, 2], [3, 4]])
    worker._handle_failed_recv({"p-req-1": pull_meta}, ["p-req-1"], "boom")

    assert worker.get_block_ids_with_load_errors() == {1, 2, 3, 4}
    results = worker.get_transfer_results()
    assert results.failed_recving == set()
    assert results.finished_recving == {"d-req-1"}


@pytest.mark.parametrize("swa_enabled", [False, True])
@pytest.mark.parametrize("outcomes", [(False, True), (True, False), (False, False)])
def test_failed_receive_waits_for_every_peer(swa_enabled, outcomes):
    """A failed request keeps its destinations until the last peer completes."""
    worker = _make_kv_consumer_worker(swa_enabled=swa_enabled)
    meta = _make_pull_meta("d-req-1", [[1, 2], [3, 4]])
    meta.pull_tasks_count = 2
    error_reports = 0
    try:
        for index, successful in enumerate(outcomes):
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.FINISH,
                ok_reqs=["d-req-1"] if successful else None,
                err_reqs=None if successful else ["d-req-1"],
                err_msg=None if successful else "peer failed",
            )
            worker.process_pulling_result(response, {"d-req-1": meta})
            result = worker.get_transfer_results()
            invalid = worker.get_block_ids_with_load_errors()
            error_reports += bool(result.failed_recving or invalid)
            assert meta.pull_tasks_count == 1 - index
            assert result.finished_recving == ({"d-req-1"} if index else set())
            assert meta.failed == (not all(outcomes[: index + 1]))
            if result.failed_recving:
                assert result.failed_recving == {"d-req-1"}
            if invalid:
                assert invalid == {1, 2, 3, 4}
        assert error_reports == 1
        assert worker.get_transfer_results().finished_recving == set()
    finally:
        worker.shutdown()


_hisparse_producer_cases = pytest.mark.parametrize(
    "hisparse_producer",
    [
        (packed, tp, rank)
        for packed in (False, True)
        for tp in (1, 2, 4)
        for rank in range(tp)
    ],
    indirect=True,
)


def _hisparse_decoder_config(tp_size: int, nnodes: int = 1):
    config = create_vllm_config(
        kv_connector="MooncakeConnector", block_size=maybe_update_block_size(16)
    )
    config.parallel_config = ParallelConfig(
        tensor_parallel_size=tp_size,
        nnodes=nnodes,
        distributed_executor_backend="mp",
    )
    return config


def _layer_pages(kv_caches: KVCacheViews, name: str, num_blocks: int) -> torch.Tensor:
    """`name`'s pages as `[num_blocks, page bytes]`."""
    (span,) = kv_caches.memory.layer_spans[name]
    return kv_caches.memory.span_view(span, num_blocks).view(torch.uint8)


def _hisparse_decoder_caches(
    page: int, shared: bool, gpu_pad: int = 0
) -> tuple[KVCacheConfig, KVCacheViews, torch.Tensor, torch.Tensor]:
    """A decoder's two MLA groups: the first in the HiSparse host pool, the
    second on the device, starting `gpu_pad // 2` bytes into the allocation with
    a block stride `gpu_pad` bytes longer than one page. Returns the host pool
    as `[8, page]` and the raw device buffer as uint8 bytes."""
    config = _make_packed_mla_kv_cache_config(8, num_groups=2)
    config.kv_cache_groups[0].host_resident = True
    config.hisparse_host_num_blocks = 8
    (source,), (indexer,) = (g.layer_names for g in config.kv_cache_groups)
    offset = gpu_pad // 2
    block = page + gpu_pad
    config.kv_cache_tensors = [
        KVCacheTensor(
            size=8 * page,
            layers=[source],
            layer_stride=8 * page,
            block_stride=page,
            host_resident=True,
        ),
        KVCacheTensor(
            size=offset + 8 * block,
            layers=[indexer],
            layer_stride=8 * block,
            block_stride=block,
            offset=offset,
        ),
    ]
    host_pool = hisparse_runtime.HiSparseHostPool(create_vllm_config(), config)
    # Only pinning the host pool needs a GPU; Mooncake registers where it is.
    with (
        patch.object(
            hisparse_runtime,
            "get_hisparse_backend",
            return_value=CUDAHiSparseBackend(),
        ),
        patch.object(hisparse_runtime, "pin_tensor"),
    ):
        kv_caches = allocate_hisparse_kv_caches(
            config,
            torch.device("cpu"),
            KVCacheLayout.LBNHC,
            [g.block_size for g in config.kv_cache_groups],
            host_pool,
        )
    config.hisparse_shared_host_pool = shared
    device, host = kv_caches.memory.base_tensors
    return (
        config,
        kv_caches,
        host.view(torch.uint8).view(8, page),
        device.view(torch.uint8),
    )


@pytest.fixture
def hisparse_producer(request):
    packed, tp, rank = request.param
    cache_config, kv_caches = _allocate_kv_caches(
        _make_packed_mla_kv_cache_config(8).kv_cache_groups,
        8,
        layout=KVCacheLayout.BLNHC if packed else KVCacheLayout.LBNHC,
    )
    # Layer i's page of block b holds 2 * b + i.
    caches = {}
    for i, name in enumerate(kv_caches):
        pages = _layer_pages(kv_caches, name, 8)
        pages.copy_(
            (torch.arange(8, dtype=torch.uint8) * 2 + i)[:, None].expand_as(pages)
        )
        caches[name] = pages
    page = pages.shape[1]
    config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_producer",
        hf_overrides={"model_type": "deepseek_v2", "kv_lora_rank": 16},
    )
    with mooncake_register_worker(
        cache_config, vllm_config=config, tp_size=tp, tp_rank=rank
    ) as (worker, _):
        worker.register_kv_caches(kv_caches)
        yield worker, caches, page


@pytest.mark.cpu_test
@_hisparse_producer_cases
@pytest.mark.parametrize(
    "decoder_tp, decoder_nnodes", [(1, 1), (2, 1), (4, 1), (8, 1), (2, 2), (8, 2)]
)
@pytest.mark.parametrize("shared", [False, True])
def test_hisparse_import_copies_uncached_pages(
    hisparse_producer, decoder_tp, decoder_nnodes, shared
):
    """Only the elected P rank copies each D rank's GPU and owned host suffixes.

    A shared host pool is owned by its node's lowest TP rank, so with D spanning
    nodes every node's pool must be filled, not only TP rank 0's."""
    producer, caches, page = hisparse_producer
    decoder_config = _hisparse_decoder_config(decoder_tp, decoder_nnodes)
    ranks_per_node = decoder_tp // decoder_nnodes
    config, kv_caches, host, gpu = _hisparse_decoder_caches(page, shared, gpu_pad=64)
    (device_reg,) = kv_caches.memory.registration_tensors[0]
    (host_reg,) = kv_caches.memory.registration_tensors[1]
    assert host_reg.nbytes < host.untyped_storage().nbytes()
    source, indexer = caches.values()
    for rank in producer.transfer_topo.handshake_target_ranks(decoder_tp):
        host.fill_(0xCC)
        gpu.fill_(0xCC)
        host_owner = rank % ranks_per_node == 0 or not shared
        sends_bytes = producer.tp_rank == rank * producer.tp_size // decoder_tp
        expected_host, expected_gpu = host.clone(), gpu.clone()
        if sends_bytes:
            if host_owner:
                expected_host[[6, 5]] = source[[2, 1]]
            expected_gpu[32:].view(8, page + 64)[[7, 2, 6], :page] = indexer[[3, 2, 1]]
        pull = _make_pull_meta("d", [[6, 5], [7, 2, 6]])
        send = SendBlockMeta("p", pull.transfer_id, [[4, 3, 2, 1]], asyncio.Event())
        with mooncake_register_worker(
            config, vllm_config=decoder_config, tp_size=decoder_tp, tp_rank=rank
        ) as (decoder, reg):
            assert producer.tp_rank in decoder.transfer_topo.handshake_target_ranks(
                producer.tp_size
            )
            decoder.register_kv_caches(kv_caches)
            meta = decoder._build_pull_metadata({"d": pull}, include_layout=True)
            expected_regs = [(device_reg.data_ptr(), device_reg.nbytes)]
            if host_owner:
                expected_regs.append((host_reg.data_ptr(), host_reg.nbytes))
            assert set(zip(*reg.call_args.args)) == set(expected_regs)
        assert pull.local_block_ids == [[6, 5], [7, 2, 6]]
        plan = producer._prepare_push_plan(meta)
        sources, destinations, lengths, errors, message = producer._plan_writes(
            [("d", send)], meta, plan
        )
        assert errors == [] and message is None
        for src, dst, length in zip(sources, destinations, lengths):
            ctypes.memmove(int(dst), int(src), int(length))
        assert torch.equal(host, expected_host)
        assert torch.equal(gpu, expected_gpu)
        assert int(lengths.sum()) == (5 if host_owner else 3) * page * sends_bytes


@pytest.mark.cpu_test
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hisparse_producer", [(True, 2, 0), (True, 2, 1)], indirect=True
)
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("producer_blocks", [[], [4, 3, 2, 1]])
async def test_hisparse_full_prefix_hit_completes_without_writes(
    hisparse_producer, shared, producer_blocks
):
    """Empty suffixes acknowledge every peer and release P without touching D."""
    producer, caches, page = hisparse_producer
    config, kv_caches, host, gpu = _hisparse_decoder_caches(page, shared)
    (device_reg,) = kv_caches.memory.registration_tensors[0]
    (host_reg,) = kv_caches.memory.registration_tensors[1]
    assert host_reg.nbytes < host.untyped_storage().nbytes()
    announcement = MooncakeConnectorMetadata()
    announcement.add_new_req("p", [], {"transfer_id": "tx-1"}, False)
    await producer.record_send_reqs(announcement)
    completed = MooncakeConnectorMetadata()
    completed.add_new_req("p", [producer_blocks], {"transfer_id": "tx-1"}, False)
    await producer.record_send_reqs(completed)
    ranks = producer.transfer_topo.handshake_target_ranks(4)
    sock = AsyncMock()
    with patch.object(producer.transfer_backend, "transfer_sync_arrays") as write:
        for index, rank in enumerate(ranks):
            host.fill_(0xCC)
            gpu.fill_(0xDD)
            pull = _make_pull_meta("d", [[], []])
            pull.pull_tasks_count = 1
            with mooncake_register_worker(
                config,
                vllm_config=_hisparse_decoder_config(4),
                tp_size=4,
                tp_rank=rank,
            ) as (decoder, reg):
                decoder.register_kv_caches(kv_caches)
                expected_regs = [(device_reg.data_ptr(), device_reg.nbytes)]
                if rank == 0 or not shared:
                    expected_regs.append((host_reg.data_ptr(), host_reg.nbytes))
                assert set(zip(*reg.call_args.args)) == set(expected_regs)
                meta = decoder._build_pull_metadata({"d": pull}, include_layout=True)
                await producer.send_kv_to_decode(b"decoder", sock, meta)
                response = producer._xfer_resp_decoder.decode(
                    sock.send_multipart.call_args.args[0][1]
                )
                assert response.status == MooncakeXferResponseStatus.FINISH
                assert response.ok_reqs == ["d"] and not response.err_reqs
                pending = {"d": pull}
                decoder.process_pulling_result(response, pending)
                assert pending == {} and pull.pull_tasks_count == 0
                assert decoder.get_transfer_results().finished_recving == set()
                assert decoder.get_block_ids_with_load_errors() == set()
                reg.assert_called_once()
            assert torch.all(host == 0xCC) and torch.all(gpu == 0xDD)
            expected = {"p"} if index == len(ranks) - 1 else set()
            assert producer.get_transfer_results().finished_sending == expected
        write.assert_not_called()
    assert "tx-1" not in producer.reqs_need_send
    assert producer.get_transfer_results().finished_sending == set()


@pytest.mark.cpu_test
@_hisparse_producer_cases
def test_hisparse_import_rejects_incompatible_layout(hisparse_producer):
    """An incompatible indexer payload must reject the entire peer layout."""
    producer, _, page = hisparse_producer
    targets = torch.zeros((2, 8, page + 1), dtype=torch.uint8)
    regions = [
        msgspec.structs.replace(
            region,
            base_addr=targets[i].data_ptr(),
            block_stride=page + 1,
            page_size=page + i,
            group_index=i,
        )
        for i, region in enumerate(producer.registered_regions)
    ]
    meta = _xfer_meta(regions, {"d": ("x", [[5, 6], [7]])})
    meta.remote_tp_size = 2
    with pytest.raises(ValueError) as exc:
        producer._prepare_push_plan(meta)
    error = str(exc.value)
    assert error == (
        "Region-mapped source and destination payloads differ "
        f"for layer {regions[1].layer_name}: source={page}, destination={page + 1}"
    )


@pytest.mark.cpu_test
def test_hisparse_producer_pp_import_and_validation():
    """Producer PP stages copy their own layers to a PP1 HiSparse decoder."""
    spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.uint8
    )
    page = spec.page_size_bytes
    stages = [0, 1]
    stage_names = [
        (f"model.layers.{s}.mla_attn", f"model.layers.{s}.indexer") for s in stages
    ]
    d_cfg = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[
            KVCacheTensor(
                size=len(stages) * 8 * page,
                layers=[n[0] for n in stage_names],
                layer_stride=8 * page,
                block_stride=page,
                host_resident=True,
            ),
            KVCacheTensor(
                size=len(stages) * 8 * page,
                layers=[n[1] for n in stage_names],
                layer_stride=8 * page,
                block_stride=page,
            ),
        ],
        kv_cache_groups=[
            make_kv_cache_group([n[0] for n in stage_names], spec),
            make_kv_cache_group([n[1] for n in stage_names], spec),
        ],
    )
    d_cfg.kv_cache_groups[0].host_resident = True
    d_cfg.hisparse_host_num_blocks = 8

    host_pool = hisparse_runtime.HiSparseHostPool(create_vllm_config(), d_cfg)
    with (
        patch.object(
            hisparse_runtime,
            "get_hisparse_backend",
            return_value=CUDAHiSparseBackend(),
        ),
        patch.object(hisparse_runtime, "pin_tensor"),
    ):
        d_kv_caches = allocate_hisparse_kv_caches(
            d_cfg,
            torch.device("cpu"),
            KVCacheLayout.LBNHC,
            [g.block_size for g in d_cfg.kv_cache_groups],
            host_pool,
        )
    d_cfg.hisparse_shared_host_pool = True
    hosts = [_layer_pages(d_kv_caches, stage_names[s][0], 8) for s in stages]
    gpus = [_layer_pages(d_kv_caches, stage_names[s][1], 8) for s in stages]
    for buf in hosts + gpus:
        buf.fill_(0xCC)

    p_vllm = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_producer",
        hf_overrides={"model_type": "deepseek_v2", "kv_lora_rank": 16},
    )
    p_vllm.parallel_config = ParallelConfig(pipeline_parallel_size=2)

    d_vllm = create_vllm_config(
        kv_connector="MooncakeConnector",
        block_size=maybe_update_block_size(16),
        hf_overrides={"model_type": "deepseek_v2", "kv_lora_rank": 16},
    )
    d_vllm.parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
    )

    pull = _make_pull_meta("d", [[6, 5], [7, 2, 6]])
    send = SendBlockMeta("p", pull.transfer_id, [[4, 3, 2, 1]], asyncio.Event())
    with mooncake_register_worker(d_cfg, vllm_config=d_vllm, tp_size=2, tp_rank=0) as (
        decoder,
        _,
    ):
        decoder.register_kv_caches(d_kv_caches)
        meta = decoder._build_pull_metadata({"d": pull}, include_layout=True)
        assert len(meta.regions) == len(stages) * 2

        for s in stages:
            p_cfg, p_kv_caches = _allocate_kv_caches(
                [make_kv_cache_group(list(stage_names[s]), spec)],
                8,
                layout=KVCacheLayout.LBNHC,
            )
            _layer_pages(p_kv_caches, stage_names[s][0], 8).fill_(10 + s)
            _layer_pages(p_kv_caches, stage_names[s][1], 8).fill_(20 + s)
            with mooncake_register_worker(
                p_cfg, kv_role="kv_producer", vllm_config=p_vllm
            ) as (producer, _):
                producer.register_kv_caches(p_kv_caches)
                plan = producer._prepare_push_plan(meta)
                assert plan.remapped and len(plan.by_group) == 2
                srcs, dsts, lens, errs, msg = producer._plan_writes(
                    [("d", send)], meta, plan
                )
                assert errs == [] and msg is None
                for src, dst, length in zip(srcs, dsts, lens):
                    ctypes.memmove(int(dst), int(src), int(length))
                assert torch.all(hosts[s][[6, 5]] == 10 + s)
                assert torch.all(gpus[s][[7, 2, 6]] == 20 + s)
                if s == 0:
                    pp_err = (
                        "Region-mapped imports require decoder PP1 "
                        "and unsplit MLA pages"
                    )
                    meta.remote_pp_size = 2
                    with pytest.raises(ValueError, match=pp_err):
                        producer._prepare_push_plan(meta)
                    meta.remote_pp_size = 1
                    missing = _xfer_meta(
                        [r for r in meta.regions if r.layer_name != stage_names[0][0]],
                        {"d": ("x", [[5], [6]])},
                    )
                    with pytest.raises(
                        ValueError, match="Producer has no matching destination layer"
                    ):
                        producer._prepare_push_plan(missing)
                    # Pull path: decoder is local (PP1), producer is remote (PP2).
                    p_meta = _xfer_meta(
                        producer.registered_regions, {"d": ("x", [[4, 3, 2, 1]])}
                    )
                    p_meta.remote_pp_size = 2
                    pull_plan = decoder._prepare_pull_plan(p_meta)
                    assert pull_plan.remapped and len(pull_plan.by_group) == 2
                    decoder._layout = replace(decoder._layout, pp_size=2)
                    p_meta.remote_pp_size = 1
                    with pytest.raises(ValueError, match=pp_err):
                        decoder._prepare_pull_plan(p_meta)
                    decoder._layout = replace(decoder._layout, pp_size=1)
