# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for MooncakeConnector HMA (Hybrid Memory Architecture) support.

Covers sliding-window clipping, multi-group metadata shape, multi-group
send trimming, and group-count invariant checking in _build_transfer_params.
"""

import asyncio
import ctypes
from unittest.mock import AsyncMock, patch

import msgspec
import pytest
import torch

from vllm.config import ParallelConfig, set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    KVConnectorRole,
    MooncakeConnector,
    MooncakeConnectorMetadata,
    MooncakeConnectorScheduler,
    MooncakeXferMetadata,
    MooncakeXferResponse,
    MooncakeXferResponseStatus,
    PullReqMeta,
    SendBlockMeta,
    TransferRegion,
)
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
)

from .offloading_connector.utils import make_kv_cache_group
from .test_mooncake_connector import (
    FakeMooncakeWrapper,
    _make_packed_mla_kv_cache_config,
    _xfer_meta,
    mooncake_register_worker,
    patch_worker_dependencies,
)
from .utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
    maybe_update_block_size,
)


@pytest.mark.cpu_test
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("tail_tokens", [0, 1])
def test_mooncake_reuses_draft_pages_after_a_window_gap(sparse, tail_tokens):
    """Decode keeps complete Draft pages on both sides of an interior gap."""
    block_size = 16
    config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_consumer",
        block_size=block_size,
        disable_hybrid_kv_cache_manager=False,
        kv_connector_extra_config={"reuse_draft_window_pages": sparse},
    )
    cache_config = make_kv_cache_config(block_size)
    cache_config.kv_cache_groups.append(
        make_kv_cache_group(
            ["draft"],
            DFlashSlidingWindowManager.layer_config(
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=4,
                    head_size=16,
                    dtype=torch.float16,
                ),
                sliding_window=4 * block_size,
            ),
        )
    )
    scheduler = create_scheduler(config, kv_cache_config=cache_config)
    cache = scheduler.kv_cache_manager
    prompt_len = 8 * block_size + tail_tokens
    warmup = create_request(num_tokens=prompt_len, common_prefix_len=prompt_len)
    assert cache.allocate_slots(warmup, prompt_len) is not None
    target_ids, draft_ids = cache.get_block_ids(warmup.request_id)
    cache.free(warmup)
    cache.evict_blocks({draft_ids[4], draft_ids[6]})

    req = create_request(
        num_tokens=prompt_len,
        common_prefix_len=prompt_len,
        do_remote_prefill=True,
    )
    req.kv_transfer_params = {
        "do_remote_prefill": True,
        "remote_engine_id": "prefill",
        "remote_bootstrap_addr": "http://prefill:1234",
        "transfer_id": "prefill-request",
    }
    scheduler.add_request(req)
    output = scheduler.schedule()
    meta = output.kv_connector_metadata
    assert isinstance(meta, MooncakeConnectorMetadata)
    pull = meta.reqs_to_recv["prefill"][req.request_id]
    target, draft = cache.get_block_ids(req.request_id)
    assert target[:4] == target_ids[:4]
    assert len(pull.local_block_ids[1]) == (3 if sparse else 4 + tail_tokens)
    if sparse:
        assert draft[5] == draft_ids[5]
        # The last prompt token is recomputed. Its page must stay private
        # even when the full page was resident on a block-aligned prompt.
        assert (draft[7] == draft_ids[7]) == bool(tail_tokens)
        missing = [4, 6, 7 + tail_tokens]
        assert pull.local_block_ids[1] == [draft[index] for index in missing]
        assert pull.sparse_draft_blocks == {
            1: [(len(draft) - index, draft[index]) for index in missing]
        }

    scheduler.update_from_output(
        output,
        create_model_runner_output([], finished_recving={req.request_id}),
    )
    assert scheduler.schedule().num_scheduled_tokens[req.request_id] == 1
    assert cache.get_block_ids(req.request_id)[1] == draft


@pytest.mark.cpu_test
@pytest.mark.asyncio
async def test_mooncake_pairs_sparse_draft_blocks_by_position():
    """P sends exactly the selected Draft pages with unchanged Main pairing."""
    block_size = 16
    config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_producer",
        block_size=block_size,
        kv_connector_extra_config={"bootstrap_server_address": "localhost:1234"},
    )
    cache_config = make_kv_cache_config(block_size, swa_enabled=True)
    draft = cache_config.kv_cache_groups[1]
    draft.manager_config = DFlashSlidingWindowManager.config(
        sliding_window=4 * block_size
    )
    with set_current_vllm_config(config), patch_worker_dependencies():
        connector = MooncakeConnector(config, KVConnectorRole.WORKER, cache_config)
    worker = connector.connector_worker
    assert worker is not None
    try:
        send = SendBlockMeta(
            p_req_id="p",
            transfer_id="transfer",
            local_block_ids=[[11, 12], [21, 22, 23, 24]],
            ready=asyncio.Event(),
        )
        block_len = 128
        xfer = MooncakeXferMetadata(
            remote_hostname="decode",
            remote_port=1234,
            remote_tp_size=1,
            remote_tp_rank=0,
            req_blocks={"d": ("transfer", [[31], []])},
            kv_caches_base_addr=[0x3000, 0x4000],
            block_lens=[block_len, block_len],
            kv_block_lens=[block_len, block_len],
            sparse_draft_blocks={"d": {1: [(4, 41), (2, 43)]}},
        )
        xfer = msgspec.msgpack.decode(
            msgspec.msgpack.encode(xfer), type=MooncakeXferMetadata
        )
        src_regions = [
            TransferRegion("main", 0, 0x1000, block_len, block_len, 0),
            TransferRegion("draft", 1, 0x2000, block_len, block_len, 1),
        ]
        dst_regions = [
            TransferRegion("main", 0, 0x3000, block_len, block_len, 0),
            TransferRegion("draft", 1, 0x4000, block_len, block_len, 1),
        ]
        src, dst, lengths, errors, err = await worker._build_transfer_params(
            [("d", send)], xfer, src_regions, dst_regions
        )
        assert errors == [] and err is None
        assert src.tolist() == [
            0x1000 + 12 * block_len,
            0x2000 + 21 * block_len,
            0x2000 + 23 * block_len,
        ]
        assert dst.tolist() == [
            0x3000 + 31 * block_len,
            0x4000 + 41 * block_len,
            0x4000 + 43 * block_len,
        ]
        assert lengths.tolist() == [block_len] * 3

        xfer.sparse_draft_blocks["d"][1] = [(5, 41)]
        src, dst, lengths, errors, err = await worker._build_transfer_params(
            [("d", send)], xfer, src_regions, dst_regions
        )
        assert errors == ["d"]
        assert err == "Invalid sparse Draft page selection"
        assert src.size == dst.size == lengths.size == 0
    finally:
        worker.shutdown()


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

    scheduler = MooncakeConnectorScheduler(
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

    scheduler = MooncakeConnectorScheduler(
        vllm_config=vllm_config,
        engine_id="test-engine",
        kv_cache_config=kv_cache_config,
    )
    assert scheduler._is_hma_required is expected_is_hma


# ---------------------------------------------------------------------------
#  test_get_sw_clipped_blocks: sliding-window clipping logic
# ---------------------------------------------------------------------------
@pytest.mark.cpu_test
def test_get_sw_clipped_blocks():
    """get_sw_clipped_blocks clips SWA group but keeps FA group intact."""
    block_size = 16
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_both",
        block_size=block_size,
    )
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    # SW=128 tokens → 128/16 = 8 blocks + 1 = 9 blocks_per_sw
    kv_cache_config = make_kv_cache_config(
        block_size=block_size, swa_enabled=True, sw_size=128
    )

    scheduler = MooncakeConnectorScheduler(
        vllm_config=vllm_config,
        engine_id="test-engine",
        kv_cache_config=kv_cache_config,
    )
    assert scheduler.blocks_per_sw == [0, 9]

    # FA group: 20 blocks, SW group: 20 blocks (exceeds window)
    fa_blocks = list(range(20))
    sw_blocks = list(range(100, 120))
    block_ids = (fa_blocks, sw_blocks)

    clipped = scheduler.get_sw_clipped_blocks(block_ids)

    # FA: untouched (blocks_per_sw[0] = 0)
    assert clipped[0] == fa_blocks
    # SW: clipped to last 9 blocks
    assert clipped[1] == sw_blocks[-9:]
    assert len(clipped[1]) == 9


@pytest.mark.cpu_test
def test_get_sw_clipped_blocks_noop_no_hma():
    """get_sw_clipped_blocks is a no-op when HMA is not required."""
    block_size = 16
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_both",
        block_size=block_size,
    )
    # FA only → _is_hma_required = False
    kv_cache_config = make_kv_cache_config(block_size=block_size, swa_enabled=False)

    scheduler = MooncakeConnectorScheduler(
        vllm_config=vllm_config,
        engine_id="test-engine",
        kv_cache_config=kv_cache_config,
    )
    assert scheduler._is_hma_required is False

    block_ids = ([1, 2, 3],)
    clipped = scheduler.get_sw_clipped_blocks(block_ids)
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


# ---------------------------------------------------------------------------
#  test_build_transfer_params_multi_group_trimming
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.mooncake"
    ".mooncake_connector.TransferEngine",
    FakeMooncakeWrapper,
)
async def test_build_transfer_params_multi_group_trimming(monkeypatch):
    """_build_transfer_params trims per-group blocks when local > remote."""
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "5")
    block_size = maybe_update_block_size(16)
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector", kv_role="kv_producer", block_size=block_size
    )
    kv_cache_config = make_kv_cache_config(block_size=block_size, swa_enabled=True)

    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        connector = MooncakeConnector(
            vllm_config, KVConnectorRole.WORKER, kv_cache_config
        )
        worker = connector.connector_worker
        assert worker is not None

        block_len = 4096
        # Call _build_transfer_params directly (avoids send_kv_to_decode
        # async event loop complexity).
        transfer_id = "xfer-hma-trim"
        send_meta = SendBlockMeta(
            p_req_id="p-trim",
            transfer_id=transfer_id,
            # FA: 4 blocks, SW: 3 blocks (producer has more)
            local_block_ids=[[10, 11, 12, 13], [20, 21, 22]],
            ready=asyncio.Event(),
        )

        xfer_meta = MooncakeXferMetadata(
            remote_hostname="consumer-host",
            remote_port=54321,
            remote_tp_size=1,
            remote_tp_rank=0,
            req_blocks={
                "d-trim": (
                    transfer_id,
                    # FA: 2 blocks, SW: 2 blocks (consumer needs fewer)
                    [[30, 31], [40, 41]],
                )
            },
            kv_caches_base_addr=[0x2000],
            block_lens=[block_len],
            kv_block_lens=[block_len],
        )

        local_regions = [
            TransferRegion(
                layer_name="model.layers.0.self_attn",
                layer_index=0,
                base_addr=0x1000,
                block_len=block_len,
                kv_block_len=block_len,
            ),
        ]
        remote_regions = [
            TransferRegion(
                layer_name="model.layers.0.self_attn",
                layer_index=0,
                base_addr=0x2000,
                block_len=block_len,
                kv_block_len=block_len,
            ),
        ]

        ready_reqs = [("d-trim", send_meta)]
        (
            src_ptrs,
            dst_ptrs,
            lengths,
            err_reqs,
            err_msg,
        ) = await worker._build_transfer_params(
            ready_reqs, xfer_meta, local_regions, remote_regions
        )

        # No errors
        assert err_reqs == []
        assert err_msg is None
        # After trimming: FA [10..13] → last 2 → [12,13]; SW [20..22] → last 2 → [21,22]
        # Flattened: [12,13,21,22] = 4 blocks → coalesced into some transfers
        assert len(src_ptrs) > 0
        assert len(dst_ptrs) == len(src_ptrs)
        assert len(lengths) == len(src_ptrs)

        worker.shutdown()


# ---------------------------------------------------------------------------
#  test_build_transfer_params_group_count_mismatch
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.mooncake"
    ".mooncake_connector.TransferEngine",
    FakeMooncakeWrapper,
)
async def test_build_transfer_params_group_count_mismatch(monkeypatch):
    """_build_transfer_params reports an error when group counts differ."""
    monkeypatch.setenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "5")
    block_size = maybe_update_block_size(16)
    vllm_config = create_vllm_config(
        kv_connector="MooncakeConnector", kv_role="kv_producer", block_size=block_size
    )
    kv_cache_config = make_kv_cache_config(block_size=block_size, swa_enabled=True)

    with set_current_vllm_config(vllm_config), patch_worker_dependencies():
        connector = MooncakeConnector(
            vllm_config, KVConnectorRole.WORKER, kv_cache_config
        )
        worker = connector.connector_worker
        assert worker is not None

        block_len = 4096
        transfer_id = "xfer-mismatch"
        send_meta = SendBlockMeta(
            p_req_id="p-mismatch",
            transfer_id=transfer_id,
            # Producer has 2 groups
            local_block_ids=[[10, 11], [20, 21]],
            ready=asyncio.Event(),
        )

        # Consumer has only 1 group — group count mismatch
        xfer_meta = MooncakeXferMetadata(
            remote_hostname="consumer-host",
            remote_port=54321,
            remote_tp_size=1,
            remote_tp_rank=0,
            req_blocks={
                "d-mismatch": (transfer_id, [[30, 31]]),
            },
            kv_caches_base_addr=[0x2000],
            block_lens=[block_len],
            kv_block_lens=[block_len],
        )

        local_regions = [
            TransferRegion(
                layer_name="model.layers.0.self_attn",
                layer_index=0,
                base_addr=0x1000,
                block_len=block_len,
                kv_block_len=block_len,
            ),
        ]
        remote_regions = [
            TransferRegion(
                layer_name="model.layers.0.self_attn",
                layer_index=0,
                base_addr=0x2000,
                block_len=block_len,
                kv_block_len=block_len,
            ),
        ]

        ready_reqs = [("d-mismatch", send_meta)]
        (
            src_ptrs,
            dst_ptrs,
            lengths,
            err_reqs,
            err_msg,
        ) = await worker._build_transfer_params(
            ready_reqs, xfer_meta, local_regions, remote_regions
        )

        # Mismatched req is reported via err_reqs/err_msg with no transfers built.
        assert err_reqs == ["d-mismatch"]
        assert err_msg == "KV group count mismatch"
        assert src_ptrs.size == 0
        assert dst_ptrs.size == 0
        assert lengths.size == 0

        worker.shutdown()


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

    scheduler = MooncakeConnectorScheduler(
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


def test_mooncake_old_peer_cannot_complete_a_sparse_draft_pull():
    worker = _make_kv_consumer_worker(swa_enabled=True)
    try:
        pull = _make_pull_meta("decode", [[1, 2], [3, 4]])
        pull.sparse_draft_blocks = {1: [(3, 3), (1, 4)]}
        pending = {"decode": pull}
        wire = worker._build_pull_metadata(pending, include_layout=False)
        assert wire.req_blocks["decode"][1] == [[1, 2], []]
        assert wire.sparse_draft_blocks == {"decode": pull.sparse_draft_blocks}

        worker.process_pulling_result(
            MooncakeXferResponse(
                status=MooncakeXferResponseStatus.FINISH,
                ok_reqs=["decode"],
            ),
            pending,
        )
        result = worker.get_transfer_results()
        assert result.failed_recving == result.finished_recving == {"decode"}
    finally:
        worker.shutdown()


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


@pytest.fixture
def hisparse_producer(request):
    packed, tp, rank = request.param
    cache_config = _make_packed_mla_kv_cache_config(8)
    names = cache_config.kv_cache_groups[0].layer_names
    page = cache_config.kv_cache_groups[0].kv_cache_specs[names[0]].page_size_bytes
    backing = torch.arange(16, dtype=torch.uint8).repeat_interleave(page).view(8, -1)
    caches = dict(zip(names, backing.split(page, dim=1)))
    if not packed:
        caches = {name: cache.contiguous() for name, cache in caches.items()}
    config = create_vllm_config(
        kv_connector="MooncakeConnector",
        kv_role="kv_producer",
        hf_overrides={"model_type": "deepseek_v2", "kv_lora_rank": 16},
    )
    with mooncake_register_worker(
        cache_config, vllm_config=config, tp_size=tp, tp_rank=rank
    ) as (worker, _):
        worker.register_kv_caches(caches)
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
    config = _make_packed_mla_kv_cache_config(8, num_groups=2)
    config.kv_cache_groups[0].host_resident = True
    config.hisparse_host_num_blocks = 8
    config.hisparse_shared_host_pool = shared
    source, indexer = caches.values()
    for rank in producer.transfer_topo.handshake_target_ranks(decoder_tp):
        host = torch.full((8, page), 0xCC, dtype=torch.uint8)
        gpu = torch.full((8, page + 64), 0xCC, dtype=torch.uint8)
        host_owner = rank % ranks_per_node == 0 or not shared
        sends_bytes = producer.tp_rank == rank * producer.tp_size // decoder_tp
        expected_host, expected_gpu = host.clone(), gpu.clone()
        if sends_bytes:
            if host_owner:
                expected_host[[6, 5]] = source[[2, 1]]
            expected_gpu[[7, 2, 6], 32 : 32 + page] = indexer[[3, 2, 1]]
        pull = _make_pull_meta("d", [[6, 5], [7, 2, 6]])
        send = SendBlockMeta("p", pull.transfer_id, [[4, 3, 2, 1]], asyncio.Event())
        with mooncake_register_worker(
            config, vllm_config=decoder_config, tp_size=decoder_tp, tp_rank=rank
        ) as (decoder, reg):
            assert producer.tp_rank in decoder.transfer_topo.handshake_target_ranks(
                producer.tp_size
            )
            decoder.register_kv_caches(
                dict(zip(caches, (host, gpu[:, 32 : 32 + page])))
            )
            meta = decoder._build_pull_metadata({"d": pull}, include_layout=True)
            assert (host.data_ptr() in reg.call_args.args[0]) == host_owner
        assert pull.local_block_ids == [[6, 5], [7, 2, 6]]
        local, remote, error = producer._prepare_transfer_regions(meta)
        assert error is None
        sources, destinations, lengths, errors, message = asyncio.run(
            producer._build_transfer_params([("d", send)], meta, local, remote)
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
    config = _make_packed_mla_kv_cache_config(8, num_groups=2)
    config.kv_cache_groups[0].host_resident = True
    config.hisparse_host_num_blocks = 8
    config.hisparse_shared_host_pool = shared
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
            host = torch.full((8, page), 0xCC, dtype=torch.uint8)
            gpu = torch.full((8, page), 0xDD, dtype=torch.uint8)
            pull = _make_pull_meta("d", [[], []])
            pull.pull_tasks_count = 1
            with mooncake_register_worker(
                config,
                vllm_config=_hisparse_decoder_config(4),
                tp_size=4,
                tp_rank=rank,
            ) as (decoder, reg):
                decoder.register_kv_caches(dict(zip(caches, (host, gpu))))
                assert (host.data_ptr() in reg.call_args.args[0]) == (
                    rank == 0 or not shared
                )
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
    producer, caches, page = hisparse_producer
    targets = torch.zeros((2, 8, page + 1), dtype=torch.uint8)
    regions = [
        TransferRegion(name, i, targets[i].data_ptr(), page + 1, page + i, i)
        for i, name in enumerate(caches)
    ]
    meta = _xfer_meta(regions, {"d": ("x", [[5, 6], [7]])}, remote_tp_size=2)
    local, remote, error = producer._prepare_transfer_regions(meta)
    assert local == remote == []
    assert error == (
        "Region-mapped source and destination payloads differ "
        f"for layer {regions[1].layer_name}: source={page}, destination={page + 1}"
    )
