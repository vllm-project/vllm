# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for NixlConnectorScheduler with HMA and Mamba N-1 prefill."""

import gc
import queue
import threading
from collections import defaultdict
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from tests.v1.attention.utils import MockMambaBuilder
from tests.v1.core.utils import uniform_spec
from tests.v1.kv_connector.unit.utils import (
    KVCacheGroupSpec,
)
from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig, set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import _LocalDescs
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
    NixlConnectorWorker,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.hisparse import runtime as hisparse_runtime
from vllm.v1.hisparse.backend import CUDAHiSparseBackend
from vllm.v1.hisparse.binding import allocate_hisparse_kv_caches
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayout,
    KVCacheTensor,
    MLAAttentionSpec,
    get_reusable_prefix_length,
)

from .utils import (
    as_single_stage,
    create_request,
    create_vllm_config,
    make_kv_cache_config,
    make_kv_cache_group,
    make_nixl_push_scheduler,
    make_nixl_scheduler,
    maybe_update_block_size,
    pair_groups,
    pair_locals,
    region_pairs_by_index,
    remote_stage,
)


def _whole_block_descs(worker, ranks=(0,)) -> None:
    """Move every paired block whole with `ranks`, region `i`'s blocks at
    desc ids `100 * i` onward on both sides."""
    stage = remote_stage(worker, "P")
    pairs = stage.pairs
    block_len = worker.block_len_per_layer[0]
    stage.byte_ranges = [{r: [(0, 0, block_len)] for r in ranks}] * len(
        pair_locals(pairs)
    )
    # Per cache group, this side's and the peer's starting desc id.
    stage.desc_starts = {
        r: {
            group: (
                np.array(
                    [100 * local for _, local, g in pairs if g == group],
                    dtype=np.int32,
                ),
                np.array(
                    [100 * remote for remote, _, g in pairs if g == group],
                    dtype=np.int32,
                ),
            )
            for group in dict.fromkeys(pair_groups(pairs))
        }
        for r in ranks
    }
    stage.xfer_side_handles = stage.xfer_side_handles or {r: 1000 + r for r in ranks}
    stage.region_num_blocks = stage.region_num_blocks or [100] * len(pair_locals(pairs))


@pytest.fixture
def region_pull_worker():
    """Real page mapping and descriptors, with only the transport mocked."""
    worker = object.__new__(NixlConnectorWorker)
    worker.engine_id = "D"
    worker.tp_rank = 0
    worker.block_size = 64
    worker._physical_blocks_per_logical_kv_block = 1
    worker._physical_blocks_per_group = [1, 1]
    worker._remote_physical_blocks_per_group = {"P": [2]}
    worker.enable_permute_local_kv = False
    worker.enable_heterogeneous_attn_post_process = False
    worker._engine_last_active = {}
    worker._engine_clock_offset = {}
    worker._handshake_lock = threading.RLock()
    worker._handshake_futures = {}
    worker._bidirectional_kv_xfer_enabled = False
    worker._recving_transfers = {}
    worker._failed_remote_engines = set()
    worker._disconnected_remote_engines = set()
    worker._invalid_remote_engines = set()
    worker._remote_registration_generations = {}
    worker.use_mla, worker._has_mamba = True, False
    worker.dcp_size = 1
    worker.dcp_rank = 0
    spec = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
    )
    worker.kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["resident"], spec, enable_kv_transfer=False),
            KVCacheGroupSpec(["host"], spec),
            KVCacheGroupSpec(["indexer"], spec),
        ],
    )
    worker._group_spec_types = (MLAAttentionSpec, MLAAttentionSpec)
    worker._group_dcp_sharded = (True, True)
    worker._dcp_replicated_groups = set()
    worker.region_group_ids = [0, 1]
    stage = remote_stage(worker, "P")
    # The peer puts both regions in cache group 0; local groups are [0, 1].
    worker.remote_group_ids = {"P": [0, 0]}
    stage.pairs = region_pairs_by_index(2, groups=[0, 1])
    worker.num_regions = 2
    worker.block_len_per_layer = [1024, 1024]
    worker.transfer_topo = MagicMock()
    worker.transfer_topo.tp_ratio.return_value = 1
    worker.transfer_topo.block_size_ratio.return_value = 1
    worker.transfer_topo.get_engine_info.return_value = SimpleNamespace(
        remote_tp_size=4,
        remote_dcp_size=1,
        remote_block_size=64,
        remote_physical_blocks_per_logical=2,
    )
    worker.source_ranks = {"P": [(0,), (0,)]}
    worker._mixed_mem_types = True
    stage.local_descs = _LocalDescs(1, {}, dram_handle=2)
    worker.dst_num_blocks = {"P": 100, "D": 100}
    stage.region_num_blocks = [100, 100]
    stage.xfer_side_handles = {0: 3}
    # The MLA regions move whole blocks.
    _whole_block_descs(worker)
    worker._remote_agents = {"P": {(0, 0): "P-rank0"}}
    worker._engine_by_address = {("localhost", 1): "P"}
    worker._read_blocks_mixed = MagicMock()  # type: ignore[method-assign]
    worker.nixl_wrapper = MagicMock()
    return worker


@pytest.mark.cpu_test
@pytest.mark.parametrize("local_ratio,remote_ratio", [(1, 2), (2, 1), (2, 2)])
@pytest.mark.parametrize("num_tokens", [160, 224])
@pytest.mark.parametrize("cached", [0, 1])
def test_region_pull_ignores_allocation_padding(
    region_pull_worker, local_ratio, remote_ratio, num_tokens, cached
):
    """Padded capacity must not shift either the host or indexer token range."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )
    from vllm.utils.math_utils import cdiv

    worker = region_pull_worker
    worker._physical_blocks_per_logical_kv_block = local_ratio
    worker._physical_blocks_per_group = [local_ratio] * 2
    worker._remote_physical_blocks_per_group = {"P": [remote_ratio]}
    worker.transfer_topo.get_engine_info.return_value = SimpleNamespace(
        remote_tp_size=4,
        remote_dcp_size=1,
        remote_block_size=64,
        remote_physical_blocks_per_logical=remote_ratio,
    )
    local_count = cdiv(num_tokens, 64 * local_ratio)
    remote_count = cdiv(num_tokens, 64 * remote_ratio)
    # The host has a cached prefix, while the indexer still needs the full range.
    local = [
        list(range(30 + cached, 30 + local_count)),
        list(range(40, 40 + local_count)),
    ]
    metadata = NixlConnectorMetadata()
    metadata.add_new_req_to_recv(
        request_id="request",
        local_block_ids=local,
        local_num_computed_blocks=(0, cached, 0),
        awaiting_kvs=True,
        kv_transfer_params={
            "remote_engine_id": "P",
            "remote_request_id": "request-P",
            "remote_host": "localhost",
            "remote_port": 1,
            "remote_num_tokens": num_tokens,
            "remote_block_ids": [list(range(10, 10 + remote_count))],
        },
    )
    meta = metadata.reqs_to_recv["request"]
    meta.local_physical_block_ids = worker._logical_to_kernel_block_ids(
        local, [local_ratio] * 2
    )
    worker._read_blocks_for_req("request", meta)
    read = worker._read_blocks_mixed.call_args.kwargs
    source_start = 10 * remote_ratio
    # Equal layouts move whole allocated kernel blocks, padding included.
    # Otherwise `_pair_blocks` clips the transferred range at the last token.
    valid_pages = cdiv(num_tokens, 64)
    local_group0_end = (
        30 * local_ratio + valid_pages
        if local_ratio != remote_ratio
        else (30 + local_count) * local_ratio
    )
    local_group1_end = (
        100 + 40 * local_ratio + valid_pages
        if local_ratio != remote_ratio
        else 100 + (40 + local_count) * local_ratio
    )
    remote_group0_end = (
        source_start + valid_pages
        if local_ratio != remote_ratio
        else source_start + remote_count * remote_ratio
    )
    remote_group1_end = (
        100 + source_start + valid_pages
        if local_ratio != remote_ratio
        else 100 + source_start + remote_count * remote_ratio
    )
    assert read["remote_block_descs_ids"].tolist() == (
        list(range(source_start + cached * local_ratio, remote_group0_end))
        + list(range(100 + source_start, remote_group1_end))
    )
    assert read["local_block_descs_ids"].tolist() == (
        list(range((30 + cached) * local_ratio, local_group0_end))
        + list(range(100 + 40 * local_ratio, local_group1_end))
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("num_pages", [0, 3, 19])
@pytest.mark.parametrize("region_groups", [(0, 1), (1, 0, 1)])
def test_dcp_region_pull(region_pull_worker, num_pages, region_groups):
    """Read each uncached page from its DCP rank; notify ranks with no pages."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        RemoteMeta,
        ReqMeta,
    )

    worker = region_pull_worker
    worker.region_group_ids = list(region_groups)
    worker.num_regions = len(region_groups)
    stage = remote_stage(worker, "P")
    # Every peer region is in cache group 0, so local groups do not match.
    worker.remote_group_ids["P"] = [0] * (max(region_groups) + 1)
    stage.pairs = region_pairs_by_index(worker.num_regions, groups=region_groups)
    stage.region_num_blocks = [100] * worker.num_regions
    worker.block_len_per_layer = [1024] * worker.num_regions
    worker.dcp_rank = 0
    remote = worker.transfer_topo.get_engine_info.return_value
    remote.remote_tp_size = remote.remote_dcp_size = 8
    remote.remote_physical_blocks_per_logical = 1
    worker._remote_physical_blocks_per_group = {"P": [1]}
    ranks = tuple(range(8))
    worker.source_ranks["P"] = [ranks, ranks]
    remote_stage(worker, "P").xfer_side_handles = {r: 1000 + r for r in ranks}
    _whole_block_descs(worker, ranks)
    worker._remote_agents = {"P": {(0, r): f"P-rank{r}" for r in ranks}}
    # Two regions with different prefix hits, plus one padding page each.
    local = (
        [list(range(31, 31 + num_pages)), list(range(42, 41 + num_pages))]
        if num_pages
        else []
    )
    meta = ReqMeta(
        local,
        local,
        tp_size=8,
        local_num_computed_blocks=(0, 1, 2),
        remote=RemoteMeta(
            [[10, 11, 12]],
            "localhost",
            1,
            "P",
            "request-P",
            num_tokens=max(0, num_pages * 64 - 7),
        ),
    )
    worker._read_blocks_for_req("request", meta)
    reads = {
        call.kwargs["remote_xfer_side_handle"] - 1000: call.kwargs
        for call in worker._read_blocks_mixed.call_args_list
    }
    notified = {call.args[0] for call in worker.nixl_wrapper.send_notif.call_args_list}
    for rank in ranks:
        expected = [
            (region * 100 + 30 + group * 10 + page, region * 100 + 10 + page // 8)
            # Descriptors are emitted by local cache group, then by region.
            for region, group in sorted(enumerate(region_groups), key=lambda x: x[1])
            # DCP pairing has no token end, so the allocated padding page is read.
            for page in range(group + 1, num_pages + 1)
            if page % 8 == rank
        ]
        if expected:
            read = reads[rank]
            assert (
                list(zip(read["local_block_descs_ids"], read["remote_block_descs_ids"]))
                == expected
            )
            assert f"P-rank{rank}" not in notified
        else:
            assert rank not in reads and f"P-rank{rank}" in notified


@pytest.mark.cpu_test
def test_dcp_replicated_groups_follow_the_spec_not_its_type():
    """Replicated MLA draft caches are found by `dcp_sharded`, whether or not
    the draft layers are windowed."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import (
        get_dcp_replicated_group_ids,
    )

    common = dict(block_size=64, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    window = SlidingWindowManager.config(sliding_window=128)
    groups = [
        make_kv_cache_group([f"layer.{i}"], spec, manager_config=manager_config)
        for i, (spec, manager_config) in enumerate(
            [
                (MLAAttentionSpec(**common), None),
                (MLAAttentionSpec(**common), window),
                (MLAAttentionSpec(**common, dcp_sharded=False), None),
                (MLAAttentionSpec(**common, dcp_sharded=False), window),
                # Non-MLA replicated caches keep their existing transfer path.
                (AttentionSpec(**common, dcp_sharded=False), None),
            ]
        )
    ]
    assert get_dcp_replicated_group_ids(groups) == {2, 3}


@pytest.mark.cpu_test
@pytest.mark.parametrize("tp_rank", [0, 3])
@pytest.mark.parametrize("short_remote_draft", [False, True])
def test_dcp_pull_reads_replicated_draft_group_from_one_rank(
    region_pull_worker, tp_rank, short_remote_draft
):
    """A DCP prefill keeps its sliding-window MLA draft whole on every rank:
    read each target page from its DCP rank and the draft group from one rank."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        RemoteMeta,
        ReqMeta,
    )

    worker = region_pull_worker
    worker.tp_rank = tp_rank
    worker._group_spec_types = (MLAAttentionSpec, MLAAttentionSpec)
    worker._group_dcp_sharded = (True, False)
    worker._dcp_replicated_groups = {1}
    stage = remote_stage(worker, "P")
    worker.remote_group_ids = {"P": [0, 1]}
    stage.pairs = region_pairs_by_index(2, groups=[0, 1])
    remote = worker.transfer_topo.get_engine_info.return_value
    remote.remote_tp_size = remote.remote_dcp_size = 4
    remote.remote_physical_blocks_per_logical = 1
    worker._remote_physical_blocks_per_group = {"P": [1, 1]}
    ranks = tuple(range(4))
    worker.source_ranks["P"] = [ranks, ranks]
    remote_stage(worker, "P").xfer_side_handles = {r: 1000 + r for r in ranks}
    _whole_block_descs(worker, ranks)
    worker._remote_agents = {"P": {(0, r): f"P-rank{r}" for r in ranks}}
    # 8 pages: target pages are interleaved over the 4 remote DCP ranks (2 remote
    # blocks each), the draft window keeps the last 3 pages on every rank.
    local = [list(range(30, 38)), [45, 46, 47]]
    remote_draft = [22, 23] if short_remote_draft else [20, 21, 22, 23]
    meta = ReqMeta(
        local,
        local,
        tp_size=4,
        local_num_computed_blocks=(0, 0),
        remote=RemoteMeta([[10, 11], remote_draft], "localhost", 1, "P", "P-req"),
    )
    if short_remote_draft:
        # D cannot be missing draft pages that P never sent.
        with pytest.raises(AssertionError, match="decode needs 3 blocks"):
            worker._read_blocks_for_req("request", meta)
        return
    worker._read_blocks_for_req("request", meta)
    reads = {
        call.kwargs["remote_xfer_side_handle"] - 1000: list(
            zip(
                call.kwargs["local_block_descs_ids"],
                call.kwargs["remote_block_descs_ids"],
            )
        )
        for call in worker._read_blocks_mixed.call_args_list
    }
    for rank in ranks:
        expected = [(30 + rank + 4 * i, 10 + i) for i in range(2)]
        if rank == tp_rank:
            expected += [(100 + 45 + i, 100 + 21 + i) for i in range(3)]
        assert reads[rank] == expected


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "local_swa,remote_swa,local_cached_swa,expected_pairs",
    [
        # Trailing-aligned pairing skips a leading null block (0) in the
        # remote sliding-window list instead of left-aligning onto it.
        ([41, 42], [0, 11, 12], 0, [(141, 111), (142, 112)]),
        # Exact in-window list after leading-null stripping on P.
        ([41, 42], [11, 12], 0, [(141, 111), (142, 112)]),
        # Local prefix hit on the sliding-window group: pair the uncached tail.
        ([42], [11, 12], 1, [(142, 112)]),
    ],
)
def test_dcp_pull_pairs_unsharded_swa_group_from_tail(
    region_pull_worker, local_swa, remote_swa, local_cached_swa, expected_pairs
):
    """Unsharded head-sharded attention groups (e.g. a GQA sliding-window
    drafter under a DCP target) are not interleaved across DCP ranks and must
    pair from the trailing token rather than counting from token 0."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        RemoteMeta,
        ReqMeta,
    )

    worker = region_pull_worker
    worker.dcp_size = 8
    worker.dcp_rank = 2
    worker.tp_rank = 2
    worker._group_spec_types = (MLAAttentionSpec, AttentionSpec)
    worker._group_dcp_sharded = (True, False)
    worker._dcp_replicated_groups = set()
    stage = remote_stage(worker, "P")
    worker.remote_group_ids = {"P": [0, 1]}
    stage.pairs = region_pairs_by_index(2, groups=[0, 1])
    remote = worker.transfer_topo.get_engine_info.return_value
    remote.remote_tp_size = remote.remote_dcp_size = 8
    remote.remote_physical_blocks_per_logical = 1
    worker._remote_physical_blocks_per_group = {"P": [1, 1]}
    worker.source_ranks["P"] = [(2,), (2,)]
    stage.xfer_side_handles = {2: 1002}
    _whole_block_descs(worker, (2,))
    worker._remote_agents = {"P": {(0, 2): "P-rank2"}}
    local = [[30, 31], local_swa]
    meta = ReqMeta(
        local,
        local,
        tp_size=8,
        local_num_computed_blocks=(0, 0, local_cached_swa),
        remote=RemoteMeta([[10, 11], remote_swa], "localhost", 1, "P", "P-req"),
    )
    worker._read_blocks_for_req("request", meta)
    call = worker._read_blocks_mixed.call_args
    pairs = list(
        zip(
            call.kwargs["local_block_descs_ids"],
            call.kwargs["remote_block_descs_ids"],
        )
    )
    assert pairs == [(30, 10), (31, 11), *expected_pairs]


@pytest.mark.cpu_test
def test_region_pull_completion_zeros_only_own_padding(region_pull_worker):
    """Completion must preserve neighboring layers and already imported pages."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        RemoteMeta,
        ReqMeta,
    )

    worker = region_pull_worker
    # Two strided layer regions in one backing, with nonzero layer offsets.
    backing = torch.full((4, 3, 8), 7, dtype=torch.uint8)
    caches = {"host": backing[:, 1], "indexer": backing[:, 2]}
    worker.device_kv_caches = caches
    worker.region_members = [[name] for name in caches]
    worker.kv_caches_base_addr = {"D": {0: [c.data_ptr() for c in caches.values()]}}
    worker.region_num_blocks = [4, 4]
    worker.block_len_per_layer = [8, 8]
    worker.block_stride_per_layer = [24, 24]
    worker._skip_dram_xfer = False
    worker._recving_metadata = {
        "request": ReqMeta(
            local_block_ids=[[1, 2], [0, 1]],
            local_physical_block_ids=[[1, 2], [0, 1]],
            tp_size=1,
            remote=RemoteMeta([[3]], "localhost", 1, "P", "request-P"),
        )
    }
    worker._get_new_notifs = MagicMock(return_value=set())
    worker._pop_done_transfers = MagicMock(return_value=({"request"}, set()))
    worker._replicated_pcp_done_sending = set()
    worker._expired_send_reqs = set()
    worker._failed_recv_reqs = queue.Queue()
    worker._recv_failures = set()
    worker._send_pending_recv_notifs = MagicMock()
    worker._sync_device_after_direct_recv = MagicMock()
    worker.use_host_buffer = False
    worker._reqs_to_send = {}
    result = worker.get_transfer_results()
    expected = torch.full_like(backing, 7)
    expected[2, 1] = 0
    expected[1, 2] = 0
    assert torch.equal(backing, expected)
    assert result.finished_recving == {"request"}


@pytest.mark.cpu_test
def test_region_pull_completion_report_waits_for_post_processing(
    region_pull_worker, monkeypatch
):
    """With a host-pinned KV cache, a receive whose completion queues GPU
    post-processing is reported only once that work has completed: the report
    frees an aborted request's blocks, which a zero-copy pull may reuse."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        RemoteMeta,
        ReqMeta,
    )

    events: list[Any] = []

    class FakeEvent:
        def __init__(self):
            self.done = False
            events.append(self)

        def record(self):
            pass

        def query(self):
            return self.done

    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    worker = region_pull_worker
    worker._expired_send_reqs = set()
    worker.deferred_recv_report = bw.DeferredBlockRelease()
    backing = torch.full((4, 3, 8), 7, dtype=torch.uint8)
    caches = {"host": backing[:, 1], "indexer": backing[:, 2]}
    worker.device_kv_caches = caches
    worker.region_members = [[name] for name in caches]
    worker.kv_caches_base_addr = {"D": {0: [c.data_ptr() for c in caches.values()]}}
    worker.region_num_blocks = [4, 4]
    worker.block_len_per_layer = [8, 8]
    worker.block_stride_per_layer = [24, 24]
    worker._skip_dram_xfer = False
    worker._recving_metadata = {
        "request": ReqMeta(
            local_block_ids=[[1, 2], [0, 1]],
            local_physical_block_ids=[[1, 2], [0, 1]],
            tp_size=1,
            remote=RemoteMeta([[3]], "localhost", 1, "P", "request-P"),
        )
    }
    worker._get_new_notifs = MagicMock(return_value=set())
    worker._pop_done_transfers = MagicMock(return_value=({"request"}, set()))
    worker._replicated_pcp_done_sending = set()
    worker._failed_recv_reqs = queue.Queue()
    worker._recv_failures = set()
    worker._send_pending_recv_notifs = MagicMock()
    worker._sync_device_after_direct_recv = MagicMock()
    worker.use_host_buffer = False
    worker._reqs_to_send = {}

    # The zeroing is queued, so the receive is held back behind its event.
    assert worker.get_transfer_results().finished_recving == set()
    assert len(events) == 1

    worker._pop_done_transfers = MagicMock(return_value=(set(), set()))
    assert worker.get_transfer_results().finished_recving == set()
    events[0].done = True
    assert worker.get_transfer_results().finished_recving == {"request"}
    assert worker.get_transfer_results().finished_recving == set()


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "swa_enabled,expected_sw_sizes",
    [
        # SWA enabled: AttentionSpec (0) + AttentionSpec (2048/16=128)
        (True, [0, 128 + 1]),
        # SWA disabled: only AttentionSpec (0)
        (False, [0]),
    ],
)
@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler.current_platform"
)
def test_sw_sizes(mock_platform, swa_enabled, expected_sw_sizes):
    """Test sw_sizes is correctly computed based on SWA enabled/disabled."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.scheduler import (
        NixlConnectorScheduler,
    )

    mock_platform.device_type = "cpu"

    block_size = 16
    vllm_config = create_vllm_config(block_size=block_size)
    # SW 2048 tokens=>128 blocks
    kv_cache_config = make_kv_cache_config(
        block_size=block_size, swa_enabled=swa_enabled, sw_size=2048
    )

    scheduler = NixlConnectorScheduler(
        vllm_config=vllm_config,
        engine_id="test-engine",
        kv_cache_config=kv_cache_config,
    )
    # in number of blocks
    assert scheduler.blocks_per_sw == expected_sw_sizes, (
        f"Expected sw_sizes={expected_sw_sizes}, got {scheduler.blocks_per_sw}"
    )


@pytest.mark.cpu_test
def test_update_state_after_alloc_tracks_cached_blocks_per_group():
    """Hybrid SWA+FA requests can have different prefix-cache-hit counts per
    KV cache group. Each group's count must be tracked independently rather
    than collapsed to a single scalar, or DCP read-phase alignment
    (local_num_computed_blocks) would misalign one of the groups."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler import (
        NixlPullConnectorScheduler,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock

    scheduler = object.__new__(NixlPullConnectorScheduler)
    scheduler._reqs_in_batch = set()
    scheduler._reqs_need_save = {}
    scheduler._reqs_need_recv = {}
    scheduler.use_host_buffer = False
    scheduler.is_bidirectional_kv_xfer_enabled = False
    scheduler._is_hma_required = False
    scheduler.kv_cache_config = MagicMock(
        select_transfer_block_ids=lambda block_ids: block_ids
    )

    def cached(block_id):
        return KVCacheBlock(block_id=block_id, block_hash=object())

    def uncached(block_id):
        return KVCacheBlock(block_id=block_id)

    # Group 0 (full-attention): 2 of 3 blocks cached.
    # Group 1 (sliding-window): 1 of 3 blocks cached.
    blocks = KVCacheBlocks(
        blocks=(
            [cached(0), cached(1), uncached(2)],
            [cached(10), uncached(11), uncached(12)],
        )
    )

    request = create_request(do_remote_prefill=True)

    scheduler.update_state_after_alloc(request, blocks, num_external_tokens=2)

    _, _, local_num_computed_blocks, awaiting_kvs = scheduler._reqs_need_recv[
        request.request_id
    ]
    assert local_num_computed_blocks == (2, 1)
    # There are external tokens to pull, so the scheduler parks the request and
    # is waiting to see it in finished_recving.
    assert awaiting_kvs is True


@pytest.mark.cpu_test
def test_full_local_hit_is_not_awaited_by_the_scheduler():
    """A recv with num_external_tokens == 0 must not be flagged as awaited.

    The request keeps running -- there is nothing to pull, only a notification
    owed to the producer -- so the worker must not report it in
    finished_recving. Doing so trips `assert RequestStatus.is_finished` in
    _update_from_kv_xfer_finished, which only tolerates a finished recv for a
    request that is parked or already done."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler import (
        NixlPullConnectorScheduler,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock

    scheduler = object.__new__(NixlPullConnectorScheduler)
    scheduler._reqs_in_batch = set()
    scheduler._reqs_need_save = {}
    scheduler._reqs_need_recv = {}
    scheduler.use_host_buffer = False
    scheduler.is_bidirectional_kv_xfer_enabled = False
    scheduler._is_hma_required = False
    scheduler.kv_cache_config = MagicMock(
        select_transfer_block_ids=lambda block_ids: block_ids
    )

    blocks = KVCacheBlocks(blocks=([KVCacheBlock(block_id=0, block_hash=object())],))
    request = create_request(do_remote_prefill=True)

    scheduler.update_state_after_alloc(request, blocks, num_external_tokens=0)

    _, local_block_ids, _, awaiting_kvs = scheduler._reqs_need_recv[request.request_id]
    assert not local_block_ids  # full local hit: nothing to pull
    assert awaiting_kvs is False


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "local_ids,remote_ids,remote_rank,local_dcp_size,local_dcp_rank,"
    "remote_dcp_size,local_num_computed_blocks,expected_local,expected_remote",
    [
        # local more finely sharded than remote: remote's raw slice has an
        # extra tail block beyond what local's phase-aligned slice covers.
        ([100, 101, 102], [200, 201], 1, 1, 0, 2, 0, [101], [200]),
        # remote more finely sharded than local: local's raw slice has a
        # block beyond what remote's phase-aligned slice covers.
        ([100], [200], 0, 2, 1, 1, 0, [], []),
        # Asymmetric DCP with a partial prefix cache hit: the cached count
        # shifts both the local phase and the remote start position.
        ([100], [200, 201], 2, 2, 0, 4, 3, [100], [201]),
        # Equal (but active) DCP sizes still need to skip the locally cached
        # prefix from the front of remote's list.
        ([100, 101], [200, 201, 202, 203], 1, 2, 1, 2, 2, [100, 101], [202, 203]),
    ],
)
def test_pair_blocks_matches_global_dcp_positions(
    local_ids,
    remote_ids,
    remote_rank,
    local_dcp_size,
    local_dcp_rank,
    remote_dcp_size,
    local_num_computed_blocks,
    expected_local,
    expected_remote,
):
    """With DCP, blocks pair by their position in the request, past the
    blocks the local prefix cache holds."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )

    worker = object.__new__(NixlConnectorWorker)
    worker.dcp_size, worker.dcp_rank = local_dcp_size, local_dcp_rank
    worker._physical_blocks_per_group = [1]
    worker._remote_physical_blocks_per_group = {"remote": [1]}
    worker.transfer_topo = MagicMock()
    worker.transfer_topo.block_size_ratio.return_value = 1
    worker.transfer_topo.get_engine_info.return_value.remote_dcp_size = remote_dcp_size

    actual_local, actual_remote, _ = worker._pair_blocks(
        "remote",
        remote_rank,
        0,
        local_ids,
        0,
        remote_ids,
        num_computed_blocks=local_num_computed_blocks,
    )

    assert actual_local == expected_local
    assert actual_remote == expected_remote
    assert len(actual_local) == len(actual_remote)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "is_rocm,has_mamba,use_host_buffer,done_recving,expected_syncs",
    [
        (True, True, False, {"req"}, 1),
        (False, False, False, {"req"}, 0),
        (False, True, False, {"req"}, 0),
        (True, True, True, {"req"}, 0),
        (True, True, False, set(), 0),
    ],
)
def test_sync_device_after_direct_recv_gates(
    monkeypatch,
    is_rocm,
    has_mamba,
    use_host_buffer,
    done_recving,
    expected_syncs,
):
    """Only backends requiring visibility fences synchronize direct receives."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )

    worker = object.__new__(NixlConnectorWorker)
    worker._has_mamba = has_mamba
    worker.use_host_buffer = use_host_buffer

    sync_calls = []
    monkeypatch.setattr(base_worker.current_platform, "is_rocm", lambda: is_rocm)
    monkeypatch.setattr(
        base_worker.torch.accelerator,
        "synchronize",
        lambda: sync_calls.append(True),
    )

    worker._sync_device_after_direct_recv(done_recving)

    assert len(sync_calls) == expected_syncs


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "group_spec_types,remote_physical_per_logical,"
    "local_physical_per_logical,tp_ratio,remote_block_ids,"
    "expected_remote_block_ids",
    [
        pytest.param(
            ("AttentionSpec", "AttentionSpec"),
            2,
            2,
            1,
            ([0, 1, 2], [3, 4]),
            [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9]],
            id="dense_fa_swa",
        ),
        # Nemotron-3-Nano-30B-A3B 4p1d (P_TP=4, D_TP=1):
        # remote_physical_per_logical=34, local_physical_per_logical=66.
        # FA logical block 5 → kernel [170..203], block 6 → [204..237].
        # Mamba block unchanged.
        pytest.param(
            ("AttentionSpec", "MambaSpec"),
            34,
            66,
            -4,
            ([5, 6], [2]),
            [list(range(170, 238)), [2]],
            id="mamba_fa_ssm",
        ),
    ],
)
def test_read_blocks_for_req_expands_remote_ids(
    group_spec_types,
    remote_physical_per_logical,
    local_physical_per_logical,
    tp_ratio,
    remote_block_ids,
    expected_remote_block_ids,
):
    """_read_blocks_for_req must expand remote logical block IDs to kernel
    block IDs when kernel block size != logical block size.

    The hot path always calls _logical_to_kernel_block_ids with
    remote_info.remote_physical_blocks_per_logical (model-agnostic).
    """
    from unittest.mock import MagicMock

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        MambaSpec,
    )

    spec_name_to_type = {
        "AttentionSpec": AttentionSpec,
        "MambaSpec": MambaSpec,
    }
    resolved_types = tuple(spec_name_to_type[n] for n in group_spec_types)

    worker = object.__new__(NixlConnectorWorker)
    worker._physical_blocks_per_logical_kv_block = local_physical_per_logical
    worker._physical_blocks_per_group = [local_physical_per_logical] * 2
    worker._invalid_remote_engines = set()
    worker._remote_registration_generations = {}
    worker._remote_agents = {"remote-engine": {}}
    worker._engine_last_active = {}
    worker._engine_clock_offset = {}
    worker._recving_transfers = defaultdict(list)
    worker._bidirectional_kv_xfer_enabled = False
    worker.dcp_size = 1
    worker.dcp_rank = 0
    worker._group_spec_types = resolved_types
    worker._has_mamba = any(t is MambaSpec for t in resolved_types)
    worker.block_size = 16

    has_mamba = any(t is MambaSpec for t in resolved_types)
    has_swa = any(t is AttentionSpec for t in resolved_types)
    worker.kv_cache_config = make_kv_cache_config(
        block_size=16, swa_enabled=has_swa, mamba_enabled=has_mamba
    )

    remote_engine_id = "remote-engine"
    # The remote advertises the physical blocks per logical block of each of
    # its cache groups; a Mamba state is one block per logical block.
    worker._remote_physical_blocks_per_group = {
        remote_engine_id: [
            1 if t is MambaSpec else remote_physical_per_logical for t in resolved_types
        ]
    }
    worker.region_group_ids = list(range(len(resolved_types)))
    worker.remote_group_ids = {remote_engine_id: list(worker.region_group_ids)}
    stage = remote_stage(worker, remote_engine_id)
    stage.pairs = region_pairs_by_index(
        len(resolved_types), groups=worker.region_group_ids
    )

    worker.transfer_topo = MagicMock()
    # tp_ratio not exercised (no source ranks, so no reads run),
    # but set for realism.
    worker.transfer_topo.tp_ratio.return_value = tp_ratio
    remote_info = MagicMock()
    remote_info.remote_physical_blocks_per_logical = remote_physical_per_logical
    remote_info.remote_dcp_size = 1
    remote_info.remote_block_size = 16
    worker.transfer_topo.get_engine_info.return_value = remote_info
    worker.use_mla = False

    worker.source_ranks = {remote_engine_id: []}

    metadata = NixlConnectorMetadata()
    metadata.add_new_req_to_recv(
        request_id="test-req",
        local_block_ids=([0, 1], [2, 3]),
        kv_transfer_params={
            "remote_block_ids": remote_block_ids,
            "remote_engine_id": remote_engine_id,
            "remote_request_id": "prefill-test-req",
            "remote_host": "localhost",
            "remote_port": 1234,
            "remote_num_tokens": 32,
            "tp_size": 1,
        },
    )

    meta = metadata.reqs_to_recv["test-req"]
    worker._read_blocks_for_req("test-req", meta)

    assert meta.remote is not None
    assert meta.remote.block_ids == expected_remote_block_ids, (
        f"Expected {expected_remote_block_ids}, got {meta.remote.block_ids}"
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "local_physical_per_logical,remote_physical_per_logical,"
    "local_block_ids,remote_block_ids,"
    "expected_local,expected_remote",
    [
        # 10 kernel blocks of data, local has more logical blocks.
        # remote physical_per_logical=10 → 1 logical → 10 kernel blocks
        # local  physical_per_logical=6  → 2 logical → 12 kernel blocks
        # Trim local from 12 to 10.
        pytest.param(
            6,
            10,
            [list(range(12)), [42]],
            [list(range(10)), [42]],
            [list(range(10)), [42]],
            [list(range(10)), [42]],
            id="align_local6_remote10",
        ),
        # 10 kernel blocks of data, remote has more logical blocks.
        # remote physical_per_logical=6  → 2 logical → 12 kernel blocks
        # local  physical_per_logical=10 → 1 logical → 10 kernel blocks
        # Trim remote from 12 to 10.
        pytest.param(
            10,
            6,
            [list(range(10)), [42]],
            [list(range(12)), [42]],
            [list(range(10)), [42]],
            [list(range(10)), [42]],
            id="align_local10_remote6",
        ),
    ],
)
def test_apply_prefix_caching_mamba_hybrid(
    local_physical_per_logical,
    remote_physical_per_logical,
    local_block_ids,
    remote_block_ids,
    expected_local,
    expected_remote,
):
    """_apply_prefix_caching front-trims FA groups to
    min(local, remote) for Mamba hybrid models with heterogeneous TP.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )
    from vllm.v1.kv_cache_interface import MambaSpec

    worker = object.__new__(NixlConnectorWorker)
    worker._has_mamba = True
    worker._physical_blocks_per_logical_kv_block = local_physical_per_logical
    worker._group_spec_types = (AttentionSpec, MambaSpec)
    worker.kv_cache_config = make_kv_cache_config(block_size=16, mamba_enabled=True)

    aligned_local, aligned_remote = worker._apply_prefix_caching(
        local_block_ids,
        remote_block_ids,
        local_physical_per_logical,
        remote_physical_per_logical,
    )

    assert aligned_local == expected_local, (
        f"Expected local {expected_local}, got {aligned_local}"
    )
    assert aligned_remote == expected_remote, (
        f"Expected remote {expected_remote}, got {aligned_remote}"
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "local_physical_per_logical,remote_physical_per_logical,"
    "local_block_ids,remote_block_ids,"
    "expected_local,expected_remote",
    [
        # SSM prefix caching: remote has 3 placeholder + 1 real block,
        # local has only the 1 real block. FA blocks are equal (no trim).
        pytest.param(
            10,
            10,
            [list(range(10)), [42]],
            [list(range(10)), [40, 41, 42, 43]],
            [list(range(10)), [42]],
            [list(range(10)), [43]],
            id="ssm_prefix_trim_only",
        ),
        # FA partial prefix cache hit with homogeneous TP: local has 4 FA
        # blocks (prefix cached), remote has full 10. SSM equal (no trim).
        pytest.param(
            10,
            10,
            [list(range(6, 10)), [42]],
            [list(range(10)), [42]],
            [list(range(6, 10)), [42]],
            [list(range(6, 10)), [42]],
            id="fa_prefix_hit_homo_tp",
        ),
        # Both: FA partial prefix hit + SSM placeholder trim.
        # local FA=[6..9] (4 blocks, prefix cached), remote FA=[0..9]
        # local SSM=[99], remote SSM=[10, 20, 99] (2 placeholders + real)
        pytest.param(
            10,
            10,
            [[6, 7, 8, 9], [99]],
            [list(range(10)), [10, 20, 99]],
            [[6, 7, 8, 9], [99]],
            [[6, 7, 8, 9], [99]],
            id="fa_prefix_hit_and_ssm_trim",
        ),
    ],
)
def test_apply_prefix_caching_ssm_prefix_cache_hit(
    local_physical_per_logical,
    remote_physical_per_logical,
    local_block_ids,
    remote_block_ids,
    expected_local,
    expected_remote,
):
    """_apply_prefix_caching end-trims SSM remote blocks to match the single
    local block (placeholders dropped) and end-trims FA remote blocks on
    partial prefix cache hits when physical_per_logical matches.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )
    from vllm.v1.kv_cache_interface import MambaSpec

    worker = object.__new__(NixlConnectorWorker)
    worker._has_mamba = True
    worker._physical_blocks_per_logical_kv_block = local_physical_per_logical
    worker._group_spec_types = (AttentionSpec, MambaSpec)
    worker.kv_cache_config = make_kv_cache_config(block_size=16, mamba_enabled=True)

    aligned_local, aligned_remote = worker._apply_prefix_caching(
        local_block_ids,
        remote_block_ids,
        local_physical_per_logical,
        remote_physical_per_logical,
    )

    assert aligned_local == expected_local, (
        f"Expected local {expected_local}, got {aligned_local}"
    )
    assert aligned_remote == expected_remote, (
        f"Expected remote {expected_remote}, got {aligned_remote}"
    )


@pytest.mark.cpu_test
def test_apply_prefix_caching_ssm_unpairable_slots_rejected():
    """Local SSM slots can only exceed the remote ones by the position D
    recomputes itself. A larger excess means the lists aren't
    position-aligned: fail loudly rather than transfer into wrong slots."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )
    from vllm.v1.kv_cache_interface import MambaSpec

    worker = object.__new__(NixlConnectorWorker)
    worker._has_mamba = True
    worker._physical_blocks_per_logical_kv_block = 10
    worker._group_spec_types = (AttentionSpec, MambaSpec)
    worker.kv_cache_config = make_kv_cache_config(block_size=16, mamba_enabled=True)

    with pytest.raises(AssertionError, match="unpairable SSM state slots"):
        worker._apply_prefix_caching(
            [list(range(10)), [4, 5, 6, 7]], [list(range(10)), [8, 9]], 10, 10
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "local_physical_per_logical,remote_physical_per_logical,"
    "remote_fa_blocks,local_fa_blocks,ssm_blocks,"
    "correct_remote_fa,correct_local_fa",
    [
        # 10 kernel blocks of data (640 tokens).
        # remote physical_per_logical=10 → 1 logical → 10 kernel [0..9]
        # local  physical_per_logical=6  → 2 logical → 12 kernel [0..11]
        # 1st local logical block cached → suffix [6..11]
        # Correct: transfer only uncached suffix tokens (384-639)
        #   = remote [6,7,8,9] → local [6,7,8,9].
        # Actual (front-trim): remote[:6]=[0..5] → local [6..11]. Wrong.
        pytest.param(
            6,
            10,
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            [6, 7, 8, 9, 10, 11],
            [42],
            [6, 7, 8, 9],
            [6, 7, 8, 9],
            id="local6_remote10_fail",
        ),
        # 15 kernel blocks of data (960 tokens).
        # remote physical_per_logical=6  → 3 logical → 18 kernel [0..17]
        # local  physical_per_logical=10 → 2 logical → 20 kernel [0..19]
        # 1st local logical block cached → suffix [10..19]
        # Correct: transfer only uncached suffix tokens (640-959)
        #   = remote [10,11,12,13,14] → local [10,11,12,13,14].
        # Actual (front-trim): remote[:10]=[0..9] → local [10..19]. Wrong.
        pytest.param(
            10,
            6,
            list(range(18)),
            list(range(10, 20)),
            [42],
            [10, 11, 12, 13, 14],
            [10, 11, 12, 13, 14],
            id="local10_remote6_fail",
        ),
    ],
)
def test_mismatched_physical_per_logical_fails_with_prefix_caching(
    local_physical_per_logical,
    remote_physical_per_logical,
    remote_fa_blocks,
    local_fa_blocks,
    ssm_blocks,
    correct_remote_fa,
    correct_local_fa,
):
    """Demonstrate that _apply_prefix_caching front-trims ([:N])
    in the Mamba hybrid path, which fails when prefix caching produces
    suffix-only local blocks.

    Prefix caching operates at logical block granularity. When a logical
    block is cached locally, the decode side only allocates kernel blocks
    for the uncached suffix. The front-trim pairs remote prefix blocks
    with local suffix slots — a silent data corruption.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )

    worker = object.__new__(NixlConnectorWorker)
    worker._physical_blocks_per_logical_kv_block = local_physical_per_logical
    worker.kv_cache_config = make_kv_cache_config(
        block_size=16,
        mamba_enabled=True,
    )
    worker._has_mamba = True
    worker._group_spec_types = tuple(
        type(uniform_spec(g)) for g in worker.kv_cache_config.kv_cache_groups
    )

    local_block_ids = (local_fa_blocks, ssm_blocks)
    remote_block_ids = (remote_fa_blocks, ssm_blocks)

    aligned_local, aligned_remote = worker._apply_prefix_caching(
        local_block_ids,
        remote_block_ids,
        local_physical_per_logical,
        remote_physical_per_logical,
    )

    assert (
        aligned_remote[0] != correct_remote_fa or aligned_local[0] != correct_local_fa
    ), (
        f"Prefix caching with mismatched physical_per_logical should not "
        f"produce correct transfer ids: "
        f"remote={aligned_remote[0]}, local={aligned_local[0]}, "
        f"correct_remote={correct_remote_fa}, correct_local={correct_local_fa}"
    )


@pytest.mark.parametrize("model_name, sw_size", [("google/gemma-3-1b-it", 512)])
def test_fewer_blocks_with_hma(monkeypatch, model_name, sw_size):
    """Test that a prefill instance returns fewer "remote blocks" for the SWA groups
    when sequence exceeds the sliding window.
    """
    kv_transfer_config = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_consumer",
    )
    block_size = maybe_update_block_size(16)
    llm_kwargs = {
        "model": model_name,
        "enforce_eager": True,
        "gpu_memory_utilization": 0.3,
        "kv_transfer_config": kv_transfer_config,
        "max_model_len": 2048,
        "max_num_seqs": 1,
        "max_num_batched_tokens": 2048,
        "enable_prefix_caching": False,
        "block_size": block_size,
    }

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    def run_hma_test(llm: LLM):
        remote_prefill_opts = {
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "remote_engine_id": None,
            "remote_block_ids": None,
            "remote_host": None,
            "remote_port": None,
        }
        # Simulate sidecar request
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=1,
            extra_args={"kv_transfer_params": remote_prefill_opts},
        )
        engine_core_client = cast(Any, llm.llm_engine.engine_core)
        engine_core = engine_core_client.engine_core
        scheduler = engine_core.scheduler
        kv_managers = scheduler.kv_cache_manager.coordinator.single_type_managers
        # HMA enabled with FA + SWA groups
        assert len(kv_managers) > 2
        for kv_manager in kv_managers:
            assert isinstance(kv_manager, (SlidingWindowManager, FullAttentionManager))
        req_to_blocks = kv_managers[0].req_to_blocks
        assert len(req_to_blocks) == 0

        # Process some request with length exceeding the sliding window
        outputs = llm.generate(["hi" * 1401], sampling_params)
        kv_params = outputs[0].kv_transfer_params
        assert kv_params is not None

        # +1 to account for overlapping window across blocks.
        expected_num_remote_blocks = sw_size // block_size + 1
        remote_block_ids = kv_params["remote_block_ids"]
        assert (
            len(remote_block_ids[0])
            == expected_num_remote_blocks
            < len(remote_block_ids[-1])
        )
        for group_block_ids in remote_block_ids[:-1]:
            assert len(group_block_ids) == expected_num_remote_blocks

    def run_test_and_cleanup():
        gc.collect()
        torch.accelerator.empty_cache()
        llm = LLM(**llm_kwargs)
        try:
            run_hma_test(llm)
        finally:
            llm.llm_engine.engine_core.shutdown()

    run_test_and_cleanup()


@pytest.mark.cpu_test
def test_nixl_metadata_hma_block_ids_structure():
    """Test that NixlConnectorMetadata correctly stores block IDs for multiple
    KV cache groups when HMA is enabled.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )

    metadata = NixlConnectorMetadata()

    # Add request with block IDs for 2 groups (FA + SW)
    fa_blocks = [0, 1, 2, 3, 4, 5, 6, 7]  # 8 blocks for FA
    sw_blocks = [8, 9, 10, 11]  # 4 blocks for SW (clipped)

    metadata.add_new_req_to_recv(
        request_id="test-req-hma",
        local_block_ids=(fa_blocks, sw_blocks),
        kv_transfer_params={
            "remote_block_ids": ([10, 11, 12, 13, 14, 15, 16, 17], [18, 19, 20, 21]),
            "remote_engine_id": "remote-engine",
            "remote_request_id": "prefill-test-req-hma",
            "remote_host": "localhost",
            "remote_port": 1234,
            "tp_size": 1,
        },
    )

    assert "test-req-hma" in metadata.reqs_to_recv
    req_meta = metadata.reqs_to_recv["test-req-hma"]

    # Verify local block IDs structure
    assert len(req_meta.local_block_ids) == 2
    assert list(req_meta.local_block_ids[0]) == fa_blocks
    assert list(req_meta.local_block_ids[1]) == sw_blocks

    # Verify remote block IDs structure
    assert req_meta.remote is not None
    assert len(req_meta.remote.block_ids) == 2
    assert list(req_meta.remote.block_ids[0]) == [10, 11, 12, 13, 14, 15, 16, 17]
    assert list(req_meta.remote.block_ids[1]) == [18, 19, 20, 21]


@pytest.mark.cpu_test
def test_nixl_region_sort_preserves_pipeline_layer_order():
    """Numeric layer order prevents PP peers from pairing different regions."""
    names = [
        "model.layers.10.self_attn",
        "model.layers.2.self_attn",
        "model.layers.1.self_attn",
    ]

    assert sorted(names, key=bw._region_sort_key) == [
        "model.layers.1.self_attn",
        "model.layers.2.self_attn",
        "model.layers.10.self_attn",
    ]


def _bind_worker_method(worker, name):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )

    method = getattr(NixlConnectorWorker, name)
    setattr(worker, name, method.__get__(worker, NixlConnectorWorker))


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("kv_cache_layout", "enable_permute_local_kv"),
    [("LBHNC", False), ("LBNHC", False), ("LBNHC", True)],
)
def test_post_process_zeroes_untransferred_tail(
    kv_cache_layout, enable_permute_local_kv
):
    """Received remote sub-blocks are regrouped per head and the untransferred
    sub-blocks of the last local block are zeroed on receive, once per block
    although two attention groups alias the tensor."""
    from unittest.mock import MagicMock

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )

    ratio = 4
    block_tokens = 8  # 2 tokens per remote sub-block
    num_kv_heads = 2  # fewer than ratio

    worker = MagicMock(spec=NixlConnectorWorker)
    worker.transfer_topo = MagicMock()
    worker.device_type = "cpu"
    worker.enable_permute_local_kv = enable_permute_local_kv
    worker.kv_cache_layout = kv_cache_layout
    # Attention caches are [B, H, N, C]; distinct values per head and token.
    expected = torch.arange(6 * num_kv_heads * block_tokens * 4).view(
        6, num_kv_heads, block_tokens, 4
    )
    # Blocks [2, 3] as received: `ratio` head-major remote sub-blocks each.
    received = (
        expected[2:4]
        .unflatten(2, (ratio, -1))
        .transpose(1, 2)
        .reshape(2, num_kv_heads, block_tokens, 4)
    )
    if kv_cache_layout == "LBNHC":
        attn_cache = expected.transpose(1, 2).contiguous().transpose(1, 2)
        if enable_permute_local_kv:
            # The remote is LBHNC: its bytes land in token-major memory.
            attn_cache.transpose(1, 2)[2:4] = received.view(2, block_tokens, -1, 4)
        # Otherwise token-major blocks receive the sub-blocks in token order.
    else:
        attn_cache = expected.clone()
        attn_cache[2:4] = received
    worker.device_kv_caches = {"attn.0": attn_cache, "swa.0": attn_cache}
    fa_group = MagicMock(layer_names=["attn.0"])
    swa_group = MagicMock(layer_names=["swa.0"])
    worker.kv_cache_config = MagicMock(transfer_groups=[fa_group, swa_group])
    _bind_worker_method(worker, "post_process_device_kv_on_receive")

    # Group 0 request in blocks [2, 3]; only 6 of 8 sub-blocks were received.
    worker.post_process_device_kv_on_receive(ratio, [(0, [2, 3], 6)])

    # Block 2 fully covered; block 3 covered for 2 sub-blocks (4 tokens).
    assert torch.equal(attn_cache[2], expected[2])
    assert torch.equal(attn_cache[3, :, :4], expected[3, :, :4])
    assert torch.all(attn_cache[3, :, 4:] == 0)
    # Untouched blocks keep their content.
    assert torch.equal(attn_cache[4], expected[4])


@pytest.mark.cpu_test
def test_nixl_metadata_hybrid_ssm_block_ids():
    """Test NixlConnectorMetadata correctly stores block IDs for FA + SSM
    groups with different block counts (kernel mismatch active)."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )

    metadata = NixlConnectorMetadata()

    # FA: 8 kernel blocks (2 logical * ratio=4), SSM: 2 logical blocks
    fa_blocks = [0, 1, 2, 3, 4, 5, 6, 7]
    ssm_blocks = [0, 1]

    metadata.add_new_req_to_recv(
        request_id="test-req-hybrid",
        local_block_ids=(fa_blocks, ssm_blocks),
        kv_transfer_params={
            "remote_block_ids": ([10, 11, 12, 13, 14, 15, 16, 17], [20, 21]),
            "remote_engine_id": "remote-engine",
            "remote_request_id": "prefill-test-req-hybrid",
            "remote_host": "localhost",
            "remote_port": 1234,
            "tp_size": 1,
        },
    )

    assert "test-req-hybrid" in metadata.reqs_to_recv
    req_meta = metadata.reqs_to_recv["test-req-hybrid"]

    # Verify local block IDs: different lengths per group
    assert len(req_meta.local_block_ids) == 2
    assert list(req_meta.local_block_ids[0]) == fa_blocks
    assert list(req_meta.local_block_ids[1]) == ssm_blocks
    assert len(req_meta.local_block_ids[0]) != len(req_meta.local_block_ids[1])

    # Verify remote block IDs: same asymmetry preserved
    assert req_meta.remote is not None
    assert len(req_meta.remote.block_ids) == 2
    assert list(req_meta.remote.block_ids[0]) == [10, 11, 12, 13, 14, 15, 16, 17]
    assert list(req_meta.remote.block_ids[1]) == [20, 21]
    assert len(req_meta.remote.block_ids[0]) != len(req_meta.remote.block_ids[1])


class _FakeBlock:
    def __init__(self, block_id):
        self.block_id = block_id


class _FakeSingleTypeManager:
    def __init__(self, records, block_size, block_ids):
        self.records_new_block_ids = records
        self.block_size = block_size
        self.req_to_blocks = {"req-1": [_FakeBlock(b) for b in block_ids]}
        self.new_block_ids: list[int] = []

    def take_new_block_ids(self):
        ids = self.new_block_ids
        self.new_block_ids = []
        return ids


def _make_fake_kv_cache_manager():
    from unittest.mock import MagicMock

    from vllm.v1.core.kv_cache_manager import KVCacheManager

    manager = object.__new__(KVCacheManager)
    manager.coordinator = MagicMock()
    manager.kv_cache_config = MagicMock()
    manager.kv_cache_config.kv_cache_groups = (
        MagicMock(host_resident=False),
        MagicMock(host_resident=False),
    )
    manager.coordinator.single_type_managers = (
        _FakeSingleTypeManager(True, 16, [10, 11, 12, 13, 14, 15]),  # attention
        _FakeSingleTypeManager(False, 16, [20, 21, 22, 23, 24, 25]),  # mamba
    )
    return manager


@pytest.mark.cpu_test
def test_failed_load_rezeroes_unwritten_skipped_blocks():
    """A failed async load leaves zeroing-skipped blocks unwritten beyond
    the valid prefix; they must be zeroed before local recompute."""
    from unittest.mock import MagicMock

    from vllm.v1.core.sched.scheduler import Scheduler

    scheduler = object.__new__(Scheduler)
    scheduler.connector = MagicMock()
    scheduler.num_hash_lookahead_tokens = 0
    scheduler.needs_kv_cache_zeroing = True
    scheduler.kv_cache_manager = _make_fake_kv_cache_manager()
    scheduler.kv_cache_manager.cache_blocks = MagicMock()  # type: ignore[method-assign]
    scheduler.failed_recving_kv_req_ids = {"req-1"}
    scheduler.finished_recving_kv_req_ids = {"req-1"}
    scheduler.prefix_replay_tokens = 0

    request = MagicMock()
    request.request_id = "req-1"
    request.num_computed_tokens = 48  # Truncated at the first invalid block.

    scheduler._update_waiting_for_remote_kv(request)

    # Attention blocks covering tokens >= 48 are re-recorded for zeroing
    # and flow into the next step's zero list; Mamba blocks are not.
    assert scheduler._get_new_block_ids_to_zero() == [13, 14, 15]


# ── Mamba N-1 prefill tests ──────────────────────────────────────────────


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "has_mamba,is_hma_required,bounded_replay,expected_count",
    [
        (True, True, False, 9),
        (False, False, False, 10),
        (False, True, False, 10),
        (False, True, True, 9),
    ],
    ids=["mamba", "fa_only", "swa_only", "swa_bounded_replay"],
)
def test_mamba_n1_d_side(has_mamba, is_hma_required, bounded_replay, expected_count):
    """D-side: Mamba and SWA bounded replay get N-1 matched tokens, others N."""
    sched = make_nixl_scheduler(
        has_mamba=has_mamba,
        is_hma_required=is_hma_required,
        bounded_replay=bounded_replay,
    )
    req = create_request(num_tokens=10, do_remote_prefill=True)

    count, is_async = sched.get_num_new_matched_tokens(req, num_computed_tokens=0)
    assert count == expected_count
    assert is_async is True


@pytest.mark.cpu_test
def test_mamba_n1_d_side_builds_decode_metadata():
    req = create_request(num_tokens=10, do_remote_prefill=True)
    sched = make_nixl_scheduler(has_mamba=True, is_hma_required=True)

    num_computed_tokens, is_async = sched.get_num_new_matched_tokens(
        req, num_computed_tokens=0
    )

    assert num_computed_tokens == req.num_prompt_tokens - 1
    assert is_async is True

    vllm_config = create_vllm_config()
    metadata = MockMambaBuilder.build_mamba_metadata(
        vllm_config,
        seq_lens=[req.num_prompt_tokens],
        query_lens=[1],
        is_prefilling=[True],
    )

    assert metadata.num_decodes == 1
    assert metadata.num_prefills == 0


@pytest.mark.cpu_test
def test_mamba_n1_p_side_truncation():
    """P-side truncates to N-1 before the scheduler's prefix-cache lookup.

    Also verifies idempotency (calling again is a no-op) which is
    needed for preemption safety via the _p_side_truncated guard,
    and that non-Mamba models skip truncation entirely.
    """
    sched = make_nixl_scheduler(has_mamba=True, is_hma_required=True)
    req = create_request(num_tokens=10, do_remote_decode=True)
    req.max_tokens = 128
    assert req.prompt_token_ids is not None
    original_len = len(req.prompt_token_ids)

    sched.on_new_request(req)
    assert len(req.prompt_token_ids) == original_len - 1
    assert req.num_prompt_tokens == original_len - 1
    assert req.max_tokens == 1
    assert req.kv_transfer_params is not None
    assert req.kv_transfer_params["_p_side_truncated"] is True

    count, is_async = sched.get_num_new_matched_tokens(req, num_computed_tokens=0)

    assert count == 0
    assert is_async is False
    assert len(req.prompt_token_ids) == original_len - 1

    # Idempotency: re-adding a preempted request must not truncate further.
    sched.on_new_request(req)
    assert len(req.prompt_token_ids) == original_len - 1

    # Non-Mamba: truncation is skipped
    fa_sched = make_nixl_scheduler(has_mamba=False, is_hma_required=False)
    fa_req = create_request(num_tokens=10, do_remote_decode=True)
    assert fa_req.prompt_token_ids is not None
    fa_original = len(fa_req.prompt_token_ids)

    fa_sched.on_new_request(fa_req)
    assert len(fa_req.prompt_token_ids) == fa_original

    # SWA bounded replay: the window is not replayed after the load, so the
    # prefiller stops short of the last token too.
    swa_sched = make_nixl_scheduler(is_hma_required=True, bounded_replay=True)
    swa_req = create_request(num_tokens=10, do_remote_decode=True)
    swa_sched.on_new_request(swa_req)
    assert len(swa_req.prompt_token_ids) == 9

    # A request that skips reading external KV (prompt logprobs) is not cut:
    # the decoder loads nothing and recomputes its whole prompt.
    logprobs_req = create_request(num_tokens=10, do_remote_decode=True)
    logprobs_req.prefix_cache_hit_limit = 0
    swa_sched.on_new_request(logprobs_req)
    assert len(logprobs_req.prompt_token_ids) == 10


def _bind_mamba_checkpoints(sched, backoff: bool = True) -> None:
    """Stand in for a bound KVCacheManager with a 16-token Mamba prefix
    caching group, with `mamba_checkpoint_backoff` set to `backoff`."""
    sched._mamba_checkpoint_backoff = backoff
    sched._kv_cache_manager = SimpleNamespace(
        get_state_checkpoint_tokens=lambda num_tokens: get_reusable_prefix_length(
            num_tokens, 0, alignment_tokens=16
        )
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("push", [False, True], ids=["pull", "push"])
@pytest.mark.parametrize("backoff", [False, True], ids=["default", "backoff"])
@pytest.mark.parametrize(
    "num_tokens,expected_backoff,expected_default",
    [
        (50, 48, 49),
        (49, 48, 48),
        (10, 9, 9),
    ],
    ids=["cut_to_checkpoint", "n1_is_checkpoint", "no_checkpoint"],
)
def test_mamba_checkpoint_cut(
    num_tokens, expected_backoff, expected_default, backoff, push
):
    """With `mamba_checkpoint_backoff`, P stops at the Mamba checkpoint a
    local prefill would cache, and D loads up to it without P's
    `remote_num_tokens`, which push mode lacks. By default both stop at N-1,
    so D's steps stay decode-only."""
    expected = expected_backoff if backoff else expected_default
    make = make_nixl_push_scheduler if push else make_nixl_scheduler
    p_sched, d_sched = make(has_mamba=True), make(has_mamba=True)
    _bind_mamba_checkpoints(p_sched, backoff)
    _bind_mamba_checkpoints(d_sched, backoff)

    p_req = create_request(num_tokens=num_tokens, do_remote_decode=True)
    p_sched.on_new_request(p_req)
    assert p_req.num_prompt_tokens == expected

    d_req = create_request(num_tokens=num_tokens, do_remote_prefill=True)
    assert d_req.kv_transfer_params is not None
    d_req.kv_transfer_params["transfer_id"] = "xfer-0"
    assert d_sched.get_num_new_matched_tokens(d_req, 0) == (expected, True)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "remote_num_tokens,expected",
    [(48, 48), (32, 32), (49, 49), (50, 0)],
    ids=["agree", "p_cut_lower", "p_without_cut", "p_past_backoff"],
)
def test_mamba_checkpoint_cut_d_follows_prefiller(remote_num_tokens, expected):
    """D loads exactly what P computed when the two cuts disagree (e.g. a P
    that predates the cut stops at N-1), and recomputes locally when P's
    recurrent state is past D's backoff."""
    sched = make_nixl_scheduler(has_mamba=True)
    _bind_mamba_checkpoints(sched)
    req = create_request(num_tokens=50, do_remote_prefill=True)
    assert req.kv_transfer_params is not None
    req.kv_transfer_params["remote_num_tokens"] = remote_num_tokens

    count, _ = sched.get_num_new_matched_tokens(req, num_computed_tokens=0)
    assert count == expected


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "swa_enabled,mamba_enabled,expected_has_mamba,expected_is_hma",
    [
        (True, True, True, True),
        (True, False, False, True),
        (False, False, False, False),
    ],
    ids=["fa_swa_mamba", "fa_swa_only", "fa_only"],
)
@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler.current_platform"
)
def test_has_mamba_init(
    mock_platform,
    swa_enabled,
    mamba_enabled,
    expected_has_mamba,
    expected_is_hma,
):
    """Test _has_mamba / _is_hma_required derived from kv_cache_groups."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.scheduler import (
        NixlConnectorScheduler,
    )

    mock_platform.device_type = "cpu"

    block_size = 16
    vllm_config = create_vllm_config(block_size=block_size)
    # Explicitly enable HMA so we can test the scheduler's own derivation.
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    kv_cache_config = make_kv_cache_config(
        block_size=block_size,
        swa_enabled=swa_enabled,
        mamba_enabled=mamba_enabled,
    )

    scheduler = NixlConnectorScheduler(
        vllm_config=vllm_config,
        engine_id="test-engine",
        kv_cache_config=kv_cache_config,
    )
    assert scheduler._has_mamba is expected_has_mamba
    assert scheduler._is_hma_required is expected_is_hma


@pytest.mark.cpu_test
def test_exchange_clipped_blocks_ssm_single_state():
    """SSM lists are reduced to the running state slot: speculative scratch
    slots, null placeholders and the previous step's state carry nothing.
    Attention groups pass through untouched."""
    sched = make_nixl_scheduler(has_mamba=True, is_hma_required=True)
    sched.blocks_per_sw = [0, 0]
    sched._ssm_spec_blocks = [None, 2]

    # Align-mode list: null placeholders, state block, 2 speculative slots.
    clipped = sched.get_exchange_clipped_blocks(([1, 2, 3], [0, 0, 7, 8, 9]))
    assert clipped == ([1, 2, 3], [7])

    # Same, still holding the previous step's state block (freed a step later).
    assert sched.get_exchange_clipped_blocks(([1], [0, 6, 7, 8, 9]))[1] == [7]

    # Default (mamba_block_size=max_model_len): state block, 2 scratch slots.
    assert sched.get_exchange_clipped_blocks(([1], [7, 8, 9]))[1] == [7]

    # Scratch slots not allocated: the state slot still survives.
    assert sched.get_exchange_clipped_blocks(([1], [5]))[1] == [5]

    assert sched.get_exchange_clipped_blocks(([1], [])) == ([1], [])
    # Per-step partial lists must not be interpreted as state + scratch slots.
    assert sched.get_exchange_clipped_blocks(([1], [7, 8]), clip_ssm=False) == (
        [1],
        [7, 8],
    )
    sched.blocks_per_sw = [2, 0]
    assert sched.get_exchange_clipped_blocks(([1, 2, 3], [7, 8, 9])) == ([2, 3], [7])

    # Non-mamba models pass through unchanged.
    fa_sched = make_nixl_scheduler(has_mamba=False)
    assert fa_sched.get_exchange_clipped_blocks(([1, 2],)) == ([1, 2],)


@pytest.mark.cpu_test
def test_exchange_clipped_blocks_swa_strips_leading_nulls():
    """Sliding-window groups strip leading null-block placeholders freed by
    remove_skipped_blocks so P and D exchange matching block lists."""
    sched = make_nixl_scheduler(has_mamba=True, is_hma_required=True)
    sched.blocks_per_sw = [0, 3]
    sched._ssm_spec_blocks = [None, None]

    # 3 blocks total, 1 skipped (0) + 2 active -> strip leading 0.
    assert sched.get_exchange_clipped_blocks(([1, 2, 3], [0, 5, 6])) == (
        [1, 2, 3],
        [5, 6],
    )
    # 5 blocks total, 3 skipped + 2 active -> [-3:] has a leading 0 to strip.
    assert sched.get_exchange_clipped_blocks(([1, 2], [0, 0, 0, 10, 11])) == (
        [1, 2],
        [10, 11],
    )
    # 6 blocks total, 3 skipped + 3 active -> [-3:] has no leading 0.
    assert sched.get_exchange_clipped_blocks(([1, 2], [0, 0, 0, 10, 11, 12])) == (
        [1, 2],
        [10, 11, 12],
    )
    # All-null window yields an empty list instead of sending block 0.
    assert sched.get_exchange_clipped_blocks(([1], [0, 0])) == ([1], [])


# ── Hybrid MLA+SSM (KimiLinear-shaped KDA+MLA) tests ─────────────────────


@pytest.mark.cpu_test
@pytest.mark.parametrize("kernel_block_size", [16, 8])
def test_nixl_keeps_device_block_count_with_hisparse_host_pool(kernel_block_size):
    host_num_blocks = 4
    gpu_num_blocks = 9
    spec = MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float16,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=gpu_num_blocks,
        hisparse_host_num_blocks=host_num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=host_num_blocks * spec.page_size_bytes,
                layers=["mla.host"],
                layer_stride=host_num_blocks * spec.page_size_bytes,
                block_stride=spec.page_size_bytes,
                host_resident=True,
            ),
            KVCacheTensor(
                size=gpu_num_blocks * spec.page_size_bytes,
                layers=["mla.device"],
                layer_stride=gpu_num_blocks * spec.page_size_bytes,
                block_stride=spec.page_size_bytes,
            ),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["mla.host"],
                spec,
                host_resident=True,
            ),
            KVCacheGroupSpec(["mla.device"], spec),
        ],
    )
    vllm_config = create_vllm_config(block_size=16)
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_buffer_device = "cuda"
    fake_backend = MagicMock()
    fake_backend.get_supported_kernel_block_sizes.return_value = [kernel_block_size]
    fake_backend.get_name.return_value = "FLASHMLA"
    fake_backend.full_cls_name.return_value = "fake.FLASHMLA"
    fake_backend.get_kv_cache_shape.return_value = (1, kernel_block_size, 1, 1)
    fake_platform = MagicMock()
    fake_platform.device_type = "cuda"
    fake_platform.get_nixl_memory_type.return_value = "VRAM"
    physical_per_logical = spec.block_size // kernel_block_size
    physical_page_bytes = spec.page_size_bytes // physical_per_logical
    host_pool = hisparse_runtime.HiSparseHostPool(vllm_config, kv_cache_config)
    # Only pinning the host pool needs a GPU; NIXL reads where it is.
    with (
        patch.object(
            hisparse_runtime,
            "get_hisparse_backend",
            return_value=CUDAHiSparseBackend(),
        ),
        patch.object(hisparse_runtime, "pin_tensor"),
    ):
        caches = allocate_hisparse_kv_caches(
            kv_cache_config,
            torch.device("cpu"),
            KVCacheLayout.LBNHC,
            [kernel_block_size] * 2,
            host_pool,
        )

    with (
        patch.object(bw, "NixlWrapper"),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(bw, "get_current_attn_backends", return_value=[fake_backend]),
        patch.object(bw, "current_platform", fake_platform),
        set_current_vllm_config(vllm_config),
    ):
        worker = NixlConnectorWorker(
            vllm_config, "test-engine", as_single_stage(kv_cache_config)
        )
        worker.use_mla = True
        worker.nixl_wrapper.get_agent_metadata.return_value = b"metadata"
        worker.register_kv_caches(caches)

    assert worker.num_blocks == gpu_num_blocks * physical_per_logical
    assert dict(zip(worker.region_group_ids, worker.region_num_blocks)) == {
        0: host_num_blocks * physical_per_logical,
        1: gpu_num_blocks * physical_per_logical,
    }
    assert worker.kv_caches_base_addr[worker.engine_id][0] == [
        caches[name].data_ptr() for (name,) in worker.region_members
    ]
    assert worker.block_stride_per_layer == [physical_page_bytes] * 2
    # NIXL registers the device allocation and the host pool's whole pinned
    # range, which extends past the host blocks to a page boundary.
    device_base, _ = caches.memory.base_tensors
    registered = host_pool.registered
    assert registered is not None and registered.nbytes > host_pool.backing.nbytes
    ((ranges, mem_type),) = (
        call.args for call in worker.nixl_wrapper.get_reg_descs.call_args_list
    )
    assert mem_type == "DRAM"
    assert sorted(ranges) == sorted(
        [
            (device_base.data_ptr(), device_base.nbytes, 0, ""),
            (registered.data_ptr(), registered.nbytes, 0, ""),
        ]
    )


def _make_host_buffer_worker(copy_op):
    """A worker stripped down to what the host-buffer copy paths touch."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )

    worker = object.__new__(NixlConnectorWorker)
    worker.use_host_buffer = True
    worker.copy_blocks = copy_op
    return worker


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "group_block_ids",
    [
        # Single group (non-hybrid model).
        [[1, 2, 3]],
        # Hybrid model: each group copies only its own layers.
        [[1, 2], [3, 4], [5]],
        # An empty group contributes no ids.
        [[1, 2], []],
    ],
)
def test_sync_recved_kv_copies_each_group_own_layers(group_block_ids):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import ReqMeta

    calls = []
    worker = _make_host_buffer_worker(
        lambda src, dst, src_ids, dst_ids, direction: calls.append(
            (list(src), list(dst), src_ids, dst_ids, direction)
        )
    )
    names = [f"layer.{g}" for g in range(len(group_block_ids))]
    # "shared" reuses another layer's KV cache: a host buffer, no transfer group.
    worker.host_xfer_buffers = dict.fromkeys([*names, "shared"])
    worker.device_kv_caches = dict.fromkeys([*names, "shared"])
    worker.kv_cache_config = SimpleNamespace(
        transfer_groups=[SimpleNamespace(layer_names=[name]) for name in names]
    )

    meta = ReqMeta(
        local_block_ids=group_block_ids,
        local_physical_block_ids=group_block_ids,
        tp_size=1,
    )
    worker.sync_recved_kv_to_device("req", meta)

    assert calls == [
        ([name], [name], ids, ids, "h2d") for name, ids in zip(names, group_block_ids)
    ]


@pytest.mark.cpu_test
def test_logical_to_kernel_block_ids_expands_each_group_by_its_pages():
    """Each group's block ids expand to the blocks its own views split a
    block into; a group of whole-block state blocks is left as is."""
    assert NixlConnectorWorker._logical_to_kernel_block_ids([[0, 2], [3]], [3, 1]) == [
        [0, 1, 2, 6, 7, 8],
        [3],
    ]


@pytest.mark.cpu_test
@pytest.mark.parametrize("unit", [16, 64])
@pytest.mark.parametrize(
    "mode,backoff,tail,slots,expected_extra",
    [
        ("default", True, 3, 1, False),
        ("retain", False, 3, 1, False),
        ("retain", True, 1, 1, False),
        ("retain", True, 2, 0, False),
        ("retain", True, 2, 1, True),
    ],
)
def test_pull_handoff_boundary(unit, mode, backoff, tail, slots, expected_extra):
    """Only split an exportable checkpoint with a real token left for D."""
    from tests.config_utils import create_test_vllm_config
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler import (
        NixlPullConnectorScheduler,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import KVCacheGroup, MambaSpec
    from vllm.v1.request import Request

    config = create_test_vllm_config(
        kv_transfer_config=KVTransferConfig(
            kv_connector="NixlConnector",
            kv_role="kv_both",
            kv_buffer_device="cuda",
            kv_connector_extra_config=dict(
                mamba_checkpoint_backoff=backoff, mamba_handoff=mode
            ),
        ),
    )
    attn = AttentionSpec(
        block_size=unit, num_kv_heads=1, head_size=16, dtype=torch.float16
    )
    ssm = MambaSpec(block_size=unit, shapes=((16,),), dtypes=(torch.float16,))
    policy = MambaManager.config(
        enable_prefix_caching=True,
        num_prefill_checkpoint_blocks=slots,
        prefill_checkpoint_alignment=unit,
    )
    layout = KVCacheConfig(
        num_blocks=128,
        kv_cache_tensors=[],
        hash_block_size=unit,
        prefix_cache_retention_interval=0,
        cache_hit_alignment_tokens=unit,
        kv_cache_groups=[
            KVCacheGroup({"a": attn}, FullAttentionManager.config(), unit),
            KVCacheGroup({"m": ssm}, policy, unit),
        ],
    )
    scheduler = NixlPullConnectorScheduler(config, "producer", layout)
    manager = KVCacheManager(layout, 2048, unit, unit)
    scheduler.bind_kv_cache_manager(manager)
    n = 3 * unit + tail
    req = Request(
        "producer",
        list(range(n)),
        SamplingParams(
            max_tokens=1, extra_args={"kv_transfer_params": {"do_remote_decode": True}}
        ),
        None,
    )
    scheduler.on_new_request(req)
    scheduler.on_new_request(req)
    cut = 3 * unit if backoff else n - 1
    assert req.num_prompt_tokens == cut + int(expected_extra)
    if expected_extra:
        assert req.prefill_handoff is not None
        assert req.prefill_handoff.exchange_end == cut
        assert req.extra_prefill_boundary == cut - unit
        assert req.get_max_cache_hit_length() == cut
        assert manager.acquire_handoff(req, ([1, 2, 3], [4])) is None
        assert not req.handoff_refs
    else:
        assert req.get_max_cache_hit_length() == cut - 1
