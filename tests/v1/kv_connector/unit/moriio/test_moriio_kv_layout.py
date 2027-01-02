# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import math
import threading
from collections import OrderedDict
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    create_kv_cache_views,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from ..utils import make_moriio_writer

aiter_available = importlib.util.find_spec("aiter") is not None
mori_available = importlib.util.find_spec("mori") is not None

if not (current_platform.is_rocm() and mori_available):
    pytest.skip(
        "MoRIIOs are only available on ROCm with mori package installed",
        allow_module_level=True,
    )

moriio_common = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common"
)
moriio_connector = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector"
)
moriio_engine = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine"
)
moriio_layout = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_layout"
)
msgpack = importlib.import_module("msgpack")
ssm_conv_transfer_utils = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1.ssm_conv_transfer_utils"
)
MambaConvSplitInfo = ssm_conv_transfer_utils.MambaConvSplitInfo

ROLE = moriio_common.ROLE
MoRIIOError = moriio_common.MoRIIOError
MoRIIOTransferAck = moriio_common.MoRIIOTransferAck
RemoteAllocInfo = moriio_common.RemoteAllocInfo
WriteTask = moriio_common.WriteTask
set_role = moriio_common.set_role
MoRIIOWrapper = moriio_engine.MoRIIOWrapper
MoRIIOWriter = moriio_engine.MoRIIOWriter


def _full_spec(
    block_size: int = 4, num_kv_heads: int = 2, head_size: int = 3
) -> AttentionSpec:
    return AttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=torch.bfloat16,
    )


def _mla_spec(block_size: int = 4) -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=3,
        dtype=torch.bfloat16,
    )


def _worker(
    kv_caches: dict[str, torch.Tensor],
    layer_to_spec: dict[str, object],
    num_blocks: int = 8,
) -> SimpleNamespace:
    return SimpleNamespace(
        kv_caches=kv_caches,
        layer_to_spec=layer_to_spec,
        num_blocks=num_blocks,
        block_size=4,
    )


def _remote_meta(num_blocks: int = 16) -> SimpleNamespace:
    return SimpleNamespace(num_blocks=num_blocks, dcp_size=1)


def _wrapper_for_messages() -> Any:
    wrapper = MoRIIOWrapper.__new__(MoRIIOWrapper)
    wrapper.lock = threading.Lock()
    wrapper.done_remote_allocate_req_dict = {}
    wrapper.done_req_ids = []
    wrapper.done_write_cache_req_ids = []
    wrapper._write_done_senders = {}
    wrapper._terminal_transfer_ids = OrderedDict()
    wrapper._aborted_write_endpoints = {}
    return wrapper


def _write_task(layer_name: str, transfer_id: str = "xfer") -> Any:
    return WriteTask(
        request_id="req",
        transfer_id=transfer_id,
        dst_engine_id="remote-engine",
        local_block_ids=[[1, 3]],
        remote_block_ids_hint=None,
        layer_name=layer_name,
        event=None,
        remote_notify_port=7000,
        remote_ip="127.0.0.1",
    )


@pytest.mark.parametrize(
    ("shape", "spec", "remote_num_blocks", "expected_geometry", "expected_offsets"),
    [
        pytest.param(
            (2, 8, 4, 2, 3),
            _full_spec(),
            16,
            {
                "block_stride": 24,
                "local_kv_stride": 192,
                "remote_kv_stride": 384,
                "split_kv_regions": True,
            },
            ([48, 144, 432, 528], [192, 240, 960, 1008], [48, 48, 48, 48]),
            id="separated",
        ),
        pytest.param(
            (8, 2, 4, 2, 3),
            _full_spec(),
            16,
            {
                "block_stride": 48,
                "local_kv_stride": 24,
                "remote_kv_stride": 24,
                "split_kv_regions": False,
            },
            ([96, 288], [384, 480], [96, 96]),
            id="interleaved",
        ),
        pytest.param(
            (2, 8, 2, 4, 3),
            _full_spec(),
            16,
            {
                "block_size": 4,
                "block_stride": 24,
                "local_kv_stride": 192,
                "remote_kv_stride": 384,
                "split_kv_regions": True,
            },
            ([48, 144, 432, 528], [192, 240, 960, 1008], [48, 48, 48, 48]),
            id="shuffled-separated",
        ),
        pytest.param(
            (8, 2, 2, 4, 3),
            _full_spec(),
            16,
            {
                "block_size": 4,
                "block_stride": 48,
                "local_kv_stride": 24,
                "remote_kv_stride": 24,
                "split_kv_regions": False,
            },
            ([96, 288], [384, 480], [96, 96]),
            id="shuffled-interleaved",
        ),
        pytest.param(
            (2, 16, 2, 2, 3),
            _full_spec(),
            16,
            {
                "num_blocks": 8,
                "block_size": 4,
                "block_stride": 24,
                "local_kv_stride": 192,
                "remote_kv_stride": 384,
                "split_kv_regions": True,
            },
            ([48, 144, 432, 528], [192, 240, 960, 1008], [48, 48, 48, 48]),
            id="separated-kernel-blocks",
        ),
        pytest.param(
            (16, 2, 2, 2, 3),
            _full_spec(),
            16,
            {
                "num_blocks": 8,
                "block_size": 4,
                "block_stride": 48,
                "local_kv_stride": None,
                "remote_kv_stride": None,
                "transfers_per_block": 1,
            },
            ([96, 288], [384, 480], [96, 96]),
            id="interleaved-kernel-blocks",
        ),
        pytest.param(
            (2, 32, 8, 2, 3),
            _full_spec(block_size=16, num_kv_heads=8),
            8,
            {
                "num_blocks": 4,
                "block_size": 16,
                "block_len": 768,
                "block_stride": 384,
                "local_kv_stride": 1536,
                "remote_kv_stride": 3072,
                "split_kv_regions": True,
            },
            (
                [768, 2304, 3840, 5376],
                [3072, 3840, 9216, 9984],
                [768, 768, 768, 768],
            ),
            id="separated-kernel-axis-from-spec",
        ),
        pytest.param(
            (32, 2, 8, 2, 3),
            _full_spec(block_size=16, num_kv_heads=8),
            8,
            {
                "num_blocks": 4,
                "block_size": 16,
                "block_len": 1536,
                "block_stride": 768,
                "local_kv_stride": None,
                "remote_kv_stride": None,
                "transfers_per_block": 1,
            },
            ([1536, 4608], [6144, 7680], [1536, 1536]),
            id="interleaved-kernel-axis-from-spec",
        ),
        pytest.param(
            (8, 1, 4, 3),
            _mla_spec(),
            16,
            {
                "block_stride": 12,
                "local_kv_stride": None,
                "remote_kv_stride": None,
                "transfers_per_block": 1,
            },
            ([24, 72], [96, 120], [24, 24]),
            id="mla-key-only",
        ),
    ],
)
def test_supported_layouts_compute_expected_geometry_and_offsets(
    shape, spec, remote_num_blocks, expected_geometry, expected_offsets
):
    cache = torch.empty(shape, dtype=torch.bfloat16)
    worker = _worker({"layer": cache}, {"layer": spec})

    geometry = moriio_layout.get_layer_transfer_geometry(
        "layer", cache, worker.layer_to_spec, remote_num_blocks=remote_num_blocks
    )
    for field, expected in expected_geometry.items():
        assert getattr(geometry, field) == expected

    assert (
        moriio_layout.compute_block_transfer_offsets(
            "layer",
            cache,
            worker.layer_to_spec,
            [1, 3],
            [4, 5],
            remote_num_blocks,
        )
        == expected_offsets
    )


@pytest.mark.parametrize("kernel_block_size", [16, 32, 64])
@pytest.mark.parametrize("layout", [KVCacheLayout.LBHNC, KVCacheLayout.LBNHC])
@pytest.mark.parametrize("padding", [0, 128])
@pytest.mark.parametrize("shuffle_layout", ["0", "1"])
def test_packed_kernel_blocks_transfer_complete_manager_blocks(
    kernel_block_size, layout, padding, shuffle_layout, monkeypatch
):
    """Transfer the last manager block without losing a kernel page or overrunning."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.backends.rocm_aiter_fa import AiterFlashAttentionBackend

    spec = AttentionSpec(
        block_size=64,
        num_kv_heads=8,
        head_size=128,
        dtype=torch.bfloat16,
    )
    try:
        with monkeypatch.context() as env:
            env.setenv("VLLM_ROCM_USE_AITER", "1")
            env.setenv("VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT", shuffle_layout)
            rocm_aiter_ops.refresh_env_variables()
            spec = AiterFlashAttentionBackend.customize_spec(spec)
    finally:
        rocm_aiter_ops.refresh_env_variables()
    spec = replace(spec, page_size_padded=spec.page_size_bytes + padding)
    ratio = spec.block_size // kernel_block_size
    offset = 64
    # The final kernel page's trailing padding is outside the allocation.
    size = offset + 3 * spec.page_size_bytes - padding // ratio
    placement = KVCacheTensor(
        size=size,
        layers=["layer"],
        layer_stride=3 * spec.page_size_bytes,
        block_stride=spec.page_size_bytes,
        offset=offset,
    )
    src = torch.arange(size, dtype=torch.int32).remainder(251).to(torch.uint8)
    dst = torch.full_like(src, 255)
    source, target = [
        create_kv_cache_views(raw, spec, 3, layout, placement, kernel_block_size)[0]
        for raw in (src, dst)
    ]
    specs = {"layer": spec}
    geometry = moriio_layout.get_layer_transfer_geometry("layer", source, specs)
    assert geometry.num_blocks == 3
    regions = moriio_layout.iter_layer_registration_regions("layer", source, specs)
    assert len(regions) == 1
    assert regions[0][1] == size - offset
    local, remote, sizes = moriio_layout.compute_block_transfer_offsets(
        "layer", source, specs, [2], [1], remote_num_blocks=3
    )
    for start, end, length in zip(local, remote, sizes):
        assert start + length <= regions[0][1]
        assert end + length <= regions[0][1]
        dst[offset + end : offset + end + length].copy_(
            src[offset + start : offset + start + length]
        )
    assert torch.equal(
        target[ratio : 2 * ratio].view(torch.uint8),
        source[2 * ratio : 3 * ratio].view(torch.uint8),
    )
    assert torch.all(dst[: offset + spec.page_size_bytes] == 255)
    assert torch.all(dst[offset + 2 * spec.page_size_bytes :] == 255)
    with pytest.raises(ValueError, match="local block id 3"):
        moriio_layout.compute_block_transfer_offsets(
            "layer", source, specs, [3], [0], remote_num_blocks=3
        )


@pytest.mark.parametrize("block_size", [16, 32])
@pytest.mark.parametrize("local_blocks,remote_blocks", [(1, 3), (3, 1), (3, 5)])
def test_shuffled_planes_transfer_last_block_between_different_pool_sizes(
    block_size, local_blocks, remote_blocks
):
    """Each K/V plane has its own pool-size-dependent base address."""
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=8,
        head_size=128,
        dtype=torch.bfloat16,
        num_head_slots=2,
        state_content_bytes=8 * 128 * 2,
    )
    offset = 64
    buffers, views = [], []
    for num_blocks in (local_blocks, remote_blocks):
        size = offset + num_blocks * spec.page_size_bytes
        raw = torch.full((size,), 255, dtype=torch.uint8)
        placement = KVCacheTensor(
            size=size,
            layers=["layer"],
            layer_stride=num_blocks * spec.page_size_bytes,
            block_stride=spec.page_size_bytes // 2,
            offset=offset,
        )
        buffers.append(raw)
        views.append(
            create_kv_cache_views(
                raw, spec, num_blocks, KVCacheLayout.LHBNC, placement
            )[0]
        )
    src, dst = buffers
    source, target = views
    src.copy_(
        torch.arange(src.numel(), dtype=torch.int32).remainder(251).to(torch.uint8)
    )
    specs = {"layer": spec}
    for view, raw in zip(views, buffers):
        with pytest.raises(ValueError, match="packed K/V planes"):
            moriio_layout.get_layer_head_layout("layer", view, specs)
        [(region, length)] = moriio_layout.iter_layer_registration_regions(
            "layer", view, specs
        )
        assert region.data_ptr() == view.data_ptr()
        assert length == raw.numel() - offset
    local, remote, sizes = moriio_layout.compute_block_transfer_offsets(
        "layer",
        source,
        specs,
        [local_blocks - 1],
        [remote_blocks - 1],
        remote_num_blocks=remote_blocks,
    )
    assert len(sizes) == 2
    assert sum(sizes) == spec.page_size_bytes
    for start, end, length in zip(local, remote, sizes):
        assert offset + start + length <= src.numel()
        assert offset + end + length <= dst.numel()
        dst[offset + end : offset + end + length].copy_(
            src[offset + start : offset + start + length]
        )
    assert torch.equal(target[-1].view(torch.uint8), source[-1].view(torch.uint8))
    assert torch.all(target[:-1].view(torch.uint8) == 255)
    assert torch.all(dst[:offset] == 255)


@pytest.mark.parametrize(
    "shape",
    [
        (5, 2, 32, 8),
        (6, 2, 24, 8),
        (6, 3, 32, 8),
        (6, 2, 32, 7),
        (6, 2, 0, 8),
        (0, 2, 32, 8),
        (6, 2, 128, 8),
    ],
)
def test_packed_kernel_blocks_reject_incomplete_or_mismatched_pages(shape):
    cache = torch.empty(shape, dtype=torch.bfloat16)
    spec = _full_spec(block_size=64, num_kv_heads=2, head_size=4)
    with pytest.raises(ValueError):
        moriio_layout.get_layer_transfer_geometry("layer", cache, {"layer": spec})


def test_packed_kernel_blocks_reject_overlapping_manager_spans():
    cache = torch.empty((2, 6, 32, 8), dtype=torch.bfloat16).permute(1, 0, 2, 3)
    spec = _full_spec(block_size=64, num_kv_heads=2, head_size=4)
    with pytest.raises(ValueError):
        moriio_layout.get_layer_transfer_geometry("layer", cache, {"layer": spec})


def test_kernel_block_layout_without_spec_dimensions_rejects_ambiguous_axes():
    cache = torch.empty((2, 32, 8, 2, 3), dtype=torch.bfloat16)
    worker = _worker(
        {"layer": cache},
        {"layer": SimpleNamespace(block_size=16)},
    )

    with pytest.raises(ValueError, match="Ambiguous MoRIIO kernel-block"):
        moriio_layout.get_layer_transfer_geometry(
            "layer", cache, worker.layer_to_spec, remote_num_blocks=8
        )


def test_mixed_layers_compute_distinct_offsets_per_layer():
    kv_caches = {
        "separated": torch.empty((2, 8, 4, 2, 3), dtype=torch.bfloat16),
        "interleaved": torch.empty((8, 2, 4, 2, 3), dtype=torch.bfloat16),
        "indexer": torch.empty((8, 1, 4, 3), dtype=torch.bfloat16),
    }
    worker = _worker(
        kv_caches,
        {
            "separated": _full_spec(),
            "interleaved": _full_spec(),
            "indexer": _mla_spec(),
        },
    )

    separated = moriio_layout.compute_block_transfer_offsets(
        "separated",
        kv_caches["separated"],
        worker.layer_to_spec,
        [1, 3],
        [4, 5],
        _remote_meta().num_blocks,
    )
    interleaved = moriio_layout.compute_block_transfer_offsets(
        "interleaved",
        kv_caches["interleaved"],
        worker.layer_to_spec,
        [1, 3],
        [4, 5],
        _remote_meta().num_blocks,
    )
    indexer = moriio_layout.compute_block_transfer_offsets(
        "indexer",
        kv_caches["indexer"],
        worker.layer_to_spec,
        [1, 3],
        [4, 5],
        _remote_meta().num_blocks,
    )

    assert separated != interleaved
    assert separated != indexer
    assert interleaved != indexer


def test_write_transfer_plan_caches_offsets_per_layer_geometry():
    kv_caches = {
        "dense0": torch.empty((8, 2, 4, 2, 3), dtype=torch.bfloat16),
        "dense1": torch.empty((8, 2, 4, 2, 3), dtype=torch.bfloat16),
        "indexer": torch.empty((8, 1, 4, 3), dtype=torch.bfloat16),
    }
    calls: list[str] = []

    class FakeWorker:
        _has_mamba: bool
        layer_to_group: dict[str, int]
        kv_caches: dict[str, torch.Tensor]
        layer_name_to_local_kv_cache_metadata: dict[str, list[Any]]

        def _region_session_indices(self, layer_name):
            return [list(self.kv_caches).index(layer_name)]

        def _check_peer_block_size(self, layer_name, remote_moriio_meta):
            pass

        def _compute_block_transfer_offsets(
            self,
            layer_name,
            local_block_ids,
            remote_block_ids,
            remote_moriio_meta,
            remote_engine_id=None,
            block_plans=None,
        ):
            calls.append(layer_name)
            call_id = len(calls)
            return ([call_id], [call_id + 10], [call_id + 20])

    fake_worker = FakeWorker()
    fake_worker._has_mamba = False
    fake_worker.layer_to_group = dict.fromkeys(kv_caches, 0)
    fake_worker.kv_caches = kv_caches
    fake_worker.layer_name_to_local_kv_cache_metadata = {name: [] for name in kv_caches}
    writer = MoRIIOWriter.__new__(MoRIIOWriter)
    writer._worker_ref = lambda: fake_worker
    request_info = RemoteAllocInfo(block_ids=[[4, 5]])
    remote_meta = _remote_meta()

    dense0_plan = writer._prepare_transfer_plan(
        _write_task("dense0"),
        request_info,
        remote_meta,
    )
    dense1_plan = writer._prepare_transfer_plan(
        _write_task("dense1"),
        request_info,
        remote_meta,
    )
    indexer_plan = writer._prepare_transfer_plan(
        _write_task("indexer"),
        request_info,
        remote_meta,
    )

    assert calls == ["dense0", "dense1", "indexer"]
    assert dense0_plan.transfer_local_offsets == [1]
    assert dense1_plan.transfer_local_offsets == [2]
    assert indexer_plan.transfer_local_offsets == [3]
    assert len(request_info.transfer_offsets) == 3


def test_layers_of_one_geometry_share_a_block_plan(monkeypatch):
    kv_caches = {
        "dense0": torch.empty((8, 2, 4, 2, 3), dtype=torch.bfloat16),
        "dense1": torch.empty((8, 2, 4, 2, 3), dtype=torch.bfloat16),
        "indexer": torch.empty((8, 1, 4, 3), dtype=torch.bfloat16),
        "long_row": torch.empty((8, 1, 4, 3), dtype=torch.bfloat16),
    }
    worker = moriio_connector.MoRIIOConnectorWorker.__new__(
        moriio_connector.MoRIIOConnectorWorker
    )
    worker.kv_caches = kv_caches
    worker.layer_to_spec = {
        "dense0": _full_spec(),
        "dense1": _full_spec(),
        "indexer": _mla_spec(),
        "long_row": _mla_spec(),
    }
    worker.world_size = 1
    worker.kv_layer_mr_offset = {
        "dense0": 0,
        "dense1": 1000,
        "indexer": 2000,
        "long_row": 3000,
    }
    worker._remote_layer_mr_offset = (  # type: ignore[method-assign]
        lambda layer_name, meta, engine_id: 10 * worker.kv_layer_mr_offset[layer_name]
    )
    plan = Mock(side_effect=moriio_layout.plan_block_transfer_offsets)
    monkeypatch.setattr(moriio_connector, "plan_block_transfer_offsets", plan)
    meta = _remote_meta()
    meta.attention_block_strides = {"long_row": 48}
    local, remote = [6, 1, 2], [9, 4, 5, 7]
    block_plans: dict = {}

    for name, base in worker.kv_layer_mr_offset.items():
        offsets, remote_offsets, sizes = moriio_layout.compute_block_transfer_offsets(
            name,
            kv_caches[name],
            worker.layer_to_spec,
            local,
            remote,
            16,
            meta.attention_block_strides.get(name),
        )
        assert worker._compute_block_transfer_offsets(
            name, local, remote, meta, remote_engine_id="peer", block_plans=block_plans
        ) == (
            [x + base for x in offsets],
            [x + 10 * base for x in remote_offsets],
            sizes,
        )

    assert plan.call_count == len(block_plans) == 3


def test_write_scheduler_deduplicates_layers_and_seals_expected_count():
    request_info = RemoteAllocInfo(block_ids=[[4, 5]])
    wrapper = _wrapper_for_messages()
    wrapper.done_remote_allocate_req_dict["xfer"] = request_info
    writer = make_moriio_writer(
        SimpleNamespace(moriio_wrapper=wrapper, world_size=1, pp_size=1)
    )

    assert writer.schedule_write(_write_task("dense0"))
    assert not writer.schedule_write(_write_task("dense0"))
    assert writer.schedule_write(_write_task("indexer"))

    assert writer._write_task_q.qsize() == 2
    writer.seal_pending_transfers()

    assert request_info.writes_expected == 2
    assert writer._sealed_writes["xfer"] == 2


def test_hybrid_write_attention_uses_its_own_group_not_the_first_group():
    worker = SimpleNamespace(
        _has_mamba=True,
        kv_caches={"draft": torch.empty((8, 1, 4, 3))},
        layer_to_group={"draft": 2},
        _region_session_indices=lambda _: [5],
        _check_peer_block_size=lambda layer_name, remote_moriio_meta: None,
        _compute_block_transfer_offsets=Mock(return_value=([1], [2], [3])),
    )
    writer = make_moriio_writer(worker)
    task = _write_task("draft")
    task.local_block_ids = [[10], [20], [30, 31]]
    remote = RemoteAllocInfo(block_ids=[[40], [50], [60, 61, 62]])
    meta = _remote_meta()
    plan = writer._prepare_transfer_plan(task, remote, meta)
    worker._compute_block_transfer_offsets.assert_called_once_with(
        "draft",
        [30, 31],
        [60, 61],
        meta,
        remote_engine_id=task.dst_engine_id,
        block_plans=remote.block_plans,
    )
    assert plan.sess_idx == 5


@pytest.mark.parametrize(
    ("local_block_ids", "block_notify_list", "num_skip_blocks", "group", "written"),
    [
        # D cached block 0 and its range load ends at block 2.
        ([[10, 11, 12, 13]], [40, 41, 42], 1, 0, ([11, 12], [41, 42])),
        # One skip count for every group.
        ([[10, 11, 12]], [40, 41, 42, 43], 2, 0, ([12], [42, 43])),
        # One skip count per group: group 1 skips its first three blocks.
        (
            [[10, 11], [20, 21, 22, 23, 24]],
            [[40, 41], [50, 51, 52, 53, 54]],
            [1, 3],
            1,
            ([23, 24], [53, 54]),
        ),
    ],
)
def test_write_skips_blocks_the_consumer_prefix_cache_already_holds(
    local_block_ids, block_notify_list, num_skip_blocks, group, written
):
    worker = SimpleNamespace(
        _has_mamba=False,
        kv_caches={"dense": torch.empty((8, 2, 4, 2, 3))},
        layer_to_group={"dense": group},
        _region_session_indices=lambda _: [0],
        _check_peer_block_size=lambda layer_name, remote_moriio_meta: None,
        _compute_block_transfer_offsets=Mock(return_value=([1], [2], [3])),
    )
    writer = make_moriio_writer(worker)
    task = _write_task("dense")
    task.local_block_ids = local_block_ids
    set_role(ROLE.PRODUCER)
    wrapper = _wrapper_for_messages()
    wrapper._handle_message(
        msgpack.dumps(
            {
                "type": "remote_blocks",
                "transfer_id": "xfer",
                "block_notify_list": block_notify_list,
                # Per-group skips travel in their own key.
                "num_skip_blocks_per_group"
                if isinstance(num_skip_blocks, list)
                else "num_skip_blocks": num_skip_blocks,
            }
        )
    )
    meta = _remote_meta()
    info = wrapper.done_remote_allocate_req_dict["xfer"]
    writer._prepare_transfer_plan(task, info, meta)
    worker._compute_block_transfer_offsets.assert_called_once_with(
        "dense",
        *written,
        meta,
        remote_engine_id=task.dst_engine_id,
        block_plans=info.block_plans,
    )


def test_hybrid_write_posts_both_regions_before_layer_completion():
    from unittest.mock import Mock

    from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector import (
        MoRIIOConnectorWorker,
    )

    wrapper = _wrapper_for_messages()
    info = RemoteAllocInfo(block_ids=[[], [7], [9]])
    wrapper.done_remote_allocate_req_dict["xfer"] = info
    wrapper.write_remote_data = Mock(side_effect=["conv-status", "ssm-status"])
    worker = SimpleNamespace(
        moriio_wrapper=wrapper,
        tp_rank=0,
        get_engine_name_with_dp=lambda name, rank: name,
        _get_built_session=lambda name: (["conv-session", "ssm-session"], None),
        _is_mamba_layer=lambda name: True,
        _hybrid_payload_index_by_layer={"kda": 2},
        _region_session_indices=lambda name: [0, 1],
        kv_region_mr_offsets={},
        _compute_mamba_transfer_offsets=Mock(
            return_value=([10, 20, 30, 40], [50, 60, 70, 80], [2, 4, 8, 16], 3)
        ),
    )
    worker._mamba_blocks_for_layer = lambda name, blocks: (
        MoRIIOConnectorWorker._mamba_blocks_for_layer(worker, name, blocks)
    )
    worker._mamba_region_mr_offsets = lambda *args: (
        MoRIIOConnectorWorker._mamba_region_mr_offsets(worker, *args)
    )
    writer = make_moriio_writer(worker)
    task = _write_task("kda")
    task.local_block_ids = [[], [1], [3]]
    task.remote_tp_size = 2
    task.event = Mock()
    writer._execute_write_task(task)

    task.event.synchronize.assert_called_once()
    worker._compute_mamba_transfer_offsets.assert_called_once_with(
        "kda", [3], [9], remote_tp_size=2, remote_moriio_meta=None
    )
    assert wrapper.write_remote_data.call_args_list[0].args == (
        [2, 4, 8],
        [10, 20, 30],
        [50, 60, 70],
        "conv-session",
    )
    assert wrapper.write_remote_data.call_args_list[1].args == (
        [16],
        [40],
        [80],
        "ssm-session",
    )
    assert info.transfer_statuses == ["conv-status", "ssm-status"]
    assert info.writes_done == 1
    assert not info.completion_notified


def test_write_completion_notifies_once_after_all_sealed_writes_finish():
    class FakeWrapper:
        def __init__(self):
            self.done_remote_allocate_req_dict = {}
            self.done_req_ids = []
            self.lock = threading.Lock()
            self.notifications = []
            self.wait_count = 0
            self.waited_statuses = []
            self._terminal_transfer_ids = OrderedDict()

        def waiting_for_transfer_complete(self, transfer_statuses=None):
            self.wait_count += 1
            self.waited_statuses.append(list(transfer_statuses or []))

        def _is_transfer_terminal_locked(self, transfer_id):
            return transfer_id in self._terminal_transfer_ids

        def _mark_transfer_terminal_locked(self, transfer_id):
            self._terminal_transfer_ids[transfer_id] = None

        def send_notify(
            self,
            transfer_id,
            remote_ip,
            remote_port,
            message_type=None,
            message_fields=None,
        ):
            self.notifications.append(
                (transfer_id, remote_ip, remote_port, message_type, message_fields)
            )

    wrapper = FakeWrapper()
    request_info = RemoteAllocInfo(block_ids=[[4, 5]], writes_expected=2)
    request_info.transfer_statuses.extend(["status-a", "status-b"])
    request_info.completion_request_id = "req"
    # Final notify port is resolved in _execute_write_task; finalize reads it
    # as-is, so set the already-offset value (base 7000 + tp_rank-2 offset).
    request_info.completion_notify_port = 7002
    request_info.completion_remote_ip = "127.0.0.1"
    wrapper.done_remote_allocate_req_dict["xfer"] = request_info
    writer = make_moriio_writer(
        SimpleNamespace(moriio_wrapper=wrapper, tp_rank=2, pp_rank=0, pp_size=1)
    )
    writer._scheduled_writes["xfer"] = 2
    writer._scheduled_layers["xfer"] = {"dense0", "indexer"}
    writer._sealed_writes["xfer"] = 2

    writer._mark_write_done("xfer", request_info)
    assert wrapper.notifications == []
    writer._mark_write_done("xfer", request_info)
    writer._finalize_if_complete("xfer", request_info)

    assert wrapper.notifications == [("xfer", "127.0.0.1", 7002, "write_done", None)]
    assert wrapper.done_req_ids == [MoRIIOTransferAck("xfer")]
    assert wrapper.done_remote_allocate_req_dict == {}
    assert wrapper.wait_count == 1
    assert wrapper.waited_statuses == [["status-a", "status-b"]]
    assert request_info.transfer_statuses == []
    assert wrapper._is_transfer_terminal_locked("xfer")


def test_moriio_wrapper_waits_scoped_statuses_without_global_drain():
    class FakeStatus:
        def __init__(self):
            self.checked = 0

        def Succeeded(self):
            self.checked += 1
            return True

        def Failed(self):
            return False

    wrapper = MoRIIOWrapper.__new__(MoRIIOWrapper)
    wrapper.lock = threading.Lock()
    wrapper._transfer_timeout = 1
    wrapper.moriio_engine = object()
    global_status = FakeStatus()
    scoped_status = FakeStatus()
    wrapper.transfer_status = [global_status]

    wrapper.waiting_for_transfer_complete([scoped_status])

    assert scoped_status.checked == 1
    assert global_status.checked == 0
    assert wrapper.transfer_status == [global_status]


def test_write_failure_marks_terminal_and_clears_scheduled_state():
    wrapper = _wrapper_for_messages()
    wrapper.done_remote_allocate_req_dict["xfer"] = RemoteAllocInfo(block_ids=[[4, 5]])
    writer = make_moriio_writer(SimpleNamespace(moriio_wrapper=wrapper))
    writer._scheduled_writes["xfer"] = 2
    writer._scheduled_layers["xfer"] = {"dense0", "indexer"}
    writer._sealed_writes["xfer"] = 2

    writer._mark_request_done("xfer")

    assert wrapper.done_req_ids == [MoRIIOTransferAck("xfer")]
    assert wrapper.done_remote_allocate_req_dict == {}
    assert wrapper._is_transfer_terminal_locked("xfer")
    assert "xfer" not in writer._scheduled_writes
    assert "xfer" not in writer._scheduled_layers
    assert "xfer" not in writer._sealed_writes


def test_schedule_write_rejects_terminal_transfer_without_recreating_state():
    wrapper = _wrapper_for_messages()
    wrapper.done_remote_allocate_req_dict["xfer"] = RemoteAllocInfo(block_ids=[[4, 5]])
    writer = make_moriio_writer(SimpleNamespace(moriio_wrapper=wrapper))
    writer._scheduled_writes["xfer"] = 1
    writer._scheduled_layers["xfer"] = {"dense0"}
    writer._sealed_writes["xfer"] = 1

    writer._mark_request_done("xfer")

    assert not writer.schedule_write(_write_task("indexer"))
    assert writer._write_task_q.empty()
    assert "xfer" not in writer._scheduled_writes
    assert "xfer" not in writer._scheduled_layers
    assert "xfer" not in writer._sealed_writes


def test_late_remote_blocks_message_is_ignored_after_transfer_done():
    set_role(ROLE.PRODUCER)
    wrapper = _wrapper_for_messages()
    with wrapper.lock:
        wrapper._mark_transfer_terminal_locked("xfer")

    wrapper._handle_message(
        msgpack.dumps(
            {
                "type": "remote_blocks",
                "req_id": "req",
                "transfer_id": "xfer",
                "block_notify_list": [4, 5],
                "decode_rank": 3,
            }
        )
    )

    assert "xfer" not in wrapper.done_remote_allocate_req_dict


@pytest.mark.parametrize(
    ("role", "payload", "expected"),
    [
        pytest.param(
            ROLE.PRODUCER,
            msgpack.dumps(
                {
                    "type": "remote_blocks",
                    "req_id": "req",
                    "transfer_id": "xfer",
                    "block_notify_list": [4, 5],
                    "decode_rank": 3,
                }
            ),
            "remote_blocks",
            id="remote-blocks",
        ),
        pytest.param(
            ROLE.CONSUMER,
            msgpack.dumps({"type": "write_done", "transfer_id": "xfer"}),
            "write_done",
            id="write-done",
        ),
        pytest.param(
            ROLE.PRODUCER,
            msgpack.dumps({"type": "release", "transfer_id": "xfer"}),
            MoRIIOTransferAck("xfer"),
            id="release",
        ),
        pytest.param(
            ROLE.PRODUCER,
            msgpack.dumps(
                {
                    "type": "release",
                    "transfer_id": "xfer",
                    "consumer_tp_size": 8,
                }
            ),
            MoRIIOTransferAck("xfer", 8),
            id="release-consumer-tp-size",
        ),
        pytest.param(None, b"xfer", "plain", id="plain-string"),
    ],
)
def test_moriio_wrapper_routes_valid_messages(role, payload, expected):
    wrapper = _wrapper_for_messages()
    completions: list[str] = []
    if role is not None:
        set_role(role)
    if expected == "plain":
        wrapper._handle_completion_message = completions.append

    wrapper._handle_message(payload)

    if expected == "remote_blocks":
        request_info = wrapper.done_remote_allocate_req_dict["xfer"]
        assert request_info.block_ids == [[4, 5]]
        assert request_info.decode_dp_rank == 3
    elif expected == "write_done":
        assert wrapper.done_write_cache_req_ids == ["xfer"]
    elif expected == "plain":
        assert completions == ["xfer"]
    else:
        assert wrapper.done_req_ids == [expected]
        assert wrapper._is_transfer_terminal_locked("xfer")


@pytest.mark.parametrize(
    ("role", "payload", "match"),
    [
        pytest.param(
            None,
            msgpack.dumps({"type": "unknown", "transfer_id": "xfer"}),
            "Unhandled structured message type",
            id="unknown-structured-type",
        ),
        pytest.param(
            ROLE.PRODUCER,
            msgpack.dumps(
                {
                    "type": "remote_blocks",
                    "req_id": "req",
                    "transfer_id": "xfer",
                    "block_notify_list": [],
                }
            ),
            "block_notify_list cannot be empty",
            id="empty-remote-blocks",
        ),
        pytest.param(
            None,
            b"",
            "Unhandled message format",
            id="empty-completion",
        ),
    ],
)
def test_moriio_wrapper_rejects_invalid_messages(role, payload, match):
    wrapper = _wrapper_for_messages()
    if role is not None:
        set_role(role)
    wrapper._handle_completion_message = lambda msg: None

    with pytest.raises(MoRIIOError, match=match):
        wrapper._handle_message(payload)


def test_local_block_ids_longer_than_remote_raises():
    # A longer local list is a genuine bug here and must fail loudly; the WRITE
    # producer save path trims lookahead blocks before they reach this layer.
    cache = torch.empty((8, 2, 4, 2, 3), dtype=torch.bfloat16)  # interleaved
    worker = _worker({"layer": cache}, {"layer": _full_spec()})

    with pytest.raises(ValueError, match="longer than remote_block_ids"):
        moriio_layout.compute_block_transfer_offsets(
            "layer",
            cache,
            worker.layer_to_spec,
            [1, 3, 6, 7],
            [4, 5],
            _remote_meta().num_blocks,
        )


def test_shorter_local_block_ids_still_transfers_only_what_decode_allocated():
    # READ-mode partial transfer keeps its shorter-local behavior.
    cache = torch.empty((8, 2, 4, 2, 3), dtype=torch.bfloat16)
    worker = _worker({"layer": cache}, {"layer": _full_spec()})

    short = moriio_layout.compute_block_transfer_offsets(
        "layer", cache, worker.layer_to_spec, [1], [4, 5], _remote_meta().num_blocks
    )
    assert len(short[0]) == 1


@pytest.mark.parametrize(
    ("local_block_ids", "remote_block_ids", "match"),
    [
        ([-1], [0], "local block id -1"),
        ([0], [8], "remote block id 8"),
    ],
)
def test_block_ids_must_fit_registered_regions(
    local_block_ids, remote_block_ids, match
):
    cache = torch.empty((8, 2, 4, 2, 3), dtype=torch.bfloat16)
    worker = _worker({"layer": cache}, {"layer": _full_spec()})

    with pytest.raises(ValueError, match=match):
        moriio_layout.compute_block_transfer_offsets(
            "layer",
            cache,
            worker.layer_to_spec,
            local_block_ids,
            remote_block_ids,
            _remote_meta(num_blocks=8).num_blocks,
        )


def test_empty_local_block_ids_is_free_only_noop():
    cache = torch.empty((8, 2, 4, 2, 3), dtype=torch.bfloat16)
    worker = _worker({"layer": cache}, {"layer": _full_spec()})

    assert moriio_layout.compute_block_transfer_offsets(
        "layer", cache, worker.layer_to_spec, [], [4, 5], _remote_meta().num_blocks
    ) == ([], [], [])


def test_registration_regions_do_not_split_interleaved_or_mla_cache():
    separated = torch.empty((2, 8, 4, 2, 3), dtype=torch.bfloat16)
    interleaved = torch.empty((8, 2, 4, 2, 3), dtype=torch.bfloat16)
    indexer = torch.empty((8, 1, 4, 3), dtype=torch.bfloat16)
    worker = _worker(
        {
            "separated": separated,
            "interleaved": interleaved,
            "indexer": indexer,
        },
        {
            "separated": _full_spec(),
            "interleaved": _full_spec(),
            "indexer": _mla_spec(),
        },
    )

    separated_regions = moriio_layout.iter_layer_registration_regions(
        "separated", separated, worker.layer_to_spec
    )
    interleaved_regions = moriio_layout.iter_layer_registration_regions(
        "interleaved", interleaved, worker.layer_to_spec
    )
    indexer_regions = moriio_layout.iter_layer_registration_regions(
        "indexer", indexer, worker.layer_to_spec
    )

    assert [region[0].data_ptr() for region in separated_regions] == [
        separated[0].data_ptr(),
        separated[1].data_ptr(),
    ]
    assert separated_regions[0][1] == 8 * 48
    assert separated_regions[1][1] == 8 * 48

    assert len(interleaved_regions) == 1
    assert interleaved_regions[0][0].data_ptr() == interleaved.data_ptr()
    assert interleaved_regions[0][1] == 8 * 2 * 48

    assert len(indexer_regions) == 1
    assert indexer_regions[0][0].data_ptr() == indexer.data_ptr()
    assert indexer_regions[0][1] == 8 * 24


def test_registration_regions_use_layer_num_blocks():
    cache = torch.empty((4, 2, 4, 2, 3), dtype=torch.bfloat16)
    worker = _worker({"layer": cache}, {"layer": _full_spec()}, num_blocks=8)

    regions = moriio_layout.iter_layer_registration_regions(
        "layer", cache, worker.layer_to_spec
    )

    assert len(regions) == 1
    assert regions[0][1] == 4 * 2 * 48


def test_unsupported_shape_raises_value_error():
    # A 4-D view whose head/state/content dims all disagree with the spec (a
    # standardized [B, H, N, C] view for _full_spec would be (8, 2, 4, 6)).
    cache = torch.empty((8, 3, 5, 7), dtype=torch.bfloat16)
    worker = _worker({"layer": cache}, {"layer": _full_spec()})

    with pytest.raises(ValueError, match="Unsupported MoRIIO K/V cache shape"):
        moriio_layout.get_layer_transfer_geometry("layer", cache, worker.layer_to_spec)


# ---------------------------------------------------------------------------
# Mamba/KDA (conv + ssm) transfer geometry
# ---------------------------------------------------------------------------


def _slot_strided(num_slots, per_slot_shape, slot_stride, dtype=torch.bfloat16):
    """Build a slot-strided view: shape (num_slots, *per_slot_shape) whose slot
    stride (dim 0) exceeds the per-slot element count, mimicking the K3 KDA
    conv/ssm cache tensors."""
    inner = 1
    for d in per_slot_shape:
        inner *= d
    assert slot_stride >= inner
    backing = torch.zeros(num_slots * slot_stride, dtype=dtype)
    inner_strides: list[int] = []
    acc = 1
    for d in reversed(per_slot_shape):
        inner_strides.insert(0, acc)
        acc *= d
    return backing.as_strided(
        (num_slots, *per_slot_shape), (slot_stride, *inner_strides)
    )


def _gdn_split_info(conv_rows=3, key_dim=4, value_dim=8, dtype_size=2):
    """A GDN-style conv split: sub-projections (key, key, value)."""
    conv_dim = 2 * key_dim + value_dim
    conv_state_bytes = conv_dim * conv_rows * dtype_size
    ssm_state_bytes = 64  # opaque here; ssm size is taken from the tensor
    return MambaConvSplitInfo(
        conv_rows=conv_rows,
        local_proj_dims=(key_dim, key_dim, value_dim),
        conv_dtype_size=dtype_size,
        ssm_sizes=(conv_state_bytes, ssm_state_bytes),
    )


def test_mamba_transfer_geometry_is_slot_strided():
    split = _gdn_split_info()
    conv_dim = sum(split.local_proj_dims)
    conv = _slot_strided(5, (conv_dim, split.conv_rows), slot_stride=200)
    ssm = _slot_strided(5, (2, 4, 4), slot_stride=64)

    geom = moriio_layout.get_mamba_transfer_geometry(conv, ssm)

    assert geom.conv_slot_stride == 200
    assert geom.ssm_slot_stride == 64
    assert geom.ssm_slot_bytes == (2 * 4 * 4) * ssm.element_size()
    # Region spans the full slot-strided extent (shape[0] * stride(0)), not just
    # numel(), so the highest-slot transfers stay in-bounds.
    assert geom.conv_region_len == conv.shape[0] * conv.stride(0) * conv.element_size()
    assert geom.ssm_region_len == ssm.shape[0] * ssm.stride(0) * ssm.element_size()


def test_kda_conv_ssm_unpacks_padded_pages_as_aliasing_strided_views():
    num_blocks = 4
    page_bytes = 128
    conv_shape = (3, 4)
    ssm_shape = (2, 2, 4)
    conv_bytes = math.prod(conv_shape) * torch.bfloat16.itemsize
    ssm_bytes = math.prod(ssm_shape) * torch.bfloat16.itemsize
    assert conv_bytes + ssm_bytes < page_bytes

    pages = torch.zeros((num_blocks, 1, 1, page_bytes), dtype=torch.uint8)
    spec = MambaSpec(
        block_size=1,
        shapes=(conv_shape, ssm_shape),
        dtypes=(torch.bfloat16, torch.bfloat16),
        page_size_padded=page_bytes,
    )

    conv, ssm = moriio_layout.kda_conv_ssm(pages, spec)

    assert conv.shape == (num_blocks, *conv_shape)
    assert ssm.shape == (num_blocks, *ssm_shape)
    assert conv.stride() == (page_bytes // 2, 4, 1)
    assert ssm.stride() == (page_bytes // 2, 8, 4, 1)
    assert conv.untyped_storage().data_ptr() == pages.untyped_storage().data_ptr()
    assert ssm.untyped_storage().data_ptr() == pages.untyped_storage().data_ptr()
    assert conv.storage_offset() == 0
    assert ssm.storage_offset() * ssm.element_size() == conv_bytes

    conv[1].fill_(1)
    ssm[2].fill_(2)
    assert torch.all(pages[1, 0, 0, :conv_bytes].view(torch.bfloat16) == 1)
    assert torch.all(
        pages[2, 0, 0, conv_bytes : conv_bytes + ssm_bytes].view(torch.bfloat16) == 2
    )


def test_kda_conv_ssm_accepts_strided_blocks_without_copying():
    backing = torch.zeros(4 * 256, dtype=torch.uint8)
    pages = backing.as_strided((4, 1, 1, 128), (256, 128, 128, 1))
    spec = MambaSpec(
        block_size=1,
        shapes=((3, 4), (2, 2, 4)),
        dtypes=(torch.bfloat16, torch.bfloat16),
        page_size_padded=128,
    )

    conv, ssm = moriio_layout.kda_conv_ssm(pages, spec)

    assert not pages.is_contiguous()
    assert conv.stride(0) == 128
    assert ssm.stride(0) == 128
    assert conv.untyped_storage().data_ptr() == backing.data_ptr()
    assert ssm.untyped_storage().data_ptr() == backing.data_ptr()


def test_kda_conv_ssm_rejects_noncontiguous_page_bytes():
    pages = torch.zeros((4, 1, 1, 256), dtype=torch.uint8)[..., ::2]
    spec = MambaSpec(
        block_size=1,
        shapes=((3, 4), (2, 2, 4)),
        dtypes=(torch.bfloat16, torch.bfloat16),
        page_size_padded=128,
    )

    with pytest.raises(ValueError, match="contiguous byte dimension"):
        moriio_layout.kda_conv_ssm(pages, spec)


def test_kda_conv_ssm_rejects_non_byte_packed_cache():
    pages = torch.zeros((4, 1, 1, 128), dtype=torch.bfloat16)
    spec = MambaSpec(
        block_size=1,
        shapes=((3, 4), (2, 2, 4)),
        dtypes=(torch.bfloat16, torch.bfloat16),
        page_size_padded=128,
    )

    with pytest.raises(ValueError, match="byte-sized dtype"):
        moriio_layout.kda_conv_ssm(pages, spec)


def test_mamba_transfer_geometry_requires_matching_slot_counts():
    conv = torch.empty((5, 4, 3), dtype=torch.bfloat16)
    ssm = torch.empty((4, 2, 4, 4), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="conv/ssm slot count mismatch"):
        moriio_layout.get_mamba_transfer_geometry(conv, ssm)


def test_mamba_transfer_geometry_rejects_empty_caches():
    conv = torch.empty((0, 4, 3), dtype=torch.bfloat16)
    ssm = torch.empty((0, 2, 4, 4), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="at least one slot"):
        moriio_layout.get_mamba_transfer_geometry(conv, ssm)


def test_mamba_conv_ssm_offsets_homogeneous_tp():
    split = _gdn_split_info()
    conv_dim = sum(split.local_proj_dims)
    conv = _slot_strided(6, (conv_dim, split.conv_rows), slot_stride=200)
    ssm = _slot_strided(6, (2, 4, 4), slot_stride=64)
    geom = moriio_layout.get_mamba_transfer_geometry(conv, ssm)

    local_slots = [1, 2]
    remote_slots = [1, 2]
    template = moriio_layout.build_mamba_offset_template(conv, ssm, split, tp_ratio=1)
    local_offs, remote_offs, sizes = moriio_layout.apply_mamba_offset_template(
        template, local_slots, remote_slots
    )

    n_conv = moriio_layout.compute_mamba_conv_split_count(local_slots, split)
    assert n_conv == len(local_slots) * len(split.local_proj_dims)
    assert len(local_offs) == n_conv + len(local_slots)

    # Homogeneous TP: remote conv slices equal local slices; since local==remote
    # slots, conv local and remote offsets coincide.
    loc_co = split.local_conv_offsets
    rem_co = split.remote_conv_offsets(0, 1)
    k = 0
    esz = conv.element_size()
    for ls, rs in zip(local_slots, remote_slots):
        lbase = ls * geom.conv_slot_stride * esz
        rbase = rs * geom.conv_slot_stride * esz
        for (loff, _), (roff, rsz) in zip(loc_co, rem_co):
            assert local_offs[k] == lbase + loff
            assert remote_offs[k] == rbase + roff
            assert sizes[k] == rsz
            k += 1

    # SSM: whole per-slot block, no head sharding at tp_ratio == 1.
    essz = ssm.element_size()
    for j, (ls, rs) in enumerate(zip(local_slots, remote_slots)):
        assert local_offs[n_conv + j] == ls * geom.ssm_slot_stride * essz
        assert remote_offs[n_conv + j] == rs * geom.ssm_slot_stride * essz
        assert sizes[n_conv + j] == geom.ssm_slot_bytes


def test_mamba_conv_ssm_offsets_heterogeneous_tp_is_gated():
    # Heterogeneous-TP mamba transfer is a documented follow-up (remote slot
    # stride + multi-rank fan-in gather). Until then the offset helper must fail
    # loudly rather than silently transfer wrong bytes, since the mamba path
    # bypasses the attention KV-head validator.
    split = _gdn_split_info()
    conv_dim = sum(split.local_proj_dims)
    conv = _slot_strided(4, (conv_dim, split.conv_rows), slot_stride=200)
    ssm = _slot_strided(4, (2, 4, 4), slot_stride=64)
    with pytest.raises(NotImplementedError):
        moriio_layout.build_mamba_offset_template(conv, ssm, split, tp_ratio=2)


def test_local_mamba_slots_must_fit_registered_regions():
    split = _gdn_split_info()
    conv_dim = sum(split.local_proj_dims)
    conv = _slot_strided(6, (conv_dim, split.conv_rows), slot_stride=200)
    ssm = _slot_strided(6, (2, 4, 4), slot_stride=64)
    template = moriio_layout.build_mamba_offset_template(conv, ssm, split, tp_ratio=1)

    with pytest.raises(ValueError, match="local mamba slot 6"):
        moriio_layout.apply_mamba_offset_template(template, [6], [0])


@pytest.mark.parametrize(
    ("local_slots", "remote_slots"),
    [([1, 2], [3]), ([1], [2, 3])],
)
def test_mamba_slot_counts_must_match(local_slots, remote_slots):
    split = _gdn_split_info()
    conv_dim = sum(split.local_proj_dims)
    conv = _slot_strided(6, (conv_dim, split.conv_rows), slot_stride=200)
    ssm = _slot_strided(6, (2, 4, 4), slot_stride=64)
    template = moriio_layout.build_mamba_offset_template(conv, ssm, split, tp_ratio=1)

    with pytest.raises(ValueError, match="slot counts must match"):
        moriio_layout.apply_mamba_offset_template(template, local_slots, remote_slots)


def test_remote_mamba_slots_must_be_non_negative():
    split = _gdn_split_info()
    conv_dim = sum(split.local_proj_dims)
    conv = _slot_strided(6, (conv_dim, split.conv_rows), slot_stride=200)
    ssm = _slot_strided(6, (2, 4, 4), slot_stride=64)
    template = moriio_layout.build_mamba_offset_template(conv, ssm, split, tp_ratio=1)

    with pytest.raises(ValueError, match="must be non-negative"):
        moriio_layout.apply_mamba_offset_template(template, [1], [-1])


@pytest.mark.parametrize("dcp_runs", [False, True])
def test_block_outer_stage_writes_into_a_longer_peer_block_row(dcp_runs):
    """A pipeline stage under a block-outer layout packs only its own layers
    into a block row, so the decode's row is longer; each block must land at
    the peer's stride."""
    spec = _mla_spec()
    page = spec.page_size_bytes
    num_blocks = 3
    stage_raw = torch.arange(num_blocks * page, dtype=torch.int32).remainder(251)
    stage_raw = stage_raw.to(torch.uint8)
    decode_raw = torch.full((num_blocks * 2 * page,), 255, dtype=torch.uint8)
    # The stage holds layer "b" only; the decode holds "a" and "b".
    [stage] = create_kv_cache_views(
        stage_raw,
        spec,
        num_blocks,
        KVCacheLayout.BLHNC,
        KVCacheTensor(
            size=num_blocks * page, layers=["b"], layer_stride=page, block_stride=page
        ),
    )
    _, decode = create_kv_cache_views(
        decode_raw,
        spec,
        num_blocks,
        KVCacheLayout.BLHNC,
        KVCacheTensor(
            size=num_blocks * 2 * page,
            layers=["a", "b"],
            layer_stride=page,
            block_stride=2 * page,
        ),
    )
    specs = {"b": spec}
    remote_stride = 2 * page
    if dcp_runs:
        runs = (np.array([1]), np.array([0]), np.array([2]), np.array([0]))
        local, remote, sizes = moriio_layout.compute_token_run_offsets(
            "b",
            stage,
            specs,
            runs,
            spec.block_size,
            num_blocks,
            spec.head_size,
            remote_block_stride_bytes=remote_stride,
        )
    else:
        local, remote, sizes = moriio_layout.compute_block_transfer_offsets(
            "b",
            stage,
            specs,
            [1],
            [2],
            remote_num_blocks=num_blocks,
            remote_block_stride_bytes=remote_stride,
        )
    # Offsets are relative to each side's layer "b" base address.
    decode_base = decode.data_ptr() - decode_raw.data_ptr()
    for start, end, length in zip(local, remote, sizes):
        decode_raw[decode_base + end : decode_base + end + length].copy_(
            stage_raw[start : start + length]
        )
    assert torch.equal(decode[2].view(torch.uint8), stage[1].view(torch.uint8))
    # Layer "a" and the other blocks of "b" stay untouched.
    assert torch.all(decode_raw[: 2 * page * 2 + decode_base] == 255)
    assert torch.all(decode_raw[decode_base + 2 * 2 * page + page :] == 255)
