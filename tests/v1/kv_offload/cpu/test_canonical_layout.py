# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
import mmap
import time
import uuid
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tests.v1.kv_offload.cpu.helpers import _nhd_mapping, _ref
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CanonicalPageMapping,
    CopyRun,
    GPULoadStoreSpec,
    ReqContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.config import OffloadingGroupConfig
from vllm.v1.kv_offload.cpu.common import (
    CPULoadStoreSpec,
    GroupSlotLayout,
    get_group_slot_layouts,
)
from vllm.v1.kv_offload.cpu.endpoints.local import LocalCPUEndpoint, pin_mmap_region
from vllm.v1.kv_offload.cpu.engines.base import CopyEngine
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime
from vllm.v1.kv_offload.cpu.platforms.factory import get_device_runtime
from vllm.v1.kv_offload.cpu.rows import TensorRows
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.worker import (
    CPUOffloadingWorker,
    SingleDirectionOffloadingHandler,
    _build_copy_plan,
    _canonical_page_ids,
)
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers


def test_copy_plan_unrolls_runs():
    plan = _build_copy_plan(_ref(_nhd_mapping()), device_to_cpu=True)
    k_dst = [256, 768, 1280, 1792]
    assert plan.frag_offsets_src.tolist() == [0, 128, 256, 384, 512, 640, 768, 896]
    assert plan.frag_offsets_dst.tolist() == k_dst + [2048 + o for o in k_dst]
    assert plan.frag_sizes.tolist() == [128] * 8
    assert plan.num_frags == 8


def test_load_direction_swaps_offsets():
    store = _build_copy_plan(_ref(_nhd_mapping()), device_to_cpu=True)
    load = _build_copy_plan(_ref(_nhd_mapping()), device_to_cpu=False)
    assert np.array_equal(store.frag_offsets_src, load.frag_offsets_dst)
    assert np.array_equal(store.frag_offsets_dst, load.frag_offsets_src)
    assert np.array_equal(store.frag_sizes, load.frag_sizes)


def test_writer_rotation_matches_is_writer():
    # Replicas take turns writing shared canonical pages, keyed by the
    # CPU-side canonical page id; the enumeration must agree with is_writer
    identity = CopyRun(0, 0, 256, 1, 256, 256)
    mapping = CanonicalPageMapping(256, 256, (identity,), 2, 1, True)
    ids = _canonical_page_ids(
        np.array([3, 7, 9]), blocks_per_chunk=4, count=10, skip_count=2
    )
    assert ids.tolist() == [14, 15, 28, 29, 30, 31, 36, 37, 38, 39]
    mask = ids % mapping.num_writers == mapping.writer_index
    assert mask.tolist() == [mapping.is_writer(int(b)) for b in ids]


def _tp2_rank_mapping(rank: int) -> CanonicalPageMapping:
    # 4-token NHD page, 4 total heads of 64B, tp=2: rank holds 2 heads,
    # so K and V each scatter as 4 per-token 128B fragments
    runs = (
        CopyRun(0, rank * 128, 128, 4, 128, 256),
        CopyRun(512, 1024 + rank * 128, 128, 4, 128, 256),
    )
    return CanonicalPageMapping(2048, 1024, runs, 1, 0, True)


def _whole_page_mapping() -> CanonicalPageMapping:
    identity = CopyRun(0, 0, 2048, 1, 2048, 2048)
    return CanonicalPageMapping(2048, 2048, (identity,), 1, 0, True)


def _transfer(handler, kv_caches, num_blocks: int) -> None:
    block_ids = list(range(num_blocks))
    gpu_spec = GPULoadStoreSpec(
        block_ids, group_sizes=(num_blocks,), block_indices=(0,)
    )
    cpu_spec = CPULoadStoreSpec(block_ids)
    device_ptrs = resolve_device_pointers(gpu_spec, kv_caches)
    assert handler.transfer_async(0, device_ptrs, cpu_spec, wait_for_compute=True)
    deadline = time.time() + 30
    while time.time() < deadline:
        if handler.get_finished():
            return
        time.sleep(0.001)
    raise TimeoutError("transfer did not complete")


def _make_kv_caches(gpu_tensor, mapping):
    page = mapping.local_page_size_bytes
    return CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(tensor=gpu_tensor, page_size_bytes=page)],
        group_data_refs=[
            [CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page, mapping=mapping)]
        ],
    )


def _canonical_handler(cpu_tensor, mapping, device_to_cpu):
    page = mapping.local_page_size_bytes
    refs = [[CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page, mapping=mapping)]]
    return SingleDirectionOffloadingHandler(
        cpu_rows=[TensorRows.of(cpu_tensor)],
        blocks_per_chunk=1,
        layer_refs_per_group=refs,
        device_to_cpu=device_to_cpu,
        canonical_layout=True,
        engine=get_device_runtime().create_copy_engine(
            device_to_cpu=device_to_cpu,
            host_memory_is_pinned=True,
            page_sizes=(page,),
        ),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_roundtrip_assembles_canonical_page_across_ranks():
    """Two TP2-style rank handlers must scatter into one shared canonical
    CPU page such that each rank reloads bit-exact and a whole-page (TP1)
    reader sees both shards — the cross-topology contract."""
    torch.manual_seed(0)
    num_blocks = 4
    gpu_rank = [
        torch.randint(-128, 128, (num_blocks, 1024), dtype=torch.int8, device="cuda")
        for _ in range(2)
    ]
    cpu_canonical = torch.zeros(num_blocks, 2048, dtype=torch.int8, pin_memory=True)

    for rank in (0, 1):
        mapping = _tp2_rank_mapping(rank)
        kv_caches = _make_kv_caches(gpu_rank[rank], mapping)
        store = _canonical_handler(cpu_canonical, mapping, device_to_cpu=True)
        _transfer(store, kv_caches, num_blocks)
    torch.accelerator.synchronize()

    # independent oracle: replay each rank's runs in numpy
    expected = np.zeros((num_blocks, 2048), dtype=np.int8)
    for rank in (0, 1):
        local = gpu_rank[rank].cpu().numpy()
        for run in _tp2_rank_mapping(rank).runs:
            for i in range(run.num_fragments):
                lo = run.local_offset + i * run.local_stride
                co = run.canonical_offset + i * run.canonical_stride
                expected[:, co : co + run.fragment_size] = local[
                    :, lo : lo + run.fragment_size
                ]
    assert np.array_equal(cpu_canonical.numpy(), expected)

    # each rank reloads its shard bit-exact
    gpu_back = torch.zeros(num_blocks, 1024, dtype=torch.int8, device="cuda")
    mapping = _tp2_rank_mapping(0)
    kv_caches = _make_kv_caches(gpu_back, mapping)
    load = _canonical_handler(cpu_canonical, mapping, device_to_cpu=False)
    _transfer(load, kv_caches, num_blocks)
    torch.accelerator.synchronize()
    assert torch.equal(gpu_back, gpu_rank[0])

    # a whole-page reader (TP1 topology) sees the assembled page
    gpu_full = torch.zeros(num_blocks, 2048, dtype=torch.int8, device="cuda")
    mapping = _whole_page_mapping()
    kv_caches = _make_kv_caches(gpu_full, mapping)
    load_full = _canonical_handler(cpu_canonical, mapping, device_to_cpu=False)
    _transfer(load_full, kv_caches, num_blocks)
    torch.accelerator.synchronize()
    assert torch.equal(gpu_full.cpu(), cpu_canonical)


# 4-token NHD page, 4 total heads of 64 bytes: canonical page holds
# [K: token x head][V: token x head] = 2048 bytes per block
_TOTAL_HEADS = 4
_HEAD_BYTES = 64
_BLOCK_TOKENS = 4
_CANONICAL_PAGE = 2 * _BLOCK_TOKENS * _TOTAL_HEADS * _HEAD_BYTES


def _nhd_shard_mapping(tp: int, rank: int) -> CanonicalPageMapping:
    """Rank's head-shard mapping into the canonical NHD page at the given tp."""
    local_heads = _TOTAL_HEADS // tp
    frag = local_heads * _HEAD_BYTES
    canonical_row = _TOTAL_HEADS * _HEAD_BYTES
    k_run = CopyRun(0, rank * frag, frag, _BLOCK_TOKENS, frag, canonical_row)
    v_run = CopyRun(
        _BLOCK_TOKENS * frag,
        _BLOCK_TOKENS * canonical_row + rank * frag,
        frag,
        _BLOCK_TOKENS,
        frag,
        canonical_row,
    )
    return CanonicalPageMapping(
        _CANONICAL_PAGE, 2 * _BLOCK_TOKENS * frag, (k_run, v_run), 1, 0, True
    )


def _head_shard(full_kv: torch.Tensor, tp: int, rank: int) -> torch.Tensor:
    """This rank's local page rows out of the (blocks, 2, tokens, heads,
    head_bytes) ground truth."""
    local_heads = _TOTAL_HEADS // tp
    shard = full_kv[:, :, :, rank * local_heads : (rank + 1) * local_heads, :]
    return shard.reshape(full_kv.shape[0], -1).contiguous()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("writer_tp,reader_tp", [(2, 4), (4, 2), (2, 1), (4, 4)])
def test_cross_topology_roundtrip(writer_tp: int, reader_tp: int):
    """KV written at one tp must be readable at another: writer ranks scatter
    head shards into a shared canonical region, reader ranks gather their own
    shards, and every reader must see the writers' ground-truth bytes."""
    torch.manual_seed(0)
    num_blocks = 3
    full_kv = torch.randint(
        -128,
        128,
        (num_blocks, 2, _BLOCK_TOKENS, _TOTAL_HEADS, _HEAD_BYTES),
        dtype=torch.int8,
    )

    engine_id = str(uuid.uuid4())
    row_stride = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    assert row_stride >= _CANONICAL_PAGE
    regions: list[SharedOffloadRegion] = []

    def canonical_view(rank: int, world_size: int) -> torch.Tensor:
        region = SharedOffloadRegion(
            engine_id=engine_id,
            num_chunks=num_blocks,
            rank=rank,
            unlink_owner=len(regions) == writer_tp + reader_tp - 1,
            kv_bytes_per_chunk=row_stride,
            cpu_page_size=row_stride // world_size,
            registrar=get_device_runtime(),
        )
        regions.append(region)
        # The Triton load path dereferences CPU pointers on the GPU, which is
        # only legal on pinned memory; production pins via CPUOffloadingWorker
        pin_mmap_region(region)
        assert region.is_pinned
        return region.create_canonical_view(0, _CANONICAL_PAGE)

    try:
        for rank in range(writer_tp):
            mapping = _nhd_shard_mapping(writer_tp, rank)
            gpu_shard = _head_shard(full_kv, writer_tp, rank).cuda()
            kv_caches = _make_kv_caches(gpu_shard, mapping)
            store = _canonical_handler(
                canonical_view(rank, writer_tp),
                mapping,
                device_to_cpu=True,
            )
            _transfer(store, kv_caches, num_blocks)
        torch.accelerator.synchronize()

        for rank in range(reader_tp):
            expected = _head_shard(full_kv, reader_tp, rank)
            gpu_out = torch.zeros_like(expected, device="cuda")
            mapping = _nhd_shard_mapping(reader_tp, rank)
            kv_caches = _make_kv_caches(gpu_out, mapping)
            load = _canonical_handler(
                canonical_view(rank, reader_tp),
                mapping,
                device_to_cpu=False,
            )
            _transfer(load, kv_caches, num_blocks)
            torch.accelerator.synchronize()
            assert torch.equal(gpu_out.cpu(), expected), (
                f"reader tp={reader_tp} rank={rank} bytes diverge from the "
                f"tp={writer_tp} writers' ground truth"
            )
    finally:
        for region in regions:
            region.cleanup()


@pytest.mark.parametrize("blocks_per_chunk", [1, 2, 3])
@pytest.mark.parametrize("split_page_size", [8, 16])
@pytest.mark.parametrize("world_size", [2, 4])
def test_per_group_copy_descriptors_roundtrip_on_cpu(
    tmp_path, blocks_per_chunk, split_page_size, world_size
):
    """Each rank must reload exact bytes from its own slots or one shared copy."""
    groups = (
        OffloadingGroupConfig(
            2, ("replicated",), 0, kv_bytes_per_block=32, replicated_layout=True
        ),
        OffloadingGroupConfig(2, ("split",), 1, kv_bytes_per_block=2 * split_page_size),
    )
    layouts = get_group_slot_layouts(
        groups,
        world_size,
        max(g.kv_bytes_per_block for g in groups) * blocks_per_chunk,
        blocks_per_chunk,
    )
    manager = CPUOffloadingManager(10, group_slot_layouts=layouts)
    ctx = ReqContext("roundtrip")
    keys = [make_offload_key(bytes([i]), g) for g in range(2) for i in range(2)]
    store = manager.prepare_store(
        keys, [2, 4, 2, 4], ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    assert store is not None and store.keys_to_store == keys
    cpu_spec = store.store_spec
    assert isinstance(cpu_spec, CPULoadStoreSpec)
    rank_chunk_ids = cpu_spec.rank_chunk_ids
    if rank_chunk_ids is None:
        # Every key fits one slot, so all ranks use the block ids.
        rank_chunk_ids = np.tile(cpu_spec.block_ids, (world_size, 1))
    workers = []
    caches = []
    regions = []
    try:
        for rank in range(world_size):
            region = SharedOffloadRegion(
                engine_id="group-test",
                num_chunks=10,
                rank=0,
                kv_bytes_per_chunk=mmap.PAGESIZE,
                cpu_page_size=mmap.PAGESIZE,
                mmap_path=str(tmp_path / "group.mmap"),
                populate=False,
                unlink_owner=rank == world_size - 1,
            )
            regions.append(region)
            tensors = [
                torch.zeros(2 * blocks_per_chunk, 16, dtype=torch.int8)
                for _ in range(2)
            ]
            cache = CanonicalKVCaches(
                [CanonicalKVCacheTensor(tensor, 16) for tensor in tensors],
                [
                    [CanonicalKVCacheRef(0, size), CanonicalKVCacheRef(1, size)]
                    for size in (16, split_page_size)
                ],
            )
            caches.append(cache)
            runtime = MagicMock(spec=DeviceRuntime)
            runtime.create_copy_engine.return_value = MagicMock(spec=CopyEngine)
            workers.append(
                CPUOffloadingWorker(
                    endpoint=LocalCPUEndpoint(
                        cache,
                        blocks_per_chunk,
                        10,
                        region,
                        groups=groups,
                        rank=rank,
                        slot_layouts=layouts,
                        runtime=runtime,
                    )
                )
            )

        def transfer(rank, group_idx, store):
            cache = caches[rank]
            for index, tensor in enumerate(cache.tensors):
                tensor.tensor.fill_(
                    (11 + rank if group_idx == 0 else 20 + rank) + 30 * index
                    if store
                    else 0
                )
            worker = workers[rank]
            planner = worker._store_handler if store else worker._load_handler
            count = blocks_per_chunk + 1
            sizes = tuple(count if idx == group_idx else 0 for idx in range(2))
            spec = GPULoadStoreSpec(
                list(range(count)), group_sizes=sizes, block_indices=(0, 0)
            )
            pointers = resolve_device_pointers(spec, cache)
            src, dst, lengths = [np.zeros(2 * count, dtype=np.uint64) for _ in range(3)]
            count, _ = planner._fill_ops(
                pointers,
                CPULoadStoreSpec(
                    cpu_spec.block_ids[2 * group_idx : 2 * group_idx + 2].tolist(),
                    rank_chunk_ids=rank_chunk_ids[
                        :, 2 * group_idx : 2 * group_idx + 2
                    ].tolist(),
                ),
                src,
                dst,
                lengths,
            )
            for source, target, length in zip(
                src[:count], dst[:count], lengths[:count]
            ):
                ctypes.memmove(int(target), int(source), int(length))
            return count

        for rank in range(world_size):
            assert transfer(rank, 0, True) == (
                2 * (blocks_per_chunk + 1) if rank == 0 else 0
            )
            assert transfer(rank, 1, True) == 2 * (blocks_per_chunk + 1)
        for rank in range(world_size):
            for group_idx in range(2):
                assert transfer(rank, group_idx, False) == 2 * (blocks_per_chunk + 1)
                for index, tensor in enumerate(caches[rank].tensors):
                    expected = (11 if group_idx == 0 else 20 + rank) + 30 * index
                    size = 16 if group_idx == 0 else split_page_size
                    assert torch.all(
                        tensor.tensor[: blocks_per_chunk + 1, :size] == expected
                    )
                    assert (
                        torch.count_nonzero(
                            tensor.tensor[: blocks_per_chunk + 1, size:]
                        )
                        == 0
                    )
    finally:
        for worker in workers:
            worker.shutdown()
        for region in regions:
            region.cleanup()


@pytest.mark.parametrize(
    ("slot_size", "slice_size", "world_size", "expected_slots", "expected_ranks"),
    [
        (16, 1, 4, 1, (0, 0, 0, 0)),
        (387, 370, 4, 4, (0, 1, 2, 3)),
        (10, 3, 4, 2, (0, 0, 0, 1)),
    ],
)
def test_packed_group_slot_layout(
    slot_size, slice_size, world_size, expected_slots, expected_ranks
):
    groups = (
        OffloadingGroupConfig(
            1, ("replicated",), 0, kv_bytes_per_block=slot_size, replicated_layout=True
        ),
        OffloadingGroupConfig(1, ("split",), 1, kv_bytes_per_block=slice_size),
    )
    layouts = get_group_slot_layouts(groups, world_size, slot_size, 1)
    assert layouts[0] == GroupSlotLayout(1, (0,) * world_size, (0,) * world_size)
    assert layouts[1].num_slots == expected_slots
    assert layouts[1].rank_slot_ids == expected_ranks
    # Ranks that share a slot take consecutive slices of it.
    slices_per_slot = max(1, slot_size // slice_size)
    assert layouts[1].rank_offsets == tuple(
        rank % slices_per_slot * slice_size for rank in range(world_size)
    )
