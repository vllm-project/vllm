# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
import mmap
import time
import uuid

import numpy as np
import pytest
import torch

from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CanonicalPageMapping,
    CopyRun,
    GPULoadStoreSpec,
)
from vllm.v1.kv_offload.config import OffloadingGroupConfig
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.group_layout import (
    GroupedCPUOffloadLayout,
    attention_group_is_replicated,
)
from vllm.v1.kv_offload.cpu.platforms.factory import get_device_runtime
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.worker import (
    CopyPlanner,
    SingleDirectionOffloadingHandler,
    TensorRows,
    _build_copy_plan,
    _canonical_block_sizes,
    _canonical_page_ids,
    pin_mmap_region,
)
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers


def _ref(mapping: CanonicalPageMapping, tensor_idx: int = 0) -> CanonicalKVCacheRef:
    return CanonicalKVCacheRef(
        tensor_idx=tensor_idx,
        page_size_bytes=mapping.local_page_size_bytes,
        mapping=mapping,
    )


def _nhd_mapping() -> CanonicalPageMapping:
    # 4-token NHD page at tp=4, rank 2: K and V runs of 4x128B fragments
    runs = (
        CopyRun(0, 256, 128, 4, 128, 512),
        CopyRun(512, 2304, 128, 4, 128, 512),
    )
    return CanonicalPageMapping(4096, 1024, runs, 1, 0, True)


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


def test_canonical_block_sizes_take_max_per_tensor():
    identity = CopyRun(0, 0, 512, 1, 512, 512)
    small = CanonicalPageMapping(2048, 512, (identity,), 1, 0, False)
    refs = [[_ref(_nhd_mapping(), 0), _ref(small, 0)], [_ref(small, 1)]]
    assert _canonical_block_sizes(refs, 2) == [4096, 2048]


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
    assert handler.transfer_async(0, device_ptrs, cpu_spec)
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
        cpu_tensors=[cpu_tensor],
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
            kv_bytes_per_chunk=row_stride,
            cpu_page_size=row_stride // world_size,
            registrar=get_device_runtime(),
        )
        regions.append(region)
        # The Triton load path dereferences CPU pointers on the GPU, which is
        # only legal on pinned memory; production pins via CPUOffloadingWorker
        pin_mmap_region(region)
        assert region.is_pinned
        return region.create_next_canonical_view(_CANONICAL_PAGE)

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


def test_per_group_rows_share_replicas_and_keep_shards():
    groups = (
        OffloadingGroupConfig(
            16, ("replicated",), 0, worker_payload_bytes=16, tp_replicated=True
        ),
        OffloadingGroupConfig(16, ("sharded",), 1, worker_payload_bytes=16),
    )
    layout = GroupedCPUOffloadLayout(groups, 4, 1, mmap.PAGESIZE)
    assert layout.row_bytes == mmap.PAGESIZE
    assert [layout.rank_offset(0, rank) for rank in range(4)] == [0] * 4
    assert [layout.rank_offset(1, rank) for rank in range(4)] == [
        0,
        16,
        32,
        48,
    ]
    assert [layout.is_writer(0, rank) for rank in range(4)] == [
        True,
        False,
        False,
        False,
    ]
    assert all(layout.is_writer(1, rank) for rank in range(4))


def test_per_group_copy_descriptors_roundtrip_on_cpu(tmp_path):
    groups = (
        OffloadingGroupConfig(
            2, ("replicated",), 0, worker_payload_bytes=16, tp_replicated=True
        ),
        OffloadingGroupConfig(2, ("sharded",), 1, worker_payload_bytes=16),
    )
    layout = GroupedCPUOffloadLayout(groups, 2, 1, mmap.PAGESIZE)
    region = SharedOffloadRegion(
        engine_id="group-test",
        num_chunks=4,
        rank=0,
        kv_bytes_per_chunk=layout.row_bytes,
        cpu_page_size=layout.row_bytes,
        mmap_path=str(tmp_path / "group.mmap"),
        populate=False,
    )
    workers = []
    tensors = []
    try:
        for rank in range(2):
            tensor = torch.zeros(4, 16, dtype=torch.int8)
            refs = [[CanonicalKVCacheRef(0, 16)], [CanonicalKVCacheRef(0, 16)]]
            caches = CanonicalKVCaches([CanonicalKVCacheTensor(tensor, 16)], refs)
            views = [
                region.create_group_view(layout.rank_offset(group, rank), 16)
                for group in range(2)
            ]
            tensors.append(tensor)
            workers.append((caches, views))

        def transfer(rank, group_idx, store):
            tensor = tensors[rank]
            if store:
                tensor.fill_(11 + rank if group_idx == 0 else 20 + rank)
            else:
                tensor.zero_()
            caches, views = workers[rank]
            planner = CopyPlanner(
                [TensorRows.of(views[0])],
                1,
                caches.group_data_refs,
                device_to_cpu=store,
                group_cpu_rows=[[TensorRows.of(view)] for view in views],
                store_group_mask=tuple(
                    layout.is_writer(group, rank) for group in range(2)
                ),
            )
            sizes = tuple(2 if idx == group_idx else 0 for idx in range(2))
            spec = GPULoadStoreSpec([0, 1], group_sizes=sizes, block_indices=(0, 0))
            pointers = resolve_device_pointers(spec, caches)
            src, dst, lengths = [np.zeros(4, dtype=np.uint64) for _ in range(3)]
            count, _ = planner._fill_ops(
                pointers,
                CPULoadStoreSpec([2 * group_idx, 2 * group_idx + 1]),
                src,
                dst,
                lengths,
            )
            for source, target, length in zip(
                src[:count], dst[:count], lengths[:count]
            ):
                ctypes.memmove(int(target), int(source), int(length))
            return count

        for rank in range(2):
            assert transfer(rank, 0, True) == (2 if rank == 0 else 0)
            assert transfer(rank, 1, True) == 2
        for rank in range(2):
            assert transfer(rank, 0, False) == 2
            assert torch.all(tensors[rank][:2] == 11)
            assert transfer(rank, 1, False) == 2
            assert torch.all(tensors[rank][:2] == 20 + rank)
    finally:
        region.cleanup()


def test_per_group_layout_is_opt_in():
    config = OffloadingGroupConfig(16, ("layer",), 0)
    assert config.worker_payload_bytes == 0
    assert not config.tp_replicated


def test_single_head_attention_is_replicated_when_metadata_is_missing():
    core = AttentionSpec(
        block_size=128, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )
    auxiliary = AttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=32,
        dtype=torch.uint8,
        max_tp_shards=1,
    )
    assert core.max_tp_shards is None
    assert attention_group_is_replicated([core, auxiliary], total_kv_heads=1)
    assert not attention_group_is_replicated([core, auxiliary], total_kv_heads=4)
    explicit_shard = AttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
        max_tp_shards=4,
    )
    assert not attention_group_is_replicated([explicit_shard], total_kv_heads=1)
    recurrent = MambaSpec(
        block_size=16,
        shapes=((32, 3),),
        dtypes=(torch.bfloat16,),
    )
    assert not attention_group_is_replicated([recurrent], total_kv_heads=1)
    assert not attention_group_is_replicated([], total_kv_heads=1)
