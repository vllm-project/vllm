# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side unit tests for SimpleCPUOffloadConnector.

Covers the GPU->CPU store cross-stream synchronization: the store copy must be
ordered after the compute stream that writes the KV blocks, otherwise it can
read partially written / stale blocks and silently corrupt the CPU cache.
"""

from __future__ import annotations

import mmap
import time
from unittest.mock import MagicMock

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_cuda_alike():
    pytest.skip("Requires CUDA or ROCm", allow_module_level=True)

from tests.v1.attention.utils import dense_kv_cache_tensor, dense_kv_cache_views
from tests.v1.core.utils import (
    get_kv_cache_configs,
    new_kv_cache_layer,
    new_mamba_layer,
    new_sliding_window_layer,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    make_kv_cache_group_from_specs,
)
from vllm.config import CacheConfig, KVTransferConfig, ModelConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    SimpleCPUOffloadConnector,
)
from vllm.distributed.kv_transfer.kv_transfer_state import (
    ensure_kv_transfer_initialized,
    ensure_kv_transfer_shutdown,
    get_kv_transfer_group,
)
from vllm.v1.core.kv_cache_planning import (
    can_share_block_table,
    get_kv_cache_config_from_groups,
    get_pipeline_stages,
)
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayerConfig,
    KVCacheLayout,
    KVCacheSpec,
    KVCacheTensor,
    MLAAttentionSpec,
)
from vllm.v1.simple_kv_offload.copy_backend import DmaCopyBackend
from vllm.v1.simple_kv_offload.cuda_mem_ops import (
    CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
    CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
    build_params,
)
from vllm.v1.simple_kv_offload.disk_backend import DiskBackend
from vllm.v1.simple_kv_offload.metadata import (
    SimpleCPUOffloadMetadata,
    SimpleCPUOffloadWorkerMetadata,
)
from vllm.v1.simple_kv_offload.sizing import slab_bytes
from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector
from vllm.v1.worker.utils import allocate_kv_cache

NUM_BLOCKS = 64
BLOCK_BYTES = 4096
ITERS = 30
# Keep the compute stream busy so the KV write lands late; this makes the
# store-vs-compute race deterministic instead of timing-dependent.
SLEEP_CYCLES = 50_000_000


def _make_empty_scheduler_output() -> SchedulerOutput:
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )


def _make_worker(
    kv_cache_config: KVCacheConfig | None, cpu_capacity_bytes: int
) -> SimpleCPUOffloadWorker:
    return SimpleCPUOffloadWorker(None, kv_cache_config, cpu_capacity_bytes)


def _make_config(
    num_blocks: int, tensors: list[KVCacheTensor], block_bytes: int = BLOCK_BYTES
) -> KVCacheConfig:
    """One full attention group of the tensors' layers, `block_bytes` each."""
    spec = AttentionSpec(
        block_size=1, num_kv_heads=1, head_size=block_bytes // 4, dtype=torch.float16
    )
    names = [name for tensor in tensors for name in tensor.layers]
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=[make_kv_cache_group(names, spec)],
    )


def _make_backend() -> tuple[DmaCopyBackend, torch.Tensor, torch.Tensor]:
    gpu = {"k": torch.zeros((NUM_BLOCKS, BLOCK_BYTES), dtype=torch.int8, device="cuda")}
    cpu = {
        "k": torch.zeros(
            (NUM_BLOCKS, BLOCK_BYTES), dtype=torch.int8, device="cpu", pin_memory=True
        )
    }
    low_pri, _ = torch.cuda.Stream.priority_range()
    backend = DmaCopyBackend()
    backend.init(
        gpu,
        cpu,
        [0],
        gpu["k"].device,
        torch.cuda.Stream(priority=low_pri),
        torch.cuda.Stream(priority=low_pri),
    )
    return backend, gpu["k"], cpu["k"]


@pytest.fixture
def active_cpu_offload_connector(dist_init):
    config = VllmConfig(
        kv_transfer_config=KVTransferConfig(
            kv_connector="SimpleCPUOffloadConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "cpu_bytes_to_use": NUM_BLOCKS * BLOCK_BYTES,
                "num_cpu_blocks": NUM_BLOCKS,
            },
        ),
    )
    gpu = torch.zeros((NUM_BLOCKS, BLOCK_BYTES), dtype=torch.int8, device="cuda")
    cache_config = _make_config(
        NUM_BLOCKS,
        [
            KVCacheTensor(
                size=gpu.nbytes,
                layers=["k"],
                layer_stride=gpu.nbytes,
                block_stride=BLOCK_BYTES,
            )
        ],
    )
    ensure_kv_transfer_initialized(config, cache_config)
    connector = get_kv_transfer_group()
    assert isinstance(connector, SimpleCPUOffloadConnector)
    worker = connector.worker_handler
    assert worker is not None
    try:
        active = ActiveKVConnector(config, {"k": gpu})
        assert worker.cpu_kv_caches is not None
        yield active, connector, gpu, worker.cpu_kv_caches["k"]
    finally:
        ensure_kv_transfer_shutdown()


def _wait_for_store(connector):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        connector.get_finished(set())
        completion = connector.build_connector_worker_meta()
        if completion is not None:
            return completion
    raise AssertionError("CPU store never completed")


def test_no_forward_step_completes_cpu_store(active_cpu_offload_connector):
    """A finished request's final store must drain without another model step."""
    active, connector, gpu, cpu = active_cpu_offload_connector
    output = _make_empty_scheduler_output()
    output.kv_connector_metadata = SimpleCPUOffloadMetadata(
        store_event=0, store_gpu_blocks=[0], store_cpu_blocks=[0], store_group_ids=[0]
    )
    gpu.fill_(91)
    result = active.no_forward(output)
    completion = (
        result.kv_connector_output.kv_connector_worker_meta
        if result.kv_connector_output is not None
        else None
    )
    if completion is None:
        completion = _wait_for_store(connector)
    assert isinstance(completion, SimpleCPUOffloadWorkerMetadata)
    assert completion.completed_store_events == {0: 1}
    assert torch.equal(cpu[0], gpu[0].cpu())


def test_deferred_store_waits_for_draft_forward(active_cpu_offload_connector):
    """Target completion must not submit the store before draft finalization."""
    active, connector, gpu, cpu = active_cpu_offload_connector
    cpu.zero_()
    output = _make_empty_scheduler_output()
    output.kv_connector_metadata = SimpleCPUOffloadMetadata(
        store_event=0, store_gpu_blocks=[0], store_cpu_blocks=[0], store_group_ids=[0]
    )
    active.pre_forward(output)
    gpu.fill_(17)
    active.finish_forward()
    active.post_forward(set(), defer_finalize=True)
    # No store has been submitted while the draft may still write the KV cache.
    torch.accelerator.synchronize()
    assert torch.count_nonzero(cpu) == 0
    assert connector.build_connector_worker_meta() is None
    gpu.fill_(91)
    active.finalize_step()
    completion = _wait_for_store(connector)
    assert completion.completed_store_events == {0: 1}
    assert torch.equal(cpu[0], gpu[0].cpu())


def _launch_and_wait(
    backend: DmaCopyBackend,
    block_ids: list[int],
    *,
    is_store: bool,
    event_idx: int = 0,
    wait_event: torch.Event | None = None,
    group_ids: list[int] | None = None,
) -> None:
    events: list[tuple[int, torch.Event]] = []
    backend.launch_copy(
        block_ids,
        block_ids,
        group_ids or [0] * len(block_ids),
        is_store=is_store,
        event_idx=event_idx,
        events_list=events,
        wait_event=wait_event,
    )
    deadline = time.time() + 10.0
    while not events and time.time() < deadline:
        time.sleep(0.0005)
    assert events, "background copy was never enqueued"
    events[0][1].synchronize()


def _drive_store(
    backend: DmaCopyBackend,
    gpu: torch.Tensor,
    cpu: torch.Tensor,
    *,
    with_barrier: bool,
) -> int:
    """Run ITERS store cycles; return how many landed corrupted in the CPU pool.

    Each cycle writes a unique value on a compute stream (after a deliberate
    delay) and then issues the GPU->CPU store. The store is issued *after* the
    write in host program order, mirroring the connector's deferred-store
    assumption. Only the compute-done event creates a real device-side
    happens-before edge.
    """
    block_ids = list(range(gpu.shape[0]))
    compute_stream = torch.cuda.Stream()
    corrupt = 0
    for it in range(ITERS):
        val = (it % 126) + 1  # 1..126; distinct from the zero-initialized pool
        with torch.cuda.stream(compute_stream):
            torch.cuda._sleep(SLEEP_CYCLES)
            gpu.fill_(val)

        wait_event = None
        if with_barrier:
            wait_event = torch.Event()
            wait_event.record(compute_stream)

        _launch_and_wait(
            backend, block_ids, is_store=True, event_idx=it, wait_event=wait_event
        )

        if int((cpu[:, 0].to(torch.int32) != val).sum().item()):
            corrupt += 1

    # Drain the compute stream before returning: in the no-barrier control
    # phase the store never waits on compute, so the host loop runs far ahead
    # and leaves a backlog of sleep+fill kernels in flight. Without this, the
    # leftover control-phase fills race the barrier phase's fill->copy window
    # on the shared gpu tensor and flakily corrupt one iteration.
    compute_stream.synchronize()
    return corrupt


def test_store_orders_after_compute_write():
    """The store must wait for the compute event; without it, it races.

    Asserts both directions so the test is self-validating: the no-barrier
    control must actually corrupt (proving the race window is exercised), and
    the fixed path with the compute-done event must be clean.
    """
    backend, gpu, cpu = _make_backend()
    try:
        control = _drive_store(backend, gpu, cpu, with_barrier=False)
        fixed = _drive_store(backend, gpu, cpu, with_barrier=True)
    finally:
        backend.shutdown()

    assert control > 0, (
        "no-barrier store did not race the compute write; the test no longer "
        "exercises the hazard it is meant to guard"
    )
    assert fixed == 0, f"store raced compute even with the barrier: {fixed} corrupt"


class _RecordingBackend:
    """Captures launch_copy calls without touching the GPU."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def launch_copy(
        self,
        src_blocks,
        dst_blocks,
        group_ids,
        is_store,
        event_idx,
        events_list,
        wait_event=None,
    ) -> None:
        self.calls.append({"is_store": is_store, "wait_event": wait_event})


def test_load_completion_reported_after_metadata_cleared():
    """Loads that finish between steps, after the metadata is cleared, are still
    reported, e.g. to a transfer poll."""
    worker = _make_worker(kv_cache_config=None, cpu_capacity_bytes=0)
    worker.bind_connector_metadata(
        SimpleCPUOffloadMetadata(load_event=0, load_event_to_reqs={0: ["req"]})
    )
    worker.clear_connector_metadata()
    done = MagicMock()
    done.query.return_value = True
    worker._load_events.append((0, done))

    assert worker.get_finished(set()) == (None, {"req"})
    assert worker.get_finished(set()) == (None, None)


def test_transfer_hooks_pass_wait_event_for_store_only():
    """wait_for_save gates stores on a compute-done event; start_load_kv does not."""
    worker = _make_worker(
        kv_cache_config=None,
        cpu_capacity_bytes=0,
    )
    recording = _RecordingBackend()
    worker._backend = recording
    worker._connector_metadata = SimpleCPUOffloadMetadata(
        load_event=0,
        load_gpu_blocks=[0],
        load_cpu_blocks=[0],
        load_group_ids=[0],
        store_event=1,
        store_gpu_blocks=[1],
        store_cpu_blocks=[1],
        store_group_ids=[0],
    )

    worker.start_load_kv()
    worker.wait_for_save()

    store_calls = [c for c in recording.calls if c["is_store"]]
    load_calls = [c for c in recording.calls if not c["is_store"]]
    assert len(store_calls) == 1
    assert len(load_calls) == 1
    assert isinstance(store_calls[0]["wait_event"], torch.Event)
    assert load_calls[0]["wait_event"] is None


def test_build_params_src_access_order():
    """build_params defaults to ANY and honors an explicit STREAM override."""
    gpu = {"k": torch.zeros((4, 64), dtype=torch.int8, device="cuda")}
    cpu = {"k": torch.zeros((4, 64), dtype=torch.int8, device="cpu")}
    stream = torch.cuda.Stream()

    default = build_params(gpu, cpu, [0], stream)
    assert default.attrs.srcAccessOrder == CU_MEMCPY_SRC_ACCESS_ORDER_ANY

    ordered = build_params(
        gpu, cpu, [0], stream, src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
    )
    assert ordered.attrs.srcAccessOrder == CU_MEMCPY_SRC_ACCESS_ORDER_STREAM


@pytest.mark.parametrize("layout", list(KVCacheLayout))
def test_register_shared_kv_cache_storage(monkeypatch, layout: KVCacheLayout):
    num_blocks = 4
    num_layers = 2
    spec = AttentionSpec(
        block_size=2,
        num_kv_heads=2,
        head_size=2,
        dtype=torch.float16,
    )
    raw = torch.zeros(
        num_blocks * num_layers * spec.page_size_bytes,
        dtype=torch.int8,
        device="cuda",
    )
    caches = dense_kv_cache_views(raw, spec, num_blocks, num_layers, layout)
    layer_names = [f"layer.{i}" for i in range(num_layers)]
    cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            dense_kv_cache_tensor(
                raw, spec, num_blocks, num_layers, layout, layer_names
            )
        ],
        kv_cache_groups=[make_kv_cache_group(layer_names, spec)],
    )
    worker = _make_worker(
        kv_cache_config=cache_config,
        cpu_capacity_bytes=raw.nbytes,
    )
    worker._backend = MagicMock()
    monkeypatch.setattr("vllm.v1.simple_kv_offload.worker.PIN_MEMORY", False)

    worker.register_kv_caches(
        {f"layer.{layer_idx}": cache for layer_idx, cache in enumerate(caches)}
    )

    assert worker.gpu_kv_caches is not None
    if layout.is_layer_compact and not layout.is_block_compact:
        expected_regions = num_layers * spec.num_heads
        expected_block_bytes = spec.page_size_bytes // spec.num_heads
    elif layout.is_layer_compact:
        expected_regions = num_layers
        expected_block_bytes = spec.page_size_bytes
    else:
        expected_regions = 1
        expected_block_bytes = spec.page_size_bytes * num_layers
    assert len(worker.gpu_kv_caches) == expected_regions
    assert {cache.shape for cache in worker.gpu_kv_caches.values()} == {
        (num_blocks, expected_block_bytes)
    }


@pytest.mark.parametrize("num_layers", [1, 2])
def test_explicit_cpu_blocks_bound_live_worker_allocation(monkeypatch, num_layers):
    """Different live KV strides must honor the same explicit CPU pool size."""
    num_blocks = 4
    names = [f"layer.{i}" for i in range(num_layers)]
    raw = torch.zeros(
        num_layers * num_blocks * BLOCK_BYTES, dtype=torch.int8, device="cuda"
    )
    config = _make_config(
        num_blocks,
        [
            KVCacheTensor(
                size=raw.nbytes,
                layers=names,
                layer_stride=num_blocks * BLOCK_BYTES,
                block_stride=BLOCK_BYTES,
            )
        ],
    )
    caches = dict(zip(names, raw.view(num_layers, num_blocks, BLOCK_BYTES)))
    worker = SimpleCPUOffloadWorker(None, config, 8 * BLOCK_BYTES, num_cpu_blocks=4)
    monkeypatch.setattr("vllm.v1.simple_kv_offload.worker.PIN_MEMORY", False)
    try:
        worker.register_kv_caches(caches)
        assert worker.num_cpu_blocks == 4
        assert worker.cpu_kv_caches is not None
        assert all(t.shape[0] == 4 for t in worker.cpu_kv_caches.values())
        assert sum(t.nbytes for t in worker.cpu_kv_caches.values()) <= 8 * BLOCK_BYTES
        allocated_bytes = (
            next(iter(worker.cpu_kv_caches.values())).untyped_storage().nbytes()
        )
        cache_bytes = num_layers * 4 * BLOCK_BYTES
        assert cache_bytes <= allocated_bytes < cache_bytes + mmap.PAGESIZE
    finally:
        if worker._backend is not None:
            worker._backend.shutdown()


@pytest.mark.parametrize(
    "capacity_bytes, count, local_capacity",
    [(8 * BLOCK_BYTES, 5, 4), (BLOCK_BYTES, 1, 0)],
)
def test_explicit_cpu_blocks_reject_heavier_worker_before_allocation(
    capacity_bytes, count, local_capacity
):
    """A count that fits the scheduler's stage must fail on a smaller worker."""
    names = ["layer.0", "layer.1"]
    raw = torch.zeros(2 * 4 * BLOCK_BYTES, dtype=torch.int8, device="cuda")
    config = _make_config(
        4,
        [
            KVCacheTensor(
                size=raw.nbytes,
                layers=names,
                layer_stride=4 * BLOCK_BYTES,
                block_stride=BLOCK_BYTES,
            )
        ],
    )
    worker = SimpleCPUOffloadWorker(None, config, capacity_bytes, num_cpu_blocks=count)
    caches = dict(zip(names, raw.view(2, 4, BLOCK_BYTES)))
    with pytest.raises(ValueError, match=f"local offload capacity {local_capacity}"):
        worker.register_kv_caches(caches)
    assert worker.cpu_kv_caches is None


def test_register_kv_cache_storage_with_trailing_padding(monkeypatch):
    num_blocks = 4
    block_bytes = 32
    cache_bytes = num_blocks * block_bytes
    raw = torch.zeros(4096, dtype=torch.int8, device="cuda")
    cache = raw[:cache_bytes].view(num_blocks, block_bytes)
    worker = _make_worker(
        kv_cache_config=_make_config(
            num_blocks,
            [
                KVCacheTensor(
                    size=cache_bytes,
                    layers=["layer.0"],
                    layer_stride=cache_bytes,
                    block_stride=block_bytes,
                )
            ],
            block_bytes,
        ),
        cpu_capacity_bytes=cache_bytes,
    )
    worker._backend = MagicMock()
    monkeypatch.setattr("vllm.v1.simple_kv_offload.worker.PIN_MEMORY", False)

    worker.register_kv_caches({"layer.0": cache})

    assert worker.gpu_kv_caches is not None
    assert list(worker.gpu_kv_caches) == ["layer.0"]
    assert worker.gpu_kv_caches["layer.0"].shape == (num_blocks, block_bytes)


def test_register_separate_kv_head_groups(monkeypatch):
    # LHBNC hoists the K/V head groups outside the block dim, so each layer's
    # blocks are registered as one region per group (K, V).
    layout = KVCacheLayout.LHBNC
    num_blocks = 4
    num_layers = 2
    spec = AttentionSpec(
        block_size=2,
        num_kv_heads=2,
        head_size=2,
        dtype=torch.float16,
        num_head_slots=2,
        state_content_bytes=2 * 2 * 2,
    )
    raw = torch.zeros(
        num_blocks * num_layers * spec.page_size_bytes,
        dtype=torch.int8,
        device="cuda",
    )
    caches = dense_kv_cache_views(raw, spec, num_blocks, num_layers, layout)
    layer_names = [f"layer.{i}" for i in range(num_layers)]
    worker = _make_worker(
        kv_cache_config=KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[
                dense_kv_cache_tensor(
                    raw, spec, num_blocks, num_layers, layout, layer_names
                )
            ],
            kv_cache_groups=[make_kv_cache_group(layer_names, spec)],
        ),
        cpu_capacity_bytes=raw.nbytes,
    )
    worker._backend = MagicMock()
    monkeypatch.setattr("vllm.v1.simple_kv_offload.worker.PIN_MEMORY", False)

    worker.register_kv_caches(
        {f"layer.{layer_idx}": cache for layer_idx, cache in enumerate(caches)}
    )

    assert worker.gpu_kv_caches is not None
    assert len(worker.gpu_kv_caches) == num_layers * spec.num_heads
    per_group_block_bytes = (
        spec.num_kv_heads * spec.block_size * spec.head_size * spec.dtype.itemsize
    )
    assert {cache.shape for cache in worker.gpu_kv_caches.values()} == {
        (num_blocks, per_group_block_bytes)
    }


@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.BLHNC])
@pytest.mark.parametrize(
    "other_layer",
    [new_sliding_window_layer(sliding_window=32), new_mamba_layer()],
    ids=["sliding_window", "mamba"],
)
def test_cpu_blocks_follow_the_planned_pipeline_stages(
    monkeypatch, layout, other_layer
):
    """Each stage's worker registers slabs of the bytes the planner reports
    for its stage, overlaid cache groups included, every worker sizes the pool
    by the stage with the largest blocks, and the CPU copy of each region has
    the GPU region's blocks per slab and stride."""
    # Two sliding-window or Mamba layers per full attention layer, all with the
    # same block bytes, split 2 / 4 across the stages.
    vllm_config, layer_configs = _hybrid_layers(layout, other_layer)
    layer_configs = [
        dict(list(layer_configs.items())[:2]),
        dict(list(layer_configs.items())[2:]),
    ]
    vllm_config.parallel_config.pipeline_parallel_size = 2
    kv_cache_configs = get_kv_cache_configs(vllm_config, layer_configs, [2**22] * 2)
    stages = get_pipeline_stages(vllm_config, kv_cache_configs)
    largest = max(stage.bytes_per_block for stage in stages)

    monkeypatch.setattr("vllm.v1.simple_kv_offload.worker.PIN_MEMORY", False)
    for kv_cache_config, stage in zip(kv_cache_configs, stages):
        kv_cache_config.pipeline_stages = stages
        kv_caches = allocate_kv_cache(kv_cache_config, torch.device("cuda"), layout)
        worker = _make_worker(kv_cache_config, 4 * largest)
        try:
            worker.register_kv_caches(kv_caches)
            assert worker.gpu_kv_caches is not None
            assert worker.cpu_kv_caches is not None
            group_slab_bytes: dict[int, int] = {}
            for cache, group_id in zip(
                worker.gpu_kv_caches.values(), worker.gpu_kv_cache_group_ids
            ):
                group = kv_cache_config.kv_cache_groups[group_id]
                assert len(cache) == kv_cache_config.num_blocks * group.blocks_per_slab
                group_slab_bytes[group_id] = (
                    group_slab_bytes.get(group_id, 0)
                    + cache[0].nbytes * group.blocks_per_slab
                )
            assert max(group_slab_bytes.values()) == stage.bytes_per_block
            assert worker.num_cpu_blocks == 4
            for gpu, cpu in zip(
                worker.gpu_kv_caches.values(), worker.cpu_kv_caches.values()
            ):
                assert cpu.stride() == gpu.stride()
                assert len(cpu) == len(gpu) // kv_cache_config.num_blocks * 4
        finally:
            if worker._backend is not None:
                worker._backend.shutdown()


def _hybrid_layers(
    layout: KVCacheLayout, other_layer: KVCacheLayerConfig
) -> tuple[VllmConfig, dict[str, KVCacheLayerConfig]]:
    """Two layers of `other_layer` per full attention layer, six in all."""
    full = new_kv_cache_layer()
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=512))
    vllm_config.cache_config.kv_cache_layout = layout.name
    return vllm_config, {
        f"layer{i}": full if i % 3 == 2 else other_layer for i in range(6)
    }


@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.BLHNC])
def test_blocks_copy_through_their_own_groups_regions(monkeypatch, layout):
    """A block id names a block of its group, whose blocks per slab can differ
    from the other groups': it is stored and loaded through that group's
    regions only, at that group's stride."""
    vllm_config, layer_configs = _hybrid_layers(
        layout, new_sliding_window_layer(sliding_window=32)
    )
    (kv_cache_config,) = get_kv_cache_configs(vllm_config, [layer_configs], [2**22])
    kv_caches = allocate_kv_cache(kv_cache_config, torch.device("cuda"), layout)
    raw = torch.empty(0, dtype=torch.int8, device="cuda").set_(
        next(iter(kv_caches.values())).untyped_storage()
    )
    raw.copy_(torch.arange(raw.numel(), device="cuda") % 127 + 1)
    expected = raw.clone()
    monkeypatch.setattr("vllm.v1.simple_kv_offload.worker.PIN_MEMORY", False)
    worker = _make_worker(kv_cache_config, 32 * slab_bytes(kv_cache_config))
    try:
        worker.register_kv_caches(kv_caches)
        assert worker.gpu_kv_caches is not None
        # The last block of slab 2g + 1 for each group g.
        groups = kv_cache_config.kv_cache_groups
        group_ids = list(range(len(groups)))
        block_ids = [(2 * g + 2) * groups[g].blocks_per_slab - 1 for g in group_ids]
        _launch_and_wait(worker._backend, block_ids, is_store=True, group_ids=group_ids)
        raw.zero_()
        _launch_and_wait(
            worker._backend, block_ids, is_store=False, group_ids=group_ids
        )

        copied = 0
        for cache, group_id in zip(
            worker.gpu_kv_caches.values(), worker.gpu_kv_cache_group_ids
        ):
            block_id = block_ids[group_id]
            want = expected.as_strided(
                cache.shape, cache.stride(), cache.storage_offset()
            )
            assert torch.equal(cache[block_id], want[block_id])
            copied += cache[block_id].numel()
        # Nothing else is written, through other groups' regions or strides.
        assert torch.count_nonzero(raw) == copied
    finally:
        if worker._backend is not None:
            worker._backend.shutdown()


def _dsa_specs(num_layers: int, block_size: int) -> dict[str, KVCacheSpec]:
    """A DSA model's per-layer specs (DeepSeek-V3.2, GLM-5.2).

    Each decoder layer contributes an MLA latent cache and the indexer's key
    cache, whose pages differ in size (`MLAAttentionSpec` off `head_size`:
    512 + 64 for the latent, 128 fp8 keys + one fp32 scale per 128 elements for
    the indexer). Both are `MLAAttentionSpec` with the same block size, so the
    hybrid allocator puts them in one cache group.
    See `DeepseekV32IndexerCache.get_kv_cache_config` and
    `MLAAttention.get_kv_cache_config`.
    """
    specs: dict[str, KVCacheSpec] = {}
    for i in range(num_layers):
        specs[f"model.layers.{i}.self_attn.attn"] = MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=512 + 64,
            dtype=torch.uint8,
            cache_dtype_str="fp8",
        )
        specs[f"model.layers.{i}.self_attn.indexer.k_cache"] = MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=128 + 128 // 128 * 4,
            dtype=torch.uint8,
        )
    return specs


def test_register_mixed_page_sizes_in_one_cache_group(monkeypatch):
    """Sparse-MLA models mix page sizes inside one cache group.

    The MLA latent and indexer key caches of a layer have different page sizes,
    so the allocation has no single per-layer block size to reinterpret it with:
    `num_layers * (mla_page + indexer_page)` is not a multiple of either page.
    Registration must derive each region from the placement metadata instead.
    """
    num_layers = 4
    block_size = 64
    specs = _dsa_specs(num_layers, block_size)
    # Differing head sizes make the specs non-identical but same-type, which is
    # what lands both caches of a layer in one group.
    assert len(set(specs.values())) > 1
    assert can_share_block_table(
        {name: FullAttentionManager.layer_config(s) for name, s in specs.items()}
    )
    group = make_kv_cache_group_from_specs(specs)

    # DEEPSEEK_V32_INDEXER declares no supported layouts, so resolution lands on
    # the default preference: layer-outermost, one region per layer.
    layout = KVCacheLayout.LBNHC
    vllm_config = MagicMock()
    vllm_config.cache_config = CacheConfig()
    vllm_config.cache_config.kv_cache_layout = layout.name
    vllm_config.cache_config.num_gpu_blocks_override = None
    vllm_config.attention_config.hisparse_config = None
    vllm_config.kv_transfer_config = None

    pages = [spec.page_size_bytes for spec in specs.values()]
    num_blocks = 4
    kv_cache_config = get_kv_cache_config_from_groups(vllm_config, [group], num_blocks)
    assert kv_cache_config.num_blocks == num_blocks
    assert len(set(pages)) > 1, "the mixed page sizes are what this test covers"

    kv_caches = allocate_kv_cache(kv_cache_config, torch.device("cuda"), layout)
    worker = _make_worker(
        kv_cache_config=kv_cache_config,
        cpu_capacity_bytes=sum(pages) * num_blocks,
    )
    worker._backend = MagicMock()
    monkeypatch.setattr("vllm.v1.simple_kv_offload.worker.PIN_MEMORY", False)

    worker.register_kv_caches(kv_caches)

    assert worker.gpu_kv_caches is not None
    # One region per layer, each with that layer's own page as its block stride.
    assert sorted(worker.gpu_kv_caches) == sorted(specs)
    assert {name: cache.shape[1] for name, cache in worker.gpu_kv_caches.items()} == {
        name: spec.page_size_bytes for name, spec in specs.items()
    }
    assert all(cache.shape[0] == num_blocks for cache in worker.gpu_kv_caches.values())

    # Every registered region must alias the bytes the model writes through, or
    # offloaded blocks would be copied from the wrong place.
    for name, cache in kv_caches.items():
        region = worker.gpu_kv_caches[name]
        assert region.data_ptr() == cache.data_ptr()
        assert region.stride(0) == specs[name].page_size_bytes


@pytest.mark.parametrize("rank_blocks", [1, 5])
def test_register_mixed_page_sizes_odd_block_counts(monkeypatch, rank_blocks):
    """Registration holds at block counts that are not powers of two.

    `num_blocks` comes out of `available_memory // bytes_per_block`, so
    any integer is reachable. Registration derives regions from the config's
    own block count and strides, and the CPU pool rounds down from the same
    per-block byte total; none of it assumes anything about how the count
    was reached.
    """
    num_layers = 4
    block_size = 64
    specs = _dsa_specs(num_layers, block_size)
    group = make_kv_cache_group_from_specs(specs)
    layout = KVCacheLayout.LBNHC
    vllm_config = MagicMock()
    vllm_config.cache_config = CacheConfig()
    vllm_config.cache_config.kv_cache_layout = layout.name
    vllm_config.cache_config.num_gpu_blocks_override = None
    vllm_config.attention_config.hisparse_config = None
    vllm_config.kv_transfer_config = None

    pages = [spec.page_size_bytes for spec in specs.values()]
    kv_cache_config = get_kv_cache_config_from_groups(vllm_config, [group], rank_blocks)
    assert kv_cache_config.num_blocks == rank_blocks

    kv_caches = allocate_kv_cache(kv_cache_config, torch.device("cuda"), layout)
    worker = _make_worker(
        kv_cache_config=kv_cache_config,
        cpu_capacity_bytes=sum(pages) * rank_blocks,
    )
    worker._backend = MagicMock()
    monkeypatch.setattr("vllm.v1.simple_kv_offload.worker.PIN_MEMORY", False)

    worker.register_kv_caches(kv_caches)

    assert worker.gpu_kv_caches is not None
    assert {n: c.shape for n, c in worker.gpu_kv_caches.items()} == {
        name: (rank_blocks, spec.page_size_bytes) for name, spec in specs.items()
    }
    assert worker.num_cpu_blocks == rank_blocks


def test_mixed_page_byte_placement_is_dcp_invariant():
    """DCP scales a block's token span, not its byte placement.

    `get_kv_cache_config_from_groups` never reads
    `decode_context_parallel_size`, so every placement field registration
    derives regions from is identical at dcp=1 and dcp=2. What DCP scales is
    the block's token span, reported by `resolve_kv_cache_block_sizes`;
    checking that it doubles proves DCP was actually in effect, or the
    identity above would be trivially true.
    """
    specs = _dsa_specs(4, block_size=128)

    placements = []
    for dcp_size in (1, 2):
        group = make_kv_cache_group_from_specs(specs)
        vllm_config = MagicMock()
        vllm_config.cache_config = CacheConfig()
        vllm_config.cache_config.block_size = 128
        vllm_config.cache_config.kv_cache_layout = KVCacheLayout.LBNHC.name
        vllm_config.cache_config.num_gpu_blocks_override = None
        vllm_config.parallel_config.decode_context_parallel_size = dcp_size
        vllm_config.attention_config.hisparse_config = None
        vllm_config.kv_transfer_config = None

        config = get_kv_cache_config_from_groups(vllm_config, [group], num_blocks=4)
        scheduler_block_size, _ = resolve_kv_cache_block_sizes(config, vllm_config)
        assert scheduler_block_size == 128 * dcp_size
        placements.append(
            [
                (t.size, tuple(t.layers), t.layer_stride, t.block_stride, t.offset)
                for t in config.kv_cache_tensors
            ]
        )

    assert placements[0] == placements[1]


@pytest.mark.parametrize(
    ("block_bytes", "use_page_cache", "expect_ok"),
    [
        (4096, True, True),  # aligned control
        (3 * 512, True, True),  # 512-aligned only: fine for buffered I/O
        (3 * 512, False, False),  # O_DIRECT keeps enforcing 4096 alignment
    ],
)
def test_disk_backend_alignment_only_required_for_direct_io(
    tmp_path, monkeypatch, block_bytes: int, use_page_cache: bool, expect_ok: bool
):
    """The 4096 stride assert belongs to O_DIRECT; page-cache I/O must not hit it.

    Hybrid models (e.g. 101 per-rank cache tensors) sum to a block stride that
    is 512- but not 4096-aligned, which previously made disk offload unbootable
    even with use_page_cache=True.
    """
    # Host pinning is a separate lifecycle concern with its own tests; the
    # alignment gate must not depend on registration state, so stub both ends.
    monkeypatch.setattr(
        "vllm.v1.simple_kv_offload.disk_backend.pin_tensor", lambda t: None
    )
    monkeypatch.setattr(
        "vllm.v1.simple_kv_offload.disk_backend.unpin_tensor",
        lambda t: None,
        raising=False,  # harmless on branches without teardown-side unpins
    )
    num_blocks = 4
    gpu = {"k": torch.zeros((num_blocks, block_bytes), dtype=torch.int8, device="cuda")}
    backend = DiskBackend()
    disk_path = tmp_path / "kv-offload.bin"

    def _init() -> None:
        backend.init(
            gpu,
            [0],
            gpu["k"].device,
            torch.cuda.Stream(),
            torch.cuda.Stream(),
            str(disk_path),
            num_blocks,
            block_bytes,
            [1],
            use_page_cache=use_page_cache,
        )

    if not expect_ok:
        with pytest.raises(AssertionError, match="not aligned"):
            _init()
        return

    _init()
    try:
        assert disk_path.stat().st_size == num_blocks * block_bytes
    finally:
        backend.shutdown()


@pytest.mark.parametrize("hugepages", [False, True])
def test_cpu_caches_round_trip_on_pinned_host_buffer(hugepages, hugepage_with_free):
    """Store then load returns the same bytes on ordinary or HugeTLB pages."""
    num_layers, num_blocks = 2, 4
    names = [f"layer.{i}" for i in range(num_layers)]
    raw = (torch.arange(num_layers * num_blocks * BLOCK_BYTES, device="cuda") % 127).to(
        torch.int8
    )
    config = _make_config(
        num_blocks,
        [
            KVCacheTensor(
                size=raw.nbytes,
                layers=names,
                layer_stride=num_blocks * BLOCK_BYTES,
                block_stride=BLOCK_BYTES,
            )
        ],
    )
    caches = dict(zip(names, raw.view(num_layers, num_blocks, BLOCK_BYTES)))
    page = hugepage_with_free(1) if hugepages else None
    worker = SimpleCPUOffloadWorker(None, config, raw.nbytes, cpu_hugepage_size=page)
    blocks = list(range(num_blocks))
    expected = raw.clone()
    try:
        worker.register_kv_caches(caches)
        # The worker's copy streams are not ordered after the default stream,
        # so let each write to `raw` land before the copy that follows it.
        torch.accelerator.synchronize()
        _launch_and_wait(worker._backend, blocks, is_store=True)
        raw.zero_()
        torch.accelerator.synchronize()
        _launch_and_wait(worker._backend, blocks, is_store=False)
        assert torch.equal(raw, expected)
    finally:
        if worker._backend is not None:
            worker._backend.shutdown()
