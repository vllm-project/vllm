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

from tests.v1.kv_connector.unit.utils import as_single_stage
from vllm.platforms import current_platform

if not current_platform.is_cuda_alike():
    pytest.skip("Requires CUDA or ROCm", allow_module_level=True)

from tests.utils import create_new_process_for_each_test
from tests.v1.attention.utils import dense_kv_cache_tensor
from tests.v1.core.utils import (
    new_kv_cache_layer,
    new_mamba_layer,
    new_sliding_window_layer,
    plan_kv_cache,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group_from_specs,
)
from vllm.config import CacheConfig, KVTransferConfig, ModelConfig, VllmConfig
from vllm.device_allocator.alloc_conf import (
    EXPANDABLE_SEGMENTS,
    conf_flag_enabled,
    current_alloc_conf,
    expandable_segments_enabled,
    set_alloc_conf,
    with_conf_flag,
)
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
)
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayout,
    KVCacheSpec,
    KVCacheViews,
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


# One BLOCK_BYTES page per block.
_PAGE_SPEC = AttentionSpec(
    block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16
)


def _allocate(
    names: list[str],
    num_blocks: int,
    spec: KVCacheSpec = _PAGE_SPEC,
    layout: KVCacheLayout = KVCacheLayout.LBNHC,
    padding: int = 0,
) -> tuple[KVCacheConfig, KVCacheViews]:
    """`names` in one cache group of `spec`, in one dense allocation laid out by
    `layout`; `padding` spare bytes follow the last layer."""
    size = len(names) * num_blocks * spec.page_size_bytes + padding
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            dense_kv_cache_tensor(size, spec, num_blocks, len(names), layout, names)
        ],
        kv_cache_groups=[make_kv_cache_group_from_specs(dict.fromkeys(names, spec))],
    )
    return config, allocate_kv_cache(config, torch.device("cuda"), layout)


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
    cache_config, kv_caches = _allocate(["k"], NUM_BLOCKS)
    gpu = kv_caches.memory.base_tensors[0].view(NUM_BLOCKS, BLOCK_BYTES)
    ensure_kv_transfer_initialized(config, cache_config)
    connector = get_kv_transfer_group()
    assert isinstance(connector, SimpleCPUOffloadConnector)
    worker = connector.worker_handler
    assert worker is not None
    try:
        active = ActiveKVConnector(config, cache_config, kv_caches, torch.cuda.Stream())
        assert worker.cpu_kv_caches is not None
        (cpu,) = worker.cpu_kv_caches.values()
        yield active, connector, gpu, cpu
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
        store_event=0, store_gpu_blocks=[0], store_cpu_blocks=[0]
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
        store_event=0, store_gpu_blocks=[0], store_cpu_blocks=[0]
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
) -> None:
    events: list[tuple[int, torch.Event]] = []
    backend.launch_copy(
        block_ids,
        block_ids,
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
        store_event=1,
        store_gpu_blocks=[1],
        store_cpu_blocks=[1],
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

    default = build_params(gpu, cpu, stream)
    assert default.attrs.srcAccessOrder == CU_MEMCPY_SRC_ACCESS_ORDER_ANY

    ordered = build_params(
        gpu, cpu, stream, src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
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
    kv_cache_config, kv_caches = _allocate(
        [f"layer.{i}" for i in range(num_layers)], num_blocks, spec, layout
    )
    worker = _make_worker(
        kv_cache_config=as_single_stage(kv_cache_config),
        cpu_capacity_bytes=kv_caches.memory.base_tensors[0].nbytes,
    )
    worker._backend = MagicMock()
    monkeypatch.setattr("vllm.v1.simple_kv_offload.worker.PIN_MEMORY", False)

    worker.register_kv_caches(kv_caches)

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
    config, caches = _allocate(names, num_blocks)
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
    config, caches = _allocate(["layer.0", "layer.1"], num_blocks=4)
    worker = SimpleCPUOffloadWorker(None, config, capacity_bytes, num_cpu_blocks=count)
    with pytest.raises(ValueError, match=f"local offload capacity {local_capacity}"):
        worker.register_kv_caches(caches)
    assert worker.cpu_kv_caches is None


def test_register_kv_cache_storage_with_trailing_padding(monkeypatch):
    num_blocks = 4
    config, kv_caches = _allocate(["layer.0"], num_blocks, padding=100)
    worker = _make_worker(
        kv_cache_config=as_single_stage(config),
        cpu_capacity_bytes=num_blocks * BLOCK_BYTES,
    )
    worker._backend = MagicMock()
    monkeypatch.setattr("vllm.v1.simple_kv_offload.worker.PIN_MEMORY", False)

    worker.register_kv_caches(kv_caches)

    assert worker.gpu_kv_caches is not None
    (region,) = worker.gpu_kv_caches.values()
    assert region.shape == (num_blocks, BLOCK_BYTES)
    assert region.data_ptr() == kv_caches["layer.0"].data_ptr()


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
    kv_cache_config, kv_caches = _allocate(
        [f"layer.{i}" for i in range(num_layers)], num_blocks, spec, layout
    )
    worker = _make_worker(
        kv_cache_config=as_single_stage(kv_cache_config),
        cpu_capacity_bytes=kv_caches.memory.base_tensors[0].nbytes,
    )
    worker._backend = MagicMock()
    monkeypatch.setattr("vllm.v1.simple_kv_offload.worker.PIN_MEMORY", False)

    worker.register_kv_caches(kv_caches)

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
    """Each stage's worker registers blocks of the bytes the planner reports
    for its stage, overlaid cache groups included, and every worker sizes the
    pool by the stage with the largest blocks."""
    full = new_kv_cache_layer()
    # Two sliding-window or Mamba layers per full attention layer, all with the
    # same page size, split 2 / 4. The groups overlay, so stage 0's two layers
    # share one page per block.
    layers = {f"layer{i}": full if i % 3 == 2 else other_layer for i in range(6)}
    names = list(layers)
    layer_configs = [
        {name: layers[name] for name in names[:2]},
        {name: layers[name] for name in names[2:]},
    ]
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=512))
    vllm_config.cache_config.kv_cache_layout = layout.name
    vllm_config.parallel_config.pipeline_parallel_size = 2
    kv_cache_config, worker_configs = plan_kv_cache(
        vllm_config, layer_configs, [2**22] * 2
    )
    stages = kv_cache_config.pipeline_stages
    page = full.spec.page_size_bytes
    assert [stage.bytes_per_block for stage in stages] == [page, 2 * page]

    monkeypatch.setattr("vllm.v1.simple_kv_offload.worker.PIN_MEMORY", False)
    for config, stage in zip(worker_configs, stages):
        kv_caches = allocate_kv_cache(config, torch.device("cuda"), layout)
        worker = _make_worker(config, 4 * 2 * page)
        try:
            worker.register_kv_caches(kv_caches)
            assert worker.gpu_kv_caches is not None
            registered = sum(
                cache.stride(0) * cache.element_size()
                for cache in worker.gpu_kv_caches.values()
            )
            assert registered == stage.bytes_per_block
            assert worker.num_cpu_blocks == 4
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
        kv_cache_config=as_single_stage(kv_cache_config),
        cpu_capacity_bytes=sum(pages) * num_blocks,
    )
    worker._backend = MagicMock()
    monkeypatch.setattr("vllm.v1.simple_kv_offload.worker.PIN_MEMORY", False)

    worker.register_kv_caches(kv_caches)

    assert worker.gpu_kv_caches is not None
    # One region per layer, each with that layer's own page as its block stride,
    # aliasing the bytes the model writes through, or offloaded blocks would be
    # copied from the wrong place.
    regions = {
        (cache.data_ptr(), cache.shape, cache.stride(0))
        for cache in worker.gpu_kv_caches.values()
    }
    assert len(regions) == len(worker.gpu_kv_caches) == len(specs)
    assert regions == {
        (
            cache.data_ptr(),
            (num_blocks, specs[name].page_size_bytes),
            specs[name].page_size_bytes,
        )
        for name, cache in kv_caches.items()
    }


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
        kv_cache_config=as_single_stage(kv_cache_config),
        cpu_capacity_bytes=sum(pages) * rank_blocks,
    )
    worker._backend = MagicMock()
    monkeypatch.setattr("vllm.v1.simple_kv_offload.worker.PIN_MEMORY", False)

    worker.register_kv_caches(kv_caches)

    assert worker.gpu_kv_caches is not None
    assert sorted(c.shape for c in worker.gpu_kv_caches.values()) == sorted(
        (rank_blocks, spec.page_size_bytes) for spec in specs.values()
    )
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
        vllm_config.parallel_config.max_dcp_size = dcp_size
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
            gpu["k"].device,
            torch.cuda.Stream(),
            torch.cuda.Stream(),
            str(disk_path),
            num_blocks,
            block_bytes,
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
    config, caches = _allocate([f"layer.{i}" for i in range(num_layers)], num_blocks)
    (raw,) = caches.memory.base_tensors
    raw.copy_(torch.arange(raw.numel(), device="cuda") % 127)
    page = hugepage_with_free(1) if hugepages else None
    worker = SimpleCPUOffloadWorker(
        None, as_single_stage(config), raw.nbytes, cpu_hugepage_size=page
    )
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


def _expandable_segment(tensor: torch.Tensor) -> dict | None:
    """The allocator's expandable segment that holds `tensor`, if any."""
    ptr = tensor.data_ptr()
    for seg in torch.cuda.memory_snapshot():
        if seg.get("is_expandable", False) and (
            seg["address"] <= ptr < seg["address"] + seg["total_size"]
        ):
            return seg
    return None


# 4 MiB pages: allocations up to 1 MiB go to the small pool, which has its own
# segment, so the cache needs to be large to share the large pool's segment.
_LARGE_PAGE_SPEC = AttentionSpec(
    block_size=16, num_kv_heads=1024, head_size=64, dtype=torch.float16
)


@pytest.mark.skipif(
    torch.cuda.memory.get_allocator_backend() != "native",
    reason="needs the native CUDA or ROCm allocator",
)
# A fresh allocator: blocks left by earlier tests could split the segment.
@create_new_process_for_each_test("spawn")
def test_cpu_caches_round_trip_with_expandable_segments():
    """The KV cache sits in an expandable segment that maps and unmaps pages
    after it between store and load. The copies use virtual addresses, so the
    round trip still returns the same bytes."""
    num_layers, num_blocks = 2, 4
    torch.accelerator.synchronize()
    torch.accelerator.empty_cache()
    saved_conf = current_alloc_conf()
    set_alloc_conf(with_conf_flag(saved_conf, EXPANDABLE_SEGMENTS, True))
    worker = caches = raw = expected = None
    try:
        if expandable_segments_enabled() is not True:
            pytest.skip("expandable_segments is not supported here")
        config, caches = _allocate(
            [f"layer.{i}" for i in range(num_layers)], num_blocks, _LARGE_PAGE_SPEC
        )
        (raw,) = caches.memory.base_tensors
        gen = torch.Generator(device=raw.device).manual_seed(0)
        raw.random_(-128, 128, generator=gen)
        seg = _expandable_segment(raw)
        assert seg is not None, "KV cache is not in an expandable segment"
        worker = SimpleCPUOffloadWorker(None, as_single_stage(config), raw.nbytes)
        blocks = list(range(num_blocks))
        expected = raw.cpu()
        worker.register_kv_caches(caches)
        # The copy streams do not wait on the default stream.
        torch.accelerator.synchronize()
        _launch_and_wait(worker._backend, blocks, is_store=True)

        # Grow the cache's segment past it, then unmap those pages again.
        filler = torch.empty(64 << 20, dtype=torch.int8, device="cuda")
        grown = _expandable_segment(filler)
        assert grown is not None and grown["address"] == seg["address"], (
            f"filler segment {grown and hex(grown['address'])} is not the "
            f"cache's segment {hex(seg['address'])}"
        )
        assert grown["total_size"] > seg["total_size"], (
            f"segment did not grow: {seg['total_size']} -> {grown['total_size']}"
        )
        grown_size = grown["total_size"]
        del filler
        torch.accelerator.empty_cache()
        shrunk = _expandable_segment(raw)
        assert shrunk is not None and shrunk["total_size"] < grown_size, (
            f"empty_cache() did not shrink the segment: {grown_size} -> "
            f"{shrunk and shrunk['total_size']}"
        )

        raw.zero_()
        torch.accelerator.synchronize()
        _launch_and_wait(worker._backend, blocks, is_store=False)
        assert torch.equal(raw.cpu(), expected), "loaded bytes differ from stored"
    finally:
        try:
            # shutdown() also unregisters the pinned host ranges, so a later
            # test's registration can reuse those addresses.
            if worker is not None:
                worker.shutdown()
            # Free the cache's pages while expandable_segments is still on, so
            # the next test starts with no expandable segment in the allocator.
            del worker, caches, raw, expected
            torch.accelerator.synchronize()
            torch.accelerator.empty_cache()
        finally:
            set_alloc_conf(
                with_conf_flag(
                    saved_conf,
                    EXPANDABLE_SEGMENTS,
                    conf_flag_enabled(saved_conf, EXPANDABLE_SEGMENTS),
                )
            )
