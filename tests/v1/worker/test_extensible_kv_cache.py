# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import functools
from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import full_layer, new_kv_cache_group
from vllm.config import ModelConfig, VllmConfig
from vllm.device_allocator.alloc_conf import expandable_segments_enabled
from vllm.platforms import current_platform
from vllm.platforms.interface import Platform
from vllm.utils.vmm_driver import vmm_unavailable_reason
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroup,
    KVCacheTensor,
    MLAAttentionSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker import extensible_kv_cache
from vllm.v1.worker.extensible_kv_cache import (
    ExtensibleKVCache,
    measure_kv_cache_bytes,
    pad_kv_cache_segments,
)
from vllm.v1.worker.utils import allocate_kv_cache

DEVICE = torch.device(current_platform.device_type)
requires_vmm_device = pytest.mark.skipif(
    current_platform.get_vmm_driver_cls() is None,
    reason="requires a platform with a VMM driver",
)


@pytest.fixture
def vmm():
    # Probed lazily so collection does not initialize the device in the pytest parent.
    if (reason := vmm_unavailable_reason()) is not None:
        pytest.skip(f"VMM unavailable: {reason}")


NUM_BLOCKS = 8
NUM_LAYERS = 3


def _make_config(layout: KVCacheLayout, num_blocks: int = NUM_BLOCKS):
    spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.float16
    )
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=16))
    vllm_config.cache_config.kv_cache_layout = layout.name
    layers = [f"layer.{i}" for i in range(NUM_LAYERS)]
    config = get_kv_cache_config_from_groups(
        vllm_config,
        [new_kv_cache_group(layers, spec)],
        num_blocks=num_blocks,
    )
    assert config.num_blocks == num_blocks
    return config, spec


@requires_vmm_device
@pytest.mark.parametrize(
    ("layout", "expected_segments"),
    [(KVCacheLayout.LBNHC, NUM_LAYERS), (KVCacheLayout.BLNHC, 1)],
)
def test_segments_follow_layout(vmm, layout, expected_segments):
    """Layer-outermost layouts commit one prefix per layer; block-outermost
    layouts commit a single prefix of the whole allocation."""
    config, spec = _make_config(layout)
    kv_cache = ExtensibleKVCache(config, DEVICE, layout)
    try:
        assert kv_cache.buffer.num_segments == expected_segments
        assert kv_cache.bytes_per_block == NUM_LAYERS * spec.page_size_bytes
        assert kv_cache.num_committed_blocks == 0
    finally:
        kv_cache.free()


@requires_vmm_device
@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.BLNHC])
def test_views_stay_valid_across_commits(vmm, layout):
    """Layer views built over the reservation address committed blocks at
    fixed offsets: data written before a commit survives it and newly
    committed blocks read as zero."""
    config, spec = _make_config(layout)
    device = DEVICE
    kv_cache = ExtensibleKVCache(config, device, layout)
    try:
        kv_caches = allocate_kv_cache(
            config, device, layout, allocate=kv_cache.allocate
        )
        assert len(kv_caches) == NUM_LAYERS
        views = list(kv_caches.values())
        for view in views:
            assert view.shape[0] == NUM_BLOCKS
            assert view.untyped_storage().nbytes() == kv_cache.size

        kv_cache.commit(2)
        assert kv_cache.num_committed_blocks == 2
        for i, view in enumerate(views):
            view[:2].fill_(float(i + 1))
        torch.accelerator.synchronize()

        kv_cache.commit(NUM_BLOCKS)
        assert kv_cache.num_committed_blocks == NUM_BLOCKS
        assert kv_cache.physical_bytes >= kv_cache.size
        for i, view in enumerate(views):
            assert torch.all(view[:2] == float(i + 1))
            assert torch.count_nonzero(view[2:]) == 0

        # Grow-only and clamped to capacity.
        kv_cache.commit(NUM_BLOCKS + 5)
        assert kv_cache.num_committed_blocks == NUM_BLOCKS
    finally:
        kv_cache.free()


@pytest.mark.parametrize("is_rocm", [True, False], ids=["rocm", "other"])
@pytest.mark.parametrize("extensible", [False, True], ids=["default", "extensible"])
def test_allocate_kv_cache_warms_up_wvsplitkrc_before_backing(
    monkeypatch, is_rocm, extensible
):
    """On ROCm, wvSplitKrc's workspace pool is created before the KV backing,
    whether `allocate_kv_cache` allocates the backing itself or the caller does.

    The extensible KV cache passes its own `allocate`, which bypasses
    `_allocate_kv_cache_buffer`. A warmup kept there never runs on that path, so
    the pool is first created lazily by a GEMM, possibly inside a CUDA graph
    capture, where wvSplitKrc cannot create it.
    """
    from vllm.v1.worker import utils as worker_utils

    config, _ = _make_config(KVCacheLayout.LBNHC)
    device = torch.device("cpu")
    events: list = []
    monkeypatch.setattr(worker_utils.current_platform, "is_rocm", lambda: is_rocm)
    monkeypatch.setattr(
        worker_utils,
        "warmup_rocm_skinny_gemm_workspaces",
        lambda dev: events.append(("warmup", dev)),
    )

    if extensible:

        def allocate(raw_size: int) -> torch.Tensor:
            events.append("backing")
            return torch.zeros(raw_size, dtype=torch.int8, device=device)

        allocate_kv_cache(config, device, KVCacheLayout.LBNHC, allocate=allocate)
    else:
        default_allocate = worker_utils._allocate_kv_cache_buffer

        def recording_allocate(raw_size: int, dev: torch.device) -> torch.Tensor:
            buf = default_allocate(raw_size, dev)
            events.append("backing")
            return buf

        monkeypatch.setattr(
            worker_utils, "_allocate_kv_cache_buffer", recording_allocate
        )
        allocate_kv_cache(config, device, KVCacheLayout.LBNHC)

    assert events == ([("warmup", device)] if is_rocm else []) + ["backing"]


def test_measure_kv_cache_bytes():
    gib = 1 << 30
    # 10 GiB were free at startup; 3 GiB of non-KV memory is now resident and
    # 1 GiB is committed to the KV cache, leaving 6 GiB free. Budget is 9 GiB.
    common = dict(
        init_free_memory=10 * gib,
        free_memory=6 * gib,
        committed_bytes=1 * gib,
        margin_floor_bytes=0,
        margin_fraction=0.0,
    )
    # Budget-bound: 9 - 3 = 6 GiB for the KV cache.
    assert measure_kv_cache_bytes(requested_memory=9 * gib, **common) == 6 * gib
    # Headroom-bound: at most what is free plus what is already committed.
    assert measure_kv_cache_bytes(requested_memory=20 * gib, **common) == 7 * gib
    # The measured transient peak is kept free in full, on either bound.
    assert (
        measure_kv_cache_bytes(
            requested_memory=20 * gib, transient_peak_bytes=gib, **common
        )
        == 6 * gib
    )
    assert (
        measure_kv_cache_bytes(
            requested_memory=9 * gib, transient_peak_bytes=gib, **common
        )
        == 5 * gib
    )
    # So is a larger growth of torch's reservation over the same steps
    # (fragmentation), without raising the margin, which scales with the
    # allocated peak alone.
    assert (
        measure_kv_cache_bytes(
            requested_memory=20 * gib,
            transient_peak_bytes=gib,
            torch_reserve_growth_bytes=2 * gib,
            **{**common, "margin_fraction": 1.0},
        )
        == 4 * gib
    )
    # The margin is a share of that peak with a floor, taken off the headroom
    # (floor or fraction, whichever is larger), never off an explicit budget
    # that already leaves it free.
    assert (
        measure_kv_cache_bytes(
            requested_memory=20 * gib,
            transient_peak_bytes=gib,
            **{**common, "margin_floor_bytes": gib},
        )
        == 5 * gib
    )
    assert (
        measure_kv_cache_bytes(
            requested_memory=20 * gib,
            transient_peak_bytes=2 * gib,
            **{**common, "margin_fraction": 0.5},
        )
        == 4 * gib
    )
    assert (
        measure_kv_cache_bytes(
            requested_memory=9 * gib, **{**common, "margin_floor_bytes": gib}
        )
        == 6 * gib
    )
    # A small explicit budget (0.5 GiB) survives a floor larger than itself.
    assert (
        measure_kv_cache_bytes(
            requested_memory=3 * gib + gib // 2, **{**common, "margin_floor_bytes": gib}
        )
        == gib // 2
    )
    # The result never goes negative.
    assert measure_kv_cache_bytes(requested_memory=2 * gib, **common) == 0


@requires_vmm_device
def test_sizing_step_measures_torch_reserve_growth():
    """A step whose large transient no longer fits the segment freed by the
    previous one (split by a buffer the step keeps) grows torch's reservation
    by both, while its allocated transient shows only one."""
    from vllm.v1.worker.gpu.warmup import _measure_sizing_step

    mib = 1 << 20
    kv_cache = ExtensibleKVCache.__new__(ExtensibleKVCache)
    kv_cache.reserved_headroom_bytes = 0
    kv_cache.torch_reserve_growth_bytes = 0
    kv_cache.buffer = SimpleNamespace(device=DEVICE)
    runner = SimpleNamespace(extensible_kv_cache=kv_cache, device=DEVICE)
    kept = []
    with _measure_sizing_step(runner):
        workspace = torch.empty(512 * mib, dtype=torch.uint8, device=DEVICE)
        del workspace
        kept.append(torch.empty(100 * mib, dtype=torch.uint8, device=DEVICE))
        workspace = torch.empty(512 * mib, dtype=torch.uint8, device=DEVICE)
        del workspace

    assert kv_cache.reserved_headroom_bytes == 512 * mib
    # Two 512 MiB segments, less the 100 MiB the step leaves allocated.
    assert kv_cache.torch_reserve_growth_bytes == 924 * mib


@requires_vmm_device
def test_transient_peak_excludes_compilation():
    """A compile in the warmup window is not a serving transient, and the
    peak reached before it must survive the allocator reset."""
    from vllm.compilation.monitor import monitor_torch_compile
    from vllm.config import CompilationMode
    from vllm.utils.mem_utils import PeakTracker, active_peak_tracker

    mib = 1 << 20
    vllm_config = VllmConfig()
    vllm_config.compilation_config.mode = CompilationMode.VLLM_COMPILE
    kv_cache = ExtensibleKVCache.__new__(ExtensibleKVCache)
    kv_cache.reserved_headroom_bytes = 0
    kv_cache.buffer = SimpleNamespace(device=DEVICE)

    token = active_peak_tracker.set(PeakTracker(DEVICE))
    try:
        warmup_step = torch.empty(512 * mib, dtype=torch.uint8, device=DEVICE)
        del warmup_step
        with monitor_torch_compile(vllm_config):
            compile_spike = torch.empty(2048 * mib, dtype=torch.uint8, device=DEVICE)
            del compile_spike
        kv_cache.record_transient_peak()
    finally:
        active_peak_tracker.reset(token)

    assert kv_cache.reserved_headroom_bytes == 512 * mib


def test_measured_sizing_caps_torch_memory(monkeypatch):
    """Torch's caching allocator may grow into what stays free once the cache
    is extended, less multimodal IPC memory and the non-torch reserve,
    rather than caching fragmented segments until other allocations fail."""
    gib = 1 << 30
    limits: list[int | None] = []
    kv_cache = SimpleNamespace(
        reserved_headroom_bytes=gib,
        torch_reserve_growth_bytes=0,
        physical_bytes=gib,
        bytes_per_block=gib,
        blocks_within=lambda num_bytes: num_bytes // gib,
        physical_bytes_for=lambda num_blocks: num_blocks * gib,
        set_torch_memory_limit=limits.append,
    )
    accelerator = extensible_kv_cache.torch.accelerator
    monkeypatch.setattr(accelerator, "synchronize", lambda *args: None)
    monkeypatch.setattr(accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(accelerator, "get_memory_info", lambda *args: (6 * gib, 0))
    monkeypatch.setattr(
        extensible_kv_cache.current_platform,
        "free_device_memory",
        Platform.free_device_memory,
    )
    monkeypatch.setattr(accelerator, "memory_reserved", lambda *args: 2 * gib)
    monkeypatch.setattr(
        extensible_kv_cache, "measure_kv_cache_bytes", lambda **kwargs: 5 * gib
    )
    # One GiB of the 5 GiB budget is held for multimodal IPC.
    monkeypatch.setattr(
        extensible_kv_cache,
        "reserve_mm_ipc_gpu_memory",
        lambda available, *args: available - gib,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(multimodal_config=None),
        parallel_config=SimpleNamespace(),
        cache_config=SimpleNamespace(gpu_memory_utilization=None),
        kv_transfer_config=None,
    )

    num_blocks = extensible_kv_cache.measure_kv_cache_blocks(
        kv_cache,
        vllm_config,
        torch.device("cpu"),
        init_free_memory=10 * gib,
        requested_memory=10 * gib,
    )

    assert num_blocks == 4
    # 6 GiB free, of which extending to 4 blocks takes 3 and IPC keeps 1.
    left_free = 2 * gib - extensible_kv_cache.KV_CACHE_NON_TORCH_RESERVE_BYTES
    assert limits == [2 * gib + left_free]


@pytest.mark.parametrize(
    ("utilization", "init_free_gib", "warns"),
    [
        (0.9, 80, True),
        (0.75, 80, True),
        (None, 80, False),
        (0.5, 80, False),
        (0.9, 50, False),
    ],
)
def test_measured_sizing_warns_when_utilization_withholds_memory(
    monkeypatch, caplog_vllm, utilization, init_free_gib, warns
):
    """An explicit gpu_memory_utilization just under 1.0 warns only when it
    keeps free memory out of the KV cache: not when another process already
    holds that memory (50 of the 80 GiB free at startup)."""
    gib = 1 << 30
    kv_cache = SimpleNamespace(
        reserved_headroom_bytes=0,
        torch_reserve_growth_bytes=0,
        physical_bytes=gib,
        bytes_per_block=gib,
        blocks_within=lambda num_bytes: num_bytes // gib,
        physical_bytes_for=lambda num_blocks: num_blocks * gib,
        set_torch_memory_limit=lambda limit: None,
    )
    accelerator = extensible_kv_cache.torch.accelerator
    monkeypatch.setattr(accelerator, "synchronize", lambda *args: None)
    monkeypatch.setattr(accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(accelerator, "memory_reserved", lambda *args: 0)
    # The model took 20 GiB since startup, 1 GiB of it the committed KV prefix.
    monkeypatch.setattr(
        extensible_kv_cache.current_platform,
        "free_device_memory",
        lambda device: (init_free_gib - 20) * gib,
    )
    monkeypatch.setattr(
        extensible_kv_cache,
        "reserve_mm_ipc_gpu_memory",
        lambda available, *args: available,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(multimodal_config=None),
        parallel_config=SimpleNamespace(),
        cache_config=SimpleNamespace(gpu_memory_utilization=utilization),
        kv_transfer_config=None,
    )

    extensible_kv_cache.measure_kv_cache_blocks(
        kv_cache,
        vllm_config,
        torch.device("cpu"),
        init_free_memory=init_free_gib * gib,
        requested_memory=int(80 * gib * (utilization or 1.0)),
    )

    assert ("keeping" in caplog_vllm.text) == warns


def test_measured_sizing_counts_reclaimable_memory_on_integrated_gpu(monkeypatch):
    """On native UMA parts the page cache (e.g. prefetched weights) is reclaimable
    but cudaMemGetInfo reports it as used; sizing from the raw figure left
    a 120 GiB DGX Spark with zero KV cache blocks (vllm-project/vllm#65378)."""
    gib = 1 << 30
    kv_cache = SimpleNamespace(
        reserved_headroom_bytes=7 * gib,
        torch_reserve_growth_bytes=0,
        physical_bytes=gib,
        bytes_per_block=gib,
        blocks_within=lambda num_bytes: num_bytes // gib,
        physical_bytes_for=lambda num_blocks: num_blocks * gib,
        set_torch_memory_limit=lambda limit: None,
    )
    accelerator = extensible_kv_cache.torch.accelerator
    monkeypatch.setattr(accelerator, "synchronize", lambda *args: None)
    monkeypatch.setattr(accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(accelerator, "memory_reserved", lambda *args: 20 * gib)
    # cudaMemGetInfo: 10 GiB free of 120; the OS has 100 GiB available.
    monkeypatch.setattr(
        accelerator, "get_memory_info", lambda *args: (10 * gib, 120 * gib)
    )
    monkeypatch.setattr(
        extensible_kv_cache.current_platform,
        "free_device_memory",
        Platform.free_device_memory,
    )
    from vllm.utils import mem_utils

    monkeypatch.setattr(mem_utils, "in_wsl", lambda: False)
    monkeypatch.setattr(
        mem_utils.current_platform, "is_integrated_gpu", lambda *args: True
    )
    monkeypatch.setattr(
        mem_utils.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=100 * gib),
    )
    monkeypatch.setattr(
        extensible_kv_cache,
        "reserve_mm_ipc_gpu_memory",
        lambda available, *args: available,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(multimodal_config=None),
        parallel_config=SimpleNamespace(),
        cache_config=SimpleNamespace(gpu_memory_utilization=None),
        kv_transfer_config=None,
    )
    measure = functools.partial(
        extensible_kv_cache.measure_kv_cache_blocks,
        kv_cache,
        vllm_config,
        torch.device("cuda", 0),
        init_free_memory=110 * gib,
        requested_memory=96 * gib,
    )

    num_blocks = measure()

    # headroom 101 GiB, margin 0.75 * 7, non-KV use 110 - 100 - 1 = 9 GiB:
    # min(96 - 9, 101 - 5.25) - 7 = 80 GiB.
    assert num_blocks == 80

    # The raw figure would have sized it to nothing.
    monkeypatch.setattr(
        mem_utils.current_platform, "is_integrated_gpu", lambda *args: False
    )
    assert measure() == 0


def test_freeing_the_cache_lifts_the_torch_memory_cap(monkeypatch):
    """The process may start another engine, which must not inherit the cap."""
    fractions: list[float] = []
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda *args: (0, 100 << 30)
    )
    device_module = SimpleNamespace(
        set_per_process_memory_fraction=lambda fraction, device: fractions.append(
            fraction
        )
    )
    monkeypatch.setattr(torch, "get_device_module", {DEVICE: device_module}.__getitem__)
    kv_cache = object.__new__(ExtensibleKVCache)
    kv_cache.buffer = SimpleNamespace(device=DEVICE, free=lambda: None)
    kv_cache.num_committed_blocks = 2
    kv_cache.set_torch_memory_limit(25 << 30)
    kv_cache.free()
    assert fractions == [0.25, 1.0]
    assert kv_cache.torch_memory_limit is None


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="Only ROCm allocates from expandable segments under the cap.",
)
def test_capped_torch_serves_a_tensor_whose_cached_block_was_split(vmm):
    """Under the torch memory cap, a small tensor placed in the cached block
    of a larger one (a model output in the block the logits freed) must not
    keep the next step's logits and their soft-capped copy from fitting the
    room measured for them."""
    mib = 1 << 20
    device = torch.device("cuda")
    config, _ = _make_config(KVCacheLayout.LBNHC)
    kv_cache = ExtensibleKVCache(config, device, KVCacheLayout.LBNHC)

    def transient(num_mib: int) -> torch.Tensor:
        return torch.empty(num_mib * mib, dtype=torch.uint8, device=device)

    expandable = expandable_segments_enabled()
    torch.accelerator.empty_cache()
    try:
        limit = torch.accelerator.memory_reserved(device) + 700 * mib
        kv_cache.set_torch_memory_limit(limit)
        logits = transient(300)
        del logits
        hidden_states = transient(20)
        logits = transient(300)
        soft_capped = transient(300)
        assert torch.accelerator.memory_reserved(device) <= limit
        del hidden_states, logits, soft_capped
    finally:
        kv_cache.free()
    assert expandable_segments_enabled() == expandable


def _make_mixed_config(num_blocks: int = NUM_BLOCKS):
    """One group whose layers differ in head size, so their block strides differ."""
    specs = {
        f"layer.{i}": AttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=64 * (1 + i % 2),
            dtype=torch.float16,
        )
        for i in range(NUM_LAYERS)
    }
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=16))
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    config = get_kv_cache_config_from_groups(
        vllm_config,
        [KVCacheGroup.from_layers({n: full_layer(s) for n, s in specs.items()})],
        num_blocks=num_blocks,
    )
    assert config.num_blocks == num_blocks
    assert len({t.block_stride for t in config.kv_cache_tensors}) == 2
    return config, specs


def test_pad_kv_cache_segments():
    """Layer-outermost regions are placed on granules: offsets, layer strides
    and the size round up while block count and strides stay. Block-outermost
    layouts have one segment at offset 0 and are left as they are."""
    granule = 2 << 20
    page = _make_config(KVCacheLayout.LBNHC)[1].page_size_bytes
    # One block past a granule per layer.
    num_blocks = granule // page + 1
    config, _ = _make_config(KVCacheLayout.LBNHC, num_blocks=num_blocks)
    padded = pad_kv_cache_segments(config, KVCacheLayout.LBNHC, granule)
    assert padded.num_blocks == num_blocks
    (tensor,) = padded.kv_cache_tensors
    assert tensor.block_stride == page
    assert tensor.layer_stride == 2 * granule
    assert tensor.offset == 0
    assert tensor.size == NUM_LAYERS * 2 * granule
    assert config.kv_cache_tensors[0].layer_stride == num_blocks * page

    # Layers 0 and 2 share a stride, so one tensor places both ahead of layer 1.
    config, _ = _make_mixed_config()
    padded = pad_kv_cache_segments(config, KVCacheLayout.LBNHC, granule)
    assert [t.layers for t in padded.kv_cache_tensors] == [
        ["layer.0", "layer.2"],
        ["layer.1"],
    ]
    assert [t.offset for t in padded.kv_cache_tensors] == [0, 2 * granule]
    assert all(t.layer_stride == granule for t in padded.kv_cache_tensors)
    assert {t.size for t in padded.kv_cache_tensors} == {NUM_LAYERS * granule}

    config, _ = _make_config(KVCacheLayout.BLNHC)
    assert pad_kv_cache_segments(config, KVCacheLayout.BLNHC, granule) is config

    # LHBNC has no per-layer segments: left alone, unless a connector needs them.
    config, _ = _make_config(KVCacheLayout.LHBNC)
    assert pad_kv_cache_segments(config, KVCacheLayout.LHBNC, granule) is config
    with pytest.raises(AssertionError, match="LHBNC"):
        pad_kv_cache_segments(
            config, KVCacheLayout.LHBNC, granule, registers_memory=True
        )


def test_pad_kv_cache_segments_decouples_va_ceiling_from_commit():
    """`max_kv_bytes` expands the device pool's VA reservation beyond the
    initial planned block count across all layout families without touching
    host-resident pools or shrinking below `num_blocks`."""
    granule = 2 << 20
    config_lb, spec = _make_config(KVCacheLayout.LBNHC, num_blocks=4)
    bytes_per_block = NUM_LAYERS * spec.page_size_bytes
    target_capacity = 300
    max_kv_bytes = target_capacity * bytes_per_block

    padded_lb = pad_kv_cache_segments(
        config_lb, KVCacheLayout.LBNHC, granule, max_kv_bytes=max_kv_bytes
    )
    assert padded_lb.num_blocks == target_capacity
    (tensor_lb,) = padded_lb.kv_cache_tensors
    expected_stride = (
        (target_capacity * spec.page_size_bytes + granule - 1) // granule
    ) * granule
    assert tensor_lb.layer_stride == expected_stride
    assert tensor_lb.size == NUM_LAYERS * expected_stride
    # A byte ceiling smaller than the planned blocks never shrinks `num_blocks`.
    clamped = pad_kv_cache_segments(
        config_lb, KVCacheLayout.LBNHC, granule, max_kv_bytes=bytes_per_block
    )
    assert clamped.num_blocks == config_lb.num_blocks

    # Block-outermost layouts expand `size` and `num_blocks` while preserving
    # intra-block strides and host-resident tensors.
    config_bl, _ = _make_config(KVCacheLayout.BLNHC, num_blocks=4)
    host_tensor = KVCacheTensor(
        size=123456,
        layers=["host.0"],
        layer_stride=123456,
        block_stride=1024,
        offset=0,
        host_resident=True,
    )
    config_bl.kv_cache_tensors = [host_tensor, *config_bl.kv_cache_tensors]
    padded_bl = pad_kv_cache_segments(
        config_bl, KVCacheLayout.BLNHC, granule, max_kv_bytes=max_kv_bytes
    )
    assert padded_bl.num_blocks == target_capacity
    assert padded_bl.kv_cache_tensors[0] is host_tensor
    assert padded_bl.kv_cache_tensors[1].size == target_capacity * bytes_per_block
    assert (
        padded_bl.kv_cache_tensors[1].block_stride
        == config_bl.kv_cache_tensors[1].block_stride
    )

    # Non-block-compact `LHBNC` scales head/layer strides proportionally, and
    # `BHLNC` expands `size` and `num_blocks` as a block-outermost layout.
    config_lh, _ = _make_config(KVCacheLayout.LHBNC, num_blocks=4)
    padded_lh = pad_kv_cache_segments(
        config_lh, KVCacheLayout.LHBNC, granule, max_kv_bytes=max_kv_bytes
    )
    assert padded_lh.num_blocks == target_capacity
    assert (
        padded_lh.kv_cache_tensors[0].layer_stride
        == (config_lh.kv_cache_tensors[0].layer_stride // 4) * target_capacity
    )
    assert padded_lh.kv_cache_tensors[0].size == target_capacity * bytes_per_block

    config_bh, _ = _make_config(KVCacheLayout.BHLNC, num_blocks=4)
    padded_bh = pad_kv_cache_segments(
        config_bh, KVCacheLayout.BHLNC, granule, max_kv_bytes=max_kv_bytes
    )
    assert padded_bh.num_blocks == target_capacity
    assert padded_bh.kv_cache_tensors[0].size == target_capacity * bytes_per_block
    assert (
        padded_bh.kv_cache_tensors[0].block_stride
        == config_bh.kv_cache_tensors[0].block_stride
    )

    # Capacity never exceeds the int32 block-table index limit.
    capped = pad_kv_cache_segments(
        config_bl,
        KVCacheLayout.BLNHC,
        granule,
        max_kv_bytes=((1 << 32) * bytes_per_block),
    )
    assert capped.num_blocks == (1 << 31) - 1


@pytest.mark.parametrize("layout", [KVCacheLayout.LHBNC, KVCacheLayout.BHLNC])
def test_non_compact_extend_slices_views_for_block_copies(monkeypatch, layout):
    """When non-block-compact layouts (`LHBNC`, `BHLNC`) reserve more VA blocks
    than startup commits, `extend_kv_cache` slices per-layer views to the
    committed block count while preserving inner strides so
    `copy_kv_cache_blocks_inplace` divides cleanly and copies every segment."""
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
    from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace

    capacity_blocks = 13
    committed_blocks = 5
    config, spec = _make_config(layout, num_blocks=4)
    bytes_per_block = NUM_LAYERS * spec.page_size_bytes
    padded = pad_kv_cache_segments(
        config,
        layout,
        2 << 20,
        max_kv_bytes=capacity_blocks * bytes_per_block,
    )
    assert padded.num_blocks == capacity_blocks
    device = torch.device("cpu")
    views = allocate_kv_cache(padded, device, layout)
    monkeypatch.setattr(
        extensible_kv_cache,
        "ensure_kv_transfer_initialized",
        lambda vllm_config, kv_cache_config: None,
    )
    monkeypatch.setattr(extensible_kv_cache, "has_kv_transfer_group", lambda: False)
    monkeypatch.setattr(
        extensible_kv_cache, "get_kv_connector", lambda *args, **kwargs: None
    )
    bound: dict[str, torch.Tensor] = {}
    forward_context = {
        name: SimpleNamespace(bind_kv_cache=lambda kv, n=name: bound.__setitem__(n, kv))
        for name in views
    }
    aux_num_blocks: list[int] = []
    runner = SimpleNamespace(
        extensible_kv_cache=SimpleNamespace(
            bytes_per_block=bytes_per_block,
            committed_kv_cache_tensors=lambda cfg, lay, n: [],
            commit=lambda n, **kwargs: None,
            num_committed_blocks=committed_blocks,
            warmup_committable_blocks=capacity_blocks,
            physical_bytes=0,
            committed_memory=lambda mem: mem,
            committed_views=lambda cfg, lay, sizes: None,
        ),
        kv_cache_config=copy.copy(padded),
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: layout),
        vllm_config=SimpleNamespace(
            kv_transfer_config=None,
            attention_config=SimpleNamespace(hisparse_config=None),
            model_config=SimpleNamespace(),
        ),
        compilation_config=SimpleNamespace(
            static_forward_context=forward_context,
            cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: False),
        ),
        kernel_block_sizes=None,
        attn_groups=[],
        speculator=None,
        device=device,
        output_copy_stream=None,
        kv_caches_by_layer=views,
        kv_caches=list(views.values()),
        aux_output_connector=SimpleNamespace(
            initialize_output_storage=lambda cfg: aux_num_blocks.append(cfg.num_blocks)
        ),
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.attn_utils.get_shared_kv_cache_layers", lambda cfg: {}
    )
    extensible_kv_cache.extend_kv_cache(runner, padded, committed_blocks)
    assert runner.extensible_kv_cache.warmup_committable_blocks == committed_blocks
    assert aux_num_blocks == [committed_blocks]
    assert all(v.shape[0] == committed_blocks for v in runner.kv_caches)
    assert set(bound) == set(views)
    for i, view in enumerate(runner.kv_caches):
        view[1].fill_(float(i + 1))
    copy_kv_cache_blocks_inplace(
        runner.kv_caches,
        runner.kv_cache_config.num_blocks,
        [KVCacheBlockCopy(1, 3)],
    )
    for i, view in enumerate(runner.kv_caches):
        assert torch.all(view[3] == float(i + 1))


def test_extend_kv_cache_rejects_mamba_shortfall_with_full_cudagraphs(monkeypatch):
    """When post-warmup committed blocks fall below `max_num_reqs`, hybrid Mamba
    models with full CUDA graphs fail cleanly instead of indexing unmapped
    pages (#34094)."""
    monkeypatch.setattr(
        extensible_kv_cache,
        "ensure_kv_transfer_initialized",
        lambda vllm_config, kv_cache_config: None,
    )
    monkeypatch.setattr(extensible_kv_cache, "has_kv_transfer_group", lambda: False)
    runner = SimpleNamespace(
        extensible_kv_cache=SimpleNamespace(
            committed_kv_cache_tensors=lambda cfg, lay, n: [],
            commit=lambda n, **kwargs: None,
            num_committed_blocks=8,
        ),
        kv_cache_config=SimpleNamespace(num_blocks=64, has_mamba_layers=True),
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC
        ),
        vllm_config=SimpleNamespace(kv_transfer_config=None),
        compilation_config=SimpleNamespace(
            cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: True)
        ),
        max_num_reqs=16,
    )
    with pytest.raises(ValueError, match="exceeds available Mamba cache blocks"):
        extensible_kv_cache.extend_kv_cache(
            runner, SimpleNamespace(num_blocks=64, kv_cache_tensors=[]), 8
        )


def _layout_of_segments(worker):
    kv_cache = worker.model_runner.extensible_kv_cache
    granule = kv_cache.buffer.granularity
    return kv_cache.segment_offsets, granule


@requires_vmm_device
def test_engine_pads_segments_without_a_connector(
    vmm, vllm_runner, enable_pickle, monkeypatch
):
    """A plain engine, with no KV connector, starts each layer on a granule."""
    # Pinned: some ROCm backends default to LHBNC, which has no per-layer segments.
    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", KVCacheLayout.LBHNC.name)
    with vllm_runner(
        "Qwen/Qwen3-0.6B",
        enforce_eager=True,
        max_model_len=256,
        enable_extensible_kv_cache=True,
    ) as runner:
        ((offsets, granule),) = runner.llm.collective_rpc(_layout_of_segments)
    assert len(offsets) > 1
    assert all(offset % granule == 0 for offset in offsets)


@requires_vmm_device
@pytest.mark.parametrize("num_layers", [28, 85])
def test_block_outermost_views_have_mapped_memory_past_their_start(vmm, num_layers):
    """Only the null block's bytes would leave the last layer's view under 128 KiB
    from unmapped memory: 72 KiB pages put block 0's end just below a granule."""
    layout = KVCacheLayout.BLNHC
    spec = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    assert spec.page_size_bytes == 72 << 10
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=16))
    vllm_config.cache_config.kv_cache_layout = layout.name
    layers = [f"layer.{i}" for i in range(num_layers)]
    config = get_kv_cache_config_from_groups(
        vllm_config,
        [new_kv_cache_group(layers, spec)],
        num_blocks=NUM_BLOCKS,
    )
    kv_cache = ExtensibleKVCache(config, DEVICE, layout)
    try:
        views = allocate_kv_cache(config, DEVICE, layout, allocate=kv_cache.allocate)
        last_view_start = views[layers[-1]].data_ptr() - kv_cache.buffer.base_ptr
        granule = kv_cache.buffer.granularity
        assert kv_cache.physical_bytes - last_view_start >= granule // 2
    finally:
        kv_cache.free()


@requires_vmm_device
def test_mixed_block_strides_commit_per_layer(vmm):
    """Layers with different page sizes get segments of their own stride; a
    commit backs the same block count in each and the views stay valid."""
    config, specs = _make_mixed_config()
    device = DEVICE
    kv_cache = ExtensibleKVCache(config, device, KVCacheLayout.LBNHC)
    try:
        assert len(kv_cache.segment_strides) == NUM_LAYERS
        assert sorted(kv_cache.segment_strides) == sorted(
            s.page_size_bytes for s in specs.values()
        )
        views = allocate_kv_cache(
            config, device, KVCacheLayout.LBNHC, allocate=kv_cache.allocate
        )
        kv_cache.commit(3)
        for i, view in enumerate(views.values()):
            view[:3].fill_(float(i + 1))
        torch.accelerator.synchronize()
        assert kv_cache.physical_bytes >= 3 * kv_cache.bytes_per_block
        for i, view in enumerate(views.values()):
            assert torch.all(view[:3] == float(i + 1))

        final = copy.copy(config)
        final.num_blocks = 3
        committed = kv_cache.committed_views(final, KVCacheLayout.LBNHC)
        assert committed is not None
        for name, view in committed.items():
            assert view.shape[0] == 3
            assert view.data_ptr() == views[name].data_ptr()
            assert view.untyped_storage().nbytes() == 3 * specs[name].page_size_bytes
    finally:
        kv_cache.free()


@requires_vmm_device
def test_release_and_recommit_for_sleep(vmm):
    """Sleep drops the pages; wake maps fresh zeroed pages for the same block
    count under the same addresses, so existing views keep working."""
    config, _ = _make_config(KVCacheLayout.LBNHC)
    device = DEVICE
    kv_cache = ExtensibleKVCache(config, device, KVCacheLayout.LBNHC)
    try:
        views = list(
            allocate_kv_cache(
                config, device, KVCacheLayout.LBNHC, allocate=kv_cache.allocate
            ).values()
        )
        kv_cache.commit(NUM_BLOCKS)
        views[0].fill_(3.0)
        torch.accelerator.synchronize()

        kv_cache.release_physical()
        assert kv_cache.physical_bytes == 0
        assert kv_cache.num_committed_blocks == NUM_BLOCKS

        kv_cache.recommit()
        assert kv_cache.physical_bytes >= kv_cache.size
        assert torch.count_nonzero(views[0]) == 0
    finally:
        kv_cache.free()


@requires_vmm_device
def test_release_and_recommit_allows_colocated_allocation_on_gpu(vmm):
    """Releasing the physical pages lifts torch's allocator cap so colocated
    code can allocate past it, even across repeated releases; recommitting
    restores it."""
    config, _ = _make_config(KVCacheLayout.LBNHC)
    device = DEVICE
    kv_cache = ExtensibleKVCache(config, device, KVCacheLayout.LBNHC)
    cap_bytes, over_cap_bytes = 64 << 20, 256 << 20
    try:
        allocate_kv_cache(
            config, device, KVCacheLayout.LBNHC, allocate=kv_cache.allocate
        )
        kv_cache.commit(NUM_BLOCKS)
        kv_cache.set_torch_memory_limit(cap_bytes)
        torch.accelerator.empty_cache()
        with pytest.raises(torch.OutOfMemoryError):
            torch.empty(over_cap_bytes, dtype=torch.uint8, device=device)

        kv_cache.release_physical()
        kv_cache.release_physical()
        assert kv_cache.torch_memory_limit is None
        torch.empty(over_cap_bytes, dtype=torch.uint8, device=device)
        torch.accelerator.empty_cache()

        kv_cache.recommit()
        assert kv_cache.torch_memory_limit == cap_bytes
        with pytest.raises(torch.OutOfMemoryError):
            torch.empty(over_cap_bytes, dtype=torch.uint8, device=device)
    finally:
        kv_cache.free()


@requires_vmm_device
@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.BLNHC])
def test_shrinking_commit_remaps_to_the_smaller_prefix(vmm, layout):
    """When fewer blocks fit than warmup committed, the final commit remaps
    only that prefix (contents are warmup garbage), so the physical footprint,
    the views and the connector-facing placements all describe the same,
    smaller cache."""
    config, _ = _make_config(layout)
    device = DEVICE
    kv_cache = ExtensibleKVCache(config, device, layout)
    try:
        capacity_views = allocate_kv_cache(
            config, device, layout, allocate=kv_cache.allocate
        )
        kv_cache.commit(6)
        for view in capacity_views.values():
            view[:6].fill_(1.0)
        torch.accelerator.synchronize()
        # Without `shrink` a smaller request is a no-op.
        kv_cache.commit(4)
        assert kv_cache.num_committed_blocks == 6

        kv_cache.commit(4, shrink=True)
        assert kv_cache.num_committed_blocks == 4
        granule = kv_cache.buffer.granularity
        expected_physical = sum(
            -(-4 * stride // granule) * granule for stride in kv_cache.segment_strides
        )
        assert kv_cache.physical_bytes <= expected_physical
        final = copy.copy(config)
        final.num_blocks = 4
        views = kv_cache.committed_views(final, layout)
        assert views is not None
        for name, view in views.items():
            assert view.shape[0] == 4
            assert view.data_ptr() == capacity_views[name].data_ptr()
            assert torch.count_nonzero(view) == 0
        tensors = kv_cache.committed_kv_cache_tensors(final, layout, 4)
        assert all(t.size == 4 * kv_cache.bytes_per_block for t in tensors)
    finally:
        kv_cache.free()


@requires_vmm_device
@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.BLNHC])
def test_committed_views_cover_exactly_the_committed_bytes(vmm, layout):
    """After the final commit, per-layer views are rebuilt over storages that
    span only the committed blocks, at the same addresses as the capacity
    views, so connectors deriving extents from storage size see backed memory."""
    config, spec = _make_config(layout)
    device = DEVICE
    kv_cache = ExtensibleKVCache(config, device, layout)
    try:
        capacity_views = allocate_kv_cache(
            config, device, layout, allocate=kv_cache.allocate
        )
        committed = 5
        kv_cache.commit(committed)
        for i, view in enumerate(capacity_views.values()):
            view[:committed].fill_(float(i + 1))
        torch.accelerator.synchronize()

        final_config = copy.copy(config)
        final_config.num_blocks = committed
        views = kv_cache.committed_views(final_config, layout)
        assert views is not None and views.keys() == capacity_views.keys()
        for i, (name, view) in enumerate(views.items()):
            assert view.shape[0] == committed
            assert view.data_ptr() == capacity_views[name].data_ptr()
            assert torch.all(view == float(i + 1))
            block_stride = view.stride(0) * view.element_size()
            if layout.is_block_outermost:
                assert view.untyped_storage().nbytes() == committed * block_stride
            else:
                assert (
                    view.untyped_storage().nbytes() == committed * spec.page_size_bytes
                )
    finally:
        kv_cache.free()


def _segments_backed_by_one_chunk(kv_cache: ExtensibleKVCache) -> list[bool]:
    """Whether each segment's committed bytes lie within one driver allocation."""
    return kv_cache.buffer.segments_backed_by_one_chunk(
        [kv_cache.num_committed_blocks * s for s in kv_cache.segment_strides]
    )


def _granule(layout: KVCacheLayout) -> int:
    probe = ExtensibleKVCache(_make_config(layout)[0], DEVICE, layout)
    try:
        return probe.buffer.granularity
    finally:
        probe.free()


@requires_vmm_device
@pytest.mark.parametrize("padded", [False, True])
def test_defragmenting_commit_backs_each_segment_with_one_allocation(vmm, padded):
    """Incremental commits map one driver allocation each. Unpadded, segments
    after the first start mid-granule and share allocations even after a
    defragmenting commit; padded, a defragmenting commit of any block count
    remaps each segment as one allocation (RDMA cannot span several)."""
    layout = KVCacheLayout.LBNHC
    granule = _granule(layout)
    page = _make_config(layout)[1].page_size_bytes
    blocks_per_granule = granule // page
    capacity = 2 * blocks_per_granule + blocks_per_granule // 2
    config, _ = _make_config(layout, num_blocks=capacity)
    if padded:
        config = pad_kv_cache_segments(config, layout, granule)
    kv_cache = ExtensibleKVCache(config, DEVICE, layout)
    try:
        kv_cache.commit(1)
        kv_cache.commit(blocks_per_granule + 1)
        buffer = kv_cache.buffer
        assert buffer.num_segments == NUM_LAYERS
        assert buffer.num_physical_chunks == 2 * NUM_LAYERS

        kv_cache.commit(capacity - 3, defragment=True)
        assert kv_cache.num_committed_blocks == capacity - 3
        for segment in range(buffer.num_segments):
            assert torch.count_nonzero(buffer.segment_view(segment)) == 0
        assert all(_segments_backed_by_one_chunk(kv_cache)) == padded
        if padded:
            assert buffer.num_physical_chunks == NUM_LAYERS
    finally:
        kv_cache.free()


@requires_vmm_device
@pytest.mark.parametrize("case", ["LBNHC", "BLNHC", "mixed"])
def test_padded_config_allocates_and_defragments(vmm, case):
    """A padded config yields a cache with views over its reservation; a
    defragmenting commit of an arbitrary count backs each segment with one
    allocation, and the committed views and connector placements address the
    same bytes as the capacity views."""
    layout = KVCacheLayout.LBNHC if case == "mixed" else KVCacheLayout[case]
    granule = _granule(layout)
    capacity = 1000
    if case == "mixed":
        config, _ = _make_mixed_config(num_blocks=capacity)
    else:
        config, _ = _make_config(layout, num_blocks=capacity)
    config = pad_kv_cache_segments(config, layout, granule)
    device = DEVICE
    kv_cache = ExtensibleKVCache(config, device, layout)
    try:
        assert all(offset % granule == 0 for offset in kv_cache.segment_offsets)
        views = allocate_kv_cache(config, device, layout, allocate=kv_cache.allocate)
        assert all(v.shape[0] == capacity for v in views.values())
        kv_cache.commit(3)
        num_blocks = capacity - 3
        kv_cache.commit(num_blocks, defragment=True)
        assert all(_segments_backed_by_one_chunk(kv_cache))
        for i, view in enumerate(views.values()):
            view[:num_blocks].fill_(float(i + 1))
        torch.accelerator.synchronize()

        final = copy.copy(config)
        final.num_blocks = num_blocks
        committed = kv_cache.committed_views(final, layout)
        assert committed is not None
        for i, (name, view) in enumerate(views.items()):
            assert committed[name].data_ptr() == view.data_ptr()
            assert torch.all(committed[name] == float(i + 1))
        for tensor in kv_cache.committed_kv_cache_tensors(final, layout, num_blocks):
            for layer_idx, name in enumerate(tensor.layers):
                storage = committed[name].untyped_storage()
                layer_start = tensor.offset + layer_idx * tensor.layer_stride
                assert storage.data_ptr() + layer_start == committed[name].data_ptr()
    finally:
        kv_cache.free()


@requires_vmm_device
def test_blocks_within_accounts_for_granule_rounding(vmm):
    """The count that fits a byte budget is the most whose rounded-up
    per-segment footprint fits, not the budget over the nominal block size."""
    config, spec = _make_config(KVCacheLayout.LBNHC, num_blocks=4096)
    kv_cache = ExtensibleKVCache(config, DEVICE, KVCacheLayout.LBNHC)
    try:
        granule = kv_cache.buffer.granularity
        blocks_per_granule = granule // spec.page_size_bytes
        num_segments = kv_cache.buffer.num_segments
        # One granule per segment holds `blocks_per_granule` blocks exactly;
        # one more block per segment needs a whole extra granule each.
        budget = num_segments * granule
        assert kv_cache.blocks_within(budget) == blocks_per_granule
        assert kv_cache.blocks_within(budget + 1) == blocks_per_granule
        assert kv_cache.physical_bytes_for(blocks_per_granule + 1) == 2 * budget
        assert kv_cache.blocks_within(2 * budget - 1) == blocks_per_granule
        assert kv_cache.blocks_within(2 * budget) == 2 * blocks_per_granule
        assert kv_cache.blocks_within(kv_cache.size * 2) == config.num_blocks
    finally:
        kv_cache.free()


@requires_vmm_device
@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.BLNHC])
def test_committed_kv_cache_tensors_match_views(vmm, layout):
    """The connector-facing placements locate every block of every layer at
    the same bytes as the committed views, within storages of their size."""
    config, _ = _make_config(layout)
    device = DEVICE
    kv_cache = ExtensibleKVCache(config, device, layout)
    try:
        allocate_kv_cache(config, device, layout, allocate=kv_cache.allocate)
        committed = 5
        kv_cache.commit(committed)
        final = copy.copy(config)
        final.num_blocks = committed
        views = kv_cache.committed_views(final, layout)
        tensors = kv_cache.committed_kv_cache_tensors(final, layout, committed)
        assert views is not None
        assert {name for t in tensors for name in t.layers} == set(views)
        for tensor in tensors:
            assert isinstance(tensor, KVCacheTensor)
            # Consumers read any tensor's size as the whole allocation's.
            assert tensor.size == committed * kv_cache.bytes_per_block
            for layer_idx, name in enumerate(tensor.layers):
                view = views[name]
                storage = view.untyped_storage()
                layer_start = tensor.offset + layer_idx * tensor.layer_stride
                page_bytes = view[0].numel() * view.element_size()
                last_page_end = (
                    layer_start + (committed - 1) * tensor.block_stride + page_bytes
                )
                assert storage.nbytes() >= last_page_end
                assert storage.data_ptr() + layer_start == view.data_ptr()
                assert view.stride(0) * view.element_size() == tensor.block_stride
    finally:
        kv_cache.free()


@requires_vmm_device
def test_capture_gets_the_memory_warmup_committed(vmm, vllm_runner, monkeypatch):
    """Warmup's KV blocks are released before CUDA graph capture, so large
    graphs (e.g. encoder graphs) fit; the cache regrows after capture."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    committed_at_capture = []
    capture_model = GPUModelRunner.capture_model

    def recording_capture_model(self, *args, **kwargs):
        if self.extensible_kv_cache is not None:
            committed_at_capture.append(self.extensible_kv_cache.num_committed_blocks)
        return capture_model(self, *args, **kwargs)

    monkeypatch.setattr(GPUModelRunner, "capture_model", recording_capture_model)
    prompts = ["The capital of France is", "One, two, three,"]
    outputs = {}
    for extensible in (True, False):
        with vllm_runner(
            "Qwen/Qwen3-0.6B",
            max_model_len=256,
            enable_extensible_kv_cache=extensible,
            # The second engine starts in a process that still holds some of
            # the first's memory: leave headroom on small (e.g. MIG) devices.
            # TODO: drop once #67081 frees the first engine's compiled model.
            gpu_memory_utilization=0.5,
        ) as runner:
            outputs[extensible] = runner.generate_greedy(prompts, max_tokens=16)
            num_blocks = runner.llm.llm_engine.vllm_config.cache_config.num_gpu_blocks
            assert num_blocks > 1
    # Only the null block stays committed for capture.
    assert committed_at_capture == [1]
    assert outputs[True] == outputs[False]


@requires_vmm_device
def test_sizing_warmup_gets_the_memory_kernel_warmup_committed(
    vmm, vllm_runner, monkeypatch
):
    """warmup_kernels can commit nearly all the blocks warmup may commit (e.g.
    hybrid models' speculative Mamba blocks for max_num_seqs requests). They
    are released before the sizing steps, whose transients would otherwise not
    fit beside them; the steps write their KV to the null block, which is
    zeroed again for serving, and commit none."""
    from vllm.v1.worker import gpu_worker

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    committed = {}
    null_block_has_kv = []

    def record_null_block(kv_cache):
        null_block_has_kv.append(
            any(
                kv_cache.buffer.segment_view(i)[:stride].any().item()
                for i, stride in enumerate(kv_cache.segment_strides)
            )
        )

    warmup_kernels = gpu_worker.warmup_kernels
    run_kv_cache_sizing_warmup = gpu_worker.run_kv_cache_sizing_warmup
    extend_kv_cache = gpu_worker.extend_kv_cache

    def recording_warmup_kernels(model_runner, *args):
        warmup_kernels(model_runner, *args)
        kv_cache = model_runner.extensible_kv_cache
        committed["kernel warmup"] = kv_cache.num_committed_blocks

    def recording_sizing_warmup(model_runner, *args):
        kv_cache = model_runner.extensible_kv_cache
        committed["sizing warmup"] = kv_cache.num_committed_blocks
        run_kv_cache_sizing_warmup(model_runner, *args)
        committed["after sizing warmup"] = kv_cache.num_committed_blocks
        record_null_block(kv_cache)

    def recording_extend_kv_cache(model_runner, *args):
        extend_kv_cache(model_runner, *args)
        record_null_block(model_runner.extensible_kv_cache)

    monkeypatch.setattr(gpu_worker, "warmup_kernels", recording_warmup_kernels)
    monkeypatch.setattr(gpu_worker, "extend_kv_cache", recording_extend_kv_cache)
    monkeypatch.setattr(
        gpu_worker, "run_kv_cache_sizing_warmup", recording_sizing_warmup
    )
    with vllm_runner(
        "Qwen/Qwen3-0.6B",
        max_model_len=256,
        enable_extensible_kv_cache=True,
        # Without capture, nothing else releases warmup's blocks.
        enforce_eager=True,
    ):
        pass
    assert committed["kernel warmup"] > 1
    assert committed["sizing warmup"] == committed["after sizing warmup"] == 1
    assert null_block_has_kv == [True, False]


@requires_vmm_device
def test_adaptive_verification_profiles_against_the_final_cache(
    vmm, vllm_runner, monkeypatch
):
    """Capture releases warmup's KV blocks, so the step costs profiled there
    read a block or two from L2; the cost curves kept for serving are profiled
    again once the cache has its final size."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    committed_when_profiled = []
    profile = GPUModelRunner.profile_adaptive_verification

    def recording_profile(self):
        committed_when_profiled.append(self.extensible_kv_cache.num_committed_blocks)
        return profile(self)

    monkeypatch.setattr(
        GPUModelRunner, "profile_adaptive_verification", recording_profile
    )
    with vllm_runner(
        "Qwen/Qwen3.5-0.8B",
        max_model_len=1024,
        enable_chunked_prefill=True,
        enable_extensible_kv_cache=True,
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": 3,
            "enable_adaptive_verification": True,
        },
    ) as runner:
        num_blocks = runner.llm.llm_engine.vllm_config.cache_config.num_gpu_blocks
    assert committed_when_profiled == [1, num_blocks]


@requires_vmm_device
def test_drafter_capture_writes_kv_only_to_the_null_block(
    vmm, vllm_runner, monkeypatch
):
    """CUDA graph capture's dummy steps, the drafter's included, write KV only
    to the null block: with warmup's blocks unmapped, a write through the
    block-table rows warmup left behind faults."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    capture_model = GPUModelRunner.capture_model

    def capture_with_only_the_null_block(self, *args, **kwargs):
        self.extensible_kv_cache.commit(1, shrink=True)
        return capture_model(self, *args, **kwargs)

    monkeypatch.setattr(
        GPUModelRunner, "capture_model", capture_with_only_the_null_block
    )
    with vllm_runner(
        "Qwen/Qwen3.5-0.8B",
        max_model_len=1024,
        max_num_seqs=1,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        enable_extensible_kv_cache=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
    ) as runner:
        runner.generate_greedy(["The capital of France is"], max_tokens=16)


@requires_vmm_device
@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.BLNHC])
def test_va_ceiling_allows_commit_past_startup_size(vmm, layout):
    """Decoupling `max_kv_bytes` from the startup planned `num_blocks` reserves
    larger VA segments so commits can grow past startup capacity in place."""
    granule = _granule(layout)
    initial_blocks = 4
    grown_blocks = 16
    config, spec = _make_config(layout, num_blocks=initial_blocks)
    bytes_per_block = NUM_LAYERS * spec.page_size_bytes
    reserved_config = pad_kv_cache_segments(
        config,
        layout,
        granule,
        max_kv_bytes=grown_blocks * bytes_per_block,
    )
    kv_cache = ExtensibleKVCache(reserved_config, DEVICE, layout)
    try:
        assert kv_cache.capacity_blocks == grown_blocks
        assert kv_cache.max_kv_bytes == grown_blocks * bytes_per_block
        base_ptr = kv_cache.buffer.base_ptr
        views = allocate_kv_cache(
            reserved_config, DEVICE, layout, allocate=kv_cache.allocate
        )
        kv_cache.commit(initial_blocks)
        assert kv_cache.num_committed_blocks == initial_blocks
        for idx, view in enumerate(views.values()):
            view[:initial_blocks].fill_(float(idx + 1))
        torch.accelerator.synchronize()

        kv_cache.commit(grown_blocks)
        assert kv_cache.num_committed_blocks == grown_blocks
        assert kv_cache.buffer.base_ptr == base_ptr
        for idx, view in enumerate(views.values()):
            assert torch.all(view[:initial_blocks] == float(idx + 1))
            assert torch.count_nonzero(view[initial_blocks:grown_blocks]) == 0
    finally:
        kv_cache.free()


def _inspect_and_grow_extensible_kv_cache(worker):
    kv_cache = worker.model_runner.extensible_kv_cache
    assert kv_cache is not None
    base_ptr = kv_cache.buffer.base_ptr
    committed_before = kv_cache.num_committed_blocks
    capacity_blocks = kv_cache.capacity_blocks
    bytes_per_block = kv_cache.bytes_per_block
    max_kv_bytes = kv_cache.max_kv_bytes
    reserved_headroom_bytes = kv_cache.reserved_headroom_bytes
    grown_target = min(committed_before + 32, capacity_blocks)
    kv_cache.commit(grown_target)
    stride = kv_cache.segment_strides[0]
    tail = kv_cache.buffer.segment_view(0)[
        committed_before * stride : grown_target * stride
    ]
    tail_zeroed = int(torch.count_nonzero(tail).item()) == 0
    tail.fill_(7)
    tail_writable = bool(torch.all(tail == 7).item())
    tail.zero_()
    return (
        committed_before,
        kv_cache.num_committed_blocks,
        capacity_blocks,
        bytes_per_block,
        max_kv_bytes,
        reserved_headroom_bytes,
        base_ptr == kv_cache.buffer.base_ptr,
        tail_zeroed and tail_writable,
    )


@requires_vmm_device
@pytest.mark.parametrize(
    "sizing_kwargs",
    [
        dict(num_gpu_blocks_override=64),
        dict(kv_cache_memory_bytes=256 << 20),
        dict(gpu_memory_utilization=0.30),
    ],
    ids=["blocks_override", "memory_bytes", "low_gmu"],
)
def test_engine_decouples_va_ceiling_from_startup_commit(
    vmm, vllm_runner, enable_pickle, monkeypatch, sizing_kwargs
):
    """Manual KV sizes (`num_gpu_blocks_override`, `kv_cache_memory_bytes`) and
    low `gpu_memory_utilization` keep `ExtensibleKVCache` enabled by default,
    bound warmup commits to the startup budget, reserve device-wide VA capacity,
    and allow growing past the startup watermark with a stable base pointer and
    no CUDA graph recapture."""
    from vllm.v1.worker import gpu_worker

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    warmup_observations: list[tuple[int, int]] = []
    orig_warmup_kernels = gpu_worker.warmup_kernels

    def recording_warmup_kernels(model_runner, *args):
        orig_warmup_kernels(model_runner, *args)
        kv_cache = model_runner.extensible_kv_cache
        assert kv_cache is not None
        warmup_observations.append(
            (kv_cache.warmup_committable_blocks, kv_cache.num_committed_blocks)
        )

    monkeypatch.setattr(gpu_worker, "warmup_kernels", recording_warmup_kernels)
    prompts = ["The capital of France is", "One, two, three,"]
    with vllm_runner(
        "Qwen/Qwen3-0.6B",
        max_model_len=256,
        max_num_seqs=8,
        # Exercise warmup_kernels across manual and measured sizing alike
        # (VllmRunner disables JIT warmup by default).
        kernel_config={"enable_jit_warmup": True},
        **sizing_kwargs,
    ) as runner:
        cache_config = runner.llm.llm_engine.vllm_config.cache_config
        assert cache_config.enable_extensible_kv_cache is True
        expected_blocks = cache_config.num_gpu_blocks
        assert expected_blocks is not None
        if "num_gpu_blocks_override" in sizing_kwargs:
            assert expected_blocks == sizing_kwargs["num_gpu_blocks_override"]
        baseline = runner.generate_greedy(prompts, max_tokens=16)
        (
            (
                committed_before,
                committed_after,
                capacity_blocks,
                bytes_per_block,
                max_kv_bytes,
                reserved_headroom_bytes,
                base_ptr_stable,
                tail_ok,
            ),
        ) = runner.llm.collective_rpc(_inspect_and_grow_extensible_kv_cache)
        after_grow = runner.generate_greedy(prompts, max_tokens=16)

    assert len(warmup_observations) == 1
    warmup_cap_during_warmup, committed_during_warmup = warmup_observations[0]
    if "gpu_memory_utilization" in sizing_kwargs:
        assert warmup_cap_during_warmup < capacity_blocks
    else:
        assert warmup_cap_during_warmup <= expected_blocks
    assert committed_during_warmup <= warmup_cap_during_warmup
    assert committed_before == expected_blocks
    assert capacity_blocks > committed_before
    assert committed_after == committed_before + 32
    assert max_kv_bytes == capacity_blocks * bytes_per_block
    assert max_kv_bytes > committed_before * bytes_per_block
    assert reserved_headroom_bytes > 0
    assert base_ptr_stable
    assert tail_ok
    assert after_grow == baseline
