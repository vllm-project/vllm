# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import gc
from typing import TYPE_CHECKING

import pytest
import torch

import vllm.device_allocator.cumem as cumem
from vllm import LLM, SamplingParams
from vllm.device_allocator import get_mem_allocator_instance
from vllm.platforms import current_platform
from vllm.utils.torch_utils import PIN_MEMORY

from ....utils import create_new_process_for_each_test

if TYPE_CHECKING:
    from vllm.device_allocator.xpumem import XpuMemAllocator


DEVICE_TYPE = current_platform.device_type
OFFLOAD_TAGS = {1: {"weights", "runtime", "cudagraph"}, 2: {"runtime", "cudagraph"}}


def _get_allocator() -> cumem.CuMemAllocator | XpuMemAllocator:
    allocator = get_mem_allocator_instance()
    if isinstance(allocator, cumem.CuMemAllocator):
        return allocator

    from vllm.device_allocator.xpumem import XpuMemAllocator

    assert isinstance(allocator, XpuMemAllocator)
    return allocator


def mapped_usage(allocator) -> int:
    """Bytes the allocator still has mapped on the device.

    `torch.accelerator.get_memory_info()` is a device-wide `cudaMemGetInfo` /
    `hipMemGetInfo` query, so its delta also carries whatever else on the GPU
    allocates or frees while we measure. The allocator's own bookkeeping is
    process-local and exact.
    """
    return sum(
        data.handle[1]
        for data in allocator.pointer_to_data.values()
        if not data.is_asleep
    )


def host_cache_bytes() -> int:
    if not current_platform.is_cuda_alike():
        return 0
    return torch.cuda.host_memory_stats()["allocated_bytes.allocated"]


def cpu_backups(allocator, tags, pinned=PIN_MEMORY) -> dict[int, torch.Tensor]:
    backups = {
        ptr: data.cpu_backup_tensor
        for ptr, data in allocator.pointer_to_data.items()
        if data.cpu_backup_tensor is not None
    }
    assert backups.keys() == {
        ptr for ptr, data in allocator.pointer_to_data.items() if data.tag in tags
    }
    for ptr, backup in backups.items():
        assert backup.nbytes == allocator.pointer_to_data[ptr].handle[1]
        assert backup.is_pinned() == pinned
    return backups


def data_ptrs(backups: dict[int, torch.Tensor]) -> dict[int, int]:
    return {ptr: backup.data_ptr() for ptr, backup in backups.items()}


def assert_released(backups: dict[int, torch.Tensor]) -> None:
    assert backups
    if current_platform.is_cuda_alike():
        assert not any(backup.is_pinned() for backup in backups.values())


def backup_state(worker) -> tuple[dict[int, tuple], int]:
    allocator = _get_allocator()
    state = {}
    for ptr, data in allocator.pointer_to_data.items():
        backup = data.cpu_backup_tensor
        state[ptr] = (data.tag, data.handle[1], None, 0, False)
        if backup is not None:
            state[ptr] = (
                data.tag,
                data.handle[1],
                backup.data_ptr(),
                backup.nbytes,
                backup.is_pinned(),
            )
    return state, host_cache_bytes()


def sleep_and_check_backups(llm, level: int) -> dict[int, tuple]:
    host_before = llm.collective_rpc(backup_state)[0][1]
    llm.sleep(level=level)
    state, host_after = llm.collective_rpc(backup_state)[0]
    assert host_after == host_before
    for tag, size, backup_ptr, backup_bytes, pinned in state.values():
        # Level 2 keeps the weights allocations holding more than parameters.
        if tag in OFFLOAD_TAGS[level] or (tag == "weights" and backup_ptr is not None):
            assert backup_ptr is not None
            assert (backup_bytes, pinned) == (size, PIN_MEMORY)
        else:
            assert backup_ptr is None
    weights_backed_up = [s[2] is not None for s in state.values() if s[0] == "weights"]
    assert weights_backed_up and (level == 1 or not all(weights_backed_up))
    return {ptr: s for ptr, s in state.items() if s[2] is not None}


def _wake_up_with_poisoned_mappings(allocator, byte_value: int = 0xA5) -> None:
    """Wake discarded allocations with deterministic nonzero contents."""
    original_create_and_map = cumem.CuMemAllocator._create_and_map

    def create_and_map_with_poison(handle) -> None:
        original_create_and_map(handle)
        _, size, ptr, _ = handle
        cumem.libcudart.cudaMemset(ptr, byte_value, size)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            cumem.CuMemAllocator,
            "_create_and_map",
            staticmethod(create_and_map_with_poison),
        )
        allocator.wake_up()


@create_new_process_for_each_test("fork" if current_platform.is_cuda() else "spawn")
def test_python_error():
    """Test if Python error occurs when there's low-level
    error happening from the C++ side.
    """
    allocator = _get_allocator()
    total_bytes = torch.accelerator.get_memory_info()[1]
    alloc_bytes = int(total_bytes * 0.7)
    tensors = []
    with allocator.use_memory_pool():
        # allocate 70% of the total memory
        x = torch.empty(alloc_bytes, dtype=torch.uint8, device=DEVICE_TYPE)
        tensors.append(x)
    # release the memory
    allocator.sleep(offload_tags=())

    # allocate more memory than the total memory
    y = torch.empty(alloc_bytes, dtype=torch.uint8, device=DEVICE_TYPE)
    tensors.append(y)
    with pytest.raises(RuntimeError):
        # when the allocator is woken up, it should raise an error
        # because we don't have enough memory
        allocator.wake_up()


@pytest.mark.parametrize(
    "alloc_error,mlock_result,host_page_tables",
    [(0, 0, True), (0, -1, True), (1, 0, True), (0, -1, False)],
    ids=["pinned", "mlock-fails", "alloc-fails", "no-ats"],
)
@create_new_process_for_each_test("fork" if current_platform.is_cuda() else "spawn")
@pytest.mark.skipif(
    current_platform.is_xpu(), reason="Requires CUDA host allocation APIs"
)
def test_basic_cumem(alloc_error, mlock_result, host_page_tables, monkeypatch):
    # some tensors from default memory pool
    shape = (1024, 1024)
    x = torch.empty(shape, device=DEVICE_TYPE)
    x.zero_()

    # some tensors from custom memory pool
    allocator = _get_allocator()
    with allocator.use_memory_pool():
        # custom memory pool
        y = torch.empty(shape, device=DEVICE_TYPE)
        y.zero_()
        y += 1
        z = torch.empty(shape, device=DEVICE_TYPE)
        z.zero_()
        z += 2

    # they can be used together
    output = x + y + z
    assert torch.allclose(output, torch.ones_like(output) * 3)

    # Track the allocator's own mapped bytes, not device-wide free memory.
    mapped_bytes = mapped_usage(allocator)
    assert mapped_bytes >= y.nbytes + z.nbytes

    empty_cache_calls = []
    original_empty_cache = torch.accelerator.empty_cache

    def record_empty_cache():
        empty_cache_calls.append(True)
        return original_empty_cache()

    monkeypatch.setattr(torch.accelerator, "empty_cache", record_empty_cache)
    if alloc_error:
        monkeypatch.setattr(
            cumem.libcudart, "cudaHostAlloc", lambda *args: (0, alloc_error)
        )
    freed = []
    original_free_host = cumem.libcudart.cudaFreeHost

    def record_free_host(ptr):
        freed.append(ptr)
        return original_free_host(ptr)

    monkeypatch.setattr(cumem.libcudart, "cudaFreeHost", record_free_host)
    warnings = []
    monkeypatch.setattr(
        cumem.logger, "warning_once", lambda msg, *args: warnings.append(msg % args)
    )
    locked = []

    def record_mlock(ptr, size):
        locked.append(ptr)
        return mlock_result

    monkeypatch.setattr(cumem, "_libc_mlock", lambda: record_mlock)
    monkeypatch.setattr(
        cumem.CuMemAllocator,
        "_uses_host_page_tables",
        staticmethod(lambda device: host_page_tables),
    )
    pinned = PIN_MEMORY and not alloc_error
    lock = pinned and host_page_tables
    backup_ptrs = None
    for _ in range(3):
        host_before = host_cache_bytes()
        empty_cache_calls.clear()
        allocator.sleep()
        assert len(empty_cache_calls) == 1
        assert mapped_usage(allocator) == 0
        assert host_cache_bytes() == host_before
        backups = cpu_backups(allocator, {"default"}, pinned)
        assert backup_ptrs in (None, data_ptrs(backups))
        backup_ptrs = data_ptrs(backups)
        allocator.wake_up()
        assert mapped_usage(allocator) == mapped_bytes
        assert data_ptrs(cpu_backups(allocator, {"default"}, pinned)) == backup_ptrs

        # they can be used together
        output = x + y + z
        assert torch.allclose(output, torch.ones_like(output) * 3)
        y.add_(1)
        z.sub_(1)

    # Freeing a cuMem allocation synchronizes its device through the accelerator.
    sync_devices = []
    original_synchronize = torch.accelerator.synchronize

    def record_synchronize(device=None):
        sync_devices.append(device)
        return original_synchronize(device)

    monkeypatch.setattr(torch.accelerator, "synchronize", record_synchronize)
    with allocator.use_memory_pool("free-test"):
        temp = torch.full((4 << 20,), 7, dtype=torch.uint8, device=DEVICE_TYPE)
    allocator.sleep(offload_tags="free-test")
    # A freed address can back the next backup, so check release via cudaFreeHost.
    temp_backups = cpu_backups(allocator, {"free-test"}, pinned)
    allocator.wake_up()
    assert torch.equal(temp, torch.full_like(temp, 7))
    device_index = torch.accelerator.current_device_index()
    del temp
    gc.collect()
    # Re-entering the tag trims the freed block and runs the free callback.
    with allocator.use_memory_pool("free-test"):
        pass
    assert device_index is not None
    assert device_index in sync_devices
    assert not cpu_backups(allocator, set())
    assert backup_ptrs is not None
    released = [*backup_ptrs.values(), *data_ptrs(temp_backups).values()]
    assert sorted(freed) == (sorted(released) if pinned else [])
    # Each backup is locked once, when created, and only with host page tables.
    assert sorted(locked) == (sorted(released) if lock else [])
    assert bool(warnings) == bool(PIN_MEMORY and alloc_error or lock and mlock_result)
    expected_warning = "pageable" if alloc_error else "mlock"
    assert all(expected_warning in warning for warning in warnings)


@pytest.mark.parametrize("full_sleep", [0, 1, 2], ids=["kv-only", "sleep-1", "sleep-2"])
@create_new_process_for_each_test("fork" if current_platform.is_cuda() else "spawn")
def test_release_kv_cache_memory_preserves_generation(full_sleep, monkeypatch):
    """Rejected release and KV-only/full sleep cycles preserve greedy tokens."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    kv_cache_memory_bytes = 256 * 1024 * 1024
    llm = LLM(
        "Qwen/Qwen3-0.6B",
        enable_sleep_mode=True,
        enforce_eager=True,
        kv_cache_memory_bytes=kv_cache_memory_bytes,
        max_model_len=1024,
        max_num_seqs=4,
        gpu_memory_utilization=0.05,
    )
    prompt = "How are you?"
    sampling_params = SamplingParams(temperature=0, max_tokens=10)
    expected = llm.generate(prompt, sampling_params)[0].outputs[0].token_ids

    def get_mapped_bytes_by_tag(worker):
        allocator = _get_allocator()
        mapped_bytes = mapped_usage(allocator)
        kv_cache_bytes = sum(
            data.handle[1]
            for data in allocator.pointer_to_data.values()
            if data.tag == "kv_cache" and not data.is_asleep
        )
        return mapped_bytes, kv_cache_bytes

    mapped_before, kv_cache_before = llm.collective_rpc(get_mapped_bytes_by_tag)[0]
    # Utility RPC transports the engine error as a plain Exception.
    with pytest.raises(Exception, match="requires a completed pause"):
        llm.release_kv_cache_memory()
    assert llm.collective_rpc(get_mapped_bytes_by_tag)[0][0] == mapped_before
    assert not llm.llm_engine.is_sleeping()
    assert llm.generate(prompt, sampling_params)[0].outputs[0].token_ids == expected

    backups = None
    for _ in range(3):
        llm.sleep(level=0)
        llm.release_kv_cache_memory()
        mapped_after, kv_cache_after = llm.collective_rpc(get_mapped_bytes_by_tag)[0]
        assert kv_cache_before > 0
        assert kv_cache_after == 0
        assert mapped_before - mapped_after >= kv_cache_before
        assert mapped_after > 0
        assert llm.llm_engine.is_sleeping()

        if full_sleep:
            cycle_backups = sleep_and_check_backups(llm, full_sleep)
            assert backups in (None, cycle_backups)
            backups = cycle_backups
            assert llm.collective_rpc(get_mapped_bytes_by_tag)[0][0] == 0
        llm.wake_up(tags=None if full_sleep else ["kv_cache"])
        if full_sleep == 2:
            llm.collective_rpc("reload_weights")
        if full_sleep:
            assert backups is not None
            state = llm.collective_rpc(backup_state)[0][0]
            assert {ptr: state[ptr] for ptr in backups} == backups
        assert llm.collective_rpc(get_mapped_bytes_by_tag)[0][0] == mapped_before
        assert not llm.llm_engine.is_sleeping()
        actual = llm.generate(prompt, sampling_params)[0].outputs[0].token_ids
        assert actual == expected


@pytest.mark.parametrize("first_level", [1, 2])
@pytest.mark.parametrize("second_level", [1, 2])
@create_new_process_for_each_test("fork" if current_platform.is_cuda() else "spawn")
def test_sleep_with_only_weights_asleep(first_level, second_level, monkeypatch):
    """Repeated sleep after KV-only wake preserves mappings and recoverability."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    llm = LLM(
        "Qwen/Qwen3-0.6B",
        enable_sleep_mode=True,
        enforce_eager=True,
        kv_cache_memory_bytes=256 * 1024 * 1024,
        max_model_len=1024,
        max_num_seqs=4,
        gpu_memory_utilization=0.05,
    )
    prompt = "How are you?"
    sampling_params = SamplingParams(temperature=0, max_tokens=10)
    expected = llm.generate(prompt, sampling_params)[0].outputs[0].token_ids

    def get_mapped_bytes(worker):
        return mapped_usage(_get_allocator())

    backups_by_level: dict[int, dict[int, tuple]] = {}
    for level, other_level in (
        (first_level, second_level),
        (second_level, first_level),
    ):
        backups = sleep_and_check_backups(llm, level)
        assert backups_by_level.setdefault(level, backups) == backups
        llm.wake_up(tags=["kv_cache"])
        mapped_before = llm.collective_rpc(get_mapped_bytes)[0]
        assert mapped_before > 0
        llm.sleep(level=other_level)
        assert llm.collective_rpc(get_mapped_bytes)[0] == mapped_before
        state = llm.collective_rpc(backup_state)[0][0]
        assert {ptr: s for ptr, s in state.items() if s[2] is not None} == backups
        llm.wake_up(tags=["weights"])
        if level == 2:
            llm.collective_rpc("reload_weights")
        assert not llm.llm_engine.is_sleeping()
        actual = llm.generate(prompt, sampling_params)[0].outputs[0].token_ids
        assert actual == expected


@create_new_process_for_each_test("fork" if current_platform.is_cuda() else "spawn")
def test_discard_tags():
    """Test that discard(tags) selectively frees GPU memory for specific
    tags while keeping other tags mapped and usable."""
    allocator = _get_allocator()

    with allocator.use_memory_pool("weights"):
        weights = torch.ones(1024, 1024, device=DEVICE_TYPE)

    with allocator.use_memory_pool("kv_cache"):
        kv = torch.ones(512, 512, device=DEVICE_TYPE)

    mapped_bytes = mapped_usage(allocator)
    allocator.sleep(offload_tags=("weights", "kv_cache"))
    allocator.wake_up()
    assert torch.equal(kv, torch.ones_like(kv))
    backups = cpu_backups(allocator, {"weights", "kv_cache"})
    kv_backups = {
        ptr: backup
        for ptr, backup in backups.items()
        if allocator.pointer_to_data[ptr].tag == "kv_cache"
    }

    # Discard kv_cache only — weights should remain valid
    allocator.discard("kv_cache")
    assert_released(kv_backups)
    weight_ptrs = data_ptrs(cpu_backups(allocator, {"weights"}))
    assert weight_ptrs.items() <= data_ptrs(backups).items()

    mapped_bytes_after_discard = mapped_usage(allocator)
    assert mapped_bytes - mapped_bytes_after_discard >= kv.nbytes
    assert mapped_bytes_after_discard >= weights.nbytes

    # Weights are still usable
    assert torch.allclose(weights, torch.ones_like(weights))

    # Wake up and verify kv_cache is remapped; discarded contents are undefined.
    allocator.wake_up()
    assert kv.shape == (512, 512)
    assert data_ptrs(cpu_backups(allocator, {"weights"})) == weight_ptrs

    # Full sleep/wake cycle still works after discard
    weights.fill_(2)
    allocator.sleep(offload_tags="weights")
    assert data_ptrs(cpu_backups(allocator, {"weights"})) == weight_ptrs
    allocator.wake_up()
    assert torch.equal(weights, torch.full_like(weights, 2))


@pytest.mark.parametrize("tag", ["workspace", None], ids=["workspace", "default"])
@create_new_process_for_each_test("fork" if current_platform.is_cuda() else "spawn")
def test_selective_wake_restores_internal_tags(tag):
    """A selective wake defers only weights/kv_cache; other tags always wake."""
    allocator = _get_allocator()
    with allocator.use_memory_pool(tag):
        internal = torch.empty(16 << 20, dtype=torch.uint8, device=DEVICE_TYPE)
    with allocator.use_memory_pool("kv_cache"):
        kv = torch.empty(32 << 20, dtype=torch.uint8, device=DEVICE_TYPE)

    allocator.sleep(offload_tags=())
    assert mapped_usage(allocator) == 0

    allocator.wake_up(tags=["weights"])
    assert mapped_usage(allocator) == internal.nbytes
    allocator.wake_up(tags=["kv_cache"])
    assert mapped_usage(allocator) == internal.nbytes + kv.nbytes


@create_new_process_for_each_test("fork" if current_platform.is_cuda() else "spawn")
@pytest.mark.skipif(current_platform.is_xpu(), reason="Uses the CuMem allocator")
def test_workspace_scratch_discarded_on_sleep():
    """Workspace scratch lives in the sleep-mode pool: sleep discards it, any
    (selective) wake remaps it at the same address so captured graphs replay,
    and a buffer outgrown by a resize stays usable until it is released."""
    from vllm.device_allocator.sleep_mode_backend import CuMemBackend
    from vllm.v1.worker.workspace import WorkspaceManager

    allocator = _get_allocator()
    manager = WorkspaceManager(
        torch.device(DEVICE_TYPE),
        alloc_context=lambda: allocator.use_memory_pool("workspace"),
    )
    (small,) = manager.get_simultaneous(((32 << 20,), torch.uint8))
    # Resize while a view of the old buffer is alive: the tag is re-entered.
    (scratch,) = manager.get_simultaneous(((64 << 20,), torch.uint8))
    assert len(allocator.allocator_and_pools["workspace"]) == 2
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        scratch.add_(1)

    backend = CuMemBackend()
    backend.suspend()
    assert mapped_usage(allocator) == 0
    # Discarded, not copied.
    assert all(
        d.tag == "workspace" and d.cpu_backup_tensor is None
        for d in allocator.pointer_to_data.values()
    )

    backend.resume(tags=["kv_cache"])
    assert mapped_usage(allocator) == small.nbytes + scratch.nbytes
    scratch.zero_()
    graph.replay()
    assert int(scratch.sum()) == scratch.numel()
    small.fill_(1)

    # The next resize releases the outgrown buffer; wake does not remap it.
    del small
    (big,) = manager.get_simultaneous(((128 << 20,), torch.uint8))
    assert mapped_usage(allocator) == scratch.nbytes + big.nbytes
    backend.suspend()
    backend.resume(tags=["weights"])
    assert mapped_usage(allocator) == scratch.nbytes + big.nbytes


@pytest.mark.parametrize("free_x_early", [True, False], ids=["x-freed", "x-alive"])
@create_new_process_for_each_test("fork" if current_platform.is_cuda() else "spawn")
@pytest.mark.skipif(current_platform.is_xpu(), reason="Uses the CuMem allocator")
def test_reentered_tag(free_x_early):
    """Enter a tag twice (two workspace ubatches): freeing X returns its memory
    by the next entry, without touching Y or breaking sleep/wake."""
    allocator = _get_allocator()
    nbytes = 64 << 20
    with allocator.use_memory_pool("t"):
        xs = [torch.empty(nbytes, dtype=torch.uint8, device=DEVICE_TYPE)]
        if free_x_early:
            xs.clear()
    with allocator.use_memory_pool("t"):
        y = torch.empty(nbytes, dtype=torch.uint8, device=DEVICE_TYPE)
    xs.clear()
    gc.collect()
    with allocator.use_memory_pool("t"):
        pass
    assert mapped_usage(allocator) == nbytes
    y.fill_(1)
    allocator.sleep(offload_tags="t")
    allocator.wake_up()
    assert int(y.sum()) == y.numel()
    backups = cpu_backups(allocator, {"t"})
    del y
    gc.collect()
    with allocator.use_memory_pool("t"):
        pass
    assert not allocator.pointer_to_data
    assert_released(backups)
    allocator.release_pools()


@create_new_process_for_each_test("fork" if current_platform.is_cuda() else "spawn")
@pytest.mark.skipif(current_platform.is_xpu(), reason="Uses the CuMem allocator")
def test_runtime_state_survives_sleep():
    """What the model runner allocates while the worker builds it (e.g. a
    drafter's buffers) is runtime state: offloaded and restored by the first
    selective wake; a nested kv_cache pool keeps its own tag."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from vllm.device_allocator.sleep_mode_backend import CuMemBackend
    from vllm.v1.worker import gpu_worker

    allocator = _get_allocator()
    built = {}

    def make_runner():
        built["state"] = torch.arange(1 << 20, device=DEVICE_TYPE)
        with allocator.use_memory_pool("kv_cache"):
            built["kv"] = torch.zeros(1 << 20, device=DEVICE_TYPE)
        return SimpleNamespace()

    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(enable_dbo=False),
            model_config=SimpleNamespace(enable_cumem_allocator=True),
            speculative_config=None,
        ),
        device=torch.device(DEVICE_TYPE, torch.accelerator.current_device_index()),
        rank=1,
        _make_model_runner=make_runner,
    )
    worker._maybe_get_memory_pool_context = lambda tag: (
        gpu_worker.Worker._maybe_get_memory_pool_context(worker, tag)
    )
    with patch.object(gpu_worker, "init_workspace_manager"):
        gpu_worker.Worker._init_workspace_and_model_runner(worker)
    state, kv = built["state"], built["kv"]
    assert {d.tag for d in allocator.pointer_to_data.values()} == {
        "runtime",
        "kv_cache",
    }

    backend = CuMemBackend()
    host_before = host_cache_bytes()
    backend.suspend()
    assert mapped_usage(allocator) == 0
    assert host_cache_bytes() == host_before
    backups = cpu_backups(allocator, {"runtime"})

    backend.resume(tags=["weights"])
    assert data_ptrs(cpu_backups(allocator, {"runtime"})) == data_ptrs(backups)
    assert torch.equal(state, torch.arange(1 << 20, device=DEVICE_TYPE))
    backend.resume(tags=["kv_cache"])
    kv.fill_(1)
    assert int(kv.sum()) == kv.numel()


@create_new_process_for_each_test("fork" if current_platform.is_cuda() else "spawn")
def test_level2_keeps_what_the_update_does_not_rewrite():
    """Only allocations holding nothing but discardable tensors are discarded."""
    from vllm.device_allocator.sleep_mode_backend import CuMemBackend

    allocator = _get_allocator()
    with allocator.use_memory_pool("weights"):
        weight = torch.zeros(32 << 20, dtype=torch.uint8, device=DEVICE_TYPE)
        small_weight = torch.zeros(4096, dtype=torch.uint8, device=DEVICE_TYPE)
        table = torch.arange(4096, device=DEVICE_TYPE)

    # ``weight`` has its own allocation; ``table`` shares one with ``small_weight``.
    weight_data = allocator.pointer_to_data[weight.data_ptr()]
    backend = CuMemBackend()
    backend.suspend({weight.data_ptr(), small_weight.data_ptr()})
    assert mapped_usage(allocator) == 0
    assert weight_data.cpu_backup_tensor is None
    assert any(
        d.cpu_backup_tensor is not None for d in allocator.pointer_to_data.values()
    )

    backend.resume(tags=["weights"])
    assert torch.equal(table, torch.arange(4096, device=DEVICE_TYPE))


@create_new_process_for_each_test("fork" if current_platform.is_cuda() else "spawn")
@pytest.mark.skipif(current_platform.is_xpu(), reason="Uses the CuMem allocator")
def test_level2_discards_ordinary_tensor_with_weights_tag():
    """Discarded weights-tag memory is remapped; ROCm zeroes it over stale pages."""
    allocator = _get_allocator()

    with allocator.use_memory_pool("weights"):
        fake_weight = torch.full((4096,), 0x44, dtype=torch.uint8, device=DEVICE_TYPE)
        ordinary_tensor = torch.full(
            (4096,), 0x55, dtype=torch.uint8, device=DEVICE_TYPE
        )

    pointers = (fake_weight.data_ptr(), ordinary_tensor.data_ptr())
    allocator.sleep(offload_tags="weights")
    allocator.wake_up()
    assert torch.all(fake_weight == 0x44)
    backups = cpu_backups(allocator, {"weights"})
    allocator.sleep(offload_tags=())
    assert_released(backups)
    assert not cpu_backups(allocator, set())
    _wake_up_with_poisoned_mappings(allocator)
    torch.accelerator.synchronize()

    assert (fake_weight.data_ptr(), ordinary_tensor.data_ptr()) == pointers
    expected = 0 if current_platform.is_rocm() else 0xA5
    assert torch.all(fake_weight == expected)
    assert torch.all(ordinary_tensor == expected)


@create_new_process_for_each_test("fork" if current_platform.is_cuda() else "spawn")
@pytest.mark.skipif(current_platform.is_xpu(), reason="CUDA graph not supported on XPU")
def test_cumem_with_cudagraph():
    allocator = _get_allocator()
    with allocator.use_memory_pool():
        weight = torch.eye(1024, device=DEVICE_TYPE)
    with allocator.use_memory_pool(tag="discard"):
        cache = torch.empty(1024, 1024, device=DEVICE_TYPE)

    def model(x):
        out = x @ weight
        cache[: out.size(0)].copy_(out)
        return out + 1

    x = torch.empty(128, 1024, device=DEVICE_TYPE)

    # warmup
    model(x)

    # capture cudagraph
    model_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(model_graph):
        y = model(x)

    mapped_bytes = mapped_usage(allocator)
    assert mapped_bytes >= weight.nbytes + cache.nbytes
    allocator.sleep()
    assert mapped_usage(allocator) == 0
    allocator.wake_up()
    assert mapped_usage(allocator) == mapped_bytes

    # after waking up, the content in the weight tensor
    # should be restored, but the content in the cache tensor
    # should be discarded

    # this operation is also compatible with cudagraph

    x.random_()
    model_graph.replay()

    # cache content is as expected
    assert torch.allclose(x, cache[: x.size(0)])

    # output content is as expected
    assert torch.allclose(y, x + 1)


@pytest.mark.parametrize("level", [1, 2], ids=["sleep-1", "sleep-2"])
@create_new_process_for_each_test("fork" if current_platform.is_cuda() else "spawn")
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="cuMem CUDA graph pool"
)
def test_cudagraph_pool_sleep(level):
    """Sleep releases graph scratch, backs up live and freed runtime allocations."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    import vllm.distributed.device_communicators.pynccl_allocator as nccl_alloc
    from vllm.compilation.cudagraph_pool import (
        capture_outside_cumem_pool,
        capture_pool,
    )
    from vllm.device_allocator.sleep_mode_backend import CuMemBackend

    allocator = _get_allocator()
    on, off = (SimpleNamespace(use_cumem_cudagraph_pool=v) for v in (True, False))
    handle = current_platform.graph_pool_handle()
    for cfg, ctx in ((off, nullcontext()), (on, capture_outside_cumem_pool())):
        with ctx, capture_pool(handle, cfg) as used:
            assert used == handle and allocator.current_tag != "cudagraph"
    with allocator.use_memory_pool("weights"):
        # 16 MiB: each tensor gets its own allocation.
        weight = torch.full((4 << 20,), 2.0, device=DEVICE_TYPE)
    with allocator.use_memory_pool("runtime"):
        freed = torch.empty_like(weight)
    freed_ptr = freed.data_ptr()
    del freed  # Freed after the pool context: its allocation stays mapped.
    x = torch.ones_like(weight)

    def capture() -> list:
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        with (
            capture_pool(handle, on) as pool,
            torch.cuda.graph(graph, pool=pool, stream=stream),
        ):
            assert nccl_alloc._graph_pool_id == pool != handle
            const = torch.empty_like(x)  # Never written by replay: needs a backup.
            y = x * weight + const
        return [graph, y, const.fill_(3.0)]

    def graph_pool() -> dict[int, int]:
        data = allocator.pointer_to_data.items()
        return {
            p: d.handle[1] for p, d in data if d.tag == "cudagraph" and not d.is_asleep
        }

    held, backend = capture(), CuMemBackend()
    mapped = graph_pool()
    live = {t.data_ptr() for t in held[1:]}
    backend.suspend({weight.data_ptr()} if level == 2 else ())
    data = {p: d for p, d in allocator.pointer_to_data.items() if d.tag == "cudagraph"}
    holds_live = {
        p: any(p <= t < p + d.handle[1] for t in live) for p, d in data.items()
    }
    assert {p: d.cpu_backup_tensor is not None for p, d in data.items()} == holds_live
    assert not all(holds_live.values())  # x * weight was scratch: released.
    assert allocator.pointer_to_data[freed_ptr].cpu_backup_tensor is not None
    backend.resume(tags=["kv_cache"])
    assert graph_pool() == mapped
    backend.resume(tags=["weights"])
    weight.fill_(2.0)  # Level 2 discards weights; emulate the reload.
    held[0].replay()
    assert torch.equal(held[1], torch.full_like(x, 5.0))


def _patch_wake_copy_failure(
    monkeypatch: pytest.MonkeyPatch,
    allocator: cumem.CuMemAllocator | XpuMemAllocator,
    fail_on_call: int = 2,
) -> tuple[list[int], str]:
    calls = [0]
    if isinstance(allocator, cumem.CuMemAllocator):
        real_copy = cumem.libcudart.cudaMemcpy

        def flaky_copy(dst, src, count):
            calls[0] += 1
            # NULL dst triggers a real non-sticky cudart/HIP error.
            return real_copy(0 if calls[0] == fail_on_call else dst, src, count)

        monkeypatch.setattr(cumem.libcudart, "cudaMemcpy", flaky_copy)
        return calls, "CUDART error"

    import vllm.device_allocator.xpumem as xpumem

    real_xpu_copy = xpumem._xpu_memcpy_sync

    def flaky_xpu_copy(*args):
        calls[0] += 1
        if calls[0] == fail_on_call:
            raise RuntimeError("injected xpu copy failure")
        return real_xpu_copy(*args)

    monkeypatch.setattr(xpumem, "_xpu_memcpy_sync", flaky_xpu_copy)
    return calls, "injected xpu copy failure"


@create_new_process_for_each_test("fork" if current_platform.is_cuda() else "spawn")
def test_wake_up_retries_host_backup_after_copy_failure():
    """Failed wake_up retries only the failed copy, clears non-sticky runtime
    errors, and preserves host backup if sleep() runs before retrying."""
    allocator = _get_allocator()
    expected1 = torch.arange(1024, dtype=torch.int32, device=DEVICE_TYPE)
    expected2 = expected1 + 1
    # Two pools guarantee two distinct VMM allocations across CUDA/ROCm/XPU.
    with allocator.use_memory_pool(tag="weights"):
        w1 = expected1.clone()
    with allocator.use_memory_pool(tag="weights"):
        w2 = expected2.clone()

    allocator.sleep(offload_tags=("weights",))
    data1 = allocator.pointer_to_data[w1.data_ptr()]
    data2 = allocator.pointer_to_data[w2.data_ptr()]
    assert data1 is not data2
    backup1, backup2 = data1.cpu_backup_tensor, data2.cpu_backup_tensor
    assert backup1 is not None and backup2 is not None
    assert data1.is_asleep and data2.is_asleep

    # Case 1: fail -> retry wake_up skips w1, restores w2, leaves runtime clean.
    with pytest.MonkeyPatch.context() as monkeypatch:
        calls, error_match = _patch_wake_copy_failure(monkeypatch, allocator)
        with pytest.raises(RuntimeError, match=error_match):
            allocator.wake_up()

        assert calls[0] == 2
        assert not data1.is_asleep and not data2.is_asleep
        assert data1.cpu_backup_tensor is backup1 and data2.cpu_backup_tensor is backup2

        allocator.wake_up()
        assert calls[0] == 3
        assert not data1.is_asleep and not data2.is_asleep
        assert torch.equal(w1, expected1) and torch.equal(w2, expected2)
        assert torch.equal(w2 + 1, expected2 + 1)

    # Case 2: fail -> overwrite un-restored device memory -> sleep -> wake_up
    # preserves the reusable host backup without overwriting it from device memory.
    allocator.sleep(offload_tags=("weights",))
    assert data1.cpu_backup_tensor is backup1 and data2.cpu_backup_tensor is backup2
    with pytest.MonkeyPatch.context() as monkeypatch:
        _, error_match = _patch_wake_copy_failure(monkeypatch, allocator)
        with pytest.raises(RuntimeError, match=error_match):
            allocator.wake_up()

    w2.fill_(-1)
    torch.accelerator.synchronize()
    allocator.sleep(offload_tags=("weights",))
    assert data1.is_asleep and data2.is_asleep
    assert data1.cpu_backup_tensor is backup1 and data2.cpu_backup_tensor is backup2

    allocator.wake_up()
    assert not data1.is_asleep and not data2.is_asleep
    assert torch.equal(w1, expected1) and torch.equal(w2, expected2)


@pytest.mark.parametrize("reuse", [False, True], ids=["copy", "reuse"])
@create_new_process_for_each_test("fork" if current_platform.is_cuda() else "spawn")
@pytest.mark.skipif(current_platform.is_xpu(), reason="Uses the CuMem allocator")
def test_reuse_cpu_backup(reuse, monkeypatch):
    """With `reuse_cpu_backup_tags`, a sleep after a wake-up skips the
    device-to-host copy of allocations whose backup is still valid. Other tags
    are always copied. Invalidating the backups makes the next sleep copy
    again; a write that is not followed by an invalidation is lost on the next
    sleep/wake-up, which is why the option is opt-in."""
    allocator = _get_allocator()
    n = 1 << 20
    with allocator.use_memory_pool("weights"):
        x = torch.arange(n, device=DEVICE_TYPE, dtype=torch.int32)
    with allocator.use_memory_pool("runtime"):
        y = torch.arange(n, device=DEVICE_TYPE, dtype=torch.int32)
    expected = torch.arange(n, device=DEVICE_TYPE, dtype=torch.int32)
    size = {
        tag: sum(
            d.handle[1] for d in allocator.pointer_to_data.values() if d.tag == tag
        )
        for tag in ("weights", "runtime")
    }
    assert size["weights"] > 0 and size["runtime"] > 0

    copied: list[int] = []
    original_copy = cumem.CuMemAllocator._copy

    def counting_copy(src_ptr: int, dst_ptr: int, nbytes: int) -> None:
        copied.append(nbytes)
        original_copy(src_ptr, dst_ptr, nbytes)

    monkeypatch.setattr(cumem.CuMemAllocator, "_copy", staticmethod(counting_copy))
    allocator.reuse_cpu_backup_tags = ("weights",) if reuse else ()

    def sleep_copied_bytes() -> int:
        copied.clear()
        allocator.sleep(offload_tags=("weights", "runtime"))
        return sum(copied)

    both = size["weights"] + size["runtime"]
    # The first sleep has no backup to reuse.
    assert sleep_copied_bytes() == both
    allocator.wake_up()
    assert torch.equal(x, expected) and torch.equal(y, expected)

    # Unchanged weights: their backup is reused, the runtime state is copied.
    assert sleep_copied_bytes() == (size["runtime"] if reuse else both)
    allocator.wake_up()
    assert torch.equal(x, expected) and torch.equal(y, expected)

    # A weight write followed by an invalidation (as reload_weights does).
    x.add_(1)
    allocator.invalidate_cpu_backups(("weights",))
    assert sleep_copied_bytes() == both
    allocator.wake_up()
    assert torch.equal(x, expected + 1)

    # Without an invalidation, a reused backup restores the previous contents.
    x.add_(1)
    sleep_copied_bytes()
    allocator.wake_up()
    assert torch.equal(x, expected + (1 if reuse else 2))

    # Discarding an allocation drops its backup and its validity.
    allocator.discard(("weights",))
    assert all(
        d.cpu_backup_tensor is None and not d.cpu_backup_valid
        for d in allocator.pointer_to_data.values()
        if d.tag == "weights"
    )
    allocator.wake_up()
