# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
import json
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from tests.utils import create_new_process_for_each_test
from vllm import LLM
from vllm.config import ParallelConfig
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.platforms import current_platform
from vllm.utils.mem_constants import GiB_bytes
from vllm.v1.worker import gpu_worker, startup_plan
from vllm.v1.worker.gpu_worker import maybe_rocm_profiling_fallback
from vllm.v1.worker.startup_plan import (
    maybe_apply_startup_plan,
    maybe_save_startup_plan,
)


def test_gpu_worker_requires_triton(monkeypatch):
    monkeypatch.setattr(gpu_worker, "HAS_TRITON", False)
    monkeypatch.setattr(
        gpu_worker.current_platform, "uses_standalone_cpu_model_runner", lambda: False
    )
    config = SimpleNamespace()
    with pytest.raises(ValueError, match="model runner requires Triton"):
        gpu_worker.Worker(
            config,
            local_rank=0,
            rank=0,
            distributed_init_method="env://",
        )


@pytest.mark.parametrize(
    "fallback,free_memory,requested",
    [(False, 100, 72), (True, 100, 92), (True, 80, 92)],
)
def test_disabling_extensible_cache_keeps_fallback_budget(
    fallback, free_memory, requested
):
    """Re-sizing after a disk fallback must not re-charge the daemon's weights."""
    from vllm.config import VllmConfig
    from vllm.preload.utils import (
        record_external_weight_charge,
        record_external_weight_fallback,
    )
    from vllm.utils.mem_utils import MemorySnapshot

    worker = gpu_worker.Worker(
        VllmConfig(), local_rank=0, rank=0, distributed_init_method="env://"
    )
    worker.cache_config.enable_extensible_kv_cache = True
    worker.init_snapshot = MemorySnapshot(
        total_memory=100, free_memory=free_memory, device="cpu", auto_measure=False
    )
    with worker._external_weight_charges.track():
        record_external_weight_charge("weights.sock", 20)
        if fallback:
            record_external_weight_fallback("weights.sock")
    worker.disable_extensible_kv_cache()
    assert worker.requested_memory == requested


def _storage(parameter: torch.nn.Parameter) -> int:
    return parameter.untyped_storage().data_ptr()


def test_sleep_preservation_keeps_private_draft_not_shared_target():
    target = torch.nn.Linear(2, 2, bias=False)
    draft = torch.nn.Module()
    draft.private = torch.nn.Linear(2, 2, bias=False)
    draft.shared = target.weight
    worker = object.__new__(gpu_worker.Worker)
    worker.get_draft_model = lambda: draft  # type: ignore[method-assign]
    worker.model_config = SimpleNamespace(sleep_preserve_parameter_names=[])
    assert worker._discardable_parameters(target) == {
        _storage(target.weight),
        _storage(draft.private.weight),
    }
    worker.model_config.sleep_preserve_parameter_names = ["draft.*"]
    assert worker._discardable_parameters(target) == {_storage(target.weight)}


@pytest.mark.parametrize("has_shared_draft", [False, True])
def test_sleep_preservation_allows_empty_draft_but_rejects_target_typo(
    has_shared_draft,
):
    target = torch.nn.Linear(2, 2, bias=False)
    draft = torch.nn.Module() if has_shared_draft else None
    if draft is not None:
        draft.shared = target.weight
    worker = object.__new__(gpu_worker.Worker)
    worker.get_draft_model = lambda: draft  # type: ignore[method-assign]
    worker.model_config = SimpleNamespace(sleep_preserve_parameter_names=["draft.*"])
    assert worker._discardable_parameters(target) == {_storage(target.weight)}
    worker.model_config.sleep_preserve_parameter_names = ["missing"]
    with pytest.raises(ValueError, match="No parameter matches sleep retention"):
        worker._discardable_parameters(target)


def test_checkpoint_restore_sets_kv_engine_id_before_the_connector(monkeypatch):
    """The KV connector restores under the engine id the engine sent."""
    worker = object.__new__(gpu_worker.Worker)
    kv_transfer_config = SimpleNamespace(engine_id="source")
    worker.vllm_config = SimpleNamespace(kv_transfer_config=kv_transfer_config)
    seen = []
    connector = MagicMock()
    connector.checkpoint_restore.side_effect = lambda: seen.append(
        kv_transfer_config.engine_id
    )
    monkeypatch.setattr(
        gpu_worker, "checkpoint_restore_distributed_state", lambda: None
    )
    monkeypatch.setattr(gpu_worker, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(gpu_worker, "get_kv_transfer_group", lambda: connector)

    worker.checkpoint_restore("restored")

    assert seen == ["restored"]


def _loading_worker(monkeypatch, load_model, release_weight_page_cache=False):
    """A namespace that `Worker.load_model` can run on without a device."""
    from vllm.preload.utils import ExternalWeightCharges

    # No PP group here to set up a PP transport over.
    monkeypatch.setattr(
        "vllm.distributed.pp_transport.create_pp_transport", lambda *args: None
    )
    monkeypatch.setattr(gpu_worker, "has_ec_transfer", lambda: False)
    monkeypatch.setattr(
        gpu_worker, "set_current_vllm_config", lambda config: nullcontext()
    )
    return SimpleNamespace(
        vllm_config=SimpleNamespace(
            load_config=SimpleNamespace(
                release_weight_page_cache=release_weight_page_cache
            ),
            weight_transfer_config=None,
            model_share_config=None,
        ),
        model_runner=SimpleNamespace(
            load_model=load_model, intermediate_tensors=None, pp_handler=None
        ),
        model_share_engine=None,
        _maybe_get_memory_pool_context=lambda **kwargs: nullcontext(),
        _scoped_allocator_max_split=lambda **kwargs: nullcontext(),
        _external_weight_charges=ExternalWeightCharges(),
        _pp_transport=None,
    )


def test_load_model_preserves_compiled_graphs_at_runtime(monkeypatch):
    """Profiling must use serving's thread count to keep Dynamo guards valid."""
    from torch._dynamo.testing import CompileCounter

    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    loading_threads = []
    worker = _loading_worker(
        monkeypatch,
        load_model=lambda **kwargs: loading_threads.append(torch.get_num_threads()),
    )
    original_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        gpu_worker.Worker.load_model(worker)
        assert loading_threads == [2]

        counter = CompileCounter()
        compiled = torch.compile(lambda x: x + 1, backend=counter, fullgraph=True)
        x = torch.ones(2)
        compiled(x)
        gpu_worker.set_torch_threads_for_runtime()
        torch.testing.assert_close(compiled(x), x + 1)
        assert counter.frame_count == 1
    finally:
        torch.set_num_threads(original_threads)


@pytest.mark.parametrize(
    ("load_dummy_weights", "expected"),
    [(False, ["load", "barrier", "release"]), (True, ["load"])],
)
def test_page_cache_release_waits_for_every_rank(
    monkeypatch, load_dummy_weights, expected
):
    """A rank drops the checkpoint pages only after every rank has loaded, so a
    slower rank keeps the pages it prefetched; dummy weights read no checkpoint
    and skip the barrier."""
    log: list[str] = []
    monkeypatch.setattr(
        gpu_worker,
        "get_world_group",
        lambda: SimpleNamespace(barrier=lambda: log.append("barrier")),
    )
    monkeypatch.setattr(
        gpu_worker, "release_checkpoint_page_cache", lambda: log.append("release")
    )
    worker = _loading_worker(
        monkeypatch,
        load_model=lambda **kwargs: log.append("load"),
        release_weight_page_cache=True,
    )
    gpu_worker.Worker.load_model(worker, load_dummy_weights=load_dummy_weights)
    assert log == expected


def test_weight_reload_releases_the_checkpoint_page_cache(monkeypatch):
    """A reload from disk records the files it reads; they are released after
    the reload instead of staying cached for the life of the process."""
    log: list[str] = []
    monkeypatch.setattr(
        gpu_worker, "release_checkpoint_page_cache", lambda: log.append("release")
    )
    worker = object.__new__(gpu_worker.Worker)
    worker.vllm_config = SimpleNamespace(
        load_config=SimpleNamespace(release_weight_page_cache=True)
    )
    worker.model_runner = SimpleNamespace(
        reload_weights=lambda *args: log.append("reload")
    )
    with patch.object(gpu_worker, "set_current_vllm_config", nullcontext):
        worker.reload_weights(is_checkpoint_format=False)
    assert log == ["reload", "release"]


@pytest.mark.skipif(
    not current_platform.is_cuda_alike()
    or not torch.accelerator.is_available()
    or torch.cuda.memory.get_allocator_backend() != "native",
    reason="needs the native CUDA or ROCm allocator",
)
# A fresh allocator: blocks cached by earlier tests could serve the large buffer.
@create_new_process_for_each_test("spawn")
def test_scoped_max_split_keeps_freed_large_blocks_releasable():
    """A small allocation made after a large buffer is freed must not pin the
    buffer's segment: the profiling run (determine_available_memory) grows
    workspaces this way, and a pinned segment survives empty_cache() and is
    counted as consumed memory."""
    large = 512 * 1024 * 1024
    small = 2 * 1024 * 1024  # large pool, so it is served by splitting cached blocks

    def reserved_while_small_is_live(scope) -> int:
        torch.accelerator.empty_cache()
        with scope:
            buf = torch.empty(large, dtype=torch.uint8, device="cuda")
            del buf
            tensor = torch.empty(small, dtype=torch.uint8, device="cuda")
            torch.accelerator.empty_cache()
            reserved = torch.accelerator.memory_reserved()
            del tensor
        torch.accelerator.empty_cache()
        return reserved

    baseline = torch.accelerator.memory_reserved()
    # Without the limit the small tensor is split off the freed block and pins it.
    assert reserved_while_small_is_live(nullcontext()) - baseline >= large
    scoped = gpu_worker.Worker._scoped_allocator_max_split(
        SimpleNamespace(), max_split_size_mb=20
    )
    assert reserved_while_small_is_live(scoped) - baseline < large


@pytest.mark.skipif(
    not current_platform.is_cuda_alike()
    or not torch.accelerator.is_available()
    or torch.cuda.memory.get_allocator_backend() != "native",
    reason="needs the native CUDA or ROCm allocator",
)
@create_new_process_for_each_test("spawn")
def test_scoped_max_split_reuses_freed_small_tensor_segments():
    """Freed 1-10 MiB tensors (20 MiB segments) must be reused under load_model's
    limit, not stranded: a loader that yields many of them filled the device."""
    torch.accelerator.empty_cache()
    with gpu_worker.Worker._scoped_allocator_max_split(
        SimpleNamespace(), gpu_worker._MAX_SPLIT_SIZE_MB
    ):
        before = torch.accelerator.memory_reserved()
        for i in range(100):
            tensor = torch.empty(
                (1 + i % 9) * 1024 * 1024 + 4096, dtype=torch.uint8, device="cuda"
            )
            del tensor
        grown = torch.accelerator.memory_reserved() - before
    # One segment is enough; at max_split_size_mb:20 this grows by 2000 MiB.
    assert grown <= 20 * 1024 * 1024


@pytest.mark.skipif(
    not current_platform.is_cuda_alike()
    or not torch.accelerator.is_available()
    or torch.cuda.memory.get_allocator_backend() != "native",
    reason="needs the native CUDA or ROCm allocator",
)
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("snapshot_fallback", [False, True])
@pytest.mark.parametrize("suffix", ["", ", "])
def test_scoped_max_split_preserves_allocator_settings(
    monkeypatch, fail, snapshot_fallback, suffix
):
    """Preserve allocator settings across successful and failed profiling runs."""
    if snapshot_fallback:
        monkeypatch.delattr(
            torch._C, "_accelerator_getAllocatorSettings", raising=False
        )

    def settings():
        return torch.cuda.memory._snapshot()["allocator_settings"]

    original = settings()["PYTORCH_CUDA_ALLOC_CONF"]
    configured = (
        "max_split_size_mb:128,garbage_collection_threshold:0.8,"
        "roundup_power2_divisions:[256:1,512:2,>:4],max_non_split_rounding_mb:32"
    )
    try:
        torch._C._accelerator_setAllocatorSettings(configured + suffix)
        before = settings()
        expected_error = pytest.raises(RuntimeError, match="profiling failed")
        with (
            expected_error if fail else nullcontext(),
            gpu_worker.Worker._scoped_allocator_max_split(SimpleNamespace(), 20),
        ):
            scoped = settings()
            assert scoped["max_split_size"] == 20 * 1024 * 1024
            for key in ("garbage_collection_threshold", "roundup_power2_divisions"):
                assert scoped[key] == before[key]
            if fail:
                raise RuntimeError("profiling failed")
        assert settings() == before
    finally:
        torch._C._accelerator_setAllocatorSettings(original)


def test_scoped_max_split_ignores_async_allocator(monkeypatch):
    """Async allocators ignore max_split and may not support memory snapshots."""
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(
        torch.cuda.memory, "get_allocator_backend", lambda: "cudaMallocAsync"
    )
    with (
        patch.object(torch.cuda.memory, "_snapshot") as snapshot,
        patch.object(torch._C, "_accelerator_setAllocatorSettings") as set_settings,
        gpu_worker.Worker._scoped_allocator_max_split(SimpleNamespace(), 20),
    ):
        pass
    snapshot.assert_not_called()
    set_settings.assert_not_called()


@pytest.mark.parametrize("kv_cache_memory_bytes", [None, 1])
def test_memory_profile_bounds_decode_logits_rows(monkeypatch, kv_cache_memory_bytes):
    """ROCm decode workspace uses max_num_seqs during startup profiling."""
    from vllm.config import get_current_vllm_config_or_none
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import _max_decode_logits_rows

    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=16),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
    )

    class Profiled(Exception):
        pass

    def profile_run(*, randomize_inputs=False):
        assert randomize_inputs is True
        # Without the config context, the helper falls back to all 32768
        # batched tokens, which would reserve 128 GiB at 1M context.
        assert _max_decode_logits_rows(32768) == 16 * (1 + 5)
        raise Profiled

    worker = SimpleNamespace(
        vllm_config=config,
        randomize_dummy_inputs=True,
        cache_config=SimpleNamespace(kv_cache_memory_bytes=kv_cache_memory_bytes),
        model_runner=SimpleNamespace(profile_run=profile_run, model_memory_usage=0),
        init_snapshot=SimpleNamespace(free_memory=2),
        _scoped_allocator_max_split=lambda **kwargs: nullcontext(),
    )
    monkeypatch.setattr(gpu_worker, "maybe_apply_startup_plan", lambda _: None)
    monkeypatch.setattr(
        gpu_worker, "memory_profiling", lambda *args, **kwargs: nullcontext()
    )

    assert get_current_vllm_config_or_none() is None
    with pytest.raises(Profiled):
        gpu_worker.Worker.determine_available_memory(worker)
    assert get_current_vllm_config_or_none() is None


@pytest.mark.parametrize(
    "extensible,cudagraphs,estimate_enabled,estimate,warns,floor",
    [
        # With the extensible cache: the estimate is 0 by design, and neither
        # flag value warns about unaccounted graph memory.
        (True, True, True, 0, False, 0),
        (True, True, False, 0, False, 0),
        # Fallback (extensible cache off).
        (False, True, True, 3, False, 0),
        (False, True, False, 3, True, 0),
        # No graphs to capture and the flag at 1.
        (False, False, True, 0, False, 0),
        # The platform's transient floor applies only without the extensible
        # cache, and to the peak activation as well (the suggested
        # --kv-cache-memory).
        (True, True, True, 0, False, 5),
        (False, True, True, 3, False, 5),
    ],
)
def test_cudagraph_memory_profile_runs_only_when_applied(
    monkeypatch, extensible, cudagraphs, estimate_enabled, estimate, warns, floor
):
    """The graph memory estimate is a throwaway capture pass; with the
    estimate disabled it is neither run nor subtracted from the KV cache
    budget, and the disabled-estimate warning only fires when graph memory
    goes unaccounted for. The platform's transient floor raises the profiled
    peak when the extensible cache is off."""
    from vllm.config import CUDAGraphMode

    estimate *= GiB_bytes
    calls = []
    warnings = []

    def profile_cudagraph_memory():
        calls.append("profile_cudagraph_memory")
        return estimate

    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_mode=CUDAGraphMode.FULL if cudagraphs else CUDAGraphMode.NONE
            )
        ),
        randomize_dummy_inputs=False,
        cache_config=SimpleNamespace(
            kv_cache_memory_bytes=None,
            gpu_memory_utilization=0.9,
            resolved_gpu_memory_utilization=0.9,
            enable_extensible_kv_cache=extensible,
        ),
        model_config=SimpleNamespace(multimodal_config=None),
        parallel_config=SimpleNamespace(),
        model_runner=SimpleNamespace(
            profile_run=lambda **kwargs: calls.append("profile_run"),
            model_memory_usage=0,
            profile_cudagraph_memory=profile_cudagraph_memory,
        ),
        init_snapshot=SimpleNamespace(
            free_memory=80 * GiB_bytes, total_memory=80 * GiB_bytes
        ),
        requested_memory=72 * GiB_bytes,
        _scoped_allocator_max_split=lambda **kwargs: nullcontext(),
        _reserve_dbo_workspaces=lambda: calls.append("reserve_dbo_workspaces"),
    )
    profile_result = SimpleNamespace(
        after_profile=SimpleNamespace(free_memory=60 * GiB_bytes),
        total_consumed=20 * GiB_bytes,
        non_kv_cache_memory=20 * GiB_bytes,
        transient_peak_headroom=0,
    )
    monkeypatch.setattr(gpu_worker, "maybe_apply_startup_plan", lambda _: None)
    monkeypatch.setattr(
        gpu_worker,
        "memory_profiling",
        lambda *args, **kwargs: nullcontext(profile_result),
    )
    monkeypatch.setattr(gpu_worker.current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(
        gpu_worker.current_platform,
        "kv_cache_transient_reserve_bytes",
        lambda _: floor * GiB_bytes,
    )
    monkeypatch.setattr(
        gpu_worker.logger, "warning", lambda msg, *args: warnings.append(msg)
    )
    monkeypatch.setenv(
        "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", "1" if estimate_enabled else "0"
    )

    available = gpu_worker.Worker.determine_available_memory(worker)

    expected_calls = ["profile_run", "reserve_dbo_workspaces"]
    if estimate_enabled:
        expected_calls.append("profile_cudagraph_memory")
    assert calls == expected_calls
    estimate_applied = estimate if estimate_enabled else 0
    floor_applied = 0 if extensible else floor * GiB_bytes
    assert available == 52 * GiB_bytes - estimate_applied - floor_applied
    assert worker.peak_activation_memory == floor_applied + estimate_applied
    disabled_warnings = [
        msg for msg in warnings if "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0" in msg
    ]
    assert len(disabled_warnings) == (1 if warns else 0), warnings


# Startup-plan persistence (vllm/v1/worker/startup_plan.py), applied and
# saved by Worker.determine_available_memory / compile_or_warm_up_model.


def _plan_worker(config_hash="abc123", free_memory=78 * GiB_bytes, kv_bytes=None):
    """The minimal Worker surface the startup-plan entry points touch."""
    return SimpleNamespace(
        vllm_config=SimpleNamespace(compile_factors=lambda: {"id": config_hash}),
        rank=0,
        parallel_config=SimpleNamespace(world_size=1),
        init_snapshot=SimpleNamespace(free_memory=free_memory),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=kv_bytes),
        _pp_transport=None,
    )


def _plan_platform(name="NVIDIA H100 PCIe"):
    return SimpleNamespace(
        get_device_name=lambda device_id=0: name,
        get_device_total_memory=lambda device_id=0: 80 * GiB_bytes,
        get_device_capability=lambda device_id=0: (9, 0),
    )


@pytest.fixture
def plan_env(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Enable the startup plan, isolated under a tmp cache root."""
    monkeypatch.setenv("VLLM_ENABLE_STARTUP_PLAN", "1")
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    with patch.object(startup_plan, "current_platform", _plan_platform()):
        yield


def test_startup_plan_fingerprint_sensitivity(plan_env):
    """The fingerprint is the OOM-safety key: stable for identical inputs,
    different for anything the profiled value depends on."""
    fp = startup_plan.compute_plan_fingerprint
    base = fp(_plan_worker().vllm_config, 0, 1)
    assert base == fp(_plan_worker().vllm_config, 0, 1)
    assert base != fp(_plan_worker("other").vllm_config, 0, 1)
    assert base != fp(_plan_worker().vllm_config, 1, 2)
    assert base != fp(_plan_worker().vllm_config, 0, 1, "copy_engine")
    with patch.object(startup_plan, "current_platform", _plan_platform("NVIDIA A100")):
        assert base != fp(_plan_worker().vllm_config, 0, 1)
    with patch("vllm.__version__", "0.0.0+plan-test"):
        assert base != fp(_plan_worker().vllm_config, 0, 1)


def test_startup_plan_apply_gate(plan_env):
    """Only a fingerprint-matching, memory-safe plan is ever applied."""
    maybe_save_startup_plan(_plan_worker(), 50 * GiB_bytes)

    applied = _plan_worker()
    maybe_apply_startup_plan(applied)
    assert applied.cache_config.kv_cache_memory_bytes == 50 * GiB_bytes

    less_memory = _plan_worker(free_memory=60 * GiB_bytes)
    other_config = _plan_worker(config_hash="zzz999")
    for refused in (less_memory, other_config):
        maybe_apply_startup_plan(refused)
        assert refused.cache_config.kv_cache_memory_bytes is None

    # An explicit --kv-cache-memory is never overridden.
    explicit = _plan_worker(kv_bytes=7 * GiB_bytes)
    maybe_apply_startup_plan(explicit)
    assert explicit.cache_config.kv_cache_memory_bytes == 7 * GiB_bytes


def test_startup_plan_rejects_budget_recorded_before_aux_capture(plan_env):
    """Ignore an old-schema budget even when the fingerprint matches."""
    worker = _plan_worker()
    maybe_save_startup_plan(worker, 1024)
    fingerprint = startup_plan.compute_plan_fingerprint(worker.vllm_config, 0, 1)
    path = startup_plan._plan_path(fingerprint)
    with open(path) as f:
        plan = json.load(f)
    plan["schema"] = 1
    with open(path, "w") as f:
        json.dump(plan, f)

    maybe_apply_startup_plan(worker)

    assert worker.cache_config.kv_cache_memory_bytes is None


# Memory accounting of the profiling run (Worker.determine_available_memory).

# The fallback reads only the sign of the measured drop and this process's torch
# reservation; free memory is only logged, so no amount here is a device size.
ANY_FREE_MEMORY = 8 * GiB_bytes
MEASURED_DROP = 4 * GiB_bytes
TORCH_RESERVED = 3 * GiB_bytes
RELEASED_BY_OTHERS = 2 * GiB_bytes


def _snapshot(free_memory, torch_memory=0):
    return SimpleNamespace(free_memory=free_memory, torch_memory=torch_memory)


def _profile_result(consumed, reserved_before=0, reserved_after=0):
    """A result whose free-memory readings agree with `consumed`, which
    `memory_profiling` derives as the drop in free memory, negative when it grew."""
    return SimpleNamespace(
        total_consumed=consumed,
        transient_peak_headroom=0,
        before_create=_snapshot(ANY_FREE_MEMORY, reserved_before),
        after_profile=_snapshot(ANY_FREE_MEMORY - consumed, reserved_after),
    )


@pytest.fixture
def rocm(request):
    with patch.object(
        gpu_worker, "current_platform", SimpleNamespace(is_rocm=lambda: request.param)
    ):
        yield request.param


@pytest.mark.parametrize("rocm", [True, False], indirect=True)
def test_profiling_fallback_declines_when_free_memory_dropped(rocm):
    """The profiling measurement is kept as-is whenever free memory dropped."""
    result = _profile_result(consumed=MEASURED_DROP)

    assert maybe_rocm_profiling_fallback(result) is None


@pytest.mark.parametrize("rocm", [True], indirect=True)
def test_profiling_fallback_replaces_a_released_measurement(rocm):
    """A negative measurement describes the rest of the device, so it is replaced
    by this process's reservation, which the rest of the device cannot move."""
    result = _profile_result(
        consumed=-RELEASED_BY_OTHERS,
        reserved_after=TORCH_RESERVED,
    )

    assert maybe_rocm_profiling_fallback(result) == TORCH_RESERVED


@pytest.mark.parametrize("rocm", [True], indirect=True)
def test_profiling_fallback_never_returns_a_negative_amount(rocm):
    """A reservation that shrank across the run cannot become negative usage."""
    result = _profile_result(
        consumed=-RELEASED_BY_OTHERS,
        reserved_before=TORCH_RESERVED,
        reserved_after=0,
    )

    assert maybe_rocm_profiling_fallback(result) == 0


@pytest.mark.parametrize("rocm", [False], indirect=True)
def test_profiling_fallback_declines_off_rocm(rocm):
    """Platforms that account frees eagerly keep reporting the error, so the
    caller's assertion stays reachable there."""
    result = _profile_result(consumed=-RELEASED_BY_OTHERS)

    assert maybe_rocm_profiling_fallback(result) is None


class _OrderedHandle:
    """Send handle that logs when it is waited."""

    def __init__(self, log: list[str], name: str):
        self.log = log
        self.name = name

    def is_completed(self) -> bool:
        return True

    def wait(self) -> None:
        self.log.append(f"wait:{self.name}")


def test_execute_model_waits_previous_pp_send_before_forward(
    monkeypatch: pytest.MonkeyPatch,
):
    """Previous device handles are waited before the forward pass; the
    metadata handle is left to the GroupCoordinator's reaper."""
    import torch

    from vllm.distributed import parallel_state
    from vllm.distributed.pp_transport import IntermediateTensorSpec, NcclTransport
    from vllm.sequence import IntermediateTensors

    log: list[str] = []
    previous_tensor_send = _OrderedHandle(log, "prev-tensor")
    metadata_handle = _OrderedHandle(log, "meta")
    tensor_handle = _OrderedHandle(log, "tensor")

    def isend_tensor_dict(tensors, all_gather_group=None, all_gather_tensors=None):
        log.append("isend")
        return [metadata_handle, tensor_handle]

    pp_group = SimpleNamespace(
        is_first_rank=True,
        is_last_rank=False,
        isend_tensor_dict=isend_tensor_dict,
    )
    monkeypatch.setattr(gpu_worker, "get_pp_group", lambda: pp_group)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: SimpleNamespace())
    transport = NcclTransport.__new__(NcclTransport)
    transport.send_specs = {
        "hidden_states": IntermediateTensorSpec(torch.float32, (), False)
    }
    transport.send_all_gather = {}
    transport.send_work = [previous_tensor_send]

    def run_model(scheduler_output, intermediate_tensors):
        log.append("forward")
        return IntermediateTensors({"hidden_states": torch.zeros(1)})

    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=2, distributed_executor_backend="mp"
            ),
        ),
        model_runner=SimpleNamespace(execute_model=run_model, is_pooling_model=False),
        annotate_profile=lambda scheduler_output: nullcontext(),
        iteration_timer=None,
        _pp_transport=transport,
    )
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=4, num_scheduled_tokens={"r0": 4}
    )

    assert gpu_worker.Worker.execute_model(worker, scheduler_output) is None

    assert log == ["wait:prev-tensor", "forward", "isend"]
    assert transport.send_work == [tensor_handle]


@pytest.mark.parametrize("is_last_rank", [False, True])
def test_every_pp_rank_runs_a_forward_before_the_sync_check(
    monkeypatch: pytest.MonkeyPatch, is_last_rank: bool
):
    """Eager, no JIT or extensible-cache warmup: every PP rank still runs an
    attention-bearing dummy forward before `enable_gpu_sync_check()`, so state
    built on the first forward is not built in a checked step. Only the last
    rank warms up the sampler."""
    log: list[str] = []
    monkeypatch.setattr(
        gpu_worker, "get_pp_group", lambda: SimpleNamespace(is_last_rank=is_last_rank)
    )
    monkeypatch.setattr(gpu_worker, "kernel_warmup", lambda worker: None)
    monkeypatch.setattr(gpu_worker, "freeze_gc_heap", lambda: None)
    monkeypatch.setattr(gpu_worker, "set_random_seed", lambda *args: None)
    monkeypatch.setattr(
        gpu_worker, "enable_gpu_sync_check", lambda: log.append("sync_check")
    )

    def dummy_run(num_tokens, skip_eplb):
        log.append("forward")
        return (None, torch.zeros(num_tokens)) if is_last_rank else (None, None)

    compilation_config = SimpleNamespace(
        mode=gpu_worker.CompilationMode.NONE,
        compilation_time=0.0,
        encoder_compilation_time=0.0,
    )
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=compilation_config,
            kernel_config=SimpleNamespace(enable_jit_warmup=False),
        ),
        cache_config=SimpleNamespace(
            enable_extensible_kv_cache=False, kv_cache_memory_bytes=None
        ),
        model_config=SimpleNamespace(enforce_eager=True, seed=0),
        parallel_config=SimpleNamespace(data_parallel_index=0),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
        compilation_config=compilation_config,
        model_runner=SimpleNamespace(
            model=None,
            is_pooling_model=False,
            maybe_remove_all_loras=lambda lora_config: None,
            lora_config=None,
            _dummy_run=dummy_run,
            _dummy_sampler_run=lambda hidden_states: log.append("sampler"),
        ),
        model_share_engine=None,
        _maybe_activate_jit_monitor=lambda: None,
    )

    gpu_worker.Worker._compile_or_warm_up_model(worker)

    sampler = ["sampler"] if is_last_rank else []
    assert log == ["forward", *sampler, "sync_check"]


def test_jit_monitor_activation_follows_enable_jit_warmup(
    monkeypatch: pytest.MonkeyPatch,
):
    """The post-warmup JIT monitor must stay off when JIT warmup is disabled
    (e.g. by enforce_eager): runtime compilation is then expected, and
    warning/erroring on it would be noise."""
    from vllm.utils import jit_monitor

    calls = []
    monkeypatch.setattr(jit_monitor, "activate", lambda **kwargs: calls.append(kwargs))

    def worker(enable_jit_warmup):
        return SimpleNamespace(
            vllm_config=SimpleNamespace(
                kernel_config=SimpleNamespace(enable_jit_warmup=enable_jit_warmup)
            ),
            observability_config=SimpleNamespace(
                jit_monitor_mode="warn", jit_monitor_verbose=False
            ),
        )

    gpu_worker.Worker._maybe_activate_jit_monitor(worker(True))
    assert calls == [{"mode": "warn", "verbose": False}]

    calls.clear()
    gpu_worker.Worker._maybe_activate_jit_monitor(worker(False))
    assert calls == []


def test_extensible_init_defers_the_connector(monkeypatch: pytest.MonkeyPatch):
    """Under the extensible cache the connector is created at the final extend,
    not at init, and the config is kept for it."""
    from vllm.v1.kv_cache_layout import KVCacheLayout
    from vllm.v1.worker import gpu_worker
    from vllm.v1.worker.gpu_worker import Worker

    def fail(*args, **kwargs):
        raise AssertionError("connector created at init")

    monkeypatch.setattr(gpu_worker, "ensure_kv_transfer_initialized", fail)
    monkeypatch.setattr(gpu_worker, "granule_size", lambda device: 2 << 20)
    log: list[str] = []
    runner = SimpleNamespace(
        initialize_kv_cache=lambda *args, **kwargs: log.append("initialize_kv_cache"),
        extensible_kv_cache=SimpleNamespace(
            reserved_headroom_bytes=0, committable_blocks=lambda: 42
        ),
    )
    kv_cache_config = SimpleNamespace(
        num_blocks=8,
        kv_cache_layout=None,
        needs_kv_cache_zeroing=False,
        hash_block_size=16,
        cache_hit_alignment_tokens=16,
    )
    worker = SimpleNamespace(
        cache_config=SimpleNamespace(
            enable_extensible_kv_cache=True,
            # Block-outermost layouts are not padded, so the config is kept as is.
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLNHC,
        ),
        model_config=SimpleNamespace(enable_return_routed_experts=False),
        vllm_config=SimpleNamespace(kv_transfer_config=None),
        model_runner=runner,
        _maybe_get_memory_pool_context=lambda tag: nullcontext(),
    )
    # Warmup commits what every rank can: another can commit two fewer.
    monkeypatch.setattr(gpu_worker, "_min_across_ranks", lambda value: value - 2)
    Worker.initialize_from_config(worker, kv_cache_config)
    assert runner.extensible_kv_cache.warmup_committable_blocks == 40
    assert log == ["initialize_kv_cache"]
    assert worker._kv_cache_config is kv_cache_config


@pytest.mark.parametrize(
    ("local_reason", "any_rank_unsupported", "expected"),
    [
        (None, False, None),
        (None, True, "another rank cannot use it"),
        ("no VMM support", True, "no VMM support"),
    ],
)
def test_ranks_agree_on_extensible_kv_cache(
    monkeypatch: pytest.MonkeyPatch, local_reason, any_rank_unsupported, expected
):
    """Every rank in the world group (this engine's, and with MoE data
    parallelism or the external launcher, its peers') must decide alike: one
    that keeps the cache would wait in its block-count all-reduces for one
    that dropped it."""
    import torch.distributed as dist

    from vllm.v1.worker.gpu_worker import Worker

    reduced: list[tuple[int, object]] = []

    def all_reduce_int(group, value: int, op) -> int:
        reduced.append((value, op))
        return int(any_rank_unsupported)

    monkeypatch.setattr(
        gpu_worker, "vmm_unavailable_reason", lambda export_handle_types: local_reason
    )
    monkeypatch.setattr(gpu_worker, "all_reduce_int", all_reduce_int)
    monkeypatch.setattr(
        gpu_worker, "get_world_group", lambda: SimpleNamespace(cpu_group=None)
    )
    worker = SimpleNamespace(vllm_config=SimpleNamespace(kv_transfer_config=None))
    assert Worker.extensible_kv_cache_unsupported_reason(worker) == expected
    assert reduced == [(int(local_reason is not None), dist.ReduceOp.MAX)]


@pytest.mark.parametrize("connector_pool", [None, object()])
def test_extensible_extend_asks_connector_for_its_memory_pool(
    monkeypatch: pytest.MonkeyPatch, connector_pool
):
    """Under the extensible cache the connector is created at the final extend.
    It is asked for a custom memory pool before the cache is committed, as on
    the standard path, and one it provides cannot back a driver-mapped cache."""
    from vllm.v1.worker import extensible_kv_cache

    log: list[str] = []

    class Committed(Exception):
        pass

    def get_mem_pool_context():
        log.append("get_mem_pool_context")
        return connector_pool

    def commit(num_blocks, defragment, **kwargs):
        log.append(f"commit:{num_blocks}:defragment={defragment}")
        raise Committed

    monkeypatch.setattr(
        extensible_kv_cache,
        "ensure_kv_transfer_initialized",
        lambda config, kv_cache_config: log.append(
            f"ensure_kv_transfer:{kv_cache_config.num_blocks}"
        ),
    )
    monkeypatch.setattr(extensible_kv_cache, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(
        extensible_kv_cache,
        "get_kv_transfer_group",
        lambda: SimpleNamespace(get_mem_pool_context=get_mem_pool_context),
    )
    runner = SimpleNamespace(
        extensible_kv_cache=SimpleNamespace(
            committed_kv_cache_tensors=lambda config, layout, num_blocks: [],
            num_committed_blocks=4,
            commit=commit,
        ),
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: None),
        # A connector that registers the KV cache needs one chunk per segment.
        vllm_config=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(registers_kv_cache_memory=lambda: True)
        ),
    )
    kv_cache_config = SimpleNamespace(num_blocks=16, kv_cache_tensors=[])

    if connector_pool is None:
        with pytest.raises(Committed):
            extensible_kv_cache.extend_kv_cache(runner, kv_cache_config, 8)
        assert log == [
            "ensure_kv_transfer:8",
            "get_mem_pool_context",
            "commit:8:defragment=True",
        ]
    else:
        with pytest.raises(ValueError, match="own memory pool"):
            extensible_kv_cache.extend_kv_cache(runner, kv_cache_config, 8)
        assert log == ["ensure_kv_transfer:8", "get_mem_pool_context"]
    # The engine's config is left as planned.
    assert kv_cache_config.num_blocks == 16


def test_extensible_extend_keeps_layers_sharing_host_resident_kv_bound(
    monkeypatch: pytest.MonkeyPatch,
):
    """The views rebuilt at the final extend omit host-resident layers (HiSparse),
    whose storage does not move, so they are left as bound. A layer sharing one's
    KV (a DSpark draft) stays bound to it, while one sharing a device layer's KV
    follows the new view (#68561)."""
    from vllm.v1.kv_cache_interface import KVCacheMemory, KVCacheViews
    from vllm.v1.worker import extensible_kv_cache
    from vllm.v1.worker.gpu import attn_utils

    host, old_device, new_device = (torch.tensor([float(i)]) for i in range(3))
    monkeypatch.setattr(
        attn_utils,
        "get_shared_kv_cache_layers",
        lambda config: {"host_reader": "host", "device_reader": "device"},
    )
    monkeypatch.setattr(
        extensible_kv_cache,
        "ensure_kv_transfer_initialized",
        lambda config, kv_cache_config: None,
    )
    monkeypatch.setattr(extensible_kv_cache, "has_kv_transfer_group", lambda: False)
    monkeypatch.setattr(
        extensible_kv_cache,
        "get_kv_connector",
        lambda config, kv_cache_config, kv_caches, output_copy_stream: None,
    )
    bound: dict[str, torch.Tensor] = {}

    def layer(name):
        return SimpleNamespace(
            bind_kv_cache=lambda kv_cache: bound.__setitem__(name, kv_cache)
        )

    names = ("host", "host_reader", "device", "device_reader")
    runner = SimpleNamespace(
        extensible_kv_cache=SimpleNamespace(
            committed_kv_cache_tensors=lambda config, layout, num_blocks: [],
            num_committed_blocks=8,
            physical_bytes=0,
            commit=lambda num_blocks, defragment, shrink: None,
            committed_views=lambda config, layout, sizes: {"device": new_device},
            committed_memory=lambda memory: memory,
        ),
        kv_cache_config=SimpleNamespace(
            num_blocks=4,
            kv_cache_tensors=[
                SimpleNamespace(host_resident=True, layers=["host"]),
                SimpleNamespace(host_resident=False, layers=["device"]),
            ],
        ),
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: None),
        vllm_config=SimpleNamespace(
            kv_transfer_config=None,
            attention_config=SimpleNamespace(hisparse_config=None),
            cache_config=SimpleNamespace(use_replayssm=False),
        ),
        compilation_config=SimpleNamespace(
            static_forward_context={name: layer(name) for name in names}
        ),
        kernel_block_sizes=None,
        attn_groups=[],
        speculator=None,
        device=torch.device("cpu"),
        output_copy_stream=None,
        kv_caches_by_layer=KVCacheViews(
            {
                "host": host,
                "host_reader": host,
                "device": old_device,
                "device_reader": old_device,
            },
            KVCacheMemory((), (), (), {}),
            (),
        ),
    )

    extensible_kv_cache.extend_kv_cache(
        runner, SimpleNamespace(num_blocks=4, kv_cache_tensors=[]), 8
    )

    expected = {
        "host": host,
        "host_reader": host,
        "device": new_device,
        "device_reader": new_device,
    }
    # The host-resident layer itself is not rebound.
    assert bound == {name: expected[name] for name in names if name != "host"}
    assert runner.kv_caches_by_layer == expected


GiB = GiB_bytes


def _weight_update_worker(
    monkeypatch: pytest.MonkeyPatch,
    *,
    free_bytes: int,
    layer_bytes: int,
    reclaimable: bool,
    log: list[str],
):
    """A Worker over an extensible KV cache with free_bytes of free memory
    and a model whose largest layer reloads layer_bytes."""
    from vllm.platforms.interface import Platform
    from vllm.v1.worker import extensible_kv_cache
    from vllm.v1.worker.gpu_worker import Worker

    monkeypatch.setattr(
        extensible_kv_cache, "max_layer_reload_bytes", lambda model: layer_bytes
    )
    monkeypatch.setattr(extensible_kv_cache, "has_kv_transfer_group", lambda: False)
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda *args: (free_bytes, 100 * GiB)
    )
    monkeypatch.setattr(
        extensible_kv_cache.current_platform,
        "free_device_memory",
        Platform.free_device_memory,
    )
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda *args: 0)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda *args: 0)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    kv_cache = SimpleNamespace(
        buffer=SimpleNamespace(physical_bytes=50 * GiB),
        release_physical=lambda: log.append("release"),
        recommit=lambda: log.append("recommit"),
        torch_memory_limit=None,
    )

    def set_torch_memory_limit(num_bytes):
        kv_cache.torch_memory_limit = num_bytes
        log.append(f"torch limit {num_bytes}")

    kv_cache.set_torch_memory_limit = set_torch_memory_limit
    runner = SimpleNamespace(
        extensible_kv_cache=kv_cache,
        get_model=lambda: None,
        reload_weights=lambda *args: log.append("reload"),
    )
    worker = object.__new__(Worker)
    worker.vllm_config = SimpleNamespace(
        load_config=SimpleNamespace(release_weight_page_cache=False)
    )
    worker.model_runner = runner
    worker._kv_cache_reclaimable = reclaimable
    return worker


@pytest.mark.parametrize(
    ("free_gib", "reclaimable", "expected"),
    [
        pytest.param(4, False, ["reload"], id="room"),
        pytest.param(1, True, ["release", "reload", "recommit"], id="borrows"),
        pytest.param(2, False, ["reload"], id="short-warns"),
    ],
)
def test_weight_reload_makes_room_from_an_emptied_kv_cache(
    monkeypatch: pytest.MonkeyPatch, free_gib, reclaimable, expected
):
    """A reload that may not fit borrows the extensible KV cache's memory when
    a pause emptied it, and backs the cache again afterwards."""
    log: list[str] = []
    worker = _weight_update_worker(
        monkeypatch,
        free_bytes=free_gib * GiB,
        layer_bytes=GiB,
        reclaimable=reclaimable,
        log=log,
    )
    with patch.object(gpu_worker, "set_current_vllm_config", nullcontext):
        worker.reload_weights()
    assert log == expected


def test_weight_reload_lifts_the_torch_memory_cap(monkeypatch: pytest.MonkeyPatch):
    """Weight processing allocates through torch, beyond the cap sized for
    serving; the cap returns afterwards, failed reload or not."""
    log: list[str] = []
    worker = _weight_update_worker(
        monkeypatch, free_bytes=4 * GiB, layer_bytes=GiB, reclaimable=False, log=log
    )
    worker.model_runner.extensible_kv_cache.torch_memory_limit = 7

    def fail(*args):
        log.append("reload")
        raise ValueError("bad checkpoint")

    worker.model_runner.reload_weights = fail
    with (
        patch.object(gpu_worker, "set_current_vllm_config", nullcontext),
        pytest.raises(ValueError),
    ):
        worker.reload_weights()
    assert log == ["torch limit None", "reload", "torch limit 7"]


def test_weight_reload_fails_before_loading_when_a_layer_cannot_fit(
    monkeypatch: pytest.MonkeyPatch,
):
    """Failing midway would leave a mix of old and new weights."""
    log: list[str] = []
    worker = _weight_update_worker(
        monkeypatch, free_bytes=GiB // 2, layer_bytes=GiB, reclaimable=False, log=log
    )
    with pytest.raises(RuntimeError, match="largest layer"):
        worker.reload_weights()
    assert log == []


def test_weight_reload_recommits_the_kv_cache_after_a_failed_reload(
    monkeypatch: pytest.MonkeyPatch,
):
    log: list[str] = []
    worker = _weight_update_worker(
        monkeypatch, free_bytes=GiB, layer_bytes=GiB, reclaimable=True, log=log
    )

    def fail(*args):
        raise ValueError("bad checkpoint")

    worker.model_runner.reload_weights = fail
    with (
        patch.object(gpu_worker, "set_current_vllm_config", nullcontext),
        pytest.raises(ValueError),
    ):
        worker.reload_weights()
    assert log == ["release", "recommit"]


def test_weight_reload_leaves_a_released_kv_cache_released(
    monkeypatch: pytest.MonkeyPatch,
):
    """Whoever released the cache (sleep, release_kv_cache_memory) restores it."""
    log: list[str] = []
    worker = _weight_update_worker(
        monkeypatch, free_bytes=0, layer_bytes=GiB, reclaimable=True, log=log
    )
    worker.model_runner.extensible_kv_cache.buffer.physical_bytes = 0
    with patch.object(gpu_worker, "set_current_vllm_config", nullcontext):
        worker.reload_weights()
    assert log == ["reload"]


def test_discarding_the_kv_cache_releases_an_extensible_one(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.v1.worker.gpu_worker import Worker

    log: list[str] = []
    monkeypatch.setattr(gpu_worker, "has_kv_transfer_group", lambda: False)
    kv_cache = SimpleNamespace(release_physical=lambda: log.append("release"))
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(extensible_kv_cache=kv_cache),
        sleep_mode_backend=SimpleNamespace(discard=lambda tags: log.append("pool")),
    )
    Worker.discard(worker, ("kv_cache",))
    assert log == ["release", "pool"]
    Worker.discard(worker, ("weights",))
    assert log == ["release", "pool", "pool"]


def test_shutdown_frees_a_model_whose_loader_references_it():
    """A loader such as ModelExpress keeps a reference to the model it loaded.
    Shutdown must drop the model-to-loader binding, or that model and its
    memory outlive an engine that ran in-process."""
    import weakref

    from torch import nn

    from vllm.model_executor.model_loader.base_loader import bind_model_loader
    from vllm.v1.worker.gpu_worker import Worker

    model = nn.Module()
    bind_model_loader(model, SimpleNamespace(model=model))
    worker = object.__new__(Worker)
    worker.profiler = None
    worker.elastic_ep_executor = SimpleNamespace(shutdown=lambda: None)
    worker.model_runner = SimpleNamespace(
        model=model, eplb_state=None, shutdown=lambda: None
    )

    worker.shutdown()
    model_ref = weakref.ref(model)
    del model, worker
    gc.collect()

    assert model_ref() is None


@create_new_process_for_each_test("spawn")
def test_startup_heap_frozen_before_weight_loading(monkeypatch):
    """Ensure objects alive before startup are frozen by the time weights
    load, so the loader and memory-profiling gc.collect() calls skip them."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    frozen_before = gc.get_freeze_count()
    frozen_at_load = 0
    load_weights = DefaultModelLoader.load_weights

    def spy_load_weights(self, model, model_config):
        nonlocal frozen_at_load
        frozen_at_load = gc.get_freeze_count()
        return load_weights(self, model, model_config)

    monkeypatch.setattr(DefaultModelLoader, "load_weights", spy_load_weights)
    LLM("facebook/opt-125m", enforce_eager=True)
    assert frozen_at_load > frozen_before


@pytest.mark.parametrize("fails", [False, True], ids=["passes", "fails"])
def test_probe_forward_leaves_serving_state(fails):
    """The engine keeps serving after a probe, so the probe leaves the KV
    connector enabled and the iteration records to the engine's own dummy
    batches."""
    connector = SimpleNamespace(disabled=False)
    connector.set_disabled = lambda disabled: setattr(connector, "disabled", disabled)

    def dummy_run(*args, **kwargs):
        connector.set_disabled(True)
        if fails:
            raise RuntimeError("injected")
        connector.set_disabled(False)

    worker = object.__new__(gpu_worker.Worker)
    worker.model_runner = SimpleNamespace(
        decode_query_len=1, kv_connector=connector, _dummy_run=dummy_run
    )
    worker.iteration_timer = Mock()

    error = worker.probe_forward()

    assert (error is not None and "injected" in error) == fails
    assert not connector.disabled
    assert not worker.iteration_timer.method_calls


@contextmanager
def _record_ctx(events: list[str], name: str):
    events.append(f"enter:{name}")
    try:
        yield
    finally:
        events.append(f"exit:{name}")


def test_load_model_isolates_weights_and_runtime_contexts(monkeypatch):
    events: list[str] = []

    def fake_load_model(
        *,
        load_dummy_weights=False,
        weights_allocation_context=None,
        runtime_allocation_context=None,
    ):
        assert weights_allocation_context is not None
        assert runtime_allocation_context is not None
        with weights_allocation_context:
            events.append("load_weights")
        with runtime_allocation_context:
            events.append("init_runtime")

    worker = _loading_worker(monkeypatch, load_model=fake_load_model)
    worker._maybe_get_memory_pool_context = lambda tag: _record_ctx(
        events, f"pool:{tag}"
    )
    worker._scoped_allocator_max_split = lambda max_split_size_mb: _record_ctx(
        events, "max_split"
    )
    worker._external_weight_charges = SimpleNamespace(
        track=lambda: _record_ctx(events, "ext_charges"), fallback_bytes=0
    )

    gpu_worker.Worker.load_model(worker)

    assert events == [
        "enter:pool:weights",
        "enter:max_split",
        "enter:ext_charges",
        "load_weights",
        "exit:ext_charges",
        "exit:max_split",
        "exit:pool:weights",
        "enter:pool:runtime",
        "init_runtime",
        "exit:pool:runtime",
    ]


def test_model_runner_load_model_scopes_weights_and_runtime_pools(monkeypatch):
    from vllm.config.compilation import CompilationMode
    from vllm.v1.worker.gpu import model_runner as mrv2

    events: list[str] = []
    dummy_model = torch.nn.Linear(2, 2)
    monkeypatch.setattr(
        mrv2,
        "get_model_loader",
        lambda _: SimpleNamespace(
            load_model=lambda **kwargs: (events.append("load_weights"), dummy_model)[1]
        ),
    )
    monkeypatch.setattr(mrv2, "log_layer_backends", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        mrv2,
        "DeviceMemoryProfiler",
        lambda: nullcontext(SimpleNamespace(consumed_memory=0)),
    )

    runner = object.__new__(mrv2.GPUModelRunner)
    runner.vllm_config = SimpleNamespace(
        load_config=SimpleNamespace(), model_config=None
    )
    runner.load_config = runner.vllm_config.load_config
    runner.parallel_config = ParallelConfig()
    runner.lora_config = None
    runner.use_aux_hidden_state_outputs = False
    runner.speculator = None
    runner.compilation_config = SimpleNamespace(mode=CompilationMode.NONE)
    runner.eplb = SimpleNamespace(prepare_load=lambda: None)
    runner.jit_warmup_registry = SimpleNamespace(activate=nullcontext)
    runner._init_runtime_state = lambda **kwargs: events.append("init_runtime")

    mrv2.GPUModelRunner.load_model(
        runner,
        weights_allocation_context=_record_ctx(events, "weights"),
        runtime_allocation_context=_record_ctx(events, "runtime"),
    )

    assert events == [
        "enter:weights",
        "load_weights",
        "exit:weights",
        "enter:runtime",
        "init_runtime",
        "exit:runtime",
    ]


class _CaptureHookRecorder:
    events: list[str]

    def before_cuda_graph_capture(self) -> None:
        self.events.append("before_capture")

    def after_cuda_graph_capture(self) -> None:
        self.events.append("after_capture")


@pytest.mark.parametrize(
    "extensible,raise_in_profile",
    [(False, False), (False, True), (True, False)],
)
def test_determine_available_memory_wraps_cudagraph_profiling_with_hooks(
    monkeypatch, extensible, raise_in_profile
):
    events: list[str] = []

    def profile_cudagraph_memory():
        events.append("profile_cudagraph_memory")
        if raise_in_profile:
            raise RuntimeError("profile capture failed")
        return 0

    worker = SimpleNamespace(
        events=events,
        _worker_extension_cls=_CaptureHookRecorder,
        vllm_config=SimpleNamespace(),
        randomize_dummy_inputs=False,
        cache_config=SimpleNamespace(
            kv_cache_memory_bytes=None,
            gpu_memory_utilization=0.9,
            resolved_gpu_memory_utilization=0.9,
            enable_extensible_kv_cache=extensible,
        ),
        model_config=SimpleNamespace(multimodal_config=None),
        parallel_config=SimpleNamespace(),
        model_runner=SimpleNamespace(
            profile_run=lambda **kwargs: None,
            model_memory_usage=0,
            profile_cudagraph_memory=profile_cudagraph_memory,
        ),
        init_snapshot=SimpleNamespace(
            free_memory=80 * GiB_bytes, total_memory=80 * GiB_bytes
        ),
        requested_memory=72 * GiB_bytes,
        _scoped_allocator_max_split=lambda **kwargs: nullcontext(),
        _reserve_dbo_workspaces=lambda: None,
    )
    profile_result = SimpleNamespace(
        after_profile=SimpleNamespace(free_memory=60 * GiB_bytes),
        total_consumed=20 * GiB_bytes,
        non_kv_cache_memory=20 * GiB_bytes,
        transient_peak_headroom=0,
    )
    monkeypatch.setattr(gpu_worker, "maybe_apply_startup_plan", lambda _: None)
    monkeypatch.setattr(
        gpu_worker,
        "memory_profiling",
        lambda *args, **kwargs: nullcontext(profile_result),
    )
    monkeypatch.setattr(gpu_worker.current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(
        gpu_worker.current_platform, "kv_cache_transient_reserve_bytes", lambda _: 0
    )
    monkeypatch.setenv("VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", "1")

    if raise_in_profile:
        with pytest.raises(RuntimeError, match="profile capture failed"):
            gpu_worker.Worker.determine_available_memory(worker)
    else:
        gpu_worker.Worker.determine_available_memory(worker)

    assert events == ["before_capture", "profile_cudagraph_memory", "after_capture"]


@pytest.mark.parametrize("raise_in_capture", [False, True])
def test_compile_or_warm_up_model_capture_hooks_and_staging_wait(
    monkeypatch, raise_in_capture
):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    events: list[str] = []
    staging_started = threading.Event()
    release_staging = threading.Event()

    def slow_stage() -> None:
        staging_started.set()
        assert release_staging.wait(timeout=5.0)
        events.append("staging_done")
        raise RuntimeError("staging error preserved")

    def capture_model() -> int:
        events.append("capture_model")
        if raise_in_capture:
            raise RuntimeError("capture failed")
        return 0

    monkeypatch.setattr(gpu_worker, "kernel_warmup", lambda worker: None)
    monkeypatch.setattr(gpu_worker, "freeze_gc_heap", lambda: None)
    monkeypatch.setattr(gpu_worker, "set_random_seed", lambda *args: None)
    monkeypatch.setattr(gpu_worker, "enable_gpu_sync_check", lambda: None)
    monkeypatch.setattr(gpu_worker, "wait_for_async_model_load", lambda model: None)
    monkeypatch.setattr(gpu_worker, "maybe_attach_gc_debug_callback", lambda: None)
    monkeypatch.setattr(gpu_worker.startup_timing, "dump", lambda: None)

    compilation_config = SimpleNamespace(
        mode=gpu_worker.CompilationMode.NONE,
        compilation_time=0.0,
        encoder_compilation_time=0.0,
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        staging_future = pool.submit(slow_stage)
        assert staging_started.wait(timeout=5.0)

        worker = SimpleNamespace(
            events=events,
            _worker_extension_cls=_CaptureHookRecorder,
            _staging_future=staging_future,
            vllm_config=SimpleNamespace(
                compilation_config=compilation_config,
                kernel_config=SimpleNamespace(enable_jit_warmup=False),
            ),
            cache_config=SimpleNamespace(
                enable_extensible_kv_cache=False, kv_cache_memory_bytes=None
            ),
            model_config=SimpleNamespace(enforce_eager=False, seed=0),
            parallel_config=SimpleNamespace(data_parallel_index=0),
            scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
            compilation_config=compilation_config,
            model_runner=SimpleNamespace(
                model=None,
                is_pooling_model=True,
                maybe_remove_all_loras=lambda lora_config: None,
                lora_config=None,
                capture_model=capture_model,
            ),
            model_share_engine=None,
            _get_cudagraph_capture_context=lambda: nullcontext(),
            _maybe_activate_jit_monitor=lambda: None,
        )

        real_wait = gpu_worker.wait

        def wait_and_release(fs):
            events.append("wait_called")
            release_staging.set()
            return real_wait(fs)

        monkeypatch.setattr(gpu_worker, "wait", wait_and_release)

        if raise_in_capture:
            with pytest.raises(RuntimeError, match="capture failed"):
                gpu_worker.Worker._compile_or_warm_up_model(worker)
        else:
            gpu_worker.Worker._compile_or_warm_up_model(worker)

        # Staging finished before capture hooks ran, and its error stays
        # inspectable via staging_status() rather than being dropped.
        assert events == [
            "wait_called",
            "staging_done",
            "before_capture",
            "capture_model",
            "after_capture",
        ]
        done, error = gpu_worker.Worker.staging_status(worker)
        assert done
        assert error is not None and "staging error preserved" in error


def test_elastic_ep_warm_and_capture_waits_for_staging(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from vllm.distributed.elastic_ep import elastic_execute

    events: list[str] = []
    staging_started = threading.Event()
    release_staging = threading.Event()

    def slow_stage() -> None:
        staging_started.set()
        assert release_staging.wait(timeout=5.0)
        events.append("staging_done")
        raise RuntimeError("stage failed")

    with ThreadPoolExecutor(max_workers=1) as pool:
        staging_future = pool.submit(slow_stage)
        assert staging_started.wait(timeout=5.0)

        worker = object.__new__(gpu_worker.Worker)
        worker._staging_future = staging_future
        worker.parallel_config = ParallelConfig()
        worker.model_runner = SimpleNamespace(
            max_num_tokens=16,
            _dummy_run=lambda *args, **kwargs: events.append("dummy_run"),
        )
        worker.compile_or_warm_up_model = lambda: events.append("compile_or_warm_up")  # type: ignore[method-assign]

        executor = elastic_execute.ElasticEPScalingExecutor(worker)
        monkeypatch.setattr(
            executor, "_release_cuda_graphs", lambda: events.append("release_graphs")
        )
        monkeypatch.setattr(executor, "_can_reuse_fused_moe_kernel", lambda: False)
        monkeypatch.setattr(executor, "_suppress_eplb", lambda: nullcontext())
        monkeypatch.setattr(elastic_execute, "unlock_workspace", lambda: None)
        monkeypatch.setattr(elastic_execute, "lock_workspace", lambda: None)
        monkeypatch.setattr(elastic_execute, "get_ep_all2all_manager", lambda: None)
        monkeypatch.setattr(
            "vllm.v1.worker.gpu.warmup.preserve_serving_state",
            lambda _runner: nullcontext(),
        )

        real_wait = gpu_worker.wait

        def wait_and_release(fs):
            events.append("wait_called")
            release_staging.set()
            return real_wait(fs)

        monkeypatch.setattr(gpu_worker, "wait", wait_and_release)

        try:
            executor.warm_and_capture()
        finally:
            executor.shutdown()

        assert events == [
            "wait_called",
            "staging_done",
            "release_graphs",
            "dummy_run",
            "compile_or_warm_up",
        ]
        done, error = worker.staging_status()
        assert done
        assert error is not None and "stage failed" in error


class _BackgroundCudaWorkerExtension:
    """Worker extension that runs unsafe-during-capture CUDA ops on a
    background thread and pauses/resumes them via capture lifecycle hooks."""

    device: torch.device

    def init_worker_extension(self) -> None:
        import threading

        self._bg_cuda_lock = threading.Lock()
        self._bg_allow_cuda = threading.Event()
        self._bg_allow_cuda.set()
        self._bg_stop = threading.Event()
        self._bg_ran_after_capture = threading.Event()
        self._bg_before_count = 0
        self._bg_after_count = 0
        self._bg_iterations = 0
        self._bg_errors: list[str] = []

        def loop() -> None:
            torch.accelerator.set_device_index(self.device)
            while not self._bg_stop.is_set():
                if not self._bg_allow_cuda.wait(timeout=0.05):
                    continue
                with self._bg_cuda_lock:
                    if self._bg_stop.is_set() or not self._bg_allow_cuda.is_set():
                        continue
                    try:
                        # Allocation + device sync reliably trigger
                        # cudaErrorStreamCaptureUnsupported if not paused.
                        t = torch.empty(1024, device=self.device)
                        t.fill_(1.0)
                        torch.accelerator.synchronize()
                        self._bg_iterations += 1
                        if self._bg_after_count > 0:
                            self._bg_ran_after_capture.set()
                    except Exception as exc:
                        self._bg_errors.append(repr(exc))
                        break

        self._bg_thread = threading.Thread(target=loop, daemon=True)
        self._bg_thread.start()

    def before_cuda_graph_capture(self) -> None:
        self._bg_before_count += 1
        self._bg_allow_cuda.clear()
        self._bg_cuda_lock.acquire()
        self._bg_ran_after_capture.clear()

    def after_cuda_graph_capture(self) -> None:
        self._bg_after_count += 1
        self._bg_cuda_lock.release()
        self._bg_allow_cuda.set()

    def get_capture_hook_state(self) -> dict[str, object]:
        # Wait briefly for at least one post-capture iteration so the test
        # confirms the background thread resumed cleanly without sleeping.
        self._bg_ran_after_capture.wait(timeout=5.0)
        return {
            "before_count": self._bg_before_count,
            "after_count": self._bg_after_count,
            "iterations": self._bg_iterations,
            "ran_after_capture": self._bg_ran_after_capture.is_set(),
            "errors": list(self._bg_errors),
        }

    def destroy_worker_extension(self) -> None:
        self._bg_stop.set()
        self._bg_allow_cuda.set()
        self._bg_thread.join(timeout=5.0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize(
    "kv_cache_kwargs",
    [{}, {"enable_extensible_kv_cache": False}],
    ids=["default", "profiled-graphs"],
)
@create_new_process_for_each_test("spawn")
def test_worker_extension_cuda_graph_capture_hooks_e2e(kv_cache_kwargs):
    """A background CUDA thread paused by before/after_cuda_graph_capture
    must not invalidate CUDA graph capture and must resume cleanly afterward."""
    from vllm import SamplingParams

    llm = LLM(
        "facebook/opt-125m",
        enforce_eager=False,
        max_model_len=64,
        gpu_memory_utilization=0.3,
        compilation_config={
            "prefill_cudagraph_capture_token_sizes": [1, 2],
            "decode_cudagraph_capture_request_sizes": [1, 2],
        },
        worker_extension_cls=f"{__name__}._BackgroundCudaWorkerExtension",
        **kv_cache_kwargs,
    )
    (state,) = llm.collective_rpc("get_capture_hook_state")
    assert state["errors"] == []
    expected_pairs = (
        2 if gpu_worker.envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS else 1
    )
    assert state["before_count"] == expected_pairs
    assert state["before_count"] == state["after_count"]
    assert state["iterations"] > 0
    assert state["ran_after_capture"] is True

    outputs = llm.generate(
        ["Hello, my name is"],
        SamplingParams(temperature=0.0, max_tokens=8),
    )
    assert len(outputs) == 1
    assert len(outputs[0].outputs[0].text) > 0
