#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for GPUModelRunner (V2) CUDA graph memory profiling.

These exercise the orchestration of `profile_cudagraph_memory` on CPU by
building a runner via `__new__` and faking the GPU-only helpers, so the
control flow (bootstrap -> sample FULL graphs into a throwaway pool ->
extrapolate -> teardown) is covered without a GPU.
See https://github.com/vllm-project/vllm/issues/49224.
"""

import contextlib
import gc
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.utils import create_new_process_for_each_test
from vllm.compilation.counter import compilation_counter
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu import cudagraph_utils as cgu
from vllm.v1.worker.gpu import model_runner as mrv2
from vllm.v1.worker.gpu.eplb_utils import EPLBController

GLOBAL_POOL = "global-pool"
THROWAWAY_POOL = "throwaway-pool"


class _FakeCudaGraphManager:
    def __init__(
        self, needs_capture: bool, num_full_descs: int, piecewise_only: bool = False
    ) -> None:
        self._needs_capture = needs_capture
        self.pool: Any = GLOBAL_POOL
        descs = [object() for _ in range(num_full_descs)]
        if piecewise_only:
            self._capture_descs = {CUDAGraphMode.PIECEWISE: descs}
        else:
            self._capture_descs = {CUDAGraphMode.FULL: descs} if needs_capture else {}
        # Profiling hooks set by profile_cudagraph_memory.
        self._max_full_descs_to_capture: int | None = None
        self._capture_mem_samples: list[int] | None = None
        self.use_breakable_cg = False

    def needs_capture(self) -> bool:
        return self._needs_capture


def _make_profiling_runner(
    cudagraph_mode: CUDAGraphMode,
    *,
    needs_capture: bool = True,
    encoder_only: bool = False,
    num_full_descs: int = 3,
    piecewise_only: bool = False,
    captured_bytes: int = 7 << 30,
    mem_samples: list[int] | None = None,
) -> Any:
    runner: Any = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
    runner.compilation_config = SimpleNamespace(cudagraph_mode=cudagraph_mode)
    runner.cudagraph_manager = _FakeCudaGraphManager(
        needs_capture, num_full_descs, piecewise_only
    )
    runner.speculator = None
    runner.vllm_config = SimpleNamespace()
    runner.model_state = SimpleNamespace(
        supports_mm_inputs=encoder_only,
        encoder_runner=SimpleNamespace(has_cudagraph=lambda: encoder_only),
    )

    events: list[str] = []
    runner.events = events

    def _capture_model(*, profile_only: bool = False) -> int:
        assert profile_only
        events.append("capture")
        # Simulate the manager's per-FULL-graph memory sampling.
        samples = runner.cudagraph_manager._capture_mem_samples
        if samples is not None:
            samples.extend(mem_samples or [])
        return captured_bytes

    runner.capture_model = _capture_model
    return runner


class _FakePlatform:
    """Stands in for current_platform; the global graph pool is a class attr,
    matching vllm.platforms.Platform's lazy singleton."""

    _global_graph_pool: Any = GLOBAL_POOL

    @staticmethod
    def graph_pool_handle() -> Any:
        return THROWAWAY_POOL

    def get_global_graph_pool(self) -> Any:
        return type(self)._global_graph_pool


def _patch_module(monkeypatch) -> None:
    @contextlib.contextmanager
    def _fake_set_current_vllm_config(_cfg):
        yield

    _FakePlatform._global_graph_pool = GLOBAL_POOL
    monkeypatch.setattr(cgu, "set_current_vllm_config", _fake_set_current_vllm_config)
    monkeypatch.setattr(cgu, "current_platform", _FakePlatform())
    monkeypatch.setattr(
        cgu, "_init_minimal_kv_cache_for_profiling", lambda r: r.events.append("init")
    )
    monkeypatch.setattr(
        cgu, "_teardown_profiling_state", lambda r: r.events.append("teardown")
    )
    # The profiler reads free GPU memory before/after to compute what it
    # retained; default to a constant (nothing retained).
    monkeypatch.setattr(cgu.torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(
        cgu.torch.accelerator, "get_memory_info", lambda: (1 << 30, 1 << 30)
    )


def test_profile_cudagraph_memory_disabled_returns_zero(monkeypatch):
    _patch_module(monkeypatch)
    runner = _make_profiling_runner(CUDAGraphMode.NONE, needs_capture=False)
    runner.cudagraph_manager = None

    result = cgu.profile_cudagraph_memory(runner)

    assert result == 0
    # No KV-cache bootstrap or teardown when cudagraphs are disabled.
    assert runner.events == []


def test_profile_cudagraph_memory_no_graphs_tears_down(monkeypatch):
    _patch_module(monkeypatch)
    runner = _make_profiling_runner(CUDAGraphMode.FULL, needs_capture=False)

    result = cgu.profile_cudagraph_memory(runner)

    assert result == 0
    # Bootstrapped then cleaned up, without capturing or touching the pool.
    assert runner.events == ["init", "teardown"]
    assert runner.cudagraph_manager.pool == GLOBAL_POOL


def test_profile_cudagraph_memory_samples_and_extrapolates(monkeypatch):
    _patch_module(monkeypatch)
    gib = 1 << 30
    # Measured delta 1000 MiB includes the sampled FULL graphs (100 + 20 MiB).
    # Extrapolated FULL cost for 3 graphs: 100 + 2 * 20 = 140 MiB.
    runner = _make_profiling_runner(
        CUDAGraphMode.FULL,
        num_full_descs=3,
        captured_bytes=1000 * gib,
        mem_samples=[100 * gib, 20 * gib],
    )

    result = cgu.profile_cudagraph_memory(runner)

    assert result == (1000 - (100 + 20) + (100 + 2 * 20)) * gib
    # Bootstrap, capture, and teardown run in order.
    assert runner.events == ["init", "capture", "teardown"]
    # Capture must use a throwaway pool, not the persistent global pool.
    assert runner.cudagraph_manager.pool == THROWAWAY_POOL
    # FULL capture must be limited to the largest few graphs.
    assert (
        runner.cudagraph_manager._max_full_descs_to_capture
        == cgu._FULL_GRAPH_PROFILING_SAMPLES
    )


@pytest.mark.parametrize(
    "mode", [CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.NONE, CUDAGraphMode.FULL]
)
def test_profile_cudagraph_memory_piecewise_or_encoder_returns_measured(
    monkeypatch, mode
):
    _patch_module(monkeypatch)
    captured_bytes = 5 << 30
    runner = _make_profiling_runner(
        mode,
        needs_capture=mode == CUDAGraphMode.FULL_AND_PIECEWISE,
        encoder_only=mode != CUDAGraphMode.FULL_AND_PIECEWISE,
        piecewise_only=mode == CUDAGraphMode.FULL_AND_PIECEWISE,
        captured_bytes=captured_bytes,
    )
    manager = runner.cudagraph_manager
    runner.cudagraph_manager = None

    def init(r):
        r.events.append("init")
        r.cudagraph_manager = manager

    monkeypatch.setattr(cgu, "_init_minimal_kv_cache_for_profiling", init)

    result = cgu.profile_cudagraph_memory(runner)

    # No FULL graphs to sample or extrapolate: the measured delta is exact.
    assert result == captured_bytes
    assert runner.events == ["init", "capture", "teardown"]
    assert _FakePlatform._global_graph_pool == GLOBAL_POOL


@pytest.mark.parametrize("encoder_only", [False, True])
def test_profile_cudagraph_memory_tears_down_on_capture_error(
    monkeypatch, encoder_only
):
    _patch_module(monkeypatch)
    runner = _make_profiling_runner(
        CUDAGraphMode.NONE if encoder_only else CUDAGraphMode.FULL,
        needs_capture=not encoder_only,
        encoder_only=encoder_only,
    )

    def _boom(*, profile_only: bool = False) -> int:
        runner.events.append("capture")
        raise RuntimeError("capture failed")

    runner.capture_model = _boom

    try:
        cgu.profile_cudagraph_memory(runner)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected capture error to propagate")

    # Teardown still runs even if capture raises.
    assert runner.events == ["init", "capture", "teardown"]
    assert _FakePlatform._global_graph_pool == GLOBAL_POOL


def test_profile_cudagraph_memory_restores_compilation_counters(monkeypatch):
    _patch_module(monkeypatch)
    runner = _make_profiling_runner(CUDAGraphMode.FULL)

    def _capture_model(*, profile_only: bool = False) -> int:
        compilation_counter.num_cudagraph_captured += 5
        compilation_counter.num_gpu_runner_capture_triggers += 1
        return 1 << 30

    runner.capture_model = _capture_model
    captured_before = compilation_counter.num_cudagraph_captured
    triggers_before = compilation_counter.num_gpu_runner_capture_triggers

    cgu.profile_cudagraph_memory(runner)

    # Profiling captures are discarded, so they must not inflate the
    # compilation counters; the real capture_model() runs later.
    assert compilation_counter.num_cudagraph_captured == captured_before
    assert compilation_counter.num_gpu_runner_capture_triggers == triggers_before


@pytest.mark.parametrize("extensible", [False, True])
def test_model_runner_delegates_to_cudagraph_utils(monkeypatch, extensible):
    """The extensible KV cache measures the capture footprint after warmup
    instead of estimating it."""
    runner = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
    runner.cache_config = SimpleNamespace(enable_extensible_kv_cache=extensible)
    runner.eplb = EPLBController(
        SimpleNamespace(enable_eplb=False), torch.device("cpu")
    )
    monkeypatch.setattr(mrv2, "_profile_cudagraph_memory", lambda r: 42)
    assert runner.profile_cudagraph_memory() == (0 if extensible else 42)


def test_extrapolate_full_graph_memory():
    mib = 1 << 20
    # No samples (e.g. no FULL graphs): nothing to add.
    assert cgu._extrapolate_full_graph_memory([], 0) == 0
    # A single graph costs exactly its sample.
    assert cgu._extrapolate_full_graph_memory([100 * mib], 1) == 100 * mib
    # First capture + per-graph cost for the rest.
    assert (
        cgu._extrapolate_full_graph_memory([100 * mib, 20 * mib], 5)
        == (100 + 4 * 20) * mib
    )
    # Per-graph cost is floored to account for driver overhead.
    assert cgu._extrapolate_full_graph_memory([100 * mib, 0], 3) == (100 + 2 * 1) * mib


def test_profile_cudagraph_memory_clears_captured_graphs(monkeypatch):
    _patch_module(monkeypatch)
    runner = _make_profiling_runner(CUDAGraphMode.FULL_AND_PIECEWISE)

    cleared: list[str] = []
    monkeypatch.setattr(
        cgu.CUDAGraphWrapper,
        "clear_all_graphs",
        classmethod(lambda cls: cleared.append("piecewise")),
    )
    monkeypatch.setattr(
        cgu.BreakableCUDAGraphWrapper,
        "clear_all_graphs",
        classmethod(lambda cls: cleared.append("breakable")),
    )

    cgu.profile_cudagraph_memory(runner)

    # Profiling captures are discarded so the real capture re-captures them
    # against the KV cache.
    assert cleared == ["piecewise", "breakable"]


def test_profile_cudagraph_memory_redirects_wrapper_pools(monkeypatch):
    """Piecewise wrappers must capture into the throwaway pool too.

    Profiling graphs captured into the persistent global pool and then
    discarded drop the pool's use_count to 0, tripping the c10 allocator's
    create_or_incref_pool assert when the real capture reuses that pool.
    """
    _patch_module(monkeypatch)
    runner = _make_profiling_runner(CUDAGraphMode.FULL_AND_PIECEWISE)

    class _FakeWrapper:
        def __init__(self) -> None:
            self.graph_pool: Any = GLOBAL_POOL
            self.pool_during_capture: Any = None

        def clear_graphs(self) -> None:
            pass

    wrapper = _FakeWrapper()
    cgu.CUDAGraphWrapper._all_instances.add(wrapper)
    try:
        capture_model = runner.capture_model

        def _capture_model(*, profile_only: bool = False) -> int:
            wrapper.pool_during_capture = wrapper.graph_pool
            return capture_model(profile_only=profile_only)

        runner.capture_model = _capture_model

        cgu.profile_cudagraph_memory(runner)

        assert wrapper.pool_during_capture == THROWAWAY_POOL
        assert wrapper.graph_pool == GLOBAL_POOL
    finally:
        cgu.CUDAGraphWrapper._all_instances.discard(wrapper)


def test_profile_cudagraph_memory_swaps_and_drops_speculator_managers(monkeypatch):
    """Speculator cudagraph managers must also capture into the throwaway pool.

    They are created during the profiling KV-cache bootstrap, binding the
    (swapped) global graph pool, and are re-created by the real
    initialize_kv_cache; profiling-captured graphs must be dropped at
    teardown rather than released against the persistent global pool, which
    would trip the c10 create_or_incref_pool assert at the real capture.
    """
    _patch_module(monkeypatch)
    runner = _make_profiling_runner(CUDAGraphMode.FULL_AND_PIECEWISE)

    def _init(r):
        r.events.append("init")
        # Mirror production: the speculator's cudagraph managers are created
        # during the profiling KV-cache bootstrap and bind the global pool
        # (which profiling has already pointed at the throwaway pool).
        manager = cgu.CudaGraphManager.__new__(cgu.CudaGraphManager)
        manager.pool = cgu.current_platform.get_global_graph_pool()
        r.speculator = SimpleNamespace(cudagraph_manager=manager)

    monkeypatch.setattr(cgu, "_init_minimal_kv_cache_for_profiling", _init)

    pools_seen: list[Any] = []
    capture_model = runner.capture_model

    def _capture_model(*, profile_only: bool = False) -> int:
        pools_seen.append(runner.speculator.cudagraph_manager.pool)
        return capture_model(profile_only=profile_only)

    runner.capture_model = _capture_model

    cgu.profile_cudagraph_memory(runner)

    assert pools_seen == [THROWAWAY_POOL]
    assert runner.speculator.cudagraph_manager is None
    # The real global pool is restored afterwards.
    assert _FakePlatform._global_graph_pool == GLOBAL_POOL


@create_new_process_for_each_test("spawn")
@pytest.mark.skipif(
    not cgu.current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
def test_profile_cudagraph_memory_frees_throwaway_pool(monkeypatch):
    """Profiling graph memory must be freed before teardown completes."""

    @contextlib.contextmanager
    def _fake_set_current_vllm_config(_cfg):
        yield

    runner = _make_profiling_runner(CUDAGraphMode.FULL_AND_PIECEWISE)
    runner.compilation_config.static_forward_context = {}
    runner.model_state = SimpleNamespace(supports_mm_inputs=False)
    runner.cache_config = SimpleNamespace(num_gpu_blocks=1)
    runner.kv_caches = []
    runner.attn_groups = []
    runner.kv_cache_config = SimpleNamespace()
    runner.lora_config = None
    runner.maybe_remove_all_loras = lambda _: None
    allocation_bytes = 64 << 20
    memory: dict[str, int] = {}

    torch.accelerator.synchronize()
    gc.collect()
    torch.accelerator.empty_cache()
    memory["before"] = torch.accelerator.memory_reserved()

    def _init(r):
        r.events.append("init")
        kv_cache = torch.empty(allocation_bytes, dtype=torch.uint8, device="cuda")
        r.kv_caches = [kv_cache]
        r.compilation_config.static_forward_context = {
            "layer": SimpleNamespace(kv_cache=kv_cache)
        }
        manager = cgu.CudaGraphManager.__new__(cgu.CudaGraphManager)
        manager.pool = cgu.current_platform.get_global_graph_pool()
        r.speculator = SimpleNamespace(cudagraph_manager=manager)

    def _capture_model(*, profile_only: bool = False) -> int:
        for owner in (
            runner.cudagraph_manager,
            runner.speculator.cudagraph_manager,
        ):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=owner.pool):
                output = torch.empty(allocation_bytes, dtype=torch.uint8, device="cuda")
                output.fill_(1)
            owner.profiling_resources = (graph, output)
        torch.accelerator.synchronize()
        memory["captured"] = torch.accelerator.memory_reserved()
        return memory["captured"] - memory["before"]

    monkeypatch.setattr(cgu, "set_current_vllm_config", _fake_set_current_vllm_config)
    monkeypatch.setattr(cgu, "_init_minimal_kv_cache_for_profiling", _init)
    runner.capture_model = _capture_model

    cgu.profile_cudagraph_memory(runner)
    memory["after"] = torch.accelerator.memory_reserved()

    assert memory["captured"] - memory["before"] >= 3 * allocation_bytes
    assert memory["after"] == memory["before"]


def test_teardown_profiling_state_clears_mamba_align_metadata(monkeypatch):
    """The Mamba align context built for the profiling KVCacheConfig must be
    dropped at teardown; the real (e.g. PP-projected) config may place Mamba
    layers into a different group layout."""
    runner: Any = mrv2.GPUModelRunner.__new__(mrv2.GPUModelRunner)
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.model_state = SimpleNamespace(
        supports_mm_inputs=False,
        _mamba_ctx=object(),
    )
    runner.cache_config = SimpleNamespace(num_gpu_blocks=1)
    runner.kv_caches = []
    runner.attn_groups = []
    runner.kv_cache_config = SimpleNamespace()
    runner.cudagraph_manager = object()
    runner.lora_config = None
    runner.maybe_remove_all_loras = lambda _: None

    monkeypatch.setattr(cgu.torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(cgu.torch.accelerator, "empty_cache", lambda: None)

    cgu._teardown_profiling_state(runner)

    assert runner.model_state._mamba_ctx is None


def test_cache_skips_sample_capture_only_after_success(monkeypatch, tmp_path):
    from vllm.v1.worker.gpu import cudagraph_estimate as ce

    _patch_module(monkeypatch)
    monkeypatch.setenv("VLLM_CUDAGRAPH_MEMORY_ESTIMATE_CACHE", "1")
    monkeypatch.setattr(mrv2.current_platform, "is_cuda", lambda: True)
    group = SimpleNamespace(rank=0, cpu_group=None)
    monkeypatch.setattr(mrv2, "get_world_group", lambda: group)
    monkeypatch.setattr(ce, "get_world_group", lambda: group)
    path = tmp_path / "key.json"
    monkeypatch.setattr(ce, "_estimate_path", lambda *args: path)
    monkeypatch.setattr(ce, "_runtime_factors", lambda r: {})
    runner = _make_profiling_runner(CUDAGraphMode.FULL)
    runner.vllm_config.model_config = SimpleNamespace(
        trust_remote_code=False, model_class_overrides={}
    )
    runner.cache_config = SimpleNamespace(enable_extensible_kv_cache=False)
    runner.parallel_config = SimpleNamespace(enable_elastic_ep=False)
    runner.device = torch.device("cpu")
    runner.eplb = EPLBController(SimpleNamespace(enable_eplb=False), runner.device)

    estimate = runner.profile_cudagraph_memory()
    assert estimate > 0 and runner.events == ["init", "capture", "teardown"]
    assert not path.exists()
    runner.cudagraph_estimate.confirm(estimate)

    runner.events.clear()
    assert runner.profile_cudagraph_memory() == estimate
    assert runner.events == []
    # Concurrent engines can still see the confirmed entry during capture.
    assert path.exists()
    assert runner.profile_cudagraph_memory() == estimate
    assert runner.events == []


def test_portable_estimate_key(tmp_path, monkeypatch):
    import shutil

    from transformers import Qwen3Config

    from vllm.config import ModelConfig, VllmConfig
    from vllm.v1.worker.gpu import cudagraph_estimate as ce

    model_dir = tmp_path / "original"
    Qwen3Config(num_hidden_layers=2).save_pretrained(model_dir)
    moved_model = tmp_path / "moved"
    shutil.copytree(model_dir, moved_model)
    monkeypatch.setattr(ce, "_device_identity", lambda device: ("GPU", 80))
    monkeypatch.setattr(torch.cuda.nccl, "version", lambda: (2, 28))
    monkeypatch.setattr(ce, "_code_identity", lambda: {"vllm": "code"})
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "cache"))

    def config(model_dir):
        return VllmConfig(model_config=ModelConfig(model=str(model_dir)))

    def path(config, rank=0):
        return ce._estimate_path(config, torch.device("cpu"), rank, {})

    original = config(model_dir)
    before = path(original)
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "moved-cache"))
    monkeypatch.setenv("HOME", str(tmp_path / "other-home"))
    monkeypatch.setenv("VLLM_PORT", "9642")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    moved = config(moved_model)
    moved.model_config.renderer_num_workers += 1
    after = path(moved)
    assert before.name == after.name and before.parent != after.parent
    assert path(moved, rank=1).name != after.name

    for owner, field, value in (
        (moved.model_config, "dtype", torch.float32),
        (moved.cache_config, "gpu_memory_utilization", 0.61),
        (moved.cache_config, "cache_dtype", "fp8"),
        (moved.scheduler_config, "max_num_seqs", 7),
        (moved.scheduler_config, "max_num_scheduled_tokens", 24),
        (moved.parallel_config, "tensor_parallel_size", 2),
        (moved.compilation_config, "cudagraph_capture_sizes", [1, 4]),
        (moved.compilation_config, "use_breakable_cudagraph", True),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(owner, field, value)
            assert path(moved).name != after.name, field

    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    assert path(moved).name != after.name


@pytest.mark.parametrize(
    "contents",
    [
        b"{",
        b"\xff",
        b"[]",
        b'{"key":"other"}',
        b'{"key":"k","estimate":true,"captured":12}',
    ],
)
def test_bad_estimate_reprofiles_and_repairs(tmp_path, contents):
    from vllm.v1.worker.gpu.cudagraph_estimate import CUDAGraphEstimate

    path = tmp_path / "k.json"
    path.write_bytes(contents)
    entry = CUDAGraphEstimate(path)
    assert entry.profile(lambda: 100, None) == 100
    entry.confirm(105)
    assert (
        CUDAGraphEstimate(path).profile(lambda: pytest.fail("reprofiled"), None) == 100
    )


def test_estimate_atomic_replace_and_capture_growth(tmp_path, monkeypatch):
    from threading import Event, Thread

    from vllm.utils import file_utils
    from vllm.v1.worker.gpu.cudagraph_estimate import CUDAGraphEstimate

    path = tmp_path / "rank.json"
    CUDAGraphEstimate(path, 100).confirm(90)
    old = path.read_bytes()
    entered, release = Event(), Event()
    replace = file_utils.os.replace

    def delayed(src, dst):
        entered.set()
        assert release.wait(10)
        replace(src, dst)

    monkeypatch.setattr(file_utils.os, "replace", delayed)
    writer = Thread(target=CUDAGraphEstimate(path, 200).confirm, args=(150,))
    writer.start()
    try:
        assert entered.wait(10)
        assert path.read_bytes() == old
    finally:
        release.set()
        writer.join()
    assert set(tmp_path.iterdir()) <= {path, path.with_suffix(".json.lock")}
    # A warm start skips throwaway sample capture, so its first-capture delta
    # (185) can exceed 1.1x the seed's post-sample delta (150) while staying
    # within the reserved estimate (200); keep the entry until it exceeds both.
    warm = CUDAGraphEstimate(path)
    assert warm.profile(lambda: pytest.fail("miss"), None) == 200
    warm.confirm(185)
    assert path.exists()
    entry = CUDAGraphEstimate(path)
    assert entry.profile(lambda: pytest.fail("miss"), None) == 200
    entry.confirm(210)
    assert not path.exists()


def _estimate_rank(rank, root):
    from datetime import timedelta

    import torch.distributed as dist

    from vllm.v1.worker.gpu.cudagraph_estimate import CUDAGraphEstimate

    dist.init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        path = root / f"rank-{rank}.json"
        entry = CUDAGraphEstimate(path)
        if rank == 0:
            CUDAGraphEstimate(path, 42).confirm(42)
        assert entry.profile(lambda: 100 + rank, dist.group.WORLD) == 100 + rank
        entry.confirm(100)
        assert (
            CUDAGraphEstimate(path).profile(
                lambda: pytest.fail("miss"), dist.group.WORLD
            )
            == 100 + rank
        )
        # The other rank opted out or could not identify its local install.
        local = CUDAGraphEstimate(path if rank == 0 else None)
        assert local.profile(lambda: 200 + rank, dist.group.WORLD) == 200 + rank
    finally:
        dist.destroy_process_group()


def test_estimate_all_ranks_profile_on_partial_hit(tmp_path):
    torch.multiprocessing.spawn(_estimate_rank, args=(tmp_path,), nprocs=2)


@pytest.mark.skipif(
    not torch.version.cuda or not torch.cuda.is_available(),
    reason="CUDA graph capture requires NVIDIA GPUs",
)
@create_new_process_for_each_test()
def test_fixed_kv_restart_uses_estimate_for_generation(
    vllm_runner, tmp_path, monkeypatch
):
    from vllm import envs

    envs.disable_envs_cache()
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_ENABLE_STARTUP_PLAN", "0")
    monkeypatch.setenv("VLLM_CUDAGRAPH_MEMORY_ESTIMATE_CACHE", "1")
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    options = dict(
        enable_extensible_kv_cache=False,
        max_model_len=128,
        max_num_seqs=4,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 4],
        },
    )
    with vllm_runner("Qwen/Qwen3-0.6B", **options) as llm:
        first = llm.generate_greedy(["One plus one is"], max_tokens=4)
    assert list((tmp_path / "cudagraph_memory_estimate").glob("*.json"))
    monkeypatch.setattr(
        mrv2,
        "_profile_cudagraph_memory",
        lambda runner: pytest.fail("unchanged restart repeated sample capture"),
    )
    with vllm_runner("Qwen/Qwen3-0.6B", **options) as llm:
        assert llm.generate_greedy(["One plus one is"], max_tokens=4) == first
    assert list((tmp_path / "cudagraph_memory_estimate").glob("*.json"))


def test_failed_capture_only_discards_its_own_measurement(tmp_path):
    from vllm.v1.worker.gpu.cudagraph_estimate import CUDAGraphEstimate

    path = tmp_path / "key.json"
    CUDAGraphEstimate(path, 120).confirm(100)
    first = CUDAGraphEstimate(path)
    assert first.profile(lambda: pytest.fail("miss"), None) == 120
    CUDAGraphEstimate(path, 125).confirm(110)
    with (
        pytest.raises(RuntimeError, match="failed capture"),
        first.invalidate_on_capture_error(),
    ):
        raise RuntimeError("failed capture")
    second = CUDAGraphEstimate(path)
    assert second.profile(lambda: pytest.fail("miss"), None) == 125
    with (
        pytest.raises(RuntimeError, match="failed capture"),
        second.invalidate_on_capture_error(),
    ):
        raise RuntimeError("failed capture")
    assert not path.exists()


def test_build_digest_memo_tracks_bytes_across_moves(tmp_path, monkeypatch):
    import os
    import shutil

    from vllm.v1.worker.gpu import cudagraph_estimate as ce

    root = tmp_path / "install"
    root.mkdir()
    kernel = root / "op.cuh"
    kernel.write_bytes(b"old kernel")
    memo = tmp_path / "memo.json"
    files = {"pkg/op.cuh": kernel}
    before = ce._installed_digest(files, memo)
    with monkeypatch.context() as patch:
        patch.setattr(ce, "_hash_sources", lambda files: pytest.fail("reread build"))
        assert ce._installed_digest(files, memo) == before

    moved = tmp_path / "elsewhere"
    shutil.copytree(root, moved)
    kernel = moved / kernel.name
    files = {"pkg/op.cuh": kernel}
    os.utime(kernel, ns=(1, 1))
    assert ce._installed_digest(files, memo) == before
    kernel.write_bytes(b"new kernel")
    os.utime(kernel, ns=(1, 1))
    assert ce._installed_digest(files, memo) != before
