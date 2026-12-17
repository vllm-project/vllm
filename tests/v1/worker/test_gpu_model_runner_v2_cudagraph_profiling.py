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
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.utils import create_new_process_for_each_test
from vllm.compilation.counter import compilation_counter
from vllm.config.compilation import CUDAGraphMode
from vllm.device_allocator import MemAllocator, get_mem_allocator_instance
from vllm.distributed.device_communicators import pynccl_allocator
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu import cudagraph_utils as cgu
from vllm.v1.worker.gpu import model_runner as mrv2
from vllm.v1.worker.gpu.eplb_utils import EPLBController
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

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
    runner.model_config = SimpleNamespace(enforce_eager=False)
    runner.model_state = SimpleNamespace(
        supports_mm_inputs=encoder_only,
        encoder_runner=SimpleNamespace(has_cudagraph=lambda: encoder_only),
        needs_cudagraph_capture=lambda: False,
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
    runner.model_state = SimpleNamespace(
        supports_mm_inputs=False, needs_cudagraph_capture=lambda: False
    )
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
        needs_cudagraph_capture=lambda: False,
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


# The model-state hooks through the real estimate and the real warmup. A
# scenario is a model-state class and engine arguments for facebook/opt-125m
# with dummy weights, under the default `cudagraph_mode` and with the
# extensible KV cache off so that the estimate runs. `_observe_opt` starts it
# once, in a new process, with the real constructors, and returns plain data
# that the tests below assert on.

MiB = 1 << 20
START_TIMEOUT = 900
# What a recording model state seeds torch's generator with in `post_warmup`.
_POST_WARMUP_SEED = 1234567

# (hook, info) per recorded call, in call order.
_HOOK_CALLS: list[tuple[str, dict]] = []
# The exceptions the recording model states raised, in order.
_RAISED: list[BaseException] = []
# The recording workers built in this process.
_WORKERS: list[Any] = []
# (profile_only, bytes) for each `capture_model` call of a recording runner.
_CAPTURE_RESULTS: list[tuple[bool, int]] = []


class _HookError(RuntimeError):
    """What a recording model state raises when asked to fail."""


def _record(hook: str, **info: Any) -> dict:
    _HOOK_CALLS.append((hook, info))
    return info


def _allocator_settings() -> str:
    """The device allocator's settings string, as the worker reads it; empty
    when the allocator has no such settings."""
    if torch.cuda.memory.get_allocator_backend() != "native":
        return ""
    get_settings = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    if get_settings is not None:
        return get_settings()
    return torch.cuda.memory._snapshot()["allocator_settings"][
        "PYTORCH_CUDA_ALLOC_CONF"
    ]


def _runner() -> mrv2.GPUModelRunner:
    return _WORKERS[-1].model_runner


class _RecordingModelState(DefaultModelState):
    """Records the hook calls. It keeps the default capture predicate."""

    captures = False
    # Device memory `prepare_execution_memory` allocates and keeps.
    execution_bytes = 0
    # Whether `capture_cudagraphs` also captures a graph, replayed after the
    # engine sleeps.
    captures_graph = False
    fails: frozenset[str] = frozenset()

    def _maybe_fail(self, hook: str) -> None:
        if hook in self.fails:
            error = _HookError(f"{hook} failed")
            _RAISED.append(error)
            raise error

    def initialize_kv_cache(self, kv_cache_config, block_tables) -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        _record("initialize_kv_cache")

    def _sleep_pool(self) -> MemAllocator | None:
        """The sleep-mode allocator, or `None` without sleep mode."""
        if not self.model_config.enable_sleep_mode:
            return None
        return get_mem_allocator_instance()

    def prepare_execution_memory(self) -> None:
        from vllm.config import get_current_vllm_config_or_none

        info = _record(
            "prepare_execution_memory",
            config_set=get_current_vllm_config_or_none() is not None,
            allocator_settings=_allocator_settings(),
            kv_cache_exists=hasattr(_runner(), "kv_cache_config"),
        )
        sleep_pool = self._sleep_pool()
        in_sleep_pool = sleep_pool.get_current_usage() if sleep_pool is not None else 0
        torch.accelerator.synchronize(self.device)
        free = torch.accelerator.get_memory_info(self.device)[0]
        self._execution_memory = torch.empty(
            self.execution_bytes, dtype=torch.uint8, device=self.device
        )
        torch.accelerator.synchronize(self.device)
        info["device_bytes_taken"] = (
            free - torch.accelerator.get_memory_info(self.device)[0]
        )
        if sleep_pool is not None:
            info["sleep_pool_bytes_taken"] = (
                sleep_pool.get_current_usage() - in_sleep_pool
            )
        self._maybe_fail("prepare_execution_memory")

    def capture_inner_cudagraphs(self, *args, **kwargs) -> None:
        super().capture_inner_cudagraphs(*args, **kwargs)
        _record("capture_inner_cudagraphs")
        self._maybe_fail("capture_inner_cudagraphs")

    def needs_cudagraph_capture(self) -> bool:
        _record("needs_cudagraph_capture")
        return self.captures

    def capture_cudagraphs(self, *, graph_pool, stream, profile_only) -> None:
        info = _record(
            "capture_cudagraphs",
            profile_only=profile_only,
            graphs_captured=compilation_counter.num_cudagraph_captured,
            stream_is_current=torch.cuda.current_stream(self.device) == stream,
            # The pool that NCCL symmetric memory returns to during capture.
            graph_pool_is_nccl_pool=graph_pool is not None
            and graph_pool == pynccl_allocator._graph_pool_id,
        )
        # A fresh allocation: with the caching allocator emptied, the 64 MiB
        # cannot come out of memory that an earlier capture left reserved.
        torch.accelerator.synchronize(self.device)
        torch.accelerator.empty_cache()
        free = torch.accelerator.get_memory_info(self.device)[0]
        reserved = torch.accelerator.memory_reserved(self.device)
        self._scratch = torch.zeros(64 * MiB, dtype=torch.uint8, device=self.device)
        torch.accelerator.synchronize(self.device)
        info["device_bytes_taken"] = (
            free - torch.accelerator.get_memory_info(self.device)[0]
        )
        info["reserved_bytes_taken"] = (
            torch.accelerator.memory_reserved(self.device) - reserved
        )
        if self.captures_graph:
            # The same graph in both calls. Its 64 MiB output needs new memory
            # in the graph pool.
            sleep_pool = self._sleep_pool()
            in_sleep_pool = (
                sleep_pool.get_current_usage() if sleep_pool is not None else 0
            )
            self._graph_input = torch.zeros(1, device=self.device)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, pool=graph_pool, stream=stream):
                self._graph_output = self._graph_input.expand(16 * MiB) * 2 + 1
            if sleep_pool is not None:
                info["sleep_pool_bytes_taken"] = (
                    sleep_pool.get_current_usage() - in_sleep_pool
                )

    def clear_cudagraphs(self) -> None:
        _record(
            "clear_cudagraphs", kv_cache_exists=hasattr(_runner(), "kv_cache_config")
        )
        self._scratch = None
        self._graph = self._graph_output = None
        self._maybe_fail("clear_cudagraphs")

    @torch.inference_mode()
    def replay_graph(self, value: float) -> tuple[float, float]:
        """Replay the serving call's graph on `value`; return the minimum
        and the maximum of its output."""
        assert self._graph is not None and self._graph_output is not None
        self._graph_input.fill_(value)
        self._graph.replay()
        return self._graph_output.min().item(), self._graph_output.max().item()

    def dummy_sampler_run(self, sampler, hidden_states) -> bool:
        _record("dummy_sampler_run")
        return super().dummy_sampler_run(sampler, hidden_states)

    def post_warmup(self) -> None:
        _record("post_warmup")
        # The worker resets the seed after this hook, so the hook may change
        # the global random state.
        torch.manual_seed(_POST_WARMUP_SEED)
        self._maybe_fail("post_warmup")

    def shutdown(self) -> None:
        runner = _runner()
        _record(
            "shutdown",
            kv_cache_exists=hasattr(runner, "kv_cache_config"),
            kv_caches=len(getattr(runner, "kv_caches", [])),
        )
        self._execution_memory = None
        self._graph = self._graph_output = None


class _CapturingModelState(_RecordingModelState):
    """A model state that captures graphs of its own."""

    captures = True


class _InnerCaptureAndReleaseFailModelState(_CapturingModelState):
    fails = frozenset({"capture_inner_cudagraphs", "clear_cudagraphs"})


class _ExecutionMemoryModelState(_CapturingModelState):
    """It keeps 1 GiB of execution memory."""

    execution_bytes = 1024 * MiB


class _SleepModelState(_ExecutionMemoryModelState):
    """It also captures a graph that is replayed after the engine sleeps."""

    captures_graph = True


class _RecordingRunner(mrv2.GPUModelRunner):
    """The standard runner. It records each `profile_run` call at entry, each
    profiling forward pass and what each `capture_model` returns."""

    def profile_run(self, randomize_inputs: bool = False) -> None:
        _record("profile_run", allocator_settings=_allocator_settings())
        super().profile_run(randomize_inputs)

    def _dummy_run(self, num_tokens: int, *args: Any, **kwargs: Any):
        if kwargs.get("is_profile"):
            _record("profiling_forward")
        return super()._dummy_run(num_tokens, *args, **kwargs)

    def capture_model(self, *, profile_only: bool = False) -> int:
        captured = super().capture_model(profile_only=profile_only)
        _CAPTURE_RESULTS.append((profile_only, int(captured)))
        return captured


class _RecordingWorker(gpu_worker.Worker):
    """The standard worker with a recording runner."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        _WORKERS.append(self)

    def _make_model_runner(self) -> mrv2.GPUModelRunner:
        return _RecordingRunner(self.vllm_config, self.device)


_OPT = dict(
    model="facebook/opt-125m",
    base="vllm.model_executor.models.opt.OPTForCausalLM",
    max_model_len=64,
)


def _opt(state: type[DefaultModelState], *, start: str = "estimate", **engine_args):
    return dict(state=state, start=start, engine_args={**_OPT, **engine_args})


_OPT_SCENARIOS = {
    "default-predicate": _opt(_RecordingModelState),
    "capturing": _opt(_CapturingModelState),
    "inner-capture-and-release-fail": _opt(_InnerCaptureAndReleaseFailModelState),
    "capturing-start": _opt(_CapturingModelState, start="engine"),
    "capturing-none": _opt(
        _CapturingModelState, compilation_config={"cudagraph_mode": "NONE"}
    ),
    "eager-start": _opt(_CapturingModelState, start="engine", enforce_eager=True),
    "capturing-sleep-start": _opt(
        _SleepModelState,
        start="engine",
        enable_sleep_mode=True,
        sleep_mode_offload_cudagraph=True,
    ),
    "execution": _opt(_ExecutionMemoryModelState),
    "execution-fixed": _opt(
        _ExecutionMemoryModelState, kv_cache_memory_bytes=256 * MiB
    ),
    "execution-fixed-sleep": _opt(
        _ExecutionMemoryModelState,
        enable_sleep_mode=True,
        kv_cache_memory_bytes=256 * MiB,
    ),
}


def _observe_opt(name: str) -> dict:
    """Start scenario `name` in this process and return what was observed."""
    import logging

    from vllm import ModelRegistry
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.import_utils import resolve_obj_by_qualname
    from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
    from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.executor.uniproc_executor import UniProcExecutor

    scenario = _OPT_SCENARIOS[name]
    model_state_cls = scenario["state"]
    engine_args = {
        "worker_cls": f"{__name__}.{_RecordingWorker.__qualname__}",
        **scenario["engine_args"],
    }

    class RecordingModel(resolve_obj_by_qualname(engine_args.pop("base"))):  # type: ignore[misc]
        @classmethod
        def get_model_state_cls(cls) -> type[DefaultModelState]:
            return model_state_cls

    ModelRegistry.register_model("RecordingModel", RecordingModel)
    config = EngineArgs(
        hf_overrides={"architectures": ["RecordingModel"]},
        load_format="dummy",
        max_num_seqs=2,
        enable_extensible_kv_cache=False,
        **engine_args,
    ).create_engine_config()
    seen: dict = dict(
        error=None,
        seed=config.model_config.seed,
        cudagraph_mode=config.compilation_config.cudagraph_mode.name,
        extensible_kv_cache=config.cache_config.enable_extensible_kv_cache,
    )

    def failure(error: BaseException) -> dict:
        """The exception that failed startup, and the index in `_RAISED` of the
        first recorded exception in its chain of causes."""
        chain: list[BaseException] = []
        cause: BaseException | None = error
        while cause is not None and cause not in chain:
            chain.append(cause)
            cause = cause.__cause__ or cause.__context__
        raised = [i for i, e in enumerate(_RAISED) if any(e is c for c in chain)]
        return dict(
            type=type(error).__name__,
            message=str(error),
            raised=raised[0] if raised else None,
        )

    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    logging.getLogger("vllm").addHandler(handler)

    if scenario["start"] == "engine":
        try:
            core = EngineCore(
                vllm_config=config, executor_class=UniProcExecutor, collect_stats=False
            )
        except Exception as error:
            seen["error"] = failure(error)
            seen["calls"] = list(_HOOK_CALLS)
            return seen
        seen["startup_calls"] = len(_HOOK_CALLS)
        runner = _runner()
        seen["after_startup"] = dict(
            initial_seed=torch.initial_seed(),
            runner_needs_capture=runner.needs_cudagraph_capture(),
        )
        try:
            if config.model_config.sleep_mode_offload_cudagraph:
                core.sleep(level=1)
                core.wake_up()
                state = runner.model_state
                assert isinstance(state, _RecordingModelState)
                seen["after_wake"] = dict(graph_output=state.replay_graph(3.0))
        finally:
            core.shutdown()
        seen["after_shutdown"] = dict(
            kv_cache_exists=hasattr(runner, "kv_cache_config"),
            model_state_dropped=not hasattr(runner, "model_state"),
        )
        seen["calls"] = list(_HOOK_CALLS)
    else:
        executor = UniProcExecutor(config)
        try:
            # What the engine core does before it profiles memory.
            layer_configs = executor.get_kv_cache_layer_configs()
            layout = resolve_kv_cache_layout(
                config,
                executor.get_supported_kv_cache_layouts(),
                [lc for layers in layer_configs for lc in layers.values()],
            )
            groups = get_global_kv_cache_groups(config, layer_configs)
            config.adjust_dcp_kv_cache_interleave_size(groups)
            executor.set_kv_cache_layout(
                layout.name, config.parallel_config.cp_kv_cache_interleave_size
            )
            _HOOK_CALLS.clear()
            try:
                executor.determine_available_memory()
            except Exception as error:
                seen["error"] = failure(error)
            worker = executor.driver_worker.worker
            runner = worker.model_runner
            seen["after_estimate"] = dict(
                estimate=getattr(worker, "cudagraph_memory_estimate", None),
                runner_needs_capture=runner.needs_cudagraph_capture(),
                allocator_settings=_allocator_settings(),
                **{
                    name: getattr(worker, name, None)
                    for name in (
                        "requested_memory",
                        "available_kv_cache_memory_bytes",
                        "total_consumed",
                        "peak_activation_memory",
                    )
                },
            )
            # The estimate's calls only: the shutdown below has its own hook.
            seen["calls"] = list(_HOOK_CALLS)
        finally:
            executor.shutdown()

    seen["capture_results"] = list(_CAPTURE_RESULTS)
    seen["logged_raised"] = sorted(
        {
            index
            for record in records
            if record.exc_info and record.exc_info[2] is not None
            for index, error in enumerate(_RAISED)
            if record.exc_info[1] is error
        }
    )
    return seen


@pytest.fixture(scope="module")
def opt_started():
    """Returns what `_observe_opt` saw of a scenario. Each scenario starts
    once per module, in a new spawned process; a start that failed is not
    repeated, and every test of its scenario fails with its error."""
    observed: dict[str, dict | Exception] = {}

    def start(name: str) -> dict:
        if name not in observed:
            with ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                try:
                    observed[name] = pool.submit(_observe_opt, name).result(
                        timeout=START_TIMEOUT
                    )
                except Exception as error:
                    observed[name] = error
        seen = observed[name]
        if isinstance(seen, Exception):
            raise RuntimeError(f"scenario {name!r} did not start") from seen
        return seen

    return start


def _hooks(seen: dict) -> list[str]:
    return [hook for hook, _ in seen["calls"]]


def _infos(seen: dict, hook: str) -> list[dict]:
    return [info for called, info in seen["calls"] if called == hook]


_GRAPH_HOOKS = {"capture_cudagraphs", "clear_cudagraphs"}

_NEEDS_DEVICE = pytest.mark.skipif(
    not cgu.current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)


@_NEEDS_DEVICE
def test_estimate_calls_no_capture_hook_with_the_default_predicate(opt_started):
    """A model state that keeps the default predicate gets no capture call
    and no `clear_cudagraphs` call, although the estimate captured the
    runner's decoder graphs, and its inner graphs, over a temporary KV
    cache."""
    seen = opt_started("default-predicate")
    assert seen["cudagraph_mode"] != "NONE" and not seen["extensible_kv_cache"]
    assert seen["after_estimate"]["estimate"] > 0
    assert "initialize_kv_cache" in _hooks(seen)
    assert "capture_inner_cudagraphs" in _hooks(seen)
    assert not _GRAPH_HOOKS & set(_hooks(seen))


@_NEEDS_DEVICE
def test_estimate_captures_model_state_graphs_after_the_decoder_graphs(opt_started):
    """With decoder graphs to capture, `capture_model` calls
    `capture_cudagraphs` once, with `profile_only=True`, after the decoder
    graphs and the model state's inner graphs, on the stream of the runner's
    `graph_capture` context. The estimate's teardown then calls
    `clear_cudagraphs` once, while the temporary KV cache still exists."""
    seen = opt_started("capturing")
    (capture,) = _infos(seen, "capture_cudagraphs")
    assert capture["profile_only"] is True
    assert capture["graphs_captured"] > 0
    assert capture["stream_is_current"] is True
    hooks = _hooks(seen)
    assert hooks.index("capture_inner_cudagraphs") < hooks.index("capture_cudagraphs")
    assert hooks.count("clear_cudagraphs") == 1
    assert hooks.index("capture_cudagraphs") < hooks.index("clear_cudagraphs")
    (clear,) = _infos(seen, "clear_cudagraphs")
    assert clear["kv_cache_exists"] is True


@_NEEDS_DEVICE
def test_capture_result_includes_what_the_model_state_call_added(opt_started):
    """The call precedes `capture_model`'s last free-memory reading: the
    graph memory it returns exceeds what the same capture returns without a
    model-state call by the 64 MiB the call kept, less an allowance of 8 MiB
    for allocator rounding between the two starts."""
    seen = opt_started("capturing")
    (capture,) = _infos(seen, "capture_cudagraphs")
    assert capture["reserved_bytes_taken"] >= 64 * MiB
    assert capture["device_bytes_taken"] >= 64 * MiB
    ((profile_only, captured),) = seen["capture_results"]
    ((_, without_call),) = opt_started("default-predicate")["capture_results"]
    assert profile_only is True
    # Both figures, for the record of a failure.
    assert captured - without_call >= (64 - 8) * MiB, (captured, without_call)


@_NEEDS_DEVICE
def test_model_state_alone_captures_into_the_nccl_graph_pool(opt_started):
    """With `cudagraph_mode` NONE only the model state captures. Its
    `graph_pool` is the pool that NCCL symmetric memory returns to during
    capture, which the runner sets for the call although no decoder capture
    set it before."""
    seen = opt_started("capturing-none")
    assert seen["error"] is None and seen["cudagraph_mode"] == "NONE"
    (capture,) = _infos(seen, "capture_cudagraphs")
    assert capture["graphs_captured"] == 0
    assert capture["graph_pool_is_nccl_pool"] is True


@_NEEDS_DEVICE
def test_sleep_offloads_model_state_graphs_and_restores_them(opt_started):
    """With sleep mode offloading CUDA graphs, the serving call's
    `graph_pool` is the sleep-mode allocator's graph pool: the graph the
    model state captures into it is held by that allocator, and replays
    correctly after the engine sleeps and wakes up."""
    seen = opt_started("capturing-sleep-start")
    assert seen["error"] is None
    (serving,) = [
        info for info in _infos(seen, "capture_cudagraphs") if not info["profile_only"]
    ]
    assert serving["sleep_pool_bytes_taken"] > 0
    assert seen["after_wake"] == dict(graph_output=(7.0, 7.0))


@_NEEDS_DEVICE
def test_eager_start_never_asks_the_model_state_to_capture(opt_started):
    """With `enforce_eager`, startup never asks a capturing model state's
    `needs_cudagraph_capture`, calls neither graph hook, and still calls
    `post_warmup` once."""
    seen = opt_started("eager-start")
    assert seen["error"] is None
    hooks = _hooks(seen)
    assert "needs_cudagraph_capture" not in hooks
    assert not _GRAPH_HOOKS & set(hooks)
    assert seen["after_startup"]["runner_needs_capture"] is False
    assert hooks.count("post_warmup") == 1


@_NEEDS_DEVICE
def test_runner_capture_failure_outranks_a_failed_release(opt_started):
    """When the runner's own capture raised and `clear_cudagraphs` then
    raises too, the capture's exception is the one that propagates, and the
    exception from `clear_cudagraphs` is logged with its traceback."""
    seen = opt_started("inner-capture-and-release-fail")
    assert (seen["error"]["type"], seen["error"]["raised"]) == ("_HookError", 0)
    assert _hooks(seen).count("clear_cudagraphs") == 1
    assert seen["logged_raised"] == [1]


@_NEEDS_DEVICE
def test_start_captures_then_calls_post_warmup_once(opt_started):
    """A model state that captures gets, in the worker's warmup, one
    `profile_only=False` capture, then the sampler warmup, then `post_warmup`
    once. `post_warmup` seeds torch's generator with a value of its own;
    after startup the generator's seed is the configured one, so the worker
    reset the seed after the hook."""
    seen = opt_started("capturing-start")
    startup = seen["calls"][: seen["startup_calls"]]
    hooks = [hook for hook, _ in startup]
    serving = [
        index
        for index, (hook, info) in enumerate(startup)
        if hook == "capture_cudagraphs" and not info["profile_only"]
    ]
    assert len(serving) == 1
    assert _hooks(seen).count("post_warmup") == 1
    last_sampler_warmup = len(hooks) - 1 - hooks[::-1].index("dummy_sampler_run")
    assert serving[0] < last_sampler_warmup < hooks.index("post_warmup")
    assert seen["seed"] != _POST_WARMUP_SEED
    assert seen["after_startup"]["initial_seed"] == seen["seed"]


# Execution memory: `prepare_execution_memory` and the profiled budget.


@_NEEDS_DEVICE
@pytest.mark.parametrize("scenario", ["execution-fixed"])
def test_execution_memory_is_prepared_once_before_the_profiling_pass(
    opt_started, scenario
):
    """With a fixed KV cache budget, `prepare_execution_memory` runs once,
    before the profiling forward pass and before any KV cache exists."""
    seen = opt_started(scenario)
    assert seen["error"] is None
    hooks = _hooks(seen)
    assert hooks.count("prepare_execution_memory") == 1
    (prepared,) = _infos(seen, "prepare_execution_memory")
    assert prepared["kv_cache_exists"] is False
    assert hooks.index("prepare_execution_memory") < hooks.index("profiling_forward")


@_NEEDS_DEVICE
def test_execution_memory_is_prepared_before_the_split_limit(opt_started):
    """With a profiled budget the worker calls the hook itself, before
    `profile_run`, with the current vLLM configuration set and at the
    allocator settings of the process; it limits block splitting afterwards,
    for the profiling pass, and restores the settings after it."""
    seen = opt_started("execution")
    hooks = _hooks(seen)
    assert hooks.index("prepare_execution_memory") < hooks.index("profile_run")
    (prepared,) = _infos(seen, "prepare_execution_memory")
    (profiling,) = _infos(seen, "profile_run")
    assert prepared["config_set"] is True
    assert "max_split_size_mb" in profiling["allocator_settings"]
    assert "max_split_size_mb" not in prepared["allocator_settings"]
    assert (
        seen["after_estimate"]["allocator_settings"] == (prepared["allocator_settings"])
    )


@_NEEDS_DEVICE
def test_execution_memory_is_counted_once_in_the_profiled_budget(opt_started):
    """The 1 GiB that the hook keeps is inside the memory-profiling window:
    the consumption the worker measured holds it once, and the KV cache
    budget is what was requested less that consumption and the peak
    activation memory, which includes the graph-memory estimate."""
    seen = opt_started("execution")
    (prepared,) = _infos(seen, "prepare_execution_memory")
    after = seen["after_estimate"]
    assert prepared["device_bytes_taken"] >= 1024 * MiB
    without = opt_started("capturing")["after_estimate"]
    added = after["total_consumed"] - without["total_consumed"]
    # An allowance of 64 MiB for allocator rounding between the two starts.
    assert abs(added - 1024 * MiB) < 64 * MiB, (added, prepared)
    assert after["peak_activation_memory"] >= after["estimate"] >= 64 * MiB
    budget = (
        after["requested_memory"]
        - after["total_consumed"]
        - after["peak_activation_memory"]
    )
    assert abs(after["available_kv_cache_memory_bytes"] - budget) < 1


@_NEEDS_DEVICE
@pytest.mark.parametrize("scenario", ["capturing-sleep-start", "execution-fixed-sleep"])
def test_execution_memory_is_in_the_sleep_mode_pool(opt_started, scenario):
    """With sleep mode, the worker calls `prepare_execution_memory` in its
    runtime memory pool, with a profiled and with a fixed KV cache budget, so
    the sleep-mode allocator holds the 1 GiB the hook keeps."""
    seen = opt_started(scenario)
    assert seen["error"] is None
    (prepared,) = _infos(seen, "prepare_execution_memory")
    assert prepared["sleep_pool_bytes_taken"] >= 1024 * MiB


# `shutdown`: before the runner releases the KV cache.


@_NEEDS_DEVICE
def test_runner_shutdown_calls_the_hook_before_it_releases_the_kv_cache(
    opt_started,
):
    """`GPUModelRunner.shutdown` calls the model state's `shutdown` while
    the KV cache still exists, and releases the KV cache and the model state
    afterwards."""
    seen = opt_started("capturing-start")
    (hook,) = _infos(seen, "shutdown")
    assert hook["kv_cache_exists"] is True
    assert hook["kv_caches"] > 0
    assert seen["after_shutdown"] == dict(
        kv_cache_exists=False, model_state_dropped=True
    )
