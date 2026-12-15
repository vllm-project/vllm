# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker, model-state and bounded-history behaviour of persistent state."""

import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

import vllm.v1.worker.gpu.model_runner as model_runner_module
from tests.v1.core.utils import (
    new_kv_cache_group,
)
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.utils import torch_utils
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu import warmup
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.utils import StatePageInitializer, get_state_group_layouts

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


def _state_spec(**kwargs) -> MambaSpec:
    return MambaSpec(
        block_size=16,
        shapes=((1,), (1,)),
        dtypes=(torch.int64, torch.int64),
        mamba_type=MambaAttentionBackendEnum.PERSISTENT_STATE,
        **kwargs,
    )


# Declarations


# Page initialization and reuse


def _two_state_groups():
    """Two state groups of one layer each, whose pages are separate CPU
    tensors; the second declares initial values, the first takes zeros."""
    first = MambaManager.layer_config(_state_spec(), recomputable=False)
    second = MambaManager.layer_config(
        _state_spec(initial_values=(5, 7)), recomputable=False
    )
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            new_kv_cache_group(["a"], first),
            new_kv_cache_group(["b"], second),
        ]
    )
    context = {
        name: SimpleNamespace(
            kv_cache=[torch.full((4, 1), -1, dtype=torch.int64) for _ in range(2)]
        )
        for name in ("a", "b")
    }
    return kv_cache_config, context


def test_initializer_writes_each_groups_values_into_its_own_pages_only(monkeypatch):
    # A pinned allocation initializes the CUDA driver without PyTorch recording
    # it, so an engine process that a later test forks could not use CUDA.
    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
    kv_cache_config, context = _two_state_groups()
    initializer = StatePageInitializer.from_kv_cache_config(
        torch.device("cpu"), kv_cache_config, context
    )
    assert initializer is not None and initializer.group_ids == [0, 1]

    initializer.initialize({0: [1], 1: [2, 3]})

    a_total, a_count = (t[:, 0].tolist() for t in context["a"].kv_cache)
    b_total, b_count = (t[:, 0].tolist() for t in context["b"].kv_cache)
    assert (a_total, a_count) == ([-1, 0, -1, -1], [-1, 0, -1, -1])
    assert (b_total, b_count) == ([-1, -1, 5, 5], [-1, -1, 7, 7])


# State-group layout


def _strided_state_groups():
    """A state group whose layer's two components are views into one
    interleaved buffer, as when components share a page, beside an ordinary
    group the layout must skip."""
    layer = MambaManager.layer_config(_state_spec(), recomputable=False)
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            new_kv_cache_group(["m"], _state_spec()),
            new_kv_cache_group(["s"], layer),
        ]
    )
    buffer = torch.arange(12, dtype=torch.int64).view(4, 3)
    components = [buffer[:, 0:1], buffer[:, 1:2]]
    context = {"s": SimpleNamespace(kv_cache=components)}
    return kv_cache_config, context, buffer, components


def test_layout_gives_each_components_tensor_dtype_page_shape_and_stride():
    kv_cache_config, context, buffer, components = _strided_state_groups()

    [layout] = get_state_group_layouts(kv_cache_config, context)

    assert layout.group_id == 1
    assert list(layout.layers) == ["s"]
    for component, tensor in zip(layout.layers["s"], components, strict=True):
        assert component.tensor is tensor
        assert component.dtype == torch.int64
        assert component.page_shape == (1,)
        assert component.page_stride == 3


def test_layout_addresses_a_page_by_block_id():
    kv_cache_config, context, buffer, _ = _strided_state_groups()
    [layout] = get_state_group_layouts(kv_cache_config, context)

    total, count = layout.layers["s"]
    item = buffer.element_size()
    assert total.page(2).data_ptr() == buffer.data_ptr() + 2 * 3 * item
    assert count.page(2).data_ptr() == buffer.data_ptr() + (2 * 3 + 1) * item
    count.page(2).fill_(-1)
    assert buffer[:, 1].tolist() == [1, 4, -1, 10]


# Positions


# Per-request failure


# Startup and resume preparation


PROFILED_PEAK = 1 << 20
"""The transient peak profiling left in the KV cache's reserved headroom."""

WARMUP_PEAK = 1 << 24
"""The larger transient peak the sizing warmup reaches."""


def _warmup_worker(monkeypatch, *, accepts_synthetic_warmup: bool):
    """A worker whose warmup steps are recorded in `calls`, and whose KV cache
    sizing records the reserved headroom it is given as `("size", bytes)`."""
    calls: list = []
    monkeypatch.setattr(
        gpu_worker, "get_pp_group", lambda: SimpleNamespace(is_last_rank=False)
    )
    monkeypatch.setattr(gpu_worker, "kernel_warmup", lambda worker: None)
    monkeypatch.setattr(gpu_worker, "freeze_gc_heap", lambda: None)
    monkeypatch.setattr(gpu_worker, "maybe_attach_gc_debug_callback", lambda: None)
    monkeypatch.setattr(gpu_worker, "set_random_seed", lambda *args: None)
    monkeypatch.setattr(gpu_worker, "enable_gpu_sync_check", lambda: None)
    monkeypatch.setattr(gpu_worker, "_min_across_ranks", lambda value: value)

    def measure_kv_cache_blocks(kv_cache, *args, **kwargs):
        calls.append(("size", kv_cache.reserved_headroom_bytes))
        return 1

    monkeypatch.setattr(gpu_worker, "measure_kv_cache_blocks", measure_kv_cache_blocks)
    monkeypatch.setattr(
        torch.accelerator, "reset_peak_memory_stats", lambda device: None
    )
    monkeypatch.setattr(
        gpu_worker, "warmup_kernels", lambda *args: calls.append("warmup_kernels")
    )
    monkeypatch.setattr(
        gpu_worker,
        "run_kv_cache_sizing_warmup",
        lambda *args: calls.append("sizing_warmup"),
    )
    monkeypatch.setattr(
        gpu_worker, "preserve_serving_state", lambda runner: nullcontext()
    )
    kv_cache = SimpleNamespace(
        min_committed_blocks=1,
        reserved_headroom_bytes=PROFILED_PEAK,
        commit=lambda *args, **kwargs: None,
        release_physical=lambda: None,
        recommit=lambda: None,
    )

    def record_transient_peak():
        calls.append("record_transient_peak")
        kv_cache.reserved_headroom_bytes = max(
            kv_cache.reserved_headroom_bytes, WARMUP_PEAK
        )

    kv_cache.record_transient_peak = record_transient_peak
    compilation_config = SimpleNamespace(
        mode=gpu_worker.CompilationMode.NONE,
        compilation_time=0.0,
        encoder_compilation_time=0.0,
    )
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=compilation_config,
            kernel_config=SimpleNamespace(enable_jit_warmup=True),
        ),
        cache_config=SimpleNamespace(
            enable_extensible_kv_cache=True, kv_cache_memory_bytes=None
        ),
        model_config=SimpleNamespace(
            enforce_eager=True,
            seed=0,
            has_persistent_state=True,
            persistent_state_accepts_synthetic_warmup=accepts_synthetic_warmup,
        ),
        parallel_config=SimpleNamespace(data_parallel_index=0),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
        compilation_config=compilation_config,
        device=torch.device("cpu"),
        init_free_memory=0,
        requested_memory=0,
        model_share_engine=None,
        model_runner=SimpleNamespace(
            model=None,
            is_pooling_model=False,
            maybe_remove_all_loras=lambda lora_config: None,
            lora_config=None,
            _dummy_run=lambda num_tokens, skip_eplb: (None, None),
            _dummy_sampler_run=lambda hidden_states: None,
            model_state=SimpleNamespace(post_warmup=lambda: None),
            extensible_kv_cache=kv_cache,
            block_tables=SimpleNamespace(clear_input_block_tables=lambda: None),
        ),
        _maybe_activate_jit_monitor=lambda: None,
        execute_model=lambda *args, **kwargs: None,
        sample_tokens=lambda *args, **kwargs: None,
    )
    return worker, calls


@pytest.mark.parametrize("accepts_synthetic_warmup", [False, True])
def test_warmup_leaves_the_active_peak_tracker_as_it_found_it(
    monkeypatch, accepts_synthetic_warmup
):
    """Whether or not the model takes the synthetic warmup steps, warmup
    leaves no peak tracker active for the steps that follow it."""
    worker, _ = _warmup_worker(
        monkeypatch, accepts_synthetic_warmup=accepts_synthetic_warmup
    )

    gpu_worker.Worker._compile_or_warm_up_model(worker)

    assert gpu_worker.active_peak_tracker.get() is None


def test_failed_warmup_restores_the_active_peak_tracker(monkeypatch):
    """A warmup step that raises leaves active the tracker that was active
    before warmup, not the one warmup installed."""
    worker, _ = _warmup_worker(monkeypatch, accepts_synthetic_warmup=True)

    def fail(*args):
        raise RuntimeError("warmup step failed")

    monkeypatch.setattr(gpu_worker, "run_kv_cache_sizing_warmup", fail)
    outer = gpu_worker.PeakTracker(torch.device("cpu"))
    token = gpu_worker.active_peak_tracker.set(outer)
    try:
        with pytest.raises(RuntimeError, match="warmup step failed"):
            gpu_worker.Worker._compile_or_warm_up_model(worker)
        assert gpu_worker.active_peak_tracker.get() is outer
    finally:
        gpu_worker.active_peak_tracker.reset(token)


def test_warmup_initializes_the_state_pages_its_requests_hold():
    """A warmup step initializes its new requests' state pages."""
    runner = SimpleNamespace(state_page_initializer=SimpleNamespace(group_ids=[1]))
    output = SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(block_ids=([3], [5])),
            SimpleNamespace(block_ids=([4], [6])),
        ],
        new_state_block_ids=None,
    )

    warmup._initialize_state_pages(runner, output)

    assert output.new_state_block_ids == {1: [5, 6]}


@pytest.mark.parametrize("redirect", [False, True])
def test_warmup_requests_hold_only_the_null_block_while_writes_go_there(
    monkeypatch, redirect
):
    """While a warmup's writes go to the null block, its requests' block ids
    name only that block, as the block tables do: under the extensible KV
    cache the other pages may have no memory behind them, and a model state
    reads its requests' block ids."""
    monkeypatch.setattr(warmup, "num_committable_kv_blocks", lambda runner: 8)
    runner = SimpleNamespace(
        kv_cache_config=SimpleNamespace(block_pool_ids=[0, 0]),
        block_tables=SimpleNamespace(redirect_writes_to_null_block=redirect),
    )
    blocks = warmup._WarmupBlockIds(runner)

    held = [list(ids) for _ in range(2) for ids in blocks.alloc([1, 2])]

    if redirect:
        assert held == [[0], [0, 0], [0], [0, 0]]
    else:
        assert held == [[1], [2, 3], [4], [5, 6]]


def test_runner_shutdown_releases_the_state_pages(monkeypatch):
    """A runner that outlives its shutdown, as an in-process engine's does,
    keeps no reference to the state pages, so their memory is reclaimable."""
    monkeypatch.setattr(model_runner_module, "free_before_shutdown", lambda *_: None)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.aux_output_connector = None
    runner.vllm_config = None
    page = torch.zeros(4)
    runner.state_page_initializer = StatePageInitializer(
        torch.device("cpu"), {0: [(page, 0)]}
    )
    released = weakref.ref(page)
    del page

    runner._release_gpu_tensors()

    assert runner.state_page_initializer is None
    assert released() is None


class _GraphModelState:
    """Captures one graph and keeps the pool it was given."""

    def __init__(self) -> None:
        self.pools: list = []
        self.graph = self.output = None

    def needs_cudagraph_capture(self) -> bool:
        return True

    def capture_cudagraphs(self, *, graph_pool, stream, profile_only) -> None:
        self.pools.append(graph_pool)
        if not torch.cuda.is_available():
            return
        self.input = torch.ones(4, device="cuda")
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=graph_pool, stream=stream):
            self.output = self.input + 1

    def clear_cudagraphs(self) -> None:
        self.graph = self.output = None


def _recapture_runner(monkeypatch, *, decoder_graphs: bool) -> GPUModelRunner:
    platform = type(model_runner_module.current_platform)
    monkeypatch.setattr(platform, "_global_graph_pool", None)
    # The real context needs distributed groups.
    stream = torch.cuda.Stream() if torch.cuda.is_available() else None
    monkeypatch.setattr(
        model_runner_module,
        "graph_capture",
        lambda device: nullcontext(SimpleNamespace(stream=stream)),
    )
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runner.vllm_config = SimpleNamespace(use_cumem_cudagraph_pool=False)
    runner.model_config = SimpleNamespace(enforce_eager=False)
    runner.cudagraph_manager = SimpleNamespace(needs_capture=lambda: decoder_graphs)
    runner.model_state = _GraphModelState()
    return runner


@pytest.mark.parametrize("decoder_graphs", [False, True])
def test_recapture_replaces_the_graph_pool_only_without_decoder_graphs(
    monkeypatch, decoder_graphs
):
    """A recapture goes to a new global graph pool when the model state's
    graphs were the only ones in it, and to the decoder graphs' pool
    otherwise."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    runner = _recapture_runner(monkeypatch, decoder_graphs=decoder_graphs)
    platform = type(model_runner_module.current_platform)
    handles = iter([(0, 1), (0, 2)])
    monkeypatch.setattr(
        platform, "graph_pool_handle", lambda self: next(handles), raising=False
    )

    runner._capture_model_state_cudagraphs(profile_only=False)
    runner.recapture_model_state_graphs()

    assert runner.model_state.pools == [(0, 1), (0, 1) if decoder_graphs else (0, 2)]


@requires_cuda
@torch.inference_mode()
def test_recapture_succeeds_while_an_old_graph_output_is_referenced(monkeypatch):
    """The model state's graphs are the only ones, and a caller still holds an
    output of the old graph when the runner recaptures."""
    runner = _recapture_runner(monkeypatch, decoder_graphs=False)
    runner._capture_model_state_cudagraphs(profile_only=False)
    state = runner.model_state
    state.graph.replay()
    torch.accelerator.synchronize()
    old_output = state.output

    runner.recapture_model_state_graphs()

    state.input.fill_(3)
    state.graph.replay()
    torch.accelerator.synchronize()
    assert state.output.tolist() == [4.0] * 4
    assert old_output.tolist() == [2.0] * 4


# Bounded history


NUM_TURNS = 10_000
"""Turns each stream runs, as the design asks; a leak of one token a turn
grows a structure by tens of kilobytes over them."""
WINDOW = 24
"""Walks in the reference window: one full cycle of the input and output
lengths, straight after the queues fill, so a structure that grows for a while
and then levels off exceeds it."""
MAX_PENDING = 8
"""The default `max_pending_stream_inputs`: the inputs pending, and the turns
undelivered, that the credits allow."""


def _chunk(prompt: list[int]) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id="stream",
        prompt_token_ids=prompt,
        mm_features=None,
        sampling_params=SamplingParams(output_kind=RequestOutputKind.DELTA),
        pooling_params=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        resumable=True,
        external_req_id="stream-ext",
    )
