# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker, model-state and bounded-history behaviour of persistent state."""

import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

import vllm.v1.worker.gpu.model_runner as model_runner_module
from tests.v1.core.test_persistent_state_scheduler import (
    INPUT_DRIVEN_FACTS,
    ROW_BOUND,
    STATE_FACTS,
)
from tests.v1.core.utils import (
    new_kv_cache_group,
)
from vllm.utils import torch_utils
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.sched.output import (
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu import warmup
from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR
from vllm.v1.worker.gpu.model_runner import ExecuteModelState, GPUModelRunner
from vllm.v1.worker.gpu.model_states.interface import ModelState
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


def _model_config(**facts) -> SimpleNamespace:
    """The state facts a runner reads from its model config: `STATE_FACTS`,
    with `facts` overriding them."""
    return SimpleNamespace(**{**STATE_FACTS, **facts})


def _sampling_runner(
    monkeypatch,
    *,
    facts: dict[str, object] | None = None,
    req_ids: tuple[str, ...] = ("a", "b"),
    num_sampled: torch.Tensor | None = None,
):
    """A runner whose `sample_tokens` runs on stubs from sampling on.

    Args:
        monkeypatch: The test's monkeypatch fixture.
        facts: The model config's state facts that override `STATE_FACTS`.
        req_ids: The batch's request ids.
        num_sampled: The rows' counts the sampler returns.

    Returns:
        The runner and a record of its step: `events`, the model state's hook
        calls, the status copy and any host synchronize, in order; `outputs`,
        each `AsyncOutput` built, with the counts it would copy;
        `postprocessed`, the counts `postprocess_sampled` reads; and `waits`,
        each `wait_stream`, `wait_event` or `Event.wait` the runner stream is
        made to take.

    """
    record = SimpleNamespace(events=[], outputs=[], postprocessed=None, waits=[])
    events = record.events

    def on_runner_stream(stream) -> bool:
        # The stub runner has no main stream of its own: it runs on the
        # current stream.
        return stream is None or stream == torch.cuda.current_stream()

    for name in ("wait_stream", "wait_event"):
        stream_wait = getattr(torch.cuda.Stream, name)

        def record_stream_wait(stream, other, _wait=stream_wait, _name=name):
            if on_runner_stream(stream):
                record.waits.append(_name)
            return _wait(stream, other)

        monkeypatch.setattr(torch.cuda.Stream, name, record_stream_wait)
    event_wait = torch.cuda.Event.wait

    def record_event_wait(event, stream=None):
        if on_runner_stream(stream):
            record.waits.append("Event.wait")
        return event_wait(event, stream)

    monkeypatch.setattr(torch.cuda.Event, "wait", record_event_wait)

    class FakeAsyncOutput:
        def __init__(self, *, model_runner_output, num_sampled_tokens, **kwargs):
            self.model_runner_output = model_runner_output
            # Cloned on the runner stream: the counts the output copy reads.
            self.num_sampled_tokens = (
                None if num_sampled_tokens is None else num_sampled_tokens.clone()
            )
            self.kwargs = kwargs
            record.outputs.append(self)

        def copy_row_statuses(self):
            events.append("copy_row_statuses")

    class FakeModelState:
        postprocess_writes_kv = False

        def postprocess_state(self, *args):
            events.append("postprocess_state")

        def take_failed_requests(self):
            events.append("take_failed_requests")
            return ModelState.take_failed_requests(self)

    def postprocess_sampled(idx_mapping, sampled_tokens, counts, *args):
        if counts is not None:
            record.postprocessed = counts.clone()
        fake_state.postprocess_state()

    fake_state = FakeModelState()
    for module, name in (
        (torch.cuda, "synchronize"),
        (torch.accelerator, "synchronize"),
        (torch.cuda.Event, "synchronize"),
        (torch.cuda.Stream, "synchronize"),
    ):
        if hasattr(module, name):
            monkeypatch.setattr(
                module, name, lambda *args, **kwargs: events.append("synchronize")
            )
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.model_config = _model_config(**(facts or {}))
    runner.persistent_state = True
    runner.eplb = SimpleNamespace(step=lambda **kwargs: None)
    runner.is_last_pp_rank = True
    runner.pcp_manager = None
    runner.pp_handler = None
    runner.speculator = None
    runner.aux_output_connector = None
    runner.num_speculative_steps = 0
    runner.main_stream = None
    runner.output_copy_stream = None
    runner.check_ep_fault = None
    runner.model = SimpleNamespace(compute_logits=None)
    runner.model_state = fake_state
    runner.kv_connector = NO_OP_KV_CONNECTOR
    runner.prompt_logprobs_worker = SimpleNamespace(
        compute_prompt_logprobs=lambda *args: {},
        compute_prompt_token_id_logprobs=lambda *args: {},
    )
    runner.req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=None),
        num_computed_tokens=SimpleNamespace(gpu=None),
        prompt_len=SimpleNamespace(np=None),
    )
    input_batch = SimpleNamespace(
        req_ids=list(req_ids), idx_mapping=None, query_start_loc=None
    )
    runner.execute_model_state = ExecuteModelState(
        input_batch=input_batch,
        attn_metadata=None,
        slot_mappings_by_layer=None,
        hidden_states=object(),
        aux_hidden_states=None,
        dp_sync_state=None,
        finished_req_ids=set(),
        ec_connector_output=None,
        cudagraph_stats=None,
        num_spec_tokens_to_schedule=0,
    )
    num_rejected = None if num_sampled is None else torch.zeros_like(num_sampled)
    sampler_output = SimpleNamespace(sampled_token_ids=None, num_sampled=num_sampled)
    monkeypatch.setattr(
        runner,
        "sample",
        lambda *args: (sampler_output, num_sampled, num_rejected),
        raising=False,
    )
    monkeypatch.setattr(
        runner, "_get_num_drafted_and_verified", lambda *args: (None, None)
    )
    monkeypatch.setattr(runner, "postprocess_sampled", postprocess_sampled)
    monkeypatch.setattr(model_runner_module, "AsyncOutput", FakeAsyncOutput)
    return runner, record


# Input-driven rows


@requires_cuda
def test_runner_copies_row_statuses_after_the_state_postprocesses(monkeypatch):
    """The status copy waits for every write `postprocess_state` makes to the
    flags; neither the host nor the runner stream is made to wait."""
    num_sampled = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    runner, record = _sampling_runner(
        monkeypatch, facts=INPUT_DRIVEN_FACTS, num_sampled=num_sampled
    )

    runner.sample_tokens(None)

    assert record.events.count("copy_row_statuses") == 1
    events = record.events
    assert events.index("copy_row_statuses") > events.index("postprocess_state")
    assert "synchronize" not in events
    assert record.waits == []


@requires_cuda
def test_runner_zeroes_an_invalid_count_before_the_output_copy(monkeypatch):
    """Counts below 0 and above the row bound are invalid: the output copy and
    `postprocess_sampled` read 0 for them, and the copy gets their flags;
    neither the host nor the runner stream is made to wait."""
    num_sampled = torch.tensor(
        [-1, ROW_BOUND + 1, ROW_BOUND - 1], dtype=torch.int32, device="cuda"
    )
    runner, record = _sampling_runner(
        monkeypatch,
        facts=INPUT_DRIVEN_FACTS,
        req_ids=("negative", "over", "valid"),
        num_sampled=num_sampled,
    )

    runner.sample_tokens(None)

    [output] = record.outputs
    assert output.num_sampled_tokens.tolist() == [0, 0, ROW_BOUND - 1]
    assert record.postprocessed.tolist() == [0, 0, ROW_BOUND - 1]
    assert output.kwargs["row_bound_exceeded"].tolist() == [True, True, False]
    assert "synchronize" not in record.events
    assert record.waits == []


LAYOUT = [6, 7, 7]
"""A delivery's compacted layout: the frontier token and a two-token input."""


@requires_cuda
def test_model_state_is_removed_only_for_a_request_the_runner_holds(
    gpu_model_runner_for_requests, monkeypatch
):
    """For a state model, a new request reaches `ModelState.add_request` with no
    `ModelState.remove_request` call before it. A request the runner holds and
    receives again as new request data has its model state removed before the
    add, and its finish removes it once more. A finish of a request the runner
    does not hold, one never scheduled or one preempted earlier, makes no
    call."""
    runner = gpu_model_runner_for_requests
    monkeypatch.setattr(runner, "persistent_state", True)
    state = runner.model_state
    events: list[tuple[str, str]] = []
    add_request, remove_request = state.add_request, state.remove_request

    def record_add(req_index, new_req_data):
        events.append(("add", new_req_data.req_id))
        add_request(req_index, new_req_data)

    def record_remove(req_id):
        events.append(("remove", req_id))
        remove_request(req_id)

    monkeypatch.setattr(state, "add_request", record_add)
    monkeypatch.setattr(state, "remove_request", record_remove)
    output = SchedulerOutput.make_empty()
    output.scheduled_new_reqs = [
        NewRequestData("s", [1], [], None, None, ([0],), 0, None, prefill_token_ids=[1])
    ]

    runner.add_requests(output)
    first = list(events)
    runner.add_requests(output)
    # "s" is preempted, then finishes in a later step without running again.
    output.preempted_req_ids = {"s"}
    output.finished_req_ids = {"never-scheduled"}
    runner.finish_requests(output)
    output.preempted_req_ids = set()
    output.finished_req_ids = {"s"}
    runner.finish_requests(output)

    assert first == [("add", "s")]
    assert events == [("add", "s"), ("remove", "s"), ("add", "s"), ("remove", "s")]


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
