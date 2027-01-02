# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-request GPU state held by a standard state layer, end to end.

The dummy-model plugin's `StubPersistentStateForCausalLM` emits a function of
every token the request has fed it and ends each turn with EOS, so a lost,
shared, uninitialized or doubly written state changes the tokens. Its
input-driven variant returns, for each input's row, tokens that depend on
every input the stream has applied.
"""

import asyncio
import gc
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import cast

import pytest
import torch
from vllm_add_dummy_model import my_persistent_state as stub
from vllm_add_dummy_model.my_persistent_state import expected_turns, without_eos

from tests.utils import create_new_process_for_each_test
from vllm import LLM, ModelRegistry, SamplingParams
from vllm.config import ModelConfig
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.protocol import StreamingInput
from vllm.inputs import TokensPrompt
from vllm.plugins import load_general_plugins
from vllm.sampling_params import RequestOutputKind
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.core_client import InprocClient
from vllm.v1.engine.exceptions import StreamAdmissionError
from vllm.v1.executor.uniproc_executor import UniProcExecutor

INPUTS = [[10, 20, 30], [40, 50], [60]]
MAX_TOKENS = 16
STUB_ARCH = "StubPersistentStateForCausalLM"
NO_WARMUP_ARCH = "StubNoWarmupPersistentStateForCausalLM"
CHUNKED_ARCH = "StubChunkedPrefillPersistentStateForCausalLM"
INPUT_DRIVEN_ARCH = "StubInputDrivenPersistentStateForCausalLM"
INITIAL_TOTAL = 5

INPUT_COMPLETE = 5
"""`FinishReason.INPUT_COMPLETE` as it crosses the engine-core protocol."""

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


def _engine_kwargs(arch: str = STUB_ARCH, **hf_overrides) -> dict:
    return dict(
        model="facebook/opt-125m",
        hf_overrides={"architectures": [arch], **hf_overrides},
        load_format="dummy",
        max_model_len=256,
        max_num_seqs=2,
        # The null block plus one 16-byte state page per running request. The
        # cap is load-bearing: sized from device memory, a 16-byte page gives
        # a block count in the billions, and the scheduler's block pool holds
        # one host object per block.
        num_gpu_blocks_override=3,
    )


def _shutdown(llm: LLM) -> None:
    """End the engine core this `LLM` started, then drop the object."""
    llm.llm_engine.engine_core.shutdown()
    del llm
    gc.collect()


@contextmanager
def _llm(**kwargs) -> Iterator[LLM]:
    llm = LLM(**kwargs)
    try:
        yield llm
    finally:
        _shutdown(llm)


def _register_no_warmup_arch() -> None:
    """Register the stub variants the plugin does not, and the input-driven
    stub where the plugin is not installed."""
    for arch in (NO_WARMUP_ARCH, CHUNKED_ARCH, INPUT_DRIVEN_ARCH):
        if arch not in ModelRegistry.get_supported_archs():
            ModelRegistry.register_model(
                arch, f"vllm_add_dummy_model.my_persistent_state:{arch}"
            )


@contextmanager
def _in_process_llm(
    arch: str = STUB_ARCH, *, hf_overrides: dict | None = None, **kwargs
) -> Iterator[LLM]:
    """An engine in this process, so a test can read the stub's `EVENTS`;
    `hf_overrides` adds to or replaces the stub's own.

    Without an extensible KV cache, which refuses the block-count override
    the stub's 16-byte page needs; the sizing warmup is covered by the worker
    tests.
    """
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    _register_no_warmup_arch()
    _clear_stub_records()
    engine_kwargs = _engine_kwargs(
        arch, **{"stub_initial_total": INITIAL_TOTAL, **(hf_overrides or {})}
    )
    with _llm(**{**engine_kwargs, **kwargs}) as llm:
        yield llm


def _clear_stub_records() -> None:
    for records in (
        stub.EVENTS,
        stub.PREFILL_STARTS,
        stub.PAGES,
        stub.PROMPTS,
        stub.LAYOUTS_AT_CAPTURE,
        stub.CAPTURES,
        stub.FORWARDS,
        stub.STATUS_SLOTS,
    ):
        records.clear()


def _runner(llm: LLM):
    client = llm.llm_engine.engine_core
    assert isinstance(client, InprocClient)
    executor = client.engine_core.model_executor
    assert isinstance(executor, UniProcExecutor)
    return executor.driver_worker.worker.model_runner


@pytest.mark.parametrize(
    ("arch", "declared"),
    [
        (STUB_ARCH, (True, True, frozenset({"eos"}), False, "turn", None)),
        (NO_WARMUP_ARCH, (False, False, frozenset({"eos"}), False, "turn", None)),
        (CHUNKED_ARCH, (True, True, frozenset({"eos"}), True, "turn", None)),
    ],
)
def test_model_config_exposes_the_state_declarations(arch, declared):
    load_general_plugins()
    _register_no_warmup_arch()
    config = ModelConfig(
        model="facebook/opt-125m", hf_overrides={"architectures": [arch]}
    )
    assert config.has_persistent_state
    assert (
        config.persistent_state_reads_positions,
        config.persistent_state_accepts_synthetic_warmup,
        config.persistent_state_resumable_stops,
        config.persistent_state_chunked_prefill,
        config.persistent_state_stream_mode,
        config.persistent_state_max_row_output_tokens,
    ) == declared


def test_model_config_exposes_the_input_driven_declarations():
    load_general_plugins()
    _register_no_warmup_arch()
    config = ModelConfig(
        model="facebook/opt-125m", hf_overrides={"architectures": [INPUT_DRIVEN_ARCH]}
    )
    assert config.has_persistent_state
    assert (
        config.persistent_state_stream_mode,
        config.persistent_state_max_row_output_tokens,
    ) == ("input_driven", stub.ROW_BOUND)


def _config_for(model_cls) -> ModelConfig:
    arch = model_cls.__name__
    ModelRegistry.register_model(arch, model_cls)
    return ModelConfig(
        model="facebook/opt-125m", hf_overrides={"architectures": [arch]}
    )


class _InputDrivenChunkedStub(stub.StubInputDrivenPersistentStateForCausalLM):
    persistent_state_chunked_prefill = True


class _InputDrivenUnboundedStub(stub.StubInputDrivenPersistentStateForCausalLM):
    persistent_state_max_row_output_tokens = None


class _InputDrivenZeroBoundStub(stub.StubInputDrivenPersistentStateForCausalLM):
    persistent_state_max_row_output_tokens = 0


class _InputDrivenLanguageDetectionStub(stub.StubInputDrivenPersistentStateForCausalLM):
    supports_explicit_language_detection = True


@pytest.mark.parametrize(
    ("model_cls", "attribute"),
    [
        (_InputDrivenChunkedStub, "persistent_state_chunked_prefill"),
        (_InputDrivenUnboundedStub, "persistent_state_max_row_output_tokens"),
        (_InputDrivenZeroBoundStub, "persistent_state_max_row_output_tokens"),
        (_InputDrivenLanguageDetectionStub, "supports_explicit_language_detection"),
    ],
)
def test_configuration_refuses_an_input_driven_model_it_cannot_serve(
    model_cls, attribute
):
    """Chunked prefill splits the input one row applies whole, the row bound
    sizes every row's output, and a model of the mode runs no separate
    language-detection request: the caller names the language, or the model
    identifies it inside the stream."""
    load_general_plugins()
    with pytest.raises(
        ValueError, match=rf"{attribute}.*is not supported for this model"
    ):
        _config_for(model_cls)


WATCHDOG = 120
"""Seconds before a streaming test counts as hung."""


async def _stream(
    llm: AsyncLLM,
    request_id: str,
    inputs: list[list[int]] = INPUTS,
    *,
    hold: asyncio.Event | None = None,
    turns_done: asyncio.Event | None = None,
    park_before: frozenset[int] = frozenset(),
) -> list[list[int]]:
    """Stream `inputs` and return each turn's tokens. With `hold`, the input
    iterator stays open after its last input until `hold` is set, so the
    stream stays held, parked; `turns_done` is set once every input's turn has
    ended. The input at each index in `park_before` waits until every earlier
    turn has ended, so the stream parks before it."""
    num_ended = [0]
    turn_ended = asyncio.Event()

    async def stream_inputs():
        for index, prompt in enumerate(inputs):
            while index in park_before and num_ended[0] < index:
                turn_ended.clear()
                await turn_ended.wait()
            # Copies: the output processor extends a request's prompt in place.
            yield StreamingInput(prompt=TokensPrompt(prompt_token_ids=list(prompt)))
        if hold is not None:
            await hold.wait()

    params = SamplingParams(
        temperature=0, max_tokens=MAX_TOKENS, output_kind=RequestOutputKind.DELTA
    )
    turns: list[list[int]] = [[]]
    async for output in llm.generate(stream_inputs(), params, request_id):
        completion = output.outputs[0]
        turns[-1].extend(completion.token_ids)
        if completion.finish_reason is not None and not output.finished:
            turns.append([])
            num_ended[0] += 1
            turn_ended.set()
            if turns_done is not None and len(turns) == len(inputs) + 1:
                turns_done.set()
    return [without_eos(turn) for turn in turns if turn]


async def _stream_in_waves(
    llm: AsyncLLM,
    inputs: list[list[list[int]]],
    park_before: frozenset[int] = frozenset(),
) -> list[list[list[int]]]:
    """Stream each entry of `inputs`, at most `max_num_seqs` (two) at a time.
    While two streams are held, a third is refused with `active_limit`; once
    the oldest ends, the next stream takes its row."""
    results: list = [None] * len(inputs)
    pending = list(range(len(inputs)))
    held: dict[int, tuple[asyncio.Future, asyncio.Event]] = {}
    while pending or held:
        while pending and len(held) < 2:
            index = pending.pop(0)
            hold, turns_done = asyncio.Event(), asyncio.Event()
            task = asyncio.ensure_future(
                _stream(
                    llm,
                    f"stream-{index}",
                    inputs[index],
                    hold=hold,
                    turns_done=turns_done,
                    park_before=park_before,
                )
            )
            waiter = asyncio.ensure_future(turns_done.wait())
            await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
            if not waiter.done():
                waiter.cancel()
                task.result()
                raise AssertionError(f"stream-{index} ended before its turns")
            held[index] = (task, hold)
        if pending:
            with pytest.raises(StreamAdmissionError) as excinfo:
                await _stream(llm, "refused", inputs[pending[0]])
            assert excinfo.value.reason == "active_limit"
        oldest = min(held)
        task, hold = held.pop(oldest)
        hold.set()
        results[oldest] = await task
    return results


@pytest.mark.asyncio
async def test_positions_stay_absolute_across_compacted_turns():
    llm = AsyncLLM.from_engine_args(
        AsyncEngineArgs(**_engine_kwargs(stub_reads_positions=True))
    )
    try:
        expected = expected_turns(
            INPUTS, llm.model_config.get_vocab_size(), reads_positions=True
        )
        result = await asyncio.wait_for(_stream(llm, "stream"), WATCHDOG)
        assert result == expected
    finally:
        llm.shutdown()


@create_new_process_for_each_test("spawn")
def test_model_reported_failure_ends_only_its_request():
    with _llm(**_engine_kwargs()) as llm:
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        params = SamplingParams(temperature=0, max_tokens=MAX_TOKENS)
        healthy = [1, 2, 3]
        failing = [4, stub.FAIL_TOKEN, 6]
        outputs = llm.generate(
            [{"prompt_token_ids": healthy}, {"prompt_token_ids": failing}], params
        )
    assert outputs[0].outputs[0].finish_reason == "stop"
    assert (
        without_eos(outputs[0].outputs[0].token_ids)
        == expected_turns([healthy], vocab_size)[0]
    )
    assert outputs[1].outputs[0].finish_reason == "error"


@create_new_process_for_each_test("spawn")
def test_startup_runs_no_request_through_a_model_that_declines_warmup():
    with _in_process_llm(NO_WARMUP_ARCH):
        assert [event for event in stub.EVENTS if event[0] == "add"] == []


@create_new_process_for_each_test("spawn")
def test_warmup_requests_read_initialized_pages():
    with _in_process_llm():
        assert stub.PREFILL_STARTS
        assert set(stub.PREFILL_STARTS) == {INITIAL_TOTAL}


@create_new_process_for_each_test("spawn")
def test_full_wake_after_deep_sleep_recaptures_model_state_graphs_once():
    with _in_process_llm(enable_sleep_mode=True) as llm:
        ready = len(stub.EVENTS)
        llm.sleep(level=1)
        llm.wake_up(tags=["weights"])
        assert stub.EVENTS[ready:] == []
        llm.wake_up(tags=["kv_cache"])
        assert stub.EVENTS[ready:] == [("clear",), ("capture", False)]
        # A wake of an awake engine remaps nothing.
        llm.wake_up()
        assert stub.EVENTS[ready:] == [("clear",), ("capture", False)]


# Runner CUDA graphs over state pages


PAGE_INPUTS = [[10, 20, 30], [40, 50], [60], [70, 80]]
"""A first turn, a park before the second input, and two inputs sent back to
back, so the fourth normally queues behind the third and folds into it."""


@requires_cuda
@pytest.mark.asyncio
async def test_stream_keeps_its_page_and_address_until_its_terminal_finish(
    monkeypatch,
):
    """Three streams through two pages: every turn of a stream, after a park
    and through compaction, runs on the block id and device addresses of its
    first turn; the two held streams use different pages, and the third gets
    a page only after a stream ends."""
    # The worker's page records come back through a function sent by RPC.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    llm = AsyncLLM.from_engine_args(AsyncEngineArgs(**_engine_kwargs()))
    try:
        expected = expected_turns(PAGE_INPUTS, llm.model_config.get_vocab_size())
        results = await asyncio.wait_for(
            _stream_in_waves(llm, [PAGE_INPUTS] * 3, park_before=frozenset({1})),
            WATCHDOG,
        )

        def recorded_pages(worker):
            from vllm_add_dummy_model import my_persistent_state

            return dict(my_persistent_state.PAGES)

        [pages] = await llm.engine_core.collective_rpc_async(recorded_pages)
    finally:
        llm.shutdown()
    assert results == [expected] * 3
    per_stream = []
    for index in range(3):
        [entries] = [v for k, v in pages.items() if k.startswith(f"stream-{index}")]
        # One entry per turn; RPC returns each tuple as a list.
        assert len(entries) == len(PAGE_INPUTS)
        offsets = [offset for _, _, offset in entries]
        # Every later turn was compacted, and the page stayed.
        assert offsets[0] == 0 and all(o > 0 for o in offsets[1:]), offsets
        pages_held = {
            (block_id, tuple(addresses)) for block_id, addresses, _ in entries
        }
        assert len(pages_held) == 1, entries
        per_stream.append(pages_held.pop())
    first, second, third = per_stream
    assert first != second
    # The third opened once the first ended, on the page the first released.
    assert third == first


# An engine core driven in this process, one step at a time


def _engine_core(llm: LLM) -> EngineCore:
    client = llm.llm_engine.engine_core
    assert isinstance(client, InprocClient)
    return client.engine_core


def _core_input(
    request_id: str,
    prompt: list[int],
    *,
    resumable: bool = True,
    continuation: bool = False,
) -> EngineCoreRequest:
    """A greedy input as the engine core receives it: an opener, a
    continuation, a close (`resumable=False, continuation=True`) or, with
    neither flag, a single request."""
    params = SamplingParams(
        temperature=0, max_tokens=MAX_TOKENS, output_kind=RequestOutputKind.DELTA
    )
    params.update_from_generation_config({}, eos_token_id=stub.EOS_TOKEN_ID)
    return EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=list(prompt),
        mm_features=None,
        sampling_params=params,
        pooling_params=None,
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        resumable=resumable,
        continuation=continuation,
    )


def _close(request_id: str) -> EngineCoreRequest:
    """The close as `AsyncLLM` sends it: a one-token `[0]` final request."""
    return _core_input(request_id, [0], resumable=False, continuation=True)


class _CoreDriver:
    """Steps an in-process engine core and collects each request's tokens per
    turn and the request ids each nonempty step scheduled.

    Streams are routed as `AsyncLLM` routes them: `admit` admits the stream
    with no prompt, and every input, the first and the close included, is a
    continuation of it, so the first input resumes the admitted stream and
    records its row reservation. Because the test adds each input between
    steps, the order of every input relative to every stop is fixed: an
    input added while its stream runs queues and folds at the turn's stop,
    and one added while the stream is parked resumes it. `InprocClient`
    refuses streaming inputs for a state model because the engine-core
    process owns the stream guards and terminal outputs; these tests read
    neither.

    For the input-driven mode, `reports` keeps the tokens of each output that
    finishes with `INPUT_COMPLETE` (a stream's completion reports, a plain
    request's finishing output), `terminals` each request's terminal output
    and `outputs` every output. `overlaps[i]` holds the ids in `batches[i]`
    that had a row in a step still in flight when core scheduled it, so a
    stream with two rows in flight at once appears there.
    """

    def __init__(self, core: EngineCore) -> None:
        self.core = core
        self.scheduler = cast(Scheduler, core.scheduler)
        self.turns: dict[str, list[list[int]]] = {}
        self.reports: dict[str, list[list[int]]] = {}
        self.terminals: dict[str, EngineCoreOutput] = {}
        self.outputs: dict[str, list[EngineCoreOutput]] = {}
        self.batches: list[frozenset[str]] = []
        self.overlaps: list[frozenset[str]] = []
        self.num_steps = 0
        schedule = self.scheduler.schedule

        def recording_schedule(*args, **kwargs):
            in_flight = {
                req_id
                for _, scheduled, _ in core.batch_queue or ()
                for req_id in scheduled.num_scheduled_tokens
            }
            output = schedule(*args, **kwargs)
            if output.num_scheduled_tokens:
                batch = frozenset(output.num_scheduled_tokens)
                self.batches.append(batch)
                self.overlaps.append(batch & in_flight)
            return output

        self.scheduler.schedule = recording_schedule  # type: ignore[method-assign]

    def add(self, request: EngineCoreRequest) -> None:
        req, wave = self.core.preprocess_add_request(request)
        self.core.add_request(req, wave)

    def admit(self, request_id: str) -> None:
        assert self.core.admit_stream(_core_input(request_id, [])) is None

    def send(self, request_id: str, prompt: list[int]) -> None:
        """The next input of the admitted stream `request_id`."""
        self.add(_core_input(request_id, prompt, continuation=True))

    def open(self, request_id: str, inputs: list[list[int]]) -> None:
        """Admit the stream `request_id` and send it `inputs`."""
        self.admit(request_id)
        for prompt in inputs:
            self.send(request_id, prompt)

    def step(self) -> None:
        outputs, model_executed = self.core.step_fn()
        self.core.post_step(model_executed)
        self.num_steps += 1
        for engine_core_outputs in (outputs or {}).values():
            for output in engine_core_outputs.outputs:
                self.outputs.setdefault(output.request_id, []).append(output)
                turns = self.turns.setdefault(output.request_id, [[]])
                turns[-1].extend(output.new_token_ids)
                if output.finish_reason is not None:
                    turns.append([])
                if output.terminal:
                    self.terminals[output.request_id] = output
                elif output.finish_reason == INPUT_COMPLETE:
                    reports = self.reports.setdefault(output.request_id, [])
                    reports.append(list(output.new_token_ids))

    def run_until(self, done: Callable[[], bool], max_steps: int = 200) -> None:
        for _ in range(max_steps):
            if done():
                return
            self.step()
        raise AssertionError(f"not done after {max_steps} steps")

    def run_until_idle(self) -> None:
        """Step until core holds no request and has no step in flight."""
        self.run_until(
            lambda: not self.scheduler.has_requests() and not self.core.batch_queue
        )

    def run_until_reported(self, request_id: str, num_reports: int) -> None:
        """Step until core has published `num_reports` completion reports for
        `request_id`."""
        self.run_until(lambda: len(self.reports.get(request_id, [])) >= num_reports)

    def num_turns_ended(self, request_id: str) -> int:
        return len(self.turns.get(request_id, [[]])) - 1

    def tokens(self, request_id: str) -> list[list[int]]:
        """Each ended turn's tokens, EOS excluded."""
        return [without_eos(turn) for turn in self.turns[request_id][:-1]]

    def published(self, request_id: str) -> list[int]:
        """Every token core published for `request_id`, in order."""
        outputs = self.outputs.get(request_id, [])
        return [token for output in outputs for token in output.new_token_ids]


GRAPH_MODES = ("FULL_DECODE_ONLY",)
GRAPH_PROMPTS = [[1, 2, 3], [40, 50]]


def _page_values(runner, block_ids) -> dict[int, tuple[int, ...]]:
    [layout] = runner.model_state.state_group_layouts
    [components] = layout.layers.values()
    return {
        block_id: tuple(int(c.page(block_id).item()) for c in components)
        for block_id in block_ids
    }


RESOLVED_MODES = {"FULL_DECODE_ONLY": CUDAGraphMode.FULL_DECODE_ONLY}


def _graph_kwargs(cudagraph_mode: str | None) -> dict:
    """Engine arguments for a runner graph mode with compilation off, or for an
    eager run when `cudagraph_mode` is None. A piecewise mode uses breakable
    CUDA graphs, around which the stub's state update runs eagerly."""
    if cudagraph_mode is None:
        return {"enforce_eager": True}
    if CUDAGraphMode[cudagraph_mode].requires_piecewise_compilation():
        os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"
    return {
        "compilation_config": {
            "mode": CompilationMode.NONE,
            "cudagraph_mode": cudagraph_mode,
        }
    }


def _count_steps(runner) -> list[int]:
    """Count the runner's `execute_model` calls from now on, in the one entry
    of the returned list."""
    execute_model = runner.execute_model
    num_steps = [0]

    def counting_execute_model(*args, **kwargs):
        num_steps[0] += 1
        return execute_model(*args, **kwargs)

    runner.execute_model = counting_execute_model
    return num_steps


def _assert_graphs_replayed(
    cudagraph_mode: str | None,
    resolved: CUDAGraphMode,
    forwards: list[tuple[int, int]],
    num_steps: int,
) -> None:
    """An eager run (`cudagraph_mode` None) ran a decode-only step through the
    Python model forward; under a graph mode, core resolved the mode it should
    and no decode-only step ran the forward, so each replayed a graph."""
    decode_only_eager = [f for f in forwards if f[0] > 0 and f[1] == 0]
    if cudagraph_mode is None:
        assert decode_only_eager
        return
    assert resolved == RESOLVED_MODES[cudagraph_mode], resolved
    # Unverified on hardware for breakable piecewise graphs: assumes a
    # replayed graph runs no Python model forward.
    assert decode_only_eager == [], (
        "a decode-only step ran the Python model forward, so it did not "
        f"replay a graph (resolved {resolved}, forwards {forwards})"
    )
    assert len(forwards) < num_steps, (
        f"every one of {num_steps} steps ran the Python model forward, so "
        f"none replayed a graph (resolved {resolved}, forwards {forwards})"
    )


@requires_cuda
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("cudagraph_mode", GRAPH_MODES)
def test_runner_graph_replays_each_row_on_its_own_page(cudagraph_mode):
    """Two requests on different pages decode together through a runner graph
    captured with compilation off, and produce the tokens and page contents of
    the stub's eager semantics, which the eager arm (`None`) checks too; the
    page no request holds keeps its contents."""
    # The null block, a page per row, and a page no request is given.
    with _in_process_llm(
        num_gpu_blocks_override=4, **_graph_kwargs(cudagraph_mode)
    ) as llm:
        runner = _runner(llm)
        resolved = runner.compilation_config.cudagraph_mode
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        all_pages = [1, 2, 3]
        before = _page_values(runner, all_pages)
        stub.PAGES.clear()
        stub.PROMPTS.clear()
        stub.FORWARDS.clear()
        num_steps = _count_steps(runner)
        params = SamplingParams(temperature=0, max_tokens=MAX_TOKENS)
        outputs = llm.generate([{"prompt_token_ids": p} for p in GRAPH_PROMPTS], params)
        torch.accelerator.synchronize()
        page_of = {
            stub.PROMPTS[req_id]: entries[0][0]
            for req_id, entries in stub.PAGES.items()
        }
        after = _page_values(runner, all_pages)
        forwards = list(stub.FORWARDS)

    turns = [
        expected_turns([prompt], vocab_size, initial_total=INITIAL_TOTAL)[0]
        for prompt in GRAPH_PROMPTS
    ]
    assert [without_eos(o.outputs[0].token_ids) for o in outputs] == turns
    assert sorted(page_of) == sorted(tuple(p) for p in GRAPH_PROMPTS)
    assert len(set(page_of.values())) == len(GRAPH_PROMPTS)
    for prompt, turn in zip(GRAPH_PROMPTS, turns, strict=True):
        expected_page = (INITIAL_TOTAL + sum(prompt) + sum(turn), stub.TURN_LEN - 1)
        assert after[page_of[tuple(prompt)]] == expected_page, prompt
    [spare] = set(all_pages) - set(page_of.values())
    assert after[spare] == before[spare]
    _assert_graphs_replayed(cudagraph_mode, resolved, forwards, num_steps[0])


def _expected_rows(
    inputs: list[list[int]], vocab_size: int, *, reads_positions: bool = False
) -> list[list[int]]:
    """Each input's row of the input-driven stub, on a page that starts at
    `INITIAL_TOTAL`."""
    return stub.expected_input_driven_rows(
        inputs,
        vocab_size,
        initial_total=INITIAL_TOTAL,
        reads_positions=reads_positions,
    )


def _expected_page(
    inputs: list[list[int]], *, reads_positions: bool = False
) -> tuple[int, int]:
    """The page of an input-driven stream after the rows of `inputs`."""
    total = stub.expected_input_driven_sum(
        inputs, initial_total=INITIAL_TOTAL, reads_positions=reads_positions
    )
    return total, stub.TURN_LEN - 1


# Model-state graphs over state pages


# Batch invariance


# Chunked prefill of a state request

CHUNK_CASES = {
    "tail_2": (10, 4, False),
    "tail_1": (9, 4, False),
    "tail_1_async": (9, 4, True),
    "one_token_chunks": (6, 2, False),
}
"""Per case, the first input's length, the chunked engine's token budget and
whether async scheduling is on. With a budget of 4 the input runs as chunks
of 4, 4 and the remainder. With a budget of 2 and a one-token companion
request ahead of it, every chunk is one token, so the intermediate chunks run
on the decode path too."""

COMPANION = [5]


def _chunked_run(
    prompt: list[int], budget: int | None, companion: bool, async_scheduling: bool
):
    """Run `prompt` once on the declaring stub, prefilled in chunks under
    `budget` (unsplit when None), and return its tokens, its final page, the
    sizes of the chunks its first input ran as, and the vocabulary size. The
    companion case runs without async scheduling, under which the barrier
    would keep the companion's decode out of the chunk's steps."""
    kwargs: dict = {
        "enforce_eager": True,
        "async_scheduling": async_scheduling,
        "hf_overrides": {
            "architectures": [CHUNKED_ARCH],
            "stub_initial_total": INITIAL_TOTAL,
            "stub_reads_positions": True,
        },
    }
    if budget is not None:
        kwargs.update(enable_chunked_prefill=True, max_num_batched_tokens=budget)
    with _in_process_llm(CHUNKED_ARCH, **kwargs) as llm:
        # The model's declaration reaches core.
        assert llm.llm_engine.model_config.persistent_state_chunked_prefill
        assert llm.llm_engine.vllm_config.scheduler_config.enable_chunked_prefill
        runner = _runner(llm)
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        scheduler = _engine_core(llm).scheduler
        steps: list[dict[str, int]] = []
        schedule = scheduler.schedule

        def recording_schedule(*args, **kwargs):
            output = schedule(*args, **kwargs)
            steps.append(dict(output.num_scheduled_tokens))
            return output

        scheduler.schedule = recording_schedule  # type: ignore[method-assign]
        stub.PAGES.clear()
        stub.PROMPTS.clear()
        prompts = [COMPANION, prompt] if companion else [prompt]
        params = SamplingParams(temperature=0, max_tokens=MAX_TOKENS)
        outputs = llm.generate([{"prompt_token_ids": p} for p in prompts], params)
        torch.accelerator.synchronize()
        [req_id] = [r for r, p in stub.PROMPTS.items() if p == tuple(prompt)]
        block_id = stub.PAGES[req_id][0][0]
        page = _page_values(runner, [block_id])[block_id]
    chunks: list[int] = []
    for step in steps:
        if req_id in step and sum(chunks) < len(prompt):
            chunks.append(step[req_id])
    return list(outputs[-1].outputs[0].token_ids), page, chunks, vocab_size


@requires_cuda
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("case", list(CHUNK_CASES))
def test_chunked_first_input_gives_the_unchunked_output_and_page(case):
    """On a state model that declares `persistent_state_chunked_prefill`, a
    first input prefilled in chunks, including a one-token final or
    intermediate chunk, which runs on the decode path, produces the tokens and
    final page contents of the same input prefilled in one step. The oracle
    is the declaring stub's arithmetic, `expected_sums`, with positions read,
    so a chunk run at a wrong position or on a reinitialized page differs."""
    prompt_len, budget, async_scheduling = CHUNK_CASES[case]
    prompt = list(range(1, prompt_len + 1))
    companion = case == "one_token_chunks"
    tokens, page, chunks, vocab_size = _chunked_run(
        prompt, None, False, async_scheduling
    )
    split_tokens, split_page, split_chunks, _ = _chunked_run(
        prompt, budget, companion, async_scheduling
    )
    want, total = stub.expected_sums(
        prompt,
        vocab_size,
        MAX_TOKENS,
        initial_total=INITIAL_TOTAL,
        reads_positions=True,
    )
    assert chunks == [prompt_len]
    assert tokens == want
    assert page == (total, stub.TURN_LEN - 1)
    expected_chunks = {
        "tail_2": [4, 4, 2],
        "tail_1": [4, 4, 1],
        "tail_1_async": [4, 4, 1],
        "one_token_chunks": [1] * prompt_len,
    }[case]
    assert split_chunks == expected_chunks
    assert split_tokens == tokens
    assert split_page == page


# Input-driven streams


ROW_INPUTS = [[10, 20, 30], [40, 50], [61], [70, 80], [9], [11, 12, 13]]
"""A first input and later inputs of one to three tokens, which run as decode
and prefill rows that apply deliveries; their rows return 0, 1, 2 and 3
tokens whether the stub reads positions or not."""


def _run_row_inputs(
    async_scheduling: bool, reads_positions: bool
) -> tuple[_CoreDriver, tuple[int, ...], int]:
    """Stream `ROW_INPUTS`, all sent before the first step, and return the
    driver, the stream's page once every row has reported, and the vocabulary
    size."""
    with _in_process_llm(
        INPUT_DRIVEN_ARCH,
        hf_overrides={"stub_reads_positions": reads_positions},
        async_scheduling=async_scheduling,
    ) as llm:
        runner = _runner(llm)
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        driver = _CoreDriver(_engine_core(llm))
        driver.open("s", ROW_INPUTS)
        driver.run_until_reported("s", len(ROW_INPUTS))
        torch.accelerator.synchronize()
        [[page]] = driver.scheduler.kv_cache_manager.get_block_ids("s")
        values = _page_values(runner, [page])[page]
        driver.add(_close("s"))
        driver.run_until_idle()
    return driver, values, vocab_size


@requires_cuda
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_input_driven_rows_read_the_layout_delivered_in_their_own_step(
    async_scheduling,
):
    """Each input of a stream reaches the model in one row, in order, and the
    row returns the tokens the stub gives for the layout delivered in that
    row's step, trimmed to the row's count of 0 to `ROW_BOUND`: a delivery
    left to a later step, or a page reinitialized at a promotion or a
    delivery, shifts every later row. The page then holds the sum of every
    input from the initial value, each applied once."""
    driver, page, vocab_size = _run_row_inputs(async_scheduling, False)
    expected = _expected_rows(ROW_INPUTS, vocab_size)
    assert {len(row) for row in expected} == set(range(stub.ROW_BOUND + 1))
    assert driver.reports["s"] == expected
    assert sum("s" in batch for batch in driver.batches) == len(ROW_INPUTS)
    # Under async scheduling, a row was scheduled while the previous one ran.
    assert any("s" in ids for ids in driver.overlaps) is async_scheduling
    assert page == _expected_page(ROW_INPUTS)


def _finish(output: EngineCoreOutput) -> tuple[FinishReason | None, str | None]:
    """An output's finish reason and its error's code."""
    return output.finish_reason, output.error.code if output.error else None
