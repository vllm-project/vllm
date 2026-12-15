# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler behaviour for requests that hold state their tokens cannot rebuild.

A state group is a KV cache group whose manager config is not recomputable. The
scheduler fixtures below hold one state group, or one attention group and one
state group for a hybrid model.

`STATE_FACTS` declares the turn stream mode, so the barrier, park, fold and
compaction tests here describe turn streams. `INPUT_DRIVEN_FACTS` and the row
helpers below serve the input-driven stream tests in the sibling
`test_persistent_state_input_driven_*` files.
"""

import math

import pytest
import torch

from vllm.config import ModelConfig
from vllm.multimodal.inputs import PlaceholderRange
from vllm.sampling_params import (
    RepetitionDetectionParams,
    RequestOutputKind,
    SamplingParams,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.engine import EngineCoreOutput, FinishReason
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig, MambaSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from .utils import EOS_TOKEN_ID, create_requests, create_scheduler, full_layer

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 16
MAX_MODEL_LEN = 64
EOS = EOS_TOKEN_ID
TOKEN = 5
STOP_TOKEN = 7
REPEATS = RepetitionDetectionParams(max_pattern_size=1, min_count=2)
"""Ends a turn once one token is sampled twice in a row."""


def state_layer(max_model_len: int = MAX_MODEL_LEN) -> KVCacheLayerConfig:
    """One page holds a request for its whole length."""
    spec = MambaSpec(
        block_size=max_model_len,
        shapes=((1,),),
        dtypes=(torch.int64,),
        mamba_type=MambaAttentionBackendEnum.PERSISTENT_STATE,
    )
    return MambaManager.layer_config(spec, recomputable=False)


def attention_layer() -> KVCacheLayerConfig:
    return full_layer(
        AttentionSpec(
            block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
    )


STATE_FACTS = {
    "has_persistent_state": True,
    "persistent_state_reads_positions": True,
    "persistent_state_accepts_synthetic_warmup": True,
    "persistent_state_resumable_stops": frozenset({"eos"}),
    "persistent_state_chunked_prefill": False,
    "persistent_state_stream_mode": "turn",
    "persistent_state_max_row_output_tokens": None,
}
"""The `SupportsPersistentState` defaults, as `ModelConfig` exposes them."""

ROW_BOUND = 3
INPUT_DRIVEN_FACTS = {
    "persistent_state_stream_mode": "input_driven",
    "persistent_state_max_row_output_tokens": ROW_BOUND,
}
"""A model whose rows each return 0 to `ROW_BOUND` tokens."""

INPUT_COMPLETE = 5
"""The wire value of `FinishReason.INPUT_COMPLETE`."""


def declare_state_facts(monkeypatch: pytest.MonkeyPatch, **facts: object) -> None:
    """Make `ModelConfig` describe a state model, with `facts` overriding the
    protocol defaults."""
    for name, value in {**STATE_FACTS, **facts}.items():
        monkeypatch.setattr(ModelConfig, name, value, raising=False)


def make_scheduler(
    monkeypatch: pytest.MonkeyPatch,
    *,
    hybrid: bool = False,
    max_num_seqs: int = 2,
    max_model_len: int = MAX_MODEL_LEN,
    facts: dict[str, object] | None = None,
    **kwargs,
):
    """A state-model scheduler; `kwargs` go to `create_scheduler`, for example
    `async_scheduling` or the token budget `max_num_scheduled_tokens`."""
    facts = {**STATE_FACTS, **(facts or {})}
    declare_state_facts(monkeypatch, **facts)
    # Chunked prefill only under the declaration.
    kwargs.setdefault(
        "enable_chunked_prefill", bool(facts["persistent_state_chunked_prefill"])
    )
    if hybrid:
        kwargs["kv_cache_layer_config"] = attention_layer()
        kwargs["mamba_layer_config"] = state_layer(max_model_len)
    else:
        kwargs["kv_cache_layer_config"] = state_layer(max_model_len)
    return create_scheduler(
        max_num_seqs=max_num_seqs,
        max_model_len=max_model_len,
        block_size=math.lcm(BLOCK_SIZE, max_model_len),
        **kwargs,
    )


def stream_input(
    req_id: str,
    prompt: int | list[int],
    *,
    resumable: bool = True,
    continuation: bool = False,
    max_tokens: int = 100,
    stop_token_ids: list[int] | None = None,
    repetition_detection: RepetitionDetectionParams | None = None,
    **kwargs,
) -> Request:
    """An input of the stream `req_id`: `prompt` is its token ids, or its length
    for that many zeros."""
    params = SamplingParams(
        max_tokens=max_tokens,
        stop_token_ids=stop_token_ids,
        repetition_detection=repetition_detection,
        output_kind=RequestOutputKind.DELTA,
    )
    if not isinstance(prompt, int):
        kwargs["prompt_token_ids_list"] = [list(prompt)]
        prompt = len(prompt)
    (request,) = create_requests(
        num_requests=1,
        num_tokens=prompt,
        req_ids=[req_id],
        block_size=BLOCK_SIZE,
        sampling_params=params,
        **kwargs,
    )
    request.resumable = resumable
    request.continuation = continuation
    return request


def update(req_id: str, prompt: int | list[int], **kwargs) -> Request:
    """An input that continues the stream `req_id`."""
    return stream_input(req_id, prompt, continuation=True, **kwargs)


def close(req_id: str) -> Request:
    """The close signal of the stream `req_id`."""
    return stream_input(req_id, 4, resumable=False, continuation=True)


def admission_request(req_id: str) -> Request:
    return stream_input(req_id, 0)


def step(scheduler, sampled: dict[str, int] | None = None, **runner_kwargs):
    """Schedule one step and report one sampled token per scheduled request."""
    sampled = sampled or {}
    output = scheduler.schedule()
    req_ids = list(output.num_scheduled_tokens)
    outputs = scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[sampled.get(r, TOKEN)] for r in req_ids],
            **runner_kwargs,
        ),
    )
    return output, outputs


def run_turn(scheduler, req_id: str, tokens: list[int]) -> None:
    for token in tokens:
        step(scheduler, {req_id: token})


def open_stream(
    scheduler, req_id: str, num_tokens: int, tokens: list[int], **kwargs
) -> Request:
    request = stream_input(req_id, num_tokens, **kwargs)
    scheduler.add_request(request)
    run_turn(scheduler, req_id, tokens)
    return request


def free_blocks(scheduler) -> int:
    return scheduler.kv_cache_manager.block_pool.get_num_free_blocks()


def num_rows(scheduler) -> int:
    return (
        len(scheduler.running)
        + scheduler.num_waiting_for_streaming_input
        + len(scheduler.resumed_streaming_sessions)
    )


def finished_output(outputs, req_id: str):
    """The finished output that one step's `outputs` carry for `req_id`."""
    [output] = [
        o
        for eco in outputs.values()
        for o in eco.outputs
        if o.request_id == req_id and o.finish_reason is not None
    ]
    return output


def new_request_data(output, req_id: str):
    [data] = [r for r in output.scheduled_new_reqs if r.req_id == req_id]
    return data


# Input-driven streams


def open_input_driven(
    scheduler,
    req_id: str,
    *inputs: int | list[int] | Request,
    admitted: bool = True,
) -> Request:
    """Open the stream `req_id` with its first input and queue the rest.

    Args:
        scheduler: A scheduler made with `INPUT_DRIVEN_FACTS`.
        req_id: The stream's request id.
        *inputs: Each input as a `Request`, its token ids or its length.
        admitted: Admit the stream with `admit_stream` and send the first input
            as a continuation; otherwise open it with the first input.

    Returns:
        The request the scheduler holds for the stream.

    """
    assert inputs
    if admitted:
        assert scheduler.admit_stream(admission_request(req_id)) is None
    for i, data in enumerate(inputs):
        if isinstance(data, Request):
            scheduler.add_request(data)
        elif i == 0 and not admitted:
            scheduler.add_request(stream_input(req_id, data))
        else:
            scheduler.add_request(update(req_id, data))
    return scheduler.requests[req_id]


def rows_runner_output(
    output,
    rows: dict[str, list[int]],
    *,
    failed: set[str] | None = None,
    overflow: set[str] | None = None,
) -> ModelRunnerOutput:
    """The runner's output for the scheduled step `output`: each scheduled
    request's row returns the tokens `rows` gives it, none if absent.

    Args:
        output: The `SchedulerOutput` the rows ran.
        rows: Row tokens by request id, 0 to `ROW_BOUND` of them.
        failed: The ids of `failed_req_ids`.
        overflow: The ids of `row_bound_exceeded_req_ids`; pass it only to a
            build whose `ModelRunnerOutput` has the field.

    """
    req_ids = list(output.num_scheduled_tokens)
    kwargs = {} if overflow is None else {"row_bound_exceeded_req_ids": overflow}
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[list(rows.get(r, [])) for r in req_ids],
        failed_req_ids=failed,
        **kwargs,
    )


def rows_step(
    scheduler,
    rows: dict[str, list[int]] | None = None,
    *,
    failed: set[str] | None = None,
    overflow: set[str] | None = None,
):
    """Schedule one step and collect its rows (`rows_runner_output`).

    Returns:
        The `SchedulerOutput` and the outputs `update_from_output` published.

    """
    output = scheduler.schedule()
    outputs = scheduler.update_from_output(
        output,
        rows_runner_output(output, rows or {}, failed=failed, overflow=overflow),
    )
    return output, outputs


def reports(outputs, req_id: str) -> list[EngineCoreOutput]:
    """The completion reports that one step's `outputs` carry for `req_id`, in
    order: non-terminal outputs whose finish reason is `INPUT_COMPLETE`."""
    return [
        o
        for eco in outputs.values()
        for o in eco.outputs
        if o.request_id == req_id
        and o.finish_reason == INPUT_COMPLETE
        and not o.terminal
    ]


def terminal_output(outputs, req_id: str) -> EngineCoreOutput:
    """The one terminal output that one step's `outputs` carry for `req_id`."""
    [output] = [
        o
        for eco in outputs.values()
        for o in eco.outputs
        if o.request_id == req_id and o.terminal
    ]
    return output


def fail_allocation(monkeypatch: pytest.MonkeyPatch, scheduler, *req_ids: str):
    """Make the KV cache manager refuse every slot allocation for `req_ids`, a
    failure that only a broken invariant causes.

    Returns:
        The ids whose allocations fail; clear it to let them allocate again.

    """
    failing = set(req_ids)
    allocate = scheduler.kv_cache_manager.allocate_slots

    def allocate_slots(request, *args, **kwargs):
        if request.request_id in failing:
            return None
        return allocate(request, *args, **kwargs)

    monkeypatch.setattr(scheduler.kv_cache_manager, "allocate_slots", allocate_slots)
    return failing


WHISPER = "openai/whisper-large-v3-turbo"
"""An encoder-decoder model: its prompt does not count its encoder tokens."""
ENCODER_BUDGET = 2048
"""An input budget at least the encoder tokens of the model's largest item, so
that the encoder compute budget equals it."""


def encoder_decoder(monkeypatch: pytest.MonkeyPatch, **kwargs):
    """A scheduler for an input-driven encoder-decoder model whose encoder
    cache holds more than twice its encoder compute budget, which is the input
    budget (`ENCODER_BUDGET`); `kwargs` go to `make_scheduler`."""
    scheduler = make_scheduler(
        monkeypatch,
        facts=INPUT_DRIVEN_FACTS,
        model=WHISPER,
        max_num_batched_tokens=ENCODER_BUDGET,
        encoder_cache_size=4 * ENCODER_BUDGET,
        **kwargs,
    )
    assert scheduler.is_encoder_decoder
    assert scheduler.max_num_encoder_input_tokens == ENCODER_BUDGET
    return scheduler


def over_the_encoder_compute_budget(scheduler, req_id: str, **kwargs) -> Request:
    """An input of four tokens with two audio items at position 0, each within
    the encoder compute budget and together over it; `kwargs` go to
    `stream_input`."""
    length = ENCODER_BUDGET // 2 + 1
    request = stream_input(
        req_id,
        4,
        mm_hashes_list=[[f"{req_id}-first", f"{req_id}-second"]],
        mm_positions=[[PlaceholderRange(offset=0, length=length)] * 2],
        **kwargs,
    )
    for feature in request.mm_features:
        feature.modality = "audio"
    return request


LLAVA = "llava-hf/llava-1.5-7b-hf"
LARGE = {"max_model_len": 1024, "max_num_batched_tokens": 2048}
"""Room for inputs whose images exceed the smallest llava encoder cache."""
ENCODER_CACHE = 600
"""An encoder cache just above one llava image, below the input budget."""
CACHED_IMAGE = "cached-image"
"""An image that `hold_cached_image` has a request reference in a step, with
`CACHED_EMBEDS` embeddings."""
CACHED_EMBEDS = 350
REUSED_EMBEDS = 200
"""The embedding count that `reusing_cached_image` gives `CACHED_IMAGE`."""


def with_images(
    req_id: str, prompt: int | list[int], *images: tuple[str, int, int], **kwargs
) -> Request:
    """`stream_input` whose prompt holds `images`, each an identifier, an offset
    and a length."""
    return stream_input(
        req_id,
        prompt,
        mm_hashes_list=[[identifier for identifier, _, _ in images]],
        mm_positions=[[PlaceholderRange(offset=o, length=n) for _, o, n in images]],
        **kwargs,
    )


def hold_cached_image(scheduler, after: int = 0) -> None:
    """Have a request reference `CACHED_IMAGE` with `CACHED_EMBEDS` embeddings
    in a step, ahead of the inputs added after this call. The encoder cache of
    an input-driven model keeps no entry that no request references, so a
    reused identifier meets the entry only in the step that holds it.

    Args:
        scheduler: The scheduler of an input-driven llava model.
        after: The number of steps before the one that holds the image. With
            0 a plain request holds it in the next step; otherwise the stream
            `holder`, opened now and closed after the image, runs a one-token
            input in each of those steps, which keeps it ahead of the streams
            opened after it in `running`.

    """
    image = (CACHED_IMAGE, 5, CACHED_EMBEDS)
    if not after:
        scheduler.add_request(
            with_images("holder", CACHED_EMBEDS + 10, image, resumable=False)
        )
        return
    open_input_driven(
        scheduler,
        "holder",
        *([1] * after),
        with_images("holder", CACHED_EMBEDS + 10, image, continuation=True),
    )
    scheduler.add_request(close("holder"))


def image_scheduler(monkeypatch: pytest.MonkeyPatch, **kwargs):
    """A scheduler of an input-driven llava model whose encoder cache holds
    `ENCODER_CACHE` embeddings; `kwargs` go to `make_scheduler`."""
    return make_scheduler(
        monkeypatch,
        facts=INPUT_DRIVEN_FACTS,
        model=LLAVA,
        encoder_cache_size=ENCODER_CACHE,
        **{**LARGE, **kwargs},
    )


def reusing_cached_image(req_id: str, **kwargs) -> Request:
    """An input whose one image, at offset 5 of a prompt 10 tokens longer,
    reuses `CACHED_IMAGE` with `REUSED_EMBEDS` embeddings, a count that
    differs from the encoder-cache entry's; `kwargs` go to `stream_input`."""
    return with_images(
        req_id, REUSED_EMBEDS + 10, (CACHED_IMAGE, 5, REUSED_EMBEDS), **kwargs
    )


# Preservation


def test_allocation_failure_does_not_preempt_state_request(monkeypatch):
    scheduler = make_scheduler(monkeypatch)
    request = open_stream(scheduler, "s", 4, [TOKEN])
    monkeypatch.setattr(
        scheduler.kv_cache_manager, "allocate_slots", lambda *args, **kwargs: None
    )

    output = scheduler.schedule()

    assert request.status == RequestStatus.RUNNING
    assert not output.preempted_req_ids


# Page initialization and reuse


# Fixed page address


def state_pages(scheduler, req_id: str) -> list[list[int]]:
    """The block ids `req_id` holds in each state group."""
    block_ids = scheduler.kv_cache_manager.get_block_ids(req_id)
    return [
        list(block_ids[group_id])
        for group_id, group in enumerate(scheduler.kv_cache_config.kv_cache_groups)
        if not group.manager_config.recomputable
    ]


# Chunked prefill of a state request


# Per-request barrier of turn streams


def test_barrier_holds_state_request_while_its_step_is_in_flight(monkeypatch):
    scheduler = make_scheduler(monkeypatch, async_scheduling=True)
    scheduler.add_request(stream_input("s", 4))
    first = scheduler.schedule()
    assert scheduler.requests["s"].num_in_flight_tokens > 0

    second = scheduler.schedule()
    assert "s" not in second.num_scheduled_tokens

    scheduler.update_from_output(
        first, ModelRunnerOutput(req_ids=["s"], sampled_token_ids=[[TOKEN]])
    )
    assert "s" in scheduler.schedule().num_scheduled_tokens


# Turn boundary and position limit


def test_inputs_accepted_before_close_run_in_order(monkeypatch):
    scheduler = make_scheduler(monkeypatch)
    request = open_stream(scheduler, "s", 4, [TOKEN])
    scheduler.add_request(update("s", 5))
    scheduler.add_request(update("s", 6))
    scheduler.add_request(close("s"))

    run_turn(scheduler, "s", [EOS])
    assert len(request.prompt_token_ids) == 1 + 5
    run_turn(scheduler, "s", [EOS])
    assert len(request.prompt_token_ids) == 1 + 6
    run_turn(scheduler, "s", [EOS])

    assert request.status == RequestStatus.FINISHED_STOPPED
    assert "s" not in scheduler.requests


@pytest.mark.parametrize(
    ("opening", "then", "sampled", "finish_reason", "terminal"),
    [
        ({}, None, EOS, FinishReason.STOP, False),
        ({}, "update", EOS, FinishReason.STOP, False),
        ({}, "close", EOS, FinishReason.STOP, True),
        ({}, "fold_past_limit", EOS, FinishReason.LENGTH, True),
        ({"max_tokens": 1}, None, TOKEN, FinishReason.LENGTH, True),
        ({"num_tokens": MAX_MODEL_LEN - 1}, None, TOKEN, FinishReason.LENGTH, True),
        ({"stop_token_ids": [STOP_TOKEN]}, None, STOP_TOKEN, FinishReason.STOP, True),
        (
            {"repetition_detection": REPEATS},
            "repeat",
            TOKEN,
            FinishReason.REPETITION,
            True,
        ),
        ({}, "model_failure", TOKEN, FinishReason.ERROR, True),
    ],
    ids=[
        "eos_parks",
        "eos_folds",
        "eos_before_close",
        "rejected_fold",
        "max_tokens",
        "max_model_len",
        "stop_token",
        "repetition",
        "model_failure",
    ],
)
def test_finished_output_marks_whether_it_ends_the_stream(
    monkeypatch, opening, then, sampled, finish_reason, terminal
):
    scheduler = make_scheduler(monkeypatch)
    opening = dict(opening)
    num_tokens = opening.pop("num_tokens", 4)
    if then == "fold_past_limit":
        open_stream(scheduler, "s", 20, [EOS])
        scheduler.add_request(update("s", 10))
        scheduler.add_request(update("s", 40))
    else:
        scheduler.add_request(stream_input("s", num_tokens, **opening))
        if then == "update":
            scheduler.add_request(update("s", 4))
        elif then == "close":
            scheduler.add_request(close("s"))
        elif then == "repeat":
            step(scheduler, {"s": sampled})
    runner_kwargs = {"failed_req_ids": {"s"}} if then == "model_failure" else {}

    _, outputs = step(scheduler, {"s": sampled}, **runner_kwargs)

    output = finished_output(outputs, "s")
    assert output.finish_reason == finish_reason
    assert output.terminal is terminal
    assert ("s" in scheduler.requests) is not terminal


DUPLEX_FACTS = {"persistent_state_resumable_stops": frozenset({"eos", "max_tokens"})}
"""A model that also declares its per-turn `max_tokens` stop resumable."""


def test_declared_max_tokens_stop_parks_state_stream(monkeypatch):
    scheduler = make_scheduler(monkeypatch, facts=DUPLEX_FACTS)
    request = stream_input("s", 4, max_tokens=1)
    scheduler.add_request(request)

    _, outputs = step(scheduler, {"s": TOKEN})

    assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert any(scheduler.kv_cache_manager.get_block_ids("s"))
    output = finished_output(outputs, "s")
    assert (output.finish_reason, output.terminal) == (FinishReason.LENGTH, False)


# Bounded history


@pytest.mark.parametrize("queued", [False, True], ids=["parked", "queued"])
def test_fold_compacts_history_to_frontier_and_new_input(monkeypatch, queued):
    scheduler = make_scheduler(monkeypatch)
    request = stream_input("s", 20)
    scheduler.add_request(request)
    step(scheduler, {"s": TOKEN})
    assert len(request.block_hashes) == 1

    if queued:
        scheduler.add_request(update("s", 10))
    step(scheduler, {"s": EOS})
    if not queued:
        scheduler.add_request(update("s", 10))

    assert list(request.prompt_token_ids) == [TOKEN] + [0] * 10
    assert list(request.all_token_ids) == [TOKEN] + [0] * 10
    assert request.num_prompt_tokens == 11
    assert request.num_computed_tokens == 1
    assert request.block_hashes == []
    assert request.position_offset == 20


# Admission


def _hold_row(scheduler, kind: str, req_id: str) -> None:
    """Make `req_id` a row holder of `kind`, or, for `"single"`, a single
    request that waits for an active row."""
    if kind == "admitted":
        scheduler.admit_stream(admission_request(req_id))
    elif kind == "resumed":
        scheduler.admit_stream(admission_request(req_id))
        scheduler.add_request(update(req_id, 4))
    elif kind == "single":
        scheduler.add_request(stream_input(req_id, 4, resumable=False))
    else:
        open_stream(scheduler, req_id, 4, [EOS if kind == "parked" else TOKEN])


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("running", "admitted"),
        ("running", "resumed"),
        ("parked", "admitted"),
        ("parked", "resumed"),
        ("admitted", "resumed"),
        ("running", "single"),
        ("single", "admitted"),
    ],
)
@pytest.mark.parametrize("policy", ["fcfs", "priority"])
def test_admission_counts_row_holders_and_waiting_single_requests(
    monkeypatch, first, second, policy
):
    """A single request that waits for an active row counts as a row
    holder does."""
    scheduler = make_scheduler(monkeypatch, max_num_seqs=2, scheduling_policy=policy)
    _hold_row(scheduler, first, "a")
    _hold_row(scheduler, second, "b")

    assert scheduler.admit_stream(admission_request("c")) == "active_limit"
    assert "c" not in scheduler.requests

    scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)

    assert scheduler.admit_stream(admission_request("c")) is None


def _open(
    scheduler,
    opener: str,
    req_id: str,
    priority: int = 0,
    arrival_time: float = 0.0,
) -> str | None:
    """Ask core to admit the stream `req_id` of `priority` and `arrival_time`
    through `admit_stream` or an ADD that opens it with a 4-token input."""
    admitted = opener == "admit_stream"
    stream = admission_request(req_id) if admitted else stream_input(req_id, 4)
    stream.priority = priority
    stream.arrival_time = arrival_time
    return (scheduler.admit_stream if admitted else scheduler.open_stream)(stream)


@pytest.mark.parametrize(
    "pause_state",
    [PauseState.UNPAUSED, PauseState.PAUSED_NEW],
    ids=["unpaused", "paused_new"],
)
def test_unfinished_count_subtracts_only_the_awaiting_streams_each_queue_holds(
    monkeypatch, pause_state
):
    """Of a running, a parked and an admitted stream without input, only the
    running one is unfinished. Under `PAUSED_NEW` the count reads
    `kv_holding_waiting`, which holds the parked stream but not the admitted
    one, so the admitted stream is not subtracted from it."""
    scheduler = make_scheduler(monkeypatch, max_num_seqs=3)
    for kind in ("running", "parked", "admitted"):
        _hold_row(scheduler, kind, kind)
    assert scheduler.requests["parked"] in scheduler.kv_holding_waiting
    assert scheduler.requests["admitted"] not in scheduler.kv_holding_waiting
    scheduler.set_pause_state(pause_state)

    assert scheduler.get_num_unfinished_requests() == len(scheduler.running) == 1


def test_rows_in_flight_of_a_freed_request_skip_a_request_reusing_its_id(
    monkeypatch,
):
    """Under async scheduling, the row a state request has in flight when it is
    aborted belongs to it: a later request with the same id receives none of
    its tokens."""
    scheduler = make_scheduler(monkeypatch, async_scheduling=True)
    (old,) = create_requests(num_requests=1, max_tokens=20, req_ids=["r"])
    scheduler.add_request(old)
    in_flight = scheduler.schedule()
    scheduler.finish_requests("r", RequestStatus.FINISHED_ABORTED)
    (new,) = create_requests(num_requests=1, max_tokens=20, req_ids=["r"])
    scheduler.add_request(new)
    output = scheduler.schedule()

    for done in (in_flight, output):
        scheduler.update_from_output(
            done,
            ModelRunnerOutput(
                req_ids=list(done.num_scheduled_tokens),
                sampled_token_ids=[[TOKEN]] * len(done.num_scheduled_tokens),
            ),
        )
        if done is in_flight:
            assert new.num_output_tokens == 0
            assert new.num_in_flight_tokens == output.num_scheduled_tokens["r"]

    assert new.num_output_tokens == 1
    assert new.num_in_flight_tokens == 0


# Per-request failure and terminal precedence


MODEL_FAILURE_MESSAGE = "The model could not advance the request's state"
"""The message of the `RequestError` a failed row carries."""


# Configuration


@pytest.mark.parametrize("mode", ["input_driven", "turn"])
def test_nonzero_watermark_is_refused_for_a_state_model(monkeypatch, mode):
    """A state model never preempts, and its cache holds every active request
    at its largest, so the watermark only delays a request that fits."""
    facts = INPUT_DRIVEN_FACTS if mode == "input_driven" else None
    with pytest.raises(
        ValueError,
        match=r"--watermark \(SchedulerConfig\.watermark\) "
        "is not supported for this model",
    ):
        make_scheduler(monkeypatch, facts=facts, watermark=0.01)


# Ordinary models
