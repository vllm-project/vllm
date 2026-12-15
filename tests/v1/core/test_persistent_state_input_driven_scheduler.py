# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler input path of input-driven streams: arrival, promotion, delivery,
bookkeeping, budgets and the precedence order.

An input-driven model declares `persistent_state_stream_mode = "input_driven"`.
Its stream stays resident, takes each input whole in place of the previous one
and never feeds an emitted token back as input. Each step schedules the inputs
that requests hold in precedence order, the deferred inputs first, and stops at
the first eligible input that does not fit. Reports, stops, failures, ends and
the idle state are in `test_persistent_state_input_driven_lifecycle.py`.
"""

import logging
from collections import deque

import pytest

from vllm.v1.engine import FinishReason
from vllm.v1.request import RequestStatus

from .persistent_state_history import (
    MAX_INPUT,
    MAX_PENDING,
    NUM_TURNS,
    _check_bounded,
    _input_len,
    _measured,
    retained_bytes,
)
from .test_persistent_state_scheduler import (
    ENCODER_CACHE,
    INPUT_DRIVEN_FACTS,
    LARGE,
    LLAVA,
    ROW_BOUND,
    TOKEN,
    admission_request,
    encoder_decoder,
    fail_allocation,
    make_scheduler,
    new_request_data,
    open_input_driven,
    over_the_encoder_compute_budget,
    rows_runner_output,
    rows_step,
    stream_input,
    terminal_output,
    update,
    with_images,
)

pytestmark = pytest.mark.cpu_test

BUDGET = 16
"""A token budget below `MAX_MODEL_LEN`, so that it binds before the length."""


def input_driven(monkeypatch, *, facts=None, **kwargs):
    """A scheduler for an input-driven model; `kwargs` go to `make_scheduler`."""
    return make_scheduler(
        monkeypatch, facts={**INPUT_DRIVEN_FACTS, **(facts or {})}, **kwargs
    )


def idle_streams(scheduler, *req_ids: str) -> None:
    """Admit each stream and run a one-token first input, so that each is idle
    and a later input returns it to the tail of `running`."""
    for req_id in req_ids:
        open_input_driven(scheduler, req_id, 1)
    rows_step(scheduler)


def send(scheduler, req_id: str, *inputs: int | list[int]) -> None:
    """Add each of `inputs` to the stream `req_id`, in order."""
    for data in inputs:
        scheduler.add_request(update(req_id, data))


def schedules(scheduler, num_steps: int) -> list[dict[str, int]]:
    """The tokens each of `num_steps` steps schedules, by request id."""
    return [
        dict(rows_step(scheduler)[0].num_scheduled_tokens) for _ in range(num_steps)
    ]


def scheduled_layout(output, req_id: str) -> list[int]:
    """The tokens one step sends the worker for `req_id`: the prompt of a new
    request, or the compacted layout of a delivery."""
    if any(r.req_id == req_id for r in output.scheduled_new_reqs):
        return list(new_request_data(output, req_id).prompt_token_ids)
    return list(output.scheduled_cached_reqs.new_prompt_token_ids[req_id])


def published(outputs, req_id: str) -> list:
    """The outputs one step's `outputs` carry for `req_id`, in order."""
    return [
        o for eco in outputs.values() for o in eco.outputs if o.request_id == req_id
    ]


# Arrival and promotion


# Input frontier and rows


@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_each_input_reaches_the_model_once_in_order(monkeypatch, async_scheduling):
    scheduler = input_driven(monkeypatch, async_scheduling=async_scheduling)
    inputs = [[1, 2], [3, 4, 5], [6], [7, 8]]
    open_input_driven(scheduler, "s", *inputs)

    if async_scheduling:
        outputs = [scheduler.schedule() for _ in inputs]
        for output in outputs:
            scheduler.update_from_output(
                output, rows_runner_output(output, {"s": [TOKEN]})
            )
    else:
        outputs = [rows_step(scheduler, {"s": [TOKEN]})[0] for _ in inputs]

    assert [o.num_scheduled_tokens.get("s") for o in outputs] == [2, 3, 1, 2]
    assert [scheduled_layout(o, "s") for o in outputs] == [
        [1, 2],
        [2, 3, 4, 5],
        [5, 6],
        [6, 7, 8],
    ]
    assert "s" not in scheduler.schedule().num_scheduled_tokens


def test_allocation_failure_ends_the_request_and_the_step_continues(
    monkeypatch, caplog_vllm
):
    """The KV allocation of `starved`'s held input fails although the input
    fits. The step schedules `b`'s input behind it and preempts nothing, and
    the step's update ends `starved` with an error that is not retryable."""
    scheduler = input_driven(monkeypatch)
    idle_streams(scheduler, "starved", "b")
    send(scheduler, "starved", 3, 2)
    send(scheduler, "b", 4)
    request = scheduler.requests["starved"]
    fail_allocation(monkeypatch, scheduler, "starved")

    output, outputs = rows_step(scheduler, {"b": [TOKEN]})

    assert output.num_scheduled_tokens == {"b": 4}
    assert not output.preempted_req_ids
    assert request.status == RequestStatus.FINISHED_ERROR
    assert "starved" not in scheduler.requests
    ending = terminal_output(outputs, "starved")
    assert (ending.finish_reason, ending.new_token_ids) == (FinishReason.ERROR, [])
    assert ending.error is not None
    assert ending.error.code == "kv_allocation_failed"
    assert not ending.error.retryable
    assert any(
        r.levelno == logging.ERROR and "starved" in r.getMessage()
        for r in caplog_vllm.records
    )


# Async-scheduling bookkeeping


def _row_len(turn: int) -> int:
    return turn % (ROW_BOUND + 1)


def test_input_driven_scheduler_request_history_stays_bounded_over_many_inputs(
    monkeypatch,
):
    """Under async scheduling, with as many steps in flight as the batch queue
    holds, a stream of a model that ignores positions keeps one frontier token
    and one input in its request, in each step's delivery and in each held
    scheduler output, however many inputs its rows have applied. The client
    keeps the credit bound of inputs queued, and each step takes one."""
    scheduler = make_scheduler(
        monkeypatch,
        max_num_seqs=1,
        max_model_len=512,
        facts={**INPUT_DRIVEN_FACTS, "persistent_state_reads_positions": False},
        async_scheduling=True,
    )
    depth = scheduler.vllm_config.max_concurrent_batches
    sent = MAX_PENDING + 1
    request = open_input_driven(
        scheduler, "stream", *(_input_len(turn) for turn in range(sent))
    )
    batch_queue: deque = deque()
    sizes: dict[str, list[int]] = {
        "request": [],
        "delivery": [],
        "batch queue": [],
        "input queue": [],
    }
    for turn in range(NUM_TURNS):
        measured = _measured(turn)
        output = scheduler.schedule()
        assert output.num_scheduled_tokens.get("stream") == _input_len(turn)
        batch_queue.append(output)
        if measured:
            sizes["delivery"].append(
                retained_bytes(output.scheduled_new_reqs, output.scheduled_cached_reqs)
            )
        if len(batch_queue) == depth:
            if measured:
                sizes["batch queue"].append(retained_bytes(*batch_queue))
            done = batch_queue.popleft()
            scheduler.update_from_output(
                done, rows_runner_output(done, {"stream": [7] * _row_len(turn)})
            )
        if len(request.streaming_queue) < MAX_PENDING:
            scheduler.add_request(update("stream", _input_len(sent)))
            sent += 1
        # Every input, in tokens: the frontier and one input, never a row's
        # output.
        assert len(request.all_token_ids) <= 1 + MAX_INPUT
        assert len(request.prompt_token_ids) <= 1 + MAX_INPUT
        assert len(request.streaming_queue) == MAX_PENDING
        if not measured:
            continue
        sizes["request"].append(
            retained_bytes(request, exclude=(request.streaming_queue,))
        )
        sizes["input queue"].append(retained_bytes(request.streaming_queue))

    _check_bounded(sizes)


# Budgets and the precedence order


def test_held_input_that_does_not_fit_is_deferred_whole(monkeypatch):
    scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
    idle_streams(scheduler, "a", "b")
    send(scheduler, "a", 10)
    send(scheduler, "b", [1] * 7)
    request = scheduler.requests["b"]
    layout = list(request.prompt_token_ids)

    output, outputs = rows_step(scheduler)

    assert output.num_scheduled_tokens == {"a": 10}
    assert request.status == RequestStatus.RUNNING
    assert request in scheduler.running
    assert list(request.prompt_token_ids) == layout
    assert request.num_computed_tokens == 1
    assert request.num_in_flight_tokens == 0
    assert not published(outputs, "b")
    assert schedules(scheduler, 1) == [{"b": 7}]


def test_input_that_does_not_fit_keeps_none_of_its_encoder_selection(monkeypatch):
    """`s`'s first image fits the encoder cache that `q`'s leaves and its
    second does not, so the step stops at `s` and leaves `r`, which it does not
    reach, for the next step. The attempt keeps no part of the cache, which
    holds `q`'s image alone; the next step runs `s` and then `r`."""
    scheduler = input_driven(
        monkeypatch,
        model=LLAVA,
        max_num_seqs=3,
        encoder_cache_size=ENCODER_CACHE,
        **LARGE,
    )
    manager = scheduler.encoder_cache_manager
    assert manager.cache_size == ENCODER_CACHE
    idle_streams(scheduler, "q", "s")
    scheduler.add_request(
        with_images("q", 400, ("q-image", 10, 350), continuation=True)
    )
    scheduler.add_request(
        with_images(
            "s", 310, ("s-first", 5, 100), ("s-second", 150, 200), continuation=True
        )
    )
    scheduler.add_request(with_images("r", 210, ("r-image", 5, 200), resumable=False))
    request = scheduler.requests["s"]

    first = scheduler.schedule()

    assert first.num_scheduled_tokens == {"q": 400}
    assert first.scheduled_encoder_inputs == {"q": [0]}
    assert request.num_computed_tokens == 1
    assert request.num_tokens == 1 + 310
    assert not manager.get_cached_input_ids(request)
    assert set(manager.cached) == {"q-image"}
    second = scheduler.schedule()
    assert second.num_scheduled_tokens == {"s": 310, "r": 210}
    assert second.scheduled_encoder_inputs == {"s": [0, 1], "r": [0]}


def test_input_fits_an_encoder_cache_that_released_entries_fill(monkeypatch):
    """`p`'s and `q`'s images leave 50 slots of the cache unused once their
    step has released them; `r`'s image of 500 slots fits the next step,
    because the cache counts an entry that no request references as free."""
    scheduler = input_driven(
        monkeypatch,
        model=LLAVA,
        max_num_seqs=3,
        encoder_cache_size=ENCODER_CACHE,
        **LARGE,
    )
    manager = scheduler.encoder_cache_manager
    for req_id, num_tokens, size in (("p", 400, 350), ("q", 300, 200), ("r", 510, 500)):
        image = with_images(
            req_id, num_tokens, (f"{req_id}-image", 5, size), continuation=True
        )
        open_input_driven(scheduler, req_id, image)

    first, _ = rows_step(scheduler)
    assert first.num_scheduled_tokens == {"p": 400, "q": 300}
    assert manager.num_free_slots == ENCODER_CACHE - 350 - 200
    second, _ = rows_step(scheduler)

    assert second.num_scheduled_tokens == {"r": 510}
    assert second.scheduled_encoder_inputs == {"r": [0]}


@pytest.mark.parametrize("behind", ["running", "waiting"])
def test_no_input_behind_the_first_that_does_not_fit_runs_in_its_step(
    monkeypatch, behind
):
    """`b`'s held input does not fit the budget `a`'s leaves. `c`'s, behind
    `b` among the running streams or in the waiting queue, would fit, but the
    step stops at `b` and `c` waits for the next step."""
    scheduler = input_driven(
        monkeypatch, max_num_seqs=3, max_num_scheduled_tokens=BUDGET
    )
    idle_streams(scheduler, "a", "b", *(["c"] if behind == "running" else []))
    send(scheduler, "a", 10)
    send(scheduler, "b", 10)
    if behind == "running":
        send(scheduler, "c", 4)
    else:
        open_input_driven(scheduler, "c", 4)

    assert schedules(scheduler, 2) == [{"a": 10}, {"b": 10, "c": 4}]


def test_plain_request_without_a_free_row_waits_in_its_place(monkeypatch):
    """`a` and the admitted stream `b` hold both active rows, so every step
    passes over the plain request `x` until `b` ends; `x` then runs in its
    place, behind `a`'s held input."""
    scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
    idle_streams(scheduler, "a")
    send(scheduler, "a", BUDGET, 10, 10)
    assert scheduler.admit_stream(admission_request("b")) is None
    scheduler.add_request(stream_input("x", 10, resumable=False))
    assert schedules(scheduler, 2) == [{"a": BUDGET}, {"a": 10}]

    scheduler.finish_requests("b", RequestStatus.FINISHED_ABORTED)

    assert schedules(scheduler, 2) == [{"a": 10}, {"x": 10}]


def test_fcfs_serves_an_entry_with_k_ahead_within_k_plus_one_steps(monkeypatch):
    """One input fits each step; `a`'s next input, left unscheduled behind
    `p`, joins the deferred inputs behind `q` and `r`."""
    scheduler = input_driven(
        monkeypatch, max_num_seqs=4, max_num_scheduled_tokens=BUDGET
    )
    idle_streams(scheduler, "a")
    send(scheduler, "a", BUDGET, 10)
    for req_id in ("p", "q", "r"):
        open_input_driven(scheduler, req_id, 10)

    assert schedules(scheduler, 5) == [
        {"a": BUDGET},
        {"p": 10},
        {"q": 10},
        {"r": 10},
        {"a": 10},
    ]


def open_with_priority(scheduler, req_id: str, num_tokens: int, priority: int):
    """Open the stream `req_id` with `priority` and its first input."""
    admission, first = admission_request(req_id), update(req_id, num_tokens)
    admission.priority = first.priority = priority
    assert scheduler.admit_stream(admission) is None
    scheduler.add_request(first)


def test_deferred_input_runs_before_a_held_input_of_higher_priority(monkeypatch):
    """Under the priority policy `a` outranks `p`, but `p`'s first input is
    deferred and `a`'s next input is not, so `p`'s runs first."""
    scheduler = input_driven(
        monkeypatch,
        max_num_seqs=3,
        max_num_scheduled_tokens=BUDGET,
        scheduling_policy="priority",
    )
    idle_streams(scheduler, "a")
    send(scheduler, "a", BUDGET, 10)
    open_with_priority(scheduler, "p", 10, priority=1)

    assert schedules(scheduler, 3) == [{"a": BUDGET}, {"p": 10}, {"a": 10}]


# Declaration


# Plain requests


@pytest.mark.parametrize("bound", ["token_budget", "encoder_cache", "encoder_compute"])
def test_plain_request_that_cannot_fit_an_empty_step_is_refused_at_add(
    monkeypatch, bound
):
    """Under `encoder_compute`, an encoder-decoder model's prompt fits the
    token budget, and its two items fit the encoder cache, but not the encoder
    compute budget of one step; accepted, the request would never be
    scheduled."""
    if bound == "token_budget":
        scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
        request = stream_input("p", BUDGET + 1, resumable=False)
    elif bound == "encoder_compute":
        scheduler = encoder_decoder(monkeypatch)
        request = over_the_encoder_compute_budget(scheduler, "p", resumable=False)
    else:
        scheduler = input_driven(
            monkeypatch, model=LLAVA, encoder_cache_size=ENCODER_CACHE, **LARGE
        )
        request = with_images(
            "p", ENCODER_CACHE + 10, ("image", 5, ENCODER_CACHE + 1), resumable=False
        )

    scheduler.add_request(request)

    assert request.status == RequestStatus.FINISHED_ERROR
    assert "p" not in scheduler.requests
    assert request not in scheduler.waiting


# Delivery


def test_delivery_carries_the_layout_features_and_offset(monkeypatch):
    scheduler = input_driven(monkeypatch, model=LLAVA)
    second = with_images("s", list(range(21, 31)), ("image", 2, 3), continuation=True)
    request = open_input_driven(scheduler, "s", list(range(1, 21)), second)

    first, _ = rows_step(scheduler)
    delivery, _ = rows_step(scheduler)

    assert delivery.num_scheduled_tokens == {"s": 10}
    assert not delivery.scheduled_new_reqs
    cached = delivery.scheduled_cached_reqs
    assert list(cached.new_prompt_token_ids["s"]) == [20, *range(21, 31)]
    assert [
        (f.identifier, f.mm_position.offset) for f in cached.new_mm_features["s"]
    ] == [("image", 1 + 2)]
    assert cached.new_position_offsets == {"s": 19}
    assert request.position_offset == 19
    assert new_request_data(first, "s").position_offset == 0
    nothing_to_deliver = first.scheduled_cached_reqs
    for field in (
        nothing_to_deliver.new_prompt_token_ids,
        nothing_to_deliver.new_mm_features,
        nothing_to_deliver.new_position_offsets,
    ):
        assert "s" not in field


# Positions


# Pages


# Request parameters
