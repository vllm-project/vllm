# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler lifecycle of input-driven streams: completion reports, stops,
failures, stream ends, idle and running.

A row of an input-driven model applies one input and returns 0 to `ROW_BOUND`
tokens. Each applied input yields one completion report; the stream ends at its
end entry (the close or a stream-ending input), at a stop row, a failure or an
abort, and goes idle while it has no input and no row in flight.
"""

import logging

import pytest

from vllm.outputs import RequestError
from vllm.v1.engine import EngineCoreOutput, FinishReason
from vllm.v1.request import RequestStatus

from .test_persistent_state_scheduler import (
    EOS,
    INPUT_COMPLETE,
    INPUT_DRIVEN_FACTS,
    MAX_MODEL_LEN,
    MODEL_FAILURE_MESSAGE,
    REPEATS,
    STOP_TOKEN,
    close,
    free_blocks,
    hold_cached_image,
    image_scheduler,
    make_scheduler,
    new_request_data,
    num_rows,
    open_input_driven,
    reports,
    reusing_cached_image,
    rows_runner_output,
    rows_step,
    state_pages,
    stream_input,
    terminal_output,
    update,
)
from .utils import create_requests

pytestmark = pytest.mark.cpu_test

VALIDATION_ERROR = (FinishReason.ERROR, "validation_error")
"""The finish reason and error code of a refused input."""


def outputs_for(outputs, req_id: str) -> list[EngineCoreOutput]:
    """Every output that one step's `outputs` carry for `req_id`, in order."""
    return [
        o for eco in outputs.values() for o in eco.outputs if o.request_id == req_id
    ]


def collect(scheduler, output, rows: dict[str, list[int]], **kwargs):
    """Process the runner output of the scheduled step `output`."""
    return scheduler.update_from_output(
        output, rows_runner_output(output, rows, **kwargs)
    )


def schedule_two_rows(scheduler, req_id: str):
    """Schedule two steps that each run a row of `req_id` before either
    output returns, as async scheduling does for an input-driven stream."""
    first = scheduler.schedule()
    second = scheduler.schedule()
    assert req_id in first.num_scheduled_tokens
    assert req_id in second.num_scheduled_tokens
    return first, second


def open_with(scheduler, req_id: str, *inputs: int, **params):
    """Admit `req_id` with the sampling `params` and send each input, of that
    many tokens, with the same `params`."""
    assert scheduler.admit_stream(stream_input(req_id, 0, **params)) is None
    for num_tokens in inputs:
        scheduler.add_request(update(req_id, num_tokens, **params))
    return scheduler.requests[req_id]


def plain_request(req_id: str, num_tokens: int = 4):
    """A state request of an input-driven model without streaming input."""
    return stream_input(req_id, num_tokens, resumable=False)


# Completion reports


@pytest.mark.parametrize(
    "row", [[], [11], [11, 12, 13]], ids=["no_tokens", "one_token", "row_bound"]
)
def test_each_applied_row_publishes_one_completion_report(monkeypatch, row):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    request = open_input_driven(scheduler, "s", 4, 5)

    _, outputs = rows_step(scheduler, {"s": row})

    assert [
        (o.terminal, o.finish_reason, o.new_token_ids)
        for o in outputs_for(outputs, "s")
    ] == [(False, INPUT_COMPLETE, row)]
    assert not request.is_finished()


def test_input_complete_status_gives_the_input_complete_reason():
    (request,) = create_requests(num_requests=1)
    request.status = RequestStatus.FINISHED_INPUT_COMPLETE

    assert request.is_finished()
    assert request.get_finished_reason() == FinishReason.INPUT_COMPLETE


@pytest.mark.parametrize(
    ("row", "finish_reason", "tokens"),
    [
        ([11, 12, 13], INPUT_COMPLETE, [11, 12, 13]),
        ([11, EOS, 12], FinishReason.STOP, [11, EOS]),
    ],
    ids=["input_complete", "stop"],
)
def test_plain_request_finishes_with_its_one_row(
    monkeypatch, row, finish_reason, tokens
):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    free_before = free_blocks(scheduler)
    request = plain_request("p")
    scheduler.add_request(request)

    output, outputs = rows_step(scheduler, {"p": row})

    assert request.is_finished()
    # A stop trims the row's tokens, not the request's counters.
    assert request.num_computed_tokens == output.num_scheduled_tokens["p"]
    [finished] = outputs_for(outputs, "p")
    assert finished.finish_reason == finish_reason
    assert finished.new_token_ids == tokens
    assert finished.terminal is False
    assert "p" not in scheduler.requests
    assert free_blocks(scheduler) == free_before
    later, later_outputs = rows_step(scheduler, {"p": [14]})
    assert "p" not in later.num_scheduled_tokens
    assert not outputs_for(later_outputs, "p")


# Stream end


@pytest.mark.parametrize(
    ("num_tokens", "params", "token_budget", "ending"),
    [
        (4, {"repetition_detection": REPEATS}, None, VALIDATION_ERROR),
        (4, {"stop_token_ids": [STOP_TOKEN]}, None, VALIDATION_ERROR),
        (MAX_MODEL_LEN, {}, None, (FinishReason.LENGTH, None)),
        (MAX_MODEL_LEN, {"repetition_detection": REPEATS}, None, VALIDATION_ERROR),
        (9, {}, 8, VALIDATION_ERROR),
    ],
    ids=[
        "refused_field",
        "fixed_field",
        "position_limit",
        "refused_field_past_limit",
        "token_budget",
    ],
)
def test_arrival_check_makes_the_input_end_the_stream(
    monkeypatch, num_tokens, params, token_budget, ending
):
    """The input arrives behind an unscheduled first input, so the stream ends
    after the first input's report. An input that fails checks (3) and (4)
    takes the outcome of (3)."""
    scheduler = make_scheduler(
        monkeypatch, facts=INPUT_DRIVEN_FACTS, max_num_scheduled_tokens=token_budget
    )
    request = open_input_driven(scheduler, "s", 4, update("s", num_tokens, **params))

    _, outputs = rows_step(scheduler, {"s": [11]})

    assert [r.new_token_ids for r in reports(outputs, "s")] == [[11]]
    terminal = terminal_output(outputs, "s")
    assert terminal.new_token_ids == []
    assert (terminal.finish_reason, terminal.error and terminal.error.code) == ending
    assert request.is_finished()


def test_n_inputs_and_a_close_give_n_reports_and_one_terminal_output(monkeypatch):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    free_before = free_blocks(scheduler)
    open_input_driven(scheduler, "s", 4, 5, 6, close("s"))

    per_step = []
    for row in ([11], [12, 13], []):
        _, outputs = rows_step(scheduler, {"s": row})
        per_step.append(
            [
                (o.new_token_ids, o.finish_reason, o.terminal, o.error)
                for o in outputs_for(outputs, "s")
            ]
        )

    assert per_step == [
        [([11], INPUT_COMPLETE, False, None)],
        [([12, 13], INPUT_COMPLETE, False, None)],
        [([], INPUT_COMPLETE, False, None), ([], FinishReason.STOP, True, None)],
    ]
    assert "s" not in scheduler.requests
    assert free_blocks(scheduler) == free_before


# Stops


@pytest.mark.parametrize("stop", [EOS, STOP_TOKEN], ids=["eos", "stop_token"])
def test_first_stop_in_a_row_ends_the_stream_and_drops_later_tokens(monkeypatch, stop):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    request = open_with(scheduler, "s", 4, stop_token_ids=[STOP_TOKEN])
    output = scheduler.schedule()
    num_computed_tokens = request.num_computed_tokens

    outputs = collect(scheduler, output, {"s": [11, stop, 12]})

    assert request.status == RequestStatus.FINISHED_STOPPED
    stop_row = terminal_output(outputs, "s")
    assert stop_row.new_token_ids == [11, stop]
    assert stop_row.finish_reason == FinishReason.STOP
    assert request.num_computed_tokens == num_computed_tokens


def test_stop_row_frees_the_stream_and_drops_its_rows_in_flight(monkeypatch):
    scheduler = make_scheduler(
        monkeypatch, facts=INPUT_DRIVEN_FACTS, async_scheduling=True
    )
    free_before = free_blocks(scheduler)
    open_input_driven(scheduler, "s", 4, 5, 6)
    first, second = schedule_two_rows(scheduler, "s")

    first_outputs = collect(scheduler, first, {"s": [11, EOS, 12]})

    [stop_row] = outputs_for(first_outputs, "s")
    assert (stop_row.finish_reason, stop_row.terminal) == (FinishReason.STOP, True)
    assert stop_row.new_token_ids == [11, EOS]
    assert "s" not in scheduler.requests
    assert free_blocks(scheduler) == free_before
    assert not outputs_for(collect(scheduler, second, {"s": [13]}), "s")
    assert "s" not in scheduler.schedule().num_scheduled_tokens


# Failures


@pytest.mark.parametrize("plain", [False, True], ids=["stream", "plain_request"])
def test_overflow_ends_the_request_with_a_row_bound_error(monkeypatch, plain):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    if plain:
        request = plain_request("r")
        scheduler.add_request(request)
    else:
        request = open_input_driven(scheduler, "r", 4, 5)

    _, outputs = rows_step(scheduler, {"r": [11]}, overflow={"r"})

    assert request.status == RequestStatus.FINISHED_ERROR
    [ending] = outputs_for(outputs, "r")
    assert ending.finish_reason == FinishReason.ERROR
    assert ending.error.code == "row_bound_exceeded"
    assert ending.terminal is not plain


@pytest.mark.parametrize("plain", [False, True], ids=["stream", "plain_request"])
def test_failed_row_ends_the_request_with_a_model_failure_error(
    monkeypatch, caplog_vllm, plain
):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    if plain:
        request = plain_request("r")
        scheduler.add_request(request)
    else:
        request = open_input_driven(scheduler, "r", 4, 5)

    _, outputs = rows_step(scheduler, {"r": [11]}, failed={"r"})

    assert request.status == RequestStatus.FINISHED_ERROR
    [ending] = outputs_for(outputs, "r")
    assert ending.finish_reason == FinishReason.ERROR
    assert ending.new_token_ids == []
    assert ending.error == RequestError(
        code="model_failure", message=MODEL_FAILURE_MESSAGE, retryable=False
    )
    assert ending.terminal is not plain
    assert any(
        r.levelno == logging.WARNING and "Request r:" in r.getMessage()
        for r in caplog_vllm.records
    )


def _rejected_after(scheduler, req_id: str, *inputs: int, plain: bool = False):
    """Open `req_id` with `inputs` and then an input whose image reuses the
    cached image's identifier with another embedding count, or add it as a
    plain request with that one input. A request opened first holds the cached
    image in the step that reaches that input (`hold_cached_image`).

    Returns:
        The request the scheduler holds.

    """
    hold_cached_image(scheduler, after=len(inputs))
    if plain:
        request = reusing_cached_image(req_id, resumable=False)
        scheduler.add_request(request)
        return request
    rejected = reusing_cached_image(req_id, continuation=True)
    return open_input_driven(scheduler, req_id, *inputs, rejected)


def _assert_rejection(ending) -> None:
    """`ending` is the finished output with no tokens of a rejected input."""
    assert ending.new_token_ids == []
    assert ending.finish_reason == FinishReason.ERROR
    assert ending.error is not None
    assert ending.error.code == "validation_error"
    assert not ending.error.retryable


@pytest.mark.parametrize("plain", [False, True], ids=["stream", "plain_request"])
def test_rejection_without_a_row_in_flight_ends_the_request_in_the_next_update(
    monkeypatch, plain
):
    scheduler = image_scheduler(monkeypatch)
    request = _rejected_after(scheduler, "a", plain=plain)

    output, outputs = rows_step(scheduler)

    assert "a" not in output.num_scheduled_tokens
    [ending] = outputs_for(outputs, "a")
    _assert_rejection(ending)
    assert ending.terminal is not plain
    assert request.status == RequestStatus.FINISHED_ERROR
    assert num_rows(scheduler) == 0


# Page reuse


@pytest.mark.parametrize("ending", ["abort", "stop_row", "failure"])
def test_page_freed_with_rows_in_flight_is_fresh_for_its_next_owner(
    monkeypatch, ending
):
    scheduler = make_scheduler(
        monkeypatch,
        facts=INPUT_DRIVEN_FACTS,
        async_scheduling=True,
        max_num_seqs=1,
        num_blocks=2,
    )
    open_input_driven(scheduler, "old", 4, 5)
    first, second = schedule_two_rows(scheduler, "old")
    old_pages = state_pages(scheduler, "old")
    num_free = free_blocks(scheduler)

    if ending == "abort":
        scheduler.finish_requests("old", RequestStatus.FINISHED_ABORTED)
        assert free_blocks(scheduler) == num_free + 1
    rows = {"old": [11, EOS] if ending == "stop_row" else [11]}
    failed = {"old"} if ending == "failure" else None
    published = outputs_for(collect(scheduler, first, rows, failed=failed), "old")
    assert free_blocks(scheduler) == num_free + 1

    open_input_driven(scheduler, "new", 4)
    third = scheduler.schedule()
    late_outputs = collect(scheduler, second, {"old": [12]})

    assert [o.terminal for o in published] == ([] if ending == "abort" else [True])
    assert not outputs_for(late_outputs, "old")
    assert state_pages(scheduler, "new") == old_pages
    assert new_request_data(third, "new").num_computed_tokens == 0


# Admission, idle and running
