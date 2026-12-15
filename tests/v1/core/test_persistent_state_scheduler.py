# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler behaviour for requests that hold state their tokens cannot rebuild.

A state group is a KV cache group whose manager config is not recomputable. The
scheduler fixtures below hold one state group, or one attention group and one
state group for a hybrid model.
"""

import math

import pytest
import torch

from vllm.config import ModelConfig
from vllm.sampling_params import (
    RepetitionDetectionParams,
    RequestOutputKind,
    SamplingParams,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.engine import FinishReason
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


def state_layer() -> KVCacheLayerConfig:
    """One page holds a request for its whole length."""
    spec = MambaSpec(
        block_size=MAX_MODEL_LEN,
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
}
"""The `SupportsPersistentState` defaults, as `ModelConfig` exposes them."""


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
    facts: dict[str, object] | None = None,
    **kwargs,
):
    facts = {**STATE_FACTS, **(facts or {})}
    declare_state_facts(monkeypatch, **facts)
    # Chunked prefill only under the declaration.
    kwargs.setdefault(
        "enable_chunked_prefill", bool(facts["persistent_state_chunked_prefill"])
    )
    if hybrid:
        kwargs["kv_cache_layer_config"] = attention_layer()
        kwargs["mamba_layer_config"] = state_layer()
    else:
        kwargs["kv_cache_layer_config"] = state_layer()
    return create_scheduler(
        max_num_seqs=max_num_seqs,
        max_model_len=MAX_MODEL_LEN,
        block_size=math.lcm(BLOCK_SIZE, MAX_MODEL_LEN),
        **kwargs,
    )


def stream_input(
    req_id: str,
    num_tokens: int,
    *,
    resumable: bool = True,
    continuation: bool = False,
    max_tokens: int = 100,
    stop_token_ids: list[int] | None = None,
    repetition_detection: RepetitionDetectionParams | None = None,
    **kwargs,
) -> Request:
    params = SamplingParams(
        max_tokens=max_tokens,
        stop_token_ids=stop_token_ids,
        repetition_detection=repetition_detection,
        output_kind=RequestOutputKind.DELTA,
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=num_tokens,
        req_ids=[req_id],
        block_size=BLOCK_SIZE,
        sampling_params=params,
        **kwargs,
    )
    request.resumable = resumable
    request.continuation = continuation
    return request


def update(req_id: str, num_tokens: int, **kwargs) -> Request:
    """An input that continues the stream `req_id`."""
    return stream_input(req_id, num_tokens, continuation=True, **kwargs)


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


# Chunked prefill of a state request


# Per-request barrier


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
    if kind == "admitted":
        scheduler.admit_stream(admission_request(req_id))
    elif kind == "resumed":
        scheduler.admit_stream(admission_request(req_id))
        scheduler.add_request(update(req_id, 4))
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
    ],
)
def test_admission_counts_running_parked_and_resumed_rows(monkeypatch, first, second):
    scheduler = make_scheduler(monkeypatch, max_num_seqs=2)
    _hold_row(scheduler, first, "a")
    _hold_row(scheduler, second, "b")

    assert scheduler.admit_stream(admission_request("c")) == "active_limit"
    assert "c" not in scheduler.requests

    scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)

    assert scheduler.admit_stream(admission_request("c")) is None


# Per-request failure and terminal precedence


# Ordinary models
