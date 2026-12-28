# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for `max_priority_preemptions_per_step`: under the priority policy, the step
after one in which the KV cache had no room for a waiting request preempts running
requests of a lower priority for it."""

import itertools
from collections import deque
from collections.abc import Collection

import pytest

from vllm.config import ModelConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from .utils import create_scheduler, mamba_layer, mock_kv, new_mamba_spec

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

BLOCK_SIZE = 16
_arrival_times = itertools.count()
init_none_hash(sha256)


def _request(
    request_id: str,
    num_blocks: int,
    priority: int = 0,
    max_tokens: int = 64,
    prompt_token: int = 0,
    **kwargs,
) -> Request:
    """Its prompt fills `num_blocks` blocks, with room in the last one for 8 tokens."""
    return Request(
        request_id=request_id,
        prompt_token_ids=[prompt_token] * (num_blocks * BLOCK_SIZE - 8),
        sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
        pooling_params=None,
        arrival_time=next(_arrival_times),
        priority=priority,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
        **kwargs,
    )


def _session(num_blocks: int, priority: int = 0, **kwargs) -> Request:
    """An input chunk of a session, which keeps its KV blocks until the next one."""
    return _request(
        "session", num_blocks, priority, max_tokens=1, resumable=True, **kwargs
    )


class _Engine:
    """A priority scheduler with 32 KV blocks and `depth` steps in flight, in which
    the `running` requests are past their prefill."""

    def __init__(self, *running: Request, depth: int = 1, **options) -> None:
        defaults: dict = dict(
            scheduling_policy="priority",
            max_num_batched_tokens=512,
            max_model_len=384,
            num_blocks=33,  # One is the null block.
        )
        self.scheduler = create_scheduler(**defaults | options)
        self.preempted: list[str] = []
        self._in_flight: deque[tuple[SchedulerOutput, ModelRunnerOutput]] = deque()
        self._depth = depth
        self.add(*running)
        for _ in range(20):
            if all(req.num_computed_tokens >= req.num_prompt_tokens for req in running):
                break
            self.step()

    def add(self, *requests: Request) -> None:
        for request in requests:
            self.scheduler.add_request(request)

    def step(self, loaded: Collection[str] = ()) -> dict[str, int]:
        """Schedule a step and process the oldest one in flight, which samples a token
        for each request past its prefill. The async KV loads of `loaded` are done
        then. Return the number of tokens scheduled for each request."""
        output = self.scheduler.schedule()
        self.preempted += sorted(output.preempted_req_ids or ())
        req_ids = list(output.num_scheduled_tokens)
        sampled_token_ids = [
            [] if self.scheduler.requests[req_id].is_prefill_chunk else [0]
            for req_id in req_ids
        ]
        connector_output = KVConnectorOutput(finished_recving=set(loaded))
        self._in_flight.append(
            (
                output,
                ModelRunnerOutput(
                    req_ids=req_ids,
                    sampled_token_ids=sampled_token_ids,
                    kv_connector_output=connector_output,
                ),
            )
        )
        if len(self._in_flight) == self._depth:
            self.scheduler.update_from_output(*self._in_flight.popleft())
        return output.num_scheduled_tokens


def test_requires_the_priority_policy():
    with pytest.raises(ValueError, match="the priority scheduling policy"):
        create_scheduler(max_priority_preemptions_per_step=1)


@pytest.mark.parametrize(
    ("max_preemptions", "num_blocks", "priority", "prompt_token", "victims"),
    [
        (0, 8, 0, 0, []),  # Off by default.
        (4, 8, 0, 0, ["late"]),
        (4, 12, 0, 0, ["late", "small"]),
        (4, 15, 0, 2, ["large", "late", "small"]),  # It shares those 5 blocks too.
        (4, 23, 0, 0, ["large", "late", "mid", "small"]),
        (3, 23, 0, 0, []),  # It takes four.
        (4, 23, 1, 0, []),  # "mid" is of its own priority.
    ],
)
@pytest.mark.parametrize("reserve_full_isl", [True, False])
def test_preempts_the_last_in_line_until_there_is_room(
    max_preemptions, num_blocks, priority, prompt_token, victims, reserve_full_isl
):
    """The lowest priority, then the latest arrival first, and none if that would not
    do. 7 blocks are free. "small" and "late" share 5 of the 6 they hold each, which
    come free with the second of them."""
    engine = _Engine(
        _request("large", 8, 2, prompt_token=1),
        _request("small", 6, 2, prompt_token=2),
        _request("late", 6, 2, prompt_token=2),
        _request("mid", 10, 1, prompt_token=3),
        max_priority_preemptions_per_step=max_preemptions,
        enable_prefix_caching=True,
    )
    assert (engine.scheduler.priority_admission is None) == (max_preemptions == 0)
    engine.scheduler.scheduler_reserve_full_isl = reserve_full_isl
    engine.add(_request("hi", num_blocks, priority, prompt_token=prompt_token))
    steps = [engine.step() for _ in range(3)]
    assert ["hi" in step for step in steps] == [False] + [bool(victims)] * 2
    assert sorted(engine.preempted) == victims


def test_the_room_is_for_the_request():
    """In the step that makes it, nothing of a lower priority takes any: neither the
    next chunk of "prefill", nor the one of the session, which goes first in the
    waiting loop as it holds KV blocks, nor "small". "bg" decodes on. The next step
    goes on with all that fits."""
    prefill, bg = _request("prefill", 17, 2), _request("bg", 1, 2)
    engine = _Engine(
        _session(4, 3),
        _request("late", 11, 2),
        max_priority_preemptions_per_step=2,
        long_prefill_token_threshold=4 * BLOCK_SIZE,
    )
    for request in (prefill, bg):
        engine.add(request)
        engine.step()
    engine.add(_session(6, 3), _request("small", 1, 2), _request("hi", 12))
    assert engine.step() == {"late": 1, "prefill": 64, "bg": 1}
    assert engine.step() == {"bg": 1, "hi": 64}
    assert engine.scheduler.prefill_kv_stopped
    assert engine.step() == {"prefill": 64, "bg": 1, "hi": 64}
    assert engine.preempted == ["late"]


def test_only_a_higher_priority_passes_a_session_without_room():
    """The session is tried first, as it holds KV blocks, and lacks 4 for its next
    chunk. "peer" and "hi" would fit."""
    bg = [_request("bg-0", 20, 2), _request("bg-1", 6, 2)]
    engine = _Engine(_session(4, 1), *bg, max_priority_preemptions_per_step=1)
    engine.add(_session(6, 1), _request("peer", 1, 1), _request("hi", 1))
    assert engine.step() == {"bg-0": 1, "bg-1": 1, "hi": 8}


def test_room_that_lands_later_is_awaited_and_kept():
    """With a KV connector that loads asynchronously, the blocks of "late" are free
    once the steps in flight are processed. Until then no other is preempted, and
    "prefill" sits out."""
    prefill = _request("prefill", 16, 2)
    engine = _Engine(
        depth=3,
        max_priority_preemptions_per_step=1,
        async_scheduling=True,
        long_prefill_token_threshold=4 * BLOCK_SIZE,
    )
    # As in test_deferred_block_free.py: the gate cannot be reached on CPU.
    engine.scheduler.defer_block_free = True
    engine.add(_request("bg", 6, 2), _request("late", 8, 2))
    for _ in range(2):
        engine.step()
    engine.add(prefill)
    for _ in range(2):
        engine.step()
    engine.add(_request("hi", 9))
    steps = [engine.step() for _ in range(4)]
    assert steps[0] == {"bg": 1, "late": 1, "prefill": 64}
    assert steps[1:] == [{"bg": 1}, {"bg": 1}, {"bg": 1, "hi": 64}]
    assert engine.preempted == ["late"]


@pytest.mark.parametrize(
    ("meanwhile", "victims"),
    [("held", ["bg"]), ("paused", ["bg"]), ("started", []), ("aborted", [])],
)
def test_a_step_that_admits_new_requests_makes_room_for_one_that_still_waits(
    monkeypatch, meanwhile, victims
):
    """The step after the refusal is held by the cross-DP prefill hold, for MoE models,
    or paused. It may start a session's next chunk."""
    monkeypatch.setattr(ModelConfig, "is_moe", property(lambda self: True))
    engine = _Engine(
        _session(4),
        _request("rt", 8),
        _request("bg", 16, 2),
        max_priority_preemptions_per_step=2,
        enable_prefill_hold=True,
        data_parallel_size=2,
    )
    scheduler = engine.scheduler
    engine.add(_session(10))
    engine.step()
    if meanwhile == "held":
        scheduler.prefill_hold.hold = True
    else:
        scheduler.set_pause_state(PauseState.PAUSED_NEW)
    done = {"started": ["rt"], "aborted": ["session"]}.get(meanwhile, [])
    scheduler.finish_requests(done, RequestStatus.FINISHED_ABORTED)
    assert ("session" in engine.step()) == (meanwhile == "started")
    assert engine.preempted == []
    scheduler.prefill_hold.hold = False
    scheduler.set_pause_state(PauseState.UNPAUSED)
    engine.step()
    assert engine.preempted == victims


def test_no_room_for_a_request_that_waits_for_its_cached_prefix():
    """In a hybrid layout, "a" computes it in the same step. "big" was refused for
    room before. The next step starts "hi" and also "low", as no room is kept."""
    mamba = mamba_layer(new_mamba_spec(BLOCK_SIZE), enable_prefix_caching=True)
    engine = _Engine(
        _request("bg", 24, 2, prompt_token=1),
        max_priority_preemptions_per_step=1,
        enable_prefix_caching=True,
        mamba_layer_config=mamba,
        num_blocks=49,
    )
    engine.add(_request("big", 24, prompt_token=2))
    engine.step()
    engine.scheduler.finish_requests("big", RequestStatus.FINISHED_ABORTED)
    engine.add(_request("a", 9), _request("hi", 9), _request("low", 1, 1))
    assert engine.step() == {"bg": 1, "a": 128}
    assert engine.step() == {"bg": 1, "a": 8, "hi": 8, "low": 8}
    assert engine.preempted == []


@pytest.mark.parametrize(
    ("method", "answer", "victims"),
    [
        ("has_pending_block_frees", lambda: True, []),
        ("can_preempt", lambda request_id: request_id != "late", ["bg"]),
        # Not known yet for "hi".
        (
            "get_num_new_matched_tokens",
            lambda request, _: (None if request.request_id == "hi" else 0, False),
            ["late"],
        ),
    ],
)
def test_the_kv_connector_has_a_say(monkeypatch, method, answer, victims):
    """It may put a preemption off or rule one out, as in the running loop. The room is
    kept for one step only: "late" is back in the next one."""
    engine = _Engine(
        _request("rt", 16),
        _request("bg", 7, 2),
        _request("late", 7, 2),
        max_priority_preemptions_per_step=1,
        use_kv_connector=mock_kv(matched_tokens=0, is_async=False),
    )
    engine.add(_request("hi", 9))
    engine.step()
    monkeypatch.setattr(engine.scheduler.connector, method, answer)
    engine.step()
    assert "late" in engine.step()
    assert engine.preempted == victims
