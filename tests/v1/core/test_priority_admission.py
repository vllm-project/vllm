# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for `max_priority_preemptions_per_step` and `priority_prefill_hold_tokens`:
under the priority policy, the step after one in which the KV cache had no room for a
waiting request preempts running requests of a lower priority for it, and prefills of
a lower priority sit out the steps of a request's first tokens."""

import itertools
from collections import deque
from collections.abc import Collection

import pytest

from vllm.config import LoRAConfig, ModelConfig
from vllm.lora.request import LoRARequest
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


_OPTIONS = ["max_priority_preemptions_per_step", "priority_prefill_hold_tokens"]


@pytest.mark.parametrize("option", _OPTIONS)
def test_requires_the_priority_policy(option):
    with pytest.raises(ValueError, match="the priority scheduling policy"):
        create_scheduler(**{option: 1})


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


@pytest.mark.parametrize("option", _OPTIONS)
def test_only_a_higher_priority_passes_a_session_without_room(option):
    """The session is tried first, as it holds KV blocks, and lacks 4 for its next
    chunk. "peer" and "hi" would fit."""
    bg = [_request("bg-0", 20, 2), _request("bg-1", 6, 2)]
    engine = _Engine(_session(4, 1), *bg, **{option: 1})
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


# Prefill held back for first tokens. The KV cache is large.
_HOLD: dict = dict(
    priority_prefill_hold_tokens=4,
    long_prefill_token_threshold=128,
    max_model_len=2048,
    num_blocks=1000,
)


def test_prefill_of_a_lower_priority_sits_out_the_first_tokens():
    """Four chunks of 128 tokens would fill the budget of 512 tokens and leave none to
    "hi". Those that run and those that wait sit out until it has its first 4 tokens.
    "decode" goes on."""
    engine = _Engine(_request("decode", 3, 2), **_HOLD)
    prefills = [f"prefill-{i}" for i in range(4)]
    engine.add(*(_request(request_id, 120, 2) for request_id in prefills))
    engine.step()
    engine.add(_request("late", 20, 2), _request("hi", 7))
    steps = [engine.step() for _ in range(5)]
    assert steps[:4] == [{"decode": 1, "hi": 104}] + [{"decode": 1, "hi": 1}] * 3
    assert steps[4].keys() == {"decode", *prefills}


@pytest.mark.parametrize(
    ("depth", "options", "num_steps"),
    [
        # Its 3 draft tokens may be rejected.
        (
            2,
            dict(
                async_scheduling=True,
                num_speculative_tokens=3,
                speculative_method="ngram_gpu",
            ),
            20,
        ),
        # A request runs in every fourth step only, and is not idle in the others.
        (4, dict(pipeline_parallel_size=4), 80),
    ],
)
def test_a_step_in_flight_counts_as_one_token(depth, options, num_steps):
    engine = _Engine(
        depth=depth, **_HOLD | options | dict(priority_prefill_hold_tokens=20)
    )
    engine.add(_request("prefill", 120, 2))
    engine.step()
    engine.add(_request("hi", 1, prompt_token=9))
    steps = [engine.step() for _ in range(num_steps + 1)]
    assert ["prefill" in step for step in steps] == [False] * num_steps + [True]


def test_requests_that_load_kv():
    """The KV connector loads 64 tokens of each. Request "hi" holds prefills back in
    the step that starts its load and once that is done. "late", with its own done, is
    not held back in the waiting loop, and the load of "low" starts meanwhile."""
    engine = _Engine(
        use_kv_connector=mock_kv(matched_tokens=64, is_async=True), **_HOLD
    )
    engine.add(_request("prefill", 120, 2))
    engine.step(loaded={"prefill"})
    engine.add(_request("late", 40, 2))
    engine.step(loaded={"late"})
    engine.add(_request("hi", 7))
    steps = [engine.step(), engine.step(loaded={"hi"})]
    low = _request("low", 40, 2)
    engine.add(low)
    steps.append(engine.step())
    assert steps == [{"late": 128}, {"prefill": 128, "late": 128}, {"hi": 40}]
    assert low.status == RequestStatus.WAITING_FOR_REMOTE_KVS


def test_a_request_with_one_token_left_is_not_held_back():
    """The KV connector has the others of both."""
    connector = mock_kv(matched_tokens=103, is_async=False)
    engine = _Engine(use_kv_connector=connector, **_HOLD)
    engine.add(_request("hi", 7), _request("low", 7, 2))
    assert engine.step() == {"hi": 1, "low": 1}


def test_nothing_is_held_for_a_request_that_the_kv_cache_has_no_room_for():
    """The step that finds out holds "prefill" back for "hi". The next ones do not, nor
    for the first 4 tokens of "mid", and no budget is left to try "hi" again until
    "decode" is done, which leaves the room."""
    engine = _Engine(
        _request("decode", 16, 2, max_tokens=9),
        priority_prefill_hold_tokens=4,
        max_num_batched_tokens=18,
        long_prefill_token_threshold=BLOCK_SIZE,
    )
    engine.add(_request("prefill", 12, 2))
    engine.step()
    engine.add(_request("mid", 1, 1))
    assert engine.step() == {"decode": 1, "mid": 8}
    engine.add(_request("hi", 18))
    steps = [engine.step() for _ in range(7)]
    assert steps[0] == {"decode": 1, "mid": 1}
    assert steps[1:6] == [{"decode": 1, "mid": 1, "prefill": 16}] * 5
    assert steps[6] == {"mid": 1, "hi": 16}


def test_room_waits_until_the_request_is_no_longer_held_back():
    """The KV cache has no room for "mid". Before the next step "hi" arrives, whose
    first 4 tokens go first."""
    engine = _Engine(
        _request("low", 16, 2),
        max_priority_preemptions_per_step=1,
        priority_prefill_hold_tokens=4,
    )
    engine.add(_request("mid", 20, 1))
    engine.step()
    engine.add(_request("hi", 1))
    steps = [engine.step() for _ in range(5)]
    assert [step.keys() for step in steps] == [{"low", "hi"}] * 4 + [{"hi", "mid"}]
    assert engine.preempted == ["low"]


def test_nothing_is_held_for_a_request_that_starts_again_with_its_first_tokens():
    engine = _Engine(_request("old", 3), **_HOLD)
    for _ in range(4):
        engine.step()
    engine.add(_request("prefill", 120, 2))
    engine.step()
    engine.scheduler.reset_prefix_cache(reset_running_requests=True)
    assert engine.step().keys() == {"old", "prefill"}


def test_nothing_is_held_for_a_request_without_a_free_running_slot():
    """A session keeps its own until its next chunk."""
    engine = _Engine(_session(4, 2), _request("decode", 3, 2), max_num_seqs=3, **_HOLD)
    engine.add(_request("prefill", 120, 2))
    engine.step()
    engine.add(_request("hi", 1))
    assert engine.step() == {"decode": 1, "prefill": 128}


@pytest.mark.parametrize("priority", [0, 1])
@pytest.mark.parametrize(
    ("options", "go_on"),
    [
        (dict(max_num_seqs=3), ["prefill-a", "prefill"]),
        (dict(num_blocks=131), ["prefill-a", "prefill"]),
        (dict(lora_config=LoRAConfig(max_loras=1)), ["prefill-a"]),
    ],
)
def test_no_prefill_keeps_what_a_peer_waits_for(options, go_on, priority):
    """While the first tokens of "hi" are due, "next" waits for a running slot, for KV
    blocks or for the LoRA slot that "hi" shares with "prefill-a"."""
    lora_a, lora_b = LoRARequest("a", 1, "/a"), LoRARequest("b", 2, "/b")
    engine = _Engine(**_HOLD | options)
    engine.scheduler.scheduler_reserve_full_isl = True
    engine.add(_request("prefill-a", 120, 2, lora_request=lora_a))
    engine.add(_request("prefill", 120, 2))
    engine.step()
    engine.add(_request("hi", 1, lora_request=lora_a))
    assert engine.step() == {"hi": 8}
    engine.add(_request("next", 120, priority, lora_request=lora_b))
    engine.step()
    assert [*engine.step()] == (go_on if priority == 0 else []) + ["hi"]


def _engine_with_slow_lookups() -> _Engine:
    """Its KV connector needs long to look up what it has of a request, which cannot
    start before. Only "decode" and "prefill" have started. Steps have held nothing back
    since "decode" got its first 4 tokens."""
    connector = mock_kv(matched_tokens=0, is_async=False)
    engine = _Engine(_request("decode", 1, 2), use_kv_connector=connector, **_HOLD)
    for _ in range(8):
        engine.step()
    engine.add(_request("prefill", 120, 2))
    engine.step()
    engine.scheduler.connector.config = mock_kv(0, False, num_defers_before_matching=99)
    return engine


def _held_steps(engine: _Engine, num_steps: int) -> list[int]:
    """Those of the next `num_steps` in which "prefill" is scheduled nothing."""
    return [step for step in range(num_steps) if "prefill" not in engine.step()]


@pytest.mark.parametrize("aborted", [False, True])
def test_every_second_step_holds_once_16_were_in_vain(aborted):
    """In each step a newcomer of a higher priority takes over. The count goes on, also
    when the one before is aborted."""
    engine = _engine_with_slow_lookups()
    held = []
    for i in range(24):
        engine.add(_request(f"{i}", 1, -i))
        if aborted and i:
            engine.scheduler.finish_requests(f"{i - 1}", RequestStatus.FINISHED_ABORTED)
        held += [i] * len(_held_steps(engine, 1))
    assert held == [*range(16), 17, 19, 21, 23]


@pytest.mark.parametrize(
    ("priority", "held"),
    [(-1, [*range(20), 21, 23]), (0, [*range(16), 17, 19, 21, 23])],
)
def test_progress_makes_up_for_no_step_in_vain(priority, held):
    """After 10 steps in vain, "hi" gets its first 4 tokens in the next 4. They count as
    in vain, too, if the request that cannot start goes before it."""
    engine = _engine_with_slow_lookups()
    engine.add(_request("slow", 1))
    steps = _held_steps(engine, 10)
    engine.scheduler.connector.config = mock_kv(matched_tokens=0, is_async=False)
    engine.add(_request("hi", 1, priority))
    steps += [10 + step for step in _held_steps(engine, 14)]
    assert steps == held
