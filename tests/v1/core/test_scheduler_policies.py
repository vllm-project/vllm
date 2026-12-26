# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.config.scheduler import (
    SchedulerConfig,
    SchedulerPolicies,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.policies import (
    FilterPolicy,
    RequestSelector,
    ScoreBinding,
    ScorePolicy,
    create_filter_policy,
    create_preemption_policy,
    create_queue_sort_policy,
    create_score_policy,
    register_filter_policy,
    register_score_policy,
)
from vllm.v1.core.sched.policies.registry import (
    unregister_filter_policy,
    unregister_score_policy,
)
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    PriorityRequestQueue,
    SchedulingPolicy,
    create_request_queue,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus


def _request(request_id: str, arrival_time: float, priority: int = 0) -> Request:
    return Request(
        request_id=request_id,
        prompt_token_ids=[1],
        sampling_params=SamplingParams(),
        pooling_params=None,
        arrival_time=arrival_time,
        priority=priority,
    )


def _fill(queue, requests: list[Request]) -> None:
    for request in requests:
        queue.add_request(request)


def test_fcfs_policy_matches_arrival_order_and_newest_victim():
    queue = create_queue_sort_policy("fcfs").create_request_queue()
    assert isinstance(queue, FCFSRequestQueue)
    first = _request("a", 1.0)
    second = _request("b", 2.0)
    _fill(queue, [first, second])
    assert queue.pop_request() is first
    preemption = create_preemption_policy("last_admitted")
    running = [first, second]
    assert preemption.select_victim(running) is second
    assert preemption.select_victim(running) is running[-1]


def test_priority_policy_matches_heap_order_and_victim_key():
    queue = create_queue_sort_policy("priority").create_request_queue()
    assert isinstance(queue, PriorityRequestQueue)
    low = _request("low", 1.0, priority=5)
    high = _request("high", 2.0, priority=1)
    tied_early = _request("early", 1.0, priority=5)
    tied_late = _request("late", 3.0, priority=5)
    _fill(queue, [low, high, tied_late])
    assert queue.pop_request() is high
    running = [tied_late, tied_early, high]
    preemption = create_preemption_policy("lowest_priority")
    victim_key = lambda request: (request.priority, request.arrival_time)
    assert preemption.select_victim(running) is max(running, key=victim_key)
    assert preemption.select_victim(running) is tied_late
    same_arrival = [
        _request("first", 4.0, priority=2),
        _request("second", 4.0, priority=2),
    ]
    assert preemption.select_victim(same_arrival) is same_arrival[0]


def test_create_request_queue_uses_queue_sort_policy():
    fcfs = create_request_queue(SchedulingPolicy.FCFS)
    priority = create_request_queue(SchedulingPolicy.PRIORITY)
    assert type(fcfs) is FCFSRequestQueue
    assert type(priority) is PriorityRequestQueue


def test_unknown_queue_sort_policy_fails_at_lookup():
    with pytest.raises(ValueError, match="Unknown queue-sort policy"):
        create_queue_sort_policy("sjf")


def test_default_policies_disable_filter_and_score():
    config = SchedulerConfig(max_model_len=32, is_encoder_decoder=False)
    selection = config.scheduler_policies
    assert isinstance(selection, SchedulerPolicies)
    assert selection.filters == []
    assert selection.scores == []
    assert selection.queue_sort == "fcfs"
    assert selection.preemption == "last_admitted"
    selector = RequestSelector(
        [],
        [],
        selection.candidate_window,
    )
    assert selector.filters == ()
    assert selector.scores == ()


class _RejectIds(FilterPolicy):
    name = "test-reject-ids"

    def __init__(self, request_ids: list[str]) -> None:
        self.request_ids = set(request_ids)

    def is_eligible(self, request: Request, position: int) -> bool:
        return request.request_id not in self.request_ids


class _PreferId(ScorePolicy):
    name = "test-prefer-id"

    def __init__(self, request_id: str, amount: float = 10.0) -> None:
        self.request_id = request_id
        self.amount = amount

    def score(self, request: Request, position: int) -> float:
        if request.request_id == self.request_id:
            return self.amount
        return 0.0


def test_filter_keeps_queue_order_inside_the_window():
    policy = create_queue_sort_policy("fcfs")
    queue = policy.create_request_queue()
    requests = [_request(name, float(index)) for index, name in enumerate("abcde")]
    _fill(queue, requests)
    composition = RequestSelector(
        filters=[_RejectIds(["a", "b"])],
        scores=[],
        candidate_window=3,
    )
    picked = composition.next_request(queue)
    assert picked is requests[2]
    assert [request.request_id for request in queue] == list("abcde")


def test_score_cannot_promote_a_request_outside_the_window():
    policy = create_queue_sort_policy("fcfs")
    queue = policy.create_request_queue()
    requests = [_request(name, float(index)) for index, name in enumerate("abcde")]
    _fill(queue, requests)
    composition = RequestSelector(
        filters=[],
        scores=[ScoreBinding(_PreferId("e", amount=100.0), weight=1.0)],
        candidate_window=2,
    )
    picked = composition.next_request(queue)
    assert picked is requests[0]


def test_score_reorders_only_inside_the_window_and_keeps_ties():
    policy = create_queue_sort_policy("fcfs")
    queue = policy.create_request_queue()
    requests = [_request(name, float(index)) for index, name in enumerate("abcd")]
    _fill(queue, requests)
    composition = RequestSelector(
        filters=[],
        scores=[ScoreBinding(_PreferId("c"), weight=1.0)],
        candidate_window=3,
    )
    picked = composition.next_request(queue)
    assert picked is requests[2]

    tied = RequestSelector(
        filters=[],
        scores=[ScoreBinding(_PreferId("nobody"), weight=1.0)],
        candidate_window=3,
    )
    picked = tied.next_request(queue)
    assert picked is requests[0]


def test_score_weight_changes_the_winner():
    policy = create_queue_sort_policy("fcfs")
    queue = policy.create_request_queue()
    requests = [_request(name, float(index)) for index, name in enumerate("ab")]
    _fill(queue, requests)
    composition = RequestSelector(
        filters=[],
        scores=[
            ScoreBinding(_PreferId("a", amount=5.0), weight=1.0),
            ScoreBinding(_PreferId("b", amount=3.0), weight=2.0),
        ],
        candidate_window=2,
    )
    picked = composition.next_request(queue)
    assert picked is requests[1]


def test_filtered_window_selects_nobody_and_leaves_the_queue():
    policy = create_queue_sort_policy("fcfs")
    queue = policy.create_request_queue()
    requests = [_request(name, float(index)) for index, name in enumerate("abc")]
    _fill(queue, requests)
    composition = RequestSelector(
        filters=[_RejectIds(["a", "b", "c"])],
        scores=[],
        candidate_window=2,
    )
    assert composition.next_request(queue) is None
    assert queue.pop_request() is requests[0]


def test_next_waiting_queue_picks_the_earlier_head():
    scheduler = create_scheduler()
    later = _request("later", 5.0)
    earlier = _request("earlier", 1.0)
    scheduler.waiting.add_request(later)
    scheduler.async_kv_waiting.add_request(earlier)
    assert scheduler._next_waiting_queue(True) is scheduler.async_kv_waiting
    assert scheduler._next_waiting_queue(False) is scheduler.waiting


def test_non_finite_score_fails_instead_of_falling_back():
    class _BadScore(ScorePolicy):
        name = "test-bad-score"

        def score(self, request: Request, position: int) -> float:
            return float("nan")

    policy = create_queue_sort_policy("fcfs")
    queue = policy.create_request_queue()
    queue.add_request(_request("a", 1.0))
    composition = RequestSelector(
        filters=[],
        scores=[ScoreBinding(_BadScore(), 1.0)],
        candidate_window=1,
    )
    with pytest.raises(ValueError, match="non-finite"):
        composition.next_request(queue)


def test_policies_instantiate_registered_policies_and_reject_unknown_names():
    @register_filter_policy
    class _Quota(FilterPolicy):
        name = "test-quota"

        def __init__(self, limit: int = 1) -> None:
            self.limit = limit

        def is_eligible(self, request: Request, position: int) -> bool:
            return position < self.limit

    @register_score_policy
    class _Boost(ScorePolicy):
        name = "test-boost"

        def score(self, request: Request, position: int) -> float:
            return 1.0

    try:
        quota = create_filter_policy("test-quota")
        scores = [ScoreBinding(create_score_policy("test-boost"), 1.0)]
        selector = RequestSelector([quota], scores, 4)
        assert selector.candidate_window == 4
        assert quota.name == "test-quota"
        assert quota.is_eligible(_request("a", 1.0), 0)
        assert not quota.is_eligible(_request("b", 2.0), 1)
        assert selector.scores[0].weight == 1.0
        with pytest.raises(ValueError, match="Unknown filter policy"):
            create_filter_policy("missing-filter")
    finally:
        unregister_filter_policy("test-quota")
        unregister_score_policy("test-boost")


def test_split_queue_sort_and_preemption_policies():
    # New split interfaces: comparator and victim choice are independent.
    fcfs_sort = create_queue_sort_policy("fcfs")
    first = _request("a", 1.0)
    second = _request("b", 2.0)
    assert fcfs_sort.comes_before(first, second)
    assert not fcfs_sort.comes_before(second, first)
    assert not fcfs_sort.comes_before(first, first)

    priority_sort = create_queue_sort_policy("priority")
    assert priority_sort.comes_before(
        _request("hi", 5.0, priority=1), _request("lo", 0.0, priority=5)
    )

    assert (
        create_preemption_policy("last_admitted").select_victim([first, second])
        is second
    )
    weak = _request("weak", 0.5, priority=9)
    assert (
        create_preemption_policy("lowest_priority").select_victim([second, weak])
        is weak
    )

    # Default pairing by QueueSort name, and explicit cross-pairing.
    def _config(policy: str = "fcfs", preemption: str | None = None) -> SchedulerConfig:
        return SchedulerConfig(
            max_model_len=32,
            is_encoder_decoder=False,
            policy=policy,  # type: ignore[arg-type]
            scheduler_policies=SchedulerPolicies(preemption=preemption),
        )

    fcfs_config = _config(preemption="last_admitted")
    assert isinstance(
        create_queue_sort_policy(
            fcfs_config.scheduler_policies.queue_sort
        ).create_request_queue(),
        FCFSRequestQueue,
    )
    assert (
        create_preemption_policy(
            fcfs_config.scheduler_policies.preemption
        ).select_victim([first, second])
        is second
    )
    assert fcfs_config.scheduler_policies.filters == []
    assert fcfs_config.scheduler_policies.scores == []
    priority_config = _config(policy="priority")
    weak = _request("weak", 0.5, priority=9)
    assert (
        create_preemption_policy(
            priority_config.scheduler_policies.preemption
        ).select_victim([first, weak])
        is weak
    )
    cross = _config(preemption="lowest_priority")
    weak = _request("weak", 0.5, priority=9)
    assert (
        create_preemption_policy(cross.scheduler_policies.preemption).select_victim(
            [first, weak]
        )
        is weak
    )
    assert isinstance(
        create_queue_sort_policy(
            priority_config.scheduler_policies.queue_sort
        ).create_request_queue(),
        PriorityRequestQueue,
    )
    with pytest.raises(ValueError, match="Unknown preemption policy"):
        create_preemption_policy("no-such-preemption")


def test_priority_queue_first_n_is_bounded_and_non_mutating():
    queue = PriorityRequestQueue()
    requests = [_request(str(i), float(i), priority=10 - i) for i in range(6)]
    _fill(queue, requests)
    assert [r.request_id for r in queue.first_n(3)] == ["5", "4", "3"]
    assert len(queue) == 6
    assert queue.first_n(0) == []


class _RejectA(FilterPolicy):
    name = "test-reject-a"

    def is_eligible(self, request: Request, position: int) -> bool:
        return request.request_id != "a"


class _PriorityScore(ScorePolicy):
    name = "test-priority-score"

    def score(self, request: Request, position: int) -> float:
        return float(request.priority)


def test_policy_interfaces_receive_request_and_position():
    policy = create_queue_sort_policy("fcfs")
    waiting = policy.create_request_queue()
    a = _request("a", 0.0)
    b = _request("b", 1.0, priority=3)
    waiting.add_request(a)
    waiting.add_request(b)
    composition = RequestSelector(
        filters=[_RejectA()],
        scores=[ScoreBinding(_PriorityScore(), 1.0)],
        candidate_window=3,
    )
    picked = composition.next_request(waiting)
    # Queue order is a(0), b(1): "a" is filtered, and "b" wins on score.
    assert picked is b


def test_total_score_overflow_is_rejected():
    class _Big(ScorePolicy):
        name = "test-big"

        def score(self, request: Request, position: int) -> float:
            return 1e308

    policy = create_queue_sort_policy("fcfs")
    queue = policy.create_request_queue()
    queue.add_request(_request("a", 1.0))
    composition = RequestSelector(
        filters=[],
        scores=[ScoreBinding(_Big(), 1.0), ScoreBinding(_Big(), 1.0)],
        candidate_window=1,
    )
    with pytest.raises(ValueError, match="non-finite total"):
        composition.next_request(queue)


def test_policies_resolve_defaults_from_policy():
    policies = SchedulerPolicies(
        filters=["x"],
        scores=[("y", 3.0)],
    )
    assert policies.filters == ["x"]
    assert policies.scores == [("y", 3.0)]
    assert isinstance(policies, SchedulerPolicies)

    # Unset preemption resolves to the default paired with `policy`.
    synced = SchedulerConfig(
        max_model_len=32,
        is_encoder_decoder=False,
        policy="priority",
    )
    assert synced.policy == "priority"
    assert synced.scheduler_policies.queue_sort == "priority"
    assert synced.scheduler_policies.preemption == "lowest_priority"


@register_score_policy
class _PreferLast(ScorePolicy):
    name = "test-int-prefer-last"

    def score(self, request: Request, position: int) -> float:
        return 10.0 if request.request_id == "2" else 0.0


@register_filter_policy
class _ToggleReject(FilterPolicy):
    name = "test-int-toggle-reject"
    active = True

    def is_eligible(self, request: Request, position: int) -> bool:
        return not (self.active and request.request_id in {"0", "1"})


def test_scheduler_score_promotes_within_window_end_to_end():
    scheduler = create_scheduler(
        max_num_seqs=2,
        scheduler_policies=SchedulerPolicies(
            scores=[("test-int-prefer-last", 2.0)],
            candidate_window=3,
        ),
    )
    assert scheduler._request_selector.scores[0].weight == 2.0
    for request in create_requests(3, num_tokens=10):
        scheduler.add_request(request)
    scheduler.schedule()
    assert [r.request_id for r in scheduler.running] == ["2", "0"]


def test_scheduler_filter_blocks_window_then_admits_end_to_end():
    try:
        _ToggleReject.active = True
        scheduler = create_scheduler(
            max_num_seqs=4,
            scheduler_policies=SchedulerPolicies(
                filters=["test-int-toggle-reject"],
                candidate_window=2,
            ),
        )
        for request in create_requests(3, num_tokens=10):
            scheduler.add_request(request)
        out = scheduler.schedule()
        assert out.num_scheduled_tokens == {}
        assert [r.request_id for r in scheduler.waiting] == ["0", "1", "2"]

        _ToggleReject.active = False
        out = scheduler.schedule()
        assert set(out.num_scheduled_tokens) == {"0", "1", "2"}
    finally:
        _ToggleReject.active = True


def test_scheduler_policies_override_preemption():
    scheduler = create_scheduler(
        scheduling_policy="priority",
        scheduler_policies=SchedulerPolicies(preemption="last_admitted"),
    )
    assert scheduler.policy is SchedulingPolicy.PRIORITY
    assert isinstance(scheduler.waiting, PriorityRequestQueue)
    a = _request("a", 1.0)
    b = _request("b", 2.0)
    assert scheduler._preemption.select_victim([a, b]) is b


def test_preemption_removes_the_policy_victim():
    """Lowest-priority victim is removed even when it is not the queue tail."""
    scheduler = create_scheduler(
        max_num_batched_tokens=100,
        block_size=16,
        num_blocks=11,
        enable_prefix_caching=False,
        scheduler_policies=SchedulerPolicies(preemption="lowest_priority"),
    )
    unimportant, important = create_requests(
        num_requests=2, num_tokens=80, block_size=16
    )
    unimportant.priority = 9
    important.priority = 0

    scheduler.add_request(unimportant)
    first = scheduler.schedule()
    scheduler.add_request(important)
    scheduler.schedule()
    assert [request.request_id for request in scheduler.running] == [
        unimportant.request_id,
        important.request_id,
    ]

    scheduler.update_from_output(
        first,
        ModelRunnerOutput(
            req_ids=[unimportant.request_id],
            sampled_token_ids=[[0]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    scheduler.schedule()
    assert scheduler.running == [important]
    assert unimportant.status == RequestStatus.PREEMPTED


def test_default_scheduler_admits_in_arrival_order():
    scheduler = create_scheduler(max_num_seqs=2)
    assert scheduler._request_selector.filters == ()
    assert scheduler._request_selector.scores == ()
    assert isinstance(scheduler.waiting, FCFSRequestQueue)
    for request in create_requests(3, num_tokens=10):
        scheduler.add_request(request)
    scheduler.schedule()
    assert [request.request_id for request in scheduler.running] == ["0", "1"]
    assert [request.request_id for request in scheduler.waiting] == ["2"]


def test_default_fcfs_victim_is_the_running_tail():
    scheduler = create_scheduler()
    first = _request("a", 1.0)
    second = _request("b", 2.0)
    assert scheduler._preemption.select_victim([first, second]) is second


def test_selector_without_filters_or_scores_returns_the_head():
    queue = create_queue_sort_policy("fcfs").create_request_queue()
    first = _request("a", 1.0)
    second = _request("b", 2.0)
    _fill(queue, [first, second])
    assert RequestSelector([], [], 5).next_request(queue) is first
    assert list(queue) == [first, second]


def test_selector_next_request_on_empty_queue_is_none():
    queue = create_queue_sort_policy("fcfs").create_request_queue()
    assert RequestSelector([], [], 5).next_request(queue) is None


def test_selector_rejects_a_zero_candidate_window():
    with pytest.raises(ValueError, match="candidate_window"):
        RequestSelector([], [], 0)


def test_selector_remove_request_pops_the_head():
    queue = create_queue_sort_policy("fcfs").create_request_queue()
    first = _request("a", 1.0)
    second = _request("b", 2.0)
    _fill(queue, [first, second])
    selector = RequestSelector([], [], 5)
    assert selector.remove_request(queue, None) is first
    assert selector.remove_request(queue, second) is second
    assert not queue


def test_selector_remove_request_drops_a_non_head():
    queue = create_queue_sort_policy("fcfs").create_request_queue()
    first, second, third = (_request(name, float(i)) for i, name in enumerate("abc"))
    _fill(queue, [first, second, third])
    assert RequestSelector([], [], 5).remove_request(queue, second) is second
    assert list(queue) == [first, third]


def test_next_waiting_queue_keeps_waiting_on_a_tie():
    scheduler = create_scheduler()
    scheduler.waiting.add_request(_request("w", 1.0))
    scheduler.async_kv_waiting.add_request(_request("a", 1.0))
    assert scheduler._next_waiting_queue(True) is scheduler.waiting


def test_next_waiting_queue_uses_async_kv_when_waiting_is_empty():
    scheduler = create_scheduler()
    scheduler.async_kv_waiting.add_request(_request("a", 1.0))
    assert scheduler._next_waiting_queue(True) is scheduler.async_kv_waiting


def test_next_waiting_queue_priority_picks_the_lower_priority_number():
    scheduler = create_scheduler(scheduling_policy="priority")
    scheduler.waiting.add_request(_request("w", 1.0, priority=5))
    scheduler.async_kv_waiting.add_request(_request("a", 2.0, priority=1))
    assert scheduler._next_waiting_queue(True) is scheduler.async_kv_waiting


def test_fcfs_first_n_is_bounded_and_non_mutating():
    queue = FCFSRequestQueue()
    requests = [_request(str(i), float(i)) for i in range(4)]
    _fill(queue, requests)
    assert [request.request_id for request in queue.first_n(2)] == ["0", "1"]
    assert len(queue) == 4


def test_unknown_score_policy_fails_at_lookup():
    with pytest.raises(ValueError, match="Unknown score policy"):
        create_score_policy("missing-score")


def test_duplicate_policy_registration_is_rejected():
    @register_filter_policy
    class _Once(FilterPolicy):
        name = "test-dup-filter"

        def is_eligible(self, request: Request, position: int) -> bool:
            return True

    class _Again(FilterPolicy):
        name = "test-dup-filter"

        def is_eligible(self, request: Request, position: int) -> bool:
            return True

    try:
        with pytest.raises(ValueError, match="already registered"):
            register_filter_policy(_Again)
    finally:
        unregister_filter_policy("test-dup-filter")


def test_default_candidate_window_is_five():
    config = SchedulerConfig(max_model_len=32, is_encoder_decoder=False)
    assert config.scheduler_policies.candidate_window == 5
    assert config.scheduler_policies.queue_sort == "fcfs"
    assert config.scheduler_policies.preemption == "last_admitted"
