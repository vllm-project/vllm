# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence
from dataclasses import dataclass, field

import msgspec
import pytest

from tests.v1.core.utils import create_requests
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_hints.actions import SetPriority
from vllm.v1.kv_hints.dispatch import KvHintDispatcher, KvHintResult
from vllm.v1.kv_hints.fields import ApplyAt, BlockHashes, Location, TokenRange

pytestmark = pytest.mark.cpu_test


def _priority(action_id: str, apply_at: str, blocks: dict, **overrides):
    return KvHintAction(
        action_id,
        "vllm.set_priority",
        "1.0",
        {
            "apply_at": apply_at,
            "blocks": blocks,
            "location": "GPU",
            "priority": 80,
            "ttl_unit": "sec",
            "ttl_value": 600,
            **overrides,
        },
    )


_AT_COMPLETION = _priority(
    "system-prompt", "completion", {"type": "token_range", "start": 0, "end": 16}
)
_AT_ADMISSION = _priority(
    "other-session", "admission", {"type": "block_hashes", "block_hashes": [7]}
)


@dataclass
class _RecordingExecutor:
    locations: frozenset[Location] = frozenset({"GPU"})
    calls: list[tuple[list, object]] = field(default_factory=list)

    def apply(self, hints: Sequence, request) -> list[KvHintResult]:
        self.calls.append((list(hints), request))
        return [KvHintResult("applied")] * len(hints)


def _request(*actions: KvHintAction, protocol_version: str = "0.1"):
    (request,) = create_requests(num_requests=1)
    request.kv_hints = KvHintsEnvelope(
        protocol_version=protocol_version,
        message_id="router/message",
        actions=list(actions),
    )
    return request


def _dispatcher(executor: _RecordingExecutor) -> KvHintDispatcher:
    dispatcher = KvHintDispatcher()
    dispatcher.register("vllm.set_priority", "1.0", SetPriority, executor)
    return dispatcher


def _statuses(results):
    return [(action.action_id, result.status) for action, result in results]


@pytest.mark.parametrize("successful", [True, False])
def test_completion_hint_runs_once_and_only_on_success(successful):
    executor = _RecordingExecutor()
    dispatcher = _dispatcher(executor)
    request = _request(_AT_COMPLETION)

    assert _statuses(dispatcher.dispatch(request)) == [("system-prompt", "deferred")]
    assert executor.calls == []

    finished = dispatcher.finish(request, successful=successful)

    if successful:
        assert _statuses(finished) == [("system-prompt", "applied")]
        ((hints, executed_for),) = executor.calls
        assert [hint.blocks for hint in hints] == [TokenRange(start=0, end=16)]
        assert executed_for is request
    else:
        assert finished == []
        assert executor.calls == []
    assert dispatcher.finish(request, successful=True) == []


def test_admission_hint_runs_at_dispatch_and_survives_abort():
    executor = _RecordingExecutor()
    dispatcher = _dispatcher(executor)
    request = _request(_AT_ADMISSION)

    assert _statuses(dispatcher.dispatch(request)) == [("other-session", "applied")]
    ((hints, executed_for),) = executor.calls
    assert [hint.blocks for hint in hints] == [BlockHashes(block_hashes=[7])]
    assert executed_for is request

    assert dispatcher.finish(request, successful=False) == []
    assert len(executor.calls) == 1


def test_each_hook_calls_the_executor_once_with_all_its_hints():
    executor = _RecordingExecutor()
    dispatcher = _dispatcher(executor)
    rest = _priority(
        "rest", "completion", {"type": "token_range", "start": 16}, priority=40
    )
    request = _request(_AT_COMPLETION, _AT_ADMISSION, rest)

    assert _statuses(dispatcher.dispatch(request)) == [
        ("system-prompt", "deferred"),
        ("other-session", "applied"),
        ("rest", "deferred"),
    ]
    assert _statuses(dispatcher.finish(request, successful=True)) == [
        ("system-prompt", "applied"),
        ("rest", "applied"),
    ]
    assert [[hint.priority for hint in hints] for hints, _ in executor.calls] == [
        [80],
        [80, 40],
    ]


def test_location_without_an_executor_is_unsupported():
    executor = _RecordingExecutor()
    dispatcher = _dispatcher(executor)
    on_cpu = _priority("cpu", "completion", {"type": "output_tokens"}, location="CPU")
    request = _request(on_cpu)

    assert _statuses(dispatcher.dispatch(request)) == [("cpu", "unsupported")]
    assert dispatcher.finish(request, successful=True) == []
    assert executor.calls == []


def test_backend_actions_are_left_to_the_backend():
    dispatcher = _dispatcher(_RecordingExecutor())
    request = _request(
        KvHintAction("fetch", "kv.fetch", "1.0", {"block_hashes": [1]}),
        _AT_COMPLETION,
    )

    assert _statuses(dispatcher.dispatch(request)) == [("system-prompt", "deferred")]


@pytest.mark.parametrize(
    ("action", "protocol_version", "status"),
    [
        (KvHintAction("bad", "vllm.set_priority", "1.0", {}), "0.1", "rejected"),
        (KvHintAction("new", "vllm.set_priority", "2.0", {}), "0.1", "unsupported"),
        (_AT_COMPLETION, "0.2", "unsupported"),
    ],
)
def test_unusable_actions_never_run(action, protocol_version, status):
    executor = _RecordingExecutor()
    dispatcher = _dispatcher(executor)
    request = _request(action, protocol_version=protocol_version)

    assert [r.status for _, r in dispatcher.dispatch(request)] == [status]
    assert dispatcher.finish(request, successful=True) == []
    assert executor.calls == []


class _Named(msgspec.Struct, frozen=True):  # type: ignore[call-arg]
    apply_at: ApplyAt
    name: str


def test_hints_run_in_envelope_order_across_action_types():
    executor = _RecordingExecutor()
    dispatcher = KvHintDispatcher()
    dispatcher.register("vllm.first", "1.0", _Named, executor)
    dispatcher.register("vllm.second", "1.0", _Named, executor)
    payloads = [("vllm.first", "a"), ("vllm.second", "b"), ("vllm.first", "c")]
    request = _request(
        *(
            KvHintAction(
                name, action_type, "1.0", {"apply_at": "admission", "name": name}
            )
            for action_type, name in payloads
        )
    )

    dispatcher.dispatch(request)

    assert [[hint.name for hint in hints] for hints, _ in executor.calls] == [
        ["a"],
        ["b"],
        ["c"],
    ]


class _Move(msgspec.Struct, frozen=True):  # type: ignore[call-arg]
    blocks: BlockHashes
    location: Location


def test_payload_without_apply_at_runs_at_its_registered_hook():
    executor = _RecordingExecutor()
    dispatcher = KvHintDispatcher()
    dispatcher.register("vllm.move", "1.0", _Move, executor, apply_at="admission")
    request = _request(
        KvHintAction(
            "move",
            "vllm.move",
            "1.0",
            {
                "blocks": {"type": "block_hashes", "block_hashes": [7]},
                "location": "GPU",
            },
        )
    )

    assert _statuses(dispatcher.dispatch(request)) == [("move", "applied")]


@pytest.mark.parametrize(
    ("payload_type", "apply_at"),
    [(SetPriority, "completion"), (_Move, None)],
    ids=["both", "neither"],
)
def test_hook_comes_from_exactly_one_place(payload_type, apply_at):
    with pytest.raises(ValueError, match="apply_at"):
        KvHintDispatcher().register(
            "vllm.test", "1.0", payload_type, _RecordingExecutor(), apply_at=apply_at
        )
