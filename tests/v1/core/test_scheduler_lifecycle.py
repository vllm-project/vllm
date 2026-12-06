# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import enum
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pytest

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from .utils import EOS_TOKEN_ID, create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test


class Command(enum.StrEnum):
    ADD_A = "add-a"
    ADD_B = "add-b"
    ADD_SESSION = "add-session"
    CONTINUE_SESSION = "continue-session"
    STEP = "step"
    ZERO_TOKEN_STEP = "zero-token-step"
    ABORT_A = "abort-a"
    ABORT_B = "abort-b"
    CLOSE_SESSION = "close-session"


@dataclass(frozen=True)
class LifecycleSnapshot:
    active: frozenset[str]
    running: frozenset[str]
    waiting: frozenset[str]
    block_owners: frozenset[str]
    statuses: dict[str, RequestStatus]


class LifecycleOracle:
    """Policy-independent request and KV ownership model."""

    def __init__(self) -> None:
        self.active: set[str] = set()
        self.terminal: set[str] = set()

    def admitted(self, request_id: str) -> None:
        if request_id not in self.terminal:
            self.active.add(request_id)

    def finished(self, request_id: str) -> None:
        self.active.discard(request_id)
        self.terminal.add(request_id)

    def check(self, snapshot: LifecycleSnapshot) -> None:
        assert snapshot.active == self.active
        assert not snapshot.running & snapshot.waiting
        assert snapshot.running | snapshot.waiting == snapshot.active
        assert snapshot.block_owners <= snapshot.active
        assert not self.terminal & (
            snapshot.running | snapshot.waiting | snapshot.block_owners
        )
        assert all(
            snapshot.statuses[request_id] == RequestStatus.RUNNING
            for request_id in snapshot.running
        )
        assert all(
            not RequestStatus.is_finished(snapshot.statuses[request_id])
            and snapshot.statuses[request_id] != RequestStatus.RUNNING
            for request_id in snapshot.waiting
        )


class LifecycleDriver:
    def __init__(self) -> None:
        self.scheduler = create_scheduler(
            max_num_seqs=2,
            max_num_batched_tokens=16,
            max_model_len=96,
            num_blocks=5,
            block_size=32,
        )
        assert isinstance(self.scheduler, Scheduler)
        self.oracle = LifecycleOracle()
        self.requests: dict[str, Request] = {}
        self.saw_preemption = False
        self.initial_free_blocks = (
            self.scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
        )
        self.check()

    def _new_request(
        self, request_id: str, *, resumable: bool = False, num_tokens: int = 40
    ) -> Request:
        (request,) = create_requests(
            num_requests=1,
            num_tokens=num_tokens,
            max_tokens=40,
            req_ids=[request_id],
            block_size=32,
        )
        request.resumable = resumable
        return request

    def _add(self, request_id: str, *, resumable: bool = False) -> None:
        if request_id in self.requests:
            return
        request = self._new_request(request_id, resumable=resumable)
        self.requests[request_id] = request
        self.scheduler.add_request(request)
        self.oracle.admitted(request_id)

    def _continue_session(self) -> None:
        session = self.requests.get("session")
        if session is None or session.is_finished():
            return
        self.scheduler.add_request(
            self._new_request("session", resumable=True, num_tokens=4)
        )

    def _finish(self, request_id: str) -> None:
        request = self.requests.get(request_id)
        if request is None or request.is_finished():
            return
        self.scheduler.finish_requests(request_id, RequestStatus.FINISHED_ABORTED)
        self.oracle.finished(request_id)

    def _close_session(self) -> None:
        session = self.requests.get("session")
        if session is None or session.is_finished():
            return
        self.scheduler.add_request(self._new_request("session", num_tokens=1))
        if session.is_finished():
            self.oracle.finished("session")

    def _step(self, *, zero_token: bool = False) -> None:
        scheduler_output = self.scheduler.schedule()
        req_ids = list(scheduler_output.num_scheduled_tokens)
        sampled_token_ids: list[list[int]] = []
        for request_id in req_ids:
            request = self.requests[request_id]
            if request.is_prefill_chunk:
                sampled_token_ids.append([])
            else:
                sampled_token_ids.append([EOS_TOKEN_ID if zero_token else 1])
        self.scheduler.update_from_output(
            scheduler_output,
            ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=sampled_token_ids,
            ),
        )
        for request_id in req_ids:
            request = self.requests[request_id]
            if request.is_finished():
                self.oracle.finished(request_id)

    def apply(self, command: Command) -> None:
        match command:
            case Command.ADD_A:
                self._add("a")
            case Command.ADD_B:
                self._add("b")
            case Command.ADD_SESSION:
                self._add("session", resumable=True)
            case Command.CONTINUE_SESSION:
                self._continue_session()
            case Command.STEP:
                self._step()
            case Command.ZERO_TOKEN_STEP:
                self._step(zero_token=True)
            case Command.ABORT_A:
                self._finish("a")
            case Command.ABORT_B:
                self._finish("b")
            case Command.CLOSE_SESSION:
                self._close_session()
        self.check()

    def _snapshot(self) -> LifecycleSnapshot:
        running = frozenset(request.request_id for request in self.scheduler.running)
        waiting = frozenset(
            request.request_id
            for queue in (
                self.scheduler.waiting,
                self.scheduler.kv_holding_waiting,
                self.scheduler.async_kv_waiting,
            )
            for request in queue
        )
        managers = self.scheduler.kv_cache_manager.coordinator.single_type_managers
        block_owners = frozenset(
            request_id
            for manager in managers
            for request_id, blocks in manager.req_to_blocks.items()
            if blocks
        )
        return LifecycleSnapshot(
            active=frozenset(self.scheduler.requests),
            running=running,
            waiting=waiting,
            block_owners=block_owners,
            statuses={
                request_id: request.status
                for request_id, request in self.scheduler.requests.items()
            },
        )

    def check(self) -> None:
        snapshot = self._snapshot()
        self.saw_preemption |= RequestStatus.PREEMPTED in snapshot.statuses.values()
        self.oracle.check(snapshot)

    def drain(self) -> None:
        self._close_session()
        for _ in range(128):
            if not self.scheduler.has_requests():
                break
            self._step()
        else:
            raise AssertionError("scheduler did not drain to quiescence")
        self.check()
        assert (
            self.scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
            == self.initial_free_blocks
        )


def replay(trace: Sequence[Command]) -> LifecycleDriver:
    driver = LifecycleDriver()
    for command in trace:
        driver.apply(command)
    driver.drain()
    return driver


def minimize_trace(
    trace: Sequence[Command], fails: Callable[[Sequence[Command]], bool]
) -> tuple[Command, ...]:
    """Greedily remove commands while preserving a deterministic failure."""
    reduced = list(trace)
    index = 0
    while index < len(reduced):
        candidate = reduced[:index] + reduced[index + 1 :]
        if fails(candidate):
            reduced = candidate
        else:
            index += 1
    return tuple(reduced)


def generated_trace(seed: int, depth: int = 24) -> tuple[Command, ...]:
    rng = random.Random(seed)
    commands = list(Command)
    return (
        Command.ADD_A,
        Command.ADD_B,
        Command.ADD_SESSION,
        *(rng.choice(commands) for _ in range(depth)),
    )


def assert_trace(trace: Sequence[Command], *, seed: int | None = None) -> None:
    try:
        replay(trace)
    except AssertionError:

        def fails(candidate: Sequence[Command]) -> bool:
            try:
                replay(candidate)
            except AssertionError:
                return True
            return False

        reduced = minimize_trace(trace, fails)
        pytest.fail(
            f"seed={seed}, replay={[command.value for command in reduced]}",
            pytrace=True,
        )


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 5, 8, 13, 21])
def test_bounded_lifecycle_exploration(seed: int):
    assert_trace(generated_trace(seed), seed=seed)


@pytest.mark.parametrize(
    "trace",
    [
        (
            Command.ADD_A,
            Command.STEP,
            Command.ADD_B,
            Command.STEP,
            Command.ABORT_A,
            Command.STEP,
        ),
        (
            Command.ADD_SESSION,
            Command.STEP,
            Command.STEP,
            Command.ZERO_TOKEN_STEP,
            Command.CONTINUE_SESSION,
            Command.STEP,
            Command.CLOSE_SESSION,
            Command.ADD_B,
            Command.STEP,
        ),
    ],
)
def test_lifecycle_trace_replay(trace: tuple[Command, ...]):
    assert_trace(trace)


def test_preemption_and_resumption_trace():
    driver = replay((Command.ADD_A, Command.ADD_B, *(Command.STEP,) * 50))
    assert driver.saw_preemption


def test_oracle_detects_duplicate_membership():
    oracle = LifecycleOracle()
    oracle.admitted("request")
    snapshot = LifecycleSnapshot(
        active=frozenset({"request"}),
        running=frozenset({"request"}),
        waiting=frozenset({"request"}),
        block_owners=frozenset({"request"}),
        statuses={"request": RequestStatus.RUNNING},
    )

    with pytest.raises(AssertionError):
        oracle.check(snapshot)


def test_trace_reduction():
    trace = tuple(Command)
    reduced = minimize_trace(trace, lambda candidate: Command.ABORT_B in candidate)
    assert reduced == (Command.ABORT_B,)
