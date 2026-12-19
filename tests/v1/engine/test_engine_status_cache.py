# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The client's FT status cache has two writers; a push must not drop either."""

import asyncio
import contextlib

from vllm.v1.engine.core_client import AsyncMPClient, _update_engine_status
from vllm.v1.fault_tolerance.utils import FaultToleranceRequest, FaultToleranceResult


def test_push_replaces_engine_owned_keys():
    cache: dict[int, dict] = {0: {"id": 0, "status": "unhealthy", "fault_info": "RE"}}

    _update_engine_status(cache, 0, {"id": 0, "status": "healthy"})

    assert cache[0] == {"id": 0, "status": "healthy"}, (
        "a recovery push must clear the stale fault_info it no longer sends"
    )


def test_push_keeps_the_client_side_ft_apply_outcome():
    """handle_fault() records why an FT apply failed, for GET /status.

    The engine core knows nothing about those keys and does not resend them,
    so replacing the entry wholesale loses the operator's only record of the
    failed recovery attempt.
    """
    cache: dict[int, dict] = {
        1: {
            "id": 1,
            "status": "dead",
            "last_ft_request_id": "req-1",
            "ft_error": "status is DEAD",
        }
    }

    _update_engine_status(cache, 1, {"id": 1, "status": "unhealthy"})

    assert cache[1]["status"] == "unhealthy"
    assert cache[1]["last_ft_request_id"] == "req-1"
    assert cache[1]["ft_error"] == "status is DEAD"


def test_a_push_for_an_unseen_engine_seeds_the_entry():
    cache: dict[int, dict] = {}

    _update_engine_status(cache, 2, {"id": 2, "status": "healthy"})

    assert cache == {2: {"id": 2, "status": "healthy"}}


def test_a_push_that_carries_the_keys_itself_wins():
    """The engine core is still authoritative for anything it does send."""
    cache: dict[int, dict] = {0: {"id": 0, "ft_error": "old"}}

    _update_engine_status(cache, 0, {"id": 0, "status": "healthy", "ft_error": "new"})

    assert cache[0]["ft_error"] == "new"


def test_entries_for_other_engines_are_untouched():
    cache: dict[int, dict] = {
        0: {"id": 0, "status": "healthy"},
        1: {"id": 1, "status": "unhealthy", "ft_error": "boom"},
    }

    _update_engine_status(cache, 0, {"id": 0, "status": "unhealthy"})

    assert cache[1] == {"id": 1, "status": "unhealthy", "ft_error": "boom"}


def test_push_keeps_the_ft_state_handle_fault_wrote():
    """The e2e tests wait on ft_state == "failed"; a push must not drop it."""
    cache: dict[int, dict] = {0: {"id": 0, "status": "dead", "ft_state": "failed"}}

    _update_engine_status(cache, 0, {"id": 0, "status": "dead"})

    assert cache[0]["ft_state"] == "failed"


def _apply(push: dict, outcome: FaultToleranceResult | BaseException) -> dict:
    """Run one handle_fault() whose engine pushes `push` before it answers."""
    client = object.__new__(AsyncMPClient)
    client.engine_ranks_managed = [0]
    client._engine_status = {0: {"id": 0, "status": "unhealthy"}}

    async def call_utility_async(method, request):
        _update_engine_status(client._engine_status, 0, dict(push))
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    client.call_utility_async = call_utility_async  # type: ignore[method-assign]
    request = FaultToleranceRequest("retry", {}, "r1")
    with contextlib.suppress(asyncio.CancelledError):
        asyncio.run(client.handle_fault(request))
    # A later push must not undo what handle_fault recorded.
    _update_engine_status(client._engine_status, 0, dict(push))
    return client._engine_status[0]


def test_failed_recovery_stays_recorded():
    status = _apply({"id": 0, "status": "dead"}, FaultToleranceResult("r1", False, "x"))

    assert status["ft_state"] == "failed"
    assert status["ft_error"] == "x"


def test_successful_recovery_ends_recovering():
    status = _apply({"id": 0, "status": "healthy"}, FaultToleranceResult("r1", True))

    assert "ft_state" not in status, "a stale 'recovering' rejects later recoveries"


def test_cancelled_recovery_ends_recovering():
    status = _apply({"id": 0, "status": "unhealthy"}, asyncio.CancelledError())

    assert "ft_state" not in status, "a stale 'recovering' rejects later recoveries"
