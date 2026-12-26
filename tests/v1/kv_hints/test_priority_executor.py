# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The G1 executors turn vllm.set_priority / vllm.clear_priority hints into
session holds on a request's cached GPU blocks."""

from types import SimpleNamespace

import pytest

from tests.v1.core.test_prefix_caching import (
    make_kv_cache_config,
    make_kv_cache_manager,
    make_request,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.kv_priority_executor import (
    G1ClearPriorityExecutor,
    G1PriorityExecutor,
)
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_hints.actions import ClearPriority, SetPriority
from vllm.v1.kv_hints.dispatch import KvHintDispatcher, KvHintResult
from vllm.v1.kv_hints.fields import BlockHashes, OutputTokens, TokenRange

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 16
APPLIED = KvHintResult("applied")


@pytest.fixture(autouse=True)
def _hash_fn():
    init_none_hash(sha256)


@pytest.fixture
def now(monkeypatch):
    import vllm.v1.core.priority_eviction_queue as eviction

    now = [100.0]
    monkeypatch.setattr(eviction, "time", SimpleNamespace(monotonic=lambda: now[0]))
    return now


def _manager():
    return make_kv_cache_manager(
        make_kv_cache_config(BLOCK_SIZE, 32),
        max_model_len=256,
        hash_block_size=BLOCK_SIZE,
        enable_caching=True,
    )


def _cached_request(manager, request_id="r", session_id="alice", num_output=0):
    """A request whose 32-token prompt (plus `num_output` generated tokens) is
    computed and cached, as it is when its completion hints run."""
    request = make_request(
        request_id, list(range(32)), BLOCK_SIZE, sha256, session_id=session_id
    )
    assert manager.allocate_slots(request, 32) is not None
    if num_output:
        request.num_computed_tokens = 32
        request.append_output_token_ids(list(range(1000, 1000 + num_output)))
        assert manager.allocate_slots(request, num_output) is not None
    return request


def _continuation(manager, request_id, session_id):
    """A request whose prompt extends the cached 32 tokens, so it adopts both
    cached blocks."""
    request = make_request(
        request_id, list(range(33)), BLOCK_SIZE, sha256, session_id=session_id
    )
    computed, hit, _ = manager.get_computed_blocks(request)
    assert hit == 32
    assert manager.allocate_slots(request, 1, hit, computed) is not None
    return request


def _blocks(manager, request):
    return list(manager.get_blocks(request.request_id).blocks[0])


def _holds(manager, block):
    meta = manager.block_pool.priority_eviction_queue._meta.get(block.block_id)
    if meta is None:
        return {}
    return {scope: (h.priority, h.expiry) for scope, h in meta.holds.items()}


def _set(blocks, priority=50, ttl_value=60, ttl_unit="sec"):
    return SetPriority(
        apply_at="completion",
        blocks=blocks,
        location="GPU",
        ttl_unit=ttl_unit,
        ttl_value=ttl_value,
        priority=priority,
    )


def _clear(blocks):
    return ClearPriority(apply_at="completion", blocks=blocks, location="GPU")


def test_set_holds_the_range_for_the_session(now):
    manager = _manager()
    request = _cached_request(manager)
    results = G1PriorityExecutor(manager).apply(
        [_set(TokenRange(start=0, end=16), priority=70)], request
    )
    assert results == [APPLIED]
    first, second = _blocks(manager, request)
    assert _holds(manager, first) == {"alice": (70, 160.0)}
    assert _holds(manager, second) == {}


def test_output_tokens_cover_only_the_generated_tail(now):
    manager = _manager()
    request = _cached_request(manager, num_output=32)
    G1PriorityExecutor(manager).apply([_set(OutputTokens())], request)
    blocks = _blocks(manager, request)
    assert [_holds(manager, b) for b in blocks] == [
        {},
        {},
        {"alice": (50, 160.0)},
        {"alice": (50, 160.0)},
    ]


@pytest.mark.parametrize(
    ("ttl_unit", "ttl_value", "expiry"),
    [("ms", 2500, 102.5), ("us", 3_000_000, 103.0)],
)
def test_ttl_units_convert_to_seconds(now, ttl_unit, ttl_value, expiry):
    manager = _manager()
    request = _cached_request(manager)
    G1PriorityExecutor(manager).apply(
        [_set(TokenRange(start=0), ttl_unit=ttl_unit, ttl_value=ttl_value)],
        request,
    )
    first, _ = _blocks(manager, request)
    ((_, got),) = _holds(manager, first).values()
    assert got == pytest.approx(expiry)


def test_increasing_priority_rejects_that_hint_only(now):
    manager = _manager()
    request = _cached_request(manager)
    hints = [
        _set(TokenRange(start=16), priority=90),  # later range, higher priority
        _set(TokenRange(start=0, end=16), priority=40),
    ]
    results = G1PriorityExecutor(manager).apply(hints, request)
    assert results[0].status == "rejected"
    assert "non-increasing" in (results[0].reason or "")
    assert results[1] == APPLIED
    first, second = _blocks(manager, request)
    assert _holds(manager, first) == {"alice": (40, 160.0)}
    assert _holds(manager, second) == {}


def test_clear_drops_only_this_sessions_hold(now):
    manager = _manager()
    alice = _cached_request(manager, "a", session_id="alice")
    set_executor = G1PriorityExecutor(manager)
    set_executor.apply([_set(TokenRange(start=0), priority=60)], alice)
    manager.free(alice)
    # Bob, then Alice again, continue the same prompt and adopt its blocks.
    bob = _continuation(manager, "b", "bob")
    set_executor.apply([_set(TokenRange(start=0), priority=30)], bob)
    again = _continuation(manager, "a2", "alice")

    results = G1ClearPriorityExecutor(manager).apply(
        [_clear(TokenRange(start=0))], again
    )

    assert results == [APPLIED]
    adopted = _blocks(manager, again)[:2]
    assert adopted == _blocks(manager, bob)[:2]
    for block in adopted:
        assert _holds(manager, block) == {"bob": (30, 160.0)}


@pytest.mark.parametrize("executor_type", [G1PriorityExecutor, G1ClearPriorityExecutor])
def test_block_hashes_are_unsupported(now, executor_type):
    manager = _manager()
    request = _cached_request(manager)
    blocks = BlockHashes(block_hashes=[7])
    hint = _set(blocks) if executor_type is G1PriorityExecutor else _clear(blocks)
    (result,) = executor_type(manager).apply([hint], request)
    assert result.status == "unsupported"
    assert not manager.block_pool.priority_eviction_queue._meta


@pytest.mark.parametrize("executor_type", [G1PriorityExecutor, G1ClearPriorityExecutor])
def test_no_request_is_unsupported(executor_type):
    manager = _manager()
    hint = (
        _set(TokenRange(start=0))
        if executor_type is G1PriorityExecutor
        else _clear(TokenRange(start=0))
    )
    results = executor_type(manager).apply([hint, hint], None)
    assert [r.status for r in results] == ["unsupported", "unsupported"]


def test_dispatcher_runs_the_hint_at_completion(now):
    """Wired as the scheduler wires it, the hold lands when the request
    finishes successfully, not at admission."""
    manager = _manager()
    dispatcher = KvHintDispatcher()
    dispatcher.register(
        "vllm.set_priority", "1.0", SetPriority, G1PriorityExecutor(manager)
    )
    request = make_request("r", list(range(32)), BLOCK_SIZE, sha256, session_id="alice")
    request.kv_hints = KvHintsEnvelope(
        protocol_version="0.1",
        message_id="m",
        actions=[
            KvHintAction(
                "keep",
                "vllm.set_priority",
                "1.0",
                {
                    "apply_at": "completion",
                    "blocks": {"type": "token_range", "start": 0, "end": None},
                    "location": "GPU",
                    "priority": 80,
                    "ttl_unit": "sec",
                    "ttl_value": 600,
                },
            )
        ],
    )
    assert [r.status for _, r in dispatcher.dispatch(request)] == ["deferred"]
    assert manager.allocate_slots(request, 32) is not None
    assert not manager.block_pool.priority_eviction_queue._meta

    assert [r for _, r in dispatcher.finish(request, successful=True)] == [APPLIED]

    for block in _blocks(manager, request):
        assert _holds(manager, block) == {"alice": (80, 700.0)}
