# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the plain-data contract of the `OffloadingManager` boundary."""

from collections.abc import Iterator
from typing import Any

import msgspec
import msgspec.inspect
import pytest

from vllm.v1.kv_offload.base import (
    CommittedHits,
    CompletedTransfer,
    Locality,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadPolicy,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
    TierFilter,
    TierMatcher,
    make_offload_key,
)
from vllm.v1.kv_offload.stats import OffloadingStats
from vllm.v1.metrics.cache_hit_source import CacheHitSource

_KEYS = [make_offload_key(bytes([i]) * 32, group_idx=i) for i in range(2)]
_REQ_CONTEXT = ReqContext(
    req_id="req",
    session_id="session",
    load_tier_filter=TierFilter((TierMatcher(Medium.CPU, Locality.LOCAL),)),
    num_computed_tokens=32,
)
_STATS = OffloadingStats()
_STATS.increase_counter("counter", 2, labelvalues=("a", "b"))
_STATS.set_gauge("gauge", 1)
_STATS.observe_histogram("histogram", 0.5)


@pytest.mark.parametrize(
    "value",
    [
        LookupResult.HIT_PENDING,
        CommittedHits(
            sources=dict.fromkeys(_KEYS, CacheHitSource.DISK), readable=False
        ),
        RequestOffloadingContext(policy=OffloadPolicy.REQUEST_LEVEL),
        ScheduleEndContext(
            new_req_ids=["new"],
            preempted_req_ids=["preempted"],
            live_plan_req_ids=["live"],
        ),
        StepEndContext(
            transfers=[
                CompletedTransfer(
                    keys=_KEYS,
                    positions=[16, 32],
                    req_context=_REQ_CONTEXT,
                    trigger=StoreTrigger.ON_PREEMPTION,
                ),
                CompletedTransfer(
                    keys=_KEYS,
                    positions=[16, 32],
                    req_context=_REQ_CONTEXT,
                    trigger=None,
                    success=False,
                    fatal=True,
                ),
            ]
        ),
        StepResult(
            pending=True,
            events=[
                OffloadingEvent(
                    keys=_KEYS,
                    medium=Medium.CPU,
                    removed=False,
                    req_id="req",
                    positions=[16, 32],
                )
            ],
            stats=_STATS,
        ),
    ],
    ids=lambda value: type(value).__name__,
)
def test_boundary_type_round_trips_through_msgpack(value: Any):
    """The values use lists, which `Sequence` and `Collection` fields decode to."""
    encoded = msgspec.msgpack.encode(value)
    assert msgspec.msgpack.decode(encoded, type=type(value)) == value


def _non_native_types(info: msgspec.inspect.Type) -> Iterator[type]:
    if isinstance(info, msgspec.inspect.CustomType):
        yield info.cls
        return
    for value in msgspec.structs.astuple(info):
        for item in value if isinstance(value, tuple) else (value,):
            if isinstance(item, msgspec.inspect.Field):
                item = item.type
            if isinstance(item, msgspec.inspect.Type):
                yield from _non_native_types(item)


@pytest.mark.parametrize(
    "boundary_type",
    [
        LookupResult,
        CommittedHits,
        RequestOffloadingContext,
        ScheduleEndContext,
        StepEndContext,
        ReqContext,
        OffloadingEvent,
        StepResult,
    ],
    ids=lambda boundary_type: boundary_type.__name__,
)
def test_boundary_type_fields_are_msgpack_native(boundary_type: type):
    """Catches a field msgpack cannot encode, even one the round-trip values
    leave at its default."""
    info = msgspec.inspect.type_info(boundary_type)
    assert list(_non_native_types(info)) == []
