# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the plain-data contract of the `OffloadingManager` boundary."""

import ast
from collections.abc import Callable, Iterator
from pathlib import Path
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
    PrepareStoreOutput,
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
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.fs.common import FSLoadStoreSpec
from vllm.v1.kv_offload.stats import OffloadingStats
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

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
        PrepareStoreOutput[FSLoadStoreSpec],
    ],
    ids=lambda boundary_type: boundary_type.__name__,
)
def test_boundary_type_fields_are_msgpack_native(boundary_type: type):
    """Catches a field msgpack cannot encode, even one the round-trip values
    leave at its default."""
    info = msgspec.inspect.type_info(boundary_type)
    assert list(_non_native_types(info)) == []


@pytest.mark.parametrize(
    ("output_type", "spec", "contents"),
    [
        (
            PrepareStoreOutput[CPULoadStoreSpec],
            CPULoadStoreSpec([7, 3, 5]),
            lambda spec: (spec.block_ids.dtype, spec.block_ids.tolist()),
        ),
        (
            PrepareStoreOutput[CPULoadStoreSpec],
            CPULoadStoreSpec([7, 3], rank_chunk_ids=[[7, 3], [8, 4]]),
            lambda spec: (spec.rank_chunk_ids.dtype, spec.rank_chunk_ids.tolist()),
        ),
        (
            PrepareStoreOutput[FSLoadStoreSpec],
            FSLoadStoreSpec(_KEYS),
            lambda spec: spec.keys,
        ),
    ],
    ids=["CPULoadStoreSpec", "CPULoadStoreSpec-ranks", "FSLoadStoreSpec"],
)
def test_prepare_store_output_round_trips_through_vllm_msgpack(
    output_type: Any, spec: Any, contents: Callable[[Any], Any]
):
    """The type parameter tells the decoder which spec to build, and vLLM's
    codec carries the CPU spec's NumPy array."""
    output = PrepareStoreOutput(
        keys_to_store=_KEYS,
        store_spec=spec,
        evicted_keys=_KEYS[:1],
        keys_to_retry=_KEYS[1:],
    )
    decoded = MsgpackDecoder(output_type).decode(MsgpackEncoder().encode(output))
    assert type(decoded.store_spec) is type(spec)
    assert contents(decoded.store_spec) == contents(spec)
    assert (decoded.keys_to_store, decoded.evicted_keys, decoded.keys_to_retry) == (
        output.keys_to_store,
        output.evicted_keys,
        output.keys_to_retry,
    )


def _private_attr_accesses(
    rel_path: str,
    *,
    owners: set[str] | None = None,
    attrs: set[str] | None = None,
) -> list[tuple[int, str]]:
    source_path = Path(__file__).resolve().parents[3] / rel_path
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    violations: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        if attrs is not None and node.attr in attrs:
            violations.append((node.lineno, f".{node.attr}"))
        elif owners is not None and node.attr.startswith("_"):
            value = node.value
            owner = (
                value.id
                if isinstance(value, ast.Name)
                else value.attr
                if isinstance(value, ast.Attribute)
                else None
            )
            if owner in owners:
                violations.append((node.lineno, f"{owner}.{node.attr}"))
    return violations


@pytest.mark.parametrize(
    ("rel_path", "owners", "attrs"),
    [
        ("vllm/v1/kv_offload/tiering/manager.py", {"primary_tier"}, None),
        ("vllm/v1/kv_offload/tiering/p2p/manager.py", None, {"_server", "_client"}),
        ("vllm/v1/kv_offload/cpu/endpoints/local.py", {"region"}, None),
    ],
)
def test_no_cross_component_private_field_access(
    rel_path: str, owners: set[str] | None, attrs: set[str] | None
):
    assert _private_attr_accesses(rel_path, owners=owners, attrs=attrs) == []
