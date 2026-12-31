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

from vllm.utils import hashing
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


_KV_OFFLOAD_ROOT = Path(__file__).resolve().parents[3] / "vllm" / "v1" / "kv_offload"
_FORBIDDEN_IMPORT_PREFIXES = (
    "vllm.v1.core",
    "vllm.config",
    "vllm.v1.kv_cache_interface",
    "vllm.v1.attention",
    "vllm.v1.engine",
    "vllm.v1.request",
)


def _matches_prefix(module: str, forbidden_prefixes: tuple[str, ...]) -> bool:
    return any(
        module == prefix or module.startswith(f"{prefix}.")
        for prefix in forbidden_prefixes
    )


def _resolve_import_from(
    module: str | None,
    level: int,
    package: str,
) -> str | None:
    if level == 0:
        return module
    if not package:
        return None
    parts = package.split(".")
    if level > len(parts):
        return None
    base = ".".join(parts[: len(parts) - level + 1])
    return f"{base}.{module}" if module else base


def _find_forbidden_imports(
    tree: ast.AST,
    forbidden_prefixes: tuple[str, ...],
    package: str = "",
) -> list[tuple[int, str]]:
    """Return `(lineno, imported_name)` pairs matching forbidden module prefixes."""
    violations: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _matches_prefix(alias.name, forbidden_prefixes):
                    violations.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            resolved = _resolve_import_from(node.module, node.level, package)
            if not resolved:
                continue
            if _matches_prefix(resolved, forbidden_prefixes):
                violations.append((node.lineno, resolved))
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                full_name = f"{resolved}.{alias.name}"
                if _matches_prefix(full_name, forbidden_prefixes):
                    violations.append((node.lineno, full_name))
    return violations


def test_kv_offload_does_not_import_forbidden_modules():
    py_files = sorted(_KV_OFFLOAD_ROOT.rglob("*.py"))
    assert py_files, f"No Python files found under {_KV_OFFLOAD_ROOT}"
    repo_root = _KV_OFFLOAD_ROOT.parents[2]
    violations: list[str] = []
    for path in py_files:
        rel_path = path.relative_to(repo_root)
        package = ".".join(rel_path.parent.parts)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for lineno, name in _find_forbidden_imports(
            tree, _FORBIDDEN_IMPORT_PREFIXES, package=package
        ):
            violations.append(f"{rel_path}:{lineno}: {name}")
    assert not violations, "Forbidden imports in vllm/v1/kv_offload:\n" + "\n".join(
        violations
    )


@pytest.mark.parametrize(
    ("source", "package", "expected"),
    [
        ("from vllm.v1 import core", "vllm.v1.kv_offload", [(1, "vllm.v1.core")]),
        (
            "from vllm.v1.core.kv_cache_utils import get_none_hash_seed",
            "vllm.v1.kv_offload",
            [(1, "vllm.v1.core.kv_cache_utils")],
        ),
        ("import vllm.config", "vllm.v1.kv_offload", [(1, "vllm.config")]),
        (
            "from vllm.v1 import core as c, kv_offload",
            "vllm.v1.kv_offload",
            [(1, "vllm.v1.core")],
        ),
        ("from vllm.v1 import kv_offload", "vllm.v1.kv_offload", []),
        ("from vllm.v1 import *", "vllm.v1.kv_offload", []),
        (
            "from vllm.utils.hashing import get_none_hash_seed",
            "vllm.v1.kv_offload",
            [],
        ),
        ("from vllm.v1.core_helpers import something", "vllm.v1.kv_offload", []),
        (
            "from ....core import kv_cache_utils",
            "vllm.v1.kv_offload.tiering.p2p",
            [(1, "vllm.v1.core")],
        ),
        (
            "from .... import core",
            "vllm.v1.kv_offload.tiering.p2p",
            [(1, "vllm.v1.core")],
        ),
        (
            "from ..... import config",
            "vllm.v1.kv_offload.tiering.p2p",
            [(1, "vllm.config")],
        ),
        (
            "from ..core.kv_cache_utils import get_none_hash_seed",
            "vllm.v1.kv_offload",
            [(1, "vllm.v1.core.kv_cache_utils")],
        ),
        ("from . import core", "vllm.v1.kv_offload.tiering.p2p", []),
        ("from ... import base", "vllm.v1.kv_offload.tiering.p2p", []),
        ("from ...... import core", "vllm.v1.kv_offload.tiering.p2p", []),
    ],
)
def test_find_forbidden_imports(
    source: str,
    package: str,
    expected: list[tuple[int, str]],
):
    tree = ast.parse(source)
    assert (
        _find_forbidden_imports(tree, _FORBIDDEN_IMPORT_PREFIXES, package=package)
        == expected
    )


def test_maybe_convert_block_hash(monkeypatch: pytest.MonkeyPatch):
    raw_hash = bytes(range(16))

    monkeypatch.setenv("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES", "0")
    assert hashing.maybe_convert_block_hash(raw_hash) == raw_hash

    monkeypatch.setenv("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES", "1")
    expected_int = int.from_bytes(raw_hash, byteorder="big") & ((1 << 64) - 1)
    assert hashing.maybe_convert_block_hash(raw_hash) == expected_int


def test_get_and_set_none_hash_seed(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(hashing, "_NONE_HASH_SEED", None)
    assert hashing.get_none_hash_seed() == hashing.DEFAULT_NONE_HASH_SEED

    hashing.set_none_hash_seed("custom-seed")
    assert hashing.get_none_hash_seed() == "custom-seed"
