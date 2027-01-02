# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Normalized configuration consumed by native offloading backends."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeVar

_EnumT = TypeVar("_EnumT", bound=Enum)


def check_bool_option(key: str, value: Any) -> bool:
    """Return the value of a boolean option, rejecting any other type."""
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean, got {value!r}")
    return value


def get_bool_option(extra_config: Mapping[str, Any], key: str, default: bool) -> bool:
    """Read a boolean option, rejecting any other type."""
    return check_bool_option(key, extra_config.get(key, default))


def check_path_option(key: str, value: Any) -> str:
    """Return a non-empty string path, rejecting None, empty, or non-path values."""
    if value is None or (isinstance(value, str) and not value):
        raise ValueError(f"{key} must be specified")
    if not isinstance(value, (str, os.PathLike)):
        raise ValueError(f"{key} must be a path, got {value!r}")
    path = os.fspath(value)
    if not isinstance(path, str) or not path or "\x00" in path:
        raise ValueError(f"{key} must be a path, got {value!r}")
    return path


def get_int_option(extra_config: Mapping[str, Any], key: str, default: int) -> int:
    value = extra_config.get(key, default)
    try:
        return int(value)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(f"{key} must be an integer, got {value!r}") from None


def parse_enum_option_tuple(
    key: str,
    raw_value: Any,
    allowed: Sequence[_EnumT],
    owner: str,
) -> tuple[_EnumT, ...]:
    """Parse a single option value or distinct sequence of values from `allowed`,
    returning them in the canonical order of `allowed`."""
    assert allowed
    enum_cls = type(allowed[0])
    items: Sequence[Any] = (
        raw_value if isinstance(raw_value, (list, tuple)) else (raw_value,)
    )
    if items and all(isinstance(item, (str, enum_cls)) for item in items):
        try:
            members = {enum_cls(item) for item in items}
        except ValueError:
            pass
        else:
            if len(members) == len(items) and members.issubset(allowed):
                return tuple(m for m in allowed if m in members)

    valid = ", ".join(repr(m.value) for m in allowed)
    raise ValueError(
        f"Invalid {key} {raw_value!r} for {owner}; "
        f"expected one or a distinct list of {valid}"
    )


class OffloadAccessMode(Enum):
    """Direction(s) in which an offloading connector may transfer data.

    Configured through the optional `access_mode` key of a connector's
    config: `read` serves loads but never accepts stores, `write` accepts
    stores but never serves loads, and `readwrite` (the default) does both.
    """

    READ = "read"
    WRITE = "write"
    READWRITE = "readwrite"

    @classmethod
    def from_config(cls, value: str | OffloadAccessMode | None) -> OffloadAccessMode:
        """Parse a configured `access_mode` value, defaulting to `readwrite`."""
        if value is None:
            return cls.READWRITE
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValueError(
                f"access_mode must be a string, got {type(value).__name__}: {value!r}"
            )
        try:
            return cls(value.strip().lower())
        except ValueError:
            valid = ", ".join(repr(access_mode.value) for access_mode in cls)
            raise ValueError(
                f"Invalid access_mode {value!r}; expected one of {valid}"
            ) from None

    @property
    def can_read(self) -> bool:
        """Whether the connector may serve loads (read from the tier)."""
        return self is not OffloadAccessMode.WRITE

    @property
    def can_write(self) -> bool:
        """Whether the connector may accept stores (write to the tier)."""
        return self is not OffloadAccessMode.READ


@dataclass(frozen=True, slots=True)
class OffloadingGroupConfig:
    # Total token span covered by one block across all workers
    # (accounts for context parallelism).
    tokens_per_block: int
    # Layer names belonging to this group.
    layer_names: tuple[str, ...]
    # Original KVCacheConfig group index.
    group_id: int
    # Chunks of this group the tier keeps for one request, or None when
    # attention reaches back without a bound (a full layer).
    sliding_window_size_in_chunks: int | None = None
    # CPU-tier bytes of one copy of this group's block (unpadded pages).
    kv_bytes_per_block: int = 0
    # True when this group's KV is the same on every TP rank, so the CPU tier
    # keeps one copy for all ranks.
    replicated_layout: bool = False
    # This group's layer names on each pipeline stage, by PP rank. Empty with
    # one stage.
    stage_layer_names: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class OffloadingModelConfig:
    # Model identifier (e.g. HuggingFace model path).
    name: str
    # KV cache data type (e.g. "float16").
    dtype: str
    # Longest request the engine accepts, in tokens. 0 when not known.
    max_model_len: int = 0


@dataclass(frozen=True, slots=True)
class OffloadingCacheConfig:
    # Tokens per block hash.
    tokens_per_hash: int
    # Blocks coalesced into one offload chunk.
    blocks_per_chunk: int
    # Algorithm of the block hashes (`--prefix-caching-hash-algo`).
    hash_algo: str


@dataclass(frozen=True, slots=True)
class OffloadingParallelConfig:
    # Worker index in [0, world_size). 0 on the scheduler side.
    rank: int
    # Total number of workers.
    world_size: int
    # Number of workers on this node.
    local_world_size: int
    # Tensor parallel size.
    tp_size: int
    # Pipeline parallel size.
    pp_size: int
    # Prefill context parallel size.
    pcp_size: int
    # Decode context parallel size.
    dcp_size: int
    # Data parallel replica index of this engine.
    data_parallel_index: int
    # Number of data parallel replicas.
    data_parallel_size: int
    # Local rank of the data parallel group, set only in SPMD mode.
    data_parallel_rank_local: int | None
    # True when the bytes that will be persisted for a block are portable
    # across parallelism configurations: for the direct layout, concatenating
    # the block's data across all workers in rank order yields the same bytes
    # under any topology; for the canonical layout, the canonical page itself
    # is topology-free.
    is_parallelism_agnostic: bool
    # True when each rank runs its own engine (torchrun-style launch) rather
    # than one engine driving the workers over RPC.
    per_rank_engine: bool = False


@dataclass(frozen=True, slots=True)
class OffloadingConfig:
    groups: tuple[OffloadingGroupConfig, ...]
    # CPU bytes reserved for each worker per block, the same on every pipeline
    # stage: the largest stage's KV bytes per block.
    worker_kv_bytes_per_block: int
    # Whether the scheduler emits KV cache events. When true,
    # the offloading backend should emit events as well.
    enable_kv_cache_events: bool
    # Offloading-specific configuration from kv_connector_extra_config.
    extra_config: Mapping[str, Any]
    # Unique identifier for this engine, distinct per DP rank.
    engine_id: str
    model: OffloadingModelConfig
    cache: OffloadingCacheConfig
    parallel: OffloadingParallelConfig
    # True when every group uses a single-copy host layout. Mixed layouts
    # use the per-group values and are not parallelism-agnostic.
    replicated_layout: bool = False
    # True when the canonical per-layer host byte layout was requested via
    # kv_connector_extra_config; certified per-layer at worker registration.
    canonical_layout: bool = False
    # Resolved storage namespace identity of the canonical byte format
    # (e.g. "v3-nhd"), populated by the adapter when canonical_layout is True.
    canonical_format: str | None = None
    # Resolved KVCacheLayout name of the worker KV cache.
    kv_cache_layout: str | None = None
    # Writer groups holding identical copies of each canonical KV slice
    # (GQA head replicas, MLA TP replicas, or DCP writer groups).
    canonical_kv_replicas: int = 1
    # Capacity in offloaded blocks to use when cpu_bytes_to_use is unset.
    default_num_blocks: int | None = None
