# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared helpers for the KV offloading tests."""

import time
from collections.abc import Sized
from types import SimpleNamespace
from typing import Any

from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.stats import MetricType, OffloadingStats, StatsKey

TEST_HASH_ALGO = "sha256"


def positions_for(keys: Sized) -> range:
    """End-token positions for a prefix of 16-token chunks."""
    return range(16, 16 * len(keys) + 1, 16)


def flatten_stats(stats: OffloadingStats) -> dict[str, int | float]:
    """Map `name` or `name:labelvalues` to the value of each metric.

    A histogram maps to its `_count` and `_sum`.
    """
    flat: dict[str, int | float] = {}
    for name, samples in stats.data[StatsKey.DATA].items():
        is_histogram = stats.data[StatsKey.TYPES][name] == MetricType.HISTOGRAM
        for labelvalues, value in samples.items():
            key = f"{name}:{labelvalues}" if labelvalues else name
            if is_histogram:
                flat[f"{key}_count"] = len(value)
                flat[f"{key}_sum"] = sum(value)
            else:
                flat[key] = value
    return flat


def elapse_p2p_retention_window(monkeypatch):
    from vllm.v1.kv_offload.tiering.p2p import manager

    offset = manager._REAPED_ID_RETENTION_S + 1
    clock = SimpleNamespace(
        monotonic=lambda: time.monotonic() + offset, sleep=time.sleep
    )
    monkeypatch.setattr(manager, "time", clock)


def make_offloading_config(
    *,
    spec_name: str | None = "CPUOffloadingSpec",
    cpu_bytes_to_use: int | None = 65536,
    engine_id: str = "test-engine",
    worker_kv_bytes_per_block: int = 8,
    groups: tuple[OffloadingGroupConfig, ...] | None = None,
    tokens_per_hash: int = 16,
    blocks_per_chunk: int = 1,
    max_model_len: int = 4096,
    rank: int = 0,
    world_size: int = 1,
    local_world_size: int | None = None,
    tp_size: int | None = None,
    pp_size: int = 1,
    pcp_size: int = 1,
    dcp_size: int = 1,
    data_parallel_index: int = 0,
    data_parallel_size: int = 1,
    data_parallel_rank_local: int | None = None,
    is_parallelism_agnostic: bool = False,
    per_rank_engine: bool = False,
    replicated_layout: bool = False,
    canonical_layout: bool = False,
    canonical_format: str | None = None,
    extra_config: dict[str, Any] | None = None,
    default_num_blocks: int | None = None,
) -> OffloadingConfig:
    """A canonical row has one slot holding every worker's bytes."""
    normalized_extra_config = dict(extra_config or {})
    if spec_name is not None:
        normalized_extra_config["spec_name"] = spec_name
    if cpu_bytes_to_use is not None:
        normalized_extra_config["cpu_bytes_to_use"] = cpu_bytes_to_use

    if groups is None:
        groups = (OffloadingGroupConfig(16, ("layer",), 0),)

    return OffloadingConfig(
        groups=groups,
        worker_kv_bytes_per_block=worker_kv_bytes_per_block,
        enable_kv_cache_events=False,
        extra_config=normalized_extra_config,
        engine_id=engine_id,
        model=OffloadingModelConfig(
            name="test-model", dtype="float16", max_model_len=max_model_len
        ),
        cache=OffloadingCacheConfig(
            tokens_per_hash=tokens_per_hash,
            blocks_per_chunk=blocks_per_chunk,
            hash_algo=TEST_HASH_ALGO,
        ),
        parallel=OffloadingParallelConfig(
            rank=rank,
            world_size=world_size,
            local_world_size=(
                world_size if local_world_size is None else local_world_size
            ),
            tp_size=world_size if tp_size is None else tp_size,
            pp_size=pp_size,
            pcp_size=pcp_size,
            dcp_size=dcp_size,
            data_parallel_index=data_parallel_index,
            data_parallel_size=data_parallel_size,
            data_parallel_rank_local=data_parallel_rank_local,
            is_parallelism_agnostic=is_parallelism_agnostic,
            per_rank_engine=per_rank_engine,
        ),
        replicated_layout=replicated_layout,
        canonical_format=(
            canonical_format
            if canonical_format is not None
            else ("v3-nhd" if canonical_layout else None)
        ),
        kv_cache_layout="LBNHC",
        canonical_slots=(
            ((0, worker_kv_bytes_per_block * world_size),) if canonical_layout else ()
        ),
        default_num_blocks=default_num_blocks,
    )
