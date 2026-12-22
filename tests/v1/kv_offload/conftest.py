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
    count_engine_workers,
    count_host_engine_workers,
)


def positions_for(keys: Sized) -> range:
    """End-token positions for a prefix of 16-token chunks."""
    return range(16, 16 * len(keys) + 1, 16)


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
    extra_config: dict[str, Any] | None = None,
    default_num_blocks: int | None = None,
) -> OffloadingConfig:
    normalized_extra_config = dict(extra_config or {})
    if spec_name is not None:
        normalized_extra_config["spec_name"] = spec_name
    if cpu_bytes_to_use is not None:
        normalized_extra_config["cpu_bytes_to_use"] = cpu_bytes_to_use

    if groups is None:
        groups = (OffloadingGroupConfig(16, ("layer",), 0),)

    resolved_local_world_size = (
        world_size if local_world_size is None else local_world_size
    )
    resolved_tp_size = world_size if tp_size is None else tp_size
    engine_workers = count_engine_workers(resolved_tp_size, pp_size, pcp_size)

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
        ),
        parallel=OffloadingParallelConfig(
            rank=rank,
            world_size=world_size,
            local_world_size=resolved_local_world_size,
            tp_size=resolved_tp_size,
            pp_size=pp_size,
            pcp_size=pcp_size,
            dcp_size=dcp_size,
            data_parallel_index=data_parallel_index,
            data_parallel_size=data_parallel_size,
            data_parallel_rank_local=data_parallel_rank_local,
            is_parallelism_agnostic=is_parallelism_agnostic,
            engine_workers=engine_workers,
            host_engine_workers=count_host_engine_workers(
                engine_workers, world_size, resolved_local_world_size
            ),
            per_rank_engine=per_rank_engine,
        ),
        replicated_layout=replicated_layout,
        canonical_layout=canonical_layout,
        kv_cache_layout="LBNHC",
        default_num_blocks=default_num_blocks,
    )
